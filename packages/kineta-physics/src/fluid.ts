import { hashPhysicsPayload, mulberry32 } from './prng';
import type { PhysicsVec3 } from './types';

export type FluidPresetKind = 'steam' | 'smoke' | 'fire' | 'clouds' | 'magic-aura';

export interface FluidSimulationConfig {
  id: string;
  preset: FluidPresetKind;
  gridSize: number; // e.g., 48 or 64 (max 96)
  boundsSize: PhysicsVec3;
  nozzlePosition: PhysicsVec3;
  nozzleRadius: number;
  velocity: PhysicsVec3;
  buoyancy: number;
  vorticity: number;
  dissipation: number;
  temperature: number;
  colorCore?: string;
  colorMid?: string;
  colorSmoke?: string;
  seed: number;
}

export interface FluidGridState {
  frameIndex: number;
  timeSec: number;
  gridSize: number;
  u: Float32Array;
  v: Float32Array;
  density: Float32Array;
  temperature: Float32Array;
  stateHash: string;
}

export interface FluidVolumeVoxel {
  position: PhysicsVec3;
  radius: number;
  density: number;
  temperature: number;
  colorHex: string;
  opacity: number;
}

const FLUID_SNAPSHOT_INTERVAL = 30;
const MAX_CACHED_FLUIDS = 16;

interface CachedFluidTimeline {
  signature: string;
  snapshots: Map<number, FluidGridState>;
}

const fluidCache = new Map<string, CachedFluidTimeline>();

function idx(x: number, y: number, n: number): number {
  const cx = x < 0 ? 0 : x >= n ? n - 1 : x;
  const cy = y < 0 ? 0 : y >= n ? n - 1 : y;
  return cy * n + cx;
}

function setBnd(b: number, field: Float32Array, n: number): void {
  for (let i = 1; i < n - 1; i++) {
    field[idx(0, i, n)] = b === 1 ? -field[idx(1, i, n)] : field[idx(1, i, n)];
    field[idx(n - 1, i, n)] = b === 1 ? -field[idx(n - 2, i, n)] : field[idx(n - 2, i, n)];
    field[idx(i, 0, n)] = b === 2 ? -field[idx(i, 1, n)] : field[idx(i, 1, n)];
    field[idx(i, n - 1, n)] = b === 2 ? -field[idx(i, n - 2, n)] : field[idx(i, n - 2, n)];
  }
  field[idx(0, 0, n)] = 0.5 * (field[idx(1, 0, n)] + field[idx(0, 1, n)]);
  field[idx(0, n - 1, n)] = 0.5 * (field[idx(1, n - 1, n)] + field[idx(0, n - 2, n)]);
  field[idx(n - 1, 0, n)] = 0.5 * (field[idx(n - 2, 0, n)] + field[idx(n - 1, 1, n)]);
  field[idx(n - 1, n - 1, n)] = 0.5 * (field[idx(n - 2, n - 1, n)] + field[idx(n - 1, n - 2, n)]);
}

function diffuse(
  b: number,
  x: Float32Array,
  x0: Float32Array,
  diff: number,
  dt: number,
  n: number,
  iters = 6
): void {
  const a = dt * diff * (n - 2) * (n - 2);
  if (a <= 1e-7) {
    x.set(x0);
    return;
  }
  const cRecip = 1 / (1 + 4 * a);
  for (let k = 0; k < iters; k++) {
    for (let j = 1; j < n - 1; j++) {
      const row = j * n;
      for (let i = 1; i < n - 1; i++) {
        x[row + i] =
          (x0[row + i] +
            a * (x[row + i - 1] + x[row + i + 1] + x[row - n + i] + x[row + n + i])) *
          cRecip;
      }
    }
    setBnd(b, x, n);
  }
}

function advect(
  b: number,
  d: Float32Array,
  d0: Float32Array,
  u: Float32Array,
  v: Float32Array,
  dt: number,
  n: number,
  dissipation = 1
): void {
  const dt0 = dt * (n - 2);
  const maxCoord = n - 1.5;
  for (let j = 1; j < n - 1; j++) {
    const row = j * n;
    for (let i = 1; i < n - 1; i++) {
      const cell = row + i;
      let x = i - dt0 * u[cell];
      let y = j - dt0 * v[cell];
      if (x < 0.5) x = 0.5;
      if (x > maxCoord) x = maxCoord;
      if (y < 0.5) y = 0.5;
      if (y > maxCoord) y = maxCoord;

      const i0 = Math.floor(x);
      const i1 = i0 + 1;
      const j0 = Math.floor(y);
      const j1 = j0 + 1;
      const s1 = x - i0;
      const s0 = 1 - s1;
      const t1 = y - j0;
      const t0 = 1 - t1;

      const r0 = j0 * n;
      const r1 = j1 * n;
      d[cell] =
        (s0 * (t0 * d0[r0 + i0] + t1 * d0[r1 + i0]) +
          s1 * (t0 * d0[r0 + i1] + t1 * d0[r1 + i1])) *
        dissipation;
    }
  }
  setBnd(b, d, n);
}

function project(
  u: Float32Array,
  v: Float32Array,
  p: Float32Array,
  div: Float32Array,
  n: number,
  iters = 10
): void {
  const h = 1 / Math.max(1, n - 2);
  for (let j = 1; j < n - 1; j++) {
    const row = j * n;
    for (let i = 1; i < n - 1; i++) {
      const cell = row + i;
      div[cell] = -0.5 * h * (u[cell + 1] - u[cell - 1] + v[cell + n] - v[cell - n]);
      p[cell] = 0;
    }
  }
  setBnd(0, div, n);
  setBnd(0, p, n);

  for (let k = 0; k < iters; k++) {
    for (let j = 1; j < n - 1; j++) {
      const row = j * n;
      for (let i = 1; i < n - 1; i++) {
        const cell = row + i;
        p[cell] = (div[cell] + p[cell - 1] + p[cell + 1] + p[cell - n] + p[cell + n]) * 0.25;
      }
    }
    setBnd(0, p, n);
  }

  for (let j = 1; j < n - 1; j++) {
    const row = j * n;
    for (let i = 1; i < n - 1; i++) {
      const cell = row + i;
      u[cell] -= (0.5 * (p[cell + 1] - p[cell - 1])) / h;
      v[cell] -= (0.5 * (p[cell + n] - p[cell - n])) / h;
    }
  }
  setBnd(1, u, n);
  setBnd(2, v, n);
}

function applyVorticityConfinement(
  u: Float32Array,
  v: Float32Array,
  curl: Float32Array,
  vorticity: number,
  dt: number,
  n: number
): void {
  if (vorticity <= 1e-6) return;
  for (let j = 1; j < n - 1; j++) {
    const row = j * n;
    for (let i = 1; i < n - 1; i++) {
      const cell = row + i;
      const dvdx = (v[cell + 1] - v[cell - 1]) * 0.5;
      const dudy = (u[cell + n] - u[cell - n]) * 0.5;
      curl[cell] = dvdx - dudy;
    }
  }

  for (let j = 2; j < n - 2; j++) {
    const row = j * n;
    for (let i = 2; i < n - 2; i++) {
      const cell = row + i;
      const dwDx = (Math.abs(curl[cell + 1]) - Math.abs(curl[cell - 1])) * 0.5;
      const dwDy = (Math.abs(curl[cell + n]) - Math.abs(curl[cell - n])) * 0.5;
      const mag = Math.hypot(dwDx, dwDy) + 1e-5;
      const nx = dwDx / mag;
      const ny = dwDy / mag;
      const w = curl[cell];
      u[cell] += (ny * w) * vorticity * dt;
      v[cell] += (-nx * w) * vorticity * dt;
    }
  }
}

function computeFluidHash(
  frameIndex: number,
  timeSec: number,
  density: Float32Array,
  temperature: Float32Array
): string {
  const step = Math.max(1, Math.floor(density.length / 64));
  const sample: number[] = [];
  for (let i = 0; i < density.length; i += step) {
    sample.push(Math.round(density[i] * 1000), Math.round(temperature[i] * 1000));
  }
  return hashPhysicsPayload(
    JSON.stringify({ f: frameIndex, t: Math.round(timeSec * 10000), s: sample })
  );
}

function cloneFluidState(state: FluidGridState): FluidGridState {
  return {
    frameIndex: state.frameIndex,
    timeSec: state.timeSec,
    gridSize: state.gridSize,
    u: new Float32Array(state.u),
    v: new Float32Array(state.v),
    density: new Float32Array(state.density),
    temperature: new Float32Array(state.temperature),
    stateHash: state.stateHash,
  };
}

function injectNozzle(
  cfg: FluidSimulationConfig,
  u: Float32Array,
  v: Float32Array,
  density: Float32Array,
  temperature: Float32Array,
  frameIdx: number,
  dt: number
): void {
  const n = cfg.gridSize;
  const rng = mulberry32((cfg.seed ^ Math.imul(frameIdx + 1, 0x9e3779b1)) >>> 0);
  const bx = Math.max(10, cfg.boundsSize[0]);
  const by = Math.max(10, cfg.boundsSize[1]);

  const normX = Math.max(0.1, Math.min(0.9, (cfg.nozzlePosition[0] + bx * 0.5) / bx));
  const normY = Math.max(0.08, Math.min(0.9, (cfg.nozzlePosition[1] + by * 0.5) / by));
  const cx = normX * (n - 1);
  const cy = normY * (n - 1);
  const radCells = Math.max(1.8, (cfg.nozzleRadius / bx) * n);
  const r2 = radCells * radCells;

  const jitterX = (rng() - 0.5) * 0.55;
  const jitterY = (rng() - 0.25) * 0.35;
  const speedScale = 1 / Math.max(20, by * 0.5);

  for (let j = Math.max(1, Math.floor(cy - radCells - 1)); j <= Math.min(n - 2, Math.ceil(cy + radCells + 1)); j++) {
    for (let i = Math.max(1, Math.floor(cx - radCells - 1)); i <= Math.min(n - 2, Math.ceil(cx + radCells + 1)); i++) {
      const dx = i - cx;
      const dy = j - cy;
      const dist2 = dx * dx + dy * dy;
      if (dist2 > r2) continue;
      const falloff = Math.exp(-dist2 / Math.max(0.5, r2 * 0.45));
      const c = j * n + i;
      const noisePulse = 0.72 + rng() * 0.56;
      density[c] = Math.min(2.2, density[c] + falloff * noisePulse * (cfg.preset === 'fire' ? 1.15 : 0.85) * dt * 18);
      temperature[c] = Math.min(2.5, temperature[c] + falloff * cfg.temperature * noisePulse * dt * 20);
      u[c] += (cfg.velocity[0] * speedScale + jitterX + (rng() - 0.5) * 0.25) * falloff * dt * 22;
      v[c] += (cfg.velocity[1] * speedScale + jitterY + 0.35) * falloff * dt * 22;
    }
  }
}

/**
 * Deterministic 2D Jos Stam Stable-Fluids solver with 30-frame snapshot caching.
 */
export function simulateFluidUpToFrame(
  cfg: FluidSimulationConfig,
  frameIndex: number,
  fps: number
): FluidGridState {
  const safeFps = Math.max(1, fps);
  const clampedFrame = Math.max(0, Math.floor(frameIndex));
  const n = Math.max(12, Math.min(96, Math.round(cfg.gridSize || 48)));
  const dt = 1 / safeFps;

  const signature = hashPhysicsPayload(JSON.stringify({ ...cfg, gridSize: n, fps: safeFps }));
  let entry = fluidCache.get(signature);
  if (!entry) {
    if (fluidCache.size >= MAX_CACHED_FLUIDS) {
      const oldest = fluidCache.keys().next().value;
      if (oldest !== undefined) fluidCache.delete(oldest);
    }
    const len = n * n;
    const initU = new Float32Array(len);
    const initV = new Float32Array(len);
    const initD = new Float32Array(len);
    const initT = new Float32Array(len);
    const cfgFixed = { ...cfg, gridSize: n };
    injectNozzle(cfgFixed, initU, initV, initD, initT, 0, dt);
    const initState: FluidGridState = {
      frameIndex: 0,
      timeSec: 0,
      gridSize: n,
      u: initU,
      v: initV,
      density: initD,
      temperature: initT,
      stateHash: computeFluidHash(0, 0, initD, initT),
    };
    entry = {
      signature,
      snapshots: new Map([[0, initState]]),
    };
    fluidCache.set(signature, entry);
  }

  const exact = entry.snapshots.get(clampedFrame);
  if (exact) return cloneFluidState(exact);

  let startFrame = 0;
  for (const kf of entry.snapshots.keys()) {
    if (kf <= clampedFrame && kf > startFrame) startFrame = kf;
  }

  const startState = entry.snapshots.get(startFrame)!;
  const len = n * n;
  const u = new Float32Array(startState.u);
  const v = new Float32Array(startState.v);
  const u0 = new Float32Array(len);
  const v0 = new Float32Array(len);
  const d = new Float32Array(startState.density);
  const d0 = new Float32Array(len);
  const t = new Float32Array(startState.temperature);
  const t0 = new Float32Array(len);
  const curl = new Float32Array(len);

  const cfgFixed = { ...cfg, gridSize: n };
  const dissipation = Math.max(0.85, Math.min(0.999, cfg.dissipation));
  const tempCool = cfg.preset === 'fire' ? 0.91 : 0.955;

  for (let f = startFrame + 1; f <= clampedFrame; f++) {
    injectNozzle(cfgFixed, u, v, d, t, f, dt);

    // Thermal buoyancy drives upward +Y grid velocity
    for (let i = 0; i < len; i++) {
      v[i] += (cfg.buoyancy * t[i] - 0.12 * d[i]) * dt;
    }

    applyVorticityConfinement(u, v, curl, cfg.vorticity, dt, n);

    u0.set(u);
    v0.set(v);
    diffuse(1, u, u0, 0.00012, dt, n, 4);
    diffuse(2, v, v0, 0.00012, dt, n, 4);
    project(u, v, u0, v0, n, 8);

    u0.set(u);
    v0.set(v);
    advect(1, u, u0, u0, v0, dt, n, 0.992);
    advect(2, v, v0, u0, v0, dt, n, 0.992);
    project(u, v, u0, v0, n, 8);

    d0.set(d);
    t0.set(t);
    diffuse(0, d, d0, 0.00008, dt, n, 4);
    d0.set(d);
    advect(0, d, d0, u, v, dt, n, dissipation);
    advect(0, t, t0, u, v, dt, n, tempCool);

    if (f % FLUID_SNAPSHOT_INTERVAL === 0) {
      const timeSec = f * dt;
      entry.snapshots.set(f, {
        frameIndex: f,
        timeSec,
        gridSize: n,
        u: new Float32Array(u),
        v: new Float32Array(v),
        density: new Float32Array(d),
        temperature: new Float32Array(t),
        stateHash: computeFluidHash(f, timeSec, d, t),
      });
    }
  }

  const timeSec = clampedFrame * dt;
  return {
    frameIndex: clampedFrame,
    timeSec,
    gridSize: n,
    u,
    v,
    density: d,
    temperature: t,
    stateHash: computeFluidHash(clampedFrame, timeSec, d, t),
  };
}

function parseHexRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length >= 6) {
    return [
      parseInt(clean.slice(0, 2), 16) || 255,
      parseInt(clean.slice(2, 4), 16) || 200,
      parseInt(clean.slice(4, 6), 16) || 120,
    ];
  }
  return [255, 200, 120];
}

function lerpHex(a: string, b: string, t: number): string {
  const [r1, g1, b1] = parseHexRgb(a);
  const [r2, g2, b2] = parseHexRgb(b);
  const c = Math.max(0, Math.min(1, t));
  const r = Math.round(r1 + (r2 - r1) * c).toString(16).padStart(2, '0');
  const g = Math.round(g1 + (g2 - g1) * c).toString(16).padStart(2, '0');
  const bl = Math.round(b1 + (b2 - b1) * c).toString(16).padStart(2, '0');
  return `#${r}${g}${bl}`;
}

/**
 * Samples active volumetric fluid grid cells into deterministic world-space soft puffs
 * with blackbody temperature gradient coloring (fire -> mid -> smoke/steam/aura).
 */
export function sampleFluidVolumeVoxels(
  state: FluidGridState,
  cfg: FluidSimulationConfig,
  worldOrigin: PhysicsVec3,
  maxVoxels = 320
): FluidVolumeVoxel[] {
  const n = state.gridSize;
  const bx = Math.max(10, cfg.boundsSize[0]);
  const by = Math.max(10, cfg.boundsSize[1]);
  const bz = Math.max(10, cfg.boundsSize[2]);

  const coreCol =
    cfg.colorCore ??
    (cfg.preset === 'fire'
      ? '#FFF2B2'
      : cfg.preset === 'magic-aura'
      ? '#B4F8FF'
      : '#F5F5F0');
  const midCol =
    cfg.colorMid ??
    (cfg.preset === 'fire'
      ? '#FF6B1A'
      : cfg.preset === 'magic-aura'
      ? '#6D5DFB'
      : '#CBD5E1');
  const smokeCol =
    cfg.colorSmoke ??
    (cfg.preset === 'fire'
      ? '#2E2A2B'
      : cfg.preset === 'magic-aura'
      ? '#1E1B4B'
      : '#475569');

  const stride = n > 48 ? 2 : 1;
  const candidates: Array<{ score: number; x: number; y: number; d: number; temp: number }> = [];

  for (let j = 1; j < n - 1; j += stride) {
    for (let i = 1; i < n - 1; i += stride) {
      const c = j * n + i;
      const d = state.density[c];
      if (d < 0.04) continue;
      const temp = state.temperature[c];
      candidates.push({
        score: d + temp * 0.6,
        x: i,
        y: j,
        d,
        temp,
      });
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  const picked = candidates.slice(0, maxVoxels);
  const cellW = (bx / n) * stride;
  const cellH = (by / n) * stride;

  return picked.map((item) => {
    const rng = mulberry32(
      (cfg.seed ^ Math.imul(item.x + 17, 73856093) ^ Math.imul(item.y + 31, 19349663)) >>> 0
    );
    const nx = item.x / (n - 1) - 0.5;
    const ny = item.y / (n - 1) - 0.5;
    const nz = (rng() - 0.5) * 0.65 * (1 - Math.min(0.6, item.temp * 0.25));
    const heat = Math.max(0, Math.min(1, item.temp * 0.72));
    const colorHex =
      heat > 0.55
        ? lerpHex(midCol, coreCol, (heat - 0.55) / 0.45)
        : lerpHex(smokeCol, midCol, heat / 0.55);

    return {
      position: [
        worldOrigin[0] + nx * bx,
        worldOrigin[1] + ny * by,
        worldOrigin[2] + nz * bz,
      ],
      radius: Math.max(4, Math.max(cellW, cellH) * (1.25 + Math.min(1.4, item.d * 0.5))),
      density: Math.min(1, item.d),
      temperature: item.temp,
      colorHex,
      opacity: Math.max(0.05, Math.min(0.88, item.d * 0.55)),
    };
  });
}

export function clearFluidSnapshotCache(): void {
  fluidCache.clear();
}

export interface BakedFluidTimeline {
  fps: number;
  totalFrames: number;
  gridSize: number;
  uByFrame: Float32Array;
  vByFrame: Float32Array;
  densityByFrame: Float32Array;
  temperatureByFrame: Float32Array;
  stateHashes: string[];
}

export function bakeFluidTimeline(
  cfg: FluidSimulationConfig,
  totalFrames: number,
  fps: number
): BakedFluidTimeline {
  const safeFrames = Math.max(1, Math.floor(totalFrames));
  const safeFps = Math.max(1, fps);
  const first = simulateFluidUpToFrame(cfg, 0, safeFps);
  const cellCount = first.gridSize * first.gridSize;
  const uByFrame = new Float32Array(safeFrames * cellCount);
  const vByFrame = new Float32Array(safeFrames * cellCount);
  const densityByFrame = new Float32Array(safeFrames * cellCount);
  const temperatureByFrame = new Float32Array(safeFrames * cellCount);
  const stateHashes: string[] = new Array(safeFrames);

  uByFrame.set(first.u, 0);
  vByFrame.set(first.v, 0);
  densityByFrame.set(first.density, 0);
  temperatureByFrame.set(first.temperature, 0);
  stateHashes[0] = first.stateHash;

  for (let f = 1; f < safeFrames; f++) {
    const s = simulateFluidUpToFrame(cfg, f, safeFps);
    const off = f * cellCount;
    uByFrame.set(s.u, off);
    vByFrame.set(s.v, off);
    densityByFrame.set(s.density, off);
    temperatureByFrame.set(s.temperature, off);
    stateHashes[f] = s.stateHash;
  }

  return {
    fps: safeFps,
    totalFrames: safeFrames,
    gridSize: first.gridSize,
    uByFrame,
    vByFrame,
    densityByFrame,
    temperatureByFrame,
    stateHashes,
  };
}

export function lookupBakedFluidFrame(
  baked: BakedFluidTimeline,
  frameIndex: number
): FluidGridState {
  const f = Math.max(0, Math.min(baked.totalFrames - 1, Math.floor(frameIndex)));
  const cellCount = baked.gridSize * baked.gridSize;
  const off = f * cellCount;
  const density = baked.densityByFrame.subarray(off, off + cellCount);
  const temperature = baked.temperatureByFrame.subarray(off, off + cellCount);
  return {
    frameIndex: f,
    timeSec: f / baked.fps,
    gridSize: baked.gridSize,
    u: baked.uByFrame.subarray(off, off + cellCount),
    v: baked.vByFrame.subarray(off, off + cellCount),
    density,
    temperature,
    stateHash: baked.stateHashes[f] ?? computeFluidHash(f, f / baked.fps, density, temperature),
  };
}
