import { hashPhysicsPayload, mulberry32 } from './prng';
import type { PhysicsVec3 } from './types';

export interface ClothSimulationConfig {
  id: string;
  rows: number;
  cols: number;
  spacing: number;
  pinIndices: number[];
  stiffness: number;
  wind: PhysicsVec3;
  turbulence: number;
  damping: number;
  gravityY?: number;
  floorY?: number;
  seed: number;
}

export interface ClothMeshState {
  frameIndex: number;
  timeSec: number;
  rows: number;
  cols: number;
  positions: Float32Array;
  prevPositions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  stateHash: string;
}

const CLOTH_SNAPSHOT_INTERVAL = 30;
const MAX_CACHED_CLOTHS = 16;

interface CachedClothTimeline {
  signature: string;
  snapshots: Map<number, ClothMeshState>;
}

const clothCache = new Map<string, CachedClothTimeline>();

function computeClothHash(frameIndex: number, timeSec: number, pos: Float32Array): string {
  const step = Math.max(3, Math.floor(pos.length / 72));
  const sample: number[] = [];
  for (let i = 0; i < pos.length; i += step) {
    sample.push(Math.round(pos[i] * 1000));
  }
  return hashPhysicsPayload(JSON.stringify({ f: frameIndex, t: Math.round(timeSec * 10000), s: sample }));
}

function buildClothIndices(rows: number, cols: number): Uint32Array {
  const indices = new Uint32Array((rows - 1) * (cols - 1) * 6);
  let ptr = 0;
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c;
      const b = a + 1;
      const d = (r + 1) * cols + c;
      const e = d + 1;
      indices[ptr++] = a;
      indices[ptr++] = d;
      indices[ptr++] = b;
      indices[ptr++] = b;
      indices[ptr++] = d;
      indices[ptr++] = e;
    }
  }
  return indices;
}

function buildClothUvs(rows: number, cols: number): Float32Array {
  const uvs = new Float32Array(rows * cols * 2);
  let ptr = 0;
  for (let r = 0; r < rows; r++) {
    const v = r / Math.max(1, rows - 1);
    for (let c = 0; c < cols; c++) {
      uvs[ptr++] = c / Math.max(1, cols - 1);
      uvs[ptr++] = v;
    }
  }
  return uvs;
}

function computeClothNormals(
  positions: Float32Array,
  indices: Uint32Array,
  normals: Float32Array
): void {
  normals.fill(0);
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;
    const ax = positions[ib] - positions[ia];
    const ay = positions[ib + 1] - positions[ia + 1];
    const az = positions[ib + 2] - positions[ia + 2];
    const bx = positions[ic] - positions[ia];
    const by = positions[ic + 1] - positions[ia + 1];
    const bz = positions[ic + 2] - positions[ia + 2];
    const nx = ay * bz - az * by;
    const ny = az * bx - ax * bz;
    const nz = ax * by - ay * bx;
    normals[ia] += nx;
    normals[ia + 1] += ny;
    normals[ia + 2] += nz;
    normals[ib] += nx;
    normals[ib + 1] += ny;
    normals[ib + 2] += nz;
    normals[ic] += nx;
    normals[ic + 1] += ny;
    normals[ic + 2] += nz;
  }
  for (let i = 0; i < normals.length; i += 3) {
    const len = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= len;
    normals[i + 1] /= len;
    normals[i + 2] /= len;
  }
}

function cloneClothState(state: ClothMeshState): ClothMeshState {
  return {
    frameIndex: state.frameIndex,
    timeSec: state.timeSec,
    rows: state.rows,
    cols: state.cols,
    positions: new Float32Array(state.positions),
    prevPositions: new Float32Array(state.prevPositions),
    normals: new Float32Array(state.normals),
    uvs: state.uvs,
    indices: state.indices,
    stateHash: state.stateHash,
  };
}

function satisfyDistanceConstraint(
  pos: Float32Array,
  iA: number,
  iB: number,
  restLen: number,
  stiffness: number,
  pinned: Set<number>
): void {
  const pa = iA * 3;
  const pb = iB * 3;
  const dx = pos[pb] - pos[pa];
  const dy = pos[pb + 1] - pos[pa + 1];
  const dz = pos[pb + 2] - pos[pa + 2];
  const dist = Math.hypot(dx, dy, dz) || 1e-6;
  const diff = ((dist - restLen) / dist) * stiffness;

  const pinA = pinned.has(iA);
  const pinB = pinned.has(iB);
  if (pinA && pinB) return;

  if (pinA) {
    pos[pb] -= dx * diff;
    pos[pb + 1] -= dy * diff;
    pos[pb + 2] -= dz * diff;
  } else if (pinB) {
    pos[pa] += dx * diff;
    pos[pa + 1] += dy * diff;
    pos[pa + 2] += dz * diff;
  } else {
    const half = diff * 0.5;
    pos[pa] += dx * half;
    pos[pa + 1] += dy * half;
    pos[pa + 2] += dz * half;
    pos[pb] -= dx * half;
    pos[pb + 1] -= dy * half;
    pos[pb + 2] -= dz * half;
  }
}

/**
 * Deterministic Verlet cloth solver with structural, shear, bend constraints & 30-frame caching.
 */
export function simulateClothUpToFrame(
  cfg: ClothSimulationConfig,
  frameIndex: number,
  fps: number
): ClothMeshState {
  const rows = Math.max(2, Math.min(48, Math.round(cfg.rows)));
  const cols = Math.max(2, Math.min(48, Math.round(cfg.cols)));
  const spacing = Math.max(2, cfg.spacing);
  const safeFps = Math.max(1, fps);
  const clampedFrame = Math.max(0, Math.floor(frameIndex));
  const dt = 1 / safeFps;

  const signature = hashPhysicsPayload(
    JSON.stringify({ ...cfg, rows, cols, spacing, fps: safeFps })
  );
  let entry = clothCache.get(signature);
  if (!entry) {
    if (clothCache.size >= MAX_CACHED_CLOTHS) {
      const oldest = clothCache.keys().next().value;
      if (oldest !== undefined) clothCache.delete(oldest);
    }
    const count = rows * cols;
    const initPos = new Float32Array(count * 3);
    const halfW = ((cols - 1) * spacing) * 0.5;
    const halfH = ((rows - 1) * spacing) * 0.5;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = (r * cols + c) * 3;
        initPos[idx] = c * spacing - halfW;
        initPos[idx + 1] = halfH - r * spacing;
        initPos[idx + 2] = 0;
      }
    }
    const indices = buildClothIndices(rows, cols);
    const uvs = buildClothUvs(rows, cols);
    const normals = new Float32Array(count * 3);
    computeClothNormals(initPos, indices, normals);
    const initState: ClothMeshState = {
      frameIndex: 0,
      timeSec: 0,
      rows,
      cols,
      positions: initPos,
      prevPositions: new Float32Array(initPos),
      normals,
      uvs,
      indices,
      stateHash: computeClothHash(0, 0, initPos),
    };
    entry = {
      signature,
      snapshots: new Map([[0, initState]]),
    };
    clothCache.set(signature, entry);
  }

  const exact = entry.snapshots.get(clampedFrame);
  if (exact) return cloneClothState(exact);

  let startFrame = 0;
  for (const kf of entry.snapshots.keys()) {
    if (kf <= clampedFrame && kf > startFrame) startFrame = kf;
  }

  const startState = entry.snapshots.get(startFrame)!;
  const pos = new Float32Array(startState.positions);
  const prev = new Float32Array(startState.prevPositions);
  const indices = startState.indices;
  const uvs = startState.uvs;
  const normals = new Float32Array(pos.length);

  const pinned = new Set<number>(
    cfg.pinIndices.length > 0 ? cfg.pinIndices : [0, cols - 1]
  );
  const gravityY = cfg.gravityY ?? -580;
  const damping = Math.max(0.8, Math.min(0.999, cfg.damping || 0.985));
  const stiffness = Math.max(0.1, Math.min(1, cfg.stiffness || 0.9));
  const diagLen = spacing * Math.SQRT2;
  const bendLen = spacing * 2;
  const substeps = 2;
  const subDt = dt / substeps;
  const dt2 = subDt * subDt;
  const count = rows * cols;

  for (let f = startFrame + 1; f <= clampedFrame; f++) {
    const rng = mulberry32((cfg.seed ^ Math.imul(f + 1, 0x9e3779b1)) >>> 0);
    const gustX = (rng() - 0.5) * cfg.turbulence * 2;
    const gustZ = (rng() - 0.5) * cfg.turbulence * 2.5;
    const timeSec = f * dt;

    for (let s = 0; s < substeps; s++) {
      for (let idx = 0; idx < count; idx++) {
        if (pinned.has(idx)) continue;
        const p3 = idx * 3;
        const vx = (pos[p3] - prev[p3]) * damping;
        const vy = (pos[p3 + 1] - prev[p3 + 1]) * damping;
        const vz = (pos[p3 + 2] - prev[p3 + 2]) * damping;

        prev[p3] = pos[p3];
        prev[p3 + 1] = pos[p3 + 1];
        prev[p3 + 2] = pos[p3 + 2];

        const wave = Math.sin(timeSec * 4.2 + idx * 0.37) * cfg.turbulence;
        const ax = cfg.wind[0] + gustX + wave * 0.35;
        const ay = gravityY + cfg.wind[1];
        const az = cfg.wind[2] + gustZ + wave;

        pos[p3] += vx + ax * dt2;
        pos[p3 + 1] += vy + ay * dt2;
        pos[p3 + 2] += vz + az * dt2;

        if (cfg.floorY !== undefined && pos[p3 + 1] < cfg.floorY) {
          pos[p3 + 1] = cfg.floorY;
        }
      }

      for (let iter = 0; iter < 5; iter++) {
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const idx = r * cols + c;
            if (c + 1 < cols) {
              satisfyDistanceConstraint(pos, idx, idx + 1, spacing, stiffness, pinned);
            }
            if (r + 1 < rows) {
              satisfyDistanceConstraint(pos, idx, idx + cols, spacing, stiffness, pinned);
            }
            if (r + 1 < rows && c + 1 < cols) {
              satisfyDistanceConstraint(pos, idx, idx + cols + 1, diagLen, stiffness * 0.75, pinned);
            }
            if (r + 1 < rows && c - 1 >= 0) {
              satisfyDistanceConstraint(pos, idx, idx + cols - 1, diagLen, stiffness * 0.75, pinned);
            }
            if (c + 2 < cols) {
              satisfyDistanceConstraint(pos, idx, idx + 2, bendLen, stiffness * 0.45, pinned);
            }
            if (r + 2 < rows) {
              satisfyDistanceConstraint(pos, idx, idx + cols * 2, bendLen, stiffness * 0.45, pinned);
            }
          }
        }
      }
    }

    if (f % CLOTH_SNAPSHOT_INTERVAL === 0) {
      const snapNormals = new Float32Array(pos.length);
      computeClothNormals(pos, indices, snapNormals);
      entry.snapshots.set(f, {
        frameIndex: f,
        timeSec,
        rows,
        cols,
        positions: new Float32Array(pos),
        prevPositions: new Float32Array(prev),
        normals: snapNormals,
        uvs,
        indices,
        stateHash: computeClothHash(f, timeSec, pos),
      });
    }
  }

  computeClothNormals(pos, indices, normals);
  const timeSec = clampedFrame * dt;
  return {
    frameIndex: clampedFrame,
    timeSec,
    rows,
    cols,
    positions: pos,
    prevPositions: prev,
    normals,
    uvs,
    indices,
    stateHash: computeClothHash(clampedFrame, timeSec, pos),
  };
}

export function clearClothSnapshotCache(): void {
  clothCache.clear();
}

export interface BakedClothTimeline {
  fps: number;
  totalFrames: number;
  rows: number;
  cols: number;
  positionsByFrame: Float32Array;
  normalsByFrame: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  stateHashes: string[];
}

export function bakeClothTimeline(
  cfg: ClothSimulationConfig,
  totalFrames: number,
  fps: number
): BakedClothTimeline {
  const safeFrames = Math.max(1, Math.floor(totalFrames));
  const safeFps = Math.max(1, fps);
  const first = simulateClothUpToFrame(cfg, 0, safeFps);
  const vertLen = first.positions.length;
  const positionsByFrame = new Float32Array(safeFrames * vertLen);
  const normalsByFrame = new Float32Array(safeFrames * vertLen);
  const stateHashes: string[] = new Array(safeFrames);

  positionsByFrame.set(first.positions, 0);
  normalsByFrame.set(first.normals, 0);
  stateHashes[0] = first.stateHash;

  for (let f = 1; f < safeFrames; f++) {
    const s = simulateClothUpToFrame(cfg, f, safeFps);
    positionsByFrame.set(s.positions, f * vertLen);
    normalsByFrame.set(s.normals, f * vertLen);
    stateHashes[f] = s.stateHash;
  }

  return {
    fps: safeFps,
    totalFrames: safeFrames,
    rows: first.rows,
    cols: first.cols,
    positionsByFrame,
    normalsByFrame,
    uvs: first.uvs,
    indices: first.indices,
    stateHashes,
  };
}

export function lookupBakedClothFrame(
  baked: BakedClothTimeline,
  frameIndex: number
): ClothMeshState {
  const f = Math.max(0, Math.min(baked.totalFrames - 1, Math.floor(frameIndex)));
  const vertLen = baked.rows * baked.cols * 3;
  const start = f * vertLen;
  const positions = baked.positionsByFrame.subarray(start, start + vertLen);
  const normals = baked.normalsByFrame.subarray(start, start + vertLen);
  const prevStart = Math.max(0, f - 1) * vertLen;
  const prevPositions = baked.positionsByFrame.subarray(prevStart, prevStart + vertLen);
  return {
    frameIndex: f,
    timeSec: f / baked.fps,
    rows: baked.rows,
    cols: baked.cols,
    positions,
    prevPositions,
    normals,
    uvs: baked.uvs,
    indices: baked.indices,
    stateHash: baked.stateHashes[f] ?? computeClothHash(f, f / baked.fps, positions),
  };
}
