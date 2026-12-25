import {
  mulberry32,
  sampleFluidVolumeVoxels,
  simulateFluidUpToFrame,
  simulatePhysicsUpToFrame,
} from '@kineta/physics';
import { evaluateEasing } from './easing';
import type {
  CameraRig,
  EvaluatedBoneState,
  EvaluatedCamera,
  EvaluatedCaptionState,
  EvaluatedEnvironment,
  EvaluatedFrame,
  EvaluatedGlyphState,
  EvaluatedLayer,
  EvaluatedParticle,
  EvaluatedVolumeVoxel,
  KeyframePropertyMap,
  KinetaLayer,
  KinetaProject,
  KinetaScene,
  LayerKeyframe,
  ParticleLayer,
  SkeletonBoneConfig,
  SkeletonConfig,
  Vec3,
  VolumeLayer,
  WordTimelineItem,
} from './types';

function mat4LocalFromTRS(pos: Vec3, rotDeg: Vec3, scale: Vec3): number[] {
  const rx = (rotDeg[0] * Math.PI) / 180;
  const ry = (rotDeg[1] * Math.PI) / 180;
  const rz = (rotDeg[2] * Math.PI) / 180;

  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  return [
    cy * cz * scale[0],
    cy * sz * scale[0],
    -sy * scale[0],
    0,
    (cz * sx * sy - cx * sz) * scale[1],
    (sz * sx * sy + cx * cz) * scale[1],
    cy * sx * scale[1],
    0,
    (cz * cx * sy + sx * sz) * scale[2],
    (sz * cx * sy - sx * cz) * scale[2],
    cx * cy * scale[2],
    0,
    pos[0],
    pos[1],
    pos[2],
    1,
  ];
}

function mat4Mul(a: number[], b: number[]): number[] {
  const out = new Array<number>(16).fill(0);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}

function extractTRSFromMat4(m: number[]): { position: Vec3; rotation: Vec3; scale: Vec3 } {
  const position: Vec3 = [m[12], m[13], m[14]];
  const sx = Math.hypot(m[0], m[1], m[2]) || 1;
  const sy = Math.hypot(m[4], m[5], m[6]) || 1;
  const sz = Math.hypot(m[8], m[9], m[10]) || 1;
  const scale: Vec3 = [sx, sy, sz];

  const r00 = m[0] / sx, r10 = m[1] / sx, r20 = m[2] / sx;
  const r21 = m[6] / sy;
  const r11 = m[5] / sy;
  const r22 = m[10] / sz;

  const syAngle = Math.max(-1, Math.min(1, -r20));
  const ry = Math.asin(syAngle);
  let rx = 0;
  let rz = 0;
  if (Math.abs(Math.cos(ry)) > 1e-5) {
    rx = Math.atan2(r21, r22);
    rz = Math.atan2(r10, r00);
  } else {
    rx = Math.atan2(-r11 === 0 ? 0 : m[8] / sz, r11);
    rz = 0;
    if (syAngle < 0) rx = -rx;
  }

  return {
    position,
    rotation: [(rx * 180) / Math.PI, (ry * 180) / Math.PI, (rz * 180) / Math.PI],
    scale,
  };
}

function transformPointMat4Arr(m: number[], p: Vec3): Vec3 {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function v3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function v3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function v3Scale(v: Vec3, s: number): Vec3 {
  return [v[0] * s, v[1] * s, v[2] * s];
}

function v3Cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function v3Norm(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function rotateDegVec3(v: Vec3, rotDeg: Vec3): Vec3 {
  const rx = (rotDeg[0] * Math.PI) / 180;
  const ry = (rotDeg[1] * Math.PI) / 180;
  const rz = (rotDeg[2] * Math.PI) / 180;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  const y1 = v[1] * cx - v[2] * sx;
  const z1 = v[1] * sx + v[2] * cx;
  const x2 = v[0] * cy + z1 * sy;
  const z2 = -v[0] * sy + z1 * cy;
  return [x2 * cz - y1 * sz, x2 * sz + y1 * cz, z2];
}

function parseHexColorRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length >= 6) {
    return [
      parseInt(clean.slice(0, 2), 16) || 245,
      parseInt(clean.slice(2, 4), 16) || 245,
      parseInt(clean.slice(4, 6), 16) || 240,
    ];
  }
  return [245, 245, 240];
}

function lerpHexColor(hexA: string, hexB: string, t: number): string {
  const [r1, g1, b1] = parseHexColorRgb(hexA);
  const [r2, g2, b2] = parseHexColorRgb(hexB);
  const r = Math.round(lerp(r1, r2, t)).toString(16).padStart(2, '0');
  const g = Math.round(lerp(g1, g2, t)).toString(16).padStart(2, '0');
  const b = Math.round(lerp(b1, b2, t)).toString(16).padStart(2, '0');
  return `#${r}${g}${b}`;
}

export function fnv1aHash64Hex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const p1 = (h1 >>> 0).toString(16).padStart(8, '0');
  const p2 = (h2 >>> 0).toString(16).padStart(8, '0');
  return `${p1}${p2}`;
}

function deterministicNoise1D(seed: number, x: number): number {
  const i0 = Math.floor(x);
  const f = x - i0;
  const u = f * f * (3 - 2 * f);

  const hash = (n: number): number => {
    let h = Math.imul(n ^ seed, 0x27d4eb2d);
    h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
    return ((h >>> 0) / 0xffffffff) * 2 - 1;
  };

  return lerp(hash(i0), hash(i0 + 1), u);
}

function interpolateProperty<K extends keyof KeyframePropertyMap>(
  keyframes: LayerKeyframe[] | undefined,
  timeSec: number,
  prop: K,
  fallback: NonNullable<KeyframePropertyMap[K]>,
  blendFn: (
    a: NonNullable<KeyframePropertyMap[K]>,
    b: NonNullable<KeyframePropertyMap[K]>,
    t: number
  ) => NonNullable<KeyframePropertyMap[K]>
): NonNullable<KeyframePropertyMap[K]> {
  if (!keyframes || keyframes.length === 0) return fallback;

  const relevant = keyframes
    .filter((kf) => kf.properties[prop] !== undefined)
    .sort((a, b) => a.timeSec - b.timeSec);

  if (relevant.length === 0) return fallback;

  const first = relevant[0];
  if (timeSec <= first.timeSec) {
    return first.properties[prop] as NonNullable<KeyframePropertyMap[K]>;
  }

  const last = relevant[relevant.length - 1];
  if (timeSec >= last.timeSec) {
    return last.properties[prop] as NonNullable<KeyframePropertyMap[K]>;
  }

  for (let i = 0; i < relevant.length - 1; i++) {
    const a = relevant[i];
    const b = relevant[i + 1];
    if (timeSec >= a.timeSec && timeSec <= b.timeSec) {
      const span = Math.max(1e-6, b.timeSec - a.timeSec);
      const rawProgress = (timeSec - a.timeSec) / span;
      const eased = evaluateEasing(rawProgress, b.easing ?? a.easing, span);
      return blendFn(
        a.properties[prop] as NonNullable<KeyframePropertyMap[K]>,
        b.properties[prop] as NonNullable<KeyframePropertyMap[K]>,
        eased
      );
    }
  }

  return fallback;
}

/**
 * Applies scene-level timeRemap freeze-frames (hitstops) & speed-ramps deterministically.
 */
export function remapSceneTime(scene: KinetaScene | undefined, wallTimeSec: number): number {
  const tr = scene?.timeRemap;
  if (!tr) return wallTimeSec;

  let t = wallTimeSec;
  if (tr.freezeFrames && tr.freezeFrames.length > 0) {
    const sorted = [...tr.freezeFrames].sort((a, b) => a.timeSec - b.timeSec);
    let frozenAccum = 0;
    for (const ff of sorted) {
      const triggerAt = ff.timeSec + frozenAccum;
      if (t >= triggerAt && t <= triggerAt + ff.durationSec) {
        t = ff.timeSec;
        frozenAccum = 0;
        break;
      } else if (t > triggerAt + ff.durationSec) {
        frozenAccum += ff.durationSec;
      }
    }
    if (frozenAccum > 0) {
      t -= frozenAccum;
    }
  }

  if (tr.speedCurve && tr.speedCurve.length > 0) {
    const pts = [...tr.speedCurve].sort((a, b) => a.timeSec - b.timeSec);
    let remapped = scene ? scene.startSec : 0;
    let cursor = remapped;
    let curSpeed = pts[0].timeSec <= cursor ? pts[0].speed : 1;
    for (const pt of pts) {
      if (pt.timeSec <= cursor) {
        curSpeed = pt.speed;
        continue;
      }
      if (t <= pt.timeSec) {
        remapped += Math.max(0, t - cursor) * curSpeed;
        cursor = t;
        break;
      }
      remapped += (pt.timeSec - cursor) * curSpeed;
      cursor = pt.timeSec;
      curSpeed = pt.speed;
    }
    if (t > cursor) {
      remapped += (t - cursor) * curSpeed;
    }
    return remapped;
  }

  return t;
}

function evaluateSkeletonBones(
  skeleton: SkeletonConfig | undefined,
  localTimeSec: number
): EvaluatedBoneState[] | undefined {
  if (!skeleton || skeleton.bones.length === 0) return undefined;
  const byId = new Map<string, SkeletonBoneConfig>();
  for (const b of skeleton.bones) byId.set(b.id, b);

  const heads = new Map<string, Vec3>();
  const tails = new Map<string, Vec3>();

  const resolveBone = (id: string, visiting = new Set<string>()): void => {
    if (heads.has(id) || visiting.has(id)) return;
    const b = byId.get(id);
    if (!b) return;
    visiting.add(id);
    let head: Vec3 = [...b.position];
    if (b.parentId && byId.has(b.parentId)) {
      resolveBone(b.parentId, visiting);
      head = v3Add(tails.get(b.parentId) ?? [0, 0, 0], b.position);
    }
    const tail = v3Add(head, rotateDegVec3([0, b.length, 0], b.rotation ?? [0, 0, 0]));
    heads.set(id, head);
    tails.set(id, tail);
  };
  for (const b of skeleton.bones) resolveBone(b.id);

  for (const ik of skeleton.ikTargets ?? []) {
    const chain: SkeletonBoneConfig[] = [];
    let curId: string | undefined = ik.endBoneId;
    while (curId && chain.length < ik.chainLength) {
      const b = byId.get(curId);
      if (!b) break;
      chain.unshift(b);
      curId = b.parentId;
    }
    if (chain.length < 2) continue;

    const targetPos = interpolateProperty(
      ik.keyframes,
      localTimeSec,
      'position',
      ik.targetPosition,
      lerpVec3
    );
    const pole = ik.poleVector ?? [0, 0, 1];

    if (chain.length === 2 && ik.solver !== 'fabrik') {
      const rootPos = heads.get(chain[0].id) ?? [0, 0, 0];
      const len1 = chain[0].length;
      const len2 = chain[1].length;
      const toTarget = v3Sub(targetPos, rootPos);
      const rawDist = Math.hypot(toTarget[0], toTarget[1], toTarget[2]);
      const d = Math.max(Math.abs(len1 - len2) + 0.01, Math.min(len1 + len2 - 0.01, rawDist || 0.01));
      const fwd = rawDist > 1e-5 ? v3Scale(toTarget, 1 / rawDist) : ([0, 1, 0] as Vec3);
      const pDot = pole[0] * fwd[0] + pole[1] * fwd[1] + pole[2] * fwd[2];
      const proj = v3Sub(pole, v3Scale(fwd, pDot));
      const pLen = Math.hypot(proj[0], proj[1], proj[2]);
      const bend =
        pLen > 1e-4
          ? v3Scale(proj, 1 / pLen)
          : v3Norm(v3Cross(fwd, Math.abs(fwd[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
      const cosA = Math.max(-1, Math.min(1, (len1 * len1 + d * d - len2 * len2) / Math.max(1e-6, 2 * len1 * d)));
      const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
      const midPos = v3Add(rootPos, v3Add(v3Scale(fwd, len1 * cosA), v3Scale(bend, len1 * sinA)));
      const endPos = v3Add(rootPos, v3Scale(fwd, d));
      heads.set(chain[0].id, rootPos);
      tails.set(chain[0].id, midPos);
      heads.set(chain[1].id, midPos);
      tails.set(chain[1].id, endPos);
    } else {
      const joints: Vec3[] = [heads.get(chain[0].id) ?? [0, 0, 0]];
      const lens: number[] = [];
      for (const b of chain) {
        joints.push(tails.get(b.id) ?? [0, 0, 0]);
        lens.push(b.length);
      }
      const rootFixed: Vec3 = [...joints[0]];
      for (let it = 0; it < 12; it++) {
        joints[joints.length - 1] = [...targetPos];
        for (let i = joints.length - 2; i >= 0; i--) {
          joints[i] = v3Add(joints[i + 1], v3Scale(v3Norm(v3Sub(joints[i], joints[i + 1])), lens[i]));
        }
        joints[0] = [...rootFixed];
        for (let i = 0; i < joints.length - 1; i++) {
          joints[i + 1] = v3Add(joints[i], v3Scale(v3Norm(v3Sub(joints[i + 1], joints[i])), lens[i]));
        }
      }
      for (let i = 0; i < chain.length; i++) {
        heads.set(chain[i].id, joints[i]);
        tails.set(chain[i].id, joints[i + 1]);
      }
    }
  }

  return skeleton.bones.map((b) => {
    const head = heads.get(b.id) ?? [...b.position];
    const tail = tails.get(b.id) ?? [head[0], head[1] + b.length, head[2]];
    const dir = v3Norm(v3Sub(tail, head));
    const right = v3Norm(v3Cross(dir, Math.abs(dir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
    const fwd = v3Cross(right, dir);
    return {
      id: b.id,
      parentId: b.parentId,
      worldHead: head,
      worldTail: tail,
      radius: b.radius ?? 8,
      color: b.color ?? '#CBD5E1',
      worldMatrix: [
        right[0], right[1], right[2], 0,
        dir[0], dir[1], dir[2], 0,
        fwd[0], fwd[1], fwd[2], 0,
        head[0], head[1], head[2], 1,
      ],
    };
  });
}

function evaluateVolumeVoxels(
  layer: VolumeLayer | ParticleLayer,
  worldOrigin: Vec3,
  frameIndex: number,
  fps: number
): { voxels: EvaluatedVolumeVoxel[]; stateHash: string } {
  const isVol = layer.kind === 'volume';
  const preset = isVol
    ? layer.preset
    : layer.preset === 'gas-plume'
    ? 'steam'
    : 'smoke';
  const cfg = {
    id: layer.id,
    preset,
    gridSize: layer.gridSize ?? 42,
    boundsSize: layer.boundsSize ?? ([240, 320, 160] as Vec3),
    nozzlePosition: isVol ? (layer.nozzlePosition ?? [0, -110, 0]) : [0, -100, 0] as Vec3,
    nozzleRadius: isVol ? (layer.nozzleRadius ?? 28) : 24,
    velocity: isVol ? (layer.velocity ?? [0, 120, 0]) : (layer.wind ?? [0, 110, 0]),
    buoyancy: layer.buoyancy ?? (preset === 'fire' ? 2.6 : 1.4),
    vorticity: layer.vorticity ?? 2.2,
    dissipation: layer.dissipation ?? (preset === 'fire' ? 0.94 : 0.97),
    temperature: isVol ? (layer.temperature ?? (preset === 'fire' ? 1.8 : 0.9)) : 0.85,
    colorCore: isVol ? layer.colorCore : layer.colorStart,
    colorMid: isVol ? layer.colorMid : layer.colorStart,
    colorSmoke: isVol ? layer.colorSmoke : layer.colorEnd,
    seed: layer.seed,
  };
  const sim = simulateFluidUpToFrame(cfg, frameIndex, fps);
  const voxels = sampleFluidVolumeVoxels(sim, cfg, worldOrigin, 280);
  return { voxels, stateHash: sim.stateHash };
}

function evaluateBeatPulse(project: KinetaProject, timeSec: number, decaySec: number): number {
  const tracks = [...(project.audioTracks ?? []), ...(project.audio ?? [])];
  let bestPulse = 0;
  for (const track of tracks) {
    if (!track.bpm || track.bpm <= 0) continue;
    const offset = track.beatOffsetSec ?? 0;
    const localT = timeSec - track.startSec - offset;
    if (localT < 0) continue;
    const period = 60 / track.bpm;
    const sinceBeat = localT % period;
    const pulse = Math.exp(-sinceBeat / Math.max(0.03, decaySec));
    if (pulse > bestPulse) bestPulse = pulse;
  }
  return bestPulse;
}

function evaluateWordPopPulse(
  words: WordTimelineItem[],
  timeSec: number,
  decaySec: number
): number {
  let best = 0;
  for (const w of words) {
    if (timeSec < w.startSec) continue;
    const dt = timeSec - w.startSec;
    if (dt > decaySec * 4) continue;
    const emphasisMult = w.emphasis === 'alert' ? 1.35 : w.emphasis === 'highlight' ? 1.15 : 1.0;
    const pulse = Math.exp(-dt / Math.max(0.03, decaySec)) * emphasisMult;
    if (pulse > best) best = pulse;
  }
  return Math.min(1.5, best);
}

function evaluateCameraRig(
  rig: CameraRig,
  timeSec: number,
  layerPositions: Map<string, Vec3>,
  reactiveShakeBoost: number
): EvaluatedCamera {
  const kfs = rig.keyframes;
  let position = interpolateProperty(kfs, timeSec, 'position', rig.position, lerpVec3);
  let target = interpolateProperty(kfs, timeSec, 'target', rig.target, lerpVec3);
  let fov = interpolateProperty(kfs, timeSec, 'fov', rig.fov, lerp);

  const rigMode = rig.rigMode ?? 'free';
  if (rigMode === 'orbit') {
    const degPerSec = rig.orbitSpeedDegPerSec ?? 16;
    const theta = ((degPerSec * timeSec) * Math.PI) / 180;
    const dx = position[0] - target[0];
    const dz = position[2] - target[2];
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    position = [
      target[0] + dx * cosT + dz * sinT,
      position[1],
      target[2] - dx * sinT + dz * cosT,
    ];
  } else if (rigMode === 'followLayer' && rig.followLayerId) {
    const tracked = layerPositions.get(rig.followLayerId);
    if (tracked) {
      const offset: Vec3 = [
        position[0] - target[0],
        position[1] - target[1],
        position[2] - target[2],
      ];
      target = [...tracked];
      position = [
        tracked[0] + offset[0],
        tracked[1] + offset[1],
        tracked[2] + offset[2],
      ];
    }
  } else if (rigMode === 'dollyZoom') {
    const dx = position[0] - target[0];
    const dy = position[1] - target[1];
    const dz = position[2] - target[2];
    const baseDist = Math.max(80, Math.hypot(dx, dy, dz));
    const zoomFactor = 1 + 0.35 * Math.sin(timeSec * 0.8);
    const newDist = baseDist * zoomFactor;
    const halfFovRad = (fov * Math.PI) / 360;
    const frustumHalfHeight = Math.tan(halfFovRad) * baseDist;
    fov = Math.max(12, Math.min(110, (Math.atan(frustumHalfHeight / newDist) * 360) / Math.PI));
    const scale = newDist / baseDist;
    position = [
      target[0] + dx * scale,
      target[1] + dy * scale,
      target[2] + dz * scale,
    ];
  }

  const baseDof = rig.dof ?? {
    enabled: false,
    focalDistance: 800,
    aperture: 0,
    maxBlur: 12,
  };

  const focalDistance = interpolateProperty(
    kfs,
    timeSec,
    'focalDistance',
    baseDof.focalDistance,
    lerp
  );
  const aperture = interpolateProperty(kfs, timeSec, 'aperture', baseDof.aperture, lerp);

  let shakeOffset: Vec3 = [0, 0, 0];
  const amp = (rig.shake?.enabled ? rig.shake.amplitude : 0) + reactiveShakeBoost;
  if (amp > 0.001) {
    const freq = rig.shake?.frequency || 3.2;
    const seed = rig.shake?.seed || 42;
    shakeOffset = [
      deterministicNoise1D(seed + 11, timeSec * freq) * amp,
      deterministicNoise1D(seed + 37, timeSec * freq * 1.13) * amp,
      deterministicNoise1D(seed + 73, timeSec * freq * 0.87) * amp * 0.4,
    ];
  }

  return {
    position: [
      position[0] + shakeOffset[0],
      position[1] + shakeOffset[1],
      position[2] + shakeOffset[2],
    ],
    target,
    fov,
    near: rig.near ?? 10,
    far: rig.far ?? 8000,
    dof: {
      ...baseDof,
      focalDistance,
      aperture,
    },
    shakeOffset,
  };
}

function evaluateStaggeredText(
  layer: KinetaLayer,
  localTimeSec: number,
  textRevealOverride: number | undefined
): { reveal: number; glyphs: EvaluatedGlyphState[] | undefined } {
  if (layer.kind !== '2d' || !layer.text) {
    return { reveal: 1, glyphs: undefined };
  }

  const cfg = layer.text;
  const staggerBy = cfg.staggerBy ?? 'none';
  if (staggerBy === 'none') {
    const reveal = textRevealOverride ?? 1;
    return {
      reveal,
      glyphs: [
        {
          text: cfg.content,
          index: 0,
          progress: reveal,
          opacity: reveal,
          offsetY: (1 - reveal) * (cfg.staggerOffsetY ?? 18),
        },
      ],
    };
  }

  const tokens =
    staggerBy === 'word'
      ? cfg.content.split(/(\s+)/).filter((t) => t.length > 0)
      : Array.from(cfg.content);

  const delay = cfg.staggerDelaySec ?? 0.035;
  const dur = Math.max(0.05, cfg.staggerDurationSec ?? 0.45);
  const offsetYMax = cfg.staggerOffsetY ?? 22;

  let nonSpaceIdx = 0;
  const glyphs: EvaluatedGlyphState[] = tokens.map((token) => {
    const isSpace = /^\s+$/.test(token);
    const idx = isSpace ? nonSpaceIdx : nonSpaceIdx++;
    const startT = idx * delay;
    const raw =
      textRevealOverride !== undefined
        ? Math.min(1, Math.max(0, textRevealOverride * (tokens.length * 0.25 + 1) - idx * 0.12))
        : Math.min(1, Math.max(0, (localTimeSec - startT) / dur));
    const eased = evaluateEasing(raw, 'power4.out', dur);
    return {
      text: token,
      index: idx,
      progress: eased,
      opacity: isSpace ? 1 : eased,
      offsetY: isSpace ? 0 : (1 - eased) * offsetYMax,
    };
  });

  const avg =
    glyphs.length > 0
      ? glyphs.reduce((sum, g) => sum + g.progress, 0) / glyphs.length
      : 1;

  return { reveal: avg, glyphs };
}

function evaluateParticles(
  layer: ParticleLayer,
  emitterWorldPos: Vec3,
  localTimeSec: number
): EvaluatedParticle[] {
  const maxP = Math.max(1, Math.min(500, Math.floor(layer.maxParticles)));
  const emitRate = Math.max(0.5, layer.emitRate);
  const lifetime = Math.max(0.1, layer.lifetimeSec);
  const gravScale =
    layer.gravityScale ??
    (layer.preset === 'smoke' || layer.preset === 'gas-plume'
      ? -0.22
      : layer.preset === 'rain'
      ? 1.4
      : 0.65);
  const wind = layer.wind ?? [0, 0, 0];
  const baseGravity = -520 * gravScale;

  const totalEmitted = Math.floor(localTimeSec * emitRate) + 1;
  const startIdx = Math.max(0, totalEmitted - maxP);
  const out: EvaluatedParticle[] = [];

  for (let i = startIdx; i < totalEmitted; i++) {
    const spawnSec = i / emitRate;
    const age = localTimeSec - spawnSec;
    if (age < 0 || age > lifetime) continue;

    const ageNorm = age / lifetime;
    const rng = mulberry32((layer.seed ^ Math.imul(i + 1, 0x9e3779b1)) >>> 0);
    const u1 = rng();
    const u2 = rng();
    const u3 = rng();
    const u4 = rng();

    let vx = (u1 - 0.5) * 160;
    let vy = 120 + u2 * 180;
    let vz = (u3 - 0.5) * 160;
    let ox = (u4 - 0.5) * 18;
    let oy = 0;
    let oz = (rng() - 0.5) * 18;
    let size = 6 + u4 * 6;

    switch (layer.preset) {
      case 'sparks':
        vx = (u1 - 0.5) * 320;
        vy = 140 + u2 * 260;
        vz = (u3 - 0.5) * 260;
        size = (5 + u4 * 5) * (1 - ageNorm * 0.55);
        break;
      case 'smoke':
      case 'gas-plume':
        vx = (u1 - 0.5) * 70;
        vy = 90 + u2 * 110;
        vz = (u3 - 0.5) * 70;
        size = (16 + u4 * 18) * (0.65 + ageNorm * 1.45);
        break;
      case 'confetti':
        vx = (u1 - 0.5) * 240;
        vy = 180 + u2 * 220;
        vz = (u3 - 0.5) * 220;
        size = 8 + u4 * 6;
        break;
      case 'shockwave': {
        const ang = u1 * Math.PI * 2;
        const speed = 260 + u2 * 80;
        vx = Math.cos(ang) * speed;
        vy = (u3 - 0.5) * 24;
        vz = Math.sin(ang) * speed;
        size = 10 + ageNorm * 16;
        break;
      }
      case 'data-stream':
        ox = (u1 - 0.5) * 420;
        oy = -220;
        oz = (u3 - 0.5) * 260;
        vx = 0;
        vy = 260 + u2 * 180;
        vz = 0;
        size = 5 + u4 * 4;
        break;
      case 'rain':
        ox = (u1 - 0.5) * 900;
        oy = 420;
        oz = (u3 - 0.5) * 600;
        vx = wind[0] * 0.4;
        vy = -540 - u2 * 240;
        vz = wind[2] * 0.4;
        size = 4 + u4 * 3;
        break;
    }

    const px = emitterWorldPos[0] + ox + vx * age + 0.5 * wind[0] * age * age;
    const py = emitterWorldPos[1] + oy + vy * age + 0.5 * (baseGravity + wind[1]) * age * age;
    const pz = emitterWorldPos[2] + oz + vz * age + 0.5 * wind[2] * age * age;

    const fadeIn = Math.min(1, ageNorm / 0.12);
    const fadeOut = Math.max(0, 1 - Math.max(0, (ageNorm - 0.45) / 0.55));
    const opacity = clamp01(fadeIn * fadeOut);

    out.push({
      id: i,
      position: [px, py, pz],
      velocity: [vx + wind[0] * age, vy + (baseGravity + wind[1]) * age, vz + wind[2] * age],
      ageNorm,
      size: Math.max(1.5, size),
      opacity,
      colorHex: lerpHexColor(layer.colorStart, layer.colorEnd, ageNorm),
      rotationDeg: ((u1 * 360 + age * (layer.preset === 'confetti' ? 280 : 60)) % 360),
    });
  }

  return out;
}

function evaluateActiveCaption(
  project: KinetaProject,
  timeSec: number
): EvaluatedCaptionState | undefined {
  const timeline = project.captions?.wordTimeline ?? project.wordTimeline;
  if (!timeline || timeline.length === 0) return undefined;
  if (project.captions?.enabled === false) return undefined;

  const style = project.captions?.style ?? 'word-pop-stroke';
  const activeIdx = timeline.findIndex((w) => timeSec >= w.startSec && timeSec <= w.endSec);
  if (activeIdx < 0) return undefined;

  const chunkStart =
    style === 'word-pop-stroke' ? Math.floor(activeIdx / 2) * 2 : Math.max(0, activeIdx - 2);
  const chunkEnd =
    style === 'word-pop-stroke'
      ? Math.min(timeline.length, chunkStart + 2)
      : Math.min(timeline.length, chunkStart + 5);
  const slice = timeline.slice(chunkStart, chunkEnd);

  return {
    style,
    positionY: project.captions?.positionY ?? 0.84,
    fontSize: project.captions?.fontSize ?? 46,
    highlightColor: project.captions?.highlightColor ?? '#E2E4E9',
    alertColor: project.captions?.alertColor ?? '#F59E0B',
    words: slice.map((w) => {
      const isActive = timeSec >= w.startSec && timeSec <= w.endSec;
      let popScale = 1;
      if (isActive) {
        const progress = clamp01((timeSec - w.startSec) / 0.16);
        const eased = evaluateEasing(progress, 'back.out', 0.16);
        popScale = 0.88 + 0.28 * eased;
      }
      return {
        word: w.word,
        active: isActive,
        popScale,
        emphasis: w.emphasis ?? 'normal',
      };
    }),
  };
}

export function evaluateSceneFrame(
  project: KinetaProject,
  frameIndex: number,
  subframeOffset = 0
): EvaluatedFrame {
  const fps = Math.max(1, project.canvas.fps);
  const totalFrames = Math.max(1, Math.round(project.canvas.durationSeconds * fps));
  const clampedFrame = Math.min(totalFrames - 1, Math.max(0, frameIndex));
  const wallTimeSec = (clampedFrame + subframeOffset) / fps;

  const activeScene =
    project.scenes.find((s) => wallTimeSec >= s.startSec && wallTimeSec <= s.endSec) ??
    project.scenes[0];

  const timeSec = remapSceneTime(activeScene, wallTimeSec);
  const effectiveFrame = Math.max(0, Math.round(timeSec * fps));

  const lights = activeScene?.lights ?? project.lights;
  const backgroundColor = activeScene?.backgroundColor ?? project.canvas.backgroundColor;

  const envCfg = activeScene?.environment ?? project.environment;
  const environment: EvaluatedEnvironment = {
    skyTopColor: envCfg?.skyTopColor ?? backgroundColor,
    skyBottomColor: envCfg?.skyBottomColor ?? backgroundColor,
    sunDirection: envCfg?.sunDirection ?? [0.45, 0.72, 0.52],
    sunColor: envCfg?.sunColor ?? '#FFF2D6',
    fog: envCfg?.fog ?? {
      enabled: false,
      color: backgroundColor,
      near: 400,
      far: 2000,
    },
    bloom: envCfg?.bloom ?? {
      enabled: false,
      threshold: 0.72,
      intensity: 0.45,
    },
    godRays: envCfg?.godRays ?? {
      enabled: false,
      intensity: 0.55,
      decay: 0.94,
      density: 0.85,
      samples: 24,
    },
    reflections: envCfg?.reflections ?? {
      enabled: false,
      planeY: -120,
      intensity: 0.4,
      roughness: 0.15,
    },
    postProcess: envCfg?.postProcess ?? {
      toneMapping: 'none',
      exposure: 1,
      contrast: 1,
      saturation: 1,
      chromaticAberration: 0,
      vignette: 0,
      filmGrain: 0,
      letterboxAspect: 0,
    },
  };

  const physicsSnapshot = project.physics?.enabled
    ? simulatePhysicsUpToFrame(project, effectiveFrame)
    : undefined;

  const words = project.captions?.wordTimeline ?? project.wordTimeline ?? [];
  const bindings = project.reactiveBindings ?? [];

  let reactiveShakeBoost = 0;

  for (const b of bindings) {
    if (b.property !== 'cameraShake') continue;
    const decay = b.decaySec ?? 0.22;
    const pulse =
      b.source === 'beat'
        ? evaluateBeatPulse(project, timeSec, decay)
        : evaluateWordPopPulse(words, timeSec, decay);
    reactiveShakeBoost += pulse * b.strength;
  }

  interface LocalLayerEval {
    layer: KinetaLayer;
    active: boolean;
    localTimeSec: number;
    normalizedTime: number;
    localPosition: Vec3;
    localRotation: Vec3;
    localScale: Vec3;
    localMatrix: number[];
    opacity: number;
    blur: number;
    emissiveIntensityOverride?: number;
    textRevealOverride?: number;
    trimStart?: number;
    trimEnd?: number;
    trimOffset?: number;
    morphProgress?: number;
    blendshapes?: Record<string, number>;
    evaluatedBones?: EvaluatedBoneState[];
    chartProgress?: number;
    codeRevealProgress?: number;
  }

  const localById = new Map<string, LocalLayerEval>();
  const sceneLayers = activeScene?.layers ?? [];

  for (const layer of sceneLayers) {
    const inTime = timeSec >= layer.startSec && timeSec <= layer.endSec;
    const active = layer.visible !== false && inTime;
    const localTimeSec = timeSec - layer.startSec;
    const layerSpan = Math.max(1e-6, layer.endSec - layer.startSec);
    const normalizedTime = localTimeSec / layerSpan;

    const kfs = layer.keyframes;
    let position = interpolateProperty(kfs, timeSec, 'position', layer.transform.position, lerpVec3);
    let rotation = interpolateProperty(kfs, timeSec, 'rotation', layer.transform.rotation, lerpVec3);
    let scale = interpolateProperty(kfs, timeSec, 'scale', layer.transform.scale, lerpVec3);
    let opacity = interpolateProperty(kfs, timeSec, 'opacity', layer.opacity ?? 1, lerp);
    const blur = interpolateProperty(kfs, timeSec, 'blur', 0, lerp);
    const hasTextRevealKf = kfs?.some((k) => k.properties.textReveal !== undefined);
    const textRevealOverride = hasTextRevealKf
      ? interpolateProperty(kfs, timeSec, 'textReveal', 1, lerp)
      : undefined;
    let emissiveIntensityOverride = kfs?.some((k) => k.properties.emissiveIntensity !== undefined)
      ? interpolateProperty(
          kfs,
          timeSec,
          'emissiveIntensity',
          layer.kind === '3d' ? layer.material.emissiveIntensity ?? 0 : 0,
          lerp
        )
      : undefined;

    const trimStart =
      layer.kind === '2d' && layer.vector
        ? interpolateProperty(kfs, timeSec, 'trimStart', layer.vector.trimStart ?? 0, lerp)
        : undefined;
    const trimEnd =
      layer.kind === '2d' && layer.vector
        ? interpolateProperty(kfs, timeSec, 'trimEnd', layer.vector.trimEnd ?? 1, lerp)
        : undefined;
    const trimOffset =
      layer.kind === '2d' && layer.vector
        ? interpolateProperty(kfs, timeSec, 'trimOffset', layer.vector.trimOffset ?? 0, lerp)
        : undefined;
    const morphProgress =
      layer.kind === '2d' && layer.vector
        ? interpolateProperty(kfs, timeSec, 'morphProgress', layer.vector.morphProgress ?? 0, lerp)
        : undefined;

    const physBody = physicsSnapshot?.bodies[layer.id];
    if (physBody && (physBody.bodyType === 'dynamic' || physBody.bodyType === 'kinematic')) {
      position = [physBody.position[0], physBody.position[1], physBody.position[2]];
      rotation = [physBody.rotation[0], physBody.rotation[1], physBody.rotation[2]];
    }

    for (const binding of bindings) {
      if (binding.targetLayerId !== layer.id || binding.property === 'cameraShake') continue;
      const decay = binding.decaySec ?? 0.24;
      const pulse =
        binding.source === 'beat'
          ? evaluateBeatPulse(project, timeSec, decay)
          : evaluateWordPopPulse(words, timeSec, decay);
      const boost = pulse * binding.strength;
      if (binding.property === 'scale') {
        scale = [scale[0] + boost, scale[1] + boost, scale[2] + boost];
      } else if (binding.property === 'opacity') {
        opacity = clamp01(opacity + boost);
      } else if (binding.property === 'emissiveIntensity') {
        const baseEm =
          emissiveIntensityOverride ??
          (layer.kind === '3d' ? layer.material.emissiveIntensity ?? 0 : 0);
        emissiveIntensityOverride = Math.max(0, baseEm + boost);
      }
    }

    const evaluatedBones =
      layer.kind === '3d' || layer.kind === '2.7d'
        ? evaluateSkeletonBones(layer.skeleton, localTimeSec)
        : undefined;

    const blendshapes =
      layer.kind === '3d' || layer.kind === '2.7d' ? layer.blendshapes : undefined;

    const chartProgress =
      layer.kind === '2d' && layer.chart
        ? layer.chart.animateProgress ??
          evaluateEasing(clamp01(localTimeSec / 1.15), 'power4.out', 1.15)
        : undefined;

    const codeRevealProgress =
      layer.kind === '2d' && layer.codeBlock
        ? layer.codeBlock.revealProgress ?? clamp01(localTimeSec / 1.4)
        : undefined;

    localById.set(layer.id, {
      layer,
      active,
      localTimeSec,
      normalizedTime,
      localPosition: position,
      localRotation: rotation,
      localScale: scale,
      localMatrix: mat4LocalFromTRS(position, rotation, scale),
      opacity: clamp01(opacity),
      blur: Math.max(0, blur),
      emissiveIntensityOverride,
      textRevealOverride,
      trimStart,
      trimEnd,
      trimOffset,
      morphProgress,
      blendshapes,
      evaluatedBones,
      chartProgress,
      codeRevealProgress,
    });
  }

  const worldMatrixById = new Map<string, number[]>();
  const resolveState = new Map<string, 'visiting' | 'done'>();

  const resolveWorldMatrix = (id: string): number[] | undefined => {
    const existing = worldMatrixById.get(id);
    if (existing) return existing;
    const entry = localById.get(id);
    if (!entry) return undefined;

    if (resolveState.get(id) === 'visiting') {
      return entry.localMatrix;
    }
    resolveState.set(id, 'visiting');

    let worldMatrix = entry.localMatrix;
    const pid = entry.layer.parentId;
    if (pid && pid !== id && localById.has(pid)) {
      const parentWorld = resolveWorldMatrix(pid);
      if (parentWorld) {
        worldMatrix = mat4Mul(parentWorld, entry.localMatrix);
      }
    }

    resolveState.set(id, 'done');
    worldMatrixById.set(id, worldMatrix);
    return worldMatrix;
  };

  for (const layer of sceneLayers) {
    resolveWorldMatrix(layer.id);
  }

  const preLayers: Array<{
    layer: KinetaLayer;
    localTimeSec: number;
    normalizedTime: number;
    position: Vec3;
    rotation: Vec3;
    scale: Vec3;
    worldMatrix: number[];
    opacity: number;
    blur: number;
    emissiveIntensityOverride?: number;
    textRevealOverride?: number;
    trimStart?: number;
    trimEnd?: number;
    trimOffset?: number;
    morphProgress?: number;
    blendshapes?: Record<string, number>;
    evaluatedBones?: EvaluatedBoneState[];
    particles?: EvaluatedParticle[];
    volumeVoxels?: EvaluatedVolumeVoxel[];
    volumeHash?: string;
    chartProgress?: number;
    codeRevealProgress?: number;
  }> = [];

  const layerPositions = new Map<string, Vec3>();
  for (const layer of sceneLayers) {
    const entry = localById.get(layer.id);
    const worldMatrix = worldMatrixById.get(layer.id);
    if (!entry || !worldMatrix) continue;

    const worldTRS = layer.parentId
      ? extractTRSFromMat4(worldMatrix)
      : {
          position: entry.localPosition,
          rotation: entry.localRotation,
          scale: entry.localScale,
        };

    layerPositions.set(layer.id, worldTRS.position);
    if (!entry.active) continue;

    let particles: EvaluatedParticle[] | undefined;
    let volumeVoxels: EvaluatedVolumeVoxel[] | undefined;
    let volumeHash: string | undefined;

    if (layer.kind === 'particles') {
      if (layer.mode === 'volumetricGrid') {
        const vol = evaluateVolumeVoxels(
          layer,
          worldTRS.position,
          Math.max(0, Math.round(entry.localTimeSec * fps)),
          fps
        );
        volumeVoxels = vol.voxels;
        volumeHash = vol.stateHash;
      } else {
        const emitterOrigin = transformPointMat4Arr(worldMatrix, layer.emitterPosition);
        particles = evaluateParticles(layer, emitterOrigin, entry.localTimeSec);
      }
    } else if (layer.kind === 'volume') {
      const vol = evaluateVolumeVoxels(
        layer,
        worldTRS.position,
        Math.max(0, Math.round(entry.localTimeSec * fps)),
        fps
      );
      volumeVoxels = vol.voxels;
      volumeHash = vol.stateHash;
    }

    preLayers.push({
      layer,
      localTimeSec: entry.localTimeSec,
      normalizedTime: entry.normalizedTime,
      position: worldTRS.position,
      rotation: worldTRS.rotation,
      scale: worldTRS.scale,
      worldMatrix,
      opacity: entry.opacity,
      blur: entry.blur,
      emissiveIntensityOverride: entry.emissiveIntensityOverride,
      textRevealOverride: entry.textRevealOverride,
      trimStart: entry.trimStart,
      trimEnd: entry.trimEnd,
      trimOffset: entry.trimOffset,
      morphProgress: entry.morphProgress,
      blendshapes: entry.blendshapes,
      evaluatedBones: entry.evaluatedBones,
      particles,
      volumeVoxels,
      volumeHash,
      chartProgress: entry.chartProgress,
      codeRevealProgress: entry.codeRevealProgress,
    });
  }

  const cameraRig = activeScene?.camera ?? project.camera;
  const camera = evaluateCameraRig(cameraRig, timeSec, layerPositions, reactiveShakeBoost);

  const activeLayers: EvaluatedLayer[] = preLayers.map((item) => {
    const { reveal, glyphs } = evaluateStaggeredText(
      item.layer,
      item.localTimeSec,
      item.textRevealOverride
    );

    const dx = item.position[0] - camera.position[0];
    const dy = item.position[1] - camera.position[1];
    const dz = item.position[2] - camera.position[2];
    const cameraDistance = Math.sqrt(dx * dx + dy * dy + dz * dz);

    return {
      id: item.layer.id,
      name: item.layer.name,
      kind: item.layer.kind,
      layer: item.layer,
      localTimeSec: item.localTimeSec,
      normalizedTime: item.normalizedTime,
      position: item.position,
      rotation: item.rotation,
      scale: item.scale,
      worldMatrix: item.worldMatrix,
      opacity: item.opacity,
      blur: item.blur,
      emissiveIntensityOverride: item.emissiveIntensityOverride,
      textReveal: reveal,
      trimStart: item.trimStart,
      trimEnd: item.trimEnd,
      trimOffset: item.trimOffset,
      morphProgress: item.morphProgress,
      blendshapes: item.blendshapes,
      glyphs,
      particles: item.particles,
      evaluatedBones: item.evaluatedBones,
      volumeVoxels: item.volumeVoxels,
      volumeHash: item.volumeHash,
      chartProgress: item.chartProgress,
      codeRevealProgress: item.codeRevealProgress,
      cameraDistance,
    };
  });

  activeLayers.sort((a, b) => b.cameraDistance - a.cameraDistance);

  const activeMarkers: EvaluatedFrame['activeMarkers'] = [];
  for (const track of [...(project.audioTracks ?? []), ...(project.audio ?? [])]) {
    for (const marker of track.markers ?? []) {
      const absMarkerTime = track.startSec + marker.timeSec;
      const dist = Math.abs(timeSec - absMarkerTime);
      if (dist <= 0.16) {
        activeMarkers.push({
          trackId: track.id,
          label: marker.label,
          word: marker.word,
          intensity: (marker.intensity ?? 1) * (1 - dist / 0.16),
        });
      }
    }
  }

  const activeCaption = evaluateActiveCaption(project, timeSec);

  const hashPayload = JSON.stringify({
    w: project.canvas.width,
    h: project.canvas.height,
    rt: Math.round(timeSec * 10000),
    bg: backgroundColor,
    env: environment,
    cam: camera,
    lights,
    phys: physicsSnapshot?.stateHash,
    cap: activeCaption,
    layers: activeLayers.map((l) => ({
      id: l.id,
      pid: l.layer.parentId,
      pos: l.position.map((v) => Math.round(v * 1000)),
      rot: l.rotation.map((v) => Math.round(v * 1000)),
      scl: l.scale.map((v) => Math.round(v * 1000)),
      wm: l.worldMatrix.map((v) => Math.round(v * 1000)),
      op: Math.round(l.opacity * 1000),
      bl: Math.round(l.blur * 100),
      tr: Math.round(l.textReveal * 1000),
      ts: l.trimStart,
      te: l.trimEnd,
      mp: l.morphProgress,
      em: l.emissiveIntensityOverride,
      pc: l.particles?.length ?? 0,
      vh: l.volumeHash,
      bn: l.evaluatedBones?.map((b) => b.worldTail.map((v) => Math.round(v * 100))),
      cp: l.chartProgress !== undefined ? Math.round(l.chartProgress * 1000) : undefined,
      cr: l.codeRevealProgress !== undefined ? Math.round(l.codeRevealProgress * 1000) : undefined,
    })),
  });

  return {
    frameIndex: clampedFrame,
    timeSec: wallTimeSec,
    remappedTimeSec: timeSec,
    fps,
    width: project.canvas.width,
    height: project.canvas.height,
    backgroundColor,
    environment,
    activeSceneId: activeScene?.id ?? 'default',
    activeSceneName: activeScene?.name ?? 'Main Scene',
    camera,
    lights,
    layers: activeLayers,
    activeMarkers,
    activeCaption,
    physicsHash: physicsSnapshot?.stateHash,
    contentHash: fnv1aHash64Hex(hashPayload),
  };
}

export function getTotalFrameCount(project: KinetaProject): number {
  return Math.max(1, Math.round(project.canvas.durationSeconds * project.canvas.fps));
}

export function formatTimecode(frameIndex: number, fps: number): string {
  const safeFps = Math.max(1, Math.round(fps));
  const totalSeconds = Math.floor(frameIndex / safeFps);
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  const frames = frameIndex % safeFps;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}:${String(frames).padStart(2, '0')}`;
}
