import { mulberry32, simulateClothUpToFrame } from '@kineta/physics';
import type {
  HeightNoiseConfig,
  Layer3D,
  Mesh3DType,
  ProceduralTextureConfig,
  ProceduralTextureType,
  Vec3,
} from '@kineta/schema';
import { resolveCachedOrInlineGltf } from './gltfLoader';

export type Mat4 = Float32Array;

export interface MeshGeometry {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  wireEdges: Uint32Array;
  uvs?: Float32Array;
  colors?: Float32Array;
}

export function vec3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vec3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

export function mat4Identity(): Mat4 {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

export function mat4Multiply(a: Mat4, b: Mat4): Mat4 {
  const out = new Float32Array(16);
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

export function mat4Perspective(fovDeg: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1 / Math.tan((fovDeg * Math.PI) / 360);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / Math.max(0.01, aspect);
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}

export function mat4Ortho(
  left: number,
  right: number,
  bottom: number,
  top: number,
  near: number,
  far: number
): Mat4 {
  const m = new Float32Array(16);
  const lr = 1 / (left - right);
  const bt = 1 / (bottom - top);
  const nf = 1 / (near - far);
  m[0] = -2 * lr;
  m[5] = -2 * bt;
  m[10] = 2 * nf;
  m[12] = (left + right) * lr;
  m[13] = (top + bottom) * bt;
  m[14] = (far + near) * nf;
  m[15] = 1;
  return m;
}

export function mat4LookAt(eye: Vec3, target: Vec3, up: Vec3 = [0, 1, 0]): Mat4 {
  const z = vec3Normalize(vec3Sub(eye, target));
  const x = vec3Normalize(vec3Cross(up, z));
  const y = vec3Cross(z, x);

  const m = new Float32Array(16);
  m[0] = x[0];
  m[1] = y[0];
  m[2] = z[0];
  m[3] = 0;

  m[4] = x[1];
  m[5] = y[1];
  m[6] = z[1];
  m[7] = 0;

  m[8] = x[2];
  m[9] = y[2];
  m[10] = z[2];
  m[11] = 0;

  m[12] = -vec3Dot(x, eye);
  m[13] = -vec3Dot(y, eye);
  m[14] = -vec3Dot(z, eye);
  m[15] = 1;
  return m;
}

/** Zero-allocation in-place 4x4 matrix multiplication (`out = a * b`). */
export function mat4MultiplyInto(out: Mat4, a: Mat4, b: Mat4): Mat4 {
  for (let col = 0; col < 4; col++) {
    const bc0 = b[col * 4 + 0];
    const bc1 = b[col * 4 + 1];
    const bc2 = b[col * 4 + 2];
    const bc3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * bc0 + a[4] * bc1 + a[8] * bc2 + a[12] * bc3;
    out[col * 4 + 1] = a[1] * bc0 + a[5] * bc1 + a[9] * bc2 + a[13] * bc3;
    out[col * 4 + 2] = a[2] * bc0 + a[6] * bc1 + a[10] * bc2 + a[14] * bc3;
    out[col * 4 + 3] = a[3] * bc0 + a[7] * bc1 + a[11] * bc2 + a[15] * bc3;
  }
  return out;
}

/** Zero-allocation in-place perspective matrix builder. */
export function mat4PerspectiveInto(
  out: Mat4,
  fovDeg: number,
  aspect: number,
  near: number,
  far: number
): Mat4 {
  const f = 1 / Math.tan((fovDeg * Math.PI) / 360);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / Math.max(0.01, aspect);
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

/** Zero-allocation in-place lookAt matrix builder. */
export function mat4LookAtInto(
  out: Mat4,
  eye: Vec3,
  target: Vec3,
  up: Vec3 = [0, 1, 0]
): Mat4 {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  const zLen = Math.hypot(zx, zy, zz) || 1;
  zx /= zLen;
  zy /= zLen;
  zz /= zLen;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xLen = Math.hypot(xx, xy, xz) || 1;
  xx /= xLen;
  xy /= xLen;
  xz /= xLen;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0;

  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0;

  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0;

  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

export function mat4FromTRS(pos: Vec3, rotDeg: Vec3, scale: Vec3): Mat4 {
  const rx = (rotDeg[0] * Math.PI) / 180;
  const ry = (rotDeg[1] * Math.PI) / 180;
  const rz = (rotDeg[2] * Math.PI) / 180;

  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  const m = new Float32Array(16);
  m[0] = cy * cz * scale[0];
  m[1] = cy * sz * scale[0];
  m[2] = -sy * scale[0];
  m[3] = 0;

  m[4] = (sy * sx * cz - cx * sz) * scale[1];
  m[5] = (sy * sx * sz + cx * cz) * scale[1];
  m[6] = cy * sx * scale[1];
  m[7] = 0;

  m[8] = (sy * cx * cz + sx * sz) * scale[2];
  m[9] = (sy * cx * sz - sx * cz) * scale[2];
  m[10] = cy * cx * scale[2];
  m[11] = 0;

  m[12] = pos[0];
  m[13] = pos[1];
  m[14] = pos[2];
  m[15] = 1;
  return m;
}

export function transformPointMat4(m: Float32Array, p: Vec3): Vec3 {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

export function transformNormalMat4(m: Float32Array, n: Vec3): Vec3 {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;

  const c10 = -(a01 * a22 - a02 * a21);
  const c11 = a00 * a22 - a02 * a20;
  const c12 = -(a00 * a21 - a01 * a20);

  const c20 = a01 * a12 - a02 * a11;
  const c21 = -(a00 * a12 - a02 * a10);
  const c22 = a00 * a11 - a01 * a10;

  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-8) {
    return vec3Normalize([
      a00 * n[0] + a01 * n[1] + a02 * n[2],
      a10 * n[0] + a11 * n[1] + a12 * n[2],
      a20 * n[0] + a21 * n[1] + a22 * n[2],
    ]);
  }
  const s = det < 0 ? -1 : 1;
  return vec3Normalize([
    (c00 * n[0] + c01 * n[1] + c02 * n[2]) * s,
    (c10 * n[0] + c11 * n[1] + c12 * n[2]) * s,
    (c20 * n[0] + c21 * n[1] + c22 * n[2]) * s,
  ]);
}

export interface ProjectedPoint {
  x: number;
  y: number;
  ndcZ: number;
  w: number;
  visible: boolean;
}

export function projectWorldPoint(
  point: Vec3,
  viewProj: Mat4,
  width: number,
  height: number
): ProjectedPoint {
  const x = point[0], y = point[1], z = point[2];
  const cx = viewProj[0] * x + viewProj[4] * y + viewProj[8] * z + viewProj[12];
  const cy = viewProj[1] * x + viewProj[5] * y + viewProj[9] * z + viewProj[13];
  const cz = viewProj[2] * x + viewProj[6] * y + viewProj[10] * z + viewProj[14];
  const cw = viewProj[3] * x + viewProj[7] * y + viewProj[11] * z + viewProj[15];

  if (cw <= 0.001) {
    return { x: 0, y: 0, ndcZ: 2, w: cw, visible: false };
  }

  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;

  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    ndcZ,
    w: cw,
    visible: ndcZ >= -1.2 && ndcZ <= 1.2,
  };
}

function parseColorRgb01(hex: string | undefined): [number, number, number] {
  const clean = (hex ?? '#E2E4E9').replace('#', '');
  if (clean.length >= 6) {
    const r = parseInt(clean.slice(0, 2), 16) / 255;
    const g = parseInt(clean.slice(2, 4), 16) / 255;
    const b = parseInt(clean.slice(4, 6), 16) / 255;
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return [0.89, 0.89, 0.91];
}

// ============================================================================
// Seeded 3D Procedural Noise & Textures (Cross-Backend Deterministic)
// ============================================================================

function hash3i(ix: number, iy: number, iz: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(iz, 2147483647) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return ((h >>> 0) % 100000) / 100000;
}

export function noise3D(x: number, y: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const n000 = hash3i(ix, iy, iz, seed);
  const n100 = hash3i(ix + 1, iy, iz, seed);
  const n010 = hash3i(ix, iy + 1, iz, seed);
  const n110 = hash3i(ix + 1, iy + 1, iz, seed);
  const n001 = hash3i(ix, iy, iz + 1, seed);
  const n101 = hash3i(ix + 1, iy, iz + 1, seed);
  const n011 = hash3i(ix, iy + 1, iz + 1, seed);
  const n111 = hash3i(ix + 1, iy + 1, iz + 1, seed);

  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;

  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;
  return nxy0 + (nxy1 - nxy0) * uz;
}

export function fbm3D(x: number, y: number, z: number, seed: number, octaves = 4): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  const oct = Math.max(1, Math.min(6, Math.round(octaves)));
  for (let i = 0; i < oct; i++) {
    sum += amp * noise3D(x * freq, y * freq, z * freq, seed + i * 97);
    norm += amp;
    amp *= 0.5;
    freq *= 2.02;
  }
  return sum / Math.max(1e-5, norm);
}

export function worley3D(x: number, y: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  let minD = 99;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = ix + dx;
        const cy = iy + dy;
        const cz = iz + dz;
        const px = cx + hash3i(cx, cy, cz, seed + 13);
        const py = cy + hash3i(cx, cy, cz, seed + 37);
        const pz = cz + hash3i(cx, cy, cz, seed + 71);
        const d = Math.hypot(x - px, y - py, z - pz);
        if (d < minD) minD = d;
      }
    }
  }
  return Math.min(1, minD);
}

const PROCEDURAL_DEFAULTS: Record<string, { colorA: string; colorB: string; scale: number; bump: number }> = {
  parchment: { colorA: '#D8C7A4', colorB: '#F2E7CF', scale: 0.04, bump: 0.3 },
  concrete: { colorA: '#646A73', colorB: '#959BA4', scale: 0.06, bump: 0.45 },
  fabric: { colorA: '#243044', colorB: '#4A5E7A', scale: 0.18, bump: 0.35 },
  brushedMetal: { colorA: '#8B939E', colorB: '#D0D6DF', scale: 0.09, bump: 0.28 },
  grass: { colorA: '#234D20', colorB: '#4F8F3D', scale: 0.12, bump: 0.4 },
};

function normalizeProceduralCfg(
  spec: ProceduralTextureConfig | ProceduralTextureType,
  uvScale?: number,
  bumpOverride?: number
): Required<Pick<ProceduralTextureConfig, 'type' | 'scale' | 'octaves' | 'colorA' | 'colorB' | 'bumpStrength' | 'speed' | 'seed'>> {
  const cfgObj: ProceduralTextureConfig =
    typeof spec === 'string' ? { type: spec } : spec;
  const presetDef = PROCEDURAL_DEFAULTS[cfgObj.type];
  return {
    type: cfgObj.type,
    scale: (cfgObj.scale ?? presetDef?.scale ?? 0.05) * (uvScale ?? 1),
    octaves: cfgObj.octaves ?? 4,
    colorA: cfgObj.colorA ?? presetDef?.colorA ?? '#262B36',
    colorB: cfgObj.colorB ?? presetDef?.colorB ?? '#B0B9C8',
    bumpStrength: bumpOverride ?? cfgObj.bumpStrength ?? presetDef?.bump ?? 0,
    speed: cfgObj.speed ?? 0,
    seed: cfgObj.seed ?? 11,
  };
}

export function sampleProceduralScalar3D(
  worldPos: Vec3,
  spec: ProceduralTextureConfig | ProceduralTextureType,
  timeSec: number,
  uvScale?: number
): number {
  const cfg = normalizeProceduralCfg(spec, uvScale);
  const s = cfg.scale;
  const tOff = cfg.speed * timeSec;
  const px = worldPos[0] * s;
  const py = worldPos[1] * s;
  const pz = worldPos[2] * s;
  const oct = cfg.octaves;

  switch (cfg.type) {
    case 'perlin':
      return fbm3D(px + tOff, py, pz + tOff * 0.5, cfg.seed, oct);
    case 'worley':
      return 1 - worley3D(px + tOff, py, pz + tOff, cfg.seed);
    case 'wood': {
      const n = fbm3D(px * 0.45, py * 0.2, pz * 0.45, cfg.seed, oct);
      const rings = Math.hypot(px, pz) + n * 4.5;
      return 0.5 + 0.5 * Math.sin(rings * 6.28318);
    }
    case 'marble': {
      const n = fbm3D(px, py, pz, cfg.seed, oct);
      return 0.5 + 0.5 * Math.sin((px + pz) * 2.2 + n * 6.5);
    }
    case 'brick': {
      const row = Math.floor(py * 2.0);
      const bx = (px * 1.2 + (row & 1 ? 0.5 : 0)) % 1;
      const by = (py * 2.0) % 1;
      const u = bx < 0 ? bx + 1 : bx;
      const v = by < 0 ? by + 1 : by;
      const mortar = u < 0.08 || u > 0.94 || v < 0.1 || v > 0.9;
      return mortar ? 0.15 : 0.72 + 0.28 * noise3D(px, py, pz, cfg.seed);
    }
    case 'waterRipple': {
      const w1 = Math.sin(px * 3.1 + tOff * 3.4) * Math.cos(pz * 2.7 - tOff * 2.6);
      const w2 = fbm3D(px + tOff * 0.7, py, pz - tOff * 0.9, cfg.seed, 3);
      return Math.max(0, Math.min(1, 0.5 + w1 * 0.28 + (w2 - 0.5) * 0.55));
    }
    case 'grid': {
      const gx = Math.abs((((px % 1) + 1) % 1) - 0.5);
      const gz = Math.abs((((pz % 1) + 1) % 1) - 0.5);
      return gx > 0.44 || gz > 0.44 ? 0.95 : 0.15;
    }
    case 'parchment': {
      const n1 = fbm3D(px, py, pz, cfg.seed, oct);
      const grain = fbm3D(px * 4.5, py * 4.5, pz * 4.5, cfg.seed + 53, 2);
      return Math.max(0, Math.min(1, n1 * 0.72 + grain * 0.28));
    }
    case 'concrete': {
      const base = fbm3D(px * 1.4, py * 1.4, pz * 1.4, cfg.seed, oct);
      const pits = worley3D(px * 3.2, py * 3.2, pz * 3.2, cfg.seed + 19);
      return Math.max(0, Math.min(1, base * 0.65 + (1 - pits) * 0.35));
    }
    case 'fabric': {
      const warp = Math.sin(px * 14.0) * 0.5 + 0.5;
      const weft = Math.sin(pz * 14.0 + py * 4.0) * 0.5 + 0.5;
      const weave = 0.5 * (warp + weft) * (0.8 + 0.2 * noise3D(px * 2, py * 2, pz * 2, cfg.seed));
      return Math.max(0, Math.min(1, weave));
    }
    case 'brushedMetal': {
      const streak = fbm3D(px * 0.18, py * 6.5, pz * 0.18, cfg.seed, 3);
      return Math.max(0, Math.min(1, 0.25 + streak * 0.75));
    }
    case 'grass': {
      const blades = noise3D(px * 7.5, py * 2.0, pz * 7.5, cfg.seed);
      const patch = fbm3D(px * 0.6, py * 0.6, pz * 0.6, cfg.seed + 41, 3);
      return Math.max(0, Math.min(1, blades * 0.55 + patch * 0.45));
    }
  }
}

export function evaluateProceduralTextureColor3D(
  worldPos: Vec3,
  spec: ProceduralTextureConfig | ProceduralTextureType,
  timeSec: number,
  uvScale?: number
): [number, number, number] {
  const cfg = normalizeProceduralCfg(spec, uvScale);
  const f = sampleProceduralScalar3D(worldPos, spec, timeSec, uvScale);
  const cA = parseColorRgb01(cfg.colorA);
  const cB = parseColorRgb01(cfg.colorB);
  return [
    cA[0] + (cB[0] - cA[0]) * f,
    cA[1] + (cB[1] - cA[1]) * f,
    cA[2] + (cB[2] - cA[2]) * f,
  ];
}

export function evaluateProceduralBumpNormal3D(
  worldPos: Vec3,
  normal: Vec3,
  spec: ProceduralTextureConfig | ProceduralTextureType,
  timeSec: number,
  bumpStrengthOverride?: number,
  uvScale?: number
): Vec3 {
  const cfg = normalizeProceduralCfg(spec, uvScale, bumpStrengthOverride);
  const strength = cfg.bumpStrength;
  if (strength <= 0.001) return normal;
  const eps = 1.5;
  const h0 = sampleProceduralScalar3D(worldPos, spec, timeSec, uvScale);
  const hx = sampleProceduralScalar3D([worldPos[0] + eps, worldPos[1], worldPos[2]], spec, timeSec, uvScale);
  const hy = sampleProceduralScalar3D([worldPos[0], worldPos[1] + eps, worldPos[2]], spec, timeSec, uvScale);
  const hz = sampleProceduralScalar3D([worldPos[0], worldPos[1], worldPos[2] + eps], spec, timeSec, uvScale);
  return vec3Normalize([
    normal[0] - ((hx - h0) / eps) * strength * 4.0,
    normal[1] - ((hy - h0) / eps) * strength * 4.0,
    normal[2] - ((hz - h0) / eps) * strength * 4.0,
  ]);
}

function finalizeFlatMesh(
  verts: number[],
  tris: number[],
  srcColors?: string[]
): MeshGeometry {
  const posList: number[] = [];
  const normList: number[] = [];
  const idxList: number[] = [];
  const wireList: number[] = [];
  const colorList: number[] | undefined = srcColors && srcColors.length > 0 ? [] : undefined;

  for (let i = 0; i < tris.length; i += 3) {
    const v0 = tris[i];
    const v1 = tris[i + 1];
    const v2 = tris[i + 2];
    const i0 = v0 * 3;
    const i1 = v1 * 3;
    const i2 = v2 * 3;

    const p0: Vec3 = [verts[i0] ?? 0, verts[i0 + 1] ?? 0, verts[i0 + 2] ?? 0];
    const p1: Vec3 = [verts[i1] ?? 0, verts[i1 + 1] ?? 0, verts[i1 + 2] ?? 0];
    const p2: Vec3 = [verts[i2] ?? 0, verts[i2 + 1] ?? 0, verts[i2 + 2] ?? 0];

    const n = vec3Normalize(vec3Cross(vec3Sub(p1, p0), vec3Sub(p2, p0)));
    const baseIdx = posList.length / 3;

    posList.push(...p0, ...p1, ...p2);
    normList.push(...n, ...n, ...n);
    idxList.push(baseIdx, baseIdx + 1, baseIdx + 2);
    wireList.push(baseIdx, baseIdx + 1, baseIdx + 1, baseIdx + 2, baseIdx + 2, baseIdx);

    if (colorList && srcColors) {
      const c0 = parseColorRgb01(srcColors[v0]);
      const c1 = parseColorRgb01(srcColors[v1]);
      const c2 = parseColorRgb01(srcColors[v2]);
      colorList.push(...c0, ...c1, ...c2);
    }
  }

  return {
    positions: new Float32Array(posList),
    normals: new Float32Array(normList),
    indices: new Uint32Array(idxList),
    wireEdges: new Uint32Array(wireList),
    colors: colorList ? new Float32Array(colorList) : undefined,
  };
}

function buildIcosahedron(radius: number): MeshGeometry {
  const t = (1 + Math.sqrt(5)) / 2;
  const raw = [
    -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0,
    0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t,
    t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1,
  ];
  const verts: number[] = [];
  for (let i = 0; i < raw.length; i += 3) {
    const n = vec3Normalize([raw[i], raw[i + 1], raw[i + 2]]);
    verts.push(n[0] * radius, n[1] * radius, n[2] * radius);
  }
  const tris = [
    0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11,
    1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
    3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9,
    4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
  ];
  return finalizeFlatMesh(verts, tris);
}

function buildOctahedron(radius: number): MeshGeometry {
  const verts = [
    0, radius, 0,
    radius, 0, 0,
    0, 0, radius,
    -radius, 0, 0,
    0, 0, -radius,
    0, -radius, 0,
  ];
  const tris = [
    0, 2, 1, 0, 1, 4, 0, 4, 3, 0, 3, 2,
    5, 1, 2, 5, 4, 1, 5, 3, 4, 5, 2, 3,
  ];
  return finalizeFlatMesh(verts, tris);
}

function buildCube(radius: number): MeshGeometry {
  const r = radius * 0.72;
  const verts = [
    -r, -r, r, r, -r, r, r, r, r, -r, r, r,
    -r, -r, -r, r, -r, -r, r, r, -r, -r, r, -r,
  ];
  const tris = [
    0, 1, 2, 0, 2, 3,
    1, 5, 6, 1, 6, 2,
    5, 4, 7, 5, 7, 6,
    4, 0, 3, 4, 3, 7,
    3, 2, 6, 3, 6, 7,
    4, 5, 1, 4, 1, 0,
  ];
  return finalizeFlatMesh(verts, tris);
}

function buildTorus(radius: number, radialSegs = 28, tubularSegs = 14): MeshGeometry {
  const tube = radius * 0.14;
  const pos: number[] = [];
  const norm: number[] = [];
  const idx: number[] = [];
  const wire: number[] = [];

  for (let i = 0; i <= radialSegs; i++) {
    const u = (i / radialSegs) * Math.PI * 2;
    const cu = Math.cos(u);
    const su = Math.sin(u);

    for (let j = 0; j <= tubularSegs; j++) {
      const v = (j / tubularSegs) * Math.PI * 2;
      const cv = Math.cos(v);
      const sv = Math.sin(v);

      const x = (radius + tube * cv) * cu;
      const y = (radius + tube * cv) * su;
      const z = tube * sv;

      pos.push(x, y, z);
      norm.push(cv * cu, cv * su, sv);
    }
  }

  const stride = tubularSegs + 1;
  for (let i = 0; i < radialSegs; i++) {
    for (let j = 0; j < tubularSegs; j++) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);

      idx.push(a, b, d, b, c, d);
      if (j % 3 === 0) {
        wire.push(a, b);
      }
    }
  }

  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    indices: new Uint32Array(idx),
    wireEdges: new Uint32Array(wire),
  };
}

function buildTorusKnot(
  radius: number,
  tubularSegs = 96,
  radialSegs = 14,
  p = 2,
  q = 3
): MeshGeometry {
  const scale = radius * 0.42;
  const tube = Math.max(4, radius * 0.16);
  const pos: number[] = [];
  const norm: number[] = [];
  const idx: number[] = [];
  const wire: number[] = [];

  const curvePoint = (u: number): Vec3 => {
    const cu = Math.cos(u * p);
    const su = Math.sin(u * p);
    const r = 2 + Math.cos(u * q);
    return [scale * r * cu, scale * r * su, scale * 1.15 * Math.sin(u * q)];
  };

  for (let i = 0; i <= tubularSegs; i++) {
    const u = (i / tubularSegs) * Math.PI * 2;
    const c = curvePoint(u);
    const cNext = curvePoint(u + 0.005);
    const T = vec3Normalize(vec3Sub(cNext, c));
    const refUp: Vec3 = Math.abs(T[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
    const B = vec3Normalize(vec3Cross(T, refUp));
    const N = vec3Cross(B, T);

    for (let j = 0; j <= radialSegs; j++) {
      const v = (j / radialSegs) * Math.PI * 2;
      const cv = Math.cos(v);
      const sv = Math.sin(v);
      const nx = N[0] * cv + B[0] * sv;
      const ny = N[1] * cv + B[1] * sv;
      const nz = N[2] * cv + B[2] * sv;
      pos.push(c[0] + tube * nx, c[1] + tube * ny, c[2] + tube * nz);
      norm.push(nx, ny, nz);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      idx.push(a, b, d, b, c, d);
      if (j % 4 === 0) wire.push(a, b);
    }
  }

  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    indices: new Uint32Array(idx),
    wireEdges: new Uint32Array(wire),
  };
}

function buildSphere(radius: number, rings = 14, sectors = 22): MeshGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const idx: number[] = [];
  const wire: number[] = [];

  for (let r = 0; r <= rings; r++) {
    const phi = (r / rings) * Math.PI;
    const sp = Math.sin(phi);
    const cp = Math.cos(phi);

    for (let s = 0; s <= sectors; s++) {
      const theta = (s / sectors) * Math.PI * 2;
      const x = Math.cos(theta) * sp;
      const y = cp;
      const z = Math.sin(theta) * sp;

      pos.push(x * radius, y * radius, z * radius);
      norm.push(x, y, z);
    }
  }

  const stride = sectors + 1;
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < sectors; s++) {
      const a = r * stride + s;
      const b = (r + 1) * stride + s;
      const c = (r + 1) * stride + (s + 1);
      const d = r * stride + (s + 1);

      idx.push(a, b, d, b, c, d);
      if (r % 2 === 0) wire.push(a, d);
    }
  }

  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    indices: new Uint32Array(idx),
    wireEdges: new Uint32Array(wire),
  };
}

function buildCylinder(
  radiusTop: number,
  radiusBottom: number,
  height: number,
  radialSegs = 24
): MeshGeometry {
  const segs = Math.max(6, Math.min(64, Math.round(radialSegs)));
  const halfH = height * 0.5;
  const pos: number[] = [];
  const norm: number[] = [];
  const idx: number[] = [];
  const wire: number[] = [];

  const slope = height > 1e-4 ? (radiusBottom - radiusTop) / height : 0;

  const sideStart = 0;
  for (let yStep = 0; yStep <= 1; yStep++) {
    const y = yStep === 0 ? halfH : -halfH;
    const r = yStep === 0 ? radiusTop : radiusBottom;
    for (let i = 0; i <= segs; i++) {
      const theta = (i / segs) * Math.PI * 2;
      const ct = Math.cos(theta);
      const st = Math.sin(theta);
      pos.push(ct * r, y, st * r);
      const n = vec3Normalize([ct, slope, st]);
      norm.push(n[0], n[1], n[2]);
    }
  }

  const stride = segs + 1;
  for (let i = 0; i < segs; i++) {
    const topA = sideStart + i;
    const topB = sideStart + i + 1;
    const botA = sideStart + stride + i;
    const botB = sideStart + stride + i + 1;
    idx.push(topA, topB, botA, topB, botB, botA);
    wire.push(topA, botA, topA, topB, botA, botB);
  }

  if (radiusTop > 0.001) {
    const centerIdx = pos.length / 3;
    pos.push(0, halfH, 0);
    norm.push(0, 1, 0);
    const ringStart = pos.length / 3;
    for (let i = 0; i <= segs; i++) {
      const theta = (i / segs) * Math.PI * 2;
      pos.push(Math.cos(theta) * radiusTop, halfH, Math.sin(theta) * radiusTop);
      norm.push(0, 1, 0);
    }
    for (let i = 0; i < segs; i++) {
      idx.push(centerIdx, ringStart + i + 1, ringStart + i);
    }
  }

  if (radiusBottom > 0.001) {
    const centerIdx = pos.length / 3;
    pos.push(0, -halfH, 0);
    norm.push(0, -1, 0);
    const ringStart = pos.length / 3;
    for (let i = 0; i <= segs; i++) {
      const theta = (i / segs) * Math.PI * 2;
      pos.push(Math.cos(theta) * radiusBottom, -halfH, Math.sin(theta) * radiusBottom);
      norm.push(0, -1, 0);
    }
    for (let i = 0; i < segs; i++) {
      idx.push(centerIdx, ringStart + i, ringStart + i + 1);
    }
  }

  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    indices: new Uint32Array(idx),
    wireEdges: new Uint32Array(wire),
  };
}

function buildCapsule(radius: number, height: number, radialSegs = 20): MeshGeometry {
  const segs = Math.max(8, Math.min(48, Math.round(radialSegs)));
  const hemiRings = 6;
  const totalRings = hemiRings * 2 + 1;
  const cylHalf = Math.max(0, height * 0.5 - radius);
  const pos: number[] = [];
  const norm: number[] = [];
  const idx: number[] = [];
  const wire: number[] = [];

  for (let r = 0; r <= totalRings; r++) {
    let phi: number;
    let yOffset: number;
    if (r <= hemiRings) {
      phi = (r / hemiRings) * (Math.PI * 0.5);
      yOffset = cylHalf;
    } else {
      phi = Math.PI * 0.5 + ((r - (hemiRings + 1)) / hemiRings) * (Math.PI * 0.5);
      yOffset = -cylHalf;
    }
    const sp = Math.sin(phi);
    const cp = Math.cos(phi);
    for (let s = 0; s <= segs; s++) {
      const theta = (s / segs) * Math.PI * 2;
      const nx = Math.cos(theta) * sp;
      const ny = cp;
      const nz = Math.sin(theta) * sp;
      pos.push(nx * radius, yOffset + ny * radius, nz * radius);
      norm.push(nx, ny, nz);
    }
  }

  const stride = segs + 1;
  for (let r = 0; r < totalRings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * stride + s;
      const b = (r + 1) * stride + s;
      const c = (r + 1) * stride + s + 1;
      const d = r * stride + s + 1;
      idx.push(a, b, d, b, c, d);
      if (r % 2 === 0) wire.push(a, d);
    }
  }

  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    indices: new Uint32Array(idx),
    wireEdges: new Uint32Array(wire),
  };
}

function hash2i(ix: number, iz: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return ((h >>> 0) % 100000) / 100000;
}

export function samplePlaneHeight(x: number, z: number, noise?: HeightNoiseConfig): number {
  if (!noise || noise.amplitude === 0) return 0;
  const freq = Math.max(0.0001, noise.frequency);
  const sx = x * freq;
  const sz = z * freq;
  const ix = Math.floor(sx);
  const iz = Math.floor(sz);
  const fx = sx - ix;
  const fz = sz - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const n00 = hash2i(ix, iz, noise.seed);
  const n10 = hash2i(ix + 1, iz, noise.seed);
  const n01 = hash2i(ix, iz + 1, noise.seed);
  const n11 = hash2i(ix + 1, iz + 1, noise.seed);
  const nx0 = n00 + (n10 - n00) * ux;
  const nx1 = n01 + (n11 - n01) * ux;
  return (nx0 + (nx1 - nx0) * uz - 0.5) * 2 * noise.amplitude;
}

function buildPlane(
  width: number,
  depth: number,
  subXRaw = 16,
  subZRaw = 16,
  heightNoise?: HeightNoiseConfig
): MeshGeometry {
  const subX = Math.max(1, Math.min(96, Math.round(subXRaw)));
  const subZ = Math.max(1, Math.min(96, Math.round(subZRaw)));
  const pos: number[] = [];
  const norm: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];
  const wire: number[] = [];

  const epsX = Math.max(1, width / subX) * 0.5;
  const epsZ = Math.max(1, depth / subZ) * 0.5;

  for (let iz = 0; iz <= subZ; iz++) {
    const v = iz / subZ;
    const z = (v - 0.5) * depth;
    for (let ix = 0; ix <= subX; ix++) {
      const u = ix / subX;
      const x = (u - 0.5) * width;
      const y = samplePlaneHeight(x, z, heightNoise);
      pos.push(x, y, z);
      uvs.push(u, v);

      if (heightNoise && heightNoise.amplitude !== 0) {
        const hL = samplePlaneHeight(x - epsX, z, heightNoise);
        const hR = samplePlaneHeight(x + epsX, z, heightNoise);
        const hD = samplePlaneHeight(x, z - epsZ, heightNoise);
        const hU = samplePlaneHeight(x, z + epsZ, heightNoise);
        const n = vec3Normalize([hL - hR, 2 * epsX, hD - hU]);
        norm.push(n[0], n[1], n[2]);
      } else {
        norm.push(0, 1, 0);
      }
    }
  }

  const stride = subX + 1;
  for (let iz = 0; iz < subZ; iz++) {
    for (let ix = 0; ix < subX; ix++) {
      const a = iz * stride + ix;
      const b = a + 1;
      const c = (iz + 1) * stride + ix;
      const d = c + 1;
      idx.push(a, c, b, b, c, d);
      wire.push(a, b, a, c);
    }
  }

  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(idx),
    wireEdges: new Uint32Array(wire),
  };
}

function buildCustomMesh(
  vertices: Vec3[],
  indices: number[],
  vertexColors?: string[]
): MeshGeometry {
  const flatVerts: number[] = [];
  for (const v of vertices) {
    flatVerts.push(v[0], v[1], v[2]);
  }
  return finalizeFlatMesh(flatVerts, indices, vertexColors);
}

/**
 * Generates deterministic instanced scattered geometry (grass blades, pebbles, debris, trees)
 * into a unified GPU/CPU batch buffer.
 */
export function buildInstancedScatterMesh(
  layer: Layer3D,
  timeSec = 0,
  terrainNoise?: HeightNoiseConfig
): MeshGeometry {
  const cfg = layer.instanced;
  if (!cfg) return buildCube(layer.radius ?? 40);

  const count = Math.max(1, Math.min(50000, Math.round(cfg.count)));
  // Keep per-instance prototype lightweight when count is very large
  const segs = count > 2500 ? 4 : count > 600 ? 6 : 10;
  const proto = getProceduralMesh(cfg.baseMesh, layer.radius ?? 14, segs);
  const protoVerts = proto.positions.length / 3;
  const protoTris = proto.indices.length;

  // Cap merged buffer safely at <= 180k triangles for mobile GPU safety while honoring deterministic subsampling
  const renderCount = Math.min(count, Math.max(1, Math.floor(180000 / Math.max(1, protoTris / 3))));

  const posOut = new Float32Array(renderCount * protoVerts * 3);
  const normOut = new Float32Array(renderCount * protoVerts * 3);
  const idxOut = new Uint32Array(renderCount * protoTris);
  const wireOut = new Uint32Array(renderCount * proto.wireEdges.length);

  const rng = mulberry32(cfg.seed >>> 0);
  const area = cfg.areaSize;
  const minS = cfg.scaleRange ? cfg.scaleRange[0] : 0.65;
  const maxS = cfg.scaleRange ? cfg.scaleRange[1] : 1.35;
  const jitter = cfg.rotationJitterDeg ?? [8, 360, 8];
  const windSway = cfg.windSway ?? 0;

  for (let inst = 0; inst < renderCount; inst++) {
    const ox = (rng() - 0.5) * area[0];
    const oyBase = (rng() - 0.5) * area[1];
    const oz = (rng() - 0.5) * area[2];
    const oy = oyBase + samplePlaneHeight(ox, oz, terrainNoise);
    const s = minS + rng() * (maxS - minS);
    const sway = windSway * Math.sin(timeSec * 3.1 + ox * 0.03 + oz * 0.02);
    const rx = (rng() - 0.5) * jitter[0] + sway;
    const ry = (rng() - 0.5) * jitter[1];
    const rz = (rng() - 0.5) * jitter[2] + sway * 0.7;

    const m = mat4FromTRS([ox, oy, oz], [rx, ry, rz], [s, s, s]);
    const vBase = inst * protoVerts;

    for (let v = 0; v < protoVerts; v++) {
      const p3 = v * 3;
      const wp = transformPointMat4(m, [
        proto.positions[p3],
        proto.positions[p3 + 1],
        proto.positions[p3 + 2],
      ]);
      const wn = transformNormalMat4(m, [
        proto.normals[p3],
        proto.normals[p3 + 1],
        proto.normals[p3 + 2],
      ]);
      const outOff = (vBase + v) * 3;
      posOut[outOff] = wp[0];
      posOut[outOff + 1] = wp[1];
      posOut[outOff + 2] = wp[2];
      normOut[outOff] = wn[0];
      normOut[outOff + 1] = wn[1];
      normOut[outOff + 2] = wn[2];
    }

    const iOff = inst * protoTris;
    for (let t = 0; t < protoTris; t++) {
      idxOut[iOff + t] = vBase + proto.indices[t];
    }
    const wOff = inst * proto.wireEdges.length;
    for (let w = 0; w < proto.wireEdges.length; w++) {
      wireOut[wOff + w] = vBase + proto.wireEdges[w];
    }
  }

  return {
    positions: posOut,
    normals: normOut,
    indices: idxOut,
    wireEdges: wireOut,
  };
}

export function buildGeometryFromCloth(
  layer: Layer3D,
  frameIndex: number,
  fps: number
): MeshGeometry {
  const c = layer.cloth;
  if (!c) return buildPlane(120, 120, 8, 8);
  const cloth = simulateClothUpToFrame(
    {
      id: layer.id,
      rows: c.rows,
      cols: c.cols,
      spacing: c.spacing,
      pinIndices: c.pinIndices,
      stiffness: c.stiffness,
      wind: c.wind,
      turbulence: c.turbulence,
      damping: c.damping,
      floorY: layer.groundY,
      seed: c.seed,
    },
    frameIndex,
    fps
  );

  const wire = new Uint32Array(cloth.indices.length * 2);
  for (let i = 0; i < cloth.indices.length; i += 3) {
    const w = i * 2;
    wire[w] = cloth.indices[i];
    wire[w + 1] = cloth.indices[i + 1];
    wire[w + 2] = cloth.indices[i + 1];
    wire[w + 3] = cloth.indices[i + 2];
    wire[w + 4] = cloth.indices[i + 2];
    wire[w + 5] = cloth.indices[i];
  }

  return {
    positions: cloth.positions,
    normals: cloth.normals,
    uvs: cloth.uvs,
    indices: cloth.indices,
    wireEdges: wire,
  };
}

const meshCache = new Map<string, MeshGeometry>();

export function getProceduralMesh(
  meshType: Mesh3DType,
  radius = 120,
  segments = 24
): MeshGeometry {
  const key = `${meshType}:${Math.round(radius)}:${segments}`;
  const cached = meshCache.get(key);
  if (cached) return cached;

  let geom: MeshGeometry;
  switch (meshType) {
    case 'octahedron':
      geom = buildOctahedron(radius);
      break;
    case 'cube':
    case 'prismGrid':
      geom = buildCube(radius);
      break;
    case 'torus':
      geom = buildTorus(radius, Math.max(16, segments || 28), 12);
      break;
    case 'torusKnot':
      geom = buildTorusKnot(radius, Math.max(64, segments * 3), 12, 2, 3);
      break;
    case 'sphere':
      geom = buildSphere(radius);
      break;
    case 'cylinder':
      geom = buildCylinder(radius, radius, radius * 2, segments);
      break;
    case 'cone':
      geom = buildCylinder(0, radius, radius * 2, segments);
      break;
    case 'capsule':
      geom = buildCapsule(radius, radius * 2.5, segments);
      break;
    case 'plane':
    case 'cloth':
      geom = buildPlane(radius * 4, radius * 4, 16, 16);
      break;
    case 'icosahedron':
    case 'gltf':
    case 'instanced':
    default:
      geom = buildIcosahedron(radius);
      break;
  }

  meshCache.set(key, geom);
  return geom;
}

export function getLayerMesh(
  layer: Layer3D,
  frameIndex = 0,
  fps = 30
): MeshGeometry {
  const radius = layer.radius ?? 120;
  const segments = layer.radialSegments ?? layer.segments ?? 24;

  switch (layer.meshType) {
    case 'cylinder': {
      const rTop = layer.radiusTop ?? radius;
      const rBot = layer.radiusBottom ?? radius;
      const h = layer.height ?? radius * 2;
      const key = `cyl:${rTop}:${rBot}:${h}:${segments}`;
      const cached = meshCache.get(key);
      if (cached) return cached;
      const g = buildCylinder(rTop, rBot, h, segments);
      meshCache.set(key, g);
      return g;
    }
    case 'cone': {
      const rBot = layer.radiusBottom ?? radius;
      const h = layer.height ?? radius * 2;
      const key = `cone:${rBot}:${h}:${segments}`;
      const cached = meshCache.get(key);
      if (cached) return cached;
      const g = buildCylinder(0, rBot, h, segments);
      meshCache.set(key, g);
      return g;
    }
    case 'capsule': {
      const h = layer.height ?? radius * 2.5;
      const key = `cap:${radius}:${h}:${segments}`;
      const cached = meshCache.get(key);
      if (cached) return cached;
      const g = buildCapsule(radius, h, segments);
      meshCache.set(key, g);
      return g;
    }
    case 'plane': {
      const w = layer.width ?? radius * 4;
      const d = layer.depth ?? w;
      const sx = layer.subdivisionsX ?? 16;
      const sz = layer.subdivisionsZ ?? 16;
      const n = layer.heightNoise;
      const key = `plane:${w}:${d}:${sx}:${sz}:${n ? `${n.amplitude}:${n.frequency}:${n.seed}` : 'flat'}`;
      const cached = meshCache.get(key);
      if (cached) return cached;
      const g = buildPlane(w, d, sx, sz, n);
      meshCache.set(key, g);
      return g;
    }
    case 'cloth':
      return buildGeometryFromCloth(layer, frameIndex, fps);
    case 'instanced':
      return buildInstancedScatterMesh(layer, frameIndex / Math.max(1, fps));
    case 'gltf': {
      const gltf = resolveCachedOrInlineGltf(layer.gltfUrl);
      if (gltf) return gltf.mesh;
      if (layer.vertices && layer.indices && layer.vertices.length >= 3 && layer.indices.length >= 3) {
        return buildCustomMesh(layer.vertices, layer.indices, layer.vertexColors);
      }
      return getProceduralMesh('icosahedron', radius, segments);
    }
    case 'customMesh': {
      const verts = layer.vertices ?? [
        [-60, -60, 0],
        [60, -60, 0],
        [0, 80, 0],
      ];
      const idxs = layer.indices ?? [0, 1, 2];
      return buildCustomMesh(verts, idxs, layer.vertexColors);
    }
    default:
      return getProceduralMesh(layer.meshType, radius, segments);
  }
}
