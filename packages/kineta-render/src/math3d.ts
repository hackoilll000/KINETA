import type { Mesh3DType, Vec3 } from '../../kineta-schema/src/types';

export type Mat4 = Float32Array;

export interface MeshGeometry {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint16Array;
  wireEdges: Uint16Array;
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

export function mat4FromTRS(pos: Vec3, rotDeg: Vec3, scale: Vec3): Mat4 {
  const rx = (rotDeg[0] * Math.PI) / 180;
  const ry = (rotDeg[1] * Math.PI) / 180;
  const rz = (rotDeg[2] * Math.PI) / 180;

  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  // ZYX intrinsic Euler rotation matrix * scale
  const m = new Float32Array(16);
  m[0] = cy * cz * scale[0];
  m[1] = (cz * sx * sy + cx * sz) * scale[0];
  m[2] = (-cx * cz * sy + sx * sz) * scale[0];
  m[3] = 0;

  m[4] = -cy * sz * scale[1];
  m[5] = (cx * cz - sx * sy * sz) * scale[1];
  m[6] = (cz * sx + cx * sy * sz) * scale[1];
  m[7] = 0;

  m[8] = sy * scale[2];
  m[9] = -cy * sx * scale[2];
  m[10] = cx * cy * scale[2];
  m[11] = 0;

  m[12] = pos[0];
  m[13] = pos[1];
  m[14] = pos[2];
  m[15] = 1;
  return m;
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

function finalizeFlatMesh(
  verts: number[],
  tris: number[]
): MeshGeometry {
  const posList: number[] = [];
  const normList: number[] = [];
  const idxList: number[] = [];
  const wireList: number[] = [];

  for (let i = 0; i < tris.length; i += 3) {
    const i0 = tris[i] * 3;
    const i1 = tris[i + 1] * 3;
    const i2 = tris[i + 2] * 3;

    const p0: Vec3 = [verts[i0], verts[i0 + 1], verts[i0 + 2]];
    const p1: Vec3 = [verts[i1], verts[i1 + 1], verts[i1 + 2]];
    const p2: Vec3 = [verts[i2], verts[i2 + 1], verts[i2 + 2]];

    const n = vec3Normalize(vec3Cross(vec3Sub(p1, p0), vec3Sub(p2, p0)));
    const baseIdx = posList.length / 3;

    posList.push(...p0, ...p1, ...p2);
    normList.push(...n, ...n, ...n);
    idxList.push(baseIdx, baseIdx + 1, baseIdx + 2);
    wireList.push(baseIdx, baseIdx + 1, baseIdx + 1, baseIdx + 2, baseIdx + 2, baseIdx);
  }

  return {
    positions: new Float32Array(posList),
    normals: new Float32Array(normList),
    indices: new Uint16Array(idxList),
    wireEdges: new Uint16Array(wireList),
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
    indices: new Uint16Array(idx),
    wireEdges: new Uint16Array(wire),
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
    indices: new Uint16Array(idx),
    wireEdges: new Uint16Array(wire),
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
    case 'torusKnot':
      geom = buildTorus(radius, Math.max(16, segments || 28), 12);
      break;
    case 'sphere':
      geom = buildSphere(radius);
      break;
    case 'icosahedron':
    case 'gltf':
    default:
      geom = buildIcosahedron(radius);
      break;
  }

  meshCache.set(key, geom);
  return geom;
}
