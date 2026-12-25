import type { MeshGeometry } from './math3d';

export interface ParsedGltfResult {
  mesh: MeshGeometry;
  baseColorHex: string;
  metalness: number;
  roughness: number;
}

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4';
}

interface GltfBufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
}

interface GltfDocument {
  buffers?: Array<{ uri?: string; byteLength: number }>;
  bufferViews?: GltfBufferView[];
  accessors?: GltfAccessor[];
  materials?: Array<{
    pbrMetallicRoughness?: {
      baseColorFactor?: [number, number, number, number];
      metallicFactor?: number;
      roughnessFactor?: number;
    };
  }>;
  meshes?: Array<{
    primitives?: Array<{
      attributes: Record<string, number>;
      indices?: number;
      material?: number;
    }>;
  }>;
}

const gltfCache = new Map<string, ParsedGltfResult>();

interface NodeBufferLike {
  from(value: string, encoding: string): Uint8Array;
  from(value: Uint8Array): { toString(encoding: string): string };
}

function getGlobalBuffer(): NodeBufferLike | undefined {
  return (globalThis as unknown as { Buffer?: NodeBufferLike }).Buffer;
}

function decodeBase64(b64: string): Uint8Array {
  const buf = getGlobalBuffer();
  if (buf) {
    return new Uint8Array(buf.from(b64, 'base64'));
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function encodeBase64(bytes: Uint8Array): string {
  const buf = getGlobalBuffer();
  if (buf) {
    return buf.from(bytes).toString('base64');
  }
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function resolveBufferBytes(uri: string | undefined, embeddedBin?: Uint8Array): Uint8Array | null {
  if (!uri) return embeddedBin ?? null;
  if (uri.startsWith('data:')) {
    const commaIdx = uri.indexOf(',');
    if (commaIdx < 0) return null;
    return decodeBase64(uri.slice(commaIdx + 1));
  }
  return embeddedBin ?? null;
}

function componentSize(componentType: number): number {
  switch (componentType) {
    case 5120: // BYTE
    case 5121: // UNSIGNED_BYTE
      return 1;
    case 5122: // SHORT
    case 5123: // UNSIGNED_SHORT
      return 2;
    case 5125: // UNSIGNED_INT
    case 5126: // FLOAT
      return 4;
    default:
      return 4;
  }
}

function componentCount(type: GltfAccessor['type']): number {
  switch (type) {
    case 'SCALAR':
      return 1;
    case 'VEC2':
      return 2;
    case 'VEC3':
      return 3;
    case 'VEC4':
      return 4;
  }
}

function readAccessorFloat32(
  doc: GltfDocument,
  accessorIdx: number,
  buffers: Array<Uint8Array | null>
): Float32Array | null {
  const acc = doc.accessors?.[accessorIdx];
  if (!acc || acc.bufferView === undefined) return null;
  const bv = doc.bufferViews?.[acc.bufferView];
  if (!bv) return null;
  const buf = buffers[bv.buffer];
  if (!buf) return null;

  const numComp = componentCount(acc.type);
  const compBytes = componentSize(acc.componentType);
  const stride = bv.byteStride ?? numComp * compBytes;
  const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const out = new Float32Array(acc.count * numComp);

  for (let i = 0; i < acc.count; i++) {
    const off = baseOffset + i * stride;
    for (let c = 0; c < numComp; c++) {
      const p = off + c * compBytes;
      if (p + compBytes > buf.byteLength) break;
      if (acc.componentType === 5126) {
        out[i * numComp + c] = view.getFloat32(p, true);
      } else if (acc.componentType === 5123) {
        out[i * numComp + c] = view.getUint16(p, true) / 65535;
      } else if (acc.componentType === 5121) {
        out[i * numComp + c] = view.getUint8(p) / 255;
      } else if (acc.componentType === 5125) {
        out[i * numComp + c] = view.getUint32(p, true);
      }
    }
  }
  return out;
}

function readAccessorIndices(
  doc: GltfDocument,
  accessorIdx: number,
  buffers: Array<Uint8Array | null>
): Uint32Array | null {
  const acc = doc.accessors?.[accessorIdx];
  if (!acc || acc.bufferView === undefined) return null;
  const bv = doc.bufferViews?.[acc.bufferView];
  if (!bv) return null;
  const buf = buffers[bv.buffer];
  if (!buf) return null;

  const compBytes = componentSize(acc.componentType);
  const stride = bv.byteStride ?? compBytes;
  const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const out = new Uint32Array(acc.count);

  for (let i = 0; i < acc.count; i++) {
    const p = baseOffset + i * stride;
    if (p + compBytes > buf.byteLength) break;
    if (acc.componentType === 5125) {
      out[i] = view.getUint32(p, true);
    } else if (acc.componentType === 5123) {
      out[i] = view.getUint16(p, true);
    } else if (acc.componentType === 5121) {
      out[i] = view.getUint8(p);
    }
  }
  return out;
}

function computeNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const norms = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3;
    const i1 = indices[i + 1] * 3;
    const i2 = indices[i + 2] * 3;
    const ax = positions[i1] - positions[i0];
    const ay = positions[i1 + 1] - positions[i0 + 1];
    const az = positions[i1 + 2] - positions[i0 + 2];
    const bx = positions[i2] - positions[i0];
    const by = positions[i2 + 1] - positions[i0 + 1];
    const bz = positions[i2 + 2] - positions[i0 + 2];
    const nx = ay * bz - az * by;
    const ny = az * bx - ax * bz;
    const nz = ax * by - ay * bx;
    norms[i0] += nx; norms[i0 + 1] += ny; norms[i0 + 2] += nz;
    norms[i1] += nx; norms[i1 + 1] += ny; norms[i1 + 2] += nz;
    norms[i2] += nx; norms[i2 + 1] += ny; norms[i2 + 2] += nz;
  }
  for (let i = 0; i < norms.length; i += 3) {
    const l = Math.hypot(norms[i], norms[i + 1], norms[i + 2]) || 1;
    norms[i] /= l;
    norms[i + 1] /= l;
    norms[i + 2] /= l;
  }
  return norms;
}

function rgb01ToHex(r: number, g: number, b: number): string {
  const cr = Math.max(0, Math.min(255, Math.round(r * 255))).toString(16).padStart(2, '0');
  const cg = Math.max(0, Math.min(255, Math.round(g * 255))).toString(16).padStart(2, '0');
  const cb = Math.max(0, Math.min(255, Math.round(b * 255))).toString(16).padStart(2, '0');
  return `#${cr}${cg}${cb}`;
}

export function parseGltfJson(
  jsonText: string,
  embeddedBin?: Uint8Array
): ParsedGltfResult | null {
  let doc: GltfDocument;
  try {
    doc = JSON.parse(jsonText) as GltfDocument;
  } catch {
    return null;
  }
  const buffers = (doc.buffers ?? []).map((b, idx) =>
    resolveBufferBytes(b.uri, idx === 0 ? embeddedBin : undefined)
  );
  if (buffers.length === 0 && embeddedBin) {
    buffers.push(embeddedBin);
  }

  const meshDef = doc.meshes?.[0];
  const prim = meshDef?.primitives?.[0];
  if (!prim) return null;

  const posAcc = prim.attributes.POSITION;
  if (posAcc === undefined) return null;
  const positions = readAccessorFloat32(doc, posAcc, buffers);
  if (!positions || positions.length < 9) return null;

  const vertCount = Math.floor(positions.length / 3);
  const indices =
    prim.indices !== undefined
      ? readAccessorIndices(doc, prim.indices, buffers) ?? new Uint32Array(0)
      : (() => {
          const seq = new Uint32Array(vertCount);
          for (let i = 0; i < vertCount; i++) seq[i] = i;
          return seq;
        })();

  if (indices.length < 3) return null;

  const normals =
    prim.attributes.NORMAL !== undefined
      ? readAccessorFloat32(doc, prim.attributes.NORMAL, buffers) ?? computeNormals(positions, indices)
      : computeNormals(positions, indices);

  const uvs =
    prim.attributes.TEXCOORD_0 !== undefined
      ? readAccessorFloat32(doc, prim.attributes.TEXCOORD_0, buffers) ?? undefined
      : undefined;

  let colors: Float32Array | undefined;
  if (prim.attributes.COLOR_0 !== undefined) {
    const rawCol = readAccessorFloat32(doc, prim.attributes.COLOR_0, buffers);
    if (rawCol && rawCol.length >= vertCount * 3) {
      if (rawCol.length === vertCount * 4) {
        colors = new Float32Array(vertCount * 3);
        for (let i = 0; i < vertCount; i++) {
          colors[i * 3] = rawCol[i * 4];
          colors[i * 3 + 1] = rawCol[i * 4 + 1];
          colors[i * 3 + 2] = rawCol[i * 4 + 2];
        }
      } else {
        colors = rawCol;
      }
    }
  }

  const wireEdges = new Uint32Array(indices.length * 2);
  for (let i = 0; i < indices.length; i += 3) {
    const w = i * 2;
    wireEdges[w] = indices[i];
    wireEdges[w + 1] = indices[i + 1];
    wireEdges[w + 2] = indices[i + 1];
    wireEdges[w + 3] = indices[i + 2];
    wireEdges[w + 4] = indices[i + 2];
    wireEdges[w + 5] = indices[i];
  }

  const pbr =
    prim.material !== undefined ? doc.materials?.[prim.material]?.pbrMetallicRoughness : undefined;
  const cf = pbr?.baseColorFactor ?? [0.89, 0.9, 0.92, 1];

  return {
    mesh: {
      positions,
      normals,
      indices,
      wireEdges,
      uvs,
      colors,
    },
    baseColorHex: rgb01ToHex(cf[0], cf[1], cf[2]),
    metalness: pbr?.metallicFactor ?? 0.5,
    roughness: pbr?.roughnessFactor ?? 0.4,
  };
}

/**
 * Parses a binary glTF 2.0 (.glb) container (magic 0x46546C67).
 */
export function parseGlbBuffer(bytes: Uint8Array): ParsedGltfResult | null {
  if (bytes.byteLength < 20) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== 0x46546c67) return null; // "glTF"
  const version = view.getUint32(4, true);
  if (version !== 2) return null;

  let offset = 12;
  let jsonText = '';
  let binChunk: Uint8Array | undefined;

  while (offset + 8 <= bytes.byteLength) {
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    offset += 8;
    if (offset + chunkLen > bytes.byteLength) break;
    const slice = bytes.subarray(offset, offset + chunkLen);
    if (chunkType === 0x4e4f534a) {
      // JSON
      jsonText = new TextDecoder().decode(slice);
    } else if (chunkType === 0x004e4942) {
      // BIN
      binChunk = slice;
    }
    offset += chunkLen;
  }

  if (!jsonText) return null;
  return parseGltfJson(jsonText, binChunk);
}

export function registerGltfAsset(url: string, parsed: ParsedGltfResult): void {
  gltfCache.set(url, parsed);
}

/**
 * Resolves a glTF URL/data-URI synchronously from cache or base64 data URI.
 */
export function resolveCachedOrInlineGltf(url: string | undefined): ParsedGltfResult | null {
  if (!url) return null;
  const hit = gltfCache.get(url);
  if (hit) return hit;

  if (url.startsWith('data:')) {
    const commaIdx = url.indexOf(',');
    if (commaIdx < 0) return null;
    const header = url.slice(0, commaIdx).toLowerCase();
    const payload = url.slice(commaIdx + 1);
    let parsed: ParsedGltfResult | null = null;
    if (header.includes('gltf-binary') || header.includes('octet-stream')) {
      parsed = parseGlbBuffer(decodeBase64(payload));
    } else {
      const jsonText = header.includes(';base64')
        ? new TextDecoder().decode(decodeBase64(payload))
        : decodeURIComponent(payload);
      parsed = parseGltfJson(jsonText);
    }
    if (parsed) {
      gltfCache.set(url, parsed);
    }
    return parsed;
  }

  return null;
}

/**
 * Generates an inline valid binary `.glb` buffer (for verification tests and offline presets).
 */
export function createMinimalGlbDataUri(scale = 75): string {
  const s = scale;
  const positions = new Float32Array([
    0, s * 1.2, 0,
    -s, -s * 0.7, s * 0.8,
    s, -s * 0.7, s * 0.8,
    0, -s * 0.7, -s,
  ]);
  const indices = new Uint16Array([
    0, 1, 2,
    0, 2, 3,
    0, 3, 1,
    1, 3, 2,
  ]);

  const posBytes = new Uint8Array(positions.buffer);
  const idxBytes = new Uint8Array(indices.buffer);
  const binLenRaw = posBytes.byteLength + idxBytes.byteLength;
  const binPaddedLen = Math.ceil(binLenRaw / 4) * 4;
  const bin = new Uint8Array(binPaddedLen);
  bin.set(posBytes, 0);
  bin.set(idxBytes, posBytes.byteLength);

  const jsonObj = {
    asset: { version: '2.0', generator: 'KINETA' },
    buffers: [{ byteLength: binLenRaw }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytes.byteLength },
      { buffer: 0, byteOffset: posBytes.byteLength, byteLength: idxBytes.byteLength },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3' },
      { bufferView: 1, componentType: 5123, count: 12, type: 'SCALAR' },
    ],
    materials: [
      {
        pbrMetallicRoughness: {
          baseColorFactor: [0.92, 0.76, 0.38, 1.0],
          metallicFactor: 0.75,
          roughnessFactor: 0.25,
        },
      },
    ],
    meshes: [
      {
        primitives: [{ attributes: { POSITION: 0 }, indices: 1, material: 0 }],
      },
    ],
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(jsonObj));
  const jsonPaddedLen = Math.ceil(jsonRaw.byteLength / 4) * 4;
  const jsonBuf = new Uint8Array(jsonPaddedLen).fill(0x20);
  jsonBuf.set(jsonRaw, 0);

  const totalLen = 12 + 8 + jsonPaddedLen + 8 + binPaddedLen;
  const glb = new Uint8Array(totalLen);
  const dv = new DataView(glb.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);

  dv.setUint32(12, jsonPaddedLen, true);
  dv.setUint32(16, 0x4e4f534a, true);
  glb.set(jsonBuf, 20);

  const binHdrOff = 20 + jsonPaddedLen;
  dv.setUint32(binHdrOff, binPaddedLen, true);
  dv.setUint32(binHdrOff + 4, 0x004e4942, true);
  glb.set(bin, binHdrOff + 8);

  return `data:model/gltf-binary;base64,${encodeBase64(glb)}`;
}
