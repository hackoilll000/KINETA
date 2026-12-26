import fs from 'node:fs';
import path from 'node:path';
import {
  type BakedPhysicsTimeline,
  evaluateVoronoiFracture,
  mulberry32,
} from '@kineta/physics';
import {
  applyLinearBlendSkinning,
  computeStickmanGeometry,
  evaluateProceduralBumpNormal3D,
  evaluateProceduralTextureColor3D,
  getLayerMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
  mat4Perspective,
  morphSvgPolylines,
  parseGlbBuffer,
  parseGltfJson,
  parseSvgPathToPolylines,
  projectWorldPoint,
  registerGltfAsset,
  resolveCachedOrInlineGltf,
  transformNormalMat4,
  transformPointMat4,
  trimSvgPolylines,
  vec3Dot,
  vec3Normalize,
  vec3Sub,
} from '@kineta/render';
import {
  type AudioFrameFeatures,
  type CameraDofConfig,
  type CharacterRigLayer,
  evaluateSceneFrame,
  type EvaluatedBoneState,
  type EvaluatedCamera,
  type EvaluatedFrame,
  type EvaluatedLayer,
  type EvaluatedVolumeVoxel,
  type KinetaProject,
  type Layer25D,
  type Layer27D,
  type Layer2D,
  type Layer3D,
  type ParticleLayer,
  type PostProcessConfig,
  type RenderPassMode,
  type SsaoConfig,
  type Vec2,
  type Vec3,
  type VideoLayer,
} from '@kineta/schema';
import type { Rgba } from './bitmapFont';
import { drawTtfText, measureTtfTextWidth, wrapTextLines } from './ttfFont';
import { getVideoClipDecoder, loadImageRgba, sampleBilinearRgba } from './videoDecoder';

const loadedLocalGltfUrls = new Set<string>();

interface ShadowMapData {
  size: number;
  depth: Float32Array;
  viewProj: Float32Array;
  bias: number;
}

export interface HeadlessRenderContext {
  width: number;
  height: number;
  rgba: Uint8Array;
  zBuffer: Float32Array;
  reflBuf: Uint8Array;
  reflZ: Float32Array;
  workBuf: Uint8Array;
  maskBuf: Uint8Array;
  tempZ1: Float32Array;
  tempZ2: Float32Array;
  copyBuf: Uint8Array;
  transBufA: Uint8Array;
  transBufB: Uint8Array;
  motionAccum: Float32Array;
  quarterW: number;
  quarterH: number;
  bloomBright: Float32Array;
  bloomTmp: Float32Array;
  godRaysBuf: Float32Array;
  halfW: number;
  halfH: number;
  ssaoRaw: Float32Array;
  ssaoBlur: Float32Array;
  dofTmp: Float32Array;
  shadowDepth: Float32Array;
  shadowSize: number;
  shadowCacheKey: string;
  cachedShadowMap: ShadowMapData | null;
  acesGammaLut: Uint8Array;
  vignetteLutKey: string;
  vignetteLut: Float32Array;
}

export interface HeadlessRenderOptions {
  ctx?: HeadlessRenderContext;
  baseDir?: string;
  bakedPhysicsTimeline?: BakedPhysicsTimeline;
  audioFeaturesByTrack?: Record<string, AudioFrameFeatures>;
  disableMotionBlur?: boolean;
  sceneIndexOverride?: number;
}

const LUT_SIZE = 4096;
const LUT_MAX_LINEAR = 4.0;

function buildAcesGammaLut(): Uint8Array {
  const lut = new Uint8Array(LUT_SIZE);
  const a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  for (let i = 0; i < LUT_SIZE; i++) {
    const x = (i / (LUT_SIZE - 1)) * LUT_MAX_LINEAR;
    const mapped = Math.max(0, Math.min(1, (x * (a * x + b)) / (x * (c * x + d) + e)));
    lut[i] = Math.max(0, Math.min(255, Math.round(mapped * 255)));
  }
  return lut;
}

export function createRenderContext(width: number, height: number): HeadlessRenderContext {
  const w = Math.max(64, Math.min(3840, Math.round(width)));
  const h = Math.max(64, Math.min(3840, Math.round(height)));
  const pxCount = w * h;
  const quarterW = Math.max(16, Math.floor(w / 4));
  const quarterH = Math.max(16, Math.floor(h / 4));
  const halfW = Math.max(16, Math.floor(w / 2));
  const halfH = Math.max(16, Math.floor(h / 2));

  return {
    width: w,
    height: h,
    rgba: new Uint8Array(pxCount * 4),
    zBuffer: new Float32Array(pxCount),
    reflBuf: new Uint8Array(pxCount * 4),
    reflZ: new Float32Array(pxCount),
    workBuf: new Uint8Array(pxCount * 4),
    maskBuf: new Uint8Array(pxCount * 4),
    tempZ1: new Float32Array(pxCount),
    tempZ2: new Float32Array(pxCount),
    copyBuf: new Uint8Array(pxCount * 4),
    transBufA: new Uint8Array(pxCount * 4),
    transBufB: new Uint8Array(pxCount * 4),
    motionAccum: new Float32Array(pxCount * 3),
    quarterW,
    quarterH,
    bloomBright: new Float32Array(quarterW * quarterH * 3),
    bloomTmp: new Float32Array(quarterW * quarterH * 3),
    godRaysBuf: new Float32Array(quarterW * quarterH),
    halfW,
    halfH,
    ssaoRaw: new Float32Array(halfW * halfH),
    ssaoBlur: new Float32Array(halfW * halfH),
    dofTmp: new Float32Array(pxCount * 4),
    shadowSize: 512,
    shadowDepth: new Float32Array(512 * 512),
    shadowCacheKey: '',
    cachedShadowMap: null,
    acesGammaLut: buildAcesGammaLut(),
    vignetteLutKey: '',
    vignetteLut: new Float32Array(pxCount),
  };
}

function ensureGltfLoadedForNode(gltfUrl: string | undefined, baseDir?: string): void {
  if (!gltfUrl || gltfUrl.startsWith('data:') || loadedLocalGltfUrls.has(gltfUrl)) return;
  if (resolveCachedOrInlineGltf(gltfUrl)) {
    loadedLocalGltfUrls.add(gltfUrl);
    return;
  }
  loadedLocalGltfUrls.add(gltfUrl);
  try {
    const absPath = path.isAbsolute(gltfUrl)
      ? gltfUrl
      : path.resolve(baseDir ?? process.cwd(), gltfUrl);
    if (!fs.existsSync(absPath)) return;
    const raw = fs.readFileSync(absPath);
    const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
    const parsed =
      absPath.toLowerCase().endsWith('.glb')
        ? parseGlbBuffer(bytes)
        : parseGltfJson(new TextDecoder().decode(bytes));
    if (parsed) {
      registerGltfAsset(gltfUrl, parsed);
    }
  } catch {
    // Ignore unreadable asset paths in headless mode; mesh falls back safely.
  }
}

function parseHexRgba(hex: string | undefined, alphaMul = 1): Rgba {
  const clean = (hex ?? '#121214').replace('#', '');
  if (clean.length >= 6) {
    const r = parseInt(clean.slice(0, 2), 16) || 0;
    const g = parseInt(clean.slice(2, 4), 16) || 0;
    const b = parseInt(clean.slice(4, 6), 16) || 0;
    return [r, g, b, Math.round(255 * Math.min(1, Math.max(0, alphaMul)))];
  }
  return [18, 18, 20, Math.round(255 * alphaMul)];
}

function parseHexRgb01(hex: string | undefined): [number, number, number] {
  const clean = (hex ?? '#FFFFFF').replace('#', '');
  if (clean.length >= 6) {
    return [
      (parseInt(clean.slice(0, 2), 16) || 0) / 255,
      (parseInt(clean.slice(2, 4), 16) || 0) / 255,
      (parseInt(clean.slice(4, 6), 16) || 0) / 255,
    ];
  }
  return [1, 1, 1];
}

function blendPx(buf: Uint8Array, w: number, h: number, x: number, y: number, rgba: Rgba): void {
  if (x < 0 || y < 0 || x >= w || y >= h || rgba[3] <= 0) return;
  const idx = (y * w + x) * 4;
  if (rgba[3] === 255) {
    buf[idx] = rgba[0];
    buf[idx + 1] = rgba[1];
    buf[idx + 2] = rgba[2];
    buf[idx + 3] = 255;
    return;
  }
  const a = rgba[3] / 255;
  const inv = 1 - a;
  buf[idx] = Math.min(255, Math.round(rgba[0] * a + buf[idx] * inv));
  buf[idx + 1] = Math.min(255, Math.round(rgba[1] * a + buf[idx + 1] * inv));
  buf[idx + 2] = Math.min(255, Math.round(rgba[2] * a + buf[idx + 2] * inv));
  buf[idx + 3] = Math.min(255, Math.max(buf[idx + 3], rgba[3]));
}

function drawThickLine(
  buf: Uint8Array,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  thickness: number,
  col: Rgba
): void {
  const steps = Math.max(1, Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))));
  const rad = Math.max(0, Math.floor((thickness - 1) * 0.5));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const cx = Math.round(x0 + (x1 - x0) * t);
    const cy = Math.round(y0 + (y1 - y0) * t);
    if (rad === 0) {
      blendPx(buf, w, h, cx, cy, col);
    } else {
      for (let dy = -rad; dy <= rad; dy++) {
        for (let dx = -rad; dx <= rad; dx++) {
          if (dx * dx + dy * dy <= (rad + 0.5) * (rad + 0.5)) {
            blendPx(buf, w, h, cx + dx, cy + dy, col);
          }
        }
      }
    }
  }
}

function drawFilledCircle(
  buf: Uint8Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  radius: number,
  fill: Rgba,
  stroke?: Rgba,
  strokeWidth = 1.5
): void {
  const r = Math.max(1, radius);
  const rSq = r * r;
  const innerSq = Math.max(0, r - strokeWidth) ** 2;
  const x0 = Math.max(0, Math.floor(cx - r - 1));
  const x1 = Math.min(w - 1, Math.ceil(cx + r + 1));
  const y0 = Math.max(0, Math.floor(cy - r - 1));
  const y1 = Math.min(h - 1, Math.ceil(cy + r + 1));

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
      if (d2 <= rSq) {
        if (stroke && d2 >= innerSq) {
          blendPx(buf, w, h, x, y, stroke);
        } else {
          blendPx(buf, w, h, x, y, fill);
        }
      }
    }
  }
}

function drawSoftRadialBlob(
  buf: Uint8Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  radius: number,
  rgb: [number, number, number],
  maxAlpha: number
): void {
  const r = Math.max(2, radius);
  const x0 = Math.max(0, Math.floor(cx - r));
  const x1 = Math.min(w - 1, Math.ceil(cx + r));
  const y0 = Math.max(0, Math.floor(cy - r));
  const y1 = Math.min(h - 1, Math.ceil(cy + r));
  const invRSq = 1 / (r * r);

  for (let y = y0; y <= y1; y++) {
    const dy = y - cy;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      const d2 = (dx * dx + dy * dy) * invRSq;
      if (d2 >= 1) continue;
      const falloff = (1 - d2) * (1 - d2);
      const a = Math.round(255 * maxAlpha * falloff);
      if (a > 0) {
        blendPx(buf, w, h, x, y, [rgb[0], rgb[1], rgb[2], a]);
      }
    }
  }
}

function drawFilledRect(
  buf: Uint8Array,
  w: number,
  h: number,
  x0Raw: number,
  y0Raw: number,
  rw: number,
  rh: number,
  fill: Rgba,
  border?: Rgba
): void {
  const x0 = Math.max(0, Math.round(x0Raw));
  const x1 = Math.min(w, Math.round(x0Raw + rw));
  const y0 = Math.max(0, Math.round(y0Raw));
  const y1 = Math.min(h, Math.round(y0Raw + rh));
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      if (border && (x === x0 || x === x1 - 1 || y === y0 || y === y1 - 1)) {
        blendPx(buf, w, h, x, y, border);
      } else {
        blendPx(buf, w, h, x, y, fill);
      }
    }
  }
}

function fillPolygonScanline(
  buf: Uint8Array,
  w: number,
  h: number,
  points: Vec2[],
  fill: Rgba
): void {
  if (points.length < 3 || fill[3] <= 0) return;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const [, y] of points) {
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const yStart = Math.max(0, Math.floor(minY));
  const yEnd = Math.min(h - 1, Math.ceil(maxY));
  for (let y = yStart; y <= yEnd; y++) {
    const py = y + 0.5;
    const xs: number[] = [];
    for (let i = 0; i < points.length; i++) {
      const [x0, y0] = points[i];
      const [x1, y1] = points[(i + 1) % points.length];
      if ((y0 <= py && y1 > py) || (y1 <= py && y0 > py)) {
        xs.push(x0 + ((py - y0) / (y1 - y0)) * (x1 - x0));
      }
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const x0 = Math.max(0, Math.floor(xs[k]));
      const x1 = Math.min(w - 1, Math.ceil(xs[k + 1]));
      for (let x = x0; x <= x1; x++) {
        blendPx(buf, w, h, x, y, fill);
      }
    }
  }
}

interface ScreenTriVertex {
  x: number;
  y: number;
  depth: number;
}

function rasterizeTriangleZ(
  buf: Uint8Array,
  zBuf: Float32Array | null,
  w: number,
  h: number,
  v0: ScreenTriVertex,
  v1: ScreenTriVertex,
  v2: ScreenTriVertex,
  color: Rgba
): void {
  const minX = Math.max(0, Math.floor(Math.min(v0.x, v1.x, v2.x)));
  const maxX = Math.min(w - 1, Math.ceil(Math.max(v0.x, v1.x, v2.x)));
  const minY = Math.max(0, Math.floor(Math.min(v0.y, v1.y, v2.y)));
  const maxY = Math.min(h - 1, Math.ceil(Math.max(v0.y, v1.y, v2.y)));
  if (minX > maxX || minY > maxY) return;

  const area = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
  if (Math.abs(area) < 0.01) return;
  const invArea = 1 / area;

  const e12x = v2.y - v1.y;
  const e12y = v1.x - v2.x;
  const e20x = v0.y - v2.y;
  const e20y = v2.x - v0.x;

  const sx = minX + 0.5;
  const sy = minY + 0.5;
  let w0Row = ((v1.x - sx) * (v2.y - sy) - (v1.y - sy) * (v2.x - sx)) * invArea;
  let w1Row = ((v2.x - sx) * (v0.y - sy) - (v2.y - sy) * (v0.x - sx)) * invArea;

  const dw0Dx = -e12x * invArea;
  const dw0Dy = -e12y * invArea;
  const dw1Dx = -e20x * invArea;
  const dw1Dy = -e20y * invArea;

  for (let y = minY; y <= maxY; y++) {
    let w0 = w0Row;
    let w1 = w1Row;
    const rowOff = y * w;
    for (let x = minX; x <= maxX; x++) {
      const w2 = 1 - w0 - w1;
      if (w0 >= -0.001 && w1 >= -0.001 && w2 >= -0.001) {
        const depth = w0 * v0.depth + w1 * v1.depth + w2 * v2.depth;
        if (zBuf) {
          const zIdx = rowOff + x;
          if (depth < zBuf[zIdx]) {
            zBuf[zIdx] = depth;
            blendPx(buf, w, h, x, y, color);
          }
        } else {
          blendPx(buf, w, h, x, y, color);
        }
      }
      w0 += dw0Dx;
      w1 += dw1Dx;
    }
    w0Row += dw0Dy;
    w1Row += dw1Dy;
  }
}

function rasterizeDepthTriangle(
  zBuf: Float32Array,
  size: number,
  v0: ScreenTriVertex,
  v1: ScreenTriVertex,
  v2: ScreenTriVertex
): void {
  const minX = Math.max(0, Math.floor(Math.min(v0.x, v1.x, v2.x)));
  const maxX = Math.min(size - 1, Math.ceil(Math.max(v0.x, v1.x, v2.x)));
  const minY = Math.max(0, Math.floor(Math.min(v0.y, v1.y, v2.y)));
  const maxY = Math.min(size - 1, Math.ceil(Math.max(v0.y, v1.y, v2.y)));
  if (minX > maxX || minY > maxY) return;
  const area = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
  if (Math.abs(area) < 0.01) return;
  const invArea = 1 / area;

  for (let y = minY; y <= maxY; y++) {
    const py = y + 0.5;
    for (let x = minX; x <= maxX; x++) {
      const px = x + 0.5;
      const w0 = ((v1.x - px) * (v2.y - py) - (v1.y - py) * (v2.x - px)) * invArea;
      const w1 = ((v2.x - px) * (v0.y - py) - (v2.y - py) * (v0.x - px)) * invArea;
      const w2 = 1 - w0 - w1;
      if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001) continue;
      const d = w0 * v0.depth + w1 * v1.depth + w2 * v2.depth;
      const idx = y * size + x;
      if (d < zBuf[idx]) zBuf[idx] = d;
    }
  }
}

function isLayerInFrustum(viewProj: Float32Array, pos: Vec3, radius: number): boolean {
  const r = Math.max(20, radius);
  const cx = viewProj[0] * pos[0] + viewProj[4] * pos[1] + viewProj[8] * pos[2] + viewProj[12];
  const cy = viewProj[1] * pos[0] + viewProj[5] * pos[1] + viewProj[9] * pos[2] + viewProj[13];
  const cw = viewProj[3] * pos[0] + viewProj[7] * pos[1] + viewProj[11] * pos[2] + viewProj[15];

  if (cw + r < 0.01) return false;
  const margin = Math.max(1.35, 1.35 + (r / Math.max(120, Math.abs(cw))) * 1.4);
  if (cw > 1) {
    const ndcX = cx / cw;
    const ndcY = cy / cw;
    if (Math.abs(ndcX) > margin || Math.abs(ndcY) > margin) return false;
  }
  return true;
}

function buildHeadlessShadowMap(
  evalFrame: EvaluatedFrame,
  ctx?: HeadlessRenderContext,
  baseDir?: string
): ShadowMapData | null {
  const shadowLight =
    evalFrame.lights.find((l) => l.castShadow) ??
    evalFrame.lights.find((l) => l.type === 'directional' || l.type === 'spot');
  if (!shadowLight) return null;

  const size = Math.min(512, Math.max(256, shadowLight.shadowMapSize ?? 512));
  const lightKey = JSON.stringify({
    pos: shadowLight.position,
    dir: shadowLight.direction,
    size,
    casters: evalFrame.layers
      .filter((ev): ev is EvaluatedLayer & { layer: Layer3D } => ev.layer.kind === '3d')
      .filter((ev) => ev.layer.meshType !== 'plane' && ev.layer.material.shadingModel !== 'water')
      .map((ev) => [ev.id, ev.position, ev.rotation, ev.scale, ev.layer.meshType === 'cloth' ? evalFrame.frameIndex : 0]),
  });

  if (ctx && ctx.shadowCacheKey === lightKey && ctx.cachedShadowMap) {
    return ctx.cachedShadowMap;
  }

  const depth =
    ctx && ctx.shadowSize === size
      ? ctx.shadowDepth.fill(1.0)
      : new Float32Array(size * size).fill(1.0);
  const lightPos: Vec3 = shadowLight.position
    ? [...shadowLight.position]
    : shadowLight.direction
      ? [
          -shadowLight.direction[0] * 900,
          -shadowLight.direction[1] * 900,
          -shadowLight.direction[2] * 900,
        ]
      : [420, 620, 480];

  const viewProj = mat4Multiply(
    mat4Ortho(-750, 750, -750, 750, 50, 2600),
    mat4LookAt(lightPos, [0, 0, 0])
  );

  for (const ev of evalFrame.layers) {
    if (ev.layer.kind !== '3d') continue;
    if (ev.layer.meshType === 'plane' || ev.layer.material.shadingModel === 'water') continue;
    if (ev.layer.meshType === 'gltf') ensureGltfLoadedForNode(ev.layer.gltfUrl, baseDir);

    const mesh = getLayerMesh(ev.layer, evalFrame.frameIndex, evalFrame.fps);
    const positions =
      ev.layer.skinWeights && ev.evaluatedBones
        ? applyLinearBlendSkinning(mesh.positions, ev.layer.skinWeights, ev.evaluatedBones)
        : mesh.positions;
    const model =
      ev.worldMatrix.length === 16
        ? new Float32Array(ev.worldMatrix)
        : mat4FromTRS(ev.position, ev.rotation, ev.scale);

    for (let i = 0; i < mesh.indices.length; i += 3) {
      const i0 = mesh.indices[i] * 3;
      const i1 = mesh.indices[i + 1] * 3;
      const i2 = mesh.indices[i + 2] * 3;
      const p0 = projectWorldPoint(
        transformPointMat4(model, [positions[i0], positions[i0 + 1], positions[i0 + 2]]),
        viewProj,
        size,
        size
      );
      const p1 = projectWorldPoint(
        transformPointMat4(model, [positions[i1], positions[i1 + 1], positions[i1 + 2]]),
        viewProj,
        size,
        size
      );
      const p2 = projectWorldPoint(
        transformPointMat4(model, [positions[i2], positions[i2 + 1], positions[i2 + 2]]),
        viewProj,
        size,
        size
      );
      if (!p0.visible && !p1.visible && !p2.visible) continue;
      rasterizeDepthTriangle(
        depth,
        size,
        { x: p0.x, y: p0.y, depth: p0.ndcZ * 0.5 + 0.5 },
        { x: p1.x, y: p1.y, depth: p1.ndcZ * 0.5 + 0.5 },
        { x: p2.x, y: p2.y, depth: p2.ndcZ * 0.5 + 0.5 }
      );
    }
  }

  const out: ShadowMapData = {
    size,
    depth,
    viewProj,
    bias: shadowLight.shadowBias ?? 0.004,
  };
  if (ctx && ctx.shadowSize === size) {
    ctx.shadowCacheKey = lightKey;
    ctx.cachedShadowMap = out;
  }
  return out;
}

function sampleShadowPcf3x3(shadow: ShadowMapData | null, worldPos: Vec3): number {
  if (!shadow) return 1.0;
  const p = projectWorldPoint(worldPos, shadow.viewProj, shadow.size, shadow.size);
  const d = p.ndcZ * 0.5 + 0.5;
  if (!p.visible || d > 0.99 || d < 0.01) return 1.0;
  const sx = Math.round(p.x);
  const sy = Math.round(p.y);
  if (sx < 1 || sy < 1 || sx >= shadow.size - 1 || sy >= shadow.size - 1) return 1.0;

  let lit = 0;
  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      const mapD = shadow.depth[(sy + oy) * shadow.size + (sx + ox)];
      lit += d - shadow.bias <= mapD ? 1 : 0.28;
    }
  }
  return lit / 9;
}

function draw3DGroundShadowRgba(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer,
  groundY: number
): void {
  if (ev.layer.kind !== '3d' || !ev.layer.castGroundShadow) return;
  const shadowProj = projectWorldPoint([ev.position[0], groundY, ev.position[2]], viewProj, w, h);
  if (!shadowProj.visible) return;
  const baseRad =
    ev.layer.radiusBottom ?? ev.layer.radius ?? (ev.layer.width ? ev.layer.width * 0.35 : 85);
  const heightAbove = Math.max(0, ev.position[1] - groundY);
  const shadowScale = Math.max(0.35, 1 - heightAbove / 520);
  const persp = (h * 0.95) / Math.max(120, shadowProj.w);
  const rx = Math.max(
    10,
    baseRad * 1.15 * Math.max(ev.scale[0], ev.scale[2]) * persp * shadowScale
  );
  const ry = Math.max(4, rx * 0.3);
  for (let dy = -Math.ceil(ry); dy <= Math.ceil(ry); dy++) {
    for (let dx = -Math.ceil(rx); dx <= Math.ceil(rx); dx++) {
      const d2 = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
      if (d2 <= 1) {
        const alpha = Math.round(255 * (1 - d2) * 0.52 * shadowScale * ev.opacity);
        blendPx(buf, w, h, Math.round(shadowProj.x + dx), Math.round(shadowProj.y + dy), [
          0,
          0,
          0,
          alpha,
        ]);
      }
    }
  }
}

function distributionGGX(ndoth: number, roughness: number): number {
  const a = roughness * roughness;
  const a2 = a * a;
  const denom = ndoth * ndoth * (a2 - 1) + 1;
  return a2 / Math.max(0.0001, Math.PI * denom * denom);
}

function geometrySchlickGGX(ndotv: number, roughness: number): number {
  const r = roughness + 1;
  const k = (r * r) / 8;
  return ndotv / Math.max(0.0001, ndotv * (1 - k) + k);
}

function rasterizeShaded3DMesh(
  buf: Uint8Array,
  zBuf: Float32Array,
  w: number,
  h: number,
  camera: EvaluatedCamera,
  viewProj: Float32Array,
  evalFrame: EvaluatedFrame,
  ev: EvaluatedLayer,
  shadowMap: ShadowMapData | null,
  renderPass: RenderPassMode,
  baseDir?: string
): void {
  if (ev.layer.kind !== '3d') return;
  const layer = ev.layer;
  const approxRadius =
    Math.max(
      layer.radius ?? 120,
      (layer.width ?? 160) * 0.65,
      (layer.height ?? 160) * 0.65,
      (layer.depth ?? 160) * 0.65
    ) * Math.max(Math.abs(ev.scale[0]), Math.abs(ev.scale[1]), Math.abs(ev.scale[2]), 1);

  if (!layer.fracture && !isLayerInFrustum(viewProj, ev.position, approxRadius)) {
    return;
  }

  if (layer.meshType === 'gltf') ensureGltfLoadedForNode(layer.gltfUrl, baseDir);

  const model =
    ev.worldMatrix.length === 16
      ? new Float32Array(ev.worldMatrix)
      : mat4FromTRS(ev.position, ev.rotation, ev.scale);
  const mat = layer.material;
  const baseRgb01 = parseHexRgb01(ev.colorOverride ?? mat.color);
  const alphaByte = Math.round(255 * Math.min(1, Math.max(0, ev.opacity)));
  const rimRgb01 = parseHexRgb01(mat.rimColor ?? '#DCE2EE');
  const sssRgb01 = parseHexRgb01(mat.subsurfaceColor ?? mat.color);
  const fog = evalFrame.environment.fog;
  const fogRgb01 = parseHexRgb01(fog.color);
  const fogSpan = Math.max(1, fog.far - fog.near);
  const albedoTexture = mat.albedoMap ? loadImageRgba(mat.albedoMap, baseDir) : null;
  const uvScale = mat.uvScale ?? 1;

  const keyLight =
    evalFrame.lights.find((l) => l.type === 'directional' || l.type === 'spot') ??
    evalFrame.lights[0];
  const rimLight = evalFrame.lights.find((l) => l.type === 'point');
  const ambientLight = evalFrame.lights.find((l) => l.type === 'ambient');

  const keyDir = vec3Normalize(
    (keyLight?.position as Vec3 | undefined) ??
      (keyLight?.direction as Vec3 | undefined) ??
      [360, 480, 560]
  );
  const keyRgb01 = parseHexRgb01(keyLight?.color ?? '#FFFFFF');
  const keyInt = keyLight?.intensity ?? 1.25;
  const rimPos = (rimLight?.position as Vec3 | undefined) ?? [-420, -200, -280];
  const rimLightRgb01 = parseHexRgb01(rimLight?.color ?? '#B8C2D4');
  const rimInt = rimLight?.intensity ?? 0.9;
  const ambInt = Math.max(0.22, ambientLight?.intensity ?? 0.35);
  const emissive = ev.emissiveIntensityOverride ?? mat.emissiveIntensity ?? 0;
  const outlineW = mat.outlineWidth ?? 0;
  const outlineRgb = parseHexRgba(mat.outlineColor ?? '#0B0C10', ev.opacity);
  const canCullBackface =
    ev.opacity > 0.98 &&
    !mat.wireframe &&
    mat.shadingModel !== 'glass' &&
    mat.shadingModel !== 'water' &&
    layer.meshType !== 'plane' &&
    layer.meshType !== 'cloth' &&
    layer.meshType !== 'customMesh';

  const drawSubGeometry = (
    positions: Float32Array,
    normals: Float32Array,
    indices: Uint32Array,
    wireEdges: Uint32Array,
    colors: Float32Array | undefined,
    uvs: Float32Array | undefined,
    subModel: Float32Array
  ): void => {
    const hasVertexColors = Boolean(colors && colors.length === positions.length);
    const hasUvs = Boolean(uvs && uvs.length >= (positions.length / 3) * 2);

    if (outlineW > 0.01 && renderPass === 'beauty' && !mat.wireframe) {
      const expand = outlineW * 1.45;
      for (let i = 0; i < indices.length; i += 3) {
        const i0 = indices[i] * 3;
        const i1 = indices[i + 1] * 3;
        const i2 = indices[i + 2] * 3;
        const wp0 = transformPointMat4(subModel, [
          positions[i0] + normals[i0] * expand,
          positions[i0 + 1] + normals[i0 + 1] * expand,
          positions[i0 + 2] + normals[i0 + 2] * expand,
        ]);
        const wp1 = transformPointMat4(subModel, [
          positions[i1] + normals[i1] * expand,
          positions[i1 + 1] + normals[i1 + 1] * expand,
          positions[i1 + 2] + normals[i1 + 2] * expand,
        ]);
        const wp2 = transformPointMat4(subModel, [
          positions[i2] + normals[i2] * expand,
          positions[i2 + 1] + normals[i2 + 1] * expand,
          positions[i2 + 2] + normals[i2 + 2] * expand,
        ]);
        const p0 = projectWorldPoint(wp0, viewProj, w, h);
        const p1 = projectWorldPoint(wp1, viewProj, w, h);
        const p2 = projectWorldPoint(wp2, viewProj, w, h);
        if (!p0.visible || !p1.visible || !p2.visible) continue;
        rasterizeTriangleZ(
          buf,
          zBuf,
          w,
          h,
          { x: p0.x, y: p0.y, depth: p0.w + 3.5 },
          { x: p1.x, y: p1.y, depth: p1.w + 3.5 },
          { x: p2.x, y: p2.y, depth: p2.w + 3.5 },
          outlineRgb
        );
      }
    }

    if (!mat.wireframe && renderPass !== 'wireframe') {
      for (let i = 0; i < indices.length; i += 3) {
        const idx0 = indices[i];
        const idx1 = indices[i + 1];
        const idx2 = indices[i + 2];
        const i0 = idx0 * 3;
        const i1 = idx1 * 3;
        const i2 = idx2 * 3;

        const wp0 = transformPointMat4(subModel, [positions[i0], positions[i0 + 1], positions[i0 + 2]]);
        const wp1 = transformPointMat4(subModel, [positions[i1], positions[i1 + 1], positions[i1 + 2]]);
        const wp2 = transformPointMat4(subModel, [positions[i2], positions[i2 + 1], positions[i2 + 2]]);

        const p0 = projectWorldPoint(wp0, viewProj, w, h);
        const p1 = projectWorldPoint(wp1, viewProj, w, h);
        const p2 = projectWorldPoint(wp2, viewProj, w, h);
        if (!p0.visible && !p1.visible && !p2.visible) continue;

        const n0 = transformNormalMat4(subModel, [normals[i0], normals[i0 + 1], normals[i0 + 2]]);
        const n1 = transformNormalMat4(subModel, [normals[i1], normals[i1 + 1], normals[i1 + 2]]);
        const n2 = transformNormalMat4(subModel, [normals[i2], normals[i2 + 1], normals[i2 + 2]]);
        const avgN = vec3Normalize([n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]]);

        const centroid: Vec3 = [
          (wp0[0] + wp1[0] + wp2[0]) / 3,
          (wp0[1] + wp1[1] + wp2[1]) / 3,
          (wp0[2] + wp1[2] + wp2[2]) / 3,
        ];
        const viewZ = (p0.w + p1.w + p2.w) / 3;
        const viewDir = vec3Normalize(vec3Sub(camera.position, centroid));

        if (canCullBackface) {
          const d0 = vec3Dot(n0, viewDir);
          const d1 = vec3Dot(n1, viewDir);
          const d2 = vec3Dot(n2, viewDir);
          if (d0 < -0.18 && d1 < -0.18 && d2 < -0.18) {
            continue;
          }
        }

        const faceDot = vec3Dot(avgN, viewDir);
        let N: Vec3 = faceDot < 0 ? [-avgN[0], -avgN[1], -avgN[2]] : avgN;

        if (renderPass === 'depth') {
          const d = Math.max(0, Math.min(1, 1 - (viewZ - 120) / 1800));
          const g = Math.round(d * 255);
          rasterizeTriangleZ(
            buf,
            zBuf,
            w,
            h,
            { x: p0.x, y: p0.y, depth: p0.w },
            { x: p1.x, y: p1.y, depth: p1.w },
            { x: p2.x, y: p2.y, depth: p2.w },
            [g, g, g, alphaByte]
          );
          continue;
        }
        if (renderPass === 'normal') {
          rasterizeTriangleZ(
            buf,
            zBuf,
            w,
            h,
            { x: p0.x, y: p0.y, depth: p0.w },
            { x: p1.x, y: p1.y, depth: p1.w },
            { x: p2.x, y: p2.y, depth: p2.w },
            [
              Math.round((N[0] * 0.5 + 0.5) * 255),
              Math.round((N[1] * 0.5 + 0.5) * 255),
              Math.round((N[2] * 0.5 + 0.5) * 255),
              alphaByte,
            ]
          );
          continue;
        }
        if (renderPass === 'silhouette') {
          rasterizeTriangleZ(
            buf,
            zBuf,
            w,
            h,
            { x: p0.x, y: p0.y, depth: p0.w },
            { x: p1.x, y: p1.y, depth: p1.w },
            { x: p2.x, y: p2.y, depth: p2.w },
            [255, 255, 255, alphaByte]
          );
          continue;
        }

        let ar = baseRgb01[0];
        let ag = baseRgb01[1];
        let ab = baseRgb01[2];
        if (hasVertexColors && colors) {
          ar = (colors[i0] + colors[i1] + colors[i2]) / 3;
          ag = (colors[i0 + 1] + colors[i1 + 1] + colors[i2 + 1]) / 3;
          ab = (colors[i0 + 2] + colors[i1 + 2] + colors[i2 + 2]) / 3;
        }
        const uvScaleArr = Array.isArray(mat.uvScale) ? mat.uvScale : undefined;
        const uvSx = uvScaleArr ? uvScaleArr[0] : (typeof mat.uvScale === 'number' ? mat.uvScale : 1);
        const uvSy = uvScaleArr ? uvScaleArr[1] : (typeof mat.uvScale === 'number' ? mat.uvScale : 1);
        const uvScalar = (uvSx + uvSy) * 0.5;
        if (albedoTexture) {
          const u = hasUvs && uvs
            ? ((uvs[idx0 * 2] + uvs[idx1 * 2] + uvs[idx2 * 2]) / 3) * uvSx
            : (centroid[0] * 0.004 + 0.5) * uvSx;
          const v = hasUvs && uvs
            ? ((uvs[idx0 * 2 + 1] + uvs[idx1 * 2 + 1] + uvs[idx2 * 2 + 1]) / 3) * uvSy
            : (centroid[2] * 0.004 + 0.5) * uvSy;
          const sampled = sampleBilinearRgba(albedoTexture, u, v);
          ar *= sampled[0];
          ag *= sampled[1];
          ab *= sampled[2];
        }
        if (mat.proceduralTexture) {
          const pc = evaluateProceduralTextureColor3D(centroid, mat.proceduralTexture, evalFrame.timeSec, uvScalar);
          ar = albedoTexture ? ar * 0.65 + pc[0] * 0.35 : pc[0];
          ag = albedoTexture ? ag * 0.65 + pc[1] * 0.35 : pc[1];
          ab = albedoTexture ? ab * 0.65 + pc[2] * 0.35 : pc[2];
          N = evaluateProceduralBumpNormal3D(
            centroid,
            N,
            mat.proceduralTexture,
            evalFrame.timeSec,
            mat.bumpStrength,
            uvScalar
          );
        }

        const ndotl = Math.max(0, vec3Dot(N, keyDir));
        const ndotv = Math.max(0.001, Math.abs(vec3Dot(N, viewDir)));
        const halfV = vec3Normalize([
          keyDir[0] + viewDir[0],
          keyDir[1] + viewDir[1],
          keyDir[2] + viewDir[2],
        ]);
        const ndoth = Math.max(0, vec3Dot(N, halfV));
        const shadowVis = sampleShadowPcf3x3(shadowMap, centroid);
        const rimDir = vec3Normalize(vec3Sub(rimPos, centroid));
        const fresnelPow = Math.pow(1 - ndotv, mat.rimPower ?? 3);
        const pointRim = Math.max(0, vec3Dot(N, rimDir)) * fresnelPow * rimInt;

        let r = ar;
        let g = ag;
        let b = ab;

        if (mat.shadingModel === 'unlit') {
          r = ar * (1 + emissive);
          g = ag * (1 + emissive);
          b = ab * (1 + emissive);
        } else if (mat.shadingModel === 'cel') {
          const bands = Math.max(2, mat.celBands ?? 4);
          const stepped = Math.floor(ndotl * shadowVis * bands) / Math.max(1, bands - 1);
          const celSpec = ndoth > 0.92 ? 0.32 * shadowVis : 0;
          const rim = fresnelPow * (mat.rimIntensity ?? 0.35);
          const gain = ambInt * 0.85 + stepped * keyInt * 0.82;
          r = ar * keyRgb01[0] * gain + keyRgb01[0] * celSpec + rimRgb01[0] * rim + ar * emissive;
          g = ag * keyRgb01[1] * gain + keyRgb01[1] * celSpec + rimRgb01[1] * rim + ag * emissive;
          b = ab * keyRgb01[2] * gain + keyRgb01[2] * celSpec + rimRgb01[2] * rim + ab * emissive;
        } else if (mat.shadingModel === 'glass' || mat.shadingModel === 'water') {
          const f0 = mat.shadingModel === 'water' ? 0.02 : 0.04;
          const fresnel = f0 + (1 - f0) * Math.pow(1 - ndotv, 4);
          const spec = Math.pow(ndoth, 96) * 1.45 * shadowVis;
          const skyT = Math.max(0, Math.min(1, N[1] * 0.5 + 0.5));
          const skyR = 0.16 + 0.62 * skyT;
          const skyG = 0.24 + 0.65 * skyT;
          const skyB = 0.34 + 0.65 * skyT;
          const wDiff = 0.32 + 0.68 * ndotl * shadowVis;
          r = ar * wDiff * (1 - fresnel * 0.7) + skyR * fresnel * 0.7 + spec + ar * emissive;
          g = ag * wDiff * (1 - fresnel * 0.7) + skyG * fresnel * 0.7 + spec + ag * emissive;
          b = ab * wDiff * (1 - fresnel * 0.7) + skyB * fresnel * 0.7 + spec + ab * emissive;
        } else {
          const rough = Math.max(0.05, Math.min(1, mat.roughness));
          const metal = Math.max(0, Math.min(1, mat.metalness));
          const f0r = 0.04 * (1 - metal) + ar * metal;
          const f0g = 0.04 * (1 - metal) + ag * metal;
          const f0b = 0.04 * (1 - metal) + ab * metal;
          const fTerm = Math.pow(1 - ndotv, 5);
          const fr = f0r + (1 - f0r) * fTerm;
          const fg = f0g + (1 - f0g) * fTerm;
          const fb = f0b + (1 - f0b) * fTerm;

          const D = distributionGGX(ndoth, rough);
          const G = geometrySchlickGGX(ndotv, rough) * geometrySchlickGGX(Math.max(0.001, ndotl), rough);
          const specDenom = Math.max(0.05, 4 * ndotv * Math.max(0.001, ndotl));
          const specScale = Math.min(2.2, (D * G) / specDenom) * ndotl * keyInt * shadowVis;
          const kdr = (1 - fr) * (1 - metal);
          const kdg = (1 - fg) * (1 - metal);
          const kdb = (1 - fb) * (1 - metal);
          const sss = Math.max(0, (-vec3Dot(N, keyDir) + 0.5) / 1.5) * (mat.subsurfaceIntensity ?? 0);
          const rim = fresnelPow * (mat.rimIntensity ?? 0);

          r =
            ar * (ambInt + emissive) +
            ((kdr * ar) / Math.PI * 2.2 + fr * specScale) * keyRgb01[0] * ndotl * keyInt * shadowVis +
            keyRgb01[0] * fr * specScale +
            sssRgb01[0] * sss +
            rimRgb01[0] * rim +
            rimLightRgb01[0] * pointRim;
          g =
            ag * (ambInt + emissive) +
            ((kdg * ag) / Math.PI * 2.2 + fg * specScale) * keyRgb01[1] * ndotl * keyInt * shadowVis +
            keyRgb01[1] * fg * specScale +
            sssRgb01[1] * sss +
            rimRgb01[1] * rim +
            rimLightRgb01[1] * pointRim;
          b =
            ab * (ambInt + emissive) +
            ((kdb * ab) / Math.PI * 2.2 + fb * specScale) * keyRgb01[2] * ndotl * keyInt * shadowVis +
            keyRgb01[2] * fb * specScale +
            sssRgb01[2] * sss +
            rimRgb01[2] * rim +
            rimLightRgb01[2] * pointRim;
        }

        if (fog.enabled) {
          const fogFactor = Math.min(1, Math.max(0, (viewZ - fog.near) / fogSpan));
          r += (fogRgb01[0] - r) * fogFactor;
          g += (fogRgb01[1] - g) * fogFactor;
          b += (fogRgb01[2] - b) * fogFactor;
        }

        rasterizeTriangleZ(
          buf,
          zBuf,
          w,
          h,
          { x: p0.x, y: p0.y, depth: p0.w },
          { x: p1.x, y: p1.y, depth: p1.w },
          { x: p2.x, y: p2.y, depth: p2.w },
          [
            Math.min(255, Math.max(0, Math.round(r * 255))),
            Math.min(255, Math.max(0, Math.round(g * 255))),
            Math.min(255, Math.max(0, Math.round(b * 255))),
            alphaByte,
          ]
        );
      }
    }

    if (renderPass === 'wireframe' || mat.wireframe || mat.wireframeColor) {
      const wireCol = parseHexRgba(
        mat.wireframeColor ?? mat.color,
        ev.opacity * (mat.wireframe || renderPass === 'wireframe' ? 0.95 : 0.35)
      );
      for (let i = 0; i < wireEdges.length; i += 2) {
        const i0 = wireEdges[i] * 3;
        const i1 = wireEdges[i + 1] * 3;
        const wp0 = transformPointMat4(subModel, [positions[i0], positions[i0 + 1], positions[i0 + 2]]);
        const wp1 = transformPointMat4(subModel, [positions[i1], positions[i1 + 1], positions[i1 + 2]]);
        const p0 = projectWorldPoint(wp0, viewProj, w, h);
        const p1 = projectWorldPoint(wp1, viewProj, w, h);
        if (p0.visible && p1.visible) {
          drawThickLine(buf, w, h, p0.x, p0.y, p1.x, p1.y, 1, wireCol);
        }
      }
    }
  };

  if (layer.fracture && ev.localTimeSec >= layer.fracture.triggerTimeSec) {
    const frac = evaluateVoronoiFracture(
      layer.fracture,
      layer.radius ?? 90,
      ev.localTimeSec,
      -620,
      layer.groundY ?? -140
    );
    for (const sh of frac.shards) {
      const subM = mat4Multiply(model, mat4FromTRS(sh.offset, sh.rotationDeg, [1, 1, 1]));
      const norms = new Float32Array(sh.vertices.length);
      for (let i = 0; i < norms.length; i += 3) {
        norms[i] = 0;
        norms[i + 1] = 1;
        norms[i + 2] = 0;
      }
      const wire = new Uint32Array(sh.indices.length * 2);
      for (let i = 0; i < sh.indices.length; i += 3) {
        wire[i * 2] = sh.indices[i];
        wire[i * 2 + 1] = sh.indices[i + 1];
        wire[i * 2 + 2] = sh.indices[i + 1];
        wire[i * 2 + 3] = sh.indices[i + 2];
        wire[i * 2 + 4] = sh.indices[i + 2];
        wire[i * 2 + 5] = sh.indices[i];
      }
      drawSubGeometry(sh.vertices, norms, sh.indices, wire, undefined, undefined, subM);
    }
    return;
  }

  const mesh = getLayerMesh(layer, evalFrame.frameIndex, evalFrame.fps);
  const positions =
    layer.skinWeights && ev.evaluatedBones
      ? applyLinearBlendSkinning(mesh.positions, layer.skinWeights, ev.evaluatedBones)
      : mesh.positions;
  drawSubGeometry(positions, mesh.normals, mesh.indices, mesh.wireEdges, mesh.colors, mesh.uvs, model);
}

function drawSkeletonBonesRgba(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  bones: EvaluatedBoneState[],
  opacity: number
): void {
  for (const b of bones) {
    const a = projectWorldPoint(b.worldHead, viewProj, w, h);
    const tail = projectWorldPoint(b.worldTail, viewProj, w, h);
    if (!a.visible && !tail.visible) continue;
    const persp = Math.max(0.25, (h * 0.8) / Math.max(120, (a.w + tail.w) * 0.5));
    const thick = Math.max(2, b.radius * 2 * persp);
    drawThickLine(buf, w, h, a.x, a.y, tail.x, tail.y, thick, parseHexRgba(b.color, opacity));
    drawFilledCircle(buf, w, h, a.x, a.y, Math.max(2, thick * 0.36), [11, 12, 16, Math.round(255 * opacity)]);
  }
}

function drawVolumeVoxelsRgba(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  voxels: EvaluatedVolumeVoxel[],
  layerOpacity: number
): void {
  for (const vox of voxels) {
    const proj = projectWorldPoint(vox.position, viewProj, w, h);
    if (!proj.visible) continue;
    const persp = Math.max(0.25, (h * 0.9) / Math.max(120, proj.w));
    const r = Math.max(3, vox.radius * persp);
    const alpha = Math.max(0, Math.min(1, vox.opacity * layerOpacity));
    if (alpha <= 0.01) continue;
    const rgb = parseHexRgba(vox.colorHex, 1);
    drawSoftRadialBlob(buf, w, h, proj.x, proj.y, r, [rgb[0], rgb[1], rgb[2]], alpha);
  }
}

function pointInTriangle(
  x: number,
  y: number,
  p0: { x: number; y: number },
  p1: { x: number; y: number },
  p2: { x: number; y: number }
): { w1: number; w2: number; w3: number } | null {
  const denominator = (p1.y - p2.y) * (p0.x - p2.x) + (p2.x - p1.x) * (p0.y - p2.y);
  if (Math.abs(denominator) < 1e-6) return null;
  const w1 = ((p1.y - p2.y) * (x - p2.x) + (p2.x - p1.x) * (y - p2.y)) / denominator;
  const w2 = ((p2.y - p0.y) * (x - p2.x) + (p0.x - p2.x) * (y - p2.y)) / denominator;
  const w3 = 1 - w1 - w2;
  if (w1 >= -1e-4 && w2 >= -1e-4 && w3 >= -1e-4) {
    return { w1, w2, w3 };
  }
  return null;
}

function rasterizeImagePlane(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer,
  baseDir?: string
): void {
  const layer = ev.layer as Layer25D;
  const hw = (layer.width * ev.scale[0]) / 2;
  const hh = (layer.height * ev.scale[1]) / 2;
  const model =
    ev.worldMatrix.length === 16
      ? new Float32Array(ev.worldMatrix)
      : mat4FromTRS(ev.position, ev.rotation, [1, 1, 1]);

  const localCorners: Vec3[] = [
    [-hw, hh, 0],
    [hw, hh, 0],
    [hw, -hh, 0],
    [-hw, -hh, 0],
  ];
  const screenPts = localCorners.map((c) => projectWorldPoint(transformPointMat4(model, c), viewProj, w, h));
  if (screenPts.some((p) => !p.visible)) return;

  const [c0, c1, c2, c3] = screenPts;
  const raster = layer.imageSrc ? loadImageRgba(layer.imageSrc, baseDir) : null;

  if (!raster) {
    const fillCol: Rgba = [32, 36, 44, Math.round(230 * ev.opacity)];
    const borderCol: Rgba = [245, 245, 240, Math.round(80 * ev.opacity)];
    rasterizeTriangleZ(buf, null, w, h, { x: c0.x, y: c0.y, depth: 0 }, { x: c1.x, y: c1.y, depth: 0 }, { x: c2.x, y: c2.y, depth: 0 }, fillCol);
    rasterizeTriangleZ(buf, null, w, h, { x: c0.x, y: c0.y, depth: 0 }, { x: c2.x, y: c2.y, depth: 0 }, { x: c3.x, y: c3.y, depth: 0 }, fillCol);
    drawThickLine(buf, w, h, c0.x, c0.y, c1.x, c1.y, 1, borderCol);
    drawThickLine(buf, w, h, c1.x, c1.y, c2.x, c2.y, 1, borderCol);
    drawThickLine(buf, w, h, c2.x, c2.y, c3.x, c3.y, 1, borderCol);
    drawThickLine(buf, w, h, c3.x, c3.y, c0.x, c0.y, 1, borderCol);
    drawTtfText(buf, w, h, `[Missing Image: ${layer.imageSrc ?? 'none'}]`, (c0.x + c2.x) * 0.5, (c0.y + c2.y) * 0.5, 10, [245, 245, 240, 200], 'center');
    return;
  }

  let minX = Math.floor(Math.min(c0.x, c1.x, c2.x, c3.x));
  let maxX = Math.ceil(Math.max(c0.x, c1.x, c2.x, c3.x));
  let minY = Math.floor(Math.min(c0.y, c1.y, c2.y, c3.y));
  let maxY = Math.ceil(Math.max(c0.y, c1.y, c2.y, c3.y));

  minX = Math.max(0, minX);
  maxX = Math.min(w - 1, maxX);
  minY = Math.max(0, minY);
  maxY = Math.min(h - 1, maxY);

  const fit = layer.fit ?? 'cover';
  const imgW = raster.width;
  const imgH = raster.height;
  const aspectImg = imgW / imgH;
  const quadW = Math.hypot(c1.x - c0.x, c1.y - c0.y);
  const quadH = Math.hypot(c3.x - c0.x, c3.y - c0.y);
  const aspectQuad = Math.max(1, quadW) / Math.max(1, quadH);

  for (let py = minY; py <= maxY; py++) {
    for (let px = minX; px <= maxX; px++) {
      let bary = pointInTriangle(px, py, c0, c1, c2);
      let uvU = 0;
      let uvV = 0;
      let inside = false;
      if (bary) {
        uvU = bary.w1 * 0 + bary.w2 * 1 + bary.w3 * 1;
        uvV = bary.w1 * 0 + bary.w2 * 0 + bary.w3 * 1;
        inside = true;
      } else {
        bary = pointInTriangle(px, py, c0, c2, c3);
        if (bary) {
          uvU = bary.w1 * 0 + bary.w2 * 1 + bary.w3 * 0;
          uvV = bary.w1 * 0 + bary.w2 * 1 + bary.w3 * 1;
          inside = true;
        }
      }

      if (!inside) continue;

      let finalU = uvU;
      let finalV = uvV;
      if (fit === 'cover') {
        if (aspectQuad > aspectImg) {
          const scaleY = aspectImg / aspectQuad;
          finalV = (uvV - 0.5) * scaleY + 0.5;
        } else {
          const scaleX = aspectQuad / aspectImg;
          finalU = (uvU - 0.5) * scaleX + 0.5;
        }
      } else if (fit === 'contain') {
        if (aspectQuad > aspectImg) {
          const scaleX = aspectQuad / aspectImg;
          finalU = (uvU - 0.5) / scaleX + 0.5;
        } else {
          const scaleY = aspectImg / aspectQuad;
          finalV = (uvV - 0.5) / scaleY + 0.5;
        }
        if (finalU < 0 || finalU > 1 || finalV < 0 || finalV > 1) {
          continue;
        }
      }

      finalU = Math.max(0, Math.min(1, finalU));
      finalV = Math.max(0, Math.min(1, finalV));

      const [r01, g01, b01, a01] = sampleBilinearRgba(raster, finalU, finalV);
      const alpha = a01 * ev.opacity;
      if (alpha > 0.01) {
        blendPx(buf, w, h, px, py, [
          Math.round(r01 * 255),
          Math.round(g01 * 255),
          Math.round(b01 * 255),
          Math.round(alpha * 255),
        ]);
      }
    }
  }

  const borderCol: Rgba = [245, 245, 240, Math.round(64 * ev.opacity)];
  drawThickLine(buf, w, h, c0.x, c0.y, c1.x, c1.y, 1, borderCol);
  drawThickLine(buf, w, h, c1.x, c1.y, c2.x, c2.y, 1, borderCol);
  drawThickLine(buf, w, h, c2.x, c2.y, c3.x, c3.y, 1, borderCol);
  drawThickLine(buf, w, h, c3.x, c3.y, c0.x, c0.y, 1, borderCol);
}

function rasterize25DCard(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer,
  baseDir?: string
): void {
  const layer = ev.layer as Layer25D;
  if (layer.planeType === 'imagePlane' || layer.imageSrc) {
    rasterizeImagePlane(buf, w, h, viewProj, ev, baseDir);
    return;
  }

  const hw = (layer.width * ev.scale[0]) / 2;
  const hh = (layer.height * ev.scale[1]) / 2;
  const model =
    ev.worldMatrix.length === 16
      ? new Float32Array(ev.worldMatrix)
      : mat4FromTRS(ev.position, ev.rotation, [1, 1, 1]);

  const localCorners: Vec3[] = [
    [-hw, hh, 0],
    [hw, hh, 0],
    [hw, -hh, 0],
    [-hw, -hh, 0],
  ];
  const screenPts = localCorners.map((c) => projectWorldPoint(transformPointMat4(model, c), viewProj, w, h));
  if (screenPts.some((p) => !p.visible)) return;

  const fillCol: Rgba = [24, 27, 32, Math.round(218 * ev.opacity)];
  const borderCol: Rgba = [245, 245, 240, Math.round(64 * ev.opacity)];
  const accentCol = parseHexRgba(layer.accentColor ?? '#E2E4E9', ev.opacity);

  const [c0, c1, c2, c3] = screenPts;
  rasterizeTriangleZ(buf, null, w, h, { x: c0.x, y: c0.y, depth: 0 }, { x: c1.x, y: c1.y, depth: 0 }, { x: c2.x, y: c2.y, depth: 0 }, fillCol);
  rasterizeTriangleZ(buf, null, w, h, { x: c0.x, y: c0.y, depth: 0 }, { x: c2.x, y: c2.y, depth: 0 }, { x: c3.x, y: c3.y, depth: 0 }, fillCol);

  drawThickLine(buf, w, h, c0.x, c0.y, c1.x, c1.y, 1.5, accentCol);
  drawThickLine(buf, w, h, c1.x, c1.y, c2.x, c2.y, 1, borderCol);
  drawThickLine(buf, w, h, c2.x, c2.y, c3.x, c3.y, 1, borderCol);
  drawThickLine(buf, w, h, c3.x, c3.y, c0.x, c0.y, 1, borderCol);

  const cardPxW = Math.hypot(c1.x - c0.x, c1.y - c0.y);
  const cardPxH = Math.hypot(c3.x - c0.x, c3.y - c0.y);
  const scale = Math.max(0.45, Math.min(1.6, cardPxH / 220));
  const leftX = (c0.x + c3.x) * 0.5 + 16 * scale;
  const topY = (c0.y + c1.y) * 0.5;
  const maxTextW = Math.max(20, cardPxW - 28 * scale);

  const titleFs = Math.max(9, Math.round(12 * scale));
  const subFs = Math.max(8, Math.round(10 * scale));
  const metricValFs = Math.max(12, Math.round(20 * scale));
  const metricLblFs = Math.max(8, Math.round(10 * scale));

  const titleLines = layer.title && cardPxW > 40 ? wrapTextLines(layer.title, titleFs, maxTextW) : [];
  const subtitleLines = layer.subtitle && cardPxW > 40 ? wrapTextLines(layer.subtitle, subFs, maxTextW) : [];

  let currentY = topY + 18 * scale;
  if (layer.metricLabel && cardPxW > 40) {
    drawTtfText(buf, w, h, layer.metricLabel, leftX, currentY, metricLblFs, [142, 146, 155, Math.round(255 * ev.opacity)], 'left', { maxWidth: maxTextW });
    currentY += 16 * scale;
  }
  if (layer.metricValue && cardPxW > 40) {
    drawTtfText(buf, w, h, layer.metricValue, leftX, currentY, metricValFs, accentCol, 'left', { maxWidth: maxTextW });
  }

  const bottomLimitY = topY + cardPxH - 12 * scale;
  const subLineH = subFs * 1.3;
  const titleLineH = titleFs * 1.3;
  const totalSubH = subtitleLines.length * subLineH;
  const totalTitleH = titleLines.length * titleLineH;
  const minGap = Math.max(10, 8 * scale);

  let subStartY = bottomLimitY - totalSubH;
  let titleStartY = subStartY - minGap - totalTitleH;
  const minTitleY = topY + 50 * scale;
  if (titleStartY < minTitleY) {
    titleStartY = minTitleY;
    subStartY = titleStartY + totalTitleH + minGap;
  }

  if (titleLines.length > 0 && cardPxW > 40) {
    let ty = titleStartY;
    for (const line of titleLines) {
      drawTtfText(buf, w, h, line, leftX, ty, titleFs, [245, 245, 240, Math.round(255 * ev.opacity)], 'left', { maxWidth: maxTextW });
      ty += titleLineH;
    }
  }

  if (subtitleLines.length > 0 && cardPxW > 40) {
    let sy = subStartY;
    for (const line of subtitleLines) {
      drawTtfText(buf, w, h, line, leftX, sy, subFs, [142, 146, 155, Math.round(255 * ev.opacity)], 'left', { maxWidth: maxTextW });
      sy += subLineH;
    }
  }
}

function rasterize27DLayer(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer
): void {
  const layer = ev.layer as Layer27D;
  const centerProj = projectWorldPoint(ev.position, viewProj, w, h);
  if (!centerProj.visible) return;
  const persp = (h * 1.15) / Math.max(120, centerProj.w);

  if (layer.castGroundShadow) {
    const groundY = layer.groundY ?? -160;
    const shadowProj = projectWorldPoint([ev.position[0], groundY, ev.position[2]], viewProj, w, h);
    if (shadowProj.visible) {
      const rx = Math.max(12, 46 * ev.scale[0] * persp);
      const ry = Math.max(4, rx * 0.28);
      for (let dy = -Math.ceil(ry); dy <= Math.ceil(ry); dy++) {
        for (let dx = -Math.ceil(rx); dx <= Math.ceil(rx); dx++) {
          const normD2 = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
          if (normD2 <= 1) {
            const falloff = (1 - normD2) * 0.6 * ev.opacity;
            blendPx(buf, w, h, Math.round(shadowProj.x + dx), Math.round(shadowProj.y + dy), [
              0,
              0,
              0,
              Math.round(255 * falloff),
            ]);
          }
        }
      }
    }
  }

  const sx = ev.scale[0] * persp;
  const sy = ev.scale[1] * persp;

  if (layer.rig?.type === 'stickman') {
    const geom = computeStickmanGeometry(layer.rig, ev.localTimeSec, 1);
    const toScreen = (pt: [number, number]): [number, number] => [
      centerProj.x + pt[0] * sx,
      centerProj.y - pt[1] * sy,
    ];

    for (const seg of geom.segments) {
      const [x0, y0] = toScreen([seg.x0, seg.y0]);
      const [x1, y1] = toScreen([seg.x1, seg.y1]);
      drawThickLine(buf, w, h, x0, y0, x1, y1, Math.max(2, seg.thickness * persp), parseHexRgba(seg.color, ev.opacity));
    }

    const vPts = geom.vestQuad.map(toScreen);
    const vestCol = parseHexRgba(geom.vestColor, ev.opacity);
    rasterizeTriangleZ(buf, null, w, h, { x: vPts[0][0], y: vPts[0][1], depth: 0 }, { x: vPts[1][0], y: vPts[1][1], depth: 0 }, { x: vPts[2][0], y: vPts[2][1], depth: 0 }, vestCol);
    rasterizeTriangleZ(buf, null, w, h, { x: vPts[0][0], y: vPts[0][1], depth: 0 }, { x: vPts[2][0], y: vPts[2][1], depth: 0 }, { x: vPts[3][0], y: vPts[3][1], depth: 0 }, vestCol);

    const [hx, hy] = toScreen(geom.headCenter);
    const hr = Math.max(5, geom.headRadius * persp);
    drawFilledCircle(buf, w, h, hx, hy, hr, [24, 27, 32, Math.round(255 * ev.opacity)], parseHexRgba(geom.inkColor, ev.opacity), Math.max(1.5, 2.5 * persp));
    drawFilledRect(buf, w, h, hx - hr * 1.08, hy - hr * 1.18, hr * 2.16, hr * 0.85, parseHexRgba(geom.helmetColor, ev.opacity));
  }

  if (layer.sprite?.label) {
    const bw = Math.max(70, layer.sprite.label.length * 7 + 18);
    const by = centerProj.y - 135 * sy;
    drawFilledRect(buf, w, h, centerProj.x - bw / 2, by - 11, bw, 22, [24, 27, 32, Math.round(230 * ev.opacity)], parseHexRgba(layer.sprite.badgeColor ?? '#E2E4E9', ev.opacity));
    drawTtfText(buf, w, h, layer.sprite.label, centerProj.x, by, 10, [245, 245, 240, Math.round(255 * ev.opacity)], 'center');
  }
}

function rasterizeCharacterRigLayer(
  buf: Uint8Array,
  zBuf: Float32Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer
): void {
  const ch = ev.characterState;
  if (!ch) return;
  const layer = ev.layer as CharacterRigLayer;
  const centerProj = projectWorldPoint(ev.position, viewProj, w, h);
  if (!centerProj.visible) return;
  const persp = (h * 1.15) / Math.max(120, centerProj.w);
  const sq = ch.squashScale;
  const sx = ev.scale[0] * sq[0] * persp;
  const sy = ev.scale[1] * sq[1] * persp;
  const baseZ = centerProj.w;

  const skinCol = parseHexRgba(ch.palette.skin, ev.opacity);
  const hairCol = parseHexRgba(ch.palette.hair, ev.opacity);
  const outfitCol = parseHexRgba(ch.palette.outfit, ev.opacity);
  const accentCol = parseHexRgba(ch.palette.accent, ev.opacity);
  const inkCol = parseHexRgba(ch.palette.ink, ev.opacity);
  const lineW = ch.style === '2.7d-toon' ? Math.max(2, 2.8 * persp) : Math.max(1.5, 2.0 * persp);

  const groundY = layer.groundY ?? -160;
  const shadowProj = projectWorldPoint([ev.position[0], groundY, ev.position[2]], viewProj, w, h);
  if (shadowProj.visible) {
    const rx = Math.max(14, 48 * ev.scale[0] * persp);
    const ry = Math.max(4, rx * 0.28);
    for (let dy = -Math.ceil(ry); dy <= Math.ceil(ry); dy++) {
      for (let dx = -Math.ceil(rx); dx <= Math.ceil(rx); dx++) {
        const d2 = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
        if (d2 <= 1) {
          blendPx(buf, w, h, Math.round(shadowProj.x + dx), Math.round(shadowProj.y + dy), [
            0,
            0,
            0,
            Math.round(255 * (1 - d2) * 0.55 * ev.opacity),
          ]);
        }
      }
    }
  }

  const pt = (lx: number, ly: number): [number, number] => [
    centerProj.x + lx * sx,
    centerProj.y - ly * sy,
  ];

  // Pose-driven limb offsets
  const t = ev.localTimeSec;
  let bobY = Math.sin(t * 2.4) * 2.5;
  let leftArmEnd: [number, number] = [-38, 12];
  let rightArmEnd: [number, number] = [38, 12];
  let legPhase = 0;

  if (ch.pose === 'celebrate') {
    bobY = Math.abs(Math.sin(t * 7.5)) * 10;
    leftArmEnd = [-46, 68 + Math.cos(t * 7.5) * 6];
    rightArmEnd = [46, 68 + Math.sin(t * 7.5) * 6];
  } else if (ch.pose === 'shock') {
    bobY = 6;
    leftArmEnd = [-44, 52];
    rightArmEnd = [44, 52];
  } else if (ch.pose === 'shrug') {
    leftArmEnd = [-38, 42];
    rightArmEnd = [38, 42];
  } else if (ch.pose === 'typing') {
    const tap = Math.sin(t * 14) * 5;
    leftArmEnd = [-22, 16 + tap];
    rightArmEnd = [22, 16 - tap];
  } else if (ch.pose === 'drill') {
    const vib = Math.sin(t * 28) * 3;
    leftArmEnd = [-30 + vib, 22];
    rightArmEnd = [44 + vib, 28];
  }

  // Optional badge accessory on chest/shoulder
  if (ch.accessories.includes('badge')) {
    const c0 = pt(6, 20 + bobY);
    drawFilledCircle(buf, w, h, c0[0], c0[1], Math.max(4, 7 * persp), accentCol, inkCol, 1);
  }

  // Legs
  const hipL = pt(-12, -16 + bobY);
  const hipR = pt(12, -16 + bobY);
  const footL = pt(-16 - legPhase * 16, -68 + Math.max(0, legPhase) * 10);
  const footR = pt(16 + legPhase * 16, -68 + Math.max(0, -legPhase) * 10);
  const pantCol = ch.style === 'stickman-3d' ? inkCol : [30, 41, 59, Math.round(255 * ev.opacity)] as Rgba;
  drawThickLine(buf, w, h, hipL[0], hipL[1], footL[0], footL[1], lineW * 2.2, pantCol);
  drawThickLine(buf, w, h, hipR[0], hipR[1], footR[0], footR[1], lineW * 2.2, pantCol);

  // Torso (layered quad for 2.7d-toon/3d-stylized or sleek core for stickman-3d)
  const shL = pt(-20, 32 + bobY);
  const shR = pt(20, 32 + bobY);
  if (ch.style !== 'stickman-3d') {
    const bL = pt(-17, -18 + bobY);
    const bR = pt(17, -18 + bobY);
    rasterizeTriangleZ(buf, zBuf, w, h, { x: shL[0], y: shL[1], depth: baseZ }, { x: shR[0], y: shR[1], depth: baseZ }, { x: bR[0], y: bR[1], depth: baseZ }, outfitCol);
    rasterizeTriangleZ(buf, zBuf, w, h, { x: shL[0], y: shL[1], depth: baseZ }, { x: bR[0], y: bR[1], depth: baseZ }, { x: bL[0], y: bL[1], depth: baseZ }, outfitCol);
    drawThickLine(buf, w, h, shL[0], shL[1], shR[0], shR[1], lineW, inkCol);
    drawThickLine(buf, w, h, shR[0], shR[1], bR[0], bR[1], lineW, inkCol);
    drawThickLine(buf, w, h, bR[0], bR[1], bL[0], bL[1], lineW, inkCol);
    drawThickLine(buf, w, h, bL[0], bL[1], shL[0], shL[1], lineW, inkCol);
  } else {
    const spineBot = pt(0, -16 + bobY);
    const spineTop = pt(0, 34 + bobY);
    drawThickLine(buf, w, h, spineBot[0], spineBot[1], spineTop[0], spineTop[1], lineW * 2.4, outfitCol);
  }

  // Arms & hands
  const lHand = pt(leftArmEnd[0], leftArmEnd[1] + bobY);
  const rHand = pt(rightArmEnd[0], rightArmEnd[1] + bobY);
  drawThickLine(buf, w, h, shL[0], shL[1], lHand[0], lHand[1], lineW * 1.9, outfitCol);
  drawThickLine(buf, w, h, shR[0], shR[1], rHand[0], rHand[1], lineW * 1.9, outfitCol);
  drawFilledCircle(buf, w, h, lHand[0], lHand[1], Math.max(3, 6 * persp), skinCol, inkCol, lineW * 0.7);
  drawFilledCircle(buf, w, h, rHand[0], rHand[1], Math.max(3, 6 * persp), skinCol, inkCol, lineW * 0.7);

  // Head
  const [hx, hy] = pt(0, ch.headLocalOffset[1] + bobY);
  const hr = Math.max(10, ch.headRadius * Math.max(sx, sy));
  drawFilledCircle(buf, w, h, hx, hy, hr, skinCol, inkCol, lineW);

  // Hair cap
  drawFilledCircle(buf, w, h, hx, hy - hr * 0.24, hr * 1.02, hairCol);
  drawFilledCircle(buf, w, h, hx, hy + hr * 0.08, hr * 0.86, skinCol);

  // Hat or headphones accessory
  if (ch.accessories.includes('hat')) {
    drawFilledRect(buf, w, h, hx - hr * 1.25, hy - hr * 0.92, hr * 2.5, hr * 0.28, accentCol, inkCol);
    drawFilledRect(buf, w, h, hx - hr * 0.8, hy - hr * 1.48, hr * 1.6, hr * 0.58, accentCol, inkCol);
  }
  if (ch.accessories.includes('headphones')) {
    drawFilledCircle(buf, w, h, hx - hr * 1.04, hy, Math.max(3, hr * 0.28), accentCol, inkCol, 1.5);
    drawFilledCircle(buf, w, h, hx + hr * 1.04, hy, Math.max(3, hr * 0.28), accentCol, inkCol, 1.5);
  }

  // Eyes (with deterministic blink closure)
  const eyeY = hy - hr * 0.04;
  const eyeSep = hr * 0.36;
  const eyeR = Math.max(2, hr * 0.16);
  const lidOpen = Math.max(0.08, 1 - ch.blinkAmount);

  if (lidOpen < 0.28) {
    drawThickLine(buf, w, h, hx - eyeSep - eyeR, eyeY, hx - eyeSep + eyeR, eyeY, Math.max(1.5, eyeR * 0.45), inkCol);
    drawThickLine(buf, w, h, hx + eyeSep - eyeR, eyeY, hx + eyeSep + eyeR, eyeY, Math.max(1.5, eyeR * 0.45), inkCol);
  } else {
    drawFilledCircle(buf, w, h, hx - eyeSep, eyeY, eyeR, [255, 255, 255, 255], inkCol, 1);
    drawFilledCircle(buf, w, h, hx + eyeSep, eyeY, eyeR, [255, 255, 255, 255], inkCol, 1);
    drawFilledCircle(buf, w, h, hx - eyeSep, eyeY, Math.max(1, eyeR * 0.55), inkCol);
    drawFilledCircle(buf, w, h, hx + eyeSep, eyeY, Math.max(1, eyeR * 0.55), inkCol);
  }

  // Eyebrows based on expression
  const browTilt =
    ch.expression === 'worried' || ch.expression === 'sad'
      ? -hr * 0.08
      : ch.expression === 'thinking'
        ? hr * 0.09
        : ch.expression === 'surprised' || ch.expression === 'shock'
          ? -hr * 0.14
          : 0;
  drawThickLine(buf, w, h, hx - eyeSep - eyeR, eyeY - eyeR * 1.45 - browTilt, hx - eyeSep + eyeR, eyeY - eyeR * 1.45 + browTilt, Math.max(1.5, eyeR * 0.45), hairCol);
  drawThickLine(buf, w, h, hx + eyeSep - eyeR, eyeY - eyeR * 1.45 + browTilt, hx + eyeSep + eyeR, eyeY - eyeR * 1.45 - browTilt, Math.max(1.5, eyeR * 0.45), hairCol);

  if (ch.accessories.includes('glasses')) {
    const gw = eyeR * 2.4;
    const gh = eyeR * 1.8;
    drawFilledRect(buf, w, h, hx - eyeSep - gw * 0.5, eyeY - gh * 0.5, gw, gh, [160, 210, 255, 38], inkCol);
    drawFilledRect(buf, w, h, hx + eyeSep - gw * 0.5, eyeY - gh * 0.5, gw, gh, [160, 210, 255, 38], inkCol);
    drawThickLine(buf, w, h, hx - eyeSep + gw * 0.5, eyeY, hx + eyeSep - gw * 0.5, eyeY, 1.5, inkCol);
  }

  // Viseme mouth shape driven by audio RMS/ZCR or mouthOpen keyframes
  const mouthY = hy + hr * 0.42;
  const mouthW = hr * (ch.mouthViseme === 'ee' ? 0.55 : ch.mouthViseme === 'oh' ? 0.28 : 0.42);
  const mouthH = Math.max(2, hr * 0.34 * ch.mouthOpen);
  if (ch.mouthViseme === 'closed' || ch.mouthOpen < 0.12) {
    const smile = ch.expression === 'happy' ? hr * 0.08 : 0;
    drawThickLine(buf, w, h, hx - mouthW * 0.8, mouthY - smile, hx, mouthY + smile, Math.max(1.5, hr * 0.08), inkCol);
    drawThickLine(buf, w, h, hx, mouthY + smile, hx + mouthW * 0.8, mouthY - smile, Math.max(1.5, hr * 0.08), inkCol);
  } else if (ch.mouthViseme === 'oh') {
    drawFilledCircle(buf, w, h, hx, mouthY, Math.max(2.5, mouthH * 0.9), [120, 24, 38, Math.round(255 * ev.opacity)], inkCol, 1.5);
  } else {
    drawFilledRect(buf, w, h, hx - mouthW * 0.5, mouthY - mouthH * 0.5, mouthW, mouthH, [120, 24, 38, Math.round(255 * ev.opacity)], inkCol);
    if (ch.mouthViseme === 'ee') {
      drawFilledRect(buf, w, h, hx - mouthW * 0.4, mouthY - mouthH * 0.45, mouthW * 0.8, Math.max(1, mouthH * 0.35), [250, 250, 252, Math.round(255 * ev.opacity)]);
    }
  }
}

function rasterizeVideoLayer(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer,
  baseDir?: string
): void {
  const layer = ev.layer as VideoLayer;
  const srcTime = ev.videoSourceTimeSec ?? 0;
  const decoder = getVideoClipDecoder(layer.src, baseDir, Math.min(960, w));
  const raster = decoder?.getFrameAtTime(srcTime) ?? loadImageRgba(layer.src, baseDir);
  if (!raster) return;

  const proj = projectWorldPoint(ev.position, viewProj, w, h);
  if (!proj.visible) return;
  const scale = layer.renderAs3DQuad ? (h * 1.12) / Math.max(120, proj.w) : 1;
  const targetW = Math.max(8, Math.round((layer.width ?? raster.width) * ev.scale[0] * scale));
  const targetH = Math.max(8, Math.round((layer.height ?? raster.height) * ev.scale[1] * scale));
  const x0 = Math.round(proj.x - targetW * 0.5);
  const y0 = Math.round(proj.y - targetH * 0.5);
  const x1 = Math.min(w - 1, x0 + targetW - 1);
  const y1 = Math.min(h - 1, y0 + targetH - 1);
  const xStart = Math.max(0, x0);
  const yStart = Math.max(0, y0);

  const keyEnabled = layer.chromaKey?.enabled === true;
  const keyRgb = keyEnabled ? parseHexRgb01(layer.chromaKey?.color ?? '#00FF00') : [0, 1, 0];
  const sim = layer.chromaKey?.similarity ?? 0.25;
  const smooth = Math.max(0.02, layer.chromaKey?.smoothness ?? 0.12);

  for (let py = yStart; py <= y1; py++) {
    const v = (py - y0) / Math.max(1, targetH - 1);
    for (let px = xStart; px <= x1; px++) {
      const u = (px - x0) / Math.max(1, targetW - 1);
      const [r01, g01, b01, a01] = sampleBilinearRgba(raster, u, v);
      let alpha = a01 * ev.opacity;
      if (keyEnabled) {
        const dist = Math.hypot(r01 - keyRgb[0], g01 - keyRgb[1], b01 - keyRgb[2]);
        if (dist <= sim) {
          alpha = 0;
        } else if (dist < sim + smooth) {
          alpha *= (dist - sim) / smooth;
        }
      }
      if (alpha > 0.01) {
        blendPx(buf, w, h, px, py, [
          Math.round(r01 * 255),
          Math.round(g01 * 255),
          Math.round(b01 * 255),
          Math.round(alpha * 255),
        ]);
      }
    }
  }
}

function rasterizeParticlesLayer(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer
): void {
  const layer = ev.layer as ParticleLayer;
  for (const p of ev.particles ?? []) {
    const proj = projectWorldPoint(p.position, viewProj, w, h);
    if (!proj.visible) continue;
    const persp = Math.max(0.25, (h * 0.85) / Math.max(120, proj.w));
    const r = Math.max(1.5, p.size * persp);
    const col = parseHexRgba(p.colorHex, ev.opacity * p.opacity);

    if (layer.preset === 'sparks') {
      const len = Math.max(r * 2, 10 * persp);
      const ang = Math.atan2(-p.velocity[1], p.velocity[0]);
      drawThickLine(
        buf,
        w,
        h,
        proj.x - Math.cos(ang) * len,
        proj.y - Math.sin(ang) * len,
        proj.x,
        proj.y,
        Math.max(1.5, r * 0.5),
        col
      );
      drawFilledCircle(buf, w, h, proj.x, proj.y, Math.max(1, r * 0.45), [255, 255, 255, col[3]]);
    } else {
      drawFilledCircle(buf, w, h, proj.x, proj.y, r, col);
    }
  }
}

function rasterize2DLayer(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer
): void {
  const layer = ev.layer as Layer2D;
  const proj = projectWorldPoint(ev.position, viewProj, w, h);
  if (!proj.visible) return;
  const scale = (h * 1.12) / Math.max(120, proj.w);

  if (layer.vector) {
    const v = layer.vector;
    const strokeCol = parseHexRgba(v.stroke ?? '#8E929B', ev.opacity);
    const strokeW = Math.max(1, (v.strokeWidth ?? 1.8) * scale);

    if ((v.shape === 'svgPath' || v.svgPath) && v.svgPath) {
      let polys = parseSvgPathToPolylines(v.svgPath, 12);
      if (v.morphToSvgPath) {
        polys = morphSvgPolylines(polys, parseSvgPathToPolylines(v.morphToSvgPath, 12), ev.morphProgress ?? v.morphProgress ?? 0);
      }
      polys = trimSvgPolylines(polys, ev.trimStart ?? v.trimStart ?? 0, ev.trimEnd ?? v.trimEnd ?? 1, ev.trimOffset ?? v.trimOffset ?? 0);
      const sX = ev.scale[0] * scale;
      const sY = ev.scale[1] * scale;
      for (const poly of polys) {
        const scrPts: Vec2[] = poly.points.map((pt) => [proj.x + pt[0] * sX, proj.y + pt[1] * sY]);
        if (v.fill && poly.closed) {
          fillPolygonScanline(buf, w, h, scrPts, parseHexRgba(v.fill, ev.opacity));
        }
        if (v.stroke || !v.fill) {
          for (let i = 0; i < scrPts.length - 1; i++) {
            drawThickLine(buf, w, h, scrPts[i][0], scrPts[i][1], scrPts[i + 1][0], scrPts[i + 1][1], strokeW, strokeCol);
          }
          if (poly.closed && scrPts.length > 2) {
            const last = scrPts[scrPts.length - 1];
            drawThickLine(buf, w, h, last[0], last[1], scrPts[0][0], scrPts[0][1], strokeW, strokeCol);
          }
        }
      }
    } else if (v.shape === 'polygon') {
      const pts: Vec2[] =
        v.points && v.points.length >= 3
          ? v.points.map((p) => [proj.x + p[0] * ev.scale[0] * scale, proj.y + p[1] * ev.scale[1] * scale])
          : (() => {
              const sides = Math.max(3, Math.round(v.sides ?? 6));
              const rad = (v.radius ?? 90) * ev.scale[0] * scale;
              return Array.from({ length: sides }, (_, idx): Vec2 => {
                const a = (idx / sides) * Math.PI * 2 - Math.PI / 2;
                return [proj.x + Math.cos(a) * rad, proj.y + Math.sin(a) * rad];
              });
            })();
      if (v.fill) {
        fillPolygonScanline(buf, w, h, pts, parseHexRgba(v.fill, ev.opacity));
      }
      if (v.stroke) {
        for (let i = 0; i < pts.length; i++) {
          const next = pts[(i + 1) % pts.length];
          drawThickLine(buf, w, h, pts[i][0], pts[i][1], next[0], next[1], strokeW, strokeCol);
        }
      }
    } else if (v.shape === 'circle' || v.shape === 'ring') {
      const rad = (v.radius ?? 90) * ev.scale[0] * scale;
      const segs = 48;
      if (v.shape === 'circle' && v.fill) {
        drawFilledCircle(buf, w, h, proj.x, proj.y, rad, parseHexRgba(v.fill, ev.opacity));
      }
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2;
        const a1 = ((i + 1) / segs) * Math.PI * 2;
        drawThickLine(buf, w, h, proj.x + Math.cos(a0) * rad, proj.y + Math.sin(a0) * rad, proj.x + Math.cos(a1) * rad, proj.y + Math.sin(a1) * rad, strokeW, strokeCol);
      }
    } else if (v.shape === 'rect') {
      const rw = (v.width ?? 200) * ev.scale[0] * scale;
      const rh = (v.height ?? 120) * ev.scale[1] * scale;
      const fill = v.fill ? parseHexRgba(v.fill, ev.opacity) : ([24, 27, 32, Math.round(180 * ev.opacity)] as Rgba);
      drawFilledRect(buf, w, h, proj.x - rw / 2, proj.y - rh / 2, rw, rh, fill, v.stroke ? strokeCol : undefined);
    } else if (v.shape === 'line') {
      const lw = (v.width ?? 220) * ev.scale[0] * scale;
      drawThickLine(buf, w, h, proj.x - lw / 2, proj.y, proj.x + lw / 2, proj.y, Math.max(1, (v.strokeWidth ?? 2) * scale), strokeCol);
    }
  }

  if (layer.chart) {
    const c = layer.chart;
    const cw = (c.width ?? 360) * scale;
    const ch = (c.height ?? 190) * scale;
    const x0 = proj.x - cw / 2;
    const y0 = proj.y - ch / 2;
    drawFilledRect(buf, w, h, x0, y0, cw, ch, [24, 27, 32, Math.round(230 * ev.opacity)], [245, 245, 240, Math.round(50 * ev.opacity)]);
    if (c.title) {
      drawTtfText(buf, w, h, c.title, x0 + 16 * scale, y0 + 16 * scale, Math.max(8, Math.round(11 * scale)), [226, 228, 233, 255], 'left');
    }
    const maxVal = c.maxValue ?? Math.max(1, ...c.data.map((d) => d.value));
    const prog = ev.chartProgress ?? 1;
    const pad = 22 * scale;
    const plotW = cw - pad * 2;
    const plotH = ch - pad * 2 - 14 * scale;
    const baseY = y0 + ch - pad;

    if (c.type === 'bar') {
      const slot = plotW / Math.max(1, c.data.length);
      const bw = Math.max(6, slot * 0.56);
      c.data.forEach((d, idx) => {
        const bh = Math.max(2, (d.value / maxVal) * plotH * prog);
        const bx = x0 + pad + idx * slot + (slot - bw) / 2;
        drawFilledRect(buf, w, h, bx, baseY - bh, bw, bh, parseHexRgba(d.color ?? '#E2E4E9', ev.opacity));
        drawTtfText(buf, w, h, d.label, bx + bw / 2, baseY + 10 * scale, Math.max(8, Math.round(9 * scale)), [142, 146, 155, 255], 'center');
      });
    } else if (c.data.length >= 2) {
      for (let i = 0; i < c.data.length - 1; i++) {
        const xA = x0 + pad + (i / (c.data.length - 1)) * plotW;
        const yA = baseY - (c.data[i].value / maxVal) * plotH * prog;
        const xB = x0 + pad + ((i + 1) / (c.data.length - 1)) * plotW;
        const yB = baseY - (c.data[i + 1].value / maxVal) * plotH * prog;
        drawThickLine(buf, w, h, xA, yA, xB, yB, 2, [226, 228, 233, Math.round(255 * ev.opacity)]);
      }
    }
  }

  if (layer.codeBlock) {
    const cb = layer.codeBlock;
    const cw = (cb.width ?? 400) * scale;
    const ch = (cb.height ?? 180) * scale;
    const x0 = proj.x - cw / 2;
    const y0 = proj.y - ch / 2;
    drawFilledRect(buf, w, h, x0, y0, cw, ch, [24, 27, 32, Math.round(240 * ev.opacity)], [245, 245, 240, Math.round(52 * ev.opacity)]);
    drawTtfText(buf, w, h, cb.language.toUpperCase(), x0 + 14 * scale, y0 + 16 * scale, Math.max(8, Math.round(10 * scale)), [142, 146, 155, 255], 'left');
    const lines = cb.code.split('\n');
    const reveal = ev.codeRevealProgress ?? 1;
    let rem = Math.floor(cb.code.length * reveal);
    lines.forEach((ln, idx) => {
      const ly = y0 + (36 + idx * 18) * scale;
      if (ly > y0 + ch - 10) return;
      const slice = ln.slice(0, Math.max(0, rem));
      rem -= ln.length + 1;
      drawTtfText(buf, w, h, `${idx + 1} ${slice}`, x0 + 14 * scale, ly, Math.max(8, Math.round(11 * scale)), [226, 228, 233, Math.round(255 * ev.opacity)], 'left', {
        fontPath: '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf',
      });
    });
  }

  if (layer.text) {
    const txt = layer.text;
    const fontPx = Math.max(10, Math.round(txt.fontSize * 0.62 * ev.scale[0] * scale));
    const col = parseHexRgba(txt.color, ev.opacity);
    const align = txt.align ?? 'center';
    const visibleContent =
      ev.glyphs && ev.glyphs.length > 0
        ? ev.glyphs.filter((g) => g.opacity > 0.15).map((g) => g.text).join('')
        : txt.content;

    const strokeCol = txt.strokeColor
      ? parseHexRgba(txt.strokeColor, ev.opacity)
      : ([0, 0, 0, Math.round(180 * ev.opacity)] as Rgba);
    drawTtfText(buf, w, h, visibleContent, proj.x, proj.y, fontPx, col, align, {
      fontPath: txt.fontPath,
      strokeColor: strokeCol,
      strokeWidth: txt.strokeWidth ? Math.max(1, Math.round(txt.strokeWidth * scale)) : 1,
      maxWidth: w * 0.9,
      lineHeight: txt.lineHeight,
    });
  }
}

const POISSON_8: Array<[number, number]> = [
  [-0.613, 0.592],
  [0.17, 0.875],
  [0.712, 0.341],
  [0.448, -0.716],
  [-0.391, -0.822],
  [-0.867, -0.244],
  [0.095, -0.312],
  [-0.228, 0.247],
];

function applySsao(
  rgba: Uint8Array,
  zBuf: Float32Array,
  w: number,
  h: number,
  cfg: SsaoConfig,
  ctx?: HeadlessRenderContext
): void {
  const hw = ctx ? ctx.halfW : Math.max(16, Math.floor(w / 2));
  const hh = ctx ? ctx.halfH : Math.max(16, Math.floor(h / 2));
  const occRaw = ctx ? ctx.ssaoRaw : new Float32Array(hw * hh);
  const occBlur = ctx ? ctx.ssaoBlur : new Float32Array(hw * hh);

  const radius = Math.max(3, Math.min(48, cfg.radius ?? 18)) * 0.5;
  const bias = Math.max(0.5, cfg.bias ?? 4.0);
  const intensity = Math.max(0, Math.min(2.0, cfg.intensity ?? 0.55));
  const taps = Math.max(4, Math.min(8, cfg.samples ?? 8));
  const seed = cfg.seed ?? 97;

  for (let y = 0; y < hh; y++) {
    const fy = Math.min(h - 1, y * 2);
    for (let x = 0; x < hw; x++) {
      const fx = Math.min(w - 1, x * 2);
      const d = zBuf[fy * w + fx];
      if (!Number.isFinite(d) || d > 50000) {
        occRaw[y * hw + x] = 0;
        continue;
      }

      const hVal = ((Math.imul(x + 17, 73856093) ^ Math.imul(y + 31, 19349663) ^ seed) >>> 0) % 628;
      const ang = hVal * 0.01;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);

      let occ = 0;
      for (let t = 0; t < taps; t++) {
        const [ox, oy] = POISSON_8[t];
        const rx = (ox * ca - oy * sa) * radius;
        const ry = (ox * sa + oy * ca) * radius;
        const sx = Math.max(0, Math.min(w - 1, Math.round(fx + rx)));
        const sy = Math.max(0, Math.min(h - 1, Math.round(fy + ry)));
        const sd = zBuf[sy * w + sx];
        if (Number.isFinite(sd) && sd < d - bias && d - sd < radius * 16) {
          occ += 1;
        }
      }
      occRaw[y * hw + x] = occ / taps;
    }
  }

  // Bilateral box blur preserving depth edges
  for (let y = 0; y < hh; y++) {
    for (let x = 0; x < hw; x++) {
      const cDepth = zBuf[Math.min(h - 1, y * 2) * w + Math.min(w - 1, x * 2)];
      let sum = 0;
      let weightSum = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = Math.max(0, Math.min(hh - 1, y + dy));
        for (let dx = -1; dx <= 1; dx++) {
          const nx = Math.max(0, Math.min(hw - 1, x + dx));
          const nDepth = zBuf[Math.min(h - 1, ny * 2) * w + Math.min(w - 1, nx * 2)];
          const diff = Number.isFinite(cDepth) && Number.isFinite(nDepth) ? Math.abs(cDepth - nDepth) : 0;
          const wt = diff > 65 ? 0.1 : 1.0;
          sum += occRaw[ny * hw + nx] * wt;
          weightSum += wt;
        }
      }
      occBlur[y * hw + x] = weightSum > 0 ? sum / weightSum : occRaw[y * hw + x];
    }
  }

  for (let y = 0; y < h; y++) {
    const hy = Math.min(hh - 1, y >> 1);
    for (let x = 0; x < w; x++) {
      const hx = Math.min(hw - 1, x >> 1);
      const darken = Math.max(0.25, 1 - occBlur[hy * hw + hx] * intensity);
      const oi = (y * w + x) * 4;
      rgba[oi] = Math.round(rgba[oi] * darken);
      rgba[oi + 1] = Math.round(rgba[oi + 1] * darken);
      rgba[oi + 2] = Math.round(rgba[oi + 2] * darken);
    }
  }
}

function applyDepthOfField(
  rgba: Uint8Array,
  zBuf: Float32Array,
  w: number,
  h: number,
  dof: CameraDofConfig,
  ctx?: HeadlessRenderContext
): void {
  const aperture = Math.max(0, Math.min(1, dof.aperture));
  const maxBlur = Math.max(1, Math.min(16, Math.round(dof.maxBlur)));
  const focal = Math.max(50, dof.focalDistance);
  if (aperture < 0.01) return;

  const tmp = ctx ? ctx.dofTmp : new Float32Array(w * h * 4);
  const computeCoc = (d: number): number => {
    if (!Number.isFinite(d) || d > 50000) return maxBlur * aperture;
    const coc = (Math.abs(d - focal) / focal) * aperture * maxBlur * 2.2;
    return Math.max(0, Math.min(maxBlur, Math.round(coc)));
  };

  // Pass 1: Horizontal separable CoC blur
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const rad = computeCoc(zBuf[row + x]);
      const ti = (row + x) * 4;
      if (rad <= 0) {
        const si = ti;
        tmp[ti] = rgba[si];
        tmp[ti + 1] = rgba[si + 1];
        tmp[ti + 2] = rgba[si + 2];
        tmp[ti + 3] = rgba[si + 3];
        continue;
      }
      let r = 0, g = 0, b = 0, wt = 0;
      const step = rad > 6 ? 2 : 1;
      for (let k = -rad; k <= rad; k += step) {
        const sx = Math.max(0, Math.min(w - 1, x + k));
        const si = (row + sx) * 4;
        r += rgba[si];
        g += rgba[si + 1];
        b += rgba[si + 2];
        wt++;
      }
      tmp[ti] = r / wt;
      tmp[ti + 1] = g / wt;
      tmp[ti + 2] = b / wt;
      tmp[ti + 3] = 255;
    }
  }

  // Pass 2: Vertical separable CoC blur
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const rad = computeCoc(zBuf[row + x]);
      if (rad <= 0) continue;
      let r = 0, g = 0, b = 0, wt = 0;
      const step = rad > 6 ? 2 : 1;
      for (let k = -rad; k <= rad; k += step) {
        const sy = Math.max(0, Math.min(h - 1, y + k));
        const si = (sy * w + x) * 4;
        r += tmp[si];
        g += tmp[si + 1];
        b += tmp[si + 2];
        wt++;
      }
      const oi = (row + x) * 4;
      rgba[oi] = Math.round(r / wt);
      rgba[oi + 1] = Math.round(g / wt);
      rgba[oi + 2] = Math.round(b / wt);
    }
  }
}

function applyHeadlessGodRays(
  rgba: Uint8Array,
  viewProj: Float32Array,
  camera: EvaluatedCamera,
  w: number,
  h: number,
  sunDirection: Vec3,
  sunColor: string,
  cfg: { intensity: number; decay: number; density: number; samples?: number },
  ctx?: HeadlessRenderContext
): void {
  const sunWorld: Vec3 = [
    camera.target[0] + sunDirection[0] * 1400,
    camera.target[1] + sunDirection[1] * 1400,
    camera.target[2] + sunDirection[2] * 1400,
  ];
  const proj = projectWorldPoint(sunWorld, viewProj, w, h);
  const sx = proj.visible ? proj.x : w * 0.72;
  const sy = proj.visible ? proj.y : h * 0.22;

  const dw = ctx ? ctx.quarterW : Math.max(16, Math.floor(w / 4));
  const dh = ctx ? ctx.quarterH : Math.max(16, Math.floor(h / 4));
  const rays = ctx ? ctx.godRaysBuf : new Float32Array(dw * dh);
  const sunX = (sx / w) * dw;
  const sunY = (sy / h) * dh;
  const sunRgb = parseHexRgb01(sunColor);
  const samples = Math.max(8, Math.min(24, cfg.samples ?? 16));
  const decay = Math.max(0.75, Math.min(0.99, cfg.decay));
  const density = Math.max(0.1, Math.min(2, cfg.density));
  const intensity = Math.max(0, Math.min(2, cfg.intensity));

  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      let cx = x;
      let cy = y;
      const stepX = ((x - sunX) / samples) * density;
      const stepY = ((y - sunY) / samples) * density;
      let illum = 1.0;
      let accum = 0;
      for (let s = 0; s < samples; s++) {
        cx -= stepX;
        cy -= stepY;
        const ix = Math.max(0, Math.min(dw - 1, Math.round(cx)));
        const iy = Math.max(0, Math.min(dh - 1, Math.round(cy)));
        const fx = Math.min(w - 1, Math.floor((ix / dw) * w));
        const fy = Math.min(h - 1, Math.floor((iy / dh) * h));
        const si = (fy * w + fx) * 4;
        const lum = (0.2126 * rgba[si] + 0.7152 * rgba[si + 1] + 0.0722 * rgba[si + 2]) / 255;
        if (lum > 0.3) accum += lum * illum;
        illum *= decay;
      }
      rays[y * dw + x] = Math.min(1, (accum / samples) * intensity * 1.7);
    }
  }

  for (let y = 0; y < h; y++) {
    const fy = (y / h) * (dh - 1);
    const y0 = Math.floor(fy);
    const y1 = Math.min(dh - 1, y0 + 1);
    const ty = fy - y0;
    for (let x = 0; x < w; x++) {
      const fx = (x / w) * (dw - 1);
      const x0 = Math.floor(fx);
      const x1 = Math.min(dw - 1, x0 + 1);
      const tx = fx - x0;
      const v0 = rays[y0 * dw + x0] * (1 - tx) + rays[y0 * dw + x1] * tx;
      const v1 = rays[y1 * dw + x0] * (1 - tx) + rays[y1 * dw + x1] * tx;
      const v = (v0 * (1 - ty) + v1 * ty) * 255;
      const oi = (y * w + x) * 4;
      rgba[oi] = Math.min(255, Math.round(rgba[oi] + v * sunRgb[0]));
      rgba[oi + 1] = Math.min(255, Math.round(rgba[oi + 1] + v * sunRgb[1]));
      rgba[oi + 2] = Math.min(255, Math.round(rgba[oi + 2] + v * sunRgb[2]));
    }
  }
}

function applyHeadlessBloom(
  rgba: Uint8Array,
  w: number,
  h: number,
  threshold: number,
  intensity: number,
  ctx?: HeadlessRenderContext
): void {
  const dw = ctx ? ctx.quarterW : Math.max(16, Math.floor(w / 4));
  const dh = ctx ? ctx.quarterH : Math.max(16, Math.floor(h / 4));
  const bright = ctx ? ctx.bloomBright : new Float32Array(dw * dh * 3);
  const tmp = ctx ? ctx.bloomTmp : new Float32Array(dw * dh * 3);
  bright.fill(0);

  const thresh255 = Math.max(10, Math.min(254, threshold * 255));
  for (let dy = 0; dy < dh; dy++) {
    const sy = Math.min(h - 1, Math.floor((dy + 0.5) * (h / dh)));
    for (let dx = 0; dx < dw; dx++) {
      const sx = Math.min(w - 1, Math.floor((dx + 0.5) * (w / dw)));
      const si = (sy * w + sx) * 4;
      const r = rgba[si];
      const g = rgba[si + 1];
      const b = rgba[si + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (lum > thresh255) {
        const gain = (lum - thresh255) / Math.max(1, 255 - thresh255);
        const di = (dy * dw + dx) * 3;
        bright[di] = r * gain;
        bright[di + 1] = g * gain;
        bright[di + 2] = b * gain;
      }
    }
  }

  const rad = 3;
  const span = rad * 2 + 1;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -rad; k <= rad; k++) {
        const sx = Math.max(0, Math.min(dw - 1, x + k));
        const si = (y * dw + sx) * 3;
        r += bright[si];
        g += bright[si + 1];
        b += bright[si + 2];
      }
      const di = (y * dw + x) * 3;
      tmp[di] = r / span;
      tmp[di + 1] = g / span;
      tmp[di + 2] = b / span;
    }
  }
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -rad; k <= rad; k++) {
        const sy = Math.max(0, Math.min(dh - 1, y + k));
        const si = (sy * dw + x) * 3;
        r += tmp[si];
        g += tmp[si + 1];
        b += tmp[si + 2];
      }
      const di = (y * dw + x) * 3;
      bright[di] = r / span;
      bright[di + 1] = g / span;
      bright[di + 2] = b / span;
    }
  }

  const scaleInt = Math.max(0, Math.min(1.5, intensity));
  for (let y = 0; y < h; y++) {
    const fy = (y / h) * (dh - 1);
    const y0 = Math.floor(fy);
    const y1 = Math.min(dh - 1, y0 + 1);
    const ty = fy - y0;
    for (let x = 0; x < w; x++) {
      const fx = (x / w) * (dw - 1);
      const x0 = Math.floor(fx);
      const x1 = Math.min(dw - 1, x0 + 1);
      const tx = fx - x0;
      const i00 = (y0 * dw + x0) * 3;
      const i10 = (y0 * dw + x1) * 3;
      const i01 = (y1 * dw + x0) * 3;
      const i11 = (y1 * dw + x1) * 3;
      const br = (bright[i00] * (1 - tx) + bright[i10] * tx) * (1 - ty) + (bright[i01] * (1 - tx) + bright[i11] * tx) * ty;
      const bg = (bright[i00 + 1] * (1 - tx) + bright[i10 + 1] * tx) * (1 - ty) + (bright[i01 + 1] * (1 - tx) + bright[i11 + 1] * tx) * ty;
      const bb = (bright[i00 + 2] * (1 - tx) + bright[i10 + 2] * tx) * (1 - ty) + (bright[i01 + 2] * (1 - tx) + bright[i11 + 2] * tx) * ty;
      const oi = (y * w + x) * 4;
      rgba[oi] = Math.min(255, Math.round(rgba[oi] + br * scaleInt));
      rgba[oi + 1] = Math.min(255, Math.round(rgba[oi + 1] + bg * scaleInt));
      rgba[oi + 2] = Math.min(255, Math.round(rgba[oi + 2] + bb * scaleInt));
    }
  }
}

function getOrBuildVignetteLut(
  w: number,
  h: number,
  vignette: number,
  ctx?: HeadlessRenderContext
): Float32Array {
  const key = `${w}x${h}:${vignette.toFixed(4)}`;
  if (ctx && ctx.vignetteLutKey === key) return ctx.vignetteLut;
  const lut = ctx ? ctx.vignetteLut : new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ny = (y / h) * 2 - 1;
    const ny2 = ny * ny;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const nx = (x / w) * 2 - 1;
      lut[row + x] = Math.max(0.1, 1 - (nx * nx + ny2) * vignette * 0.45);
    }
  }
  if (ctx) ctx.vignetteLutKey = key;
  return lut;
}

function applyHeadlessCinemaPostProcess(
  rgba: Uint8Array,
  w: number,
  h: number,
  cfg: PostProcessConfig,
  frameIndex: number,
  ctx?: HeadlessRenderContext
): void {
  const tone = cfg.toneMapping ?? 'none';
  const exposure = cfg.exposure ?? 1;
  const contrast = cfg.contrast ?? 1;
  const saturation = cfg.saturation ?? 1;
  const ca = cfg.chromaticAberration ?? 0;
  const vignette = cfg.vignette ?? 0;
  const grain = cfg.filmGrain ?? 0;
  const grade = cfg.colorGrade;

  const needsPass =
    tone !== 'none' ||
    Math.abs(exposure - 1) > 0.005 ||
    Math.abs(contrast - 1) > 0.005 ||
    Math.abs(saturation - 1) > 0.005 ||
    ca > 0.001 ||
    vignette > 0.001 ||
    grain > 0.001 ||
    Boolean(grade);

  if (needsPass) {
    let copy: Uint8Array | null = null;
    if (ca > 0.001) {
      copy = ctx ? ctx.copyBuf : new Uint8Array(rgba.length);
      copy.set(rgba);
    }
    const caPx = Math.round(ca * 8);
    const rng = mulberry32((frameIndex * 7919 + 1337) >>> 0);
    const sh = grade?.shadowsRgb ?? [1, 1, 1];
    const mid = grade?.midtonesRgb ?? [1, 1, 1];
    const hi = grade?.highlightsRgb ?? [1, 1, 1];
    const lut = ctx?.acesGammaLut;
    const vigLut = vignette > 0.001 ? getOrBuildVignetteLut(w, h, vignette, ctx) : null;
    const lutScale = (LUT_SIZE - 1) / LUT_MAX_LINEAR;

    for (let y = 0; y < h; y++) {
      const rowOff = y * w;
      for (let x = 0; x < w; x++) {
        const px = rowOff + x;
        const i = px * 4;
        let r = rgba[i] / 255;
        let g = rgba[i + 1] / 255;
        let b = rgba[i + 2] / 255;

        if (copy && caPx > 0) {
          const rx = Math.max(0, Math.min(w - 1, x - caPx));
          const bx = Math.max(0, Math.min(w - 1, x + caPx));
          r = copy[(rowOff + rx) * 4] / 255;
          b = copy[(rowOff + bx) * 4 + 2] / 255;
        }

        r *= exposure;
        g *= exposure;
        b *= exposure;

        if (tone === 'aces') {
          if (lut) {
            r = lut[Math.max(0, Math.min(LUT_SIZE - 1, Math.round(r * lutScale)))] / 255;
            g = lut[Math.max(0, Math.min(LUT_SIZE - 1, Math.round(g * lutScale)))] / 255;
            b = lut[Math.max(0, Math.min(LUT_SIZE - 1, Math.round(b * lutScale)))] / 255;
          } else {
            r = Math.max(0, Math.min(1, (r * (2.51 * r + 0.03)) / (r * (2.43 * r + 0.59) + 0.14)));
            g = Math.max(0, Math.min(1, (g * (2.51 * g + 0.03)) / (g * (2.43 * g + 0.59) + 0.14)));
            b = Math.max(0, Math.min(1, (b * (2.51 * b + 0.03)) / (b * (2.43 * b + 0.59) + 0.14)));
          }
        } else if (tone === 'reinhard') {
          r = r / (1 + r);
          g = g / (1 + g);
          b = b / (1 + b);
        }

        if (grade) {
          const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          const wSh = Math.max(0, 1 - lum * 2);
          const wHi = Math.max(0, lum * 2 - 1);
          const wMid = Math.max(0, 1 - wSh - wHi);
          r *= sh[0] * wSh + mid[0] * wMid + hi[0] * wHi;
          g *= sh[1] * wSh + mid[1] * wMid + hi[1] * wHi;
          b *= sh[2] * wSh + mid[2] * wMid + hi[2] * wHi;
        }

        r = (r - 0.5) * contrast + 0.5;
        g = (g - 0.5) * contrast + 0.5;
        b = (b - 0.5) * contrast + 0.5;

        const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = l + (r - l) * saturation;
        g = l + (g - l) * saturation;
        b = l + (b - l) * saturation;

        if (vigLut) {
          const vig = vigLut[px];
          r *= vig;
          g *= vig;
          b *= vig;
        }

        if (grain > 0.001) {
          const gn = (rng() - 0.5) * grain * 0.16;
          r += gn;
          g += gn;
          b += gn;
        }

        rgba[i] = Math.max(0, Math.min(255, Math.round(r * 255)));
        rgba[i + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
        rgba[i + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
      }
    }
  }

  const lb = cfg.letterboxAspect ?? 0;
  if (lb > 0.5) {
    const targetH = w / lb;
    if (targetH < h) {
      const barH = Math.round((h - targetH) * 0.5);
      for (let y = 0; y < h; y++) {
        if (y < barH || y >= h - barH) {
          const row = y * w * 4;
          for (let x = 0; x < w; x++) {
            rgba[row + x * 4] = 0;
            rgba[row + x * 4 + 1] = 0;
            rgba[row + x * 4 + 2] = 0;
            rgba[row + x * 4 + 3] = 255;
          }
        }
      }
    }
  }
}

function renderCaptionsOverlay(
  rgba: Uint8Array,
  w: number,
  h: number,
  evaluated: EvaluatedFrame
): void {
  if (!evaluated.activeCaption || evaluated.activeCaption.words.length === 0) return;
  const cap = evaluated.activeCaption;
  const cy = h * cap.positionY;
  const baseFontPx = Math.max(12, Math.round(((cap.fontSize * w) / 1280) * 0.72));
  const phrase = cap.words.map((word) => word.word.toUpperCase()).join(' ');

  if (cap.style === 'subtitle-rail') {
    drawFilledRect(rgba, w, h, 0, cy - baseFontPx * 0.95, w, baseFontPx * 1.9, [18, 18, 20, 210]);
  } else if (cap.style === 'editorial-box') {
    const estW = Math.min(w - 24, measureTtfTextWidth(phrase, baseFontPx) + 36);
    drawFilledRect(rgba, w, h, (w - estW) / 2, cy - baseFontPx, estW, baseFontPx * 2, [24, 27, 32, 235], [245, 245, 240, 60]);
  }

  const spaceAdv = Math.max(5, Math.round(baseFontPx * 0.34));
  const wordLayouts = cap.words.map((cw) => {
    const label = cw.word.toUpperCase();
    const scaleMult = cw.active ? Math.max(1.0, cw.popScale || 1.12) : 1.0;
    const fpx = Math.max(12, Math.round(baseFontPx * scaleMult));
    const adv = measureTtfTextWidth(label, fpx);
    return { cw, label, fpx, adv };
  });

  const totalLineW =
    wordLayouts.reduce((s, item) => s + item.adv, 0) +
    Math.max(0, wordLayouts.length - 1) * spaceAdv;

  let cursorX = w * 0.5 - totalLineW * 0.5;
  for (const item of wordLayouts) {
    const col: Rgba = !item.cw.active
      ? [255, 255, 255, 255]
      : item.cw.emphasis === 'alert'
        ? parseHexRgba(cap.alertColor, 1)
        : parseHexRgba(cap.highlightColor, 1);

    drawTtfText(
      rgba,
      w,
      h,
      item.label,
      cursorX + item.adv * 0.5,
      cy,
      item.fpx,
      col,
      'center',
      {
        strokeColor: [0, 0, 0, 255],
        strokeWidth: item.cw.active ? 2 : 1,
      }
    );
    cursorX += item.adv + spaceAdv;
  }
}

function compositeTransitionFrames(
  outBuf: Uint8Array,
  outScene: Uint8Array,
  inScene: Uint8Array,
  w: number,
  h: number,
  type: string,
  pRaw: number,
  direction: string,
  frameIndex: number
): void {
  const p = Math.max(0, Math.min(1, pRaw));
  const inv = 1 - p;

  if (type === 'crossDissolve') {
    for (let i = 0; i < outBuf.length; i += 4) {
      outBuf[i] = Math.round(outScene[i] * inv + inScene[i] * p);
      outBuf[i + 1] = Math.round(outScene[i + 1] * inv + inScene[i + 1] * p);
      outBuf[i + 2] = Math.round(outScene[i + 2] * inv + inScene[i + 2] * p);
      outBuf[i + 3] = 255;
    }
    return;
  }

  if (type === 'whipPan') {
    const horiz = direction === 'left' || direction === 'right';
    const sign = direction === 'right' || direction === 'down' ? 1 : -1;
    const shiftX = horiz ? Math.round(p * w * sign) : 0;
    const shiftY = horiz ? 0 : Math.round(p * h * sign);
    const outShiftX = horiz ? shiftX : 0;
    const inShiftX = horiz ? shiftX - w * sign : 0;
    const outShiftY = horiz ? 0 : shiftY;
    const inShiftY = horiz ? 0 : shiftY - h * sign;
    const blurTaps = 5;
    const blurSpan = Math.round(Math.sin(p * Math.PI) * (horiz ? w * 0.04 : h * 0.04));

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let k = -2; k <= 2; k++) {
          const sx = x + Math.round((horiz ? k : 0) * (blurSpan / 2));
          const sy = y + Math.round((horiz ? 0 : k) * (blurSpan / 2));
          const ox = sx - outShiftX;
          const oy = sy - outShiftY;
          if (ox >= 0 && ox < w && oy >= 0 && oy < h) {
            const idx = (oy * w + ox) * 4;
            r += outScene[idx];
            g += outScene[idx + 1];
            b += outScene[idx + 2];
          } else {
            const ix = Math.max(0, Math.min(w - 1, sx - inShiftX));
            const iy = Math.max(0, Math.min(h - 1, sy - inShiftY));
            const idx = (iy * w + ix) * 4;
            r += inScene[idx];
            g += inScene[idx + 1];
            b += inScene[idx + 2];
          }
        }
        const oi = (y * w + x) * 4;
        outBuf[oi] = Math.round(r / blurTaps);
        outBuf[oi + 1] = Math.round(g / blurTaps);
        outBuf[oi + 2] = Math.round(b / blurTaps);
        outBuf[oi + 3] = 255;
      }
    }
    return;
  }

  if (type === 'zoomThrough') {
    const outZoom = 1 + p * 0.85;
    const inZoom = 1.6 - p * 0.6;
    const cx = w * 0.5;
    const cy = h * 0.5;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const ox = Math.max(0, Math.min(w - 1, Math.round(cx + (x - cx) / outZoom)));
        const oy = Math.max(0, Math.min(h - 1, Math.round(cy + (y - cy) / outZoom)));
        const ix = Math.max(0, Math.min(w - 1, Math.round(cx + (x - cx) / inZoom)));
        const iy = Math.max(0, Math.min(h - 1, Math.round(cy + (y - cy) / inZoom)));
        const oIdx = (oy * w + ox) * 4;
        const iIdx = (iy * w + ix) * 4;
        const dst = (y * w + x) * 4;
        outBuf[dst] = Math.round(outScene[oIdx] * inv + inScene[iIdx] * p);
        outBuf[dst + 1] = Math.round(outScene[oIdx + 1] * inv + inScene[iIdx + 1] * p);
        outBuf[dst + 2] = Math.round(outScene[oIdx + 2] * inv + inScene[iIdx + 2] * p);
        outBuf[dst + 3] = 255;
      }
    }
    return;
  }

  if (type === 'lumaWipe') {
    for (let i = 0; i < outBuf.length; i += 4) {
      const lum = (0.2126 * outScene[i] + 0.7152 * outScene[i + 1] + 0.0722 * outScene[i + 2]) / 255;
      const blend = Math.max(0, Math.min(1, (p * 1.15 - lum + 0.15) / 0.18));
      outBuf[i] = Math.round(outScene[i] * (1 - blend) + inScene[i] * blend);
      outBuf[i + 1] = Math.round(outScene[i + 1] * (1 - blend) + inScene[i + 1] * blend);
      outBuf[i + 2] = Math.round(outScene[i + 2] * (1 - blend) + inScene[i + 2] * blend);
      outBuf[i + 3] = 255;
    }
    return;
  }

  if (type === 'flashCut') {
    const flash = Math.sin(p * Math.PI) * 190;
    for (let i = 0; i < outBuf.length; i += 4) {
      const br = outScene[i] * inv + inScene[i] * p;
      const bg = outScene[i + 1] * inv + inScene[i + 1] * p;
      const bb = outScene[i + 2] * inv + inScene[i + 2] * p;
      outBuf[i] = Math.min(255, Math.round(br + flash));
      outBuf[i + 1] = Math.min(255, Math.round(bg + flash * 0.96));
      outBuf[i + 2] = Math.min(255, Math.round(bb + flash * 0.88));
      outBuf[i + 3] = 255;
    }
    return;
  }

  // glitchCut
  const rng = mulberry32((frameIndex * 997 + Math.round(p * 1000)) >>> 0);
  const sliceH = Math.max(6, Math.round(h / 18));
  for (let y = 0; y < h; y++) {
    const sliceIdx = Math.floor(y / sliceH);
    const jitter = ((rng() - 0.5) * 48 * Math.sin(p * Math.PI)) | 0;
    const pickIn = (sliceIdx * 17 + Math.round(p * 10)) % 10 < Math.round(p * 10);
    const src = pickIn ? inScene : outScene;
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const sx = Math.max(0, Math.min(w - 1, x + jitter));
      const si = (rowOff + sx) * 4;
      const di = (rowOff + x) * 4;
      outBuf[di] = src[si];
      outBuf[di + 1] = src[si + 1];
      outBuf[di + 2] = src[si + 2];
      outBuf[di + 3] = 255;
    }
  }
}

function renderSinglePassEvaluated(
  project: KinetaProject,
  evaluated: EvaluatedFrame,
  rgba: Uint8Array,
  zBuffer: Float32Array,
  w: number,
  h: number,
  renderPass: RenderPassMode,
  opts: HeadlessRenderOptions,
  includeCaptions: boolean
): void {
  const ctx = opts.ctx;
  zBuffer.fill(Infinity);

  if (renderPass !== 'beauty') {
    const bg: [number, number, number] = renderPass === 'silhouette' ? [0, 0, 0] : [18, 18, 20];
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = bg[0];
      rgba[i + 1] = bg[1];
      rgba[i + 2] = bg[2];
      rgba[i + 3] = 255;
    }
  } else {
    const skyTop = parseHexRgba(evaluated.environment.skyTopColor, 1);
    const skyBot = parseHexRgba(evaluated.environment.skyBottomColor, 1);
    for (let y = 0; y < h; y++) {
      const t = h > 1 ? y / (h - 1) : 0;
      const r = Math.round(skyTop[0] + (skyBot[0] - skyTop[0]) * t);
      const g = Math.round(skyTop[1] + (skyBot[1] - skyTop[1]) * t);
      const b = Math.round(skyTop[2] + (skyBot[2] - skyTop[2]) * t);
      const rowStart = y * w * 4;
      for (let x = 0; x < w; x++) {
        const idx = rowStart + x * 4;
        rgba[idx] = r;
        rgba[idx + 1] = g;
        rgba[idx + 2] = b;
        rgba[idx + 3] = 255;
      }
    }
  }

  const viewProj = mat4Multiply(
    mat4Perspective(evaluated.camera.fov, w / Math.max(1, h), evaluated.camera.near, evaluated.camera.far),
    mat4LookAt(evaluated.camera.position, evaluated.camera.target)
  );
  const defaultFloorY = project.physics?.floorY ?? -160;
  const shadowMap = renderPass === 'beauty' ? buildHeadlessShadowMap(evaluated, ctx, opts.baseDir) : null;

  const reflections = evaluated.environment.reflections;
  if (renderPass === 'beauty' && reflections.enabled && reflections.intensity > 0.01) {
    const planeY = reflections.planeY ?? defaultFloorY;
    const reflBuf = ctx ? ctx.reflBuf.fill(0) : new Uint8Array(w * h * 4);
    const reflZ = ctx ? ctx.reflZ.fill(Infinity) : new Float32Array(w * h).fill(Infinity);
    const reflectedCam: EvaluatedCamera = {
      ...evaluated.camera,
      position: [evaluated.camera.position[0], 2 * planeY - evaluated.camera.position[1], evaluated.camera.position[2]],
      target: [evaluated.camera.target[0], 2 * planeY - evaluated.camera.target[1], evaluated.camera.target[2]],
    };
    const rViewProj = mat4Multiply(
      mat4Perspective(reflectedCam.fov, w / Math.max(1, h), reflectedCam.near, reflectedCam.far),
      mat4LookAt(reflectedCam.position, reflectedCam.target)
    );
    for (const ev of evaluated.layers) {
      if (ev.layer.kind === '3d') {
        if (ev.layer.material.shadingModel === 'water' || ev.layer.meshType === 'plane') continue;
        rasterizeShaded3DMesh(reflBuf, reflZ, w, h, reflectedCam, rViewProj, evaluated, ev, null, 'beauty', opts.baseDir);
      } else if (ev.layer.kind === '2.7d') {
        rasterize27DLayer(reflBuf, w, h, rViewProj, ev);
      }
    }
    const rScale = Math.max(0, Math.min(1, reflections.intensity * 0.68));
    for (let i = 0; i < rgba.length; i += 4) {
      const a = (reflBuf[i + 3] / 255) * rScale;
      if (a > 0.005) {
        rgba[i] = Math.round(reflBuf[i] * a + rgba[i] * (1 - a));
        rgba[i + 1] = Math.round(reflBuf[i + 1] * a + rgba[i + 1] * (1 - a));
        rgba[i + 2] = Math.round(reflBuf[i + 2] * a + rgba[i + 2] * (1 - a));
      }
    }
  }

  const layerById = new Map<string, EvaluatedLayer>();
  for (const l of evaluated.layers) layerById.set(l.id, l);

  const renderLayerToTarget = (
    targetBuf: Uint8Array,
    targetZ: Float32Array,
    ev: EvaluatedLayer
  ): void => {
    const resolvedKind = ev.kind;
    if (resolvedKind === '3d') {
      if ('castGroundShadow' in ev.layer && ev.layer.castGroundShadow && renderPass === 'beauty') {
        draw3DGroundShadowRgba(targetBuf, w, h, viewProj, ev, ('groundY' in ev.layer ? ev.layer.groundY : undefined) ?? defaultFloorY);
      }
      rasterizeShaded3DMesh(targetBuf, targetZ, w, h, evaluated.camera, viewProj, evaluated, ev, shadowMap, renderPass, opts.baseDir);
      if (ev.evaluatedBones && ev.evaluatedBones.length > 0 && !('skinWeights' in ev.layer && ev.layer.skinWeights)) {
        drawSkeletonBonesRgba(targetBuf, w, h, viewProj, ev.evaluatedBones, ev.opacity);
      }
    } else if (resolvedKind === '2.5d') {
      rasterize25DCard(targetBuf, w, h, viewProj, ev, opts.baseDir);
    } else if (resolvedKind === '2.7d') {
      rasterize27DLayer(targetBuf, w, h, viewProj, ev);
      if (ev.evaluatedBones && ev.evaluatedBones.length > 0) {
        drawSkeletonBonesRgba(targetBuf, w, h, viewProj, ev.evaluatedBones, ev.opacity);
      }
    } else if (resolvedKind === 'characterRig') {
      rasterizeCharacterRigLayer(targetBuf, targetZ, w, h, viewProj, ev);
    } else if (resolvedKind === 'video') {
      rasterizeVideoLayer(targetBuf, w, h, viewProj, ev, opts.baseDir);
    } else if (resolvedKind === 'particles') {
      if (ev.volumeVoxels && ev.volumeVoxels.length > 0) {
        drawVolumeVoxelsRgba(targetBuf, w, h, viewProj, ev.volumeVoxels, ev.opacity);
      } else {
        rasterizeParticlesLayer(targetBuf, w, h, viewProj, ev);
      }
    } else if (resolvedKind === 'volume') {
      if (ev.volumeVoxels && ev.volumeVoxels.length > 0) {
        drawVolumeVoxelsRgba(targetBuf, w, h, viewProj, ev.volumeVoxels, ev.opacity);
      }
    } else if (resolvedKind === '2d') {
      rasterize2DLayer(targetBuf, w, h, viewProj, ev);
    }
  };

  for (const ev of evaluated.layers) {
    const maskCfg =
      ev.layer.mask ??
      ('trackMatte' in ev.layer && ev.layer.trackMatte?.matteLayerId
        ? {
            targetLayerId: ev.layer.trackMatte.matteLayerId,
            mode: ev.layer.trackMatte.mode,
          }
        : undefined);
    const maskTarget = maskCfg ? layerById.get(maskCfg.targetLayerId) : undefined;
    if (maskCfg && maskTarget) {
      const workBuf = ctx ? ctx.workBuf.fill(0) : new Uint8Array(w * h * 4);
      const maskBuf = ctx ? ctx.maskBuf.fill(0) : new Uint8Array(w * h * 4);
      const tempZ1 = ctx ? ctx.tempZ1 : new Float32Array(w * h);
      const tempZ2 = ctx ? ctx.tempZ2 : new Float32Array(w * h);
      tempZ1.set(zBuffer);
      tempZ2.set(zBuffer);
      renderLayerToTarget(workBuf, tempZ1, ev);
      renderLayerToTarget(maskBuf, tempZ2, maskTarget);
      for (let i = 0; i < rgba.length; i += 4) {
        if (workBuf[i + 3] === 0) continue;
        let mAlpha = maskBuf[i + 3] / 255;
        if (maskCfg.mode === 'luma') {
          const lum = (0.2126 * maskBuf[i] + 0.7152 * maskBuf[i + 1] + 0.0722 * maskBuf[i + 2]) / 255;
          mAlpha *= lum;
        } else if (maskCfg.mode === 'alphaInverted') {
          mAlpha = 1 - mAlpha;
        }
        const srcA = (workBuf[i + 3] / 255) * mAlpha;
        if (srcA > 0.005) {
          const inv = 1 - srcA;
          rgba[i] = Math.round(workBuf[i] * srcA + rgba[i] * inv);
          rgba[i + 1] = Math.round(workBuf[i + 1] * srcA + rgba[i + 1] * inv);
          rgba[i + 2] = Math.round(workBuf[i + 2] * srcA + rgba[i + 2] * inv);
        }
      }
    } else {
      renderLayerToTarget(rgba, zBuffer, ev);
    }
  }

  if (renderPass === 'beauty') {
    if (evaluated.environment.ssao?.enabled) {
      applySsao(rgba, zBuffer, w, h, evaluated.environment.ssao, ctx);
    }

    if (evaluated.camera.dof?.enabled && evaluated.camera.dof.aperture > 0.01) {
      applyDepthOfField(rgba, zBuffer, w, h, evaluated.camera.dof, ctx);
    }

    if (evaluated.environment.godRays.enabled && evaluated.environment.godRays.intensity > 0.01) {
      applyHeadlessGodRays(
        rgba,
        viewProj,
        evaluated.camera,
        w,
        h,
        evaluated.environment.sunDirection,
        evaluated.environment.sunColor,
        evaluated.environment.godRays,
        ctx
      );
    }

    if (evaluated.environment.bloom.enabled && evaluated.environment.bloom.intensity > 0.01) {
      applyHeadlessBloom(rgba, w, h, evaluated.environment.bloom.threshold, evaluated.environment.bloom.intensity, ctx);
    }

    applyHeadlessCinemaPostProcess(rgba, w, h, evaluated.environment.postProcess, evaluated.frameIndex, ctx);

    if (includeCaptions) {
      renderCaptionsOverlay(rgba, w, h, evaluated);
    }
  }
}

export function renderHeadlessPreviewRgba(
  project: KinetaProject,
  frameIndex: number,
  previewWidth = 640,
  renderPass: RenderPassMode = 'beauty',
  opts: HeadlessRenderOptions = {}
): { width: number; height: number; rgba: Uint8Array; evaluated: EvaluatedFrame } {
  const evaluated = evaluateSceneFrame(project, frameIndex, {
    bakedPhysicsTimeline: opts.bakedPhysicsTimeline,
    audioFeaturesByTrack: opts.audioFeaturesByTrack,
    sceneIndexOverride: opts.sceneIndexOverride,
  });

  const aspect = evaluated.height / Math.max(1, evaluated.width);
  const w = Math.max(64, Math.min(3840, previewWidth));
  const h = Math.max(64, Math.round(w * aspect));
  const ctx =
    opts.ctx && opts.ctx.width === w && opts.ctx.height === h
      ? opts.ctx
      : undefined;
  const rgba = ctx ? ctx.rgba : new Uint8Array(w * h * 4);
  const zBuffer = ctx ? ctx.zBuffer : new Float32Array(w * h);

  // Scene-to-scene zero-flash transitions when activeTransition is active
  if (renderPass === 'beauty' && evaluated.activeTransition && !opts.sceneIndexOverride) {
    const trans = evaluated.activeTransition;
    const outBuf = ctx ? ctx.transBufA : new Uint8Array(w * h * 4);
    const inBuf = ctx ? ctx.transBufB : new Uint8Array(w * h * 4);
    const evalIn = evaluateSceneFrame(project, frameIndex, {
      bakedPhysicsTimeline: opts.bakedPhysicsTimeline,
      audioFeaturesByTrack: opts.audioFeaturesByTrack,
      sceneIndexOverride: trans.incomingSceneIndex,
    });
    renderSinglePassEvaluated(project, evaluated, outBuf, zBuffer, w, h, renderPass, opts, false);
    renderSinglePassEvaluated(project, evalIn, inBuf, zBuffer, w, h, renderPass, opts, false);
    compositeTransitionFrames(
      rgba,
      outBuf,
      inBuf,
      w,
      h,
      trans.type,
      trans.easedProgress,
      trans.direction,
      frameIndex
    );
    renderCaptionsOverlay(rgba, w, h, evaluated);
    return { width: w, height: h, rgba, evaluated };
  }

  // Temporal motion blur accumulation when shutterAngle > 0
  const mb = evaluated.motionBlur;
  const mbSamples =
    renderPass === 'beauty' &&
    !opts.disableMotionBlur &&
    mb?.enabled &&
    (mb.samples ?? 4) > 1
      ? Math.max(2, Math.min(8, Math.round(mb.samples ?? 4)))
      : 1;

  if (mbSamples > 1) {
    const shutterFrac = Math.max(0.05, Math.min(1, (mb?.shutterAngle ?? 180) / 360));
    const accum = ctx ? ctx.motionAccum.fill(0) : new Float32Array(w * h * 3);
    const subOut = ctx ? ctx.transBufA : new Uint8Array(w * h * 4);

    for (let s = 0; s < mbSamples; s++) {
      const subOff = -shutterFrac * 0.5 + (s / (mbSamples - 1)) * shutterFrac;
      const subEval =
        Math.abs(subOff) < 1e-4
          ? evaluated
          : evaluateSceneFrame(project, frameIndex, {
              subframeOffset: subOff,
              bakedPhysicsTimeline: opts.bakedPhysicsTimeline,
              audioFeaturesByTrack: opts.audioFeaturesByTrack,
              sceneIndexOverride: opts.sceneIndexOverride,
            });
      renderSinglePassEvaluated(project, subEval, subOut, zBuffer, w, h, renderPass, opts, false);
      for (let i = 0, p = 0; i < subOut.length; i += 4, p += 3) {
        accum[p] += subOut[i];
        accum[p + 1] += subOut[i + 1];
        accum[p + 2] += subOut[i + 2];
      }
    }

    const invS = 1 / mbSamples;
    for (let i = 0, p = 0; i < rgba.length; i += 4, p += 3) {
      rgba[i] = Math.round(accum[p] * invS);
      rgba[i + 1] = Math.round(accum[p + 1] * invS);
      rgba[i + 2] = Math.round(accum[p + 2] * invS);
      rgba[i + 3] = 255;
    }
    renderCaptionsOverlay(rgba, w, h, evaluated);
    return { width: w, height: h, rgba, evaluated };
  }

  renderSinglePassEvaluated(project, evaluated, rgba, zBuffer, w, h, renderPass, opts, true);
  return { width: w, height: h, rgba, evaluated };
}
