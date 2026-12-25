import {
  computeStickmanGeometry,
  getLayerMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  projectWorldPoint,
  transformNormalMat4,
  transformPointMat4,
  vec3Normalize,
} from '@kineta/render';
import {
  evaluateSceneFrame,
  type EvaluatedFrame,
  type EvaluatedLayer,
  type KinetaProject,
  type Layer25D,
  type Layer27D,
  type Layer2D,
  type ParticleLayer,
  type Vec3,
} from '@kineta/schema';
import { drawBitmapText, type Rgba } from './bitmapFont';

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

function blendPx(buf: Uint8Array, w: number, h: number, x: number, y: number, rgba: Rgba): void {
  if (x < 0 || y < 0 || x >= w || y >= h || rgba[3] <= 0) return;
  const idx = (y * w + x) * 4;
  const a = rgba[3] / 255;
  const inv = 1 - a;
  buf[idx] = Math.min(255, Math.round(rgba[0] * a + buf[idx] * inv));
  buf[idx + 1] = Math.min(255, Math.round(rgba[1] * a + buf[idx + 1] * inv));
  buf[idx + 2] = Math.min(255, Math.round(rgba[2] * a + buf[idx + 2] * inv));
  buf[idx + 3] = 255;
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

  for (let y = minY; y <= maxY; y++) {
    const py = y + 0.5;
    for (let x = minX; x <= maxX; x++) {
      const px = x + 0.5;
      const w0 = ((v1.x - px) * (v2.y - py) - (v1.y - py) * (v2.x - px)) * invArea;
      const w1 = ((v2.x - px) * (v0.y - py) - (v2.y - py) * (v0.x - px)) * invArea;
      const w2 = 1 - w0 - w1;
      if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001) continue;

      const depth = w0 * v0.depth + w1 * v1.depth + w2 * v2.depth;
      if (zBuf) {
        const zIdx = y * w + x;
        if (depth >= zBuf[zIdx]) continue;
        zBuf[zIdx] = depth;
      }
      blendPx(buf, w, h, x, y, color);
    }
  }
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
  const baseRad = ev.layer.radiusBottom ?? ev.layer.radius ?? (ev.layer.width ? ev.layer.width * 0.35 : 85);
  const heightAbove = Math.max(0, ev.position[1] - groundY);
  const shadowScale = Math.max(0.35, 1 - heightAbove / 520);
  const persp = (h * 0.95) / Math.max(120, shadowProj.w);
  const rx = Math.max(10, baseRad * 1.15 * Math.max(ev.scale[0], ev.scale[2]) * persp * shadowScale);
  const ry = Math.max(4, rx * 0.3);
  for (let dy = -Math.ceil(ry); dy <= Math.ceil(ry); dy++) {
    for (let dx = -Math.ceil(rx); dx <= Math.ceil(rx); dx++) {
      const d2 = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
      if (d2 <= 1) {
        const alpha = Math.round(255 * (1 - d2) * 0.52 * shadowScale * ev.opacity);
        blendPx(buf, w, h, Math.round(shadowProj.x + dx), Math.round(shadowProj.y + dy), [0, 0, 0, alpha]);
      }
    }
  }
}

function rasterizeShaded3DMesh(
  buf: Uint8Array,
  zBuf: Float32Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  evalFrame: EvaluatedFrame,
  ev: EvaluatedLayer
): void {
  if (ev.layer.kind !== '3d') return;

  const mesh = getLayerMesh(ev.layer);
  const model =
    ev.worldMatrix.length === 16
      ? new Float32Array(ev.worldMatrix)
      : mat4FromTRS(ev.position, ev.rotation, ev.scale);
  const mat = ev.layer.material;
  const baseRgb = parseHexRgba(mat.color, ev.opacity);
  const hasVertexColors = Boolean(mesh.colors && mesh.colors.length === mesh.positions.length);

  const fog = evalFrame.environment.fog;
  const fogRgb = parseHexRgba(fog.color, 1);
  const fogSpan = Math.max(1, fog.far - fog.near);

  const keyLight = evalFrame.lights.find((l) => l.type === 'directional') ?? evalFrame.lights[0];
  const rimLight = evalFrame.lights.find((l) => l.type === 'point');
  const ambientLight = evalFrame.lights.find((l) => l.type === 'ambient');

  const keyDir = vec3Normalize((keyLight?.position as Vec3 | undefined) ?? [360, 480, 560]);
  const keyRgb = parseHexRgba(keyLight?.color ?? '#FFFFFF', 1);
  const keyInt = keyLight?.intensity ?? 1.25;
  const rimPos = (rimLight?.position as Vec3 | undefined) ?? [-420, -200, -280];
  const rimRgb = parseHexRgba(rimLight?.color ?? '#B8C2D4', 1);
  const rimInt = rimLight?.intensity ?? 0.9;
  const ambInt = Math.max(0.24, ambientLight?.intensity ?? 0.35);
  const emissive = ev.emissiveIntensityOverride ?? mat.emissiveIntensity ?? 0;

  if (!mat.wireframe) {
    for (let i = 0; i < mesh.indices.length; i += 3) {
      const i0 = mesh.indices[i] * 3;
      const i1 = mesh.indices[i + 1] * 3;
      const i2 = mesh.indices[i + 2] * 3;

      const wp0 = transformPointMat4(model, [mesh.positions[i0], mesh.positions[i0 + 1], mesh.positions[i0 + 2]]);
      const wp1 = transformPointMat4(model, [mesh.positions[i1], mesh.positions[i1 + 1], mesh.positions[i1 + 2]]);
      const wp2 = transformPointMat4(model, [mesh.positions[i2], mesh.positions[i2 + 1], mesh.positions[i2 + 2]]);

      const p0 = projectWorldPoint(wp0, viewProj, w, h);
      const p1 = projectWorldPoint(wp1, viewProj, w, h);
      const p2 = projectWorldPoint(wp2, viewProj, w, h);
      if (!p0.visible && !p1.visible && !p2.visible) continue;

      const n0 = transformNormalMat4(model, [mesh.normals[i0], mesh.normals[i0 + 1], mesh.normals[i0 + 2]]);
      const centroid: Vec3 = [
        (wp0[0] + wp1[0] + wp2[0]) / 3,
        (wp0[1] + wp1[1] + wp2[1]) / 3,
        (wp0[2] + wp1[2] + wp2[2]) / 3,
      ];

      const viewDir = vec3Normalize([
        evalFrame.camera.position[0] - centroid[0],
        evalFrame.camera.position[1] - centroid[1],
        evalFrame.camera.position[2] - centroid[2],
      ]);
      // Ensure front-facing normal relative to viewer
      const faceDot = n0[0] * viewDir[0] + n0[1] * viewDir[1] + n0[2] * viewDir[2];
      const N: Vec3 = faceDot < 0 ? [-n0[0], -n0[1], -n0[2]] : n0;

      const ndotl = Math.max(0, N[0] * keyDir[0] + N[1] * keyDir[1] + N[2] * keyDir[2]);
      const halfV = vec3Normalize([keyDir[0] + viewDir[0], keyDir[1] + viewDir[1], keyDir[2] + viewDir[2]]);
      const ndoth = Math.max(0, N[0] * halfV[0] + N[1] * halfV[1] + N[2] * halfV[2]);
      const shininess = 14 + (1 - Math.min(1, Math.max(0.05, mat.roughness))) * 68;
      const spec = Math.pow(ndoth, shininess) * (0.2 + mat.metalness * 0.9);

      const rimDir = vec3Normalize([rimPos[0] - centroid[0], rimPos[1] - centroid[1], rimPos[2] - centroid[2]]);
      const fresnel = Math.pow(1 - Math.max(0, N[0] * viewDir[0] + N[1] * viewDir[1] + N[2] * viewDir[2]), 3);
      const rim = Math.max(0, N[0] * rimDir[0] + N[1] * rimDir[1] + N[2] * rimDir[2]) * fresnel * rimInt;

      let ar = baseRgb[0];
      let ag = baseRgb[1];
      let ab = baseRgb[2];
      if (hasVertexColors && mesh.colors) {
        ar = ((mesh.colors[i0] + mesh.colors[i1] + mesh.colors[i2]) / 3) * 255;
        ag = ((mesh.colors[i0 + 1] + mesh.colors[i1 + 1] + mesh.colors[i2 + 1]) / 3) * 255;
        ab = ((mesh.colors[i0 + 2] + mesh.colors[i1 + 2] + mesh.colors[i2 + 2]) / 3) * 255;
      }

      const diffScale = (1 - mat.metalness * 0.45) * ndotl * keyInt;
      let r = ar * (ambInt + emissive) + (ar * keyRgb[0] / 255) * diffScale + keyRgb[0] * spec + rimRgb[0] * rim;
      let g = ag * (ambInt + emissive) + (ag * keyRgb[1] / 255) * diffScale + keyRgb[1] * spec + rimRgb[1] * rim;
      let b = ab * (ambInt + emissive) + (ab * keyRgb[2] / 255) * diffScale + keyRgb[2] * spec + rimRgb[2] * rim;

      if (fog.enabled) {
        const viewZ = (p0.w + p1.w + p2.w) / 3;
        const fogFactor = Math.min(1, Math.max(0, (viewZ - fog.near) / fogSpan));
        r = r + (fogRgb[0] - r) * fogFactor;
        g = g + (fogRgb[1] - g) * fogFactor;
        b = b + (fogRgb[2] - b) * fogFactor;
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
          Math.min(255, Math.max(0, Math.round(r))),
          Math.min(255, Math.max(0, Math.round(g))),
          Math.min(255, Math.max(0, Math.round(b))),
          baseRgb[3],
        ]
      );
    }
  }

  if (mat.wireframe || mat.wireframeColor) {
    const wireCol = parseHexRgba(mat.wireframeColor ?? mat.color, ev.opacity * (mat.wireframe ? 0.95 : 0.35));
    for (let i = 0; i < mesh.wireEdges.length; i += 2) {
      const i0 = mesh.wireEdges[i] * 3;
      const i1 = mesh.wireEdges[i + 1] * 3;
      const wp0 = transformPointMat4(model, [mesh.positions[i0], mesh.positions[i0 + 1], mesh.positions[i0 + 2]]);
      const wp1 = transformPointMat4(model, [mesh.positions[i1], mesh.positions[i1 + 1], mesh.positions[i1 + 2]]);
      const p0 = projectWorldPoint(wp0, viewProj, w, h);
      const p1 = projectWorldPoint(wp1, viewProj, w, h);
      if (p0.visible && p1.visible) {
        drawThickLine(buf, w, h, p0.x, p0.y, p1.x, p1.y, 1, wireCol);
      }
    }
  }
}

function rasterize25DCard(
  buf: Uint8Array,
  w: number,
  h: number,
  viewProj: Float32Array,
  ev: EvaluatedLayer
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

  const fillCol: Rgba = [24, 27, 32, Math.round(218 * ev.opacity)];
  const borderCol: Rgba = [245, 245, 240, Math.round(64 * ev.opacity)];
  const accentCol = parseHexRgba(layer.accentColor ?? '#E2E4E9', ev.opacity);

  const [c0, c1, c2, c3] = screenPts;
  rasterizeTriangleZ(buf, null, w, h, { x: c0.x, y: c0.y, depth: 0 }, { x: c1.x, y: c1.y, depth: 0 }, { x: c2.x, y: c2.y, depth: 0 }, fillCol);
  rasterizeTriangleZ(buf, null, w, h, { x: c0.x, y: c0.y, depth: 0 }, { x: c2.x, y: c2.y, depth: 0 }, { x: c3.x, y: c3.y, depth: 0 }, fillCol);

  // Border + top bevel
  drawThickLine(buf, w, h, c0.x, c0.y, c1.x, c1.y, 1.5, accentCol);
  drawThickLine(buf, w, h, c1.x, c1.y, c2.x, c2.y, 1, borderCol);
  drawThickLine(buf, w, h, c2.x, c2.y, c3.x, c3.y, 1, borderCol);
  drawThickLine(buf, w, h, c3.x, c3.y, c0.x, c0.y, 1, borderCol);

  const cardPxW = Math.hypot(c1.x - c0.x, c1.y - c0.y);
  const cardPxH = Math.hypot(c3.x - c0.x, c3.y - c0.y);
  const scale = Math.max(0.45, Math.min(1.6, cardPxH / 220));
  const leftX = (c0.x + c3.x) * 0.5 + 16 * scale;
  const topY = (c0.y + c1.y) * 0.5;

  if (layer.metricLabel && cardPxW > 40) {
    drawBitmapText(buf, w, h, layer.metricLabel, leftX, topY + 18 * scale, Math.max(7, Math.round(9 * scale)), [142, 146, 155, Math.round(255 * ev.opacity)], 'left');
  }
  if (layer.metricValue && cardPxW > 40) {
    drawBitmapText(buf, w, h, layer.metricValue, leftX, topY + 38 * scale, Math.max(10, Math.round(18 * scale)), accentCol, 'left');
  }
  if (layer.title && cardPxW > 40) {
    drawBitmapText(buf, w, h, layer.title, leftX, topY + cardPxH - 34 * scale, Math.max(8, Math.round(11 * scale)), [245, 245, 240, Math.round(255 * ev.opacity)], 'left');
  }
  if (layer.subtitle && cardPxW > 40) {
    drawBitmapText(buf, w, h, layer.subtitle, leftX, topY + cardPxH - 16 * scale, Math.max(7, Math.round(9 * scale)), [142, 146, 155, Math.round(255 * ev.opacity)], 'left');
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

  // Elliptical ground shadow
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
            blendPx(buf, w, h, Math.round(shadowProj.x + dx), Math.round(shadowProj.y + dy), [0, 0, 0, Math.round(255 * falloff)]);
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

    // Safety vest quad
    const vPts = geom.vestQuad.map(toScreen);
    const vestCol = parseHexRgba(geom.vestColor, ev.opacity);
    rasterizeTriangleZ(buf, null, w, h, { x: vPts[0][0], y: vPts[0][1], depth: 0 }, { x: vPts[1][0], y: vPts[1][1], depth: 0 }, { x: vPts[2][0], y: vPts[2][1], depth: 0 }, vestCol);
    rasterizeTriangleZ(buf, null, w, h, { x: vPts[0][0], y: vPts[0][1], depth: 0 }, { x: vPts[2][0], y: vPts[2][1], depth: 0 }, { x: vPts[3][0], y: vPts[3][1], depth: 0 }, vestCol);

    // Head + Helmet
    const [hx, hy] = toScreen(geom.headCenter);
    const hr = Math.max(5, geom.headRadius * persp);
    drawFilledCircle(buf, w, h, hx, hy, hr, [24, 27, 32, Math.round(255 * ev.opacity)], parseHexRgba(geom.inkColor, ev.opacity), Math.max(1.5, 2.5 * persp));

    const helmetCol = parseHexRgba(geom.helmetColor, ev.opacity);
    drawFilledRect(buf, w, h, hx - hr * 1.08, hy - hr * 1.18, hr * 2.16, hr * 0.85, helmetCol);
  }

  if (layer.sprite?.label) {
    const bw = Math.max(70, layer.sprite.label.length * 7 + 18);
    const by = centerProj.y - 135 * sy;
    drawFilledRect(buf, w, h, centerProj.x - bw / 2, by - 11, bw, 22, [24, 27, 32, Math.round(230 * ev.opacity)], parseHexRgba(layer.sprite.badgeColor ?? '#E2E4E9', ev.opacity));
    drawBitmapText(buf, w, h, layer.sprite.label, centerProj.x, by, 9, [245, 245, 240, Math.round(255 * ev.opacity)], 'center');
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
    if (v.shape === 'circle' || v.shape === 'ring') {
      const rad = (v.radius ?? 90) * ev.scale[0] * scale;
      const segs = 48;
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2;
        const a1 = ((i + 1) / segs) * Math.PI * 2;
        drawThickLine(
          buf,
          w,
          h,
          proj.x + Math.cos(a0) * rad,
          proj.y + Math.sin(a0) * rad,
          proj.x + Math.cos(a1) * rad,
          proj.y + Math.sin(a1) * rad,
          Math.max(1, (v.strokeWidth ?? 1.5) * scale),
          strokeCol
        );
      }
    } else if (v.shape === 'rect') {
      const rw = (v.width ?? 200) * ev.scale[0] * scale;
      const rh = (v.height ?? 120) * ev.scale[1] * scale;
      const fill = v.fill ? parseHexRgba(v.fill, ev.opacity) : [24, 27, 32, Math.round(180 * ev.opacity)] as Rgba;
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
      drawBitmapText(buf, w, h, c.title, x0 + 16 * scale, y0 + 16 * scale, Math.max(7, Math.round(10 * scale)), [226, 228, 233, 255], 'left');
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
        drawBitmapText(buf, w, h, d.label, bx + bw / 2, baseY + 8 * scale, Math.max(7, Math.round(8 * scale)), [142, 146, 155, 255], 'center');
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
    drawBitmapText(buf, w, h, cb.language.toUpperCase(), x0 + 14 * scale, y0 + 14 * scale, Math.max(7, Math.round(9 * scale)), [142, 146, 155, 255], 'left');
    const lines = cb.code.split('\n');
    const reveal = ev.codeRevealProgress ?? 1;
    let rem = Math.floor(cb.code.length * reveal);
    lines.forEach((ln, idx) => {
      const ly = y0 + (34 + idx * 18) * scale;
      if (ly > y0 + ch - 10) return;
      const slice = ln.slice(0, Math.max(0, rem));
      rem -= ln.length + 1;
      drawBitmapText(buf, w, h, `${idx + 1} ${slice}`, x0 + 14 * scale, ly, Math.max(7, Math.round(10 * scale)), [226, 228, 233, Math.round(255 * ev.opacity)], 'left');
    });
  }

  if (layer.text) {
    const txt = layer.text;
    const fontPx = Math.max(9, Math.round(txt.fontSize * 0.56 * ev.scale[0] * scale));
    const col = parseHexRgba(txt.color, ev.opacity);
    const align = txt.align ?? 'center';
    const visibleContent =
      ev.glyphs && ev.glyphs.length > 0
        ? ev.glyphs.filter((g) => g.opacity > 0.15).map((g) => g.text).join('')
        : txt.content;

    drawBitmapText(buf, w, h, visibleContent, proj.x, proj.y, fontPx, col, align, [0, 0, 0, Math.round(180 * ev.opacity)]);
  }
}

function applyHeadlessBloom(
  rgba: Uint8Array,
  w: number,
  h: number,
  threshold: number,
  intensity: number
): void {
  const dw = Math.max(16, Math.floor(w / 4));
  const dh = Math.max(16, Math.floor(h / 4));
  const bright = new Float32Array(dw * dh * 3);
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

  const tmp = new Float32Array(bright.length);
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

export function renderHeadlessPreviewRgba(
  project: KinetaProject,
  frameIndex: number,
  previewWidth = 640
): { width: number; height: number; rgba: Uint8Array; evaluated: EvaluatedFrame } {
  const evaluated = evaluateSceneFrame(project, frameIndex);
  const aspect = evaluated.height / Math.max(1, evaluated.width);
  const w = Math.max(64, Math.min(1920, previewWidth));
  const h = Math.max(64, Math.round(w * aspect));
  const rgba = new Uint8Array(w * h * 4);
  const zBuffer = new Float32Array(w * h).fill(Infinity);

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

  const viewProj = mat4Multiply(
    mat4Perspective(evaluated.camera.fov, w / Math.max(1, h), evaluated.camera.near, evaluated.camera.far),
    mat4LookAt(evaluated.camera.position, evaluated.camera.target)
  );
  const defaultFloorY = project.physics?.floorY ?? -160;

  for (const ev of evaluated.layers) {
    if (ev.layer.kind === '3d') {
      if (ev.layer.castGroundShadow) {
        draw3DGroundShadowRgba(rgba, w, h, viewProj, ev, ev.layer.groundY ?? defaultFloorY);
      }
      rasterizeShaded3DMesh(rgba, zBuffer, w, h, viewProj, evaluated, ev);
    } else if (ev.layer.kind === '2.5d') {
      rasterize25DCard(rgba, w, h, viewProj, ev);
    } else if (ev.layer.kind === '2.7d') {
      rasterize27DLayer(rgba, w, h, viewProj, ev);
    } else if (ev.layer.kind === 'particles') {
      rasterizeParticlesLayer(rgba, w, h, viewProj, ev);
    } else if (ev.layer.kind === '2d') {
      rasterize2DLayer(rgba, w, h, viewProj, ev);
    }
  }

  if (evaluated.environment.bloom.enabled && evaluated.environment.bloom.intensity > 0.01) {
    applyHeadlessBloom(rgba, w, h, evaluated.environment.bloom.threshold, evaluated.environment.bloom.intensity);
  }

  if (evaluated.activeCaption && evaluated.activeCaption.words.length > 0) {
    const cap = evaluated.activeCaption;
    const cy = h * cap.positionY;
    const fontSize = Math.max(12, Math.round((cap.fontSize * w) / 1280 * 0.68));
    const phrase = cap.words.map((word) => word.word.toUpperCase()).join(' ');
    if (cap.style === 'subtitle-rail') {
      drawFilledRect(rgba, w, h, 0, cy - fontSize * 0.9, w, fontSize * 1.8, [18, 18, 20, 210]);
    } else if (cap.style === 'editorial-box') {
      const boxW = Math.min(w - 24, phrase.length * fontSize * 0.9 + 32);
      drawFilledRect(rgba, w, h, (w - boxW) / 2, cy - fontSize, boxW, fontSize * 2, [24, 27, 32, 235], [245, 245, 240, 60]);
    }
    const activeWord = cap.words.find((cw) => cw.active);
    const mainCol =
      activeWord?.emphasis === 'alert'
        ? parseHexRgba(cap.alertColor, 1)
        : activeWord?.emphasis === 'highlight'
          ? parseHexRgba(cap.highlightColor, 1)
          : ([255, 255, 255, 255] as Rgba);
    drawBitmapText(
      rgba,
      w,
      h,
      phrase,
      w / 2,
      cy,
      fontSize,
      mainCol,
      'center',
      cap.style === 'word-pop-stroke' ? [0, 0, 0, 255] : undefined
    );
  }

  return { width: w, height: h, rgba, evaluated };
}
