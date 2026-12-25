import { evaluateSceneFrame } from '../../kineta-schema/src/evaluator';
import type { EvaluatedFrame, EvaluatedLayer, KinetaProject } from '../../kineta-schema/src/types';

function parseHexRgba(hex: string | undefined, alphaMul = 1): [number, number, number, number] {
  const clean = (hex ?? '#121214').replace('#', '');
  if (clean.length >= 6) {
    const r = parseInt(clean.slice(0, 2), 16) || 0;
    const g = parseInt(clean.slice(2, 4), 16) || 0;
    const b = parseInt(clean.slice(4, 6), 16) || 0;
    return [r, g, b, Math.round(255 * Math.min(1, Math.max(0, alphaMul)))];
  }
  return [18, 18, 20, Math.round(255 * alphaMul)];
}

function blendPx(
  buf: Uint8Array,
  w: number,
  h: number,
  x: number,
  y: number,
  rgba: [number, number, number, number]
): void {
  if (x < 0 || y < 0 || x >= w || y >= h) return;
  const idx = (y * w + x) * 4;
  const a = rgba[3] / 255;
  const inv = 1 - a;
  buf[idx] = Math.round(rgba[0] * a + buf[idx] * inv);
  buf[idx + 1] = Math.round(rgba[1] * a + buf[idx + 1] * inv);
  buf[idx + 2] = Math.round(rgba[2] * a + buf[idx + 2] * inv);
  buf[idx + 3] = 255;
}

function projectPoint(
  pos: [number, number, number],
  camPos: [number, number, number],
  camTarget: [number, number, number],
  fovDeg: number,
  w: number,
  h: number
): { x: number; y: number; z: number } | null {
  const fx = camTarget[0] - camPos[0];
  const fy = camTarget[1] - camPos[1];
  const fz = camTarget[2] - camPos[2];
  const fLen = Math.hypot(fx, fy, fz) || 1;
  const f: [number, number, number] = [fx / fLen, fy / fLen, fz / fLen];

  const rx = f[1] * 0 - f[2] * 1;
  const ry = f[2] * 0 - f[0] * 0;
  const rz = f[0] * 1 - f[1] * 0;
  const rLen = Math.hypot(rx, ry, rz) || 1;
  const r: [number, number, number] = [rx / rLen, ry / rLen, rz / rLen];
  const u: [number, number, number] = [
    r[1] * f[2] - r[2] * f[1],
    r[2] * f[0] - r[0] * f[2],
    r[0] * f[1] - r[1] * f[0],
  ];

  const dx = pos[0] - camPos[0];
  const dy = pos[1] - camPos[1];
  const dz = pos[2] - camPos[2];
  const z = dx * f[0] + dy * f[1] + dz * f[2];
  if (z <= 10) return null;

  const xc = dx * r[0] + dy * r[1] + dz * r[2];
  const yc = dx * u[0] + dy * u[1] + dz * u[2];
  const focal = h / (2 * Math.tan(((fovDeg * Math.PI) / 180) * 0.5));
  return {
    x: w * 0.5 + (xc / z) * focal,
    y: h * 0.5 - (yc / z) * focal,
    z,
  };
}

function drawLine(
  buf: Uint8Array,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  col: [number, number, number, number]
): void {
  const steps = Math.max(1, Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    blendPx(buf, w, h, Math.round(x0 + (x1 - x0) * t), Math.round(y0 + (y1 - y0) * t), col);
  }
}

function drawRect(
  buf: Uint8Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rw: number,
  rh: number,
  fill: [number, number, number, number],
  border?: [number, number, number, number]
): void {
  const x0 = Math.max(0, Math.round(cx - rw * 0.5));
  const x1 = Math.min(w, Math.round(cx + rw * 0.5));
  const y0 = Math.max(0, Math.round(cy - rh * 0.5));
  const y1 = Math.min(h, Math.round(cy + rh * 0.5));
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

function rasterizeLayer(
  buf: Uint8Array,
  w: number,
  h: number,
  evalFrame: EvaluatedFrame,
  ev: EvaluatedLayer
): void {
  const proj = projectPoint(
    ev.position,
    evalFrame.camera.position,
    evalFrame.camera.target,
    evalFrame.camera.fov,
    w,
    h
  );
  if (!proj) return;

  const scale = (h * 1.12) / Math.max(120, proj.z);

  if (ev.layer.kind === '2.5d') {
    const rw = ev.layer.width * ev.scale[0] * scale;
    const rh = ev.layer.height * ev.scale[1] * scale;
    drawRect(
      buf,
      w,
      h,
      proj.x,
      proj.y,
      rw,
      rh,
      [24, 27, 32, Math.round(210 * ev.opacity)],
      [245, 245, 240, Math.round(52 * ev.opacity)]
    );
    return;
  }

  if (ev.layer.kind === '3d') {
    const r = (ev.layer.radius ?? 120) * ev.scale[0];
    const rx = (ev.rotation[0] * Math.PI) / 180;
    const ry = (ev.rotation[1] * Math.PI) / 180;
    const verts: [number, number, number][] = [
      [0, r, 0],
      [r, 0, 0],
      [0, 0, r],
      [-r, 0, 0],
      [0, 0, -r],
      [0, -r, 0],
    ];
    const pts = verts.map((v) => {
      const y1 = v[1] * Math.cos(rx) - v[2] * Math.sin(rx);
      const z1 = v[1] * Math.sin(rx) + v[2] * Math.cos(rx);
      const x2 = v[0] * Math.cos(ry) + z1 * Math.sin(ry);
      const z2 = -v[0] * Math.sin(ry) + z1 * Math.cos(ry);
      return projectPoint(
        [ev.position[0] + x2, ev.position[1] + y1, ev.position[2] + z2],
        evalFrame.camera.position,
        evalFrame.camera.target,
        evalFrame.camera.fov,
        w,
        h
      );
    });
    const edges = [
      [0, 1], [0, 2], [0, 3], [0, 4],
      [5, 1], [5, 2], [5, 3], [5, 4],
      [1, 2], [2, 3], [3, 4], [4, 1],
    ];
    const col = parseHexRgba(ev.layer.material.color, ev.opacity);
    for (const [a, b] of edges) {
      const pa = pts[a];
      const pb = pts[b];
      if (pa && pb) {
        drawLine(buf, w, h, pa.x, pa.y, pb.x, pb.y, col);
      }
    }
    return;
  }

  if (ev.layer.kind === '2d') {
    if (ev.layer.vector?.radius) {
      const rad = ev.layer.vector.radius * scale;
      const col = parseHexRgba(ev.layer.vector.stroke ?? '#8E929B', ev.opacity);
      const segs = 40;
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2;
        const a1 = ((i + 1) / segs) * Math.PI * 2;
        drawLine(
          buf,
          w,
          h,
          proj.x + Math.cos(a0) * rad,
          proj.y + Math.sin(a0) * rad,
          proj.x + Math.cos(a1) * rad,
          proj.y + Math.sin(a1) * rad,
          col
        );
      }
    } else if (ev.layer.text) {
      const bw = ev.layer.text.content.length * ev.layer.text.fontSize * 0.42 * scale;
      const bh = ev.layer.text.fontSize * 0.65 * scale;
      const col = parseHexRgba(ev.layer.text.color, ev.opacity * 0.85);
      drawRect(buf, w, h, proj.x, proj.y, bw, bh, col);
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
  const w = Math.max(64, Math.min(1280, previewWidth));
  const h = Math.max(64, Math.round(w * aspect));
  const rgba = new Uint8Array(w * h * 4);

  const bg = parseHexRgba(evaluated.backgroundColor, 1);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = bg[0];
    rgba[i + 1] = bg[1];
    rgba[i + 2] = bg[2];
    rgba[i + 3] = 255;
  }

  for (const ev of evaluated.layers) {
    rasterizeLayer(rgba, w, h, evaluated, ev);
  }

  return { width: w, height: h, rgba, evaluated };
}
