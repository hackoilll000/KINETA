import type { Vec2 } from '@kineta/schema';

export interface SvgPolyline {
  points: Vec2[];
  closed: boolean;
}

function cubicPoint(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: number): Vec2 {
  const mt = 1 - t;
  const mt2 = mt * mt;
  const t2 = t * t;
  return [
    mt2 * mt * p0[0] + 3 * mt2 * t * p1[0] + 3 * mt * t2 * p2[0] + t2 * t * p3[0],
    mt2 * mt * p0[1] + 3 * mt2 * t * p1[1] + 3 * mt * t2 * p2[1] + t2 * t * p3[1],
  ];
}

function quadPoint(p0: Vec2, p1: Vec2, p2: Vec2, t: number): Vec2 {
  const mt = 1 - t;
  return [
    mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0],
    mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1],
  ];
}

function flattenArc(
  x1: number,
  y1: number,
  rxIn: number,
  ryIn: number,
  phiDeg: number,
  largeArcFlag: number,
  sweepFlag: number,
  x2: number,
  y2: number,
  steps = 16
): Vec2[] {
  if (Math.hypot(x2 - x1, y2 - y1) < 1e-6) return [[x2, y2]];
  let rx = Math.abs(rxIn);
  let ry = Math.abs(ryIn);
  if (rx < 1e-6 || ry < 1e-6) return [[x2, y2]];

  const phi = (phiDeg * Math.PI) / 180;
  const cosPhi = Math.cos(phi);
  const sinPhi = Math.sin(phi);

  const dx2 = (x1 - x2) * 0.5;
  const dy2 = (y1 - y2) * 0.5;
  const x1p = cosPhi * dx2 + sinPhi * dy2;
  const y1p = -sinPhi * dx2 + cosPhi * dy2;

  const rxSq = rx * rx;
  const rySq = ry * ry;
  const x1pSq = x1p * x1p;
  const y1pSq = y1p * y1p;
  const lambda = x1pSq / rxSq + y1pSq / rySq;
  if (lambda > 1) {
    const s = Math.sqrt(lambda);
    rx *= s;
    ry *= s;
  }

  const rx2 = rx * rx;
  const ry2 = ry * ry;
  const num = Math.max(0, rx2 * ry2 - rx2 * y1pSq - ry2 * x1pSq);
  const den = rx2 * y1pSq + ry2 * x1pSq;
  const coef = (largeArcFlag === sweepFlag ? -1 : 1) * Math.sqrt(num / Math.max(1e-9, den));
  const cxp = (coef * (rx * y1p)) / ry;
  const cyp = (coef * (-ry * x1p)) / rx;

  const cx = cosPhi * cxp - sinPhi * cyp + (x1 + x2) * 0.5;
  const cy = sinPhi * cxp + cosPhi * cyp + (y1 + y2) * 0.5;

  const vecAngle = (ux: number, uy: number, vx: number, vy: number): number => {
    const dot = ux * vx + uy * vy;
    const len = Math.hypot(ux, uy) * Math.hypot(vx, vy);
    const ratio = Math.max(-1, Math.min(1, dot / Math.max(1e-9, len)));
    const ang = Math.acos(ratio);
    return ux * vy - uy * vx < 0 ? -ang : ang;
  };

  const ux = (x1p - cxp) / rx;
  const uy = (y1p - cyp) / ry;
  const vx = (-x1p - cxp) / rx;
  const vy = (-y1p - cyp) / ry;

  const theta1 = vecAngle(1, 0, ux, uy);
  let dTheta = vecAngle(ux, uy, vx, vy);
  if (sweepFlag === 0 && dTheta > 0) dTheta -= Math.PI * 2;
  if (sweepFlag === 1 && dTheta < 0) dTheta += Math.PI * 2;

  const pts: Vec2[] = [];
  for (let i = 1; i <= steps; i++) {
    const a = theta1 + (dTheta * i) / steps;
    const px = rx * Math.cos(a);
    const py = ry * Math.sin(a);
    pts.push([cosPhi * px - sinPhi * py + cx, sinPhi * px + cosPhi * py + cy]);
  }
  return pts;
}

/**
 * Deterministic SVG path `d` parser supporting M/L/H/V/C/S/Q/T/A/Z (absolute & relative)
 * flattened into polygonal subpaths.
 */
export function parseSvgPathToPolylines(d: string, curveSteps = 14): SvgPolyline[] {
  const tokens = d.match(/[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g);
  if (!tokens || tokens.length === 0) return [];

  const polylines: SvgPolyline[] = [];
  let current: SvgPolyline | null = null;
  let curX = 0;
  let curY = 0;
  let startX = 0;
  let startY = 0;
  let prevCmd = '';
  let prevCtrlX = 0;
  let prevCtrlY = 0;

  let idx = 0;
  let cmd = '';

  const isCmd = (tok: string): boolean => /^[a-zA-Z]$/.test(tok);
  const nextNum = (): number => {
    if (idx >= tokens.length) return 0;
    const v = parseFloat(tokens[idx++]);
    return Number.isFinite(v) ? v : 0;
  };
  const ensureCurrent = (): SvgPolyline => {
    if (!current) {
      current = { points: [[curX, curY]], closed: false };
      polylines.push(current);
    }
    return current;
  };

  while (idx < tokens.length) {
    if (isCmd(tokens[idx])) {
      cmd = tokens[idx++];
      if (cmd === 'Z' || cmd === 'z') {
        if (current) {
          current.closed = true;
          if (
            current.points.length > 0 &&
            Math.hypot(curX - startX, curY - startY) > 0.01
          ) {
            current.points.push([startX, startY]);
          }
        }
        curX = startX;
        curY = startY;
        prevCmd = cmd;
        continue;
      }
    } else if (!cmd) {
      idx++;
      continue;
    }

    const rel = cmd === cmd.toLowerCase();
    const upper = cmd.toUpperCase();

    if (upper === 'M') {
      const nx = nextNum() + (rel ? curX : 0);
      const ny = nextNum() + (rel ? curY : 0);
      curX = nx;
      curY = ny;
      startX = nx;
      startY = ny;
      current = { points: [[nx, ny]], closed: false };
      polylines.push(current);
      // Subsequent coordinate pairs after M/m are treated as implicit L/l
      cmd = rel ? 'l' : 'L';
      prevCmd = 'M';
    } else if (upper === 'L') {
      const nx = nextNum() + (rel ? curX : 0);
      const ny = nextNum() + (rel ? curY : 0);
      ensureCurrent().points.push([nx, ny]);
      curX = nx;
      curY = ny;
      prevCmd = upper;
    } else if (upper === 'H') {
      const nx = nextNum() + (rel ? curX : 0);
      ensureCurrent().points.push([nx, curY]);
      curX = nx;
      prevCmd = upper;
    } else if (upper === 'V') {
      const ny = nextNum() + (rel ? curY : 0);
      ensureCurrent().points.push([curX, ny]);
      curY = ny;
      prevCmd = upper;
    } else if (upper === 'C') {
      const x1 = nextNum() + (rel ? curX : 0);
      const y1 = nextNum() + (rel ? curY : 0);
      const x2 = nextNum() + (rel ? curX : 0);
      const y2 = nextNum() + (rel ? curY : 0);
      const x = nextNum() + (rel ? curX : 0);
      const y = nextNum() + (rel ? curY : 0);
      const poly = ensureCurrent();
      const p0: Vec2 = [curX, curY];
      for (let s = 1; s <= curveSteps; s++) {
        poly.points.push(cubicPoint(p0, [x1, y1], [x2, y2], [x, y], s / curveSteps));
      }
      prevCtrlX = x2;
      prevCtrlY = y2;
      curX = x;
      curY = y;
      prevCmd = upper;
    } else if (upper === 'S') {
      const x1 = prevCmd === 'C' || prevCmd === 'S' ? 2 * curX - prevCtrlX : curX;
      const y1 = prevCmd === 'C' || prevCmd === 'S' ? 2 * curY - prevCtrlY : curY;
      const x2 = nextNum() + (rel ? curX : 0);
      const y2 = nextNum() + (rel ? curY : 0);
      const x = nextNum() + (rel ? curX : 0);
      const y = nextNum() + (rel ? curY : 0);
      const poly = ensureCurrent();
      const p0: Vec2 = [curX, curY];
      for (let s = 1; s <= curveSteps; s++) {
        poly.points.push(cubicPoint(p0, [x1, y1], [x2, y2], [x, y], s / curveSteps));
      }
      prevCtrlX = x2;
      prevCtrlY = y2;
      curX = x;
      curY = y;
      prevCmd = 'S';
    } else if (upper === 'Q') {
      const x1 = nextNum() + (rel ? curX : 0);
      const y1 = nextNum() + (rel ? curY : 0);
      const x = nextNum() + (rel ? curX : 0);
      const y = nextNum() + (rel ? curY : 0);
      const poly = ensureCurrent();
      const p0: Vec2 = [curX, curY];
      for (let s = 1; s <= curveSteps; s++) {
        poly.points.push(quadPoint(p0, [x1, y1], [x, y], s / curveSteps));
      }
      prevCtrlX = x1;
      prevCtrlY = y1;
      curX = x;
      curY = y;
      prevCmd = 'Q';
    } else if (upper === 'T') {
      const x1 = prevCmd === 'Q' || prevCmd === 'T' ? 2 * curX - prevCtrlX : curX;
      const y1 = prevCmd === 'Q' || prevCmd === 'T' ? 2 * curY - prevCtrlY : curY;
      const x = nextNum() + (rel ? curX : 0);
      const y = nextNum() + (rel ? curY : 0);
      const poly = ensureCurrent();
      const p0: Vec2 = [curX, curY];
      for (let s = 1; s <= curveSteps; s++) {
        poly.points.push(quadPoint(p0, [x1, y1], [x, y], s / curveSteps));
      }
      prevCtrlX = x1;
      prevCtrlY = y1;
      curX = x;
      curY = y;
      prevCmd = 'T';
    } else if (upper === 'A') {
      const rx = nextNum();
      const ry = nextNum();
      const rot = nextNum();
      const large = nextNum();
      const sweep = nextNum();
      const x = nextNum() + (rel ? curX : 0);
      const y = nextNum() + (rel ? curY : 0);
      const poly = ensureCurrent();
      const arcPts = flattenArc(curX, curY, rx, ry, rot, large ? 1 : 0, sweep ? 1 : 0, x, y, curveSteps);
      for (const p of arcPts) poly.points.push(p);
      curX = x;
      curY = y;
      prevCmd = 'A';
    } else {
      idx++;
    }
  }

  return polylines.filter((p) => p.points.length >= 2);
}

/**
 * Resamples a polyline uniformly by arc length to exactly `targetCount` points.
 */
export function resamplePolyline(poly: SvgPolyline, targetCount = 64): Vec2[] {
  const pts = poly.points;
  if (pts.length === 0) return [];
  if (pts.length === 1 || targetCount <= 1) return [pts[0]];

  const cumLen: number[] = [0];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    cumLen.push(total);
  }
  if (total < 1e-6) {
    return Array.from({ length: targetCount }, () => [...pts[0]] as Vec2);
  }

  const out: Vec2[] = [];
  let segIdx = 0;
  for (let k = 0; k < targetCount; k++) {
    const targetDist = (k / (targetCount - 1)) * total;
    while (segIdx < cumLen.length - 2 && cumLen[segIdx + 1] < targetDist) {
      segIdx++;
    }
    const segStart = cumLen[segIdx];
    const segEnd = cumLen[segIdx + 1];
    const u = Math.max(0, Math.min(1, (targetDist - segStart) / Math.max(1e-6, segEnd - segStart)));
    const a = pts[segIdx];
    const b = pts[segIdx + 1];
    out.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]);
  }
  return out;
}

/**
 * Morphs between two SVG path strings cleanly via uniform arc-length resampling.
 */
export function morphSvgPolylines(
  fromPolys: SvgPolyline[],
  toPolys: SvgPolyline[] | undefined,
  progress = 0
): SvgPolyline[] {
  if (!toPolys || toPolys.length === 0 || progress <= 0.0001) return fromPolys;
  if (progress >= 0.9999) return toPolys;

  const t = Math.max(0, Math.min(1, progress));
  const count = Math.max(fromPolys.length, toPolys.length);
  const out: SvgPolyline[] = [];
  for (let i = 0; i < count; i++) {
    const a = fromPolys[Math.min(i, fromPolys.length - 1)];
    const b = toPolys[Math.min(i, toPolys.length - 1)];
    const sampleCount = 64;
    const ra = resamplePolyline(a, sampleCount);
    const rb = resamplePolyline(b, sampleCount);
    const mixed: Vec2[] = [];
    for (let k = 0; k < sampleCount; k++) {
      mixed.push([
        ra[k][0] + (rb[k][0] - ra[k][0]) * t,
        ra[k][1] + (rb[k][1] - ra[k][1]) * t,
      ]);
    }
    out.push({ points: mixed, closed: t < 0.5 ? a.closed : b.closed });
  }
  return out;
}

/**
 * Trims a list of polylines along normalized [0..1] arc length (`trimStart`, `trimEnd`, `trimOffset`).
 */
export function trimSvgPolylines(
  polylines: SvgPolyline[],
  trimStart = 0,
  trimEnd = 1,
  trimOffset = 0
): SvgPolyline[] {
  const rawS = trimStart + trimOffset;
  const rawE = trimEnd + trimOffset;
  const s = Math.max(0, Math.min(1, Math.min(rawS, rawE)));
  const e = Math.max(0, Math.min(1, Math.max(rawS, rawE)));
  if (e - s <= 1e-4) return [];
  if (s <= 0.0001 && e >= 0.9999) return polylines;

  return polylines
    .map((poly) => {
      const pts = poly.points;
      if (pts.length < 2) return poly;
      const cumLen: number[] = [0];
      let total = 0;
      for (let i = 1; i < pts.length; i++) {
        total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
        cumLen.push(total);
      }
      if (total < 1e-6) return poly;

      const d0 = s * total;
      const d1 = e * total;
      const out: Vec2[] = [];

      for (let i = 0; i < pts.length - 1; i++) {
        const aD = cumLen[i];
        const bD = cumLen[i + 1];
        if (bD < d0 || aD > d1) continue;
        const segLen = Math.max(1e-6, bD - aD);
        const a = pts[i];
        const b = pts[i + 1];
        const t0 = Math.max(0, Math.min(1, (d0 - aD) / segLen));
        const t1 = Math.max(0, Math.min(1, (d1 - aD) / segLen));
        if (out.length === 0) {
          out.push([a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0]);
        }
        out.push([a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1]);
      }
      return { points: out, closed: false };
    })
    .filter((p) => p.points.length >= 2);
}
