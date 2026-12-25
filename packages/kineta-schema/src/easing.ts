import type { EasingSpec } from './types';

function clamp01(t: number): number {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return t;
}

function sampleCubicBezierComponent(t: number, p1: number, p2: number): number {
  const inv = 1 - t;
  return 3 * inv * inv * t * p1 + 3 * inv * t * t * p2 + t * t * t;
}

function sampleCubicBezierDerivative(t: number, p1: number, p2: number): number {
  const inv = 1 - t;
  return 3 * inv * inv * p1 + 6 * inv * t * (p2 - p1) + 3 * t * t * (1 - p2);
}

/**
 * Deterministic Cubic Bezier solver using Newton-Raphson with bisection fallback.
 * Guarantees reproducible output across all JS engines and architectures.
 */
export function evaluateCubicBezier(
  progress: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): number {
  const x = clamp01(progress);
  if (x === 0 || x === 1) return x;
  if (x1 === y1 && x2 === y2) return x;

  let t = x;
  for (let i = 0; i < 8; i++) {
    const err = sampleCubicBezierComponent(t, x1, x2) - x;
    if (Math.abs(err) < 1e-6) {
      return sampleCubicBezierComponent(t, y1, y2);
    }
    const deriv = sampleCubicBezierDerivative(t, x1, x2);
    if (Math.abs(deriv) < 1e-6) break;
    t = Math.min(1, Math.max(0, t - err / deriv));
  }

  let lo = 0;
  let hi = 1;
  t = x;
  for (let i = 0; i < 20; i++) {
    const current = sampleCubicBezierComponent(t, x1, x2);
    if (Math.abs(current - x) < 1e-6) break;
    if (x > current) {
      lo = t;
    } else {
      hi = t;
    }
    t = (lo + hi) * 0.5;
  }

  return sampleCubicBezierComponent(t, y1, y2);
}

/**
 * Closed-form deterministic damped harmonic oscillator (spring physics).
 * Computes displacement from 0 -> 1 over normalized time `t` scaled by `durationSec`.
 */
export function evaluateSpring(
  progress: number,
  mass: number,
  stiffness: number,
  damping: number,
  initialVelocity = 0,
  durationSec = 1
): number {
  const tNorm = clamp01(progress);
  if (tNorm === 0) return 0;
  if (tNorm === 1) return 1;

  const m = Math.max(0.01, mass);
  const k = Math.max(0.01, stiffness);
  const c = Math.max(0.01, damping);
  const t = tNorm * Math.max(0.1, durationSec);

  const omega0 = Math.sqrt(k / m);
  const zeta = c / (2 * Math.sqrt(k * m));
  const y0 = -1; // starts 1 unit away from target 0
  const v0 = initialVelocity;

  let displacement: number;
  if (zeta < 1 - 1e-5) {
    // Underdamped
    const omegaD = omega0 * Math.sqrt(1 - zeta * zeta);
    const A = y0;
    const B = (zeta * omega0 * y0 + v0) / omegaD;
    displacement =
      Math.exp(-zeta * omega0 * t) * (A * Math.cos(omegaD * t) + B * Math.sin(omegaD * t));
  } else if (Math.abs(zeta - 1) <= 1e-5) {
    // Critically damped
    const A = y0;
    const B = v0 + omega0 * y0;
    displacement = (A + B * t) * Math.exp(-omega0 * t);
  } else {
    // Overdamped
    const gamma = omega0 * Math.sqrt(zeta * zeta - 1);
    const r1 = -zeta * omega0 + gamma;
    const r2 = -zeta * omega0 - gamma;
    const c1 = (v0 - r2 * y0) / (r1 - r2);
    const c2 = y0 - c1;
    displacement = c1 * Math.exp(r1 * t) + c2 * Math.exp(r2 * t);
  }

  // Smoothly blend tail at tNorm -> 1 so keyframes always settle cleanly at 1.0
  const settleBlend = tNorm > 0.92 ? (tNorm - 0.92) / 0.08 : 0;
  const raw = 1 + displacement;
  return raw * (1 - settleBlend) + 1 * settleBlend;
}

export function evaluateEasing(
  progress: number,
  spec: EasingSpec | undefined,
  segmentDurationSec = 1
): number {
  const t = clamp01(progress);
  if (!spec || spec === 'linear') return t;

  if (typeof spec === 'string') {
    switch (spec) {
      case 'easeInCubic':
        return t * t * t;
      case 'easeOutCubic': {
        const u = 1 - t;
        return 1 - u * u * u;
      }
      case 'easeInOutCubic':
        return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      case 'easeOutExpo':
        return t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
      case 'easeInOutExpo':
        if (t === 0 || t === 1) return t;
        return t < 0.5
          ? Math.pow(2, 20 * t - 10) / 2
          : (2 - Math.pow(2, -20 * t + 10)) / 2;
      case 'power4.in':
        return t * t * t * t;
      case 'power4.out': {
        const u = 1 - t;
        return 1 - u * u * u * u;
      }
      case 'power4.inOut':
        return t < 0.5 ? 8 * t * t * t * t : 1 - Math.pow(-2 * t + 2, 4) / 2;
      case 'back.out': {
        const c1 = 1.70158;
        const c3 = c1 + 1;
        const u = t - 1;
        return 1 + c3 * u * u * u + c1 * u * u;
      }
      default:
        return t;
    }
  }

  if (spec.type === 'cubic-bezier') {
    const [x1, y1, x2, y2] = spec.points;
    return evaluateCubicBezier(t, x1, y1, x2, y2);
  }

  if (spec.type === 'spring') {
    return evaluateSpring(
      t,
      spec.mass,
      spec.stiffness,
      spec.damping,
      spec.velocity ?? 0,
      segmentDurationSec
    );
  }

  return t;
}
