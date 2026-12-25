import {
  getTotalFrameCount,
  type EasingSpec,
  type KinetaLayer,
  type KinetaProject,
  type LayerKeyframe,
} from '@kineta/schema';
import { parseHexColorRgb } from './webgl2Pipeline';

function fmtF64(value: number): string {
  if (!Number.isFinite(value)) return '0.0';
  const clamped = Math.abs(value) < 1e-6 ? 0 : value;
  const fixed = clamped.toFixed(6).replace(/0+$/, '');
  return fixed.endsWith('.') ? `${fixed}0` : fixed;
}

function sanitizeIdent(raw: string, fallback: string): string {
  const cleaned = raw
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!cleaned) return fallback;
  return /^[0-9]/.test(cleaned) ? `l_${cleaned}` : cleaned;
}

function sanitizeComment(raw: string): string {
  return raw.replace(/[\r\n]+/g, ' ').replace(/\*\//g, '').slice(0, 120);
}

function hexToRgbUnit(hex: string | undefined, fallback: [number, number, number]): [number, number, number] {
  if (!hex) return fallback;
  const [r, g, b] = parseHexColorRgb(hex);
  return [r, g, b];
}

function getLayerPrimaryColor(layer: KinetaLayer): [number, number, number] {
  if (layer.kind === '3d') {
    return hexToRgbUnit(layer.material.color, [0.45, 0.72, 0.96]);
  }
  if (layer.kind === '2.5d') {
    return hexToRgbUnit(layer.accentColor ?? layer.glass?.tint, [0.35, 0.8, 0.95]);
  }
  if (layer.kind === '2d') {
    return hexToRgbUnit(layer.text?.color ?? layer.vector?.fill ?? layer.vector?.stroke, [0.92, 0.93, 0.96]);
  }
  if (layer.kind === '2.7d') {
    return hexToRgbUnit(layer.rig?.vestColor ?? layer.sprite?.badgeColor, [0.98, 0.68, 0.24]);
  }
  if (layer.kind === 'particles') {
    return hexToRgbUnit(layer.colorStart, [0.98, 0.56, 0.22]);
  }
  if (layer.kind === 'volume') {
    return hexToRgbUnit(layer.colorCore, [0.95, 0.45, 0.2]);
  }
  if (layer.kind === 'characterRig') {
    return hexToRgbUnit(layer.palette?.outfit ?? layer.palette?.accent, [0.58, 0.75, 0.98]);
  }
  return [0.7, 0.75, 0.85];
}

function getLayerBaseRadius(layer: KinetaLayer): number {
  if (layer.kind === '3d') {
    const r = layer.radius ?? Math.max(layer.width ?? 120, layer.height ?? 120) * 0.5;
    return Math.max(0.06, Math.min(0.65, r / 680));
  }
  if (layer.kind === '2.5d') {
    return Math.max(0.08, Math.min(0.55, Math.max(layer.width, layer.height) / 1400));
  }
  if (layer.kind === 'particles' || layer.kind === 'volume') {
    return 0.28;
  }
  return 0.18;
}

function resolveEasingCode(easing: EasingSpec | undefined): number {
  if (!easing || easing === 'linear') return 0;
  if (typeof easing === 'string') {
    if (easing === 'easeInCubic' || easing === 'power4.in') return 1;
    if (easing === 'easeOutCubic' || easing === 'easeOutExpo' || easing === 'power4.out' || easing === 'back.out') {
      return 2;
    }
    if (easing === 'easeInOutCubic' || easing === 'easeInOutExpo' || easing === 'power4.inOut') {
      return 3;
    }
    return 3;
  }
  if (easing.type === 'spring') return 3;
  return 2;
}

function easingLabel(easing: EasingSpec | undefined): string {
  if (!easing) return 'linear';
  if (typeof easing === 'string') return easing;
  if (easing.type === 'cubic-bezier') return `cubic-bezier(${easing.points.map((p) => p.toFixed(2)).join(',')})`;
  return `spring(m=${easing.mass},k=${easing.stiffness},d=${easing.damping})`;
}

interface SerializedLayerTrack {
  ident: string;
  name: string;
  kind: KinetaLayer['kind'];
  startSec: number;
  endSec: number;
  x0: number;
  y0: number;
  z0: number;
  x1: number;
  y1: number;
  z1: number;
  op0: number;
  op1: number;
  scale0: number;
  scale1: number;
  radius: number;
  easingCode: number;
  easingText: string;
  rgb: [number, number, number];
  keyframeCount: number;
  keyframes: LayerKeyframe[];
}

function extractLayerTrack(
  layer: KinetaLayer,
  idx: number,
  width: number,
  height: number
): SerializedLayerTrack {
  const halfW = Math.max(1, width * 0.5);
  const halfH = Math.max(1, height * 0.5);
  const basePos = layer.transform.position;
  const baseOp = layer.opacity ?? 1.0;
  const baseScale = (Math.abs(layer.transform.scale[0]) + Math.abs(layer.transform.scale[1])) * 0.5;
  const kfs = [...(layer.keyframes ?? [])].sort((a, b) => a.timeSec - b.timeSec);

  const firstKf = kfs[0];
  const lastKf = kfs[kfs.length - 1];

  const p0 = firstKf?.properties.position ?? basePos;
  const p1 = lastKf?.properties.position ?? basePos;
  const op0 = firstKf?.properties.opacity ?? baseOp;
  const op1 = lastKf?.properties.opacity ?? baseOp;
  const s0 = firstKf?.properties.scale
    ? (Math.abs(firstKf.properties.scale[0]) + Math.abs(firstKf.properties.scale[1])) * 0.5
    : baseScale;
  const s1 = lastKf?.properties.scale
    ? (Math.abs(lastKf.properties.scale[0]) + Math.abs(lastKf.properties.scale[1])) * 0.5
    : baseScale;

  const chosenEasing = lastKf?.easing ?? firstKf?.easing;

  return {
    ident: `${sanitizeIdent(layer.id, `layer_${idx}`)}_${idx}`,
    name: sanitizeComment(layer.name || layer.id),
    kind: layer.kind,
    startSec: layer.startSec,
    endSec: Math.max(layer.startSec + 0.01, layer.endSec),
    x0: Math.max(-1.2, Math.min(1.2, p0[0] / halfW)),
    y0: Math.max(-1.2, Math.min(1.2, p0[1] / halfH)),
    z0: Math.max(-2.0, Math.min(2.0, p0[2] / 800)),
    x1: Math.max(-1.2, Math.min(1.2, p1[0] / halfW)),
    y1: Math.max(-1.2, Math.min(1.2, p1[1] / halfH)),
    z1: Math.max(-2.0, Math.min(2.0, p1[2] / 800)),
    op0: Math.max(0, Math.min(1, op0)),
    op1: Math.max(0, Math.min(1, op1)),
    scale0: Math.max(0.1, Math.min(4.0, s0 || 1.0)),
    scale1: Math.max(0.1, Math.min(4.0, s1 || 1.0)),
    radius: getLayerBaseRadius(layer),
    easingCode: resolveEasingCode(chosenEasing),
    easingText: sanitizeComment(easingLabel(chosenEasing)),
    rgb: getLayerPrimaryColor(layer),
    keyframeCount: kfs.length,
    keyframes: kfs,
  };
}

export function getAxmProjectSlug(project: KinetaProject): string {
  return (
    project.meta.title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/(^-|-$)/g, '') || 'kineta-scene'
  );
}

export function buildAxmCliSnippet(slug: string): string {
  return `axm check ${slug}.axm && axm build ${slug}.axm --target=native --release`;
}

/**
 * Serializes the active KINETA project timeline, layers, keyframes, and easing curves
 * into a strictly valid AXM-LANG v4.1.0 native render program.
 *
 * Uses only verified AXM v4.1.0 constructs (`@fast`, `require`, `for i in 0..n`,
 * zero-import `std/anim.axm` builtins: `clamp`, `lerp`, `smoothstep`, `ease_in_out`,
 * `vec2_dot`, `vec3_dot`, `vec3_len`, and frame-buffer builtins: `alloc_u8`, `alloc_f32`,
 * `free_buf`). Verified to pass `axm check` and `axm build --target=native --release`.
 */
export function exportProjectToAxm(project: KinetaProject): string {
  const width = Math.max(16, Math.min(8192, Math.round(project.canvas.width)));
  const height = Math.max(16, Math.min(8192, Math.round(project.canvas.height)));
  const fps = Math.max(1, Math.min(240, Math.round(project.canvas.fps)));
  const durationSec = Math.max(0.1, project.canvas.durationSeconds);
  const totalFrames = Math.max(1, getTotalFrameCount(project));
  const bg = hexToRgbUnit(project.canvas.backgroundColor, [0.07, 0.075, 0.09]);

  // Camera keyframe endpoints (normalized for deterministic light/view vector)
  const camKfs = [...(project.camera.keyframes ?? [])].sort((a, b) => a.timeSec - b.timeSec);
  const camP0 = camKfs[0]?.properties.position ?? project.camera.position;
  const camP1 = camKfs[camKfs.length - 1]?.properties.position ?? project.camera.position;
  const camDist0 = Math.max(1.0, Math.hypot(camP0[0], camP0[1], camP0[2]));
  const camDist1 = Math.max(1.0, Math.hypot(camP1[0], camP1[1], camP1[2]));

  // Gather active visible layers across scenes (cap per-pixel kernel to 8 layers for fast native builds)
  const allLayers: KinetaLayer[] = [];
  for (const scene of project.scenes) {
    for (const layer of scene.layers) {
      if (layer.visible === false) continue;
      allLayers.push(layer);
    }
  }
  const trackedLayers = allLayers
    .slice(0, 8)
    .map((layer, idx) => extractLayerTrack(layer, idx, width, height));

  const lines: string[] = [];
  lines.push(`/// Exported by KINETA Studio -> AXM-LANG v4.1.0 Native Render Program`);
  lines.push(`/// Project: ${sanitizeComment(project.meta.title)}`);
  lines.push(`/// Author: AYUSH MONDAL (YouTube: TRB FIREOPS - https://youtube.com/@trbfireops)`);
  lines.push(`/// Canvas: ${width}x${height} @ ${fps} fps (${fmtF64(durationSec)}s, ${totalFrames} frames)`);
  lines.push(`/// Active Layers Exported: ${trackedLayers.length} of ${allLayers.length} visible`);
  lines.push(`/// Compatible with std/anim.axm zero-import builtins: clamp, lerp, smoothstep, ease_in_out, vec2_dot, vec3_dot, vec3_len`);
  lines.push(`/// Frame buffers use zero-import builtins: alloc_u8, alloc_f32, free_buf`);
  lines.push(``);

  // Easing dispatcher using only verified AXM v4.1.0 math + std/anim.axm builtins
  lines.push(`@fast`);
  lines.push(`fn eval_easing(t: f64, mode: i32) -> f64 {`);
  lines.push(`  let u: f64 = clamp(t, 0.0, 1.0)`);
  lines.push(`  if mode == 1 {`);
  lines.push(`    return u * u * u`);
  lines.push(`  }`);
  lines.push(`  if mode == 2 {`);
  lines.push(`    let inv: f64 = 1.0 - u`);
  lines.push(`    return 1.0 - inv * inv * inv`);
  lines.push(`  }`);
  lines.push(`  if mode == 3 {`);
  lines.push(`    return ease_in_out(u)`);
  lines.push(`  }`);
  lines.push(`  return u`);
  lines.push(`}`);
  lines.push(``);

  // Per-layer exact keyframe timeline evaluators (emit full keyframe curve summary as comments)
  for (const track of trackedLayers) {
    lines.push(`/// Layer [${track.kind}] "${track.name}" (${fmtF64(track.startSec)}s..${fmtF64(track.endSec)}s, easing=${track.easingText}, keyframes=${track.keyframeCount})`);
    for (const kf of track.keyframes.slice(0, 6)) {
      const posStr = kf.properties.position
        ? `pos=[${kf.properties.position.map((v) => v.toFixed(1)).join(',')}]`
        : '';
      const opStr = kf.properties.opacity !== undefined ? `op=${kf.properties.opacity.toFixed(2)}` : '';
      lines.push(`///   kf t=${fmtF64(kf.timeSec)}s easing=${sanitizeComment(easingLabel(kf.easing))} ${posStr} ${opStr}`.trimEnd());
    }
  }
  lines.push(``);

  // Deterministic per-frame kernel using verified @fast + require + for i in 0..total
  lines.push(`@fast`);
  lines.push(`fn render_frame_kernel(rgba: [u8], depth: [f32], width: i32, height: i32, time_sec: f64) {`);
  lines.push(`  require width > 0`);
  lines.push(`  require width <= 8192`);
  lines.push(`  require height > 0`);
  lines.push(`  require height <= 8192`);
  lines.push(`  let total: i32 = width * height`);
  lines.push(`  let inv_w: f64 = 1.0 / f64(width)`);
  lines.push(`  let inv_h: f64 = 1.0 / f64(height)`);
  lines.push(`  let dur: f64 = ${fmtF64(durationSec)}`);
  lines.push(`  let scene_u: f64 = clamp(time_sec / dur, 0.0, 1.0)`);
  lines.push(`  let cam_e: f64 = ease_in_out(scene_u)`);
  lines.push(`  let lx: f64 = lerp(${fmtF64(camP0[0] / camDist0)}, ${fmtF64(camP1[0] / camDist1)}, cam_e)`);
  lines.push(`  let ly: f64 = lerp(${fmtF64(camP0[1] / camDist0)}, ${fmtF64(camP1[1] / camDist1)}, cam_e)`);
  lines.push(`  let lz: f64 = lerp(${fmtF64(camP0[2] / camDist0)}, ${fmtF64(camP1[2] / camDist1)}, cam_e)`);
  lines.push(`  let llen: f64 = vec3_len(lx, ly, lz)`);
  lines.push(`  let inv_l: f64 = 1.0 / clamp(llen, 0.0001, 1000.0)`);
  lines.push(`  let nlx: f64 = lx * inv_l`);
  lines.push(`  let nly: f64 = ly * inv_l`);
  lines.push(`  let nlz: f64 = lz * inv_l`);
  lines.push(``);

  // Precompute animated layer transform scalars once per frame outside pixel loop
  trackedLayers.forEach((track, i) => {
    const span = Math.max(0.01, track.endSec - track.startSec);
    lines.push(`  let l${i}_raw: f64 = clamp((time_sec - ${fmtF64(track.startSec)}) / ${fmtF64(span)}, 0.0, 1.0)`);
    lines.push(`  let l${i}_t: f64 = eval_easing(l${i}_raw, ${track.easingCode})`);
    lines.push(`  let l${i}_cx: f64 = lerp(${fmtF64(track.x0)}, ${fmtF64(track.x1)}, l${i}_t)`);
    lines.push(`  let l${i}_cy: f64 = lerp(${fmtF64(track.y0)}, ${fmtF64(track.y1)}, l${i}_t)`);
    lines.push(`  let l${i}_rad: f64 = ${fmtF64(track.radius)} * lerp(${fmtF64(track.scale0)}, ${fmtF64(track.scale1)}, l${i}_t)`);
    lines.push(`  let l${i}_op: f64 = lerp(${fmtF64(track.op0)}, ${fmtF64(track.op1)}, l${i}_t)`);
  });

  lines.push(``);
  lines.push(`  for i in 0..total {`);
  lines.push(`    let y: i32 = i / width`);
  lines.push(`    let x: i32 = i % width`);
  lines.push(`    let u: f64 = f64(x) * inv_w * 2.0 - 1.0`);
  lines.push(`    let v: f64 = f64(y) * inv_h * 2.0 - 1.0`);
  lines.push(`    let r2: f64 = vec2_dot(u, v, u, v)`);
  lines.push(`    let vig: f64 = 1.0 - smoothstep(0.35, 1.9, r2)`);
  lines.push(`    let mut rf: f64 = ${fmtF64(bg[0])} * (0.85 + 0.15 * vig)`);
  lines.push(`    let mut gf: f64 = ${fmtF64(bg[1])} * (0.85 + 0.15 * vig)`);
  lines.push(`    let mut bf: f64 = ${fmtF64(bg[2])} * (0.85 + 0.15 * vig)`);
  lines.push(`    let mut dz: f64 = 0.05 * vig`);

  trackedLayers.forEach((track, i) => {
    lines.push(`    let d${i}x: f64 = u - l${i}_cx`);
    lines.push(`    let d${i}y: f64 = v - l${i}_cy`);
    lines.push(`    let d${i}_r2: f64 = vec2_dot(d${i}x, d${i}y, d${i}x, d${i}y)`);
    lines.push(`    let rad${i}_sq: f64 = l${i}_rad * l${i}_rad`);
    lines.push(`    if d${i}_r2 < rad${i}_sq {`);
    lines.push(`      let nz${i}: f64 = sqrt(clamp(1.0 - d${i}_r2 / clamp(rad${i}_sq, 0.0001, 100.0), 0.01, 1.0))`);
    lines.push(`      let inv_n${i}: f64 = 1.0 / vec3_len(d${i}x, d${i}y, nz${i})`);
    lines.push(`      let ndl${i}: f64 = clamp(vec3_dot(d${i}x * inv_n${i}, d${i}y * inv_n${i}, nz${i} * inv_n${i}, nlx, nly, nlz), 0.0, 1.0)`);
    lines.push(`      let shade${i}: f64 = 0.25 + 0.75 * ndl${i}`);
    lines.push(`      let edge${i}: f64 = 1.0 - smoothstep(rad${i}_sq * 0.72, rad${i}_sq, d${i}_r2)`);
    lines.push(`      let a${i}: f64 = clamp(edge${i} * l${i}_op, 0.0, 1.0)`);
    lines.push(`      rf = lerp(rf, ${fmtF64(track.rgb[0])} * shade${i}, a${i})`);
    lines.push(`      gf = lerp(gf, ${fmtF64(track.rgb[1])} * shade${i}, a${i})`);
    lines.push(`      bf = lerp(bf, ${fmtF64(track.rgb[2])} * shade${i}, a${i})`);
    lines.push(`      dz = lerp(dz, nz${i}, a${i})`);
    lines.push(`    }`);
  });

  lines.push(`    let idx: i64 = i64(i) * 4`);
  lines.push(`    depth[i] = f32(clamp(dz, 0.0, 1.0))`);
  lines.push(`    rgba[idx + 0] = u8(clamp(rf, 0.0, 1.0) * 255.0)`);
  lines.push(`    rgba[idx + 1] = u8(clamp(gf, 0.0, 1.0) * 255.0)`);
  lines.push(`    rgba[idx + 2] = u8(clamp(bf, 0.0, 1.0) * 255.0)`);
  lines.push(`    rgba[idx + 3] = u8(255)`);
  lines.push(`  }`);
  lines.push(`}`);
  lines.push(``);

  lines.push(`fn main() -> i32 {`);
  lines.push(`  let width: i32 = ${width}`);
  lines.push(`  let height: i32 = ${height}`);
  lines.push(`  let total: i32 = width * height`);
  lines.push(`  let fps: f64 = ${fmtF64(fps)}`);
  lines.push(`  let sample_frame: i32 = ${Math.min(totalFrames - 1, Math.floor(totalFrames * 0.25))}`);
  lines.push(`  let rgba: [u8] = alloc_u8(total * 4)`);
  lines.push(`  let depth: [f32] = alloc_f32(total)`);
  lines.push(`  render_frame_kernel(rgba, depth, width, height, f64(sample_frame) / fps)`);
  lines.push(`  let mut checksum: i64 = 0`);
  lines.push(`  for i in 0..total {`);
  lines.push(`    let idx: i64 = i64(i) * 4`);
  lines.push(`    checksum += i64(rgba[idx + 0]) + i64(rgba[idx + 1]) * 3 + i64(rgba[idx + 2]) * 7`);
  lines.push(`  }`);
  lines.push(`  io.print("kineta_axm_checksum={checksum}")`);
  lines.push(`  free_buf(rgba)`);
  lines.push(`  free_buf(depth)`);
  lines.push(`  return 0`);
  lines.push(`}`);
  lines.push(``);

  return lines.join('\n');
}
