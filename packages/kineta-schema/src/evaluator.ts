import { evaluateEasing } from './easing';
import type {
  CameraRig,
  EvaluatedCamera,
  EvaluatedFrame,
  EvaluatedGlyphState,
  EvaluatedLayer,
  KeyframePropertyMap,
  KinetaLayer,
  KinetaProject,
  LayerKeyframe,
  Vec3,
} from './types';

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

/**
 * Deterministic 32-bit FNV-1a hash + avalanche mixer for seeded noise and content-addressable frame caching.
 */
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

function evaluateCameraRig(rig: CameraRig, timeSec: number): EvaluatedCamera {
  const kfs = rig.keyframes;
  const position = interpolateProperty(kfs, timeSec, 'position', rig.position, lerpVec3);
  const target = interpolateProperty(kfs, timeSec, 'target', rig.target, lerpVec3);
  const fov = interpolateProperty(kfs, timeSec, 'fov', rig.fov, lerp);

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
  if (rig.shake?.enabled && rig.shake.amplitude > 0) {
    const freq = rig.shake.frequency || 2.5;
    const amp = rig.shake.amplitude;
    const seed = rig.shake.seed || 42;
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

/**
 * Pure deterministic frame evaluation function:
 * evaluateSceneFrame(project, frameIndex) -> exact EvaluatedFrame + contentHash
 */
export function evaluateSceneFrame(
  project: KinetaProject,
  frameIndex: number,
  subframeOffset = 0
): EvaluatedFrame {
  const fps = Math.max(1, project.canvas.fps);
  const totalFrames = Math.max(1, Math.round(project.canvas.durationSeconds * fps));
  const clampedFrame = Math.min(totalFrames - 1, Math.max(0, frameIndex));
  const timeSec = (clampedFrame + subframeOffset) / fps;

  // Find active scene for current timeSec (fallback to first scene)
  const activeScene =
    project.scenes.find((s) => timeSec >= s.startSec && timeSec <= s.endSec) ??
    project.scenes[0];

  const cameraRig = activeScene?.camera ?? project.camera;
  const camera = evaluateCameraRig(cameraRig, timeSec);
  const lights = activeScene?.lights ?? project.lights;
  const backgroundColor = activeScene?.backgroundColor ?? project.canvas.backgroundColor;

  const activeLayers: EvaluatedLayer[] = [];

  for (const layer of activeScene?.layers ?? []) {
    if (layer.visible === false) continue;
    if (timeSec < layer.startSec || timeSec > layer.endSec) continue;

    const localTimeSec = timeSec - layer.startSec;
    const layerSpan = Math.max(1e-6, layer.endSec - layer.startSec);
    const normalizedTime = localTimeSec / layerSpan;

    // Keyframes use project-absolute timeSec
    const kfs = layer.keyframes;
    const position = interpolateProperty(kfs, timeSec, 'position', layer.transform.position, lerpVec3);
    const rotation = interpolateProperty(kfs, timeSec, 'rotation', layer.transform.rotation, lerpVec3);
    const scale = interpolateProperty(kfs, timeSec, 'scale', layer.transform.scale, lerpVec3);
    const opacity = interpolateProperty(
      kfs,
      timeSec,
      'opacity',
      layer.opacity ?? 1,
      lerp
    );
    const blur = interpolateProperty(kfs, timeSec, 'blur', 0, lerp);
    const hasTextRevealKf = kfs?.some((k) => k.properties.textReveal !== undefined);
    const textRevealOverride = hasTextRevealKf
      ? interpolateProperty(kfs, timeSec, 'textReveal', 1, lerp)
      : undefined;
    const emissiveIntensityOverride = kfs?.some((k) => k.properties.emissiveIntensity !== undefined)
      ? interpolateProperty(
          kfs,
          timeSec,
          'emissiveIntensity',
          layer.kind === '3d' ? layer.material.emissiveIntensity ?? 0 : 0,
          lerp
        )
      : undefined;

    const { reveal, glyphs } = evaluateStaggeredText(layer, localTimeSec, textRevealOverride);

    const dx = position[0] - camera.position[0];
    const dy = position[1] - camera.position[1];
    const dz = position[2] - camera.position[2];
    const cameraDistance = Math.sqrt(dx * dx + dy * dy + dz * dz);

    activeLayers.push({
      id: layer.id,
      name: layer.name,
      kind: layer.kind,
      layer,
      localTimeSec,
      normalizedTime,
      position,
      rotation,
      scale,
      opacity: Math.min(1, Math.max(0, opacity)),
      blur: Math.max(0, blur),
      emissiveIntensityOverride,
      textReveal: reveal,
      glyphs,
      cameraDistance,
    });
  }

  // Depth sort back-to-front (largest cameraDistance first) for deterministic painter/translucent layering
  activeLayers.sort((a, b) => b.cameraDistance - a.cameraDistance);

  const activeMarkers: EvaluatedFrame['activeMarkers'] = [];
  for (const track of project.audio ?? []) {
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

  const hashPayload = JSON.stringify({
    w: project.canvas.width,
    h: project.canvas.height,
    bg: backgroundColor,
    cam: camera,
    lights,
    layers: activeLayers.map((l) => ({
      id: l.id,
      pos: l.position.map((v) => Math.round(v * 1000)),
      rot: l.rotation.map((v) => Math.round(v * 1000)),
      scl: l.scale.map((v) => Math.round(v * 1000)),
      op: Math.round(l.opacity * 1000),
      bl: Math.round(l.blur * 100),
      tr: Math.round(l.textReveal * 1000),
      em: l.emissiveIntensityOverride,
    })),
  });

  return {
    frameIndex: clampedFrame,
    timeSec,
    fps,
    width: project.canvas.width,
    height: project.canvas.height,
    backgroundColor,
    activeSceneId: activeScene?.id ?? 'default',
    activeSceneName: activeScene?.name ?? 'Main Scene',
    camera,
    lights,
    layers: activeLayers,
    activeMarkers,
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
