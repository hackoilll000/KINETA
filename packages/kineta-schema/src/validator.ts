import type { EasingSpec, ValidationIssue, ValidationResult } from './types';

const VALID_EASINGS = new Set([
  'linear',
  'easeInCubic',
  'easeOutCubic',
  'easeInOutCubic',
  'easeOutExpo',
  'easeInOutExpo',
  'power4.in',
  'power4.out',
  'power4.inOut',
  'back.out',
]);

const VALID_POSES = new Set(['stand', 'walk', 'point', 'wave', 'shock', 'celebrate', 'drill']);
const VALID_EXPRESSIONS = new Set(['neutral', 'happy', 'serious', 'worried', 'shock']);
const VALID_PARTICLE_PRESETS = new Set([
  'sparks',
  'smoke',
  'gas-plume',
  'confetti',
  'shockwave',
  'data-stream',
  'rain',
]);
const VALID_RIG_MODES = new Set(['free', 'orbit', 'followLayer', 'dollyZoom']);
const VALID_JOINT_TYPES = new Set(['spring', 'hinge', 'pendulum', 'gear', 'piston']);
const VALID_CAPTION_STYLES = new Set(['word-pop-stroke', 'subtitle-rail', 'editorial-box']);
const VALID_MESH_TYPES = new Set([
  'icosahedron',
  'octahedron',
  'torusKnot',
  'torus',
  'cube',
  'sphere',
  'prismGrid',
  'cylinder',
  'cone',
  'capsule',
  'plane',
  'customMesh',
  'gltf',
]);

function isHexColor(value: unknown): boolean {
  return typeof value === 'string' && /^#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.test(value);
}

function validateEnvironment(
  env: unknown,
  path: string,
  issues: ValidationIssue[]
): void {
  if (env === undefined) return;
  if (!isRecord(env)) {
    issues.push({
      path,
      severity: 'error',
      message: 'environment must be an object.',
      suggestion: 'Set "environment": { "skyTopColor": "#0E131D", "skyBottomColor": "#181B20" }.',
    });
    return;
  }
  if (env.skyTopColor !== undefined && !isHexColor(env.skyTopColor)) {
    issues.push({
      path: `${path}.skyTopColor`,
      severity: 'error',
      message: 'environment.skyTopColor must be a 6- or 8-digit hex color.',
      suggestion: 'Set "skyTopColor": "#0E141E".',
    });
  }
  if (env.skyBottomColor !== undefined && !isHexColor(env.skyBottomColor)) {
    issues.push({
      path: `${path}.skyBottomColor`,
      severity: 'error',
      message: 'environment.skyBottomColor must be a 6- or 8-digit hex color.',
      suggestion: 'Set "skyBottomColor": "#181B20".',
    });
  }
  if (env.fog !== undefined) {
    if (!isRecord(env.fog)) {
      issues.push({
        path: `${path}.fog`,
        severity: 'error',
        message: 'environment.fog must be an object.',
        suggestion: 'Set "fog": { "enabled": true, "color": "#181B20", "near": 400, "far": 1800 }.',
      });
    } else {
      if (typeof env.fog.enabled !== 'boolean') {
        issues.push({
          path: `${path}.fog.enabled`,
          severity: 'error',
          message: 'environment.fog.enabled must be a boolean.',
          suggestion: 'Set "enabled": true.',
        });
      }
      if (!isHexColor(env.fog.color)) {
        issues.push({
          path: `${path}.fog.color`,
          severity: 'error',
          message: 'environment.fog.color must be a hex color string.',
          suggestion: 'Set "color": "#181B20".',
        });
      }
      if (!isFiniteNum(env.fog.near) || !isFiniteNum(env.fog.far) || env.fog.far <= env.fog.near) {
        issues.push({
          path: `${path}.fog.far`,
          severity: 'error',
          message: 'environment.fog.far must be strictly greater than environment.fog.near.',
          suggestion: 'Set near < far, e.g. near: 400, far: 1800.',
        });
      }
    }
  }
  if (env.bloom !== undefined) {
    if (!isRecord(env.bloom)) {
      issues.push({
        path: `${path}.bloom`,
        severity: 'error',
        message: 'environment.bloom must be an object.',
        suggestion: 'Set "bloom": { "enabled": true, "threshold": 0.72, "intensity": 0.5 }.',
      });
    } else {
      if (typeof env.bloom.enabled !== 'boolean') {
        issues.push({
          path: `${path}.bloom.enabled`,
          severity: 'error',
          message: 'environment.bloom.enabled must be a boolean.',
          suggestion: 'Set "enabled": true.',
        });
      }
      if (!isFiniteNum(env.bloom.threshold) || env.bloom.threshold < 0 || env.bloom.threshold > 1) {
        issues.push({
          path: `${path}.bloom.threshold`,
          severity: 'error',
          message: 'environment.bloom.threshold must be between 0 and 1.',
          suggestion: 'Set "threshold": 0.72.',
        });
      }
      if (!isFiniteNum(env.bloom.intensity) || env.bloom.intensity < 0) {
        issues.push({
          path: `${path}.bloom.intensity`,
          severity: 'error',
          message: 'environment.bloom.intensity must be >= 0.',
          suggestion: 'Set "intensity": 0.45.',
        });
      }
    }
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNum(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isVec3(value: unknown): value is [number, number, number] {
  return (
    Array.isArray(value) &&
    value.length === 3 &&
    isFiniteNum(value[0]) &&
    isFiniteNum(value[1]) &&
    isFiniteNum(value[2])
  );
}

function validateEasing(
  easing: unknown,
  path: string,
  issues: ValidationIssue[]
): void {
  if (easing === undefined) return;
  if (typeof easing === 'string') {
    if (!VALID_EASINGS.has(easing)) {
      issues.push({
        path,
        severity: 'error',
        message: `Unknown easing preset "${easing}".`,
        suggestion: `Use one of: ${Array.from(VALID_EASINGS).join(', ')}, or provide a { "type": "cubic-bezier" | "spring" } object.`,
      });
    }
    return;
  }

  if (!isRecord(easing)) {
    issues.push({
      path,
      severity: 'error',
      message: 'Easing must be a preset string or an easing configuration object.',
      suggestion: 'Set easing to "power4.out" or { "type": "cubic-bezier", "points": [0.16, 1, 0.3, 1] }.',
    });
    return;
  }

  if (easing.type === 'cubic-bezier') {
    const pts = easing.points;
    if (
      !Array.isArray(pts) ||
      pts.length !== 4 ||
      !pts.every((n) => isFiniteNum(n))
    ) {
      issues.push({
        path: `${path}.points`,
        severity: 'error',
        message: 'cubic-bezier requires exactly 4 finite numbers [x1, y1, x2, y2].',
        suggestion: 'Set "points": [0.16, 1, 0.3, 1].',
      });
    } else if (pts[0] < 0 || pts[0] > 1 || pts[2] < 0 || pts[2] > 1) {
      issues.push({
        path: `${path}.points`,
        severity: 'error',
        message: 'cubic-bezier x1 and x2 control points must stay within [0, 1].',
        suggestion: 'Clamp points[0] and points[2] between 0 and 1.',
      });
    }
    return;
  }

  if (easing.type === 'spring') {
    if (!isFiniteNum(easing.mass) || easing.mass <= 0) {
      issues.push({
        path: `${path}.mass`,
        severity: 'error',
        message: 'Spring mass must be a positive number.',
        suggestion: 'Set "mass": 1.',
      });
    }
    if (!isFiniteNum(easing.stiffness) || easing.stiffness <= 0) {
      issues.push({
        path: `${path}.stiffness`,
        severity: 'error',
        message: 'Spring stiffness must be a positive number.',
        suggestion: 'Set "stiffness": 180.',
      });
    }
    if (!isFiniteNum(easing.damping) || easing.damping <= 0) {
      issues.push({
        path: `${path}.damping`,
        severity: 'error',
        message: 'Spring damping must be a positive number.',
        suggestion: 'Set "damping": 20.',
      });
    }
    return;
  }

  issues.push({
    path: `${path}.type`,
    severity: 'error',
    message: `Unsupported easing object type "${String((easing as EasingSpec & { type?: string }).type)}".`,
    suggestion: 'Use "cubic-bezier" or "spring".',
  });
}

function validateKeyframes(
  keyframes: unknown,
  basePath: string,
  issues: ValidationIssue[]
): void {
  if (keyframes === undefined) return;
  if (!Array.isArray(keyframes)) {
    issues.push({
      path: basePath,
      severity: 'error',
      message: 'Keyframes must be an array.',
      suggestion: 'Provide an array of { timeSec, easing, properties } objects.',
    });
    return;
  }

  let prevTime = -Infinity;
  keyframes.forEach((kf, idx) => {
    const kfPath = `${basePath}[${idx}]`;
    if (!isRecord(kf)) {
      issues.push({
        path: kfPath,
        severity: 'error',
        message: 'Keyframe entry must be an object.',
        suggestion: 'Use { "timeSec": 0, "properties": { "opacity": 1 } }.',
      });
      return;
    }

    if (!isFiniteNum(kf.timeSec) || kf.timeSec < 0) {
      issues.push({
        path: `${kfPath}.timeSec`,
        severity: 'error',
        message: 'Keyframe timeSec must be a number >= 0.',
        suggestion: 'Set a non-negative time in seconds, e.g. 1.5.',
      });
    } else {
      if (kf.timeSec < prevTime) {
        issues.push({
          path: `${kfPath}.timeSec`,
          severity: 'warning',
          message: `Keyframe timeSec (${kf.timeSec}) is earlier than previous keyframe (${prevTime}).`,
          suggestion: 'Sort keyframes in ascending chronological order for predictable interpolation.',
        });
      }
      prevTime = kf.timeSec;
    }

    validateEasing(kf.easing, `${kfPath}.easing`, issues);

    if (!isRecord(kf.properties)) {
      issues.push({
        path: `${kfPath}.properties`,
        severity: 'error',
        message: 'Keyframe must define a "properties" object.',
        suggestion: 'Add "properties": { "position": [0, 0, 0] }.',
      });
    } else {
      const p = kf.properties;
      if (p.position !== undefined && !isVec3(p.position)) {
        issues.push({
          path: `${kfPath}.properties.position`,
          severity: 'error',
          message: 'Keyframe position must be a [x, y, z] tuple.',
          suggestion: 'Provide 3 numbers, e.g. [0, 20, -100].',
        });
      }
      if (p.rotation !== undefined && !isVec3(p.rotation)) {
        issues.push({
          path: `${kfPath}.properties.rotation`,
          severity: 'error',
          message: 'Keyframe rotation must be a [rx, ry, rz] tuple in degrees.',
          suggestion: 'Provide 3 numbers, e.g. [0, 180, 0].',
        });
      }
      if (p.scale !== undefined && !isVec3(p.scale)) {
        issues.push({
          path: `${kfPath}.properties.scale`,
          severity: 'error',
          message: 'Keyframe scale must be a [sx, sy, sz] tuple.',
          suggestion: 'Provide 3 numbers, e.g. [1, 1, 1].',
        });
      }
      if (p.opacity !== undefined && (!isFiniteNum(p.opacity) || p.opacity < 0 || p.opacity > 1)) {
        issues.push({
          path: `${kfPath}.properties.opacity`,
          severity: 'error',
          message: 'Keyframe opacity must be between 0 and 1.',
          suggestion: 'Clamp opacity to [0, 1].',
        });
      }
    }
  });
}

function validateCamera(
  cam: unknown,
  path: string,
  issues: ValidationIssue[]
): void {
  if (!isRecord(cam)) {
    issues.push({
      path,
      severity: 'error',
      message: 'Camera configuration must be an object.',
      suggestion: 'Define { "position": [0, 0, 800], "target": [0, 0, 0], "fov": 45 }.',
    });
    return;
  }

  if (!isVec3(cam.position)) {
    issues.push({
      path: `${path}.position`,
      severity: 'error',
      message: 'Camera position must be a [x, y, z] 3-number array.',
      suggestion: 'Example: [0, 0, 800].',
    });
  }
  if (!isVec3(cam.target)) {
    issues.push({
      path: `${path}.target`,
      severity: 'error',
      message: 'Camera target must be a [x, y, z] 3-number array.',
      suggestion: 'Example: [0, 0, 0].',
    });
  }
  if (!isFiniteNum(cam.fov) || cam.fov < 5 || cam.fov > 140) {
    issues.push({
      path: `${path}.fov`,
      severity: 'error',
      message: 'Camera FOV must be between 5 and 140 degrees.',
      suggestion: 'Set "fov": 45 for natural cinema framing.',
    });
  }
  if (cam.rigMode !== undefined && !VALID_RIG_MODES.has(String(cam.rigMode))) {
    issues.push({
      path: `${path}.rigMode`,
      severity: 'error',
      message: `Unsupported camera.rigMode "${String(cam.rigMode)}".`,
      suggestion: 'Set rigMode to "free", "orbit", "followLayer", or "dollyZoom".',
    });
  }
  if (cam.rigMode === 'followLayer' && (typeof cam.followLayerId !== 'string' || !cam.followLayerId.trim())) {
    issues.push({
      path: `${path}.followLayerId`,
      severity: 'error',
      message: 'camera.followLayerId is required when rigMode is "followLayer".',
      suggestion: 'Specify the target layer id, e.g. "followLayerId": "hero-cube".',
    });
  }
  validateKeyframes(cam.keyframes, `${path}.keyframes`, issues);
}

export function validateKinetaProject(input: unknown): ValidationResult {
  const issues: ValidationIssue[] = [];

  if (!isRecord(input)) {
    return {
      valid: false,
      issues: [
        {
          path: '$',
          severity: 'error',
          message: 'Root KINETA scene document must be a JSON object.',
          suggestion: 'Ensure the file starts with { "version": "1.0", ... }.',
        },
      ],
    };
  }

  if (input.version !== '1.0') {
    issues.push({
      path: 'version',
      severity: 'error',
      message: `Unsupported or missing schema version "${String(input.version)}".`,
      suggestion: 'Set "version": "1.0".',
    });
  }

  if (!isRecord(input.meta) || typeof input.meta.title !== 'string' || !input.meta.title.trim()) {
    issues.push({
      path: 'meta.title',
      severity: 'error',
      message: 'Project meta.title is required and must be a non-empty string.',
      suggestion: 'Add "meta": { "title": "My Motion Scene" }.',
    });
  }

  if (!isRecord(input.canvas)) {
    issues.push({
      path: 'canvas',
      severity: 'error',
      message: 'Project canvas configuration is required.',
      suggestion: 'Add "canvas": { "width": 1920, "height": 1080, "fps": 60, "durationSeconds": 10, "backgroundColor": "#121214" }.',
    });
  } else {
    const c = input.canvas;
    if (!isFiniteNum(c.width) || c.width < 64 || c.width > 7680) {
      issues.push({
        path: 'canvas.width',
        severity: 'error',
        message: 'canvas.width must be between 64 and 7680 pixels.',
        suggestion: 'Use 1920 (16:9) or 1080 (9:16 / 1:1).',
      });
    }
    if (!isFiniteNum(c.height) || c.height < 64 || c.height > 4320) {
      issues.push({
        path: 'canvas.height',
        severity: 'error',
        message: 'canvas.height must be between 64 and 4320 pixels.',
        suggestion: 'Use 1080 (16:9) or 1920 (9:16).',
      });
    }
    if (!isFiniteNum(c.fps) || c.fps < 1 || c.fps > 240) {
      issues.push({
        path: 'canvas.fps',
        severity: 'error',
        message: 'canvas.fps must be between 1 and 240.',
        suggestion: 'Use 30 or 60.',
      });
    }
    if (!isFiniteNum(c.durationSeconds) || c.durationSeconds <= 0) {
      issues.push({
        path: 'canvas.durationSeconds',
        severity: 'error',
        message: 'canvas.durationSeconds must be greater than 0.',
        suggestion: 'Set durationSeconds to a positive duration such as 10.',
      });
    }
    if (typeof c.backgroundColor !== 'string' || !/^#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.test(c.backgroundColor)) {
      issues.push({
        path: 'canvas.backgroundColor',
        severity: 'error',
        message: 'canvas.backgroundColor must be a 6- or 8-digit hex color string.',
        suggestion: 'Set "backgroundColor": "#121214".',
      });
    }
  }

  validateEnvironment(input.environment, 'environment', issues);
  validateCamera(input.camera, 'camera', issues);

  if (input.physics !== undefined) {
    if (!isRecord(input.physics)) {
      issues.push({
        path: 'physics',
        severity: 'error',
        message: 'Project physics configuration must be an object.',
        suggestion: 'Set "physics": { "enabled": true, "gravity": [0, -980, 0] }.',
      });
    } else {
      if (typeof input.physics.enabled !== 'boolean') {
        issues.push({
          path: 'physics.enabled',
          severity: 'error',
          message: 'physics.enabled must be a boolean.',
          suggestion: 'Set "enabled": true.',
        });
      }
      if (!isVec3(input.physics.gravity)) {
        issues.push({
          path: 'physics.gravity',
          severity: 'error',
          message: 'physics.gravity must be a [gx, gy, gz] 3-number tuple.',
          suggestion: 'Set "gravity": [0, -980, 0].',
        });
      }
      if (Array.isArray(input.physics.joints)) {
        input.physics.joints.forEach((joint, jIdx) => {
          const jPath = `physics.joints[${jIdx}]`;
          if (!isRecord(joint) || !VALID_JOINT_TYPES.has(String(joint.type))) {
            issues.push({
              path: `${jPath}.type`,
              severity: 'error',
              message: `Unsupported physics joint type "${isRecord(joint) ? String(joint.type) : String(joint)}".`,
              suggestion: 'Use "spring", "hinge", "pendulum", "gear", or "piston".',
            });
          } else if (typeof joint.bodyA !== 'string' || !joint.bodyA.trim()) {
            issues.push({
              path: `${jPath}.bodyA`,
              severity: 'error',
              message: 'Physics joint requires a valid bodyA layer id.',
              suggestion: 'Set "bodyA" to an existing layer id with a physics rigid body.',
            });
          }
        });
      }
    }
  }

  for (const field of ['audioTracks', 'audio'] as const) {
    const tracks = input[field];
    if (tracks !== undefined) {
      if (!Array.isArray(tracks)) {
        issues.push({
          path: field,
          severity: 'error',
          message: `${field} must be an array of audio track objects.`,
          suggestion: `Set "${field}": [{ "id": "bgm", "src": "assets/audio/track.wav", "startSec": 0 }].`,
        });
      } else {
        tracks.forEach((track, tIdx) => {
          const tPath = `${field}[${tIdx}]`;
          if (!isRecord(track) || typeof track.id !== 'string' || !track.id.trim()) {
            issues.push({
              path: `${tPath}.id`,
              severity: 'error',
              message: 'Audio track requires a non-empty id.',
              suggestion: 'Set "id": "pulse-beat".',
            });
          } else {
            if (track.src !== undefined && (typeof track.src !== 'string' || !track.src.trim())) {
              issues.push({
                path: `${tPath}.src`,
                severity: 'error',
                message: 'Audio track src must be a non-empty string when provided.',
                suggestion: 'Set "src": "assets/audio/pulse-120bpm.wav" or omit src for marker-only tracks.',
              });
            }
            if (!isFiniteNum(track.startSec) || track.startSec < 0) {
              issues.push({
                path: `${tPath}.startSec`,
                severity: 'error',
                message: 'Audio track startSec must be >= 0.',
                suggestion: 'Set "startSec": 0.',
              });
            }
            if (track.bpm !== undefined && (!isFiniteNum(track.bpm) || track.bpm <= 0)) {
              issues.push({
                path: `${tPath}.bpm`,
                severity: 'error',
                message: 'Audio track bpm must be > 0.',
                suggestion: 'Set "bpm": 120.',
              });
            }
          }
        });
      }
    }
  }

  if (input.wordTimeline !== undefined) {
    if (!Array.isArray(input.wordTimeline)) {
      issues.push({
        path: 'wordTimeline',
        severity: 'error',
        message: 'wordTimeline must be an array of word timing items.',
        suggestion: 'Set "wordTimeline": [{ "word": "KINETA", "startSec": 0.2, "endSec": 1.0 }].',
      });
    } else {
      input.wordTimeline.forEach((item, wIdx) => {
        const wPath = `wordTimeline[${wIdx}]`;
        if (!isRecord(item) || typeof item.word !== 'string' || !item.word.trim()) {
          issues.push({
            path: `${wPath}.word`,
            severity: 'error',
            message: 'Word timeline entry requires a non-empty word string.',
            suggestion: 'Set "word": "KINETA".',
          });
        } else if (!isFiniteNum(item.startSec) || !isFiniteNum(item.endSec) || item.endSec <= item.startSec) {
          issues.push({
            path: `${wPath}.endSec`,
            severity: 'error',
            message: 'Word timeline endSec must be strictly greater than startSec.',
            suggestion: 'Ensure startSec >= 0 and endSec > startSec.',
          });
        }
      });
    }
  }

  if (input.captions !== undefined) {
    if (!isRecord(input.captions) || !VALID_CAPTION_STYLES.has(String(input.captions.style))) {
      issues.push({
        path: 'captions.style',
        severity: 'error',
        message: 'captions.style must be "word-pop-stroke", "subtitle-rail", or "editorial-box".',
        suggestion: 'Set "captions": { "style": "word-pop-stroke" }.',
      });
    }
  }

  if (!Array.isArray(input.lights) || input.lights.length === 0) {
    issues.push({
      path: 'lights',
      severity: 'error',
      message: 'At least one light rig entry is required.',
      suggestion: 'Add an ambient or directional light in "lights": [{ "id": "key", "type": "directional", "color": "#FFFFFF", "intensity": 1.2, "position": [300, 400, 500] }].',
    });
  } else {
    input.lights.forEach((light, idx) => {
      const lPath = `lights[${idx}]`;
      if (!isRecord(light)) {
        issues.push({
          path: lPath,
          severity: 'error',
          message: 'Light entry must be an object.',
          suggestion: 'Provide { id, type, color, intensity }.',
        });
        return;
      }
      if (!['ambient', 'directional', 'point'].includes(String(light.type))) {
        issues.push({
          path: `${lPath}.type`,
          severity: 'error',
          message: `Invalid light type "${String(light.type)}".`,
          suggestion: 'Use "ambient", "directional", or "point".',
        });
      }
      if (!isFiniteNum(light.intensity) || light.intensity < 0) {
        issues.push({
          path: `${lPath}.intensity`,
          severity: 'error',
          message: 'Light intensity must be >= 0.',
          suggestion: 'Set intensity between 0.2 and 2.5.',
        });
      }
    });
  }

  if (!Array.isArray(input.scenes) || input.scenes.length === 0) {
    issues.push({
      path: 'scenes',
      severity: 'error',
      message: 'Project must contain at least one scene.',
      suggestion: 'Add a scene object in "scenes": [{ "id": "main", "name": "Main", "startSec": 0, "endSec": 10, "layers": [] }].',
    });
  } else {
    input.scenes.forEach((scene, sIdx) => {
      const sPath = `scenes[${sIdx}]`;
      if (!isRecord(scene)) {
        issues.push({
          path: sPath,
          severity: 'error',
          message: 'Scene entry must be an object.',
          suggestion: 'Define { id, name, startSec, endSec, layers }.',
        });
        return;
      }
      if (typeof scene.id !== 'string' || !scene.id.trim()) {
        issues.push({
          path: `${sPath}.id`,
          severity: 'error',
          message: 'Scene id is required.',
          suggestion: 'Set "id": "scene-main".',
        });
      }
      if (!isFiniteNum(scene.startSec) || !isFiniteNum(scene.endSec) || scene.endSec <= scene.startSec) {
        issues.push({
          path: `${sPath}.endSec`,
          severity: 'error',
          message: 'Scene endSec must be strictly greater than startSec.',
          suggestion: 'Ensure startSec >= 0 and endSec > startSec.',
        });
      }
      validateEnvironment(scene.environment, `${sPath}.environment`, issues);
      if (scene.camera !== undefined) {
        validateCamera(scene.camera, `${sPath}.camera`, issues);
      }
      if (!Array.isArray(scene.layers)) {
        issues.push({
          path: `${sPath}.layers`,
          severity: 'error',
          message: 'Scene layers must be an array.',
          suggestion: 'Add "layers": [...].',
        });
        return;
      }

      const seenIds = new Set<string>();
      const parentById = new Map<string, { parentId: string; path: string }>();
      scene.layers.forEach((layer, lIdx) => {
        const lPath = `${sPath}.layers[${lIdx}]`;
        if (!isRecord(layer)) {
          issues.push({
            path: lPath,
            severity: 'error',
            message: 'Layer must be an object.',
            suggestion: 'Provide { id, name, kind, startSec, endSec, transform }.',
          });
          return;
        }

        if (typeof layer.id !== 'string' || !layer.id.trim()) {
          issues.push({
            path: `${lPath}.id`,
            severity: 'error',
            message: 'Layer id is required.',
            suggestion: `Set "id": "layer-${lIdx + 1}".`,
          });
        } else if (seenIds.has(layer.id)) {
          issues.push({
            path: `${lPath}.id`,
            severity: 'warning',
            message: `Duplicate layer id "${layer.id}" inside scene.`,
            suggestion: 'Use unique layer ids so deterministic delta caching can address each node.',
          });
        } else {
          seenIds.add(layer.id);
          if (layer.parentId !== undefined) {
            if (typeof layer.parentId !== 'string' || !layer.parentId.trim()) {
              issues.push({
                path: `${lPath}.parentId`,
                severity: 'error',
                message: 'Layer parentId must be a non-empty string when provided.',
                suggestion: 'Reference an existing layer id in the same scene.',
              });
            } else if (layer.parentId === layer.id) {
              issues.push({
                path: `${lPath}.parentId`,
                severity: 'error',
                message: `Layer "${layer.id}" cannot reference itself as parentId.`,
                suggestion: 'Remove self-reference or assign a distinct parent layer id.',
              });
            } else {
              parentById.set(layer.id, { parentId: layer.parentId, path: `${lPath}.parentId` });
            }
          }
        }

        if (!['2d', '2.5d', '2.7d', '3d', 'particles'].includes(String(layer.kind))) {
          issues.push({
            path: `${lPath}.kind`,
            severity: 'error',
            message: `Invalid layer kind "${String(layer.kind)}".`,
            suggestion: 'Set kind to "2d", "2.5d", "2.7d", "3d", or "particles".',
          });
        }

        if (!isFiniteNum(layer.startSec) || !isFiniteNum(layer.endSec) || layer.endSec <= layer.startSec) {
          issues.push({
            path: `${lPath}.endSec`,
            severity: 'error',
            message: 'Layer endSec must be strictly greater than startSec.',
            suggestion: 'Adjust layer startSec and endSec so endSec > startSec.',
          });
        }

        if (!isRecord(layer.transform) || !isVec3(layer.transform.position) || !isVec3(layer.transform.rotation) || !isVec3(layer.transform.scale)) {
          issues.push({
            path: `${lPath}.transform`,
            severity: 'error',
            message: 'Layer transform must include 3D position, rotation, and scale tuples.',
            suggestion: 'Set "transform": { "position": [0,0,0], "rotation": [0,0,0], "scale": [1,1,1] }.',
          });
        }

        if (layer.physics !== undefined) {
          if (!isRecord(layer.physics) || !['dynamic', 'static', 'kinematic'].includes(String(layer.physics.bodyType))) {
            issues.push({
              path: `${lPath}.physics.bodyType`,
              severity: 'error',
              message: 'Layer physics.bodyType must be "dynamic", "static", or "kinematic".',
              suggestion: 'Set "physics": { "bodyType": "dynamic", "mass": 1 }.',
            });
          } else if (!isFiniteNum(layer.physics.mass) || layer.physics.mass <= 0) {
            issues.push({
              path: `${lPath}.physics.mass`,
              severity: 'error',
              message: 'Layer physics.mass must be a positive number.',
              suggestion: 'Set "mass": 1.0.',
            });
          }
        }

        if (
          layer.kind === '2d' &&
          !isRecord(layer.text) &&
          !isRecord(layer.vector) &&
          !isRecord(layer.chart) &&
          !isRecord(layer.codeBlock)
        ) {
          issues.push({
            path: lPath,
            severity: 'error',
            message: '2D layer must define "text", "vector", "chart", or "codeBlock".',
            suggestion: 'Add "text": { "content": "Hello", "fontSize": 64, "color": "#F5F5F0" } or a chart/codeBlock.',
          });
        }

        if (layer.kind === '2.5d') {
          if (!isFiniteNum(layer.width) || !isFiniteNum(layer.height)) {
            issues.push({
              path: `${lPath}.width`,
              severity: 'error',
              message: '2.5D plane layer requires numeric width and height.',
              suggestion: 'Add "width": 440, "height": 260.',
            });
          }
        }

        if (layer.kind === '2.7d') {
          if (!['full', 'cylindrical-y', 'none'].includes(String(layer.billboard))) {
            issues.push({
              path: `${lPath}.billboard`,
              severity: 'error',
              message: `2.7D layer requires billboard set to "full", "cylindrical-y", or "none".`,
              suggestion: 'Set "billboard": "cylindrical-y".',
            });
          }
          if (isRecord(layer.rig)) {
            if (layer.rig.type !== 'stickman') {
              issues.push({
                path: `${lPath}.rig.type`,
                severity: 'error',
                message: `Unsupported 2.7D rig type "${String(layer.rig.type)}".`,
                suggestion: 'Set "rig": { "type": "stickman", "pose": "wave", "expression": "happy" }.',
              });
            }
            if (!VALID_POSES.has(String(layer.rig.pose))) {
              issues.push({
                path: `${lPath}.rig.pose`,
                severity: 'error',
                message: `Invalid stickman pose "${String(layer.rig.pose)}".`,
                suggestion: `Use one of: ${Array.from(VALID_POSES).join(', ')}.`,
              });
            }
            if (!VALID_EXPRESSIONS.has(String(layer.rig.expression))) {
              issues.push({
                path: `${lPath}.rig.expression`,
                severity: 'error',
                message: `Invalid stickman expression "${String(layer.rig.expression)}".`,
                suggestion: `Use one of: ${Array.from(VALID_EXPRESSIONS).join(', ')}.`,
              });
            }
          } else if (!isRecord(layer.sprite)) {
            issues.push({
              path: lPath,
              severity: 'error',
              message: '2.7D layer must define either a "rig" or a "sprite" configuration.',
              suggestion: 'Add "rig": { "type": "stickman", "pose": "wave", "expression": "happy" }.',
            });
          }
        }

        if (layer.kind === '3d') {
          const mt = String(layer.meshType);
          if (!VALID_MESH_TYPES.has(mt)) {
            issues.push({
              path: `${lPath}.meshType`,
              severity: 'error',
              message: `Unsupported 3D meshType "${mt}".`,
              suggestion: `Use one of: ${Array.from(VALID_MESH_TYPES).join(', ')}.`,
            });
          } else if (mt === 'customMesh') {
            if (!Array.isArray(layer.vertices) || layer.vertices.length < 3) {
              issues.push({
                path: `${lPath}.vertices`,
                severity: 'error',
                message: 'customMesh requires a "vertices" array of at least 3 [x, y, z] positions.',
                suggestion: 'Provide "vertices": [[0, 60, 0], [-40, 0, 40], ...].',
              });
            } else {
              const badIdx = layer.vertices.findIndex((v) => !isVec3(v));
              if (badIdx >= 0) {
                issues.push({
                  path: `${lPath}.vertices[${badIdx}]`,
                  severity: 'error',
                  message: 'Every customMesh vertex must be a finite [x, y, z] tuple.',
                  suggestion: 'Ensure each vertex has 3 finite numbers.',
                });
              }
            }
            if (!Array.isArray(layer.indices) || layer.indices.length < 3 || layer.indices.length % 3 !== 0) {
              issues.push({
                path: `${lPath}.indices`,
                severity: 'error',
                message: 'customMesh requires a triangle "indices" array whose length is a positive multiple of 3.',
                suggestion: 'Provide triangle index triplets referencing vertices.',
              });
            } else if (Array.isArray(layer.vertices)) {
              const vertCount = layer.vertices.length;
              const badTri = layer.indices.findIndex(
                (vi) => typeof vi !== 'number' || !Number.isInteger(vi) || vi < 0 || vi >= vertCount
              );
              if (badTri >= 0) {
                issues.push({
                  path: `${lPath}.indices[${badTri}]`,
                  severity: 'error',
                  message: `customMesh index at position ${badTri} is out of bounds for ${vertCount} vertices.`,
                  suggestion: 'Ensure all indices are integers in [0, vertices.length - 1].',
                });
              }
            }
          } else if (mt === 'gltf') {
            const hasEmbedded =
              Array.isArray(layer.vertices) &&
              layer.vertices.length >= 3 &&
              Array.isArray(layer.indices) &&
              layer.indices.length >= 3;
            if (!hasEmbedded && (typeof layer.gltfUrl !== 'string' || !layer.gltfUrl.trim())) {
              issues.push({
                path: `${lPath}.meshType`,
                severity: 'error',
                message: 'meshType "gltf" requires either a valid gltfUrl or embedded custom vertices/indices.',
                suggestion: 'Provide "vertices" and "indices" with meshType "customMesh", or set "gltfUrl".',
              });
            } else if (!hasEmbedded) {
              issues.push({
                path: `${lPath}.gltfUrl`,
                severity: 'warning',
                message: `External glTF "${String(layer.gltfUrl)}" has no embedded vertices/indices; headless/CPU fallback cannot fetch external meshes offline.`,
                suggestion: 'Embed geometry using meshType "customMesh" with vertices/indices for 100% offline determinism.',
              });
            }
          }

          if (!isRecord(layer.material)) {
            issues.push({
              path: `${lPath}.material`,
              severity: 'error',
              message: '3D layer requires a material definition.',
              suggestion: 'Add "material": { "color": "#E2E4E9", "metalness": 0.85, "roughness": 0.2 }.',
            });
          }
        }

        if (layer.kind === 'particles') {
          if (!VALID_PARTICLE_PRESETS.has(String(layer.preset))) {
            issues.push({
              path: `${lPath}.preset`,
              severity: 'error',
              message: `Unsupported particle preset "${String(layer.preset)}".`,
              suggestion: `Use one of: ${Array.from(VALID_PARTICLE_PRESETS).join(', ')}.`,
            });
          }
          if (!isVec3(layer.emitterPosition)) {
            issues.push({
              path: `${lPath}.emitterPosition`,
              severity: 'error',
              message: 'Particle layer requires emitterPosition [x, y, z].',
              suggestion: 'Set "emitterPosition": [0, -80, 0].',
            });
          }
          if (!isFiniteNum(layer.emitRate) || layer.emitRate <= 0) {
            issues.push({
              path: `${lPath}.emitRate`,
              severity: 'error',
              message: 'Particle emitRate must be > 0.',
              suggestion: 'Set "emitRate": 45.',
            });
          }
          if (!isFiniteNum(layer.maxParticles) || layer.maxParticles < 1) {
            issues.push({
              path: `${lPath}.maxParticles`,
              severity: 'error',
              message: 'Particle maxParticles must be >= 1.',
              suggestion: 'Set "maxParticles": 160.',
            });
          }
          if (!isFiniteNum(layer.lifetimeSec) || layer.lifetimeSec <= 0) {
            issues.push({
              path: `${lPath}.lifetimeSec`,
              severity: 'error',
              message: 'Particle lifetimeSec must be > 0.',
              suggestion: 'Set "lifetimeSec": 1.6.',
            });
          }
        }

        validateKeyframes(layer.keyframes, `${lPath}.keyframes`, issues);
      });

      // Validate parentId existence & cycle-free DAG after all scene layers are indexed
      for (const [childId, info] of parentById.entries()) {
        if (!seenIds.has(info.parentId)) {
          issues.push({
            path: info.path,
            severity: 'error',
            message: `Unknown parentId "${info.parentId}" referenced by layer "${childId}".`,
            suggestion: 'Ensure parentId matches the id of another layer in the same scene.',
          });
          continue;
        }
        const visited = new Set<string>([childId]);
        let cursor: string | undefined = info.parentId;
        while (cursor) {
          if (visited.has(cursor)) {
            issues.push({
              path: info.path,
              severity: 'error',
              message: `Circular parentId hierarchy detected involving layer "${cursor}".`,
              suggestion: 'Break the parentId cycle so the scene transform hierarchy forms a DAG.',
            });
            break;
          }
          visited.add(cursor);
          cursor = parentById.get(cursor)?.parentId;
        }
      }
    });
  }

  return {
    valid: issues.every((i) => i.severity !== 'error'),
    issues,
  };
}
