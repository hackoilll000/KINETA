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
const VALID_VOLUME_PRESETS = new Set(['steam', 'smoke', 'fire', 'clouds', 'magic-aura']);
const VALID_RIG_MODES = new Set(['free', 'orbit', 'followLayer', 'dollyZoom']);
const VALID_JOINT_TYPES = new Set(['spring', 'hinge', 'pendulum', 'gear', 'piston']);
const VALID_CAPTION_STYLES = new Set(['word-pop-stroke', 'subtitle-rail', 'editorial-box']);
const VALID_LIGHT_TYPES = new Set(['ambient', 'directional', 'point', 'spot', 'hemisphere']);
const VALID_SHADING_MODELS = new Set(['pbr', 'cel', 'unlit', 'glass', 'water']);
const VALID_PROCEDURAL_TEXTURES = new Set([
  'perlin',
  'worley',
  'wood',
  'marble',
  'brick',
  'waterRipple',
  'grid',
  'parchment',
  'concrete',
  'fabric',
  'brushedMetal',
  'grass',
]);
const VALID_CHARACTER_STYLES = new Set(['2.7d-toon', '3d-stylized', 'stickman-3d']);
const VALID_CHARACTER_EXPRESSIONS = new Set([
  'neutral',
  'happy',
  'excited',
  'thinking',
  'surprised',
  'sad',
  'serious',
  'worried',
  'shock',
]);
const VALID_CHARACTER_POSES = new Set([
  'idle',
  'stand',
  'walk',
  'wave',
  'point',
  'celebrate',
  'shrug',
  'typing',
  'shock',
  'drill',
]);
const VALID_TRANSITION_TYPES = new Set([
  'cut',
  'crossDissolve',
  'whipPan',
  'zoomThrough',
  'lumaWipe',
  'flashCut',
  'glitchCut',
]);
const VALID_AUDIO_MASTER_PRESETS = new Set([
  'none',
  'shorts-punchy',
  'podcast-clean',
  'cinema-warm',
]);
const VALID_MASK_MODES = new Set(['alpha', 'alphaInverted', 'luma']);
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
  'cloth',
  'instanced',
  'customMesh',
  'gltf',
]);

function isHexColor(value: unknown): boolean {
  return typeof value === 'string' && /^#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.test(value);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNum(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isVec2(value: unknown): value is [number, number] {
  return (
    Array.isArray(value) &&
    value.length === 2 &&
    isFiniteNum(value[0]) &&
    isFiniteNum(value[1])
  );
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
  if (env.sunDirection !== undefined && !isVec3(env.sunDirection)) {
    issues.push({
      path: `${path}.sunDirection`,
      severity: 'error',
      message: 'environment.sunDirection must be a [x, y, z] direction tuple.',
      suggestion: 'Set "sunDirection": [0.4, 0.7, 0.5].',
    });
  }
  if (env.sunColor !== undefined && !isHexColor(env.sunColor)) {
    issues.push({
      path: `${path}.sunColor`,
      severity: 'error',
      message: 'environment.sunColor must be a 6- or 8-digit hex color.',
      suggestion: 'Set "sunColor": "#FFF3D6".',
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
  if (env.godRays !== undefined) {
    if (!isRecord(env.godRays)) {
      issues.push({
        path: `${path}.godRays`,
        severity: 'error',
        message: 'environment.godRays must be an object.',
        suggestion: 'Set "godRays": { "enabled": true, "intensity": 0.65, "decay": 0.94, "density": 0.85 }.',
      });
    } else {
      if (typeof env.godRays.enabled !== 'boolean') {
        issues.push({
          path: `${path}.godRays.enabled`,
          severity: 'error',
          message: 'environment.godRays.enabled must be a boolean.',
          suggestion: 'Set "enabled": true.',
        });
      }
      if (!isFiniteNum(env.godRays.intensity) || env.godRays.intensity < 0) {
        issues.push({
          path: `${path}.godRays.intensity`,
          severity: 'error',
          message: 'environment.godRays.intensity must be >= 0.',
          suggestion: 'Set "intensity": 0.65.',
        });
      }
      if (!isFiniteNum(env.godRays.decay) || env.godRays.decay <= 0 || env.godRays.decay >= 1) {
        issues.push({
          path: `${path}.godRays.decay`,
          severity: 'error',
          message: 'environment.godRays.decay must be in (0, 1).',
          suggestion: 'Set "decay": 0.94.',
        });
      }
      if (!isFiniteNum(env.godRays.density) || env.godRays.density <= 0) {
        issues.push({
          path: `${path}.godRays.density`,
          severity: 'error',
          message: 'environment.godRays.density must be > 0.',
          suggestion: 'Set "density": 0.85.',
        });
      }
    }
  }
  if (env.reflections !== undefined) {
    if (!isRecord(env.reflections)) {
      issues.push({
        path: `${path}.reflections`,
        severity: 'error',
        message: 'environment.reflections must be an object.',
        suggestion: 'Set "reflections": { "enabled": true, "planeY": -110, "intensity": 0.45 }.',
      });
    } else {
      if (typeof env.reflections.enabled !== 'boolean') {
        issues.push({
          path: `${path}.reflections.enabled`,
          severity: 'error',
          message: 'environment.reflections.enabled must be a boolean.',
          suggestion: 'Set "enabled": true.',
        });
      }
      if (!isFiniteNum(env.reflections.intensity) || env.reflections.intensity < 0 || env.reflections.intensity > 1) {
        issues.push({
          path: `${path}.reflections.intensity`,
          severity: 'error',
          message: 'environment.reflections.intensity must be between 0 and 1.',
          suggestion: 'Set "intensity": 0.45.',
        });
      }
    }
  }
  if (env.ssao !== undefined) {
    if (!isRecord(env.ssao)) {
      issues.push({
        path: `${path}.ssao`,
        severity: 'error',
        message: 'environment.ssao must be an object.',
        suggestion: 'Set "ssao": { "enabled": true, "radius": 28, "intensity": 0.45 }.',
      });
    } else {
      if (typeof env.ssao.enabled !== 'boolean') {
        issues.push({
          path: `${path}.ssao.enabled`,
          severity: 'error',
          message: 'environment.ssao.enabled must be a boolean.',
          suggestion: 'Set "enabled": true.',
        });
      }
      if (env.ssao.radius !== undefined && (!isFiniteNum(env.ssao.radius) || env.ssao.radius <= 0)) {
        issues.push({
          path: `${path}.ssao.radius`,
          severity: 'error',
          message: 'environment.ssao.radius must be > 0.',
          suggestion: 'Set "radius": 28.',
        });
      }
      if (
        env.ssao.intensity !== undefined &&
        (!isFiniteNum(env.ssao.intensity) || env.ssao.intensity < 0 || env.ssao.intensity > 3)
      ) {
        issues.push({
          path: `${path}.ssao.intensity`,
          severity: 'error',
          message: 'environment.ssao.intensity must be between 0 and 3.',
          suggestion: 'Set "intensity": 0.45.',
        });
      }
    }
  }
  if (env.postProcess !== undefined) {
    if (!isRecord(env.postProcess)) {
      issues.push({
        path: `${path}.postProcess`,
        severity: 'error',
        message: 'environment.postProcess must be an object.',
        suggestion: 'Set "postProcess": { "toneMapping": "aces", "exposure": 1.1 }.',
      });
    } else {
      const pp = env.postProcess;
      if (
        pp.toneMapping !== undefined &&
        !['none', 'aces', 'reinhard'].includes(String(pp.toneMapping))
      ) {
        issues.push({
          path: `${path}.postProcess.toneMapping`,
          severity: 'error',
          message: `Invalid toneMapping "${String(pp.toneMapping)}".`,
          suggestion: 'Use "none", "aces", or "reinhard".',
        });
      }
      if (pp.colorGrade !== undefined && isRecord(pp.colorGrade)) {
        for (const k of ['shadowsRgb', 'midtonesRgb', 'highlightsRgb'] as const) {
          if (pp.colorGrade[k] !== undefined && !isVec3(pp.colorGrade[k])) {
            issues.push({
              path: `${path}.postProcess.colorGrade.${k}`,
              severity: 'error',
              message: `${k} must be a [r, g, b] 3-number multiplier tuple.`,
              suggestion: 'Set e.g. [1, 1, 1].',
            });
          }
        }
      }
    }
  }
}

function validateMaterial(mat: unknown, path: string, issues: ValidationIssue[]): void {
  if (!isRecord(mat)) {
    issues.push({
      path,
      severity: 'error',
      message: '3D layer requires a material definition.',
      suggestion: 'Add "material": { "color": "#E2E4E9", "metalness": 0.85, "roughness": 0.2 }.',
    });
    return;
  }
  if (mat.shadingModel !== undefined && !VALID_SHADING_MODELS.has(String(mat.shadingModel))) {
    issues.push({
      path: `${path}.shadingModel`,
      severity: 'error',
      message: `Unsupported shadingModel "${String(mat.shadingModel)}".`,
      suggestion: 'Use "pbr", "cel", "unlit", "glass", or "water".',
    });
  }
  if (mat.celBands !== undefined && (!isFiniteNum(mat.celBands) || mat.celBands < 2 || mat.celBands > 8)) {
    issues.push({
      path: `${path}.celBands`,
      severity: 'error',
      message: 'material.celBands must be between 2 and 8.',
      suggestion: 'Set "celBands": 3.',
    });
  }
  if (mat.ior !== undefined && (!isFiniteNum(mat.ior) || mat.ior < 1 || mat.ior > 3)) {
    issues.push({
      path: `${path}.ior`,
      severity: 'error',
      message: 'material.ior must be between 1.0 and 3.0.',
      suggestion: 'Set "ior": 1.45.',
    });
  }
  if (mat.albedoMap !== undefined && (typeof mat.albedoMap !== 'string' || !mat.albedoMap.trim())) {
    issues.push({
      path: `${path}.albedoMap`,
      severity: 'error',
      message: 'material.albedoMap must be a non-empty file path or data URI string.',
      suggestion: 'Set "albedoMap": "assets/textures/brick.png".',
    });
  }
  if (mat.proceduralTexture !== undefined) {
    const pt = mat.proceduralTexture;
    if (typeof pt === 'string') {
      if (!VALID_PROCEDURAL_TEXTURES.has(pt)) {
        issues.push({
          path: `${path}.proceduralTexture`,
          severity: 'error',
          message: `Unsupported proceduralTexture "${pt}".`,
          suggestion: `Use one of: ${Array.from(VALID_PROCEDURAL_TEXTURES).join(', ')}.`,
        });
      }
    } else if (!isRecord(pt)) {
      issues.push({
        path: `${path}.proceduralTexture`,
        severity: 'error',
        message: 'material.proceduralTexture must be a preset name string or configuration object.',
        suggestion: 'Set "proceduralTexture": "wood" or { "type": "perlin", "scale": 0.04, "colorA": "#2B303B", "colorB": "#6E7787", "seed": 11 }.',
      });
    } else {
      if (!VALID_PROCEDURAL_TEXTURES.has(String(pt.type))) {
        issues.push({
          path: `${path}.proceduralTexture.type`,
          severity: 'error',
          message: `Unsupported proceduralTexture.type "${String(pt.type)}".`,
          suggestion: `Use one of: ${Array.from(VALID_PROCEDURAL_TEXTURES).join(', ')}.`,
        });
      }
      if (pt.scale !== undefined && (!isFiniteNum(pt.scale) || pt.scale <= 0)) {
        issues.push({
          path: `${path}.proceduralTexture.scale`,
          severity: 'error',
          message: 'proceduralTexture.scale must be > 0.',
          suggestion: 'Set "scale": 0.05.',
        });
      }
      if (
        (pt.colorA !== undefined && !isHexColor(pt.colorA)) ||
        (pt.colorB !== undefined && !isHexColor(pt.colorB))
      ) {
        issues.push({
          path: `${path}.proceduralTexture.colorA`,
          severity: 'error',
          message: 'proceduralTexture.colorA and colorB must be hex color strings.',
          suggestion: 'Set "colorA": "#1E242D", "colorB": "#9AA4B5".',
        });
      }
    }
  }
}

function validateSkeleton(skel: unknown, path: string, issues: ValidationIssue[]): void {
  if (skel === undefined) return;
  if (!isRecord(skel) || !Array.isArray(skel.bones) || skel.bones.length === 0) {
    issues.push({
      path,
      severity: 'error',
      message: 'skeleton must define a non-empty bones array.',
      suggestion: 'Provide "skeleton": { "bones": [{ "id": "root", "position": [0, 0, 0], "length": 60 }] }.',
    });
    return;
  }
  const boneIds = new Set<string>();
  skel.bones.forEach((b, bIdx) => {
    const bPath = `${path}.bones[${bIdx}]`;
    if (!isRecord(b) || typeof b.id !== 'string' || !b.id.trim()) {
      issues.push({
        path: `${bPath}.id`,
        severity: 'error',
        message: 'Skeleton bone requires a non-empty id.',
        suggestion: 'Set "id": "upper-arm".',
      });
      return;
    }
    boneIds.add(b.id);
    if (!isVec3(b.position)) {
      issues.push({
        path: `${bPath}.position`,
        severity: 'error',
        message: 'Bone position must be a [x, y, z] tuple.',
        suggestion: 'Set "position": [0, 0, 0].',
      });
    }
    if (!isFiniteNum(b.length) || b.length <= 0) {
      issues.push({
        path: `${bPath}.length`,
        severity: 'error',
        message: 'Bone length must be > 0.',
        suggestion: 'Set "length": 45.',
      });
    }
  });
  skel.bones.forEach((b, bIdx) => {
    if (isRecord(b) && typeof b.parentId === 'string' && b.parentId.trim() && !boneIds.has(b.parentId)) {
      issues.push({
        path: `${path}.bones[${bIdx}].parentId`,
        severity: 'error',
        message: `Bone parentId "${b.parentId}" does not exist in skeleton.bones.`,
        suggestion: 'Reference an existing bone id inside the same skeleton.',
      });
    }
  });
  if (Array.isArray(skel.ikTargets)) {
    skel.ikTargets.forEach((ik, iIdx) => {
      const iPath = `${path}.ikTargets[${iIdx}]`;
      if (!isRecord(ik)) {
        issues.push({
          path: iPath,
          severity: 'error',
          message: 'IK target must be an object.',
          suggestion: 'Set { endBoneId, chainLength, targetPosition }.',
        });
        return;
      }
      if (typeof ik.endBoneId !== 'string' || !boneIds.has(ik.endBoneId)) {
        issues.push({
          path: `${iPath}.endBoneId`,
          severity: 'error',
          message: `IK endBoneId "${String(ik.endBoneId)}" does not match any bone in skeleton.bones.`,
          suggestion: 'Specify the distal bone id for the IK chain.',
        });
      }
      if (!isFiniteNum(ik.chainLength) || ik.chainLength < 2) {
        issues.push({
          path: `${iPath}.chainLength`,
          severity: 'error',
          message: 'IK chainLength must be >= 2.',
          suggestion: 'Set "chainLength": 2 for two-bone IK.',
        });
      }
      if (!isVec3(ik.targetPosition)) {
        issues.push({
          path: `${iPath}.targetPosition`,
          severity: 'error',
          message: 'IK targetPosition must be a [x, y, z] tuple.',
          suggestion: 'Set "targetPosition": [80, 40, 0].',
        });
      }
    });
  }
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
      if (p.trimStart !== undefined && (!isFiniteNum(p.trimStart) || p.trimStart < 0 || p.trimStart > 1)) {
        issues.push({
          path: `${kfPath}.properties.trimStart`,
          severity: 'error',
          message: 'Keyframe trimStart must be between 0 and 1.',
          suggestion: 'Clamp trimStart to [0, 1].',
        });
      }
      if (p.trimEnd !== undefined && (!isFiniteNum(p.trimEnd) || p.trimEnd < 0 || p.trimEnd > 1)) {
        issues.push({
          path: `${kfPath}.properties.trimEnd`,
          severity: 'error',
          message: 'Keyframe trimEnd must be between 0 and 1.',
          suggestion: 'Clamp trimEnd to [0, 1].',
        });
      }
      if (p.morphProgress !== undefined && (!isFiniteNum(p.morphProgress) || p.morphProgress < 0 || p.morphProgress > 1)) {
        issues.push({
          path: `${kfPath}.properties.morphProgress`,
          severity: 'error',
          message: 'Keyframe morphProgress must be between 0 and 1.',
          suggestion: 'Clamp morphProgress to [0, 1].',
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
            if (track.fadeInSec !== undefined && (!isFiniteNum(track.fadeInSec) || track.fadeInSec < 0)) {
              issues.push({
                path: `${tPath}.fadeInSec`,
                severity: 'error',
                message: 'Audio track fadeInSec must be >= 0.',
                suggestion: 'Set "fadeInSec": 0.5.',
              });
            }
            if (track.fadeOutSec !== undefined && (!isFiniteNum(track.fadeOutSec) || track.fadeOutSec < 0)) {
              issues.push({
                path: `${tPath}.fadeOutSec`,
                severity: 'error',
                message: 'Audio track fadeOutSec must be >= 0.',
                suggestion: 'Set "fadeOutSec": 0.8.',
              });
            }
            if (track.reverb !== undefined && (!isFiniteNum(track.reverb) || track.reverb < 0 || track.reverb > 1)) {
              issues.push({
                path: `${tPath}.reverb`,
                severity: 'error',
                message: 'Audio track reverb must be between 0 and 1.',
                suggestion: 'Set "reverb": 0.25.',
              });
            }
            if (track.masterPreset !== undefined && !VALID_AUDIO_MASTER_PRESETS.has(String(track.masterPreset))) {
              issues.push({
                path: `${tPath}.masterPreset`,
                severity: 'error',
                message: `Unsupported audio masterPreset "${String(track.masterPreset)}".`,
                suggestion: 'Use "none", "shorts-punchy", "podcast-clean", or "cinema-warm".',
              });
            }
          }
        });
      }
    }
  }

  if (input.audioMasterPreset !== undefined && !VALID_AUDIO_MASTER_PRESETS.has(String(input.audioMasterPreset))) {
    issues.push({
      path: 'audioMasterPreset',
      severity: 'error',
      message: `Unsupported project audioMasterPreset "${String(input.audioMasterPreset)}".`,
      suggestion: 'Use "none", "shorts-punchy", "podcast-clean", or "cinema-warm".',
    });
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
      if (!VALID_LIGHT_TYPES.has(String(light.type))) {
        issues.push({
          path: `${lPath}.type`,
          severity: 'error',
          message: `Invalid light type "${String(light.type)}".`,
          suggestion: 'Use "ambient", "directional", "point", "spot", or "hemisphere".',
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
      if (light.type === 'spot' && light.spotAngleDeg !== undefined && (!isFiniteNum(light.spotAngleDeg) || light.spotAngleDeg <= 0 || light.spotAngleDeg >= 180)) {
        issues.push({
          path: `${lPath}.spotAngleDeg`,
          severity: 'error',
          message: 'Spot light spotAngleDeg must be in (0, 180).',
          suggestion: 'Set "spotAngleDeg": 35.',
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
      if (scene.transitionOut !== undefined) {
        if (!isRecord(scene.transitionOut) || !VALID_TRANSITION_TYPES.has(String(scene.transitionOut.type))) {
          issues.push({
            path: `${sPath}.transitionOut.type`,
            severity: 'error',
            message: `Unsupported transitionOut.type "${isRecord(scene.transitionOut) ? String(scene.transitionOut.type) : String(scene.transitionOut)}".`,
            suggestion: 'Use "cut", "crossDissolve", "whipPan", "zoomThrough", "lumaWipe", "flashCut", or "glitchCut".',
          });
        } else {
          const dur = scene.transitionOut.durationSeconds ?? scene.transitionOut.durationSec;
          if (dur !== undefined && (!isFiniteNum(dur) || dur < 0)) {
            issues.push({
              path: `${sPath}.transitionOut.durationSeconds`,
              severity: 'error',
              message: 'transitionOut.durationSeconds must be >= 0.',
              suggestion: 'Set "durationSeconds": 0.35.',
            });
          }
        }
      }
      if (scene.timeRemap !== undefined) {
        if (!isRecord(scene.timeRemap)) {
          issues.push({
            path: `${sPath}.timeRemap`,
            severity: 'error',
            message: 'scene.timeRemap must be an object.',
            suggestion: 'Set "timeRemap": { "freezeFrames": [{ "timeSec": 2.0, "durationSec": 0.25 }] }.',
          });
        } else {
          if (Array.isArray(scene.timeRemap.freezeFrames)) {
            scene.timeRemap.freezeFrames.forEach((ff, ffIdx) => {
              if (!isRecord(ff) || !isFiniteNum(ff.timeSec) || ff.timeSec < 0 || !isFiniteNum(ff.durationSec) || ff.durationSec <= 0) {
                issues.push({
                  path: `${sPath}.timeRemap.freezeFrames[${ffIdx}]`,
                  severity: 'error',
                  message: 'Each freezeFrame requires timeSec >= 0 and durationSec > 0.',
                  suggestion: 'Set { "timeSec": 2.0, "durationSec": 0.25 }.',
                });
              }
            });
          }
          if (Array.isArray(scene.timeRemap.speedCurve)) {
            scene.timeRemap.speedCurve.forEach((pt, scIdx) => {
              if (!isRecord(pt) || !isFiniteNum(pt.timeSec) || pt.timeSec < 0 || !isFiniteNum(pt.speed) || pt.speed < 0) {
                issues.push({
                  path: `${sPath}.timeRemap.speedCurve[${scIdx}]`,
                  severity: 'error',
                  message: 'Each speedCurve point requires timeSec >= 0 and speed >= 0.',
                  suggestion: 'Set { "timeSec": 1.0, "speed": 0.5 }.',
                });
              }
            });
          }
        }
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
      const maskRefs: Array<{ layerId: string; targetLayerId: string; path: string }> = [];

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
          if (layer.mask !== undefined) {
            if (
              !isRecord(layer.mask) ||
              typeof layer.mask.targetLayerId !== 'string' ||
              !layer.mask.targetLayerId.trim() ||
              !VALID_MASK_MODES.has(String(layer.mask.mode))
            ) {
              issues.push({
                path: `${lPath}.mask`,
                severity: 'error',
                message: 'Layer mask requires valid targetLayerId and mode ("alpha", "alphaInverted", or "luma").',
                suggestion: 'Set "mask": { "targetLayerId": "mask-shape", "mode": "alpha" }.',
              });
            } else {
              maskRefs.push({
                layerId: layer.id,
                targetLayerId: layer.mask.targetLayerId,
                path: `${lPath}.mask.targetLayerId`,
              });
            }
          }
        }

        const resolvedKind = String(layer.kind ?? layer.type ?? '');
        if (!['2d', '2.5d', '2.7d', '3d', 'particles', 'volume', 'characterRig', 'video'].includes(resolvedKind)) {
          issues.push({
            path: `${lPath}.kind`,
            severity: 'error',
            message: `Invalid layer kind "${resolvedKind}".`,
            suggestion: 'Set kind to "2d", "2.5d", "2.7d", "3d", "particles", "volume", "characterRig", or "video".',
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
          resolvedKind === '2d' &&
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

        if (resolvedKind === '2.5d') {
          if (!isFiniteNum(layer.width) || !isFiniteNum(layer.height)) {
            issues.push({
              path: `${lPath}.width`,
              severity: 'error',
              message: '2.5D plane layer requires numeric width and height.',
              suggestion: 'Add "width": 440, "height": 260.',
            });
          }
        }

        if (resolvedKind === '2.7d') {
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
          } else if (layer.skeleton !== undefined) {
            validateSkeleton(layer.skeleton, `${lPath}.skeleton`, issues);
          } else if (!isRecord(layer.sprite)) {
            issues.push({
              path: lPath,
              severity: 'error',
              message: '2.7D layer must define a "rig", "skeleton", or "sprite" configuration.',
              suggestion: 'Add "rig": { "type": "stickman", "pose": "wave", "expression": "happy" }.',
            });
          }
        }

        if (resolvedKind === '3d') {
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
            if (Array.isArray(layer.uvs)) {
              const badUv = layer.uvs.findIndex((uv) => !isVec2(uv));
              if (badUv >= 0) {
                issues.push({
                  path: `${lPath}.uvs[${badUv}]`,
                  severity: 'error',
                  message: 'Every UV coordinate must be a finite [u, v] pair.',
                  suggestion: 'Provide 2 numbers per UV coordinate.',
                });
              }
            }
          } else if (mt === 'cloth') {
            if (!isRecord(layer.cloth)) {
              issues.push({
                path: `${lPath}.cloth`,
                severity: 'error',
                message: 'meshType "cloth" requires a "cloth" configuration object.',
                suggestion: 'Add "cloth": { "rows": 10, "cols": 12, "spacing": 14, "pinIndices": [0, 11], "stiffness": 0.9, "wind": [80, 0, 20], "turbulence": 35, "damping": 0.985, "seed": 7 }.',
              });
            } else {
              if (!isFiniteNum(layer.cloth.rows) || layer.cloth.rows < 2 || !isFiniteNum(layer.cloth.cols) || layer.cloth.cols < 2) {
                issues.push({
                  path: `${lPath}.cloth.rows`,
                  severity: 'error',
                  message: 'cloth.rows and cloth.cols must both be >= 2.',
                  suggestion: 'Set rows: 10, cols: 12.',
                });
              }
            }
          } else if (mt === 'instanced') {
            if (!isRecord(layer.instanced)) {
              issues.push({
                path: `${lPath}.instanced`,
                severity: 'error',
                message: 'meshType "instanced" requires an "instanced" scatter configuration object.',
                suggestion: 'Add "instanced": { "baseMesh": "cone", "count": 500, "areaSize": [900, 0, 900], "seed": 19 }.',
              });
            } else {
              if (!isFiniteNum(layer.instanced.count) || layer.instanced.count < 1 || layer.instanced.count > 50000) {
                issues.push({
                  path: `${lPath}.instanced.count`,
                  severity: 'error',
                  message: 'instanced.count must be between 1 and 50000.',
                  suggestion: 'Set "count": 500.',
                });
              }
              if (!isVec3(layer.instanced.areaSize)) {
                issues.push({
                  path: `${lPath}.instanced.areaSize`,
                  severity: 'error',
                  message: 'instanced.areaSize must be a [x, y, z] tuple.',
                  suggestion: 'Set "areaSize": [800, 0, 800].',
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
                message: 'meshType "gltf" requires either a valid gltfUrl (file path or data: URI) or embedded vertices/indices.',
                suggestion: 'Provide "gltfUrl" (e.g. ".glb" / "data:model/gltf-binary;base64,...") or embedded vertices/indices.',
              });
            }
          }

          if (layer.skeleton !== undefined) {
            validateSkeleton(layer.skeleton, `${lPath}.skeleton`, issues);
          }

          if (layer.fracture !== undefined) {
            if (!isRecord(layer.fracture) || !isFiniteNum(layer.fracture.triggerTimeSec) || !isFiniteNum(layer.fracture.shards) || layer.fracture.shards < 2) {
              issues.push({
                path: `${lPath}.fracture`,
                severity: 'error',
                message: 'fracture requires triggerTimeSec (>= 0) and shards (>= 2).',
                suggestion: 'Set "fracture": { "triggerTimeSec": 2.0, "shards": 14, "impulseStrength": 240, "seed": 42 }.',
              });
            }
          }

          validateMaterial(layer.material, `${lPath}.material`, issues);
        }

        if (resolvedKind === 'particles') {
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

        if (resolvedKind === 'volume') {
          if (!VALID_VOLUME_PRESETS.has(String(layer.preset))) {
            issues.push({
              path: `${lPath}.preset`,
              severity: 'error',
              message: `Unsupported volume preset "${String(layer.preset)}".`,
              suggestion: `Use one of: ${Array.from(VALID_VOLUME_PRESETS).join(', ')}.`,
            });
          }
          if (layer.gridSize !== undefined && (!isFiniteNum(layer.gridSize) || layer.gridSize < 8 || layer.gridSize > 128)) {
            issues.push({
              path: `${lPath}.gridSize`,
              severity: 'error',
              message: 'volume.gridSize must be between 8 and 128.',
              suggestion: 'Set "gridSize": 48.',
            });
          }
          if (!isFiniteNum(layer.seed)) {
            issues.push({
              path: `${lPath}.seed`,
              severity: 'error',
              message: 'Volume layer requires an integer seed.',
              suggestion: 'Set "seed": 101.',
            });
          }
        }

        if (resolvedKind === 'characterRig') {
          if (layer.style !== undefined && !VALID_CHARACTER_STYLES.has(String(layer.style))) {
            issues.push({
              path: `${lPath}.style`,
              severity: 'error',
              message: `Unsupported characterRig style "${String(layer.style)}".`,
              suggestion: 'Use "2.7d-toon", "3d-stylized", or "stickman-3d".',
            });
          }
          if (layer.expression !== undefined && !VALID_CHARACTER_EXPRESSIONS.has(String(layer.expression))) {
            issues.push({
              path: `${lPath}.expression`,
              severity: 'error',
              message: `Unsupported characterRig expression "${String(layer.expression)}".`,
              suggestion: `Use one of: ${Array.from(VALID_CHARACTER_EXPRESSIONS).join(', ')}.`,
            });
          }
          if (layer.pose !== undefined && !VALID_CHARACTER_POSES.has(String(layer.pose))) {
            issues.push({
              path: `${lPath}.pose`,
              severity: 'error',
              message: `Unsupported characterRig pose "${String(layer.pose)}".`,
              suggestion: `Use one of: ${Array.from(VALID_CHARACTER_POSES).join(', ')}.`,
            });
          }
        }

        if (resolvedKind === 'video') {
          if (typeof layer.src !== 'string' || !layer.src.trim()) {
            issues.push({
              path: `${lPath}.src`,
              severity: 'error',
              message: 'Video layer requires a non-empty "src" media file path.',
              suggestion: 'Set "src": "assets/video/clip.mp4".',
            });
          }
          if (layer.trimStart !== undefined && (!isFiniteNum(layer.trimStart) || layer.trimStart < 0)) {
            issues.push({
              path: `${lPath}.trimStart`,
              severity: 'error',
              message: 'video.trimStart must be >= 0.',
              suggestion: 'Set "trimStart": 0.',
            });
          }
          if (layer.playbackRate !== undefined && (!isFiniteNum(layer.playbackRate) || layer.playbackRate <= 0)) {
            issues.push({
              path: `${lPath}.playbackRate`,
              severity: 'error',
              message: 'video.playbackRate must be > 0.',
              suggestion: 'Set "playbackRate": 1.0.',
            });
          }
        }

        validateKeyframes(layer.keyframes, `${lPath}.keyframes`, issues);
      });

      for (const ref of maskRefs) {
        if (!seenIds.has(ref.targetLayerId)) {
          issues.push({
            path: ref.path,
            severity: 'error',
            message: `Mask targetLayerId "${ref.targetLayerId}" referenced by "${ref.layerId}" does not exist in scene.`,
            suggestion: 'Reference an existing layer id inside the same scene.',
          });
        }
      }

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
