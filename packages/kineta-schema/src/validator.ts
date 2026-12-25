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

  validateCamera(input.camera, 'camera', issues);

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
        }

        if (!['2d', '2.5d', '3d'].includes(String(layer.kind))) {
          issues.push({
            path: `${lPath}.kind`,
            severity: 'error',
            message: `Invalid layer kind "${String(layer.kind)}".`,
            suggestion: 'Set kind to "2d", "2.5d", or "3d".',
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

        if (layer.kind === '2d' && !isRecord(layer.text) && !isRecord(layer.vector)) {
          issues.push({
            path: lPath,
            severity: 'error',
            message: '2D layer must define either a "text" or "vector" configuration.',
            suggestion: 'Add "text": { "content": "Hello", "fontSize": 64, "color": "#F5F5F0" } or "vector": { ... }.',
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

        if (layer.kind === '3d') {
          if (!['icosahedron', 'octahedron', 'torusKnot', 'torus', 'cube', 'sphere', 'prismGrid', 'gltf'].includes(String(layer.meshType))) {
            issues.push({
              path: `${lPath}.meshType`,
              severity: 'error',
              message: `Unsupported 3D meshType "${String(layer.meshType)}".`,
              suggestion: 'Use "icosahedron", "octahedron", "torus", "torusKnot", "cube", "sphere", or "prismGrid".',
            });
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

        validateKeyframes(layer.keyframes, `${lPath}.keyframes`, issues);
      });
    });
  }

  return {
    valid: issues.every((i) => i.severity !== 'error'),
    issues,
  };
}
