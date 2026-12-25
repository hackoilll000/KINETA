import { evaluateVoronoiFracture } from '@kineta/physics';
import type {
  EvaluatedCamera,
  EvaluatedLayer,
  FogConfig,
  LightRig,
  RenderPassMode,
  Vec3,
} from '@kineta/schema';
import {
  evaluateProceduralBumpNormal3D,
  evaluateProceduralTextureColor3D,
  getLayerMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  projectWorldPoint,
  transformNormalMat4,
  transformPointMat4,
  vec3Dot,
  vec3Normalize,
  vec3Sub,
} from './math3d';
import { applyLinearBlendSkinning } from './skeleton';
import { parseHexColorRgb } from './webgl2Pipeline';

/**
 * Tier-3 Deterministic Software 3D Mesh Rasterizer for CPU/headless/low-RAM devices.
 * Mirrors PBR/Cel/Unlit/Glass/Water shading, 3D procedural textures, outlines, fracture, and LBS skinning.
 */
export function render3DMeshSoftware(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: EvaluatedCamera,
  lights: LightRig[],
  evLayer: EvaluatedLayer,
  fog?: FogConfig,
  frameIndex = 0,
  fps = 30,
  renderPass: RenderPassMode = 'beauty'
): void {
  if (evLayer.layer.kind !== '3d') return;

  const layer = evLayer.layer;
  const aspect = width / Math.max(1, height);
  const viewProj = mat4Multiply(
    mat4Perspective(camera.fov, aspect, camera.near, camera.far),
    mat4LookAt(camera.position, camera.target)
  );
  const model =
    evLayer.worldMatrix.length === 16
      ? new Float32Array(evLayer.worldMatrix)
      : mat4FromTRS(evLayer.position, evLayer.rotation, evLayer.scale);

  const key = lights.find((l) => l.type === 'directional' || l.type === 'spot') ?? lights[0];
  const keyDir = vec3Normalize(
    (key?.position as Vec3 | undefined) ?? (key?.direction as Vec3 | undefined) ?? [400, 500, 600]
  );
  const keyRgb = parseHexColorRgb(key?.color ?? '#F5F5F0');
  const mat = layer.material;
  const baseRgb = parseHexColorRgb(evLayer.colorOverride ?? mat.color);
  const rimRgb = parseHexColorRgb(mat.rimColor ?? '#DCE2EE');
  const sssRgb = parseHexColorRgb(mat.subsurfaceColor ?? mat.color);
  const fogRgb = parseHexColorRgb(fog?.color ?? '#121214');
  const fogEnabled = Boolean(fog?.enabled);
  const fogNear = fog?.near ?? 400;
  const fogSpan = Math.max(1, (fog?.far ?? 2000) - fogNear);
  const timeSec = frameIndex / Math.max(1, fps);
  const doubleSided =
    layer.meshType === 'plane' || layer.meshType === 'cloth' || layer.meshType === 'customMesh';

  const triangles: Array<{
    z: number;
    p0: [number, number];
    p1: [number, number];
    p2: [number, number];
    rgb: [number, number, number];
  }> = [];

  const pushGeometry = (
    positions: Float32Array,
    normals: Float32Array,
    indices: Uint32Array,
    colors: Float32Array | undefined,
    subModel: Float32Array
  ): void => {
    for (let i = 0; i < indices.length; i += 3) {
      const i0 = indices[i] * 3;
      const i1 = indices[i + 1] * 3;
      const i2 = indices[i + 2] * 3;

      const w0 = transformPointMat4(subModel, [positions[i0], positions[i0 + 1], positions[i0 + 2]]);
      const w1 = transformPointMat4(subModel, [positions[i1], positions[i1 + 1], positions[i1 + 2]]);
      const w2 = transformPointMat4(subModel, [positions[i2], positions[i2 + 1], positions[i2 + 2]]);

      const s0 = projectWorldPoint(w0, viewProj, width, height);
      const s1 = projectWorldPoint(w1, viewProj, width, height);
      const s2 = projectWorldPoint(w2, viewProj, width, height);
      if (!s0.visible || !s1.visible || !s2.visible) continue;

      if (!doubleSided) {
        const cross2D = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
        if (cross2D >= 0) continue;
      }

      const centroid: Vec3 = [
        (w0[0] + w1[0] + w2[0]) / 3,
        (w0[1] + w1[1] + w2[1]) / 3,
        (w0[2] + w1[2] + w2[2]) / 3,
      ];
      const viewZ = (s0.w + s1.w + s2.w) / 3;

      let n = transformNormalMat4(subModel, [normals[i0], normals[i0 + 1], normals[i0 + 2]]);
      if (renderPass === 'depth') {
        const d = Math.max(0, Math.min(1, 1 - (viewZ - 120) / 1800));
        const g = Math.round(d * 255);
        triangles.push({ z: (s0.ndcZ + s1.ndcZ + s2.ndcZ) / 3, p0: [s0.x, s0.y], p1: [s1.x, s1.y], p2: [s2.x, s2.y], rgb: [g, g, g] });
        continue;
      }
      if (renderPass === 'normal') {
        triangles.push({
          z: (s0.ndcZ + s1.ndcZ + s2.ndcZ) / 3,
          p0: [s0.x, s0.y],
          p1: [s1.x, s1.y],
          p2: [s2.x, s2.y],
          rgb: [
            Math.round((n[0] * 0.5 + 0.5) * 255),
            Math.round((n[1] * 0.5 + 0.5) * 255),
            Math.round((n[2] * 0.5 + 0.5) * 255),
          ],
        });
        continue;
      }
      if (renderPass === 'silhouette') {
        triangles.push({ z: (s0.ndcZ + s1.ndcZ + s2.ndcZ) / 3, p0: [s0.x, s0.y], p1: [s1.x, s1.y], p2: [s2.x, s2.y], rgb: [255, 255, 255] });
        continue;
      }

      let cr = baseRgb[0];
      let cg = baseRgb[1];
      let cb = baseRgb[2];
      if (colors && colors.length === positions.length) {
        cr = (colors[i0] + colors[i1] + colors[i2]) / 3;
        cg = (colors[i0 + 1] + colors[i1 + 1] + colors[i2 + 1]) / 3;
        cb = (colors[i0 + 2] + colors[i1 + 2] + colors[i2 + 2]) / 3;
      }
      if (mat.proceduralTexture) {
        const pc = evaluateProceduralTextureColor3D(centroid, mat.proceduralTexture, timeSec);
        cr = pc[0];
        cg = pc[1];
        cb = pc[2];
        n = evaluateProceduralBumpNormal3D(centroid, n, mat.proceduralTexture, timeSec);
      }

      const vDir = vec3Normalize(vec3Sub(camera.position, centroid));
      const hDir = vec3Normalize([keyDir[0] + vDir[0], keyDir[1] + vDir[1], keyDir[2] + vDir[2]]);
      const ndotl = doubleSided ? Math.abs(vec3Dot(n, keyDir)) : Math.max(0, vec3Dot(n, keyDir));
      const ndotv = Math.max(0.001, Math.abs(vec3Dot(n, vDir)));
      const ndoth = Math.max(0, vec3Dot(n, hDir));
      const emissive = evLayer.emissiveIntensityOverride ?? mat.emissiveIntensity ?? 0;

      let r = cr;
      let g = cg;
      let b = cb;

      if (mat.shadingModel === 'unlit') {
        r = cr * (1 + emissive);
        g = cg * (1 + emissive);
        b = cb * (1 + emissive);
      } else if (mat.shadingModel === 'cel') {
        const bands = Math.max(2, mat.celBands ?? 4);
        const stepped = Math.floor(ndotl * bands) / Math.max(1, bands - 1);
        const gain = (0.28 + 0.78 * stepped) * (key?.intensity ?? 1.1);
        const rim = Math.pow(1 - ndotv, mat.rimPower ?? 3) * (mat.rimIntensity ?? 0.25);
        r = cr * keyRgb[0] * gain + rimRgb[0] * rim + cr * emissive;
        g = cg * keyRgb[1] * gain + rimRgb[1] * rim + cg * emissive;
        b = cb * keyRgb[2] * gain + rimRgb[2] * rim + cb * emissive;
      } else if (mat.shadingModel === 'glass' || mat.shadingModel === 'water') {
        const fresnel = 0.04 + 0.96 * Math.pow(1 - ndotv, 4);
        const spec = Math.pow(ndoth, 96) * 1.4;
        const skyT = Math.max(0, Math.min(1, n[1] * 0.5 + 0.5));
        const skyR = 0.18 + 0.6 * skyT;
        const skyG = 0.24 + 0.64 * skyT;
        const skyB = 0.34 + 0.64 * skyT;
        const w = 0.35 + 0.65 * ndotl;
        r = cr * w * (1 - fresnel * 0.7) + skyR * fresnel * 0.7 + spec;
        g = cg * w * (1 - fresnel * 0.7) + skyG * fresnel * 0.7 + spec;
        b = cb * w * (1 - fresnel * 0.7) + skyB * fresnel * 0.7 + spec;
      } else {
        const rough = Math.max(0.06, Math.min(1, mat.roughness));
        const shininess = 14 + (1 - rough) * 82;
        const spec = Math.pow(ndoth, shininess) * (0.18 + mat.metalness * 0.85);
        const diff = (0.24 + ndotl * 0.78 * (key?.intensity ?? 1.1)) * (1 - mat.metalness * 0.35);
        const sss = Math.max(0, (-vec3Dot(n, keyDir) + 0.5) / 1.5) * (mat.subsurfaceIntensity ?? 0);
        const rim = Math.pow(1 - ndotv, mat.rimPower ?? 3) * (mat.rimIntensity ?? 0);
        r = cr * diff * keyRgb[0] + keyRgb[0] * spec + sssRgb[0] * sss + rimRgb[0] * rim + cr * emissive;
        g = cg * diff * keyRgb[1] + keyRgb[1] * spec + sssRgb[1] * sss + rimRgb[1] * rim + cg * emissive;
        b = cb * diff * keyRgb[2] + keyRgb[2] * spec + sssRgb[2] * sss + rimRgb[2] * rim + cb * emissive;
      }

      if (fogEnabled) {
        const fogFactor = Math.min(1, Math.max(0, (viewZ - fogNear) / fogSpan));
        r = r + (fogRgb[0] - r) * fogFactor;
        g = g + (fogRgb[1] - g) * fogFactor;
        b = b + (fogRgb[2] - b) * fogFactor;
      }

      triangles.push({
        z: (s0.ndcZ + s1.ndcZ + s2.ndcZ) / 3,
        p0: [s0.x, s0.y],
        p1: [s1.x, s1.y],
        p2: [s2.x, s2.y],
        rgb: [
          Math.min(255, Math.max(0, Math.round(r * 255))),
          Math.min(255, Math.max(0, Math.round(g * 255))),
          Math.min(255, Math.max(0, Math.round(b * 255))),
        ],
      });
    }
  };

  if (layer.fracture && evLayer.localTimeSec >= layer.fracture.triggerTimeSec) {
    const frac = evaluateVoronoiFracture(
      layer.fracture,
      layer.radius ?? 90,
      evLayer.localTimeSec,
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
      pushGeometry(sh.vertices, norms, sh.indices, undefined, subM);
    }
  } else {
    const mesh = getLayerMesh(layer, frameIndex, fps);
    const positions =
      layer.skinWeights && evLayer.evaluatedBones
        ? applyLinearBlendSkinning(mesh.positions, layer.skinWeights, evLayer.evaluatedBones)
        : mesh.positions;
    pushGeometry(positions, mesh.normals, mesh.indices, mesh.colors, model);
  }

  triangles.sort((a, b) => b.z - a.z);

  ctx.save();
  ctx.globalAlpha = evLayer.opacity;
  const wireframeOnly = renderPass === 'wireframe';
  const showOutline = !wireframeOnly && (mat.outlineWidth ?? 0) > 0.01 && renderPass === 'beauty';

  for (const tri of triangles) {
    ctx.beginPath();
    ctx.moveTo(tri.p0[0], tri.p0[1]);
    ctx.lineTo(tri.p1[0], tri.p1[1]);
    ctx.lineTo(tri.p2[0], tri.p2[1]);
    ctx.closePath();

    if (!wireframeOnly) {
      ctx.fillStyle = `rgb(${tri.rgb[0]}, ${tri.rgb[1]}, ${tri.rgb[2]})`;
      ctx.fill();
    }

    if (wireframeOnly || mat.wireframe) {
      ctx.strokeStyle = wireframeOnly ? 'rgba(226, 228, 233, 0.72)' : 'rgba(245, 245, 240, 0.28)';
      ctx.lineWidth = 1;
      ctx.stroke();
    } else if (showOutline) {
      ctx.strokeStyle = mat.outlineColor ?? '#0B0C10';
      ctx.lineWidth = Math.max(0.8, (mat.outlineWidth ?? 2) * 0.45);
      ctx.stroke();
    }
  }
  ctx.restore();
}
