import type { EvaluatedCamera, EvaluatedLayer, FogConfig, LightRig, Vec3 } from '@kineta/schema';
import {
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
} from './math3d';
import { parseHexColorRgb } from './webgl2Pipeline';

/**
 * Tier-3 Deterministic Software 3D Mesh Rasterizer for CPU/headless/low-RAM devices.
 */
export function render3DMeshSoftware(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: EvaluatedCamera,
  lights: LightRig[],
  evLayer: EvaluatedLayer,
  fog?: FogConfig
): void {
  if (evLayer.layer.kind !== '3d') return;

  const aspect = width / Math.max(1, height);
  const viewProj = mat4Multiply(
    mat4Perspective(camera.fov, aspect, camera.near, camera.far),
    mat4LookAt(camera.position, camera.target)
  );
  const model =
    evLayer.worldMatrix.length === 16
      ? new Float32Array(evLayer.worldMatrix)
      : mat4FromTRS(evLayer.position, evLayer.rotation, evLayer.scale);
  const mesh = getLayerMesh(evLayer.layer);

  const key = lights.find((l) => l.type === 'directional') ?? lights[0];
  const keyDir = vec3Normalize((key?.position as Vec3 | undefined) ?? [400, 500, 600]);
  const baseRgb = parseHexColorRgb(evLayer.layer.material.color);
  const fogRgb = parseHexColorRgb(fog?.color ?? '#121214');
  const fogEnabled = Boolean(fog?.enabled);
  const fogNear = fog?.near ?? 400;
  const fogSpan = Math.max(1, (fog?.far ?? 2000) - fogNear);
  const doubleSided =
    evLayer.layer.meshType === 'plane' || evLayer.layer.meshType === 'customMesh';

  const triangles: Array<{
    z: number;
    p0: [number, number];
    p1: [number, number];
    p2: [number, number];
    rgb: [number, number, number];
  }> = [];

  for (let i = 0; i < mesh.indices.length; i += 3) {
    const idx0 = mesh.indices[i] * 3;
    const idx1 = mesh.indices[i + 1] * 3;
    const idx2 = mesh.indices[i + 2] * 3;

    const w0 = transformPointMat4(model, [mesh.positions[idx0], mesh.positions[idx0 + 1], mesh.positions[idx0 + 2]]);
    const w1 = transformPointMat4(model, [mesh.positions[idx1], mesh.positions[idx1 + 1], mesh.positions[idx1 + 2]]);
    const w2 = transformPointMat4(model, [mesh.positions[idx2], mesh.positions[idx2 + 1], mesh.positions[idx2 + 2]]);

    const s0 = projectWorldPoint(w0, viewProj, width, height);
    const s1 = projectWorldPoint(w1, viewProj, width, height);
    const s2 = projectWorldPoint(w2, viewProj, width, height);
    if (!s0.visible || !s1.visible || !s2.visible) continue;

    // Back-face culling in screen space for closed solids
    if (!doubleSided) {
      const cross2D = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
      if (cross2D >= 0) continue;
    }

    const n = transformNormalMat4(model, [mesh.normals[idx0], mesh.normals[idx0 + 1], mesh.normals[idx0 + 2]]);
    const ndotl = doubleSided ? Math.abs(vec3Dot(n, keyDir)) : Math.max(0, vec3Dot(n, keyDir));
    const emissive = evLayer.emissiveIntensityOverride ?? evLayer.layer.material.emissiveIntensity ?? 0;
    const shade = Math.min(1.35, 0.25 + emissive + ndotl * 0.75 * (key?.intensity ?? 1.1));

    let cr = baseRgb[0];
    let cg = baseRgb[1];
    let cb = baseRgb[2];
    if (mesh.colors && mesh.colors.length === mesh.positions.length) {
      cr = (mesh.colors[idx0] + mesh.colors[idx1] + mesh.colors[idx2]) / 3;
      cg = (mesh.colors[idx0 + 1] + mesh.colors[idx1 + 1] + mesh.colors[idx2 + 1]) / 3;
      cb = (mesh.colors[idx0 + 2] + mesh.colors[idx1 + 2] + mesh.colors[idx2 + 2]) / 3;
    }

    let r = Math.min(1, cr * shade);
    let g = Math.min(1, cg * shade);
    let b = Math.min(1, cb * shade);

    if (fogEnabled) {
      const viewZ = (s0.w + s1.w + s2.w) / 3;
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
        Math.min(255, Math.round(r * 255)),
        Math.min(255, Math.round(g * 255)),
        Math.min(255, Math.round(b * 255)),
      ],
    });
  }

  triangles.sort((a, b) => b.z - a.z);

  ctx.save();
  ctx.globalAlpha = evLayer.opacity;
  for (const tri of triangles) {
    const fill = `rgb(${tri.rgb[0]}, ${tri.rgb[1]}, ${tri.rgb[2]})`;

    ctx.beginPath();
    ctx.moveTo(tri.p0[0], tri.p0[1]);
    ctx.lineTo(tri.p1[0], tri.p1[1]);
    ctx.lineTo(tri.p2[0], tri.p2[1]);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();

    if (evLayer.layer.material.wireframe) {
      ctx.strokeStyle = 'rgba(245, 245, 240, 0.28)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
  ctx.restore();
}

