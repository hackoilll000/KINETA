import type { EvaluatedCamera, EvaluatedLayer, LightRig, Vec3 } from '../../kineta-schema/src/types';
import {
  getProceduralMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  projectWorldPoint,
  vec3Dot,
  vec3Normalize,
} from './math3d';
import { parseHexColorRgb } from './webgl2Pipeline';

function transformPoint(m: Float32Array, p: Vec3): Vec3 {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

function transformNormal(m: Float32Array, n: Vec3): Vec3 {
  return vec3Normalize([
    m[0] * n[0] + m[4] * n[1] + m[8] * n[2],
    m[1] * n[0] + m[5] * n[1] + m[9] * n[2],
    m[2] * n[0] + m[6] * n[1] + m[10] * n[2],
  ]);
}

/**
 * Tier-3 Deterministic Software 3D Mesh Rasterizer for CPU/headless/low-RAM devices.
 */
export function render3DMeshSoftware(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: EvaluatedCamera,
  lights: LightRig[],
  evLayer: EvaluatedLayer
): void {
  if (evLayer.layer.kind !== '3d') return;

  const aspect = width / Math.max(1, height);
  const viewProj = mat4Multiply(
    mat4Perspective(camera.fov, aspect, camera.near, camera.far),
    mat4LookAt(camera.position, camera.target)
  );
  const model = mat4FromTRS(evLayer.position, evLayer.rotation, evLayer.scale);
  const mesh = getProceduralMesh(
    evLayer.layer.meshType,
    evLayer.layer.radius ?? 120,
    evLayer.layer.segments ?? 24
  );

  const key = lights.find((l) => l.type === 'directional') ?? lights[0];
  const keyDir = vec3Normalize((key?.position as Vec3 | undefined) ?? [400, 500, 600]);
  const baseRgb = parseHexColorRgb(evLayer.layer.material.color);

  const triangles: Array<{
    z: number;
    p0: [number, number];
    p1: [number, number];
    p2: [number, number];
    shade: number;
  }> = [];

  for (let i = 0; i < mesh.indices.length; i += 3) {
    const idx0 = mesh.indices[i] * 3;
    const idx1 = mesh.indices[i + 1] * 3;
    const idx2 = mesh.indices[i + 2] * 3;

    const w0 = transformPoint(model, [mesh.positions[idx0], mesh.positions[idx0 + 1], mesh.positions[idx0 + 2]]);
    const w1 = transformPoint(model, [mesh.positions[idx1], mesh.positions[idx1 + 1], mesh.positions[idx1 + 2]]);
    const w2 = transformPoint(model, [mesh.positions[idx2], mesh.positions[idx2 + 1], mesh.positions[idx2 + 2]]);

    const s0 = projectWorldPoint(w0, viewProj, width, height);
    const s1 = projectWorldPoint(w1, viewProj, width, height);
    const s2 = projectWorldPoint(w2, viewProj, width, height);
    if (!s0.visible || !s1.visible || !s2.visible) continue;

    // Back-face culling in screen space
    const cross2D = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
    if (cross2D >= 0) continue;

    const n = transformNormal(model, [mesh.normals[idx0], mesh.normals[idx0 + 1], mesh.normals[idx0 + 2]]);
    const ndotl = Math.max(0, vec3Dot(n, keyDir));
    const shade = 0.25 + ndotl * 0.75 * (key?.intensity ?? 1.1);

    triangles.push({
      z: (s0.ndcZ + s1.ndcZ + s2.ndcZ) / 3,
      p0: [s0.x, s0.y],
      p1: [s1.x, s1.y],
      p2: [s2.x, s2.y],
      shade: Math.min(1.35, shade),
    });
  }

  triangles.sort((a, b) => b.z - a.z);

  ctx.save();
  ctx.globalAlpha = evLayer.opacity;
  for (const tri of triangles) {
    const r = Math.min(255, Math.round(baseRgb[0] * 255 * tri.shade));
    const g = Math.min(255, Math.round(baseRgb[1] * 255 * tri.shade));
    const b = Math.min(255, Math.round(baseRgb[2] * 255 * tri.shade));
    const fill = `rgb(${r}, ${g}, ${b})`;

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
