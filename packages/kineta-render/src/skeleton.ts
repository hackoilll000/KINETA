import type {
  EvaluatedBoneState,
  IkTargetConfig,
  KeyframePropertyMap,
  LayerKeyframe,
  SkeletonBoneConfig,
  SkeletonConfig,
  SkinWeightEntry,
  Vec3,
} from '@kineta/schema';
import { vec3Cross, vec3Dot, vec3Normalize, vec3Sub } from './math3d';

function vec3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function vec3Scale(v: Vec3, s: number): Vec3 {
  return [v[0] * s, v[1] * s, v[2] * s];
}

function vec3Lerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

function evalKfVec3(
  keyframes: LayerKeyframe[] | undefined,
  timeSec: number,
  prop: keyof KeyframePropertyMap,
  fallback: Vec3
): Vec3 {
  if (!keyframes || keyframes.length === 0) return fallback;
  const rel = keyframes
    .filter((k) => Array.isArray(k.properties[prop]))
    .sort((a, b) => a.timeSec - b.timeSec);
  if (rel.length === 0) return fallback;
  if (timeSec <= rel[0].timeSec) return rel[0].properties[prop] as Vec3;
  if (timeSec >= rel[rel.length - 1].timeSec) return rel[rel.length - 1].properties[prop] as Vec3;
  for (let i = 0; i < rel.length - 1; i++) {
    const a = rel[i];
    const b = rel[i + 1];
    if (timeSec >= a.timeSec && timeSec <= b.timeSec) {
      const t = (timeSec - a.timeSec) / Math.max(1e-6, b.timeSec - a.timeSec);
      const s = t * t * (3 - 2 * t);
      return vec3Lerp(a.properties[prop] as Vec3, b.properties[prop] as Vec3, s);
    }
  }
  return fallback;
}

/**
 * Analytical 2-bone IK solver using the Law of Cosines and an explicit pole vector.
 */
export function solveTwoBoneIK(
  rootPos: Vec3,
  len1: number,
  len2: number,
  targetPos: Vec3,
  poleVector: Vec3 = [0, 0, 1]
): { midPos: Vec3; endPos: Vec3 } {
  const toTarget = vec3Sub(targetPos, rootPos);
  const rawDist = Math.hypot(toTarget[0], toTarget[1], toTarget[2]);
  const maxReach = Math.max(1e-4, len1 + len2 - 0.01);
  const minReach = Math.max(0.01, Math.abs(len1 - len2) + 0.01);
  const d = Math.max(minReach, Math.min(maxReach, rawDist || minReach));

  const forward = rawDist > 1e-5 ? vec3Scale(toTarget, 1 / rawDist) : ([0, 1, 0] as Vec3);

  // Build orthonormal bend plane using poleVector
  const poleProj = vec3Sub(poleVector, vec3Scale(forward, vec3Dot(poleVector, forward)));
  const poleLen = Math.hypot(poleProj[0], poleProj[1], poleProj[2]);
  const bendNormal =
    poleLen > 1e-4
      ? vec3Scale(poleProj, 1 / poleLen)
      : vec3Normalize(vec3Cross(forward, Math.abs(forward[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));

  const cosAlpha = Math.max(
    -1,
    Math.min(1, (len1 * len1 + d * d - len2 * len2) / Math.max(1e-6, 2 * len1 * d))
  );
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  const midPos = vec3Add(
    rootPos,
    vec3Add(vec3Scale(forward, len1 * cosAlpha), vec3Scale(bendNormal, len1 * sinAlpha))
  );
  const endPos = vec3Add(rootPos, vec3Scale(forward, d));
  return { midPos, endPos };
}

/**
 * Iterative FABRIK (Forward And Backward Reaching Inverse Kinematics) solver for multi-bone chains.
 */
export function solveFabrikIK(
  jointPositions: Vec3[],
  boneLengths: number[],
  targetPos: Vec3,
  iterations = 12
): Vec3[] {
  if (jointPositions.length < 2) return jointPositions.map((p) => [...p] as Vec3);
  const joints: Vec3[] = jointPositions.map((p) => [p[0], p[1], p[2]]);
  const rootFixed: Vec3 = [joints[0][0], joints[0][1], joints[0][2]];

  const totalLen = boneLengths.reduce((s, v) => s + v, 0);
  const rootToTarget = vec3Sub(targetPos, rootFixed);
  const distToTarget = Math.hypot(rootToTarget[0], rootToTarget[1], rootToTarget[2]);

  if (distToTarget >= totalLen - 1e-4 && distToTarget > 1e-5) {
    const dir = vec3Scale(rootToTarget, 1 / distToTarget);
    for (let i = 0; i < boneLengths.length; i++) {
      joints[i + 1] = vec3Add(joints[i], vec3Scale(dir, boneLengths[i]));
    }
    return joints;
  }

  for (let it = 0; it < iterations; it++) {
    // Forward pass: pull end effector to target
    joints[joints.length - 1] = [targetPos[0], targetPos[1], targetPos[2]];
    for (let i = joints.length - 2; i >= 0; i--) {
      const dir = vec3Normalize(vec3Sub(joints[i], joints[i + 1]));
      joints[i] = vec3Add(joints[i + 1], vec3Scale(dir, boneLengths[i]));
    }
    // Backward pass: pin root back
    joints[0] = [rootFixed[0], rootFixed[1], rootFixed[2]];
    for (let i = 0; i < joints.length - 1; i++) {
      const dir = vec3Normalize(vec3Sub(joints[i + 1], joints[i]));
      joints[i + 1] = vec3Add(joints[i], vec3Scale(dir, boneLengths[i]));
    }
    const err = vec3Sub(joints[joints.length - 1], targetPos);
    if (Math.hypot(err[0], err[1], err[2]) < 0.05) break;
  }

  return joints;
}

function rotateDegVec3(v: Vec3, rotDeg: Vec3): Vec3 {
  const rx = (rotDeg[0] * Math.PI) / 180;
  const ry = (rotDeg[1] * Math.PI) / 180;
  const rz = (rotDeg[2] * Math.PI) / 180;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  // Rx -> Ry -> Rz
  const y1 = v[1] * cx - v[2] * sx;
  const z1 = v[1] * sx + v[2] * cx;
  const x2 = v[0] * cy + z1 * sy;
  const z2 = -v[0] * sy + z1 * cy;
  const x3 = x2 * cz - y1 * sz;
  const y3 = x2 * sz + y1 * cz;
  return [x3, y3, z2];
}

function matrixFromHeadTail(head: Vec3, tail: Vec3): number[] {
  const dir = vec3Normalize(vec3Sub(tail, head));
  const ref: Vec3 = Math.abs(dir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const right = vec3Normalize(vec3Cross(dir, ref));
  const forward = vec3Cross(right, dir);
  return [
    right[0], right[1], right[2], 0,
    dir[0], dir[1], dir[2], 0,
    forward[0], forward[1], forward[2], 0,
    head[0], head[1], head[2], 1,
  ];
}

/**
 * Evaluates a hierarchical skeleton and solves 2-bone analytical + FABRIK multi-bone IK constraints.
 */
export function evaluateSkeleton(
  skeleton: SkeletonConfig,
  localTimeSec: number
): EvaluatedBoneState[] {
  const byId = new Map<string, SkeletonBoneConfig>();
  for (const b of skeleton.bones) byId.set(b.id, b);

  const heads = new Map<string, Vec3>();
  const tails = new Map<string, Vec3>();

  const resolveBone = (id: string, visiting = new Set<string>()): void => {
    if (heads.has(id) || visiting.has(id)) return;
    const bone = byId.get(id);
    if (!bone) return;
    visiting.add(id);

    let head: Vec3 = [...bone.position];
    if (bone.parentId && byId.has(bone.parentId)) {
      resolveBone(bone.parentId, visiting);
      const pTail = tails.get(bone.parentId) ?? [0, 0, 0];
      head = vec3Add(pTail, bone.position);
    }

    const dir = rotateDegVec3([0, bone.length, 0], bone.rotation ?? [0, 0, 0]);
    const tail = vec3Add(head, dir);
    heads.set(id, head);
    tails.set(id, tail);
  };

  for (const b of skeleton.bones) resolveBone(b.id);

  // Solve IK chains
  const targets: IkTargetConfig[] = skeleton.ikTargets ?? [];
  for (const ik of targets) {
    const chain: SkeletonBoneConfig[] = [];
    let curId: string | undefined = ik.endBoneId;
    while (curId && chain.length < ik.chainLength) {
      const b = byId.get(curId);
      if (!b) break;
      chain.unshift(b);
      curId = b.parentId;
    }
    if (chain.length < 2) continue;

    const targetPos = evalKfVec3(ik.keyframes, localTimeSec, 'position', ik.targetPosition);
    const poleVec = ik.poleVector ?? [0, 0, 1];

    if (chain.length === 2 && ik.solver !== 'fabrik') {
      const rootPos = heads.get(chain[0].id) ?? [0, 0, 0];
      const { midPos, endPos } = solveTwoBoneIK(
        rootPos,
        chain[0].length,
        chain[1].length,
        targetPos,
        poleVec
      );
      heads.set(chain[0].id, rootPos);
      tails.set(chain[0].id, midPos);
      heads.set(chain[1].id, midPos);
      tails.set(chain[1].id, endPos);
    } else {
      const jointPositions: Vec3[] = [heads.get(chain[0].id) ?? [0, 0, 0]];
      const lengths: number[] = [];
      for (const b of chain) {
        jointPositions.push(tails.get(b.id) ?? [0, 0, 0]);
        lengths.push(b.length);
      }
      const solved = solveFabrikIK(jointPositions, lengths, targetPos, 12);
      for (let i = 0; i < chain.length; i++) {
        heads.set(chain[i].id, solved[i]);
        tails.set(chain[i].id, solved[i + 1]);
      }
    }
  }

  return skeleton.bones.map((b) => {
    const head = heads.get(b.id) ?? [...b.position];
    const tail = tails.get(b.id) ?? [head[0], head[1] + b.length, head[2]];
    return {
      id: b.id,
      parentId: b.parentId,
      worldHead: head,
      worldTail: tail,
      radius: b.radius ?? 8,
      color: b.color ?? '#CBD5E1',
      worldMatrix: matrixFromHeadTail(head, tail),
    };
  });
}

/**
 * Applies Linear Blend Skinning (LBS) over a rest-pose position array using up to 4 bone weights per vertex.
 */
export function applyLinearBlendSkinning(
  positions: Float32Array,
  skinWeights: SkinWeightEntry[] | undefined,
  bones: EvaluatedBoneState[] | undefined
): Float32Array {
  if (!skinWeights || !bones || bones.length === 0) return positions;
  const out = new Float32Array(positions.length);
  const vertCount = Math.min(skinWeights.length, Math.floor(positions.length / 3));

  for (let v = 0; v < vertCount; v++) {
    const px = positions[v * 3];
    const py = positions[v * 3 + 1];
    const pz = positions[v * 3 + 2];
    const sw = skinWeights[v];
    let ox = 0;
    let oy = 0;
    let oz = 0;
    let totalW = 0;
    for (let k = 0; k < 4; k++) {
      const w = sw.weights[k];
      const b = bones[sw.joints[k]];
      if (!b || w <= 0) continue;
      const m = b.worldMatrix;
      ox += (m[0] * px + m[4] * py + m[8] * pz + m[12]) * w;
      oy += (m[1] * px + m[5] * py + m[9] * pz + m[13]) * w;
      oz += (m[2] * px + m[6] * py + m[10] * pz + m[14]) * w;
      totalW += w;
    }
    if (totalW > 1e-5) {
      out[v * 3] = ox / totalW;
      out[v * 3 + 1] = oy / totalW;
      out[v * 3 + 2] = oz / totalW;
    } else {
      out[v * 3] = px;
      out[v * 3 + 1] = py;
      out[v * 3 + 2] = pz;
    }
  }
  return out;
}
