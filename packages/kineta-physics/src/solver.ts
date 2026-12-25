import { hashPhysicsPayload, mulberry32 } from './prng';
import type {
  PhysicsBodyState,
  PhysicsFrameSnapshot,
  PhysicsJointConfig,
  PhysicsProjectInput,
  PhysicsVec3,
} from './types';

const SNAPSHOT_INTERVAL = 30;
const MAX_CACHED_PROJECTS = 12;

interface CachedProjectTimeline {
  signature: string;
  snapshots: Map<number, PhysicsFrameSnapshot>;
}

const timelineCache = new Map<string, CachedProjectTimeline>();

function cloneVec3(v: PhysicsVec3): PhysicsVec3 {
  return [v[0], v[1], v[2]];
}

function cloneBodies(
  bodies: Record<string, PhysicsBodyState>
): Record<string, PhysicsBodyState> {
  const out: Record<string, PhysicsBodyState> = {};
  for (const key of Object.keys(bodies)) {
    const b = bodies[key];
    out[key] = {
      ...b,
      position: cloneVec3(b.position),
      rotation: cloneVec3(b.rotation),
      velocity: cloneVec3(b.velocity),
      angularVelocity: cloneVec3(b.angularVelocity),
      initialPosition: cloneVec3(b.initialPosition),
      initialRotation: cloneVec3(b.initialRotation),
    };
  }
  return out;
}

function computeBodyHash(
  frameIndex: number,
  timeSec: number,
  bodies: Record<string, PhysicsBodyState>
): string {
  const keys = Object.keys(bodies).sort();
  const compact = keys.map((k) => {
    const b = bodies[k];
    return {
      id: b.id,
      p: [Math.round(b.position[0] * 10000), Math.round(b.position[1] * 10000), Math.round(b.position[2] * 10000)],
      r: [Math.round(b.rotation[0] * 10000), Math.round(b.rotation[1] * 10000), Math.round(b.rotation[2] * 10000)],
      v: [Math.round(b.velocity[0] * 1000), Math.round(b.velocity[1] * 1000), Math.round(b.velocity[2] * 1000)],
    };
  });
  return hashPhysicsPayload(JSON.stringify({ f: frameIndex, t: Math.round(timeSec * 10000), b: compact }));
}

function buildInitialBodies(
  project: PhysicsProjectInput,
  defaultRestitution: number,
  seed: number
): Record<string, PhysicsBodyState> {
  const bodies: Record<string, PhysicsBodyState> = {};
  const rng = mulberry32(seed);

  for (const scene of project.scenes) {
    for (const layer of scene.layers) {
      if (layer.visible === false || !layer.physics) continue;
      if (bodies[layer.id]) continue;

      const phys = layer.physics;
      const scaleMax = Math.max(
        Math.abs(layer.transform.scale[0]),
        Math.abs(layer.transform.scale[1]),
        Math.abs(layer.transform.scale[2]),
        0.1
      );

      let colliderRadius = phys.radius ?? 0;
      if (colliderRadius <= 0) {
        if (phys.halfExtents) {
          colliderRadius = Math.max(
            phys.halfExtents[0],
            phys.halfExtents[1],
            phys.halfExtents[2]
          );
        } else if (layer.radius !== undefined) {
          colliderRadius = layer.radius * scaleMax * 0.72;
        } else if (layer.width !== undefined && layer.height !== undefined) {
          colliderRadius = Math.min(layer.width, layer.height) * scaleMax * 0.5;
        } else {
          colliderRadius = 48 * scaleMax;
        }
      }

      // Deterministic micro-seed consumption per body keeps PRNG sequence aligned
      void rng();

      bodies[layer.id] = {
        id: layer.id,
        bodyType: phys.bodyType,
        mass: Math.max(0.05, phys.mass || 1),
        collider: phys.collider ?? 'sphere',
        colliderRadius,
        restitution: Math.min(1, Math.max(0, phys.restitution ?? defaultRestitution)),
        friction: Math.min(1, Math.max(0, phys.friction ?? 0.25)),
        position: cloneVec3(layer.transform.position),
        rotation: cloneVec3(layer.transform.rotation),
        velocity: phys.velocity ? cloneVec3(phys.velocity) : [0, 0, 0],
        angularVelocity: phys.angularVelocity ? cloneVec3(phys.angularVelocity) : [0, 0, 0],
        initialPosition: cloneVec3(layer.transform.position),
        initialRotation: cloneVec3(layer.transform.rotation),
        startSec: layer.startSec,
        endSec: layer.endSec,
      };
    }
  }

  return bodies;
}

function axisToIndex(axis: PhysicsJointConfig['axis']): 0 | 1 | 2 {
  if (axis === 'x') return 0;
  if (axis === 'y') return 1;
  if (axis === 'z') return 2;
  if (Array.isArray(axis)) {
    const ax = Math.abs(axis[0]);
    const ay = Math.abs(axis[1]);
    const az = Math.abs(axis[2]);
    if (ax >= ay && ax >= az) return 0;
    if (ay >= ax && ay >= az) return 1;
  }
  return 2;
}

function normalizeVec3(v: PhysicsVec3): PhysicsVec3 {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function applyJoints(
  bodies: Record<string, PhysicsBodyState>,
  joints: PhysicsJointConfig[],
  subDt: number,
  simTimeSec: number
): void {
  for (const joint of joints) {
    const a = bodies[joint.bodyA];
    if (!a) continue;

    switch (joint.type) {
      case 'spring': {
        const b = joint.bodyB ? bodies[joint.bodyB] : undefined;
        const anchorPos: PhysicsVec3 = b
          ? b.position
          : (joint.anchor ?? [a.initialPosition[0], a.initialPosition[1] + 200, a.initialPosition[2]]);
        const anchorVel: PhysicsVec3 = b ? b.velocity : [0, 0, 0];

        const dx = anchorPos[0] - a.position[0];
        const dy = anchorPos[1] - a.position[1];
        const dz = anchorPos[2] - a.position[2];
        const dist = Math.hypot(dx, dy, dz) || 1e-5;
        const rest = joint.restLength ?? 140;
        const k = joint.stiffness ?? 24;
        const damp = joint.damping ?? 1.8;

        const nx = dx / dist;
        const ny = dy / dist;
        const nz = dz / dist;
        const stretch = dist - rest;

        const rvx = anchorVel[0] - a.velocity[0];
        const rvy = anchorVel[1] - a.velocity[1];
        const rvz = anchorVel[2] - a.velocity[2];
        const relAlong = rvx * nx + rvy * ny + rvz * nz;

        const forceMag = k * stretch + damp * relAlong;
        if (a.bodyType === 'dynamic') {
          const invMassA = 1 / a.mass;
          a.velocity[0] += nx * forceMag * invMassA * subDt;
          a.velocity[1] += ny * forceMag * invMassA * subDt;
          a.velocity[2] += nz * forceMag * invMassA * subDt;
        }
        if (b && b.bodyType === 'dynamic') {
          const invMassB = 1 / b.mass;
          b.velocity[0] -= nx * forceMag * invMassB * subDt;
          b.velocity[1] -= ny * forceMag * invMassB * subDt;
          b.velocity[2] -= nz * forceMag * invMassB * subDt;
        }
        break;
      }

      case 'pendulum': {
        const pivot = joint.pivot ?? [a.initialPosition[0], a.initialPosition[1] + 220, a.initialPosition[2]];
        const dx = a.position[0] - pivot[0];
        const dy = a.position[1] - pivot[1];
        const dz = a.position[2] - pivot[2];
        const curLen = Math.hypot(dx, dy, dz) || 1e-5;
        const targetLen =
          joint.length ??
          Math.max(
            20,
            Math.hypot(
              a.initialPosition[0] - pivot[0],
              a.initialPosition[1] - pivot[1],
              a.initialPosition[2] - pivot[2]
            )
          );

        const nx = dx / curLen;
        const ny = dy / curLen;
        const nz = dz / curLen;

        if (a.bodyType === 'dynamic') {
          a.position[0] = pivot[0] + nx * targetLen;
          a.position[1] = pivot[1] + ny * targetLen;
          a.position[2] = pivot[2] + nz * targetLen;

          const radialVel = a.velocity[0] * nx + a.velocity[1] * ny + a.velocity[2] * nz;
          a.velocity[0] -= radialVel * nx;
          a.velocity[1] -= radialVel * ny;
          a.velocity[2] -= radialVel * nz;

          const damp = Math.max(0, 1 - (joint.damping ?? 0.02) * subDt);
          a.velocity[0] *= damp;
          a.velocity[1] *= damp;
          a.velocity[2] *= damp;
        }
        break;
      }

      case 'hinge': {
        const axisIdx = axisToIndex(joint.axis);
        const motorDegPerSec = joint.angularMotorSpeed ?? 45;
        a.angularVelocity[axisIdx] = motorDegPerSec;
        a.rotation[axisIdx] += motorDegPerSec * subDt;

        if (joint.pivot) {
          const dx = a.initialPosition[0] - joint.pivot[0];
          const dy = a.initialPosition[1] - joint.pivot[1];
          const dz = a.initialPosition[2] - joint.pivot[2];
          const angle = ((a.rotation[axisIdx] - a.initialRotation[axisIdx]) * Math.PI) / 180;
          const ca = Math.cos(angle);
          const sa = Math.sin(angle);
          if (axisIdx === 2) {
            a.position[0] = joint.pivot[0] + dx * ca - dy * sa;
            a.position[1] = joint.pivot[1] + dx * sa + dy * ca;
            a.position[2] = a.initialPosition[2];
          } else if (axisIdx === 1) {
            a.position[0] = joint.pivot[0] + dx * ca + dz * sa;
            a.position[1] = a.initialPosition[1];
            a.position[2] = joint.pivot[2] - dx * sa + dz * ca;
          } else {
            a.position[0] = a.initialPosition[0];
            a.position[1] = joint.pivot[1] + dy * ca - dz * sa;
            a.position[2] = joint.pivot[2] + dy * sa + dz * ca;
          }
        }
        break;
      }

      case 'gear': {
        const b = joint.bodyB ? bodies[joint.bodyB] : undefined;
        if (!b) break;
        const axisIdx = axisToIndex(joint.axis);
        const ratio = joint.ratio ?? 1;
        const deltaA = a.rotation[axisIdx] - a.initialRotation[axisIdx];
        b.rotation[axisIdx] = b.initialRotation[axisIdx] - deltaA * ratio;
        b.angularVelocity[axisIdx] = -a.angularVelocity[axisIdx] * ratio;
        break;
      }

      case 'piston': {
        const rawAxis: PhysicsVec3 = Array.isArray(joint.axis) ? joint.axis : [1, 0, 0];
        const unit = normalizeVec3(rawAxis);
        const stroke = joint.stroke ?? 80;
        const freq = joint.frequencyHz ?? 1;
        const phase = joint.phase ?? 0;
        const omega = Math.PI * 2 * freq;
        const disp = Math.sin(omega * simTimeSec + phase) * stroke;
        const speed = Math.cos(omega * simTimeSec + phase) * stroke * omega;

        a.position[0] = a.initialPosition[0] + unit[0] * disp;
        a.position[1] = a.initialPosition[1] + unit[1] * disp;
        a.position[2] = a.initialPosition[2] + unit[2] * disp;
        a.velocity[0] = unit[0] * speed;
        a.velocity[1] = unit[1] * speed;
        a.velocity[2] = unit[2] * speed;
        break;
      }
    }
  }
}

function stepPhysicsSubstep(
  bodies: Record<string, PhysicsBodyState>,
  gravity: PhysicsVec3,
  airDrag: number,
  floorY: number | undefined,
  joints: PhysicsJointConfig[],
  subDt: number,
  simTimeSec: number
): void {
  const keys = Object.keys(bodies).sort();

  // 1. External forces + velocity integration
  for (const key of keys) {
    const b = bodies[key];
    if (simTimeSec < b.startSec || simTimeSec > b.endSec) continue;

    if (b.bodyType === 'dynamic') {
      const dragFactor = Math.max(0, 1 - airDrag * subDt);
      b.velocity[0] = (b.velocity[0] + gravity[0] * subDt) * dragFactor;
      b.velocity[1] = (b.velocity[1] + gravity[1] * subDt) * dragFactor;
      b.velocity[2] = (b.velocity[2] + gravity[2] * subDt) * dragFactor;

      b.position[0] += b.velocity[0] * subDt;
      b.position[1] += b.velocity[1] * subDt;
      b.position[2] += b.velocity[2] * subDt;

      b.rotation[0] += b.angularVelocity[0] * subDt;
      b.rotation[1] += b.angularVelocity[1] * subDt;
      b.rotation[2] += b.angularVelocity[2] * subDt;
    } else if (b.bodyType === 'kinematic') {
      b.position[0] += b.velocity[0] * subDt;
      b.position[1] += b.velocity[1] * subDt;
      b.position[2] += b.velocity[2] * subDt;

      b.rotation[0] += b.angularVelocity[0] * subDt;
      b.rotation[1] += b.angularVelocity[1] * subDt;
      b.rotation[2] += b.angularVelocity[2] * subDt;
    }
  }

  // 2. Constraint & mechanism joints
  if (joints.length > 0) {
    applyJoints(bodies, joints, subDt, simTimeSec);
  }

  // 3. Floor plane collision
  if (floorY !== undefined && Number.isFinite(floorY)) {
    for (const key of keys) {
      const b = bodies[key];
      if (b.bodyType !== 'dynamic' || b.collider === 'plane') continue;
      if (simTimeSec < b.startSec || simTimeSec > b.endSec) continue;

      const minY = floorY + b.colliderRadius;
      if (b.position[1] < minY) {
        b.position[1] = minY;
        if (b.velocity[1] < 0) {
          const bounce = -b.velocity[1] * b.restitution;
          b.velocity[1] = Math.abs(bounce) < 6 ? 0 : bounce;
        }
        const frictionScale = Math.max(0, 1 - b.friction * subDt * 6);
        b.velocity[0] *= frictionScale;
        b.velocity[2] *= frictionScale;
        b.angularVelocity[0] *= frictionScale;
        b.angularVelocity[2] *= frictionScale;
      }
    }
  }

  // 4. Pairwise dynamic/static bounding sphere resolution
  for (let i = 0; i < keys.length; i++) {
    const a = bodies[keys[i]];
    if (simTimeSec < a.startSec || simTimeSec > a.endSec) continue;
    for (let j = i + 1; j < keys.length; j++) {
      const b = bodies[keys[j]];
      if (simTimeSec < b.startSec || simTimeSec > b.endSec) continue;
      if (a.bodyType !== 'dynamic' && b.bodyType !== 'dynamic') continue;
      if (a.collider === 'plane' || b.collider === 'plane') continue;

      const dx = b.position[0] - a.position[0];
      const dy = b.position[1] - a.position[1];
      const dz = b.position[2] - a.position[2];
      const minDist = a.colliderRadius + b.colliderRadius;
      const distSq = dx * dx + dy * dy + dz * dz;
      if (distSq >= minDist * minDist || distSq < 1e-8) continue;

      const dist = Math.sqrt(distSq);
      const nx = dx / dist;
      const ny = dy / dist;
      const nz = dz / dist;
      const overlap = minDist - dist;

      const invMassA = a.bodyType === 'dynamic' ? 1 / a.mass : 0;
      const invMassB = b.bodyType === 'dynamic' ? 1 / b.mass : 0;
      const invMassSum = invMassA + invMassB;
      if (invMassSum <= 0) continue;

      a.position[0] -= nx * overlap * (invMassA / invMassSum);
      a.position[1] -= ny * overlap * (invMassA / invMassSum);
      a.position[2] -= nz * overlap * (invMassA / invMassSum);
      b.position[0] += nx * overlap * (invMassB / invMassSum);
      b.position[1] += ny * overlap * (invMassB / invMassSum);
      b.position[2] += nz * overlap * (invMassB / invMassSum);

      const rvx = b.velocity[0] - a.velocity[0];
      const rvy = b.velocity[1] - a.velocity[1];
      const rvz = b.velocity[2] - a.velocity[2];
      const velAlongNormal = rvx * nx + rvy * ny + rvz * nz;
      if (velAlongNormal > 0) continue;

      const e = Math.min(a.restitution, b.restitution);
      const jImpulse = (-(1 + e) * velAlongNormal) / invMassSum;

      a.velocity[0] -= jImpulse * invMassA * nx;
      a.velocity[1] -= jImpulse * invMassA * ny;
      a.velocity[2] -= jImpulse * invMassA * nz;
      b.velocity[0] += jImpulse * invMassB * nx;
      b.velocity[1] += jImpulse * invMassB * ny;
      b.velocity[2] += jImpulse * invMassB * nz;
    }
  }
}

function buildProjectSignature(project: PhysicsProjectInput): string {
  return hashPhysicsPayload(
    JSON.stringify({
      seed: project.physics?.seed ?? project.meta?.seed ?? 1337,
      fps: project.canvas.fps,
      physics: project.physics,
      layers: project.scenes.map((s) => ({
        id: s.id,
        layers: s.layers
          .filter((l) => Boolean(l.physics))
          .map((l) => ({
            id: l.id,
            start: l.startSec,
            end: l.endSec,
            vis: l.visible,
            tr: l.transform,
            r: l.radius,
            w: l.width,
            h: l.height,
            p: l.physics,
          })),
      })),
    })
  );
}

/**
 * Deterministic fixed-timestep physics simulation up to frameIndex.
 * Memoizes full snapshots every 30 frames for fast forward/backward timeline scrubbing.
 */
export function simulatePhysicsUpToFrame(
  project: PhysicsProjectInput,
  frameIndex: number
): PhysicsFrameSnapshot {
  const fps = Math.max(1, project.canvas.fps);
  const totalFrames = Math.max(1, Math.round(project.canvas.durationSeconds * fps));
  const clampedFrame = Math.min(totalFrames - 1, Math.max(0, Math.floor(frameIndex)));
  const dt = 1 / fps;

  const world = project.physics;
  if (!world?.enabled) {
    const empty: Record<string, PhysicsBodyState> = {};
    return {
      frameIndex: clampedFrame,
      timeSec: clampedFrame * dt,
      bodies: empty,
      stateHash: computeBodyHash(clampedFrame, clampedFrame * dt, empty),
    };
  }

  const signature = buildProjectSignature(project);
  let entry = timelineCache.get(signature);
  if (!entry) {
    if (timelineCache.size >= MAX_CACHED_PROJECTS) {
      const oldestKey = timelineCache.keys().next().value;
      if (oldestKey !== undefined) {
        timelineCache.delete(oldestKey);
      }
    }
    entry = {
      signature,
      snapshots: new Map<number, PhysicsFrameSnapshot>(),
    };
    const seed = world.seed ?? project.meta?.seed ?? 1337;
    const defaultRestitution = world.restitution ?? 0.62;
    const initBodies = buildInitialBodies(project, defaultRestitution, seed);
    entry.snapshots.set(0, {
      frameIndex: 0,
      timeSec: 0,
      bodies: cloneBodies(initBodies),
      stateHash: computeBodyHash(0, 0, initBodies),
    });
    timelineCache.set(signature, entry);
  }

  // Exact checkpoint hit
  const exact = entry.snapshots.get(clampedFrame);
  if (exact) {
    return {
      frameIndex: exact.frameIndex,
      timeSec: exact.timeSec,
      bodies: cloneBodies(exact.bodies),
      stateHash: exact.stateHash,
    };
  }

  // Locate nearest prior snapshot <= clampedFrame
  let startFrame = 0;
  for (const cachedFrame of entry.snapshots.keys()) {
    if (cachedFrame <= clampedFrame && cachedFrame > startFrame) {
      startFrame = cachedFrame;
    }
  }

  const startSnapshot = entry.snapshots.get(startFrame)!;
  const bodies = cloneBodies(startSnapshot.bodies);

  const substeps = Math.max(1, Math.min(16, Math.round(world.substeps ?? 4)));
  const subDt = dt / substeps;
  const gravity: PhysicsVec3 = world.gravity ?? [0, -980, 0];
  const airDrag = world.airDrag ?? 0.04;
  const floorY = world.floorY;
  const joints = world.joints ?? [];

  for (let f = startFrame + 1; f <= clampedFrame; f++) {
    const frameStartSec = (f - 1) * dt;
    for (let s = 0; s < substeps; s++) {
      const simTimeSec = frameStartSec + (s + 1) * subDt;
      stepPhysicsSubstep(bodies, gravity, airDrag, floorY, joints, subDt, simTimeSec);
    }

    if (f % SNAPSHOT_INTERVAL === 0) {
      const t = f * dt;
      entry.snapshots.set(f, {
        frameIndex: f,
        timeSec: t,
        bodies: cloneBodies(bodies),
        stateHash: computeBodyHash(f, t, bodies),
      });
    }
  }

  const finalTimeSec = clampedFrame * dt;
  return {
    frameIndex: clampedFrame,
    timeSec: finalTimeSec,
    bodies,
    stateHash: computeBodyHash(clampedFrame, finalTimeSec, bodies),
  };
}

export function clearPhysicsSnapshotCache(): void {
  timelineCache.clear();
}
