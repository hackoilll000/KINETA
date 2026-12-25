import { hashPhysicsPayload, mulberry32 } from './prng';
import type { PhysicsVec3 } from './types';

export interface FractureConfigInput {
  triggerTimeSec: number;
  shards: number;
  impulseStrength: number;
  seed: number;
}

export interface EvaluatedFractureShard {
  id: number;
  offset: PhysicsVec3;
  rotationDeg: PhysicsVec3;
  vertices: Float32Array;
  indices: Uint32Array;
}

export interface FractureMeshState {
  shattered: boolean;
  shards: EvaluatedFractureShard[];
  stateHash: string;
}

/**
 * Generates deterministic Voronoi-seeded crystal/rock shatter shards and evaluates
 * exact rigid-body ballistic trajectories + floor bounce after triggerTimeSec.
 */
export function evaluateVoronoiFracture(
  cfg: FractureConfigInput,
  radius: number,
  localTimeSec: number,
  gravityY = -620,
  floorY = -120
): FractureMeshState {
  const shardCount = Math.max(2, Math.min(64, Math.round(cfg.shards)));
  const rng = mulberry32(cfg.seed >>> 0);
  const r = Math.max(12, radius);
  const elapsed = Math.max(0, localTimeSec - cfg.triggerTimeSec);
  const shattered = localTimeSec >= cfg.triggerTimeSec;

  const shards: EvaluatedFractureShard[] = [];
  const hashSamples: number[] = [];

  for (let i = 0; i < shardCount; i++) {
    // Seeded Voronoi site inside spherical shell
    const theta = rng() * Math.PI * 2;
    const phi = Math.acos(2 * rng() - 1);
    const radialFrac = 0.38 + rng() * 0.55;
    const dirX = Math.sin(phi) * Math.cos(theta);
    const dirY = Math.cos(phi);
    const dirZ = Math.sin(phi) * Math.sin(theta);

    const siteX = dirX * r * radialFrac;
    const siteY = dirY * r * radialFrac;
    const siteZ = dirZ * r * radialFrac;

    const shardRadius = (r / Math.cbrt(shardCount)) * (0.68 + rng() * 0.45);
    const spinVelX = (rng() - 0.5) * 420;
    const spinVelY = (rng() - 0.5) * 420;
    const spinVelZ = (rng() - 0.5) * 420;
    const speedJitter = 0.65 + rng() * 0.85;

    // Build an irregular convex crystal octahedron shard around its local center
    const stretchX = 0.7 + rng() * 0.7;
    const stretchY = 0.7 + rng() * 0.9;
    const stretchZ = 0.7 + rng() * 0.7;
    const sx = shardRadius * stretchX;
    const sy = shardRadius * stretchY;
    const sz = shardRadius * stretchZ;

    const vertices = new Float32Array([
      0, sy * 1.15, 0, // 0 top
      sx, 0, 0, // 1 +x
      0, 0, sz, // 2 +z
      -sx * 0.9, 0, 0, // 3 -x
      0, 0, -sz * 0.9, // 4 -z
      0, -sy * 1.05, 0, // 5 bottom
    ]);
    const indices = new Uint32Array([
      0, 2, 1,
      0, 1, 4,
      0, 4, 3,
      0, 3, 2,
      5, 1, 2,
      5, 4, 1,
      5, 3, 4,
      5, 2, 3,
    ]);

    let ox = siteX;
    let oy = siteY;
    let oz = siteZ;
    let rx = 0;
    let ry = 0;
    let rz = 0;

    if (shattered && elapsed > 0) {
      const impulse = cfg.impulseStrength * speedJitter;
      const vx = dirX * impulse;
      const vy = dirY * impulse + impulse * 0.35;
      const vz = dirZ * impulse;

      ox += vx * elapsed;
      oy += vy * elapsed + 0.5 * gravityY * elapsed * elapsed;
      oz += vz * elapsed;

      if (oy < floorY + shardRadius * 0.4) {
        const minHeight = floorY + shardRadius * 0.4;
        const pen = minHeight - oy;
        oy = minHeight + Math.min(28, pen * 0.35);
      }

      rx = spinVelX * elapsed;
      ry = spinVelY * elapsed;
      rz = spinVelZ * elapsed;
    }

    hashSamples.push(
      Math.round(ox * 100),
      Math.round(oy * 100),
      Math.round(oz * 100),
      Math.round(rx * 10)
    );

    shards.push({
      id: i,
      offset: [ox, oy, oz],
      rotationDeg: [rx, ry, rz],
      vertices,
      indices,
    });
  }

  return {
    shattered,
    shards,
    stateHash: hashPhysicsPayload(
      JSON.stringify({ t: Math.round(localTimeSec * 10000), s: shattered, h: hashSamples })
    ),
  };
}

export interface BakedFractureShardTemplate {
  id: number;
  site: PhysicsVec3;
  dir: PhysicsVec3;
  shardRadius: number;
  spinVel: PhysicsVec3;
  speedJitter: number;
  vertices: Float32Array;
  indices: Uint32Array;
}

export interface BakedFractureGeometry {
  shardCount: number;
  templates: BakedFractureShardTemplate[];
}

export function precomputeFractureGeometry(
  cfg: FractureConfigInput,
  radius: number
): BakedFractureGeometry {
  const shardCount = Math.max(2, Math.min(64, Math.round(cfg.shards)));
  const rng = mulberry32(cfg.seed >>> 0);
  const r = Math.max(12, radius);
  const templates: BakedFractureShardTemplate[] = [];

  for (let i = 0; i < shardCount; i++) {
    const theta = rng() * Math.PI * 2;
    const phi = Math.acos(2 * rng() - 1);
    const radialFrac = 0.38 + rng() * 0.55;
    const dirX = Math.sin(phi) * Math.cos(theta);
    const dirY = Math.cos(phi);
    const dirZ = Math.sin(phi) * Math.sin(theta);

    const shardRadius = (r / Math.cbrt(shardCount)) * (0.68 + rng() * 0.45);
    const spinVelX = (rng() - 0.5) * 420;
    const spinVelY = (rng() - 0.5) * 420;
    const spinVelZ = (rng() - 0.5) * 420;
    const speedJitter = 0.65 + rng() * 0.85;

    const stretchX = 0.7 + rng() * 0.7;
    const stretchY = 0.7 + rng() * 0.9;
    const stretchZ = 0.7 + rng() * 0.7;
    const sx = shardRadius * stretchX;
    const sy = shardRadius * stretchY;
    const sz = shardRadius * stretchZ;

    templates.push({
      id: i,
      site: [dirX * r * radialFrac, dirY * r * radialFrac, dirZ * r * radialFrac],
      dir: [dirX, dirY, dirZ],
      shardRadius,
      spinVel: [spinVelX, spinVelY, spinVelZ],
      speedJitter,
      vertices: new Float32Array([
        0, sy * 1.15, 0,
        sx, 0, 0,
        0, 0, sz,
        -sx * 0.9, 0, 0,
        0, 0, -sz * 0.9,
        0, -sy * 1.05, 0,
      ]),
      indices: new Uint32Array([
        0, 2, 1, 0, 1, 4, 0, 4, 3, 0, 3, 2,
        5, 1, 2, 5, 4, 1, 5, 3, 4, 5, 2, 3,
      ]),
    });
  }

  return { shardCount, templates };
}

export function evaluateFractureFromGeometry(
  baked: BakedFractureGeometry,
  cfg: FractureConfigInput,
  localTimeSec: number,
  gravityY = -620,
  floorY = -120
): FractureMeshState {
  const elapsed = Math.max(0, localTimeSec - cfg.triggerTimeSec);
  const shattered = localTimeSec >= cfg.triggerTimeSec;
  const hashSamples: number[] = [];
  const shards: EvaluatedFractureShard[] = baked.templates.map((tpl) => {
    let ox = tpl.site[0];
    let oy = tpl.site[1];
    let oz = tpl.site[2];
    let rx = 0;
    let ry = 0;
    let rz = 0;
    if (shattered && elapsed > 0) {
      const impulse = cfg.impulseStrength * tpl.speedJitter;
      ox += tpl.dir[0] * impulse * elapsed;
      oy += (tpl.dir[1] * impulse + impulse * 0.35) * elapsed + 0.5 * gravityY * elapsed * elapsed;
      oz += tpl.dir[2] * impulse * elapsed;
      if (oy < floorY + tpl.shardRadius * 0.4) {
        const minHeight = floorY + tpl.shardRadius * 0.4;
        const pen = minHeight - oy;
        oy = minHeight + Math.min(28, pen * 0.35);
      }
      rx = tpl.spinVel[0] * elapsed;
      ry = tpl.spinVel[1] * elapsed;
      rz = tpl.spinVel[2] * elapsed;
    }
    hashSamples.push(Math.round(ox * 100), Math.round(oy * 100), Math.round(oz * 100), Math.round(rx * 10));
    return {
      id: tpl.id,
      offset: [ox, oy, oz],
      rotationDeg: [rx, ry, rz],
      vertices: tpl.vertices,
      indices: tpl.indices,
    };
  });
  return {
    shattered,
    shards,
    stateHash: hashPhysicsPayload(
      JSON.stringify({ t: Math.round(localTimeSec * 10000), s: shattered, h: hashSamples })
    ),
  };
}
