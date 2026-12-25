export type PhysicsVec3 = [number, number, number];

export type PhysicsColliderType = 'sphere' | 'box' | 'plane';

export type PhysicsBodyType = 'dynamic' | 'static' | 'kinematic';

export interface RigidBodyConfig {
  bodyType: PhysicsBodyType;
  mass: number;
  velocity?: PhysicsVec3;
  angularVelocity?: PhysicsVec3;
  restitution?: number;
  friction?: number;
  collider?: PhysicsColliderType;
  radius?: number;
  halfExtents?: PhysicsVec3;
}

export type PhysicsJointType = 'spring' | 'hinge' | 'pendulum' | 'gear' | 'piston';

export interface PhysicsJointConfig {
  id?: string;
  type: PhysicsJointType;
  bodyA: string;
  bodyB?: string;
  anchor?: PhysicsVec3;
  pivot?: PhysicsVec3;
  axis?: PhysicsVec3 | 'x' | 'y' | 'z';
  restLength?: number;
  length?: number;
  stiffness?: number;
  damping?: number;
  ratio?: number;
  angularMotorSpeed?: number;
  stroke?: number;
  frequencyHz?: number;
  phase?: number;
}

export interface PhysicsWorldConfig {
  enabled: boolean;
  gravity: PhysicsVec3;
  airDrag?: number;
  substeps?: number;
  floorY?: number;
  restitution?: number;
  seed?: number;
  joints?: PhysicsJointConfig[];
}

export interface PhysicsLayerInput {
  id: string;
  startSec: number;
  endSec: number;
  visible?: boolean;
  transform: {
    position: PhysicsVec3;
    rotation: PhysicsVec3;
    scale: PhysicsVec3;
  };
  radius?: number;
  width?: number;
  height?: number;
  depth?: number;
  physics?: RigidBodyConfig;
}

export interface PhysicsSceneInput {
  id: string;
  startSec: number;
  endSec: number;
  layers: PhysicsLayerInput[];
}

export interface PhysicsProjectInput {
  meta?: {
    seed?: number;
  };
  canvas: {
    fps: number;
    durationSeconds: number;
  };
  physics?: PhysicsWorldConfig;
  scenes: PhysicsSceneInput[];
}

export interface PhysicsBodyState {
  id: string;
  bodyType: PhysicsBodyType;
  mass: number;
  collider: PhysicsColliderType;
  colliderRadius: number;
  halfExtents: PhysicsVec3;
  restitution: number;
  friction: number;
  position: PhysicsVec3;
  rotation: PhysicsVec3;
  velocity: PhysicsVec3;
  angularVelocity: PhysicsVec3;
  initialPosition: PhysicsVec3;
  initialRotation: PhysicsVec3;
  startSec: number;
  endSec: number;
}

export interface PhysicsFrameSnapshot {
  frameIndex: number;
  timeSec: number;
  bodies: Record<string, PhysicsBodyState>;
  stateHash: string;
}
