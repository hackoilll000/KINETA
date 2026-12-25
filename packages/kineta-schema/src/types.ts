import type {
  PhysicsJointConfig,
  PhysicsWorldConfig,
  RigidBodyConfig,
} from '@kineta/physics';

export type {
  PhysicsBodyState,
  PhysicsFrameSnapshot,
  PhysicsJointConfig,
  PhysicsJointType,
  PhysicsWorldConfig,
  RigidBodyConfig,
} from '@kineta/physics';

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];

export type EasingName =
  | 'linear'
  | 'easeInCubic'
  | 'easeOutCubic'
  | 'easeInOutCubic'
  | 'easeOutExpo'
  | 'easeInOutExpo'
  | 'power4.in'
  | 'power4.out'
  | 'power4.inOut'
  | 'back.out';

export type EasingSpec =
  | EasingName
  | {
      type: 'cubic-bezier';
      points: [number, number, number, number];
    }
  | {
      type: 'spring';
      mass: number;
      stiffness: number;
      damping: number;
      velocity?: number;
    };

export interface Transform3D {
  position: Vec3;
  rotation: Vec3; // degrees [rx, ry, rz]
  scale: Vec3;
  anchor?: Vec3;
}

export interface KeyframePropertyMap {
  position?: Vec3;
  rotation?: Vec3;
  scale?: Vec3;
  opacity?: number;
  blur?: number;
  color?: string;
  emissiveIntensity?: number;
  textReveal?: number; // 0..1 progress override
  fov?: number;
  focalDistance?: number;
  aperture?: number;
  target?: Vec3;
}

export interface LayerKeyframe {
  timeSec: number;
  easing?: EasingSpec;
  properties: KeyframePropertyMap;
}

export interface CameraDofConfig {
  enabled: boolean;
  focalDistance: number;
  aperture: number;
  maxBlur: number;
}

export interface CameraShakeConfig {
  enabled: boolean;
  amplitude: number;
  frequency: number;
  seed: number;
}

export type CameraRigMode = 'free' | 'orbit' | 'followLayer' | 'dollyZoom';

export interface CameraRig {
  position: Vec3;
  target: Vec3;
  fov: number;
  near?: number;
  far?: number;
  rigMode?: CameraRigMode;
  followLayerId?: string;
  orbitSpeedDegPerSec?: number;
  dof?: CameraDofConfig;
  shake?: CameraShakeConfig;
  keyframes?: LayerKeyframe[];
}

export type LightType = 'ambient' | 'directional' | 'point';

export interface LightRig {
  id: string;
  type: LightType;
  color: string;
  intensity: number;
  position?: Vec3;
  castShadow?: boolean;
}

export type BlendMode = 'normal' | 'add' | 'screen' | 'multiply';

export type LayerKind = '2d' | '2.5d' | '2.7d' | '3d' | 'particles';

export interface BaseLayer {
  id: string;
  name: string;
  kind: LayerKind;
  parentId?: string;
  startSec: number;
  endSec: number;
  visible?: boolean;
  opacity?: number;
  blendMode?: BlendMode;
  castGroundShadow?: boolean;
  groundY?: number;
  transform: Transform3D;
  keyframes?: LayerKeyframe[];
  physics?: RigidBodyConfig;
}

export type Shape2DType = 'rect' | 'circle' | 'ring' | 'line' | 'polygon' | 'svgPath';

export interface Text2DConfig {
  content: string;
  fontFamily?: string;
  fontSize: number;
  fontWeight?: number;
  letterSpacing?: number;
  lineHeight?: number;
  align?: 'left' | 'center' | 'right';
  color: string;
  staggerBy?: 'none' | 'word' | 'char';
  staggerDelaySec?: number;
  staggerDurationSec?: number;
  staggerOffsetY?: number;
}

export interface Vector2DConfig {
  shape: Shape2DType;
  width?: number;
  height?: number;
  radius?: number;
  innerRadius?: number;
  sides?: number;
  points?: Vec2[];
  svgPath?: string;
  fill?: string;
  stroke?: string;
  strokeWidth?: number;
  cornerRadius?: number;
  sdfSoftness?: number;
}

export interface ChartDataPoint {
  label: string;
  value: number;
  color?: string;
}

export interface Chart2DConfig {
  type: 'bar' | 'line';
  data: ChartDataPoint[];
  animateProgress?: number;
  maxValue?: number;
  width?: number;
  height?: number;
  title?: string;
}

export interface CodeBlock2DConfig {
  language: string;
  code: string;
  highlightLines?: number[];
  revealProgress?: number;
  width?: number;
  height?: number;
  fontSize?: number;
}

export interface Layer2D extends BaseLayer {
  kind: '2d';
  text?: Text2DConfig;
  vector?: Vector2DConfig;
  chart?: Chart2DConfig;
  codeBlock?: CodeBlock2DConfig;
}

export interface GlassConfig {
  blur: number;
  tint: string;
  opacity: number;
  borderColor?: string;
  borderWidth?: number;
  bevelHighlight?: number;
}

export interface ShadowConfig {
  enabled: boolean;
  offsetX: number;
  offsetY: number;
  blur: number;
  color: string;
}

export interface Layer25D extends BaseLayer {
  kind: '2.5d';
  planeType: 'glassCard' | 'imagePlane' | 'hudPanel';
  width: number;
  height: number;
  cornerRadius?: number;
  parallaxFactor?: number;
  title?: string;
  subtitle?: string;
  metricValue?: string;
  metricLabel?: string;
  accentColor?: string;
  imageSrc?: string;
  glass?: GlassConfig;
  shadow?: ShadowConfig;
}

export type StickmanPose =
  | 'stand'
  | 'walk'
  | 'point'
  | 'wave'
  | 'shock'
  | 'celebrate'
  | 'drill';

export type StickmanExpression =
  | 'neutral'
  | 'happy'
  | 'serious'
  | 'worried'
  | 'shock';

export interface StickmanRigConfig {
  type: 'stickman';
  pose: StickmanPose;
  expression: StickmanExpression;
  vestColor?: string;
  helmetColor?: string;
  inkColor?: string;
  animSpeed?: number;
}

export interface Sprite27DConfig {
  label?: string;
  badgeColor?: string;
  svgPath?: string;
}

export interface Layer27D extends BaseLayer {
  kind: '2.7d';
  billboard: 'full' | 'cylindrical-y' | 'none';
  castGroundShadow?: boolean;
  groundY?: number;
  width?: number;
  height?: number;
  rig?: StickmanRigConfig;
  sprite?: Sprite27DConfig;
}

export type Mesh3DType =
  | 'icosahedron'
  | 'octahedron'
  | 'torusKnot'
  | 'torus'
  | 'cube'
  | 'sphere'
  | 'prismGrid'
  | 'cylinder'
  | 'cone'
  | 'capsule'
  | 'plane'
  | 'customMesh'
  | 'gltf';

export interface HeightNoiseConfig {
  amplitude: number;
  frequency: number;
  seed: number;
}

export interface Material3DConfig {
  color: string;
  metalness: number;
  roughness: number;
  emissive?: string;
  emissiveIntensity?: number;
  wireframe?: boolean;
  wireframeColor?: string;
}

export interface Layer3D extends BaseLayer {
  kind: '3d';
  meshType: Mesh3DType;
  gltfUrl?: string;
  radius?: number;
  radiusTop?: number;
  radiusBottom?: number;
  height?: number;
  radialSegments?: number;
  segments?: number;
  width?: number;
  depth?: number;
  subdivisionsX?: number;
  subdivisionsZ?: number;
  heightNoise?: HeightNoiseConfig;
  vertices?: Vec3[];
  indices?: number[];
  vertexColors?: string[];
  material: Material3DConfig;
}

export type ParticlePreset =
  | 'sparks'
  | 'smoke'
  | 'gas-plume'
  | 'confetti'
  | 'shockwave'
  | 'data-stream'
  | 'rain';

export interface ParticleLayer extends BaseLayer {
  kind: 'particles';
  preset: ParticlePreset;
  emitterPosition: Vec3;
  emitRate: number;
  maxParticles: number;
  lifetimeSec: number;
  colorStart: string;
  colorEnd: string;
  gravityScale?: number;
  wind?: Vec3;
  seed: number;
}

export type KinetaLayer = Layer2D | Layer25D | Layer27D | Layer3D | ParticleLayer;

export interface AudioMarker {
  timeSec: number;
  label: string;
  word?: string;
  intensity?: number;
}

export interface AudioTrack {
  id: string;
  name?: string;
  src?: string;
  startSec: number;
  volume?: number;
  bpm?: number;
  beatOffsetSec?: number;
  markers?: AudioMarker[];
}

export type WordEmphasis = 'normal' | 'highlight' | 'alert';

export interface WordTimelineItem {
  word: string;
  startSec: number;
  endSec: number;
  emphasis?: WordEmphasis;
}

export interface ReactiveBinding {
  source: 'beat' | 'wordPop';
  targetLayerId: string;
  property: 'scale' | 'opacity' | 'emissiveIntensity' | 'cameraShake';
  strength: number;
  decaySec?: number;
}

export type CaptionStyle = 'word-pop-stroke' | 'subtitle-rail' | 'editorial-box';

export interface CaptionsConfig {
  enabled?: boolean;
  style: CaptionStyle;
  positionY?: number;
  fontSize?: number;
  highlightColor?: string;
  alertColor?: string;
  wordTimeline?: WordTimelineItem[];
}

export interface FogConfig {
  enabled: boolean;
  color: string;
  near: number;
  far: number;
}

export interface BloomConfig {
  enabled: boolean;
  threshold: number;
  intensity: number;
}

export interface EnvironmentConfig {
  skyTopColor?: string;
  skyBottomColor?: string;
  fog?: FogConfig;
  bloom?: BloomConfig;
}

export interface KinetaScene {
  id: string;
  name: string;
  startSec: number;
  endSec: number;
  backgroundColor?: string;
  environment?: EnvironmentConfig;
  camera?: CameraRig;
  lights?: LightRig[];
  layers: KinetaLayer[];
}

export interface CanvasConfig {
  width: number;
  height: number;
  fps: number;
  durationSeconds: number;
  backgroundColor: string;
  shutterAngle?: number;
  motionBlurSamples?: number;
}

export interface ProjectMeta {
  title: string;
  author?: string;
  description?: string;
  seed?: number;
}

export interface KinetaProject {
  $schema?: string;
  version: '1.0';
  meta: ProjectMeta;
  canvas: CanvasConfig;
  camera: CameraRig;
  lights: LightRig[];
  environment?: EnvironmentConfig;
  physics?: PhysicsWorldConfig & { joints?: PhysicsJointConfig[] };
  audio?: AudioTrack[];
  audioTracks?: AudioTrack[];
  wordTimeline?: WordTimelineItem[];
  reactiveBindings?: ReactiveBinding[];
  captions?: CaptionsConfig;
  scenes: KinetaScene[];
}

export interface ValidationIssue {
  path: string;
  severity: 'error' | 'warning';
  message: string;
  suggestion: string;
}

export interface ValidationResult {
  valid: boolean;
  issues: ValidationIssue[];
}

export interface EvaluatedCamera {
  position: Vec3;
  target: Vec3;
  fov: number;
  near: number;
  far: number;
  dof: CameraDofConfig;
  shakeOffset: Vec3;
}

export interface EvaluatedGlyphState {
  text: string;
  index: number;
  progress: number;
  opacity: number;
  offsetY: number;
}

export interface EvaluatedParticle {
  id: number;
  position: Vec3;
  velocity: Vec3;
  ageNorm: number; // 0..1
  size: number;
  opacity: number;
  colorHex: string;
  rotationDeg: number;
}

export interface EvaluatedCaptionWord {
  word: string;
  active: boolean;
  popScale: number;
  emphasis: WordEmphasis;
}

export interface EvaluatedCaptionState {
  style: CaptionStyle;
  words: EvaluatedCaptionWord[];
  positionY: number;
  fontSize: number;
  highlightColor: string;
  alertColor: string;
}

export interface EvaluatedLayer {
  id: string;
  name: string;
  kind: LayerKind;
  layer: KinetaLayer;
  localTimeSec: number;
  normalizedTime: number;
  position: Vec3;
  rotation: Vec3;
  scale: Vec3;
  worldMatrix: number[]; // column-major 4x4 transform matrix (M_world = M_parent * M_local)
  opacity: number;
  blur: number;
  colorOverride?: string;
  emissiveIntensityOverride?: number;
  textReveal: number;
  glyphs?: EvaluatedGlyphState[];
  particles?: EvaluatedParticle[];
  chartProgress?: number;
  codeRevealProgress?: number;
  cameraDistance: number;
}

export interface EvaluatedEnvironment {
  skyTopColor: string;
  skyBottomColor: string;
  fog: FogConfig;
  bloom: BloomConfig;
}

export interface EvaluatedFrame {
  frameIndex: number;
  timeSec: number;
  fps: number;
  width: number;
  height: number;
  backgroundColor: string;
  environment: EvaluatedEnvironment;
  activeSceneId: string;
  activeSceneName: string;
  camera: EvaluatedCamera;
  lights: LightRig[];
  layers: EvaluatedLayer[];
  activeMarkers: Array<{ trackId: string; label: string; word?: string; intensity: number }>;
  activeCaption?: EvaluatedCaptionState;
  physicsHash?: string;
  contentHash: string;
}
