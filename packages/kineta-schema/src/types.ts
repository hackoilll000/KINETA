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

export type CharacterRigStyle = '2.7d-toon' | '3d-stylized' | 'stickman-3d';

export type CharacterRigExpression =
  | 'neutral'
  | 'happy'
  | 'excited'
  | 'thinking'
  | 'surprised'
  | 'sad'
  | 'serious'
  | 'worried'
  | 'shock';

export type CharacterRigPose =
  | 'idle'
  | 'stand'
  | 'walk'
  | 'wave'
  | 'point'
  | 'celebrate'
  | 'shrug'
  | 'typing'
  | 'shock'
  | 'drill';

export type CharacterRigAccessory =
  | 'glasses'
  | 'hat'
  | 'headphones'
  | 'microphone'
  | 'laptop'
  | 'coffeeMug'
  | 'helmet'
  | 'badge';

export type VisemeType = 'closed' | 'ah' | 'oh' | 'ee';

export interface KeyframePropertyMap {
  position?: Vec3;
  rotation?: Vec3;
  scale?: Vec3;
  opacity?: number;
  blur?: number;
  color?: string;
  emissiveIntensity?: number;
  textReveal?: number; // 0..1 progress override
  trimStart?: number; // 0..1 vector stroke start
  trimEnd?: number; // 0..1 vector stroke end
  trimOffset?: number; // -1..1 offset
  morphProgress?: number; // 0..1 SVG path morph
  blendshapes?: Record<string, number>;
  fov?: number;
  focalDistance?: number;
  focusDistance?: number;
  aperture?: number;
  target?: Vec3;
  expression?: CharacterRigExpression;
  pose?: CharacterRigPose;
  mouthOpen?: number;
}

export interface LayerKeyframe {
  timeSec: number;
  easing?: EasingSpec;
  properties: KeyframePropertyMap;
}

export interface CameraDofConfig {
  enabled: boolean;
  focalDistance: number;
  focusDistance?: number;
  aperture: number;
  maxBlur: number;
  maxBlurRadius?: number;
}

export interface MotionBlurConfig {
  enabled?: boolean;
  shutterAngle?: number;
  samples?: number;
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
  depthOfField?: Partial<CameraDofConfig>;
  motionBlur?: MotionBlurConfig;
  shake?: CameraShakeConfig;
  keyframes?: LayerKeyframe[];
}

export type LightType = 'ambient' | 'directional' | 'point' | 'spot' | 'hemisphere';

export interface LightRig {
  id: string;
  type: LightType;
  color: string;
  groundColor?: string;
  intensity: number;
  position?: Vec3;
  direction?: Vec3;
  castShadow?: boolean;
  spotAngleDeg?: number;
  spotPenumbra?: number;
  shadowBias?: number;
  shadowMapSize?: number;
}

export type BlendMode = 'normal' | 'add' | 'screen' | 'multiply';

export type LayerKind =
  | '2d'
  | '2.5d'
  | '2.7d'
  | '3d'
  | 'particles'
  | 'volume'
  | 'characterRig'
  | 'video';

export interface LayerMaskConfig {
  targetLayerId: string;
  mode: 'alpha' | 'alphaInverted' | 'luma';
}

export interface BaseLayer {
  id: string;
  name: string;
  kind: LayerKind;
  type?: LayerKind;
  parentId?: string;
  mask?: LayerMaskConfig;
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
  fontPath?: string;
  fontSize: number;
  fontWeight?: number;
  letterSpacing?: number;
  lineHeight?: number;
  align?: 'left' | 'center' | 'right';
  color: string;
  strokeColor?: string;
  strokeWidth?: number;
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
  morphToSvgPath?: string;
  morphProgress?: number;
  trimStart?: number;
  trimEnd?: number;
  trimOffset?: number;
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
  fit?: 'cover' | 'contain' | 'fill';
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

export interface SkeletonBoneConfig {
  id: string;
  parentId?: string;
  position: Vec3;
  rotation?: Vec3;
  length: number;
  radius?: number;
  color?: string;
}

export interface IkTargetConfig {
  endBoneId: string;
  chainLength: number;
  targetPosition: Vec3;
  poleVector?: Vec3;
  solver?: 'twoBone' | 'fabrik';
  keyframes?: LayerKeyframe[];
}

export interface SkeletonConfig {
  bones: SkeletonBoneConfig[];
  ikTargets?: IkTargetConfig[];
}

export interface SkinWeightEntry {
  joints: [number, number, number, number];
  weights: [number, number, number, number];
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
  skeleton?: SkeletonConfig;
  blendshapes?: Record<string, number>;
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
  | 'cloth'
  | 'instanced'
  | 'customMesh'
  | 'gltf';

export interface HeightNoiseConfig {
  amplitude: number;
  frequency: number;
  seed: number;
}

export type ShadingModel = 'pbr' | 'cel' | 'unlit' | 'glass' | 'water';

export type ProceduralTextureType =
  | 'perlin'
  | 'worley'
  | 'wood'
  | 'marble'
  | 'brick'
  | 'waterRipple'
  | 'grid'
  | 'parchment'
  | 'concrete'
  | 'fabric'
  | 'brushedMetal'
  | 'grass';

export interface ProceduralTextureConfig {
  type: ProceduralTextureType;
  scale?: number;
  octaves?: number;
  colorA?: string;
  colorB?: string;
  bumpStrength?: number;
  uvScale?: number | Vec2;
  speed?: number;
  seed?: number;
}

export interface Material3DConfig {
  color: string;
  metalness: number;
  roughness: number;
  emissive?: string;
  emissiveIntensity?: number;
  wireframe?: boolean;
  wireframeColor?: string;
  shadingModel?: ShadingModel;
  celBands?: number;
  outlineWidth?: number;
  outlineColor?: string;
  rimColor?: string;
  rimPower?: number;
  rimIntensity?: number;
  subsurfaceColor?: string;
  subsurfaceIntensity?: number;
  ior?: number;
  transmission?: number;
  albedoMap?: string;
  uvScale?: number | Vec2;
  bumpStrength?: number;
  proceduralTexture?: ProceduralTextureConfig | ProceduralTextureType;
}

export interface ClothConfig {
  rows: number;
  cols: number;
  spacing: number;
  pinIndices: number[];
  stiffness: number;
  wind: Vec3;
  turbulence: number;
  damping: number;
  seed: number;
}

export interface FractureConfig {
  triggerTimeSec: number;
  shards: number;
  impulseStrength: number;
  seed: number;
}

export interface InstancedScatterConfig {
  baseMesh: Exclude<Mesh3DType, 'instanced' | 'cloth' | 'customMesh' | 'gltf'>;
  count: number;
  areaSize: Vec3;
  scaleRange?: Vec2;
  rotationJitterDeg?: Vec3;
  terrainLayerId?: string;
  windSway?: number;
  seed: number;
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
  uvs?: Vec2[];
  vertexColors?: string[];
  cloth?: ClothConfig;
  fracture?: FractureConfig;
  instanced?: InstancedScatterConfig;
  skeleton?: SkeletonConfig;
  blendshapes?: Record<string, number>;
  skinWeights?: SkinWeightEntry[];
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
  mode?: 'points' | 'volumetricGrid';
  gridSize?: number;
  boundsSize?: Vec3;
  buoyancy?: number;
  vorticity?: number;
  dissipation?: number;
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

export type VolumePreset = 'steam' | 'smoke' | 'fire' | 'clouds' | 'magic-aura';

export interface VolumeLayer extends BaseLayer {
  kind: 'volume';
  preset: VolumePreset;
  gridSize?: number;
  boundsSize?: Vec3;
  nozzlePosition?: Vec3;
  nozzleRadius?: number;
  velocity?: Vec3;
  buoyancy?: number;
  vorticity?: number;
  dissipation?: number;
  temperature?: number;
  colorCore?: string;
  colorMid?: string;
  colorSmoke?: string;
  seed: number;
}

export interface CharacterRigPalette {
  skin?: string;
  hair?: string;
  outfit?: string;
  accent?: string;
  ink?: string;
}

export interface CharacterRigLayer extends BaseLayer {
  kind: 'characterRig';
  style: CharacterRigStyle;
  palette?: CharacterRigPalette;
  expression?: CharacterRigExpression;
  pose?: CharacterRigPose;
  accessories?: CharacterRigAccessory[];
  autoBlink?: boolean;
  lipSyncTrackId?: string;
  mouthOpen?: number;
  squashStretch?: boolean | number;
  width?: number;
  height?: number;
  seed?: number;
  skeleton?: SkeletonConfig;
  blendshapes?: Record<string, number>;
}

export interface VideoChromaKeyConfig {
  enabled?: boolean;
  color: string;
  similarity?: number;
  smoothness?: number;
}

export interface VideoTrackMatteConfig {
  mode: 'alpha' | 'alphaInverted' | 'luma';
  matteLayerId?: string;
}

export interface VideoLayer extends BaseLayer {
  kind: 'video';
  src: string;
  trimStart?: number;
  trimEnd?: number;
  playbackRate?: number;
  loop?: boolean;
  chromaKey?: VideoChromaKeyConfig;
  trackMatte?: VideoTrackMatteConfig;
  width?: number;
  height?: number;
  renderAs3DQuad?: boolean;
}

export type KinetaLayer =
  | Layer2D
  | Layer25D
  | Layer27D
  | Layer3D
  | ParticleLayer
  | VolumeLayer
  | CharacterRigLayer
  | VideoLayer;

export interface AudioMarker {
  timeSec: number;
  label: string;
  word?: string;
  intensity?: number;
}

export type AudioMasterPreset = 'none' | 'shorts-punchy' | 'podcast-clean' | 'cinema-warm';

export interface AudioTrack {
  id: string;
  name?: string;
  src?: string;
  startSec: number;
  volume?: number;
  bpm?: number;
  beatOffsetSec?: number;
  fadeInSec?: number;
  fadeOutSec?: number;
  trimStartSec?: number;
  trimEndSec?: number;
  duckUnderTrackId?: string;
  duckDb?: number;
  reverb?: number;
  masterPreset?: AudioMasterPreset;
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
  source: 'beat' | 'wordPop' | 'audioRms';
  trackId?: string;
  targetLayerId: string;
  property: 'scale' | 'scaleY' | 'opacity' | 'emissiveIntensity' | 'cameraShake' | 'mouthOpen';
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

export interface GodRaysConfig {
  enabled: boolean;
  intensity: number;
  decay: number;
  density: number;
  samples?: number;
}

export interface ReflectionsConfig {
  enabled: boolean;
  planeY?: number;
  intensity: number;
  roughness?: number;
}

export interface SsaoConfig {
  enabled: boolean;
  radius?: number;
  intensity?: number;
  bias?: number;
  samples?: number;
  seed?: number;
}

export interface ColorGradeConfig {
  shadowsRgb?: Vec3;
  midtonesRgb?: Vec3;
  highlightsRgb?: Vec3;
}

export interface PostProcessConfig {
  toneMapping?: 'none' | 'aces' | 'reinhard';
  exposure?: number;
  contrast?: number;
  saturation?: number;
  chromaticAberration?: number;
  vignette?: number;
  filmGrain?: number;
  letterboxAspect?: number;
  colorGrade?: ColorGradeConfig;
}

export interface EnvironmentConfig {
  skyTopColor?: string;
  skyBottomColor?: string;
  sunDirection?: Vec3;
  sunColor?: string;
  fog?: FogConfig;
  bloom?: BloomConfig;
  godRays?: GodRaysConfig;
  reflections?: ReflectionsConfig;
  ssao?: SsaoConfig;
  postProcess?: PostProcessConfig;
}

export interface TimeRemapFreezeFrame {
  timeSec: number;
  durationSec: number;
}

export interface TimeRemapSpeedPoint {
  timeSec: number;
  speed: number;
}

export interface TimeRemapConfig {
  freezeFrames?: TimeRemapFreezeFrame[];
  speedCurve?: TimeRemapSpeedPoint[];
}

export type SceneTransitionType =
  | 'cut'
  | 'crossDissolve'
  | 'whipPan'
  | 'zoomThrough'
  | 'lumaWipe'
  | 'flashCut'
  | 'glitchCut';

export type TransitionDirection = 'left' | 'right' | 'up' | 'down';

export interface SceneTransitionConfig {
  type: SceneTransitionType;
  durationSeconds?: number;
  durationSec?: number;
  direction?: TransitionDirection;
  easing?: EasingSpec;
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
  timeRemap?: TimeRemapConfig;
  transitionOut?: SceneTransitionConfig;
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
  depthOfField?: Partial<CameraDofConfig>;
  motionBlur?: MotionBlurConfig;
  audioMasterPreset?: AudioMasterPreset;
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

export interface EvaluatedBoneState {
  id: string;
  parentId?: string;
  worldHead: Vec3;
  worldTail: Vec3;
  radius: number;
  color: string;
  worldMatrix: number[];
}

export interface EvaluatedVolumeVoxel {
  position: Vec3;
  radius: number;
  density: number;
  temperature: number;
  colorHex: string;
  opacity: number;
}

export interface EvaluatedCharacterRigState {
  style: CharacterRigStyle;
  expression: CharacterRigExpression;
  pose: CharacterRigPose;
  palette: Required<CharacterRigPalette>;
  accessories: CharacterRigAccessory[];
  blinkAmount: number; // 0 = open, 1 = closed
  mouthViseme: VisemeType;
  mouthOpen: number; // 0..1
  squashScale: Vec3;
  headLocalOffset: Vec3;
  headRadius: number;
}

export interface EvaluatedTransitionState {
  type: SceneTransitionType;
  progress: number; // 0..1
  easedProgress: number; // 0..1
  direction: TransitionDirection;
  outgoingSceneIndex: number;
  incomingSceneIndex: number;
  outgoingSceneId: string;
  incomingSceneId: string;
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
  trimStart?: number;
  trimEnd?: number;
  trimOffset?: number;
  morphProgress?: number;
  blendshapes?: Record<string, number>;
  glyphs?: EvaluatedGlyphState[];
  particles?: EvaluatedParticle[];
  evaluatedBones?: EvaluatedBoneState[];
  volumeVoxels?: EvaluatedVolumeVoxel[];
  volumeHash?: string;
  characterState?: EvaluatedCharacterRigState;
  videoSourceTimeSec?: number;
  chartProgress?: number;
  codeRevealProgress?: number;
  cameraDistance: number;
}

export interface EvaluatedEnvironment {
  skyTopColor: string;
  skyBottomColor: string;
  sunDirection: Vec3;
  sunColor: string;
  fog: FogConfig;
  bloom: BloomConfig;
  godRays: GodRaysConfig;
  reflections: ReflectionsConfig;
  ssao?: SsaoConfig;
  postProcess: PostProcessConfig;
}

export type RenderPassMode = 'beauty' | 'depth' | 'normal' | 'wireframe' | 'silhouette';

export interface EvaluatedFrame {
  frameIndex: number;
  timeSec: number;
  remappedTimeSec?: number;
  fps: number;
  width: number;
  height: number;
  backgroundColor: string;
  environment: EvaluatedEnvironment;
  activeSceneId: string;
  activeSceneName: string;
  activeSceneIndex?: number;
  camera: EvaluatedCamera;
  motionBlur?: MotionBlurConfig;
  activeTransition?: EvaluatedTransitionState;
  lights: LightRig[];
  layers: EvaluatedLayer[];
  activeMarkers: Array<{ trackId: string; label: string; word?: string; intensity: number }>;
  activeCaption?: EvaluatedCaptionState;
  physicsHash?: string;
  contentHash: string;
}
