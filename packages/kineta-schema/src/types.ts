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

export interface CameraRig {
  position: Vec3;
  target: Vec3;
  fov: number;
  near?: number;
  far?: number;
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

export interface BaseLayer {
  id: string;
  name: string;
  kind: '2d' | '2.5d' | '3d';
  startSec: number;
  endSec: number;
  visible?: boolean;
  opacity?: number;
  blendMode?: BlendMode;
  transform: Transform3D;
  keyframes?: LayerKeyframe[];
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

export interface Layer2D extends BaseLayer {
  kind: '2d';
  text?: Text2DConfig;
  vector?: Vector2DConfig;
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

export type Mesh3DType =
  | 'icosahedron'
  | 'octahedron'
  | 'torusKnot'
  | 'torus'
  | 'cube'
  | 'sphere'
  | 'prismGrid'
  | 'gltf';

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
  segments?: number;
  material: Material3DConfig;
}

export type KinetaLayer = Layer2D | Layer25D | Layer3D;

export interface AudioMarker {
  timeSec: number;
  label: string;
  word?: string;
  intensity?: number;
}

export interface AudioTrack {
  id: string;
  name: string;
  src?: string;
  startSec: number;
  volume?: number;
  bpm?: number;
  markers?: AudioMarker[];
}

export interface KinetaScene {
  id: string;
  name: string;
  startSec: number;
  endSec: number;
  backgroundColor?: string;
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
  shutterAngle?: number; // 0..360 degrees (180 = standard cinematic blur)
  motionBlurSamples?: number; // 1..16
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
  audio?: AudioTrack[];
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

export interface EvaluatedLayer {
  id: string;
  name: string;
  kind: '2d' | '2.5d' | '3d';
  layer: KinetaLayer;
  localTimeSec: number;
  normalizedTime: number;
  position: Vec3;
  rotation: Vec3;
  scale: Vec3;
  opacity: number;
  blur: number;
  colorOverride?: string;
  emissiveIntensityOverride?: number;
  textReveal: number;
  glyphs?: EvaluatedGlyphState[];
  cameraDistance: number;
}

export interface EvaluatedFrame {
  frameIndex: number;
  timeSec: number;
  fps: number;
  width: number;
  height: number;
  backgroundColor: string;
  activeSceneId: string;
  activeSceneName: string;
  camera: EvaluatedCamera;
  lights: LightRig[];
  layers: EvaluatedLayer[];
  activeMarkers: Array<{ trackId: string; label: string; word?: string; intensity: number }>;
  contentHash: string;
}
