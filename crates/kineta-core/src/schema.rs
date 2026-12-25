#![allow(dead_code)]
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub type Vec3 = [f64; 3];

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum EasingSpec {
    Preset(String),
    Config(EasingObject),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum EasingObject {
    CubicBezier {
        points: [f64; 4],
    },
    Spring {
        mass: f64,
        stiffness: f64,
        damping: f64,
        #[serde(default)]
        velocity: f64,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct KeyframeProperties {
    pub position: Option<Vec3>,
    pub rotation: Option<Vec3>,
    pub scale: Option<Vec3>,
    pub opacity: Option<f64>,
    pub blur: Option<f64>,
    #[serde(rename = "emissiveIntensity")]
    pub emissive_intensity: Option<f64>,
    #[serde(rename = "textReveal")]
    pub text_reveal: Option<f64>,
    #[serde(rename = "trimStart")]
    pub trim_start: Option<f64>,
    #[serde(rename = "trimEnd")]
    pub trim_end: Option<f64>,
    #[serde(rename = "trimOffset")]
    pub trim_offset: Option<f64>,
    #[serde(rename = "morphProgress")]
    pub morph_progress: Option<f64>,
    pub fov: Option<f64>,
    #[serde(rename = "focalDistance")]
    pub focal_distance: Option<f64>,
    #[serde(rename = "focusDistance")]
    pub focus_distance: Option<f64>,
    pub aperture: Option<f64>,
    pub target: Option<Vec3>,
    pub expression: Option<String>,
    pub pose: Option<String>,
    #[serde(rename = "mouthOpen")]
    pub mouth_open: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LayerKeyframe {
    #[serde(rename = "timeSec")]
    pub time_sec: f64,
    pub easing: Option<EasingSpec>,
    pub properties: KeyframeProperties,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Transform3D {
    pub position: Vec3,
    pub rotation: Vec3,
    pub scale: Vec3,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CameraDof {
    pub enabled: bool,
    #[serde(rename = "focalDistance")]
    pub focal_distance: f64,
    pub aperture: f64,
    #[serde(rename = "maxBlur")]
    pub max_blur: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CameraShake {
    pub enabled: bool,
    pub amplitude: f64,
    pub frequency: f64,
    pub seed: i64,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct MotionBlurConfig {
    pub enabled: Option<bool>,
    #[serde(rename = "shutterAngle")]
    pub shutter_angle: Option<f64>,
    pub samples: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CameraRig {
    pub position: Vec3,
    pub target: Vec3,
    pub fov: f64,
    #[serde(default = "default_near")]
    pub near: f64,
    #[serde(default = "default_far")]
    pub far: f64,
    #[serde(rename = "rigMode")]
    pub rig_mode: Option<String>,
    #[serde(rename = "followLayerId")]
    pub follow_layer_id: Option<String>,
    #[serde(rename = "orbitSpeedDegPerSec")]
    pub orbit_speed_deg_per_sec: Option<f64>,
    pub dof: Option<CameraDof>,
    #[serde(rename = "depthOfField")]
    pub depth_of_field: Option<CameraDof>,
    #[serde(rename = "motionBlur")]
    pub motion_blur: Option<MotionBlurConfig>,
    pub shake: Option<CameraShake>,
    pub keyframes: Option<Vec<LayerKeyframe>>,
}

fn default_near() -> f64 {
    10.0
}
fn default_far() -> f64 {
    8000.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LightRig {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub color: String,
    #[serde(rename = "groundColor")]
    pub ground_color: Option<String>,
    pub intensity: f64,
    pub position: Option<Vec3>,
    pub direction: Option<Vec3>,
    #[serde(rename = "castShadow")]
    pub cast_shadow: Option<bool>,
    #[serde(rename = "spotAngleDeg")]
    pub spot_angle_deg: Option<f64>,
    #[serde(rename = "spotPenumbra")]
    pub spot_penumbra: Option<f64>,
    #[serde(rename = "shadowBias")]
    pub shadow_bias: Option<f64>,
    #[serde(rename = "shadowMapSize")]
    pub shadow_map_size: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProceduralTextureConfig {
    #[serde(rename = "type")]
    pub tex_type: String,
    pub scale: Option<f64>,
    pub octaves: Option<u32>,
    #[serde(rename = "colorA")]
    pub color_a: Option<String>,
    #[serde(rename = "colorB")]
    pub color_b: Option<String>,
    #[serde(rename = "bumpStrength")]
    pub bump_strength: Option<f64>,
    pub speed: Option<f64>,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ProceduralTextureSpec {
    Preset(String),
    Config(ProceduralTextureConfig),
}

impl ProceduralTextureSpec {
    pub fn as_config(&self) -> ProceduralTextureConfig {
        match self {
            ProceduralTextureSpec::Preset(name) => ProceduralTextureConfig {
                tex_type: name.clone(),
                scale: Some(0.05),
                octaves: Some(3),
                color_a: Some("#262B36".to_string()),
                color_b: Some("#B0B9C8".to_string()),
                bump_strength: Some(0.25),
                speed: Some(0.0),
                seed: Some(11),
            },
            ProceduralTextureSpec::Config(c) => c.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Material3D {
    pub color: String,
    pub metalness: f64,
    pub roughness: f64,
    pub emissive: Option<String>,
    #[serde(rename = "emissiveIntensity")]
    pub emissive_intensity: Option<f64>,
    #[serde(default)]
    pub wireframe: bool,
    #[serde(rename = "wireframeColor")]
    pub wireframe_color: Option<String>,
    #[serde(rename = "shadingModel")]
    pub shading_model: Option<String>,
    #[serde(rename = "celBands")]
    pub cel_bands: Option<u32>,
    #[serde(rename = "outlineWidth")]
    pub outline_width: Option<f64>,
    #[serde(rename = "outlineColor")]
    pub outline_color: Option<String>,
    #[serde(rename = "rimColor")]
    pub rim_color: Option<String>,
    #[serde(rename = "rimPower")]
    pub rim_power: Option<f64>,
    #[serde(rename = "rimIntensity")]
    pub rim_intensity: Option<f64>,
    #[serde(rename = "subsurfaceColor")]
    pub subsurface_color: Option<String>,
    #[serde(rename = "subsurfaceIntensity")]
    pub subsurface_intensity: Option<f64>,
    pub ior: Option<f64>,
    pub transmission: Option<f64>,
    #[serde(rename = "albedoMap")]
    pub albedo_map: Option<String>,
    #[serde(rename = "bumpStrength")]
    pub bump_strength: Option<f64>,
    #[serde(rename = "proceduralTexture")]
    pub procedural_texture: Option<ProceduralTextureSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Text2DConfig {
    pub content: String,
    #[serde(rename = "fontFamily")]
    pub font_family: Option<String>,
    #[serde(rename = "fontPath")]
    pub font_path: Option<String>,
    #[serde(rename = "fontSize")]
    pub font_size: f64,
    pub color: String,
    #[serde(rename = "strokeColor")]
    pub stroke_color: Option<String>,
    #[serde(rename = "strokeWidth")]
    pub stroke_width: Option<f64>,
    pub align: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Vector2DConfig {
    pub shape: String,
    pub radius: Option<f64>,
    #[serde(rename = "innerRadius")]
    pub inner_radius: Option<f64>,
    pub sides: Option<u32>,
    pub points: Option<Vec<[f64; 2]>>,
    #[serde(rename = "svgPath")]
    pub svg_path: Option<String>,
    #[serde(rename = "morphToSvgPath")]
    pub morph_to_svg_path: Option<String>,
    #[serde(rename = "morphProgress")]
    pub morph_progress: Option<f64>,
    #[serde(rename = "trimStart")]
    pub trim_start: Option<f64>,
    #[serde(rename = "trimEnd")]
    pub trim_end: Option<f64>,
    #[serde(rename = "trimOffset")]
    pub trim_offset: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub fill: Option<String>,
    pub stroke: Option<String>,
    #[serde(rename = "strokeWidth")]
    pub stroke_width: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChartDataPoint {
    pub label: String,
    pub value: f64,
    pub color: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Chart2DConfig {
    #[serde(rename = "type")]
    pub chart_type: String,
    pub data: Vec<ChartDataPoint>,
    #[serde(rename = "animateProgress")]
    pub animate_progress: Option<f64>,
    #[serde(rename = "maxValue")]
    pub max_value: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub title: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StickmanRigConfig {
    #[serde(rename = "type")]
    pub rig_type: String,
    pub pose: String,
    pub expression: String,
    #[serde(rename = "vestColor")]
    pub vest_color: Option<String>,
    #[serde(rename = "helmetColor")]
    pub helmet_color: Option<String>,
    #[serde(rename = "inkColor")]
    pub ink_color: Option<String>,
    #[serde(rename = "animSpeed")]
    pub anim_speed: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Sprite27DConfig {
    pub label: Option<String>,
    #[serde(rename = "badgeColor")]
    pub badge_color: Option<String>,
    #[serde(rename = "svgPath")]
    pub svg_path: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SkeletonBoneConfig {
    pub id: String,
    #[serde(rename = "parentId")]
    pub parent_id: Option<String>,
    pub position: Vec3,
    pub rotation: Option<Vec3>,
    pub length: f64,
    pub radius: Option<f64>,
    pub color: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct IkTargetConfig {
    #[serde(rename = "endBoneId")]
    pub end_bone_id: String,
    #[serde(rename = "chainLength")]
    pub chain_length: usize,
    #[serde(rename = "targetPosition")]
    pub target_position: Vec3,
    #[serde(rename = "poleVector")]
    pub pole_vector: Option<Vec3>,
    pub solver: Option<String>,
    pub keyframes: Option<Vec<LayerKeyframe>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SkeletonConfig {
    pub bones: Vec<SkeletonBoneConfig>,
    #[serde(rename = "ikTargets")]
    pub ik_targets: Option<Vec<IkTargetConfig>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ClothConfig {
    pub rows: usize,
    pub cols: usize,
    pub spacing: f64,
    #[serde(rename = "pinIndices")]
    pub pin_indices: Vec<usize>,
    pub stiffness: f64,
    pub wind: Vec3,
    pub turbulence: f64,
    pub damping: f64,
    pub seed: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FractureConfig {
    #[serde(rename = "triggerTimeSec")]
    pub trigger_time_sec: f64,
    pub shards: usize,
    #[serde(rename = "impulseStrength")]
    pub impulse_strength: f64,
    pub seed: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InstancedScatterConfig {
    #[serde(rename = "baseMesh")]
    pub base_mesh: String,
    pub count: usize,
    #[serde(rename = "areaSize")]
    pub area_size: Vec3,
    #[serde(rename = "scaleRange")]
    pub scale_range: Option<[f64; 2]>,
    #[serde(rename = "rotationJitterDeg")]
    pub rotation_jitter_deg: Option<Vec3>,
    #[serde(rename = "terrainLayerId")]
    pub terrain_layer_id: Option<String>,
    #[serde(rename = "windSway")]
    pub wind_sway: Option<f64>,
    pub seed: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LayerMaskConfig {
    #[serde(rename = "targetLayerId")]
    pub target_layer_id: String,
    pub mode: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RigidBodyConfig {
    #[serde(rename = "bodyType")]
    pub body_type: String,
    pub mass: f64,
    pub collider: Option<String>,
    pub velocity: Option<Vec3>,
    #[serde(rename = "angularVelocity")]
    pub angular_velocity: Option<Vec3>,
    pub restitution: Option<f64>,
    pub friction: Option<f64>,
    pub radius: Option<f64>,
    #[serde(rename = "halfExtents")]
    pub half_extents: Option<Vec3>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum JointAxis {
    Named(String),
    Vector(Vec3),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PhysicsJointConfig {
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub joint_type: String,
    #[serde(rename = "bodyA")]
    pub body_a: String,
    #[serde(rename = "bodyB")]
    pub body_b: Option<String>,
    pub anchor: Option<Vec3>,
    pub pivot: Option<Vec3>,
    pub axis: Option<JointAxis>,
    #[serde(rename = "restLength")]
    pub rest_length: Option<f64>,
    pub length: Option<f64>,
    pub stiffness: Option<f64>,
    pub damping: Option<f64>,
    pub ratio: Option<f64>,
    #[serde(rename = "angularMotorSpeed")]
    pub angular_motor_speed: Option<f64>,
    pub stroke: Option<f64>,
    #[serde(rename = "frequencyHz")]
    pub frequency_hz: Option<f64>,
    pub phase: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PhysicsWorldConfig {
    pub enabled: bool,
    pub gravity: Vec3,
    #[serde(rename = "airDrag")]
    pub air_drag: Option<f64>,
    pub substeps: Option<u32>,
    #[serde(rename = "floorY")]
    pub floor_y: Option<f64>,
    pub restitution: Option<f64>,
    pub seed: Option<i64>,
    pub joints: Option<Vec<PhysicsJointConfig>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HeightNoiseConfig {
    pub amplitude: f64,
    pub frequency: f64,
    pub seed: i64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FogConfig {
    pub enabled: bool,
    pub color: String,
    pub near: f64,
    pub far: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BloomConfig {
    pub enabled: bool,
    pub threshold: f64,
    pub intensity: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GodRaysConfig {
    pub enabled: bool,
    pub intensity: f64,
    pub decay: f64,
    pub density: f64,
    pub samples: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReflectionsConfig {
    pub enabled: bool,
    #[serde(rename = "planeY")]
    pub plane_y: Option<f64>,
    pub intensity: f64,
    pub roughness: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ColorGradeConfig {
    #[serde(rename = "shadowsRgb")]
    pub shadows_rgb: Option<Vec3>,
    #[serde(rename = "midtonesRgb")]
    pub midtones_rgb: Option<Vec3>,
    #[serde(rename = "highlightsRgb")]
    pub highlights_rgb: Option<Vec3>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct PostProcessConfig {
    #[serde(rename = "toneMapping")]
    pub tone_mapping: Option<String>,
    pub exposure: Option<f64>,
    pub contrast: Option<f64>,
    pub saturation: Option<f64>,
    #[serde(rename = "chromaticAberration")]
    pub chromatic_aberration: Option<f64>,
    pub vignette: Option<f64>,
    #[serde(rename = "filmGrain")]
    pub film_grain: Option<f64>,
    #[serde(rename = "letterboxAspect")]
    pub letterbox_aspect: Option<f64>,
    #[serde(rename = "colorGrade")]
    pub color_grade: Option<ColorGradeConfig>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct SsaoConfig {
    pub enabled: bool,
    pub radius: Option<f64>,
    pub intensity: Option<f64>,
    pub bias: Option<f64>,
    pub samples: Option<u32>,
    pub seed: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EnvironmentConfig {
    #[serde(rename = "skyTopColor")]
    pub sky_top_color: Option<String>,
    #[serde(rename = "skyBottomColor")]
    pub sky_bottom_color: Option<String>,
    #[serde(rename = "sunDirection")]
    pub sun_direction: Option<Vec3>,
    #[serde(rename = "sunColor")]
    pub sun_color: Option<String>,
    pub fog: Option<FogConfig>,
    pub bloom: Option<BloomConfig>,
    #[serde(rename = "godRays")]
    pub god_rays: Option<GodRaysConfig>,
    pub reflections: Option<ReflectionsConfig>,
    pub ssao: Option<SsaoConfig>,
    #[serde(rename = "postProcess")]
    pub post_process: Option<PostProcessConfig>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WordTimelineItem {
    pub word: String,
    #[serde(rename = "startSec")]
    pub start_sec: f64,
    #[serde(rename = "endSec")]
    pub end_sec: f64,
    pub emphasis: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CaptionsConfig {
    pub enabled: Option<bool>,
    pub style: String,
    #[serde(rename = "positionY")]
    pub position_y: Option<f64>,
    #[serde(rename = "fontSize")]
    pub font_size: Option<f64>,
    #[serde(rename = "highlightColor")]
    pub highlight_color: Option<String>,
    #[serde(rename = "alertColor")]
    pub alert_color: Option<String>,
    #[serde(rename = "wordTimeline")]
    pub word_timeline: Option<Vec<WordTimelineItem>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioTrack {
    pub id: String,
    pub name: Option<String>,
    pub src: Option<String>,
    #[serde(rename = "startSec", default)]
    pub start_sec: f64,
    pub volume: Option<f64>,
    pub bpm: Option<f64>,
    #[serde(rename = "fadeInSec")]
    pub fade_in_sec: Option<f64>,
    #[serde(rename = "fadeOutSec")]
    pub fade_out_sec: Option<f64>,
    #[serde(rename = "trimStartSec")]
    pub trim_start_sec: Option<f64>,
    #[serde(rename = "trimEndSec")]
    pub trim_end_sec: Option<f64>,
    #[serde(rename = "duckUnderTrackId")]
    pub duck_under_track_id: Option<String>,
    #[serde(rename = "duckDb")]
    pub duck_db: Option<f64>,
    pub reverb: Option<f64>,
    #[serde(rename = "masterPreset")]
    pub master_preset: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TimeRemapFreezeFrame {
    #[serde(rename = "timeSec")]
    pub time_sec: f64,
    #[serde(rename = "durationSec")]
    pub duration_sec: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TimeRemapSpeedPoint {
    #[serde(rename = "timeSec")]
    pub time_sec: f64,
    pub speed: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TimeRemapConfig {
    #[serde(rename = "freezeFrames")]
    pub freeze_frames: Option<Vec<TimeRemapFreezeFrame>>,
    #[serde(rename = "speedCurve")]
    pub speed_curve: Option<Vec<TimeRemapSpeedPoint>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SceneTransitionConfig {
    #[serde(rename = "type")]
    pub transition_type: String,
    #[serde(rename = "durationSeconds")]
    pub duration_seconds: Option<f64>,
    #[serde(rename = "durationSec")]
    pub duration_sec: Option<f64>,
    pub direction: Option<String>,
    pub easing: Option<EasingSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct CharacterRigPalette {
    pub skin: Option<String>,
    pub hair: Option<String>,
    pub outfit: Option<String>,
    pub accent: Option<String>,
    pub ink: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct VideoChromaKeyConfig {
    pub enabled: Option<bool>,
    pub color: Option<String>,
    pub similarity: Option<f64>,
    pub smoothness: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct VideoTrackMatteConfig {
    pub mode: String,
    #[serde(rename = "matteLayerId")]
    pub matte_layer_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Layer {
    pub id: String,
    pub name: String,
    #[serde(default, alias = "type")]
    pub kind: String,
    #[serde(rename = "parentId")]
    pub parent_id: Option<String>,
    pub mask: Option<LayerMaskConfig>,
    #[serde(rename = "startSec")]
    pub start_sec: f64,
    #[serde(rename = "endSec")]
    pub end_sec: f64,
    pub visible: Option<bool>,
    pub opacity: Option<f64>,
    pub transform: Transform3D,
    pub keyframes: Option<Vec<LayerKeyframe>>,
    pub physics: Option<RigidBodyConfig>,
    pub text: Option<Text2DConfig>,
    pub vector: Option<Vector2DConfig>,
    pub chart: Option<Chart2DConfig>,
    #[serde(rename = "meshType")]
    pub mesh_type: Option<String>,
    #[serde(rename = "gltfUrl")]
    pub gltf_url: Option<String>,
    pub radius: Option<f64>,
    #[serde(rename = "radiusTop")]
    pub radius_top: Option<f64>,
    #[serde(rename = "radiusBottom")]
    pub radius_bottom: Option<f64>,
    #[serde(rename = "radialSegments")]
    pub radial_segments: Option<u32>,
    pub segments: Option<u32>,
    pub depth: Option<f64>,
    #[serde(rename = "subdivisionsX")]
    pub subdivisions_x: Option<u32>,
    #[serde(rename = "subdivisionsZ")]
    pub subdivisions_z: Option<u32>,
    #[serde(rename = "heightNoise")]
    pub height_noise: Option<HeightNoiseConfig>,
    pub vertices: Option<Vec<Vec3>>,
    pub indices: Option<Vec<usize>>,
    pub uvs: Option<Vec<[f64; 2]>>,
    #[serde(rename = "vertexColors")]
    pub vertex_colors: Option<Vec<String>>,
    pub material: Option<Material3D>,
    pub cloth: Option<ClothConfig>,
    pub fracture: Option<FractureConfig>,
    pub instanced: Option<InstancedScatterConfig>,
    pub skeleton: Option<SkeletonConfig>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub title: Option<String>,
    pub subtitle: Option<String>,
    #[serde(rename = "metricValue")]
    pub metric_value: Option<String>,
    #[serde(rename = "metricLabel")]
    pub metric_label: Option<String>,
    #[serde(rename = "accentColor")]
    pub accent_color: Option<String>,
    pub billboard: Option<String>,
    #[serde(rename = "castGroundShadow")]
    pub cast_ground_shadow: Option<bool>,
    #[serde(rename = "groundY")]
    pub ground_y: Option<f64>,
    pub rig: Option<StickmanRigConfig>,
    pub sprite: Option<Sprite27DConfig>,
    pub preset: Option<String>,
    pub mode: Option<String>,
    #[serde(rename = "gridSize")]
    pub grid_size: Option<usize>,
    #[serde(rename = "boundsSize")]
    pub bounds_size: Option<Vec3>,
    #[serde(rename = "nozzlePosition")]
    pub nozzle_position: Option<Vec3>,
    #[serde(rename = "nozzleRadius")]
    pub nozzle_radius: Option<f64>,
    pub velocity: Option<Vec3>,
    pub buoyancy: Option<f64>,
    pub vorticity: Option<f64>,
    pub dissipation: Option<f64>,
    pub temperature: Option<f64>,
    #[serde(rename = "colorCore")]
    pub color_core: Option<String>,
    #[serde(rename = "colorMid")]
    pub color_mid: Option<String>,
    #[serde(rename = "colorSmoke")]
    pub color_smoke: Option<String>,
    #[serde(rename = "emitterPosition")]
    pub emitter_position: Option<Vec3>,
    #[serde(rename = "emitRate")]
    pub emit_rate: Option<f64>,
    #[serde(rename = "maxParticles")]
    pub max_particles: Option<usize>,
    #[serde(rename = "lifetimeSec")]
    pub lifetime_sec: Option<f64>,
    #[serde(rename = "colorStart")]
    pub color_start: Option<String>,
    #[serde(rename = "colorEnd")]
    pub color_end: Option<String>,
    #[serde(rename = "gravityScale")]
    pub gravity_scale: Option<f64>,
    pub wind: Option<Vec3>,
    pub seed: Option<u32>,
    // v2.0 characterRig & video fields
    pub style: Option<String>,
    pub palette: Option<CharacterRigPalette>,
    pub expression: Option<String>,
    pub pose: Option<String>,
    pub accessories: Option<Vec<String>>,
    #[serde(rename = "autoBlink")]
    pub auto_blink: Option<bool>,
    #[serde(rename = "lipSyncTrackId")]
    pub lip_sync_track_id: Option<String>,
    #[serde(rename = "mouthOpen")]
    pub mouth_open: Option<f64>,
    #[serde(rename = "squashStretch")]
    pub squash_stretch: Option<serde_json::Value>,
    pub src: Option<String>,
    #[serde(rename = "trimStart")]
    pub trim_start: Option<f64>,
    #[serde(rename = "trimEnd")]
    pub trim_end: Option<f64>,
    #[serde(rename = "playbackRate")]
    pub playback_rate: Option<f64>,
    #[serde(rename = "loop")]
    pub loop_clip: Option<bool>,
    #[serde(rename = "chromaKey")]
    pub chroma_key: Option<VideoChromaKeyConfig>,
    #[serde(rename = "trackMatte")]
    pub track_matte: Option<VideoTrackMatteConfig>,
    #[serde(rename = "renderAs3DQuad")]
    pub render_as_3d_quad: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Scene {
    pub id: String,
    pub name: String,
    #[serde(rename = "startSec")]
    pub start_sec: f64,
    #[serde(rename = "endSec")]
    pub end_sec: f64,
    #[serde(rename = "backgroundColor")]
    pub background_color: Option<String>,
    pub environment: Option<EnvironmentConfig>,
    pub camera: Option<CameraRig>,
    pub lights: Option<Vec<LightRig>>,
    #[serde(rename = "timeRemap")]
    pub time_remap: Option<TimeRemapConfig>,
    #[serde(rename = "transitionOut")]
    pub transition_out: Option<SceneTransitionConfig>,
    pub layers: Vec<Layer>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CanvasConfig {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    #[serde(rename = "durationSeconds")]
    pub duration_seconds: f64,
    #[serde(rename = "backgroundColor")]
    pub background_color: String,
    #[serde(rename = "shutterAngle")]
    pub shutter_angle: Option<f64>,
    #[serde(rename = "motionBlurSamples")]
    pub motion_blur_samples: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProjectMeta {
    pub title: String,
    pub author: Option<String>,
    pub description: Option<String>,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KinetaProject {
    pub version: String,
    pub meta: ProjectMeta,
    pub canvas: CanvasConfig,
    pub camera: CameraRig,
    pub lights: Vec<LightRig>,
    pub environment: Option<EnvironmentConfig>,
    #[serde(rename = "depthOfField")]
    pub depth_of_field: Option<CameraDof>,
    #[serde(rename = "motionBlur")]
    pub motion_blur: Option<MotionBlurConfig>,
    #[serde(rename = "audioMasterPreset")]
    pub audio_master_preset: Option<String>,
    pub physics: Option<PhysicsWorldConfig>,
    pub audio: Option<Vec<AudioTrack>>,
    #[serde(rename = "audioTracks")]
    pub audio_tracks: Option<Vec<AudioTrack>>,
    #[serde(rename = "wordTimeline")]
    pub word_timeline: Option<Vec<WordTimelineItem>>,
    pub captions: Option<CaptionsConfig>,
    pub scenes: Vec<Scene>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedBoneState {
    pub id: String,
    pub world_head: Vec3,
    pub world_tail: Vec3,
    pub radius: f64,
    pub color: String,
}

#[derive(Debug, Clone)]
pub struct EvaluatedCharacterState {
    pub style: String,
    pub expression: String,
    pub pose: String,
    pub blink_amount: f64,
    pub mouth_viseme: String,
    pub mouth_open: f64,
    pub squash_scale: Vec3,
    pub accessories: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedLayerState {
    pub id: String,
    pub kind: String,
    pub local_time_sec: f64,
    pub position: Vec3,
    pub rotation: Vec3,
    pub scale: Vec3,
    pub world_matrix: [f64; 16],
    pub opacity: f64,
    pub trim_start: f64,
    pub trim_end: f64,
    pub trim_offset: f64,
    pub morph_progress: f64,
    pub emissive_override: Option<f64>,
    pub evaluated_bones: Vec<EvaluatedBoneState>,
    pub character_state: Option<EvaluatedCharacterState>,
    pub video_source_time_sec: Option<f64>,
    pub camera_distance: f64,
    pub layer: Layer,
}

#[derive(Debug, Clone)]
pub struct EvaluatedCaptionWord {
    pub word: String,
    pub active: bool,
    pub pop_scale: f64,
    pub emphasis: String,
}

#[derive(Debug, Clone)]
pub struct EvaluatedCaptionLine {
    pub style: String,
    pub text: String,
    pub color: String,
    pub highlight_color: String,
    pub alert_color: String,
    pub words: Vec<EvaluatedCaptionWord>,
    pub position_y: f64,
    pub font_size: f64,
}

#[derive(Debug, Clone)]
pub struct EvaluatedEnvironmentState {
    pub sky_top_color: String,
    pub sky_bottom_color: String,
    pub sun_direction: Vec3,
    pub sun_color: String,
    pub fog: FogConfig,
    pub bloom: BloomConfig,
    pub god_rays: GodRaysConfig,
    pub reflections: ReflectionsConfig,
    pub ssao: SsaoConfig,
    pub post_process: PostProcessConfig,
}

#[derive(Debug, Clone)]
pub struct EvaluatedTransitionState {
    pub transition_type: String,
    pub progress: f64,
    pub eased_progress: f64,
    pub direction: String,
    pub outgoing_scene_index: usize,
    pub incoming_scene_index: usize,
}

#[derive(Debug, Clone)]
pub struct EvaluatedFrameState {
    pub frame_index: u32,
    pub time_sec: f64,
    pub remapped_time_sec: f64,
    pub width: u32,
    pub height: u32,
    pub background_color: String,
    pub environment: EvaluatedEnvironmentState,
    pub camera_pos: Vec3,
    pub camera_target: Vec3,
    pub camera_fov: f64,
    pub dof: Option<CameraDof>,
    pub motion_blur: Option<MotionBlurConfig>,
    pub active_transition: Option<EvaluatedTransitionState>,
    pub layers: Vec<EvaluatedLayerState>,
    pub lights: Vec<LightRig>,
    pub active_caption: Option<EvaluatedCaptionLine>,
}

pub fn validate_project(project: &KinetaProject) -> Vec<String> {
    let mut errors = Vec::new();
    if project.version != "1.0" {
        errors.push(format!(
            "version: expected \"1.0\", found \"{}\"",
            project.version
        ));
    }
    if project.meta.title.trim().is_empty() {
        errors.push("meta.title: must be a non-empty string".to_string());
    }
    if project.canvas.width < 64 || project.canvas.height < 64 {
        errors.push("canvas: width and height must be >= 64".to_string());
    }
    if project.canvas.fps <= 0.0 || project.canvas.duration_seconds <= 0.0 {
        errors.push("canvas: fps and durationSeconds must be > 0".to_string());
    }
    if project.scenes.is_empty() {
        errors.push("scenes: at least one scene is required".to_string());
    }
    for (s_idx, scene) in project.scenes.iter().enumerate() {
        if scene.end_sec <= scene.start_sec {
            errors.push(format!(
                "scenes[{}].endSec: must be greater than startSec",
                s_idx
            ));
        }
        let mut seen = HashSet::new();
        let mut parent_map: HashMap<String, (String, usize)> = HashMap::new();
        for (l_idx, layer) in scene.layers.iter().enumerate() {
            if !seen.insert(layer.id.clone()) {
                errors.push(format!(
                    "scenes[{}].layers[{}].id: duplicate layer id \"{}\"",
                    s_idx, l_idx, layer.id
                ));
            }
            if !matches!(
                layer.kind.as_str(),
                "2d" | "2.5d" | "2.7d" | "3d" | "particles" | "volume" | "characterRig" | "video"
            ) {
                errors.push(format!(
                    "scenes[{}].layers[{}].kind: unsupported kind \"{}\"",
                    s_idx, l_idx, layer.kind
                ));
            }
            if let Some(pid) = layer.parent_id.as_deref() {
                if pid == layer.id {
                    errors.push(format!(
                        "scenes[{}].layers[{}].parentId: layer cannot parent itself",
                        s_idx, l_idx
                    ));
                } else {
                    parent_map.insert(layer.id.clone(), (pid.to_string(), l_idx));
                }
            }
            if layer.kind == "3d" {
                let mt = layer.mesh_type.as_deref().unwrap_or("");
                if !matches!(
                    mt,
                    "icosahedron"
                        | "octahedron"
                        | "torusKnot"
                        | "torus"
                        | "cube"
                        | "sphere"
                        | "prismGrid"
                        | "cylinder"
                        | "cone"
                        | "capsule"
                        | "plane"
                        | "cloth"
                        | "instanced"
                        | "customMesh"
                        | "gltf"
                ) {
                    errors.push(format!(
                        "scenes[{}].layers[{}].meshType: unsupported meshType \"{}\"",
                        s_idx, l_idx, mt
                    ));
                } else if mt == "customMesh" {
                    let vlen = layer.vertices.as_ref().map(|v| v.len()).unwrap_or(0);
                    let ilen = layer.indices.as_ref().map(|i| i.len()).unwrap_or(0);
                    if vlen < 3 {
                        errors.push(format!(
                            "scenes[{}].layers[{}].vertices: customMesh requires at least 3 vertices",
                            s_idx, l_idx
                        ));
                    }
                    if ilen < 3 || ilen % 3 != 0 {
                        errors.push(format!(
                            "scenes[{}].layers[{}].indices: customMesh requires indices length divisible by 3",
                            s_idx, l_idx
                        ));
                    }
                }
            }
        }
        for (cid, (pid, l_idx)) in &parent_map {
            if !seen.contains(pid) {
                errors.push(format!(
                    "scenes[{}].layers[{}].parentId: unknown parentId \"{}\"",
                    s_idx, l_idx, pid
                ));
                continue;
            }
            let mut visited = HashSet::new();
            visited.insert(cid.as_str());
            let mut cur = Some(pid.as_str());
            while let Some(node) = cur {
                if !visited.insert(node) {
                    errors.push(format!(
                        "scenes[{}].layers[{}].parentId: circular hierarchy detected at \"{}\"",
                        s_idx, l_idx, node
                    ));
                    break;
                }
                cur = parent_map.get(node).map(|(p, _)| p.as_str());
            }
        }
    }
    errors
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn lerp_vec3(a: Vec3, b: Vec3, t: f64) -> Vec3 {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}

fn evaluate_easing(progress: f64, spec: Option<&EasingSpec>, span: f64) -> f64 {
    let t = progress.clamp(0.0, 1.0);
    let Some(easing) = spec else {
        return t;
    };
    match easing {
        EasingSpec::Preset(name) => match name.as_str() {
            "easeInCubic" => t * t * t,
            "easeOutCubic" => 1.0 - (1.0 - t).powi(3),
            "easeInOutCubic" => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
            "easeOutExpo" => {
                if (t - 1.0).abs() < 1e-9 {
                    1.0
                } else {
                    1.0 - 2.0_f64.powf(-10.0 * t)
                }
            }
            "power4.in" => t.powi(4),
            "power4.out" => 1.0 - (1.0 - t).powi(4),
            "power4.inOut" => {
                if t < 0.5 {
                    8.0 * t.powi(4)
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(4) / 2.0
                }
            }
            "back.out" => {
                let c1 = 1.70158;
                let c3 = c1 + 1.0;
                let u = t - 1.0;
                1.0 + c3 * u.powi(3) + c1 * u.powi(2)
            }
            _ => t,
        },
        EasingSpec::Config(EasingObject::CubicBezier { points }) => {
            let [x1, y1, x2, y2] = *points;
            let mut u = t;
            for _ in 0..8 {
                let inv = 1.0 - u;
                let x = 3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u;
                let err = x - t;
                if err.abs() < 1e-6 {
                    break;
                }
                let dx =
                    3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2);
                if dx.abs() < 1e-6 {
                    break;
                }
                u = (u - err / dx).clamp(0.0, 1.0);
            }
            let inv = 1.0 - u;
            3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u
        }
        EasingSpec::Config(EasingObject::Spring {
            mass,
            stiffness,
            damping,
            velocity,
        }) => {
            if t == 0.0 {
                return 0.0;
            }
            if t >= 1.0 {
                return 1.0;
            }
            let m = mass.max(0.01);
            let k = stiffness.max(0.01);
            let c = damping.max(0.01);
            let sec = t * span.max(0.1);
            let omega0 = (k / m).sqrt();
            let zeta = c / (2.0 * (k * m).sqrt());
            let disp = if zeta < 1.0 - 1e-5 {
                let omega_d = omega0 * (1.0 - zeta * zeta).sqrt();
                let b = (zeta * omega0 * -1.0 + velocity) / omega_d;
                (-zeta * omega0 * sec).exp()
                    * (-1.0 * (omega_d * sec).cos() + b * (omega_d * sec).sin())
            } else {
                (-omega0 * sec).exp() * (-1.0 + (velocity - omega0) * sec)
            };
            let settle = if t > 0.92 { (t - 0.92) / 0.08 } else { 0.0 };
            (1.0 + disp) * (1.0 - settle) + settle
        }
    }
}

fn interpolate_vec3(
    keyframes: Option<&Vec<LayerKeyframe>>,
    time_sec: f64,
    fallback: Vec3,
    pick: impl Fn(&KeyframeProperties) -> Option<Vec3>,
) -> Vec3 {
    let Some(kfs) = keyframes else {
        return fallback;
    };
    let mut relevant: Vec<(&LayerKeyframe, Vec3)> = kfs
        .iter()
        .filter_map(|k| pick(&k.properties).map(|v| (k, v)))
        .collect();
    relevant.sort_by(|a, b| a.0.time_sec.total_cmp(&b.0.time_sec));
    if relevant.is_empty() {
        return fallback;
    }
    if time_sec <= relevant[0].0.time_sec {
        return relevant[0].1;
    }
    if time_sec >= relevant[relevant.len() - 1].0.time_sec {
        return relevant[relevant.len() - 1].1;
    }
    for pair in relevant.windows(2) {
        let (a_kf, a_val) = pair[0];
        let (b_kf, b_val) = pair[1];
        if time_sec >= a_kf.time_sec && time_sec <= b_kf.time_sec {
            let span = (b_kf.time_sec - a_kf.time_sec).max(1e-6);
            let raw = (time_sec - a_kf.time_sec) / span;
            let eased = evaluate_easing(raw, b_kf.easing.as_ref().or(a_kf.easing.as_ref()), span);
            return lerp_vec3(a_val, b_val, eased);
        }
    }
    fallback
}

fn interpolate_f64(
    keyframes: Option<&Vec<LayerKeyframe>>,
    time_sec: f64,
    fallback: f64,
    pick: impl Fn(&KeyframeProperties) -> Option<f64>,
) -> f64 {
    let Some(kfs) = keyframes else {
        return fallback;
    };
    let mut relevant: Vec<(&LayerKeyframe, f64)> = kfs
        .iter()
        .filter_map(|k| pick(&k.properties).map(|v| (k, v)))
        .collect();
    relevant.sort_by(|a, b| a.0.time_sec.total_cmp(&b.0.time_sec));
    if relevant.is_empty() {
        return fallback;
    }
    if time_sec <= relevant[0].0.time_sec {
        return relevant[0].1;
    }
    if time_sec >= relevant[relevant.len() - 1].0.time_sec {
        return relevant[relevant.len() - 1].1;
    }
    for pair in relevant.windows(2) {
        let (a_kf, a_val) = pair[0];
        let (b_kf, b_val) = pair[1];
        if time_sec >= a_kf.time_sec && time_sec <= b_kf.time_sec {
            let span = (b_kf.time_sec - a_kf.time_sec).max(1e-6);
            let raw = (time_sec - a_kf.time_sec) / span;
            let eased = evaluate_easing(raw, b_kf.easing.as_ref().or(a_kf.easing.as_ref()), span);
            return lerp(a_val, b_val, eased);
        }
    }
    fallback
}

#[derive(Clone)]
struct PhysicsBodySim {
    id: String,
    body_type: String,
    mass: f64,
    collider: String,
    collider_radius: f64,
    half_extents: Vec3,
    restitution: f64,
    friction: f64,
    position: Vec3,
    rotation: Vec3,
    velocity: Vec3,
    angular_velocity: Vec3,
    initial_position: Vec3,
    initial_rotation: Vec3,
    start_sec: f64,
    end_sec: f64,
}

fn axis_to_index(axis: Option<&JointAxis>) -> usize {
    match axis {
        Some(JointAxis::Named(s)) => match s.as_str() {
            "x" => 0,
            "y" => 1,
            _ => 2,
        },
        Some(JointAxis::Vector(v)) => {
            let ax = v[0].abs();
            let ay = v[1].abs();
            let az = v[2].abs();
            if ax >= ay && ax >= az {
                0
            } else if ay >= ax && ay >= az {
                1
            } else {
                2
            }
        }
        None => 2,
    }
}

fn normalize_vec3(v: Vec3) -> Vec3 {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let d = if len == 0.0 { 1.0 } else { len };
    [v[0] / d, v[1] / d, v[2] / d]
}

fn apply_joints(
    bodies: &mut HashMap<String, PhysicsBodySim>,
    joints: &[PhysicsJointConfig],
    sub_dt: f64,
    sim_time_sec: f64,
) {
    for joint in joints {
        if !bodies.contains_key(&joint.body_a) {
            continue;
        }
        match joint.joint_type.as_str() {
            "spring" => {
                let b_state = joint
                    .body_b
                    .as_ref()
                    .and_then(|id| bodies.get(id))
                    .map(|b| (b.position, b.velocity, b.body_type.clone(), b.mass));
                let a_snap = bodies[&joint.body_a].clone();
                let anchor_pos = b_state
                    .as_ref()
                    .map(|b| b.0)
                    .or(joint.anchor)
                    .unwrap_or([
                        a_snap.initial_position[0],
                        a_snap.initial_position[1] + 200.0,
                        a_snap.initial_position[2],
                    ]);
                let anchor_vel = b_state.as_ref().map(|b| b.1).unwrap_or([0.0, 0.0, 0.0]);

                let dx = anchor_pos[0] - a_snap.position[0];
                let dy = anchor_pos[1] - a_snap.position[1];
                let dz = anchor_pos[2] - a_snap.position[2];
                let raw_dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let dist = if raw_dist == 0.0 { 1e-5 } else { raw_dist };
                let rest = joint.rest_length.unwrap_or(140.0);
                let k = joint.stiffness.unwrap_or(24.0);
                let damp = joint.damping.unwrap_or(1.8);

                let nx = dx / dist;
                let ny = dy / dist;
                let nz = dz / dist;
                let stretch = dist - rest;

                let rvx = anchor_vel[0] - a_snap.velocity[0];
                let rvy = anchor_vel[1] - a_snap.velocity[1];
                let rvz = anchor_vel[2] - a_snap.velocity[2];
                let rel_along = rvx * nx + rvy * ny + rvz * nz;
                let force_mag = k * stretch + damp * rel_along;

                if let Some(a) = bodies.get_mut(&joint.body_a) {
                    if a.body_type == "dynamic" {
                        let inv_m = 1.0 / a.mass;
                        a.velocity[0] += nx * force_mag * inv_m * sub_dt;
                        a.velocity[1] += ny * force_mag * inv_m * sub_dt;
                        a.velocity[2] += nz * force_mag * inv_m * sub_dt;
                    }
                }
                if let Some(b_id) = joint.body_b.as_ref() {
                    if let Some(b) = bodies.get_mut(b_id) {
                        if b.body_type == "dynamic" {
                            let inv_m = 1.0 / b.mass;
                            b.velocity[0] -= nx * force_mag * inv_m * sub_dt;
                            b.velocity[1] -= ny * force_mag * inv_m * sub_dt;
                            b.velocity[2] -= nz * force_mag * inv_m * sub_dt;
                        }
                    }
                }
            }
            "pendulum" => {
                if let Some(a) = bodies.get_mut(&joint.body_a) {
                    let pivot = joint.pivot.unwrap_or([
                        a.initial_position[0],
                        a.initial_position[1] + 220.0,
                        a.initial_position[2],
                    ]);
                    let dx = a.position[0] - pivot[0];
                    let dy = a.position[1] - pivot[1];
                    let dz = a.position[2] - pivot[2];
                    let raw_len = (dx * dx + dy * dy + dz * dz).sqrt();
                    let cur_len = if raw_len == 0.0 { 1e-5 } else { raw_len };
                    let target_len = joint.length.unwrap_or_else(|| {
                        let ix = a.initial_position[0] - pivot[0];
                        let iy = a.initial_position[1] - pivot[1];
                        let iz = a.initial_position[2] - pivot[2];
                        (ix * ix + iy * iy + iz * iz).sqrt().max(20.0)
                    });
                    let nx = dx / cur_len;
                    let ny = dy / cur_len;
                    let nz = dz / cur_len;
                    if a.body_type == "dynamic" {
                        a.position[0] = pivot[0] + nx * target_len;
                        a.position[1] = pivot[1] + ny * target_len;
                        a.position[2] = pivot[2] + nz * target_len;
                        let radial_vel = a.velocity[0] * nx + a.velocity[1] * ny + a.velocity[2] * nz;
                        a.velocity[0] -= radial_vel * nx;
                        a.velocity[1] -= radial_vel * ny;
                        a.velocity[2] -= radial_vel * nz;
                        let damp = (1.0 - joint.damping.unwrap_or(0.02) * sub_dt).max(0.0);
                        a.velocity[0] *= damp;
                        a.velocity[1] *= damp;
                        a.velocity[2] *= damp;
                    }
                }
            }
            "hinge" => {
                if let Some(a) = bodies.get_mut(&joint.body_a) {
                    let axis_idx = axis_to_index(joint.axis.as_ref());
                    let motor_deg = joint.angular_motor_speed.unwrap_or(45.0);
                    a.angular_velocity[axis_idx] = motor_deg;
                    a.rotation[axis_idx] += motor_deg * sub_dt;
                    if let Some(pivot) = joint.pivot {
                        let dx = a.initial_position[0] - pivot[0];
                        let dy = a.initial_position[1] - pivot[1];
                        let dz = a.initial_position[2] - pivot[2];
                        let angle = (a.rotation[axis_idx] - a.initial_rotation[axis_idx]).to_radians();
                        let (sa, ca) = angle.sin_cos();
                        if axis_idx == 2 {
                            a.position[0] = pivot[0] + dx * ca - dy * sa;
                            a.position[1] = pivot[1] + dx * sa + dy * ca;
                            a.position[2] = a.initial_position[2];
                        } else if axis_idx == 1 {
                            a.position[0] = pivot[0] + dx * ca + dz * sa;
                            a.position[1] = a.initial_position[1];
                            a.position[2] = pivot[2] - dx * sa + dz * ca;
                        } else {
                            a.position[0] = a.initial_position[0];
                            a.position[1] = pivot[1] + dy * ca - dz * sa;
                            a.position[2] = pivot[2] + dy * sa + dz * ca;
                        }
                    }
                }
            }
            "gear" => {
                let axis_idx = axis_to_index(joint.axis.as_ref());
                let ratio = joint.ratio.unwrap_or(1.0);
                let a_rot = bodies[&joint.body_a].rotation[axis_idx];
                let a_init = bodies[&joint.body_a].initial_rotation[axis_idx];
                let a_ang_vel = bodies[&joint.body_a].angular_velocity[axis_idx];
                if let Some(b_id) = joint.body_b.as_ref() {
                    if let Some(b) = bodies.get_mut(b_id) {
                        let delta_a = a_rot - a_init;
                        b.rotation[axis_idx] = b.initial_rotation[axis_idx] - delta_a * ratio;
                        b.angular_velocity[axis_idx] = -a_ang_vel * ratio;
                    }
                }
            }
            "piston" => {
                if let Some(a) = bodies.get_mut(&joint.body_a) {
                    let raw_axis = match joint.axis.as_ref() {
                        Some(JointAxis::Vector(v)) => *v,
                        _ => [1.0, 0.0, 0.0],
                    };
                    let unit = normalize_vec3(raw_axis);
                    let stroke = joint.stroke.unwrap_or(80.0);
                    let freq = joint.frequency_hz.unwrap_or(1.0);
                    let phase = joint.phase.unwrap_or(0.0);
                    let omega = std::f64::consts::TAU * freq;
                    let disp = (omega * sim_time_sec + phase).sin() * stroke;
                    let speed = (omega * sim_time_sec + phase).cos() * stroke * omega;
                    a.position[0] = a.initial_position[0] + unit[0] * disp;
                    a.position[1] = a.initial_position[1] + unit[1] * disp;
                    a.position[2] = a.initial_position[2] + unit[2] * disp;
                    a.velocity[0] = unit[0] * speed;
                    a.velocity[1] = unit[1] * speed;
                    a.velocity[2] = unit[2] * speed;
                }
            }
            _ => {}
        }
    }
}

fn step_physics_substep(
    bodies: &mut HashMap<String, PhysicsBodySim>,
    keys: &[String],
    gravity: Vec3,
    air_drag: f64,
    floor_y: Option<f64>,
    joints: &[PhysicsJointConfig],
    sub_dt: f64,
    sim_time_sec: f64,
) {
    // 1. External forces + velocity integration
    for key in keys {
        if let Some(b) = bodies.get_mut(key) {
            if sim_time_sec < b.start_sec || sim_time_sec > b.end_sec {
                continue;
            }
            if b.body_type == "dynamic" {
                let drag = (1.0 - air_drag * sub_dt).max(0.0);
                b.velocity[0] = (b.velocity[0] + gravity[0] * sub_dt) * drag;
                b.velocity[1] = (b.velocity[1] + gravity[1] * sub_dt) * drag;
                b.velocity[2] = (b.velocity[2] + gravity[2] * sub_dt) * drag;

                b.position[0] += b.velocity[0] * sub_dt;
                b.position[1] += b.velocity[1] * sub_dt;
                b.position[2] += b.velocity[2] * sub_dt;

                b.rotation[0] += b.angular_velocity[0] * sub_dt;
                b.rotation[1] += b.angular_velocity[1] * sub_dt;
                b.rotation[2] += b.angular_velocity[2] * sub_dt;
            } else if b.body_type == "kinematic" {
                b.position[0] += b.velocity[0] * sub_dt;
                b.position[1] += b.velocity[1] * sub_dt;
                b.position[2] += b.velocity[2] * sub_dt;

                b.rotation[0] += b.angular_velocity[0] * sub_dt;
                b.rotation[1] += b.angular_velocity[1] * sub_dt;
                b.rotation[2] += b.angular_velocity[2] * sub_dt;
            }
        }
    }

    // 2. Constraint & mechanism joints
    if !joints.is_empty() {
        apply_joints(bodies, joints, sub_dt, sim_time_sec);
    }

    // 3. Floor plane & explicit plane-collider body resolution
    if let Some(fy) = floor_y {
        if fy.is_finite() {
            for key in keys {
                if let Some(b) = bodies.get_mut(key) {
                    if b.body_type != "dynamic" || b.collider == "plane" {
                        continue;
                    }
                    if sim_time_sec < b.start_sec || sim_time_sec > b.end_sec {
                        continue;
                    }
                    let support_y = if b.collider == "box" {
                        b.half_extents[1]
                    } else {
                        b.collider_radius
                    };
                    let min_y = fy + support_y;
                    if b.position[1] < min_y {
                        b.position[1] = min_y;
                        if b.velocity[1] < 0.0 {
                            let bounce = -b.velocity[1] * b.restitution;
                            b.velocity[1] = if bounce.abs() < 6.0 { 0.0 } else { bounce };
                        }
                        let fr = (1.0 - b.friction * sub_dt * 6.0).max(0.0);
                        b.velocity[0] *= fr;
                        b.velocity[2] *= fr;
                        b.angular_velocity[0] *= fr;
                        b.angular_velocity[2] *= fr;
                    }
                }
            }
        }
    }

    for plane_key in keys {
        let Some((plane_id, plane_y, plane_rest, plane_fric, p_start, p_end)) =
            bodies.get(plane_key).and_then(|p| {
                if p.collider == "plane" {
                    Some((
                        p.id.clone(),
                        p.position[1],
                        p.restitution,
                        p.friction,
                        p.start_sec,
                        p.end_sec,
                    ))
                } else {
                    None
                }
            })
        else {
            continue;
        };
        if sim_time_sec < p_start || sim_time_sec > p_end {
            continue;
        }
        for key in keys {
            if let Some(b) = bodies.get_mut(key) {
                if b.id == plane_id || b.body_type != "dynamic" || b.collider == "plane" {
                    continue;
                }
                if sim_time_sec < b.start_sec || sim_time_sec > b.end_sec {
                    continue;
                }
                let support_y = if b.collider == "box" {
                    b.half_extents[1]
                } else {
                    b.collider_radius
                };
                let min_y = plane_y + support_y;
                if b.position[1] < min_y {
                    b.position[1] = min_y;
                    if b.velocity[1] < 0.0 {
                        let e = b.restitution.min(plane_rest);
                        let bounce = -b.velocity[1] * e;
                        b.velocity[1] = if bounce.abs() < 6.0 { 0.0 } else { bounce };
                    }
                    let combined_fr = b.friction.max(plane_fric);
                    let fr = (1.0 - combined_fr * sub_dt * 6.0).max(0.0);
                    b.velocity[0] *= fr;
                    b.velocity[2] *= fr;
                    b.angular_velocity[0] *= fr;
                    b.angular_velocity[2] *= fr;
                }
            }
        }
    }

    // 4. Pairwise dynamic/static collision resolution (sphere-sphere, box-box AABB, sphere-box)
    for i in 0..keys.len() {
        for j in (i + 1)..keys.len() {
            let a_snap = bodies[&keys[i]].clone();
            let b_snap = bodies[&keys[j]].clone();
            if sim_time_sec < a_snap.start_sec || sim_time_sec > a_snap.end_sec {
                continue;
            }
            if sim_time_sec < b_snap.start_sec || sim_time_sec > b_snap.end_sec {
                continue;
            }
            if a_snap.body_type != "dynamic" && b_snap.body_type != "dynamic" {
                continue;
            }
            if a_snap.collider == "plane" || b_snap.collider == "plane" {
                continue;
            }

            let mut nx = 0.0;
            let mut ny = 0.0;
            let mut nz = 0.0;
            let mut overlap = 0.0;
            let mut hit = false;

            if a_snap.collider == "box" && b_snap.collider == "box" {
                let dx = b_snap.position[0] - a_snap.position[0];
                let dy = b_snap.position[1] - a_snap.position[1];
                let dz = b_snap.position[2] - a_snap.position[2];
                let ox = a_snap.half_extents[0] + b_snap.half_extents[0] - dx.abs();
                let oy = a_snap.half_extents[1] + b_snap.half_extents[1] - dy.abs();
                let oz = a_snap.half_extents[2] + b_snap.half_extents[2] - dz.abs();
                if ox > 0.0 && oy > 0.0 && oz > 0.0 {
                    hit = true;
                    if oy <= ox && oy <= oz {
                        ny = if dy >= 0.0 { 1.0 } else { -1.0 };
                        overlap = oy;
                    } else if ox <= oz {
                        nx = if dx >= 0.0 { 1.0 } else { -1.0 };
                        overlap = ox;
                    } else {
                        nz = if dz >= 0.0 { 1.0 } else { -1.0 };
                        overlap = oz;
                    }
                }
            } else if a_snap.collider == "box" || b_snap.collider == "box" {
                let a_is_sphere = a_snap.collider != "box";
                let (sph, box_b) = if a_is_sphere {
                    (&a_snap, &b_snap)
                } else {
                    (&b_snap, &a_snap)
                };
                let cx = sph.position[0].clamp(
                    box_b.position[0] - box_b.half_extents[0],
                    box_b.position[0] + box_b.half_extents[0],
                );
                let cy = sph.position[1].clamp(
                    box_b.position[1] - box_b.half_extents[1],
                    box_b.position[1] + box_b.half_extents[1],
                );
                let cz = sph.position[2].clamp(
                    box_b.position[2] - box_b.half_extents[2],
                    box_b.position[2] + box_b.half_extents[2],
                );
                let sx = sph.position[0] - cx;
                let sy = sph.position[1] - cy;
                let sz = sph.position[2] - cz;
                let dist_sq = sx * sx + sy * sy + sz * sz;
                if dist_sq < sph.collider_radius * sph.collider_radius {
                    hit = true;
                    let (dir_x, dir_y, dir_z);
                    if dist_sq > 1e-8 {
                        let dist = dist_sq.sqrt();
                        dir_x = sx / dist;
                        dir_y = sy / dist;
                        dir_z = sz / dist;
                        overlap = sph.collider_radius - dist;
                    } else {
                        let px = box_b.half_extents[0] - (sph.position[0] - box_b.position[0]).abs();
                        let py = box_b.half_extents[1] - (sph.position[1] - box_b.position[1]).abs();
                        let pz = box_b.half_extents[2] - (sph.position[2] - box_b.position[2]).abs();
                        if py <= px && py <= pz {
                            dir_x = 0.0;
                            dir_y = if sph.position[1] >= box_b.position[1] { 1.0 } else { -1.0 };
                            dir_z = 0.0;
                            overlap = sph.collider_radius + py;
                        } else if px <= pz {
                            dir_x = if sph.position[0] >= box_b.position[0] { 1.0 } else { -1.0 };
                            dir_y = 0.0;
                            dir_z = 0.0;
                            overlap = sph.collider_radius + px;
                        } else {
                            dir_x = 0.0;
                            dir_y = 0.0;
                            dir_z = if sph.position[2] >= box_b.position[2] { 1.0 } else { -1.0 };
                            overlap = sph.collider_radius + pz;
                        }
                    }
                    if a_is_sphere {
                        nx = -dir_x;
                        ny = -dir_y;
                        nz = -dir_z;
                    } else {
                        nx = dir_x;
                        ny = dir_y;
                        nz = dir_z;
                    }
                }
            } else {
                let dx = b_snap.position[0] - a_snap.position[0];
                let dy = b_snap.position[1] - a_snap.position[1];
                let dz = b_snap.position[2] - a_snap.position[2];
                let min_dist = a_snap.collider_radius + b_snap.collider_radius;
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq < min_dist * min_dist && dist_sq >= 1e-8 {
                    let dist = dist_sq.sqrt();
                    nx = dx / dist;
                    ny = dy / dist;
                    nz = dz / dist;
                    overlap = min_dist - dist;
                    hit = true;
                }
            }

            if !hit || overlap <= 0.0 {
                continue;
            }

            let inv_mass_a = if a_snap.body_type == "dynamic" {
                1.0 / a_snap.mass
            } else {
                0.0
            };
            let inv_mass_b = if b_snap.body_type == "dynamic" {
                1.0 / b_snap.mass
            } else {
                0.0
            };
            let inv_mass_sum = inv_mass_a + inv_mass_b;
            if inv_mass_sum <= 0.0 {
                continue;
            }

            let mut a_pos = a_snap.position;
            let mut b_pos = b_snap.position;
            let mut a_vel = a_snap.velocity;
            let mut b_vel = b_snap.velocity;

            a_pos[0] -= nx * overlap * (inv_mass_a / inv_mass_sum);
            a_pos[1] -= ny * overlap * (inv_mass_a / inv_mass_sum);
            a_pos[2] -= nz * overlap * (inv_mass_a / inv_mass_sum);
            b_pos[0] += nx * overlap * (inv_mass_b / inv_mass_sum);
            b_pos[1] += ny * overlap * (inv_mass_b / inv_mass_sum);
            b_pos[2] += nz * overlap * (inv_mass_b / inv_mass_sum);

            let rvx = b_vel[0] - a_vel[0];
            let rvy = b_vel[1] - a_vel[1];
            let rvz = b_vel[2] - a_vel[2];
            let vel_along_normal = rvx * nx + rvy * ny + rvz * nz;
            if vel_along_normal <= 0.0 {
                let e = a_snap.restitution.min(b_snap.restitution);
                let j_imp = (-(1.0 + e) * vel_along_normal) / inv_mass_sum;
                a_vel[0] -= j_imp * inv_mass_a * nx;
                a_vel[1] -= j_imp * inv_mass_a * ny;
                a_vel[2] -= j_imp * inv_mass_a * nz;
                b_vel[0] += j_imp * inv_mass_b * nx;
                b_vel[1] += j_imp * inv_mass_b * ny;
                b_vel[2] += j_imp * inv_mass_b * nz;

                let tx = rvx - vel_along_normal * nx;
                let ty = rvy - vel_along_normal * ny;
                let tz = rvz - vel_along_normal * nz;
                let t_len = (tx * tx + ty * ty + tz * tz).sqrt();
                if t_len > 1e-5 {
                    let mu = a_snap.friction.min(b_snap.friction) * 0.35;
                    let jt = (j_imp * mu).min(t_len / inv_mass_sum);
                    let ux = tx / t_len;
                    let uy = ty / t_len;
                    let uz = tz / t_len;
                    a_vel[0] += jt * inv_mass_a * ux;
                    a_vel[1] += jt * inv_mass_a * uy;
                    a_vel[2] += jt * inv_mass_a * uz;
                    b_vel[0] -= jt * inv_mass_b * ux;
                    b_vel[1] -= jt * inv_mass_b * uy;
                    b_vel[2] -= jt * inv_mass_b * uz;
                }
            }

            if let Some(a) = bodies.get_mut(&keys[i]) {
                a.position = a_pos;
                a.velocity = a_vel;
            }
            if let Some(b) = bodies.get_mut(&keys[j]) {
                b.position = b_pos;
                b.velocity = b_vel;
            }
        }
    }
}

pub fn prebake_physics_timeline(
    project: &KinetaProject,
    total_frames: u32,
) -> Vec<HashMap<String, (Vec3, Vec3)>> {
    let count = total_frames.max(1) as usize;
    let Some(world) = project.physics.as_ref() else {
        return vec![HashMap::new(); count];
    };
    if !world.enabled {
        return vec![HashMap::new(); count];
    }

    let fps = project.canvas.fps.max(1.0);
    let dt = 1.0 / fps;
    let substeps = world.substeps.unwrap_or(4).clamp(1, 16);
    let sub_dt = dt / (substeps as f64);
    let air_drag = world.air_drag.unwrap_or(0.04);
    let default_rest = world.restitution.unwrap_or(0.62);
    let joints = world.joints.as_deref().unwrap_or(&[]);

    let mut bodies: HashMap<String, PhysicsBodySim> = HashMap::new();
    for scene in &project.scenes {
        for layer in &scene.layers {
            if layer.visible == Some(false) {
                continue;
            }
            if bodies.contains_key(&layer.id) {
                continue;
            }
            let Some(phys) = layer.physics.as_ref() else {
                continue;
            };
            let sx = layer.transform.scale[0].abs().max(0.1);
            let sy = layer.transform.scale[1].abs().max(0.1);
            let sz = layer.transform.scale[2].abs().max(0.1);
            let scale_max = sx.max(sy).max(sz);

            let half_extents = if let Some(he) = phys.half_extents {
                [
                    he[0].abs().max(1.0),
                    he[1].abs().max(1.0),
                    he[2].abs().max(1.0),
                ]
            } else if let (Some(w), Some(h)) = (layer.width, layer.height) {
                let d = layer.depth.unwrap_or_else(|| w.min(h));
                [
                    (w * 0.5 * sx).max(1.0),
                    (h * 0.5 * sy).max(1.0),
                    (d * 0.5 * sz).max(1.0),
                ]
            } else if let Some(r) = layer.radius {
                let rr = r * 0.72;
                [
                    (rr * sx).max(1.0),
                    (rr * sy).max(1.0),
                    (rr * sz).max(1.0),
                ]
            } else {
                [48.0 * sx, 48.0 * sy, 48.0 * sz]
            };

            let mut collider_radius = phys.radius.unwrap_or(0.0);
            if collider_radius <= 0.0 {
                if phys.half_extents.is_some() {
                    collider_radius = half_extents[0].max(half_extents[1]).max(half_extents[2]);
                } else if let Some(r) = layer.radius {
                    collider_radius = r * scale_max * 0.72;
                } else if let (Some(w), Some(h)) = (layer.width, layer.height) {
                    collider_radius = w.min(h) * scale_max * 0.5;
                } else {
                    collider_radius = 48.0 * scale_max;
                }
            }

            bodies.insert(
                layer.id.clone(),
                PhysicsBodySim {
                    id: layer.id.clone(),
                    body_type: phys.body_type.clone(),
                    mass: phys.mass.max(0.05),
                    collider: phys
                        .collider
                        .clone()
                        .unwrap_or_else(|| "sphere".to_string()),
                    collider_radius,
                    half_extents,
                    restitution: phys.restitution.unwrap_or(default_rest).clamp(0.0, 1.0),
                    friction: phys.friction.unwrap_or(0.25).clamp(0.0, 1.0),
                    position: layer.transform.position,
                    rotation: layer.transform.rotation,
                    velocity: phys.velocity.unwrap_or([0.0, 0.0, 0.0]),
                    angular_velocity: phys.angular_velocity.unwrap_or([0.0, 0.0, 0.0]),
                    initial_position: layer.transform.position,
                    initial_rotation: layer.transform.rotation,
                    start_sec: layer.start_sec,
                    end_sec: layer.end_sec,
                },
            );
        }
    }

    let mut keys: Vec<String> = bodies.keys().cloned().collect();
    keys.sort();

    let mut timeline = Vec::with_capacity(count);
    let snapshot_map = |map: &HashMap<String, PhysicsBodySim>| -> HashMap<String, (Vec3, Vec3)> {
        let mut snap = HashMap::new();
        for (id, b) in map {
            if b.body_type == "dynamic" || b.body_type == "kinematic" {
                snap.insert(id.clone(), (b.position, b.rotation));
            }
        }
        snap
    };

    timeline.push(snapshot_map(&bodies));
    for f in 1..total_frames {
        let frame_start = ((f - 1) as f64) * dt;
        for s in 0..substeps {
            let t = frame_start + ((s + 1) as f64) * sub_dt;
            step_physics_substep(
                &mut bodies,
                &keys,
                world.gravity,
                air_drag,
                world.floor_y,
                joints,
                sub_dt,
                t,
            );
        }
        timeline.push(snapshot_map(&bodies));
    }

    timeline
}

fn mat4_from_trs(pos: Vec3, rot_deg: Vec3, scale: Vec3) -> [f64; 16] {
    let (sx, cx) = rot_deg[0].to_radians().sin_cos();
    let (sy, cy) = rot_deg[1].to_radians().sin_cos();
    let (sz, cz) = rot_deg[2].to_radians().sin_cos();
    [
        cy * cz * scale[0],
        cy * sz * scale[0],
        -sy * scale[0],
        0.0,
        (cz * sx * sy - cx * sz) * scale[1],
        (sz * sx * sy + cx * cz) * scale[1],
        cy * sx * scale[1],
        0.0,
        (cz * cx * sy + sx * sz) * scale[2],
        (sz * cx * sy - sx * cz) * scale[2],
        cx * cy * scale[2],
        0.0,
        pos[0],
        pos[1],
        pos[2],
        1.0,
    ]
}

fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

fn extract_trs_from_mat4(m: &[f64; 16]) -> (Vec3, Vec3, Vec3) {
    let position = [m[12], m[13], m[14]];
    let sx = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-6);
    let sy = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt().max(1e-6);
    let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt().max(1e-6);
    let scale = [sx, sy, sz];

    let r00 = m[0] / sx;
    let r10 = m[1] / sx;
    let r20 = m[2] / sx;
    let r21 = m[6] / sy;
    let r11 = m[5] / sy;
    let r22 = m[10] / sz;

    let sy_angle = (-r20).clamp(-1.0, 1.0);
    let ry = sy_angle.asin();
    let (rx, rz) = if ry.cos().abs() > 1e-5 {
        (r21.atan2(r22), r10.atan2(r00))
    } else {
        let mut rx_val = (m[8] / sz).atan2(r11);
        if sy_angle < 0.0 {
            rx_val = -rx_val;
        }
        (rx_val, 0.0)
    };
    (
        position,
        [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()],
        scale,
    )
}

fn remap_scene_time(scene: &Scene, wall_time_sec: f64) -> f64 {
    let Some(tr) = scene.time_remap.as_ref() else {
        return wall_time_sec;
    };
    let mut t = wall_time_sec;
    if let Some(freezes) = tr.freeze_frames.as_ref() {
        let mut sorted = freezes.clone();
        sorted.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        let mut frozen_accum = 0.0;
        for ff in sorted {
            let trigger = ff.time_sec + frozen_accum;
            if t >= trigger && t <= trigger + ff.duration_sec {
                t = ff.time_sec;
                frozen_accum = 0.0;
                break;
            } else if t > trigger + ff.duration_sec {
                frozen_accum += ff.duration_sec;
            }
        }
        t -= frozen_accum;
    }
    if let Some(curve) = tr.speed_curve.as_ref() {
        if !curve.is_empty() {
            let mut pts = curve.clone();
            pts.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
            let mut remapped = scene.start_sec;
            let mut cursor = remapped;
            let mut cur_speed = if pts[0].time_sec <= cursor { pts[0].speed } else { 1.0 };
            for pt in pts {
                if pt.time_sec <= cursor {
                    cur_speed = pt.speed;
                    continue;
                }
                if t <= pt.time_sec {
                    remapped += (t - cursor).max(0.0) * cur_speed;
                    cursor = t;
                    break;
                }
                remapped += (pt.time_sec - cursor) * cur_speed;
                cursor = pt.time_sec;
                cur_speed = pt.speed;
            }
            if t > cursor {
                remapped += (t - cursor) * cur_speed;
            }
            return remapped;
        }
    }
    t
}

fn v3_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_scale(v: Vec3, s: f64) -> Vec3 {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn v3_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v3_norm(v: Vec3) -> Vec3 {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let d = if l == 0.0 { 1.0 } else { l };
    [v[0] / d, v[1] / d, v[2] / d]
}

fn rotate_deg_vec3(v: Vec3, rot_deg: Vec3) -> Vec3 {
    let (sx, cx) = rot_deg[0].to_radians().sin_cos();
    let (sy, cy) = rot_deg[1].to_radians().sin_cos();
    let (sz, cz) = rot_deg[2].to_radians().sin_cos();
    let y1 = v[1] * cx - v[2] * sx;
    let z1 = v[1] * sx + v[2] * cx;
    let x2 = v[0] * cy + z1 * sy;
    let z2 = -v[0] * sy + z1 * cy;
    [x2 * cz - y1 * sz, x2 * sz + y1 * cz, z2]
}

fn evaluate_skeleton_bones(
    skel_opt: Option<&SkeletonConfig>,
    local_time_sec: f64,
) -> Vec<EvaluatedBoneState> {
    let Some(skel) = skel_opt else {
        return Vec::new();
    };
    let mut by_id: HashMap<&str, &SkeletonBoneConfig> = HashMap::new();
    for b in &skel.bones {
        by_id.insert(b.id.as_str(), b);
    }
    let mut heads: HashMap<String, Vec3> = HashMap::new();
    let mut tails: HashMap<String, Vec3> = HashMap::new();

    fn resolve_bone(
        id: &str,
        by_id: &HashMap<&str, &SkeletonBoneConfig>,
        heads: &mut HashMap<String, Vec3>,
        tails: &mut HashMap<String, Vec3>,
        visiting: &mut HashSet<String>,
    ) {
        if heads.contains_key(id) || !visiting.insert(id.to_string()) {
            return;
        }
        let Some(bone) = by_id.get(id).copied() else {
            return;
        };
        let mut head = bone.position;
        if let Some(pid) = bone.parent_id.as_deref() {
            if by_id.contains_key(pid) {
                resolve_bone(pid, by_id, heads, tails, visiting);
                if let Some(pt) = tails.get(pid) {
                    head = v3_add(*pt, bone.position);
                }
            }
        }
        let tail = v3_add(
            head,
            rotate_deg_vec3([0.0, bone.length, 0.0], bone.rotation.unwrap_or([0.0, 0.0, 0.0])),
        );
        heads.insert(id.to_string(), head);
        tails.insert(id.to_string(), tail);
        visiting.remove(id);
    }

    let mut visiting = HashSet::new();
    for b in &skel.bones {
        resolve_bone(&b.id, &by_id, &mut heads, &mut tails, &mut visiting);
    }

    if let Some(targets) = skel.ik_targets.as_ref() {
        for ik in targets {
            let mut chain: Vec<&SkeletonBoneConfig> = Vec::new();
            let mut cur_id = Some(ik.end_bone_id.as_str());
            while let Some(id) = cur_id {
                if chain.len() >= ik.chain_length {
                    break;
                }
                let Some(b) = by_id.get(id).copied() else {
                    break;
                };
                chain.insert(0, b);
                cur_id = b.parent_id.as_deref();
            }
            if chain.len() < 2 {
                continue;
            }
            let target_pos = interpolate_vec3(
                ik.keyframes.as_ref(),
                local_time_sec,
                ik.target_position,
                |p| p.position,
            );
            let pole = ik.pole_vector.unwrap_or([0.0, 0.0, 1.0]);
            if chain.len() == 2 && ik.solver.as_deref() != Some("fabrik") {
                let root_pos = heads.get(&chain[0].id).copied().unwrap_or([0.0, 0.0, 0.0]);
                let len1 = chain[0].length;
                let len2 = chain[1].length;
                let to_target = v3_sub(target_pos, root_pos);
                let raw_dist =
                    (to_target[0] * to_target[0] + to_target[1] * to_target[1] + to_target[2] * to_target[2])
                        .sqrt();
                let d = raw_dist
                    .max((len1 - len2).abs() + 0.01)
                    .min(len1 + len2 - 0.01);
                let fwd = if raw_dist > 1e-5 {
                    v3_scale(to_target, 1.0 / raw_dist)
                } else {
                    [0.0, 1.0, 0.0]
                };
                let pdot = pole[0] * fwd[0] + pole[1] * fwd[1] + pole[2] * fwd[2];
                let proj = v3_sub(pole, v3_scale(fwd, pdot));
                let plen = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
                let bend = if plen > 1e-4 {
                    v3_scale(proj, 1.0 / plen)
                } else {
                    v3_norm(v3_cross(
                        fwd,
                        if fwd[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] },
                    ))
                };
                let cos_a = ((len1 * len1 + d * d - len2 * len2) / (2.0 * len1 * d).max(1e-6))
                    .clamp(-1.0, 1.0);
                let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
                let mid_pos = v3_add(
                    root_pos,
                    v3_add(v3_scale(fwd, len1 * cos_a), v3_scale(bend, len1 * sin_a)),
                );
                let end_pos = v3_add(root_pos, v3_scale(fwd, d));
                heads.insert(chain[0].id.clone(), root_pos);
                tails.insert(chain[0].id.clone(), mid_pos);
                heads.insert(chain[1].id.clone(), mid_pos);
                tails.insert(chain[1].id.clone(), end_pos);
            } else {
                let mut joints: Vec<Vec3> = vec![heads.get(&chain[0].id).copied().unwrap_or([0.0, 0.0, 0.0])];
                let mut lens = Vec::new();
                for b in &chain {
                    joints.push(tails.get(&b.id).copied().unwrap_or([0.0, 0.0, 0.0]));
                    lens.push(b.length);
                }
                let root_fixed = joints[0];
                for _ in 0..12 {
                    let last = joints.len() - 1;
                    joints[last] = target_pos;
                    for i in (0..last).rev() {
                        let d = v3_norm(v3_sub(joints[i], joints[i + 1]));
                        joints[i] = v3_add(joints[i + 1], v3_scale(d, lens[i]));
                    }
                    joints[0] = root_fixed;
                    for i in 0..last {
                        let d = v3_norm(v3_sub(joints[i + 1], joints[i]));
                        joints[i + 1] = v3_add(joints[i], v3_scale(d, lens[i]));
                    }
                }
                for (i, b) in chain.iter().enumerate() {
                    heads.insert(b.id.clone(), joints[i]);
                    tails.insert(b.id.clone(), joints[i + 1]);
                }
            }
        }
    }

    skel.bones
        .iter()
        .map(|b| {
            let head = heads.get(&b.id).copied().unwrap_or(b.position);
            let tail = tails
                .get(&b.id)
                .copied()
                .unwrap_or([head[0], head[1] + b.length, head[2]]);
            EvaluatedBoneState {
                id: b.id.clone(),
                world_head: head,
                world_tail: tail,
                radius: b.radius.unwrap_or(8.0),
                color: b.color.clone().unwrap_or_else(|| "#CBD5E1".to_string()),
            }
        })
        .collect()
}

fn interpolate_discrete_string(
    keyframes: Option<&Vec<LayerKeyframe>>,
    time_sec: f64,
    fallback: &str,
    pick: impl Fn(&KeyframeProperties) -> Option<&str>,
) -> String {
    let Some(kfs) = keyframes else {
        return fallback.to_string();
    };
    let mut relevant: Vec<(f64, &str)> = kfs
        .iter()
        .filter_map(|k| pick(&k.properties).map(|v| (k.time_sec, v)))
        .collect();
    relevant.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut active = fallback.to_string();
    for (t, val) in relevant {
        if time_sec >= t {
            active = val.to_string();
        }
    }
    active
}

fn evaluate_character_rig_state(
    layer: &Layer,
    local_time_sec: f64,
    time_sec: f64,
    vy: f64,
) -> EvaluatedCharacterState {
    let kfs = layer.keyframes.as_ref();
    let expression = interpolate_discrete_string(
        kfs,
        time_sec,
        layer.expression.as_deref().unwrap_or("neutral"),
        |p| p.expression.as_deref(),
    );
    let pose = interpolate_discrete_string(
        kfs,
        time_sec,
        layer.pose.as_deref().unwrap_or("idle"),
        |p| p.pose.as_deref(),
    );

    let first_byte = layer.id.bytes().next().unwrap_or(0) as u32;
    let seed = layer.seed.unwrap_or(1337) ^ first_byte;
    let blink_amount = if layer.auto_blink != Some(false) {
        let cycle_sec = 3.4 + ((seed % 13) as f64 / 13.0) * 1.3;
        let phase = (local_time_sec + (seed % 100) as f64 * 0.03).rem_euclid(cycle_sec);
        let blink_dur = 0.14;
        if phase >= cycle_sec - blink_dur {
            let u = (phase - (cycle_sec - blink_dur)) / blink_dur;
            (u * std::f64::consts::PI).sin().clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mouth_open = interpolate_f64(
        kfs,
        time_sec,
        layer.mouth_open.unwrap_or(0.0),
        |p| p.mouth_open,
    )
    .clamp(0.0, 1.0);
    let mouth_viseme = if mouth_open < 0.12 {
        "closed"
    } else if mouth_open > 0.55 {
        "ah"
    } else {
        "oh"
    }
    .to_string();

    let squash_mult = match layer.squash_stretch.as_ref() {
        Some(serde_json::Value::Bool(false)) => 0.0,
        Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or(0.24),
        _ => 0.24,
    };
    let stretch_delta = ((vy.abs() / 900.0) * squash_mult).clamp(-0.22, 0.28);
    let sy = 1.0 + stretch_delta;
    let sx = 1.0 / sy.max(0.1).sqrt();

    EvaluatedCharacterState {
        style: layer
            .style
            .clone()
            .unwrap_or_else(|| "2.7d-toon".to_string()),
        expression,
        pose,
        blink_amount,
        mouth_viseme,
        mouth_open,
        squash_scale: [sx, sy, sx],
        accessories: layer.accessories.clone().unwrap_or_default(),
    }
}

fn evaluate_video_source_time(layer: &Layer, local_time_sec: f64) -> f64 {
    let rate = layer.playback_rate.unwrap_or(1.0).max(0.05);
    let trim_start = layer.trim_start.unwrap_or(0.0).max(0.0);
    let raw_elapsed = local_time_sec.max(0.0) * rate;
    if let Some(trim_end) = layer.trim_end {
        if trim_end > trim_start {
            let span = trim_end - trim_start;
            if layer.loop_clip == Some(true) {
                return trim_start + (raw_elapsed % span);
            }
            return (trim_start + raw_elapsed).min(trim_end);
        }
    }
    trim_start + raw_elapsed
}

pub fn evaluate_frame(project: &KinetaProject, frame_index: u32) -> EvaluatedFrameState {
    let timeline = prebake_physics_timeline(project, frame_index + 1);
    let physics_map = timeline.get(frame_index as usize);
    evaluate_frame_with_physics(project, frame_index, physics_map)
}

pub fn evaluate_frame_with_physics(
    project: &KinetaProject,
    frame_index: u32,
    prebaked_physics: Option<&HashMap<String, (Vec3, Vec3)>>,
) -> EvaluatedFrameState {
    evaluate_frame_with_options(project, frame_index, prebaked_physics, 0.0, None)
}

pub fn evaluate_frame_with_options(
    project: &KinetaProject,
    frame_index: u32,
    prebaked_physics: Option<&HashMap<String, (Vec3, Vec3)>>,
    subframe_offset: f64,
    scene_index_override: Option<usize>,
) -> EvaluatedFrameState {
    let fps = project.canvas.fps.max(1.0);
    let wall_time_sec = (((frame_index as f64) + subframe_offset) / fps).max(0.0);
    let scene_idx = scene_index_override
        .filter(|&i| i < project.scenes.len())
        .unwrap_or_else(|| {
            project
                .scenes
                .iter()
                .position(|s| wall_time_sec >= s.start_sec && wall_time_sec <= s.end_sec)
                .unwrap_or(0)
        });
    let scene = &project.scenes[scene_idx];
    let time_sec = remap_scene_time(scene, wall_time_sec);

    let background_color = scene
        .background_color
        .clone()
        .unwrap_or_else(|| project.canvas.background_color.clone());
    let env_cfg = scene.environment.as_ref().or(project.environment.as_ref());
    let environment = EvaluatedEnvironmentState {
        sky_top_color: env_cfg
            .and_then(|e| e.sky_top_color.clone())
            .unwrap_or_else(|| background_color.clone()),
        sky_bottom_color: env_cfg
            .and_then(|e| e.sky_bottom_color.clone())
            .unwrap_or_else(|| background_color.clone()),
        sun_direction: env_cfg
            .and_then(|e| e.sun_direction)
            .unwrap_or([0.45, 0.72, 0.52]),
        sun_color: env_cfg
            .and_then(|e| e.sun_color.clone())
            .unwrap_or_else(|| "#FFF2D6".to_string()),
        fog: env_cfg.and_then(|e| e.fog.clone()).unwrap_or(FogConfig {
            enabled: false,
            color: background_color.clone(),
            near: 400.0,
            far: 2000.0,
        }),
        bloom: env_cfg
            .and_then(|e| e.bloom.clone())
            .unwrap_or(BloomConfig {
                enabled: false,
                threshold: 0.72,
                intensity: 0.45,
            }),
        god_rays: env_cfg
            .and_then(|e| e.god_rays.clone())
            .unwrap_or(GodRaysConfig {
                enabled: false,
                intensity: 0.55,
                decay: 0.94,
                density: 0.85,
                samples: Some(24),
            }),
        reflections: env_cfg
            .and_then(|e| e.reflections.clone())
            .unwrap_or(ReflectionsConfig {
                enabled: false,
                plane_y: Some(-120.0),
                intensity: 0.4,
                roughness: Some(0.15),
            }),
        ssao: env_cfg.and_then(|e| e.ssao.clone()).unwrap_or_default(),
        post_process: env_cfg
            .and_then(|e| e.post_process.clone())
            .unwrap_or_default(),
    };

    let empty_phys = HashMap::new();
    let physics_map = prebaked_physics.unwrap_or(&empty_phys);

    struct LocalEval<'a> {
        layer: &'a Layer,
        active: bool,
        local_pos: Vec3,
        local_rot: Vec3,
        local_scale: Vec3,
        local_mat: [f64; 16],
        opacity: f64,
        trim_start: f64,
        trim_end: f64,
        trim_offset: f64,
        morph_progress: f64,
        emissive_override: Option<f64>,
        evaluated_bones: Vec<EvaluatedBoneState>,
        character_state: Option<EvaluatedCharacterState>,
        video_source_time_sec: Option<f64>,
    }

    let mut local_map: HashMap<String, LocalEval> = HashMap::new();
    for layer in &scene.layers {
        let active =
            layer.visible != Some(false) && time_sec >= layer.start_sec && time_sec <= layer.end_sec;
        let kfs = layer.keyframes.as_ref();
        let mut position = interpolate_vec3(kfs, time_sec, layer.transform.position, |p| p.position);
        let prev_pos = interpolate_vec3(
            kfs,
            (time_sec - 1.0 / fps).max(layer.start_sec),
            layer.transform.position,
            |p| p.position,
        );
        let mut rotation = interpolate_vec3(kfs, time_sec, layer.transform.rotation, |p| p.rotation);
        let scale = interpolate_vec3(kfs, time_sec, layer.transform.scale, |p| p.scale);
        let opacity = interpolate_f64(kfs, time_sec, layer.opacity.unwrap_or(1.0), |p| p.opacity)
            .clamp(0.0, 1.0);
        let trim_start = interpolate_f64(
            kfs,
            time_sec,
            layer.vector.as_ref().and_then(|v| v.trim_start).unwrap_or(0.0),
            |p| p.trim_start,
        );
        let trim_end = interpolate_f64(
            kfs,
            time_sec,
            layer.vector.as_ref().and_then(|v| v.trim_end).unwrap_or(1.0),
            |p| p.trim_end,
        );
        let trim_offset = interpolate_f64(
            kfs,
            time_sec,
            layer.vector.as_ref().and_then(|v| v.trim_offset).unwrap_or(0.0),
            |p| p.trim_offset,
        );
        let morph_progress = interpolate_f64(
            kfs,
            time_sec,
            layer.vector.as_ref().and_then(|v| v.morph_progress).unwrap_or(0.0),
            |p| p.morph_progress,
        );
        let has_em_kf = kfs
            .map(|list| list.iter().any(|k| k.properties.emissive_intensity.is_some()))
            .unwrap_or(false);
        let emissive_override = if has_em_kf {
            Some(interpolate_f64(
                kfs,
                time_sec,
                layer.material.as_ref().and_then(|m| m.emissive_intensity).unwrap_or(0.0),
                |p| p.emissive_intensity,
            ))
        } else {
            None
        };

        let vy = (position[1] - prev_pos[1]) * fps;
        if let Some((phys_pos, phys_rot)) = physics_map.get(&layer.id) {
            position = *phys_pos;
            rotation = *phys_rot;
        }

        let local_time_sec = time_sec - layer.start_sec;
        let evaluated_bones =
            evaluate_skeleton_bones(layer.skeleton.as_ref(), local_time_sec);
        let character_state = if layer.kind == "characterRig" {
            Some(evaluate_character_rig_state(layer, local_time_sec, time_sec, vy))
        } else {
            None
        };
        let video_source_time_sec = if layer.kind == "video" {
            Some(evaluate_video_source_time(layer, local_time_sec))
        } else {
            None
        };

        local_map.insert(
            layer.id.clone(),
            LocalEval {
                layer,
                active,
                local_pos: position,
                local_rot: rotation,
                local_scale: scale,
                local_mat: mat4_from_trs(position, rotation, scale),
                opacity,
                trim_start,
                trim_end,
                trim_offset,
                morph_progress,
                emissive_override,
                evaluated_bones,
                character_state,
                video_source_time_sec,
            },
        );
    }

    fn resolve_world_mat(
        id: &str,
        local_map: &HashMap<String, LocalEval>,
        cache: &mut HashMap<String, [f64; 16]>,
        visiting: &mut HashSet<String>,
    ) -> Option<[f64; 16]> {
        if let Some(m) = cache.get(id) {
            return Some(*m);
        }
        let entry = local_map.get(id)?;
        if !visiting.insert(id.to_string()) {
            return Some(entry.local_mat);
        }
        let world_mat = if let Some(pid) = entry.layer.parent_id.as_deref() {
            if pid != id && local_map.contains_key(pid) {
                if let Some(p_mat) = resolve_world_mat(pid, local_map, cache, visiting) {
                    mat4_mul(&p_mat, &entry.local_mat)
                } else {
                    entry.local_mat
                }
            } else {
                entry.local_mat
            }
        } else {
            entry.local_mat
        };
        visiting.remove(id);
        cache.insert(id.to_string(), world_mat);
        Some(world_mat)
    }

    let mut world_mats: HashMap<String, [f64; 16]> = HashMap::new();
    let mut visiting = HashSet::new();
    for layer in &scene.layers {
        resolve_world_mat(&layer.id, &local_map, &mut world_mats, &mut visiting);
    }

    let mut layer_positions = HashMap::new();
    let mut pre_layers = Vec::new();
    for layer in &scene.layers {
        let Some(entry) = local_map.get(&layer.id) else {
            continue;
        };
        let Some(world_mat) = world_mats.get(&layer.id).copied() else {
            continue;
        };
        let (position, rotation, scale) = if layer.parent_id.is_some() {
            extract_trs_from_mat4(&world_mat)
        } else {
            (entry.local_pos, entry.local_rot, entry.local_scale)
        };
        layer_positions.insert(layer.id.clone(), position);
        if !entry.active {
            continue;
        }
        pre_layers.push((entry, position, rotation, scale, world_mat));
    }

    let cam_rig = scene.camera.as_ref().unwrap_or(&project.camera);
    let mut camera_pos =
        interpolate_vec3(cam_rig.keyframes.as_ref(), time_sec, cam_rig.position, |p| p.position);
    let mut camera_target =
        interpolate_vec3(cam_rig.keyframes.as_ref(), time_sec, cam_rig.target, |p| p.target);
    let camera_fov =
        interpolate_f64(cam_rig.keyframes.as_ref(), time_sec, cam_rig.fov, |p| p.fov);

    if let Some(mode) = cam_rig.rig_mode.as_deref() {
        if mode == "orbit" {
            let deg_s = cam_rig.orbit_speed_deg_per_sec.unwrap_or(16.0);
            let theta = (deg_s * time_sec).to_radians();
            let dx = camera_pos[0] - camera_target[0];
            let dz = camera_pos[2] - camera_target[2];
            camera_pos[0] = camera_target[0] + dx * theta.cos() + dz * theta.sin();
            camera_pos[2] = camera_target[2] - dx * theta.sin() + dz * theta.cos();
        } else if mode == "followLayer" {
            if let Some(follow_id) = cam_rig.follow_layer_id.as_ref() {
                if let Some(tracked) = layer_positions.get(follow_id) {
                    let off = [
                        camera_pos[0] - camera_target[0],
                        camera_pos[1] - camera_target[1],
                        camera_pos[2] - camera_target[2],
                    ];
                    camera_target = *tracked;
                    camera_pos = [
                        tracked[0] + off[0],
                        tracked[1] + off[1],
                        tracked[2] + off[2],
                    ];
                }
            }
        }
    }

    let base_dof = cam_rig
        .dof
        .clone()
        .or_else(|| cam_rig.depth_of_field.clone())
        .or_else(|| project.depth_of_field.clone())
        .map(|mut d| {
            let kfs = cam_rig.keyframes.as_ref();
            d.focal_distance = interpolate_f64(kfs, time_sec, d.focal_distance, |p| {
                p.focus_distance.or(p.focal_distance)
            });
            d.aperture = interpolate_f64(kfs, time_sec, d.aperture, |p| p.aperture);
            d
        });

    let motion_blur = cam_rig
        .motion_blur
        .clone()
        .or_else(|| project.motion_blur.clone())
        .or_else(|| {
            project.canvas.shutter_angle.and_then(|ang| {
                if ang > 0.0 {
                    Some(MotionBlurConfig {
                        enabled: Some(true),
                        shutter_angle: Some(ang),
                        samples: project.canvas.motion_blur_samples.or(Some(4)),
                    })
                } else {
                    None
                }
            })
        });

    let active_transition = scene.transition_out.as_ref().and_then(|t_out| {
        if t_out.transition_type == "cut" || scene_idx + 1 >= project.scenes.len() {
            return None;
        }
        let dur = t_out
            .duration_seconds
            .or(t_out.duration_sec)
            .unwrap_or(0.35)
            .max(0.05);
        let trans_start = scene.end_sec - dur;
        if wall_time_sec >= trans_start && wall_time_sec <= scene.end_sec {
            let progress = ((wall_time_sec - trans_start) / dur).clamp(0.0, 1.0);
            let default_ease = EasingSpec::Preset("easeInOutCubic".to_string());
            let eased_progress = evaluate_easing(
                progress,
                t_out.easing.as_ref().or(Some(&default_ease)),
                dur,
            );
            Some(EvaluatedTransitionState {
                transition_type: t_out.transition_type.clone(),
                progress,
                eased_progress,
                direction: t_out.direction.clone().unwrap_or_else(|| "left".to_string()),
                outgoing_scene_index: scene_idx,
                incoming_scene_index: scene_idx + 1,
            })
        } else {
            None
        }
    });

    let mut active_layers: Vec<EvaluatedLayerState> = pre_layers
        .into_iter()
        .map(|(entry, position, rotation, scale, world_matrix)| {
            let dx = position[0] - camera_pos[0];
            let dy = position[1] - camera_pos[1];
            let dz = position[2] - camera_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            EvaluatedLayerState {
                id: entry.layer.id.clone(),
                kind: entry.layer.kind.clone(),
                local_time_sec: time_sec - entry.layer.start_sec,
                position,
                rotation,
                scale,
                world_matrix,
                opacity: entry.opacity,
                trim_start: entry.trim_start,
                trim_end: entry.trim_end,
                trim_offset: entry.trim_offset,
                morph_progress: entry.morph_progress,
                emissive_override: entry.emissive_override,
                evaluated_bones: entry.evaluated_bones.clone(),
                character_state: entry.character_state.clone(),
                video_source_time_sec: entry.video_source_time_sec,
                camera_distance: dist,
                layer: entry.layer.clone(),
            }
        })
        .collect();

    active_layers.sort_by(|a, b| b.camera_distance.total_cmp(&a.camera_distance));

    let timeline_opt = project
        .captions
        .as_ref()
        .and_then(|c| c.word_timeline.as_ref())
        .or(project.word_timeline.as_ref());

    let active_caption = if project.captions.as_ref().and_then(|c| c.enabled) == Some(false) {
        None
    } else {
        timeline_opt.and_then(|words| {
            let idx = words
                .iter()
                .position(|w| time_sec >= w.start_sec && time_sec <= w.end_sec)?;
            let start = (idx / 2) * 2;
            let end = (start + 2).min(words.len());
            let phrase = words[start..end]
                .iter()
                .map(|w| w.word.to_uppercase())
                .collect::<Vec<_>>()
                .join(" ");
            let cap_cfg = project.captions.as_ref();
            let style = cap_cfg
                .map(|c| c.style.clone())
                .unwrap_or_else(|| "word-pop-stroke".to_string());
            let highlight_color = cap_cfg
                .and_then(|c| c.highlight_color.clone())
                .unwrap_or_else(|| "#E2E4E9".to_string());
            let alert_color = cap_cfg
                .and_then(|c| c.alert_color.clone())
                .unwrap_or_else(|| "#F59E0B".to_string());
            let emphasis = words[idx].emphasis.as_deref().unwrap_or("normal");
            let color = if emphasis == "alert" {
                alert_color.clone()
            } else if emphasis == "highlight" {
                highlight_color.clone()
            } else {
                "#FFFFFF".to_string()
            };
            let back_out = EasingSpec::Preset("back.out".to_string());
            let eval_words = words[start..end]
                .iter()
                .map(|w| {
                    let is_active = time_sec >= w.start_sec && time_sec <= w.end_sec;
                    let pop_scale = if is_active {
                        let p = ((time_sec - w.start_sec) / 0.16).clamp(0.0, 1.0);
                        let eased = evaluate_easing(p, Some(&back_out), 0.16);
                        0.88 + 0.28 * eased
                    } else {
                        1.0
                    };
                    EvaluatedCaptionWord {
                        word: w.word.clone(),
                        active: is_active,
                        pop_scale,
                        emphasis: w.emphasis.clone().unwrap_or_else(|| "normal".to_string()),
                    }
                })
                .collect();
            Some(EvaluatedCaptionLine {
                style,
                text: phrase,
                color,
                highlight_color,
                alert_color,
                words: eval_words,
                position_y: cap_cfg.and_then(|c| c.position_y).unwrap_or(0.84),
                font_size: cap_cfg.and_then(|c| c.font_size).unwrap_or(46.0),
            })
        })
    };

    EvaluatedFrameState {
        frame_index,
        time_sec: wall_time_sec,
        remapped_time_sec: time_sec,
        width: project.canvas.width,
        height: project.canvas.height,
        background_color,
        environment,
        camera_pos,
        camera_target,
        camera_fov,
        dof: base_dof,
        motion_blur,
        active_transition,
        layers: active_layers,
        lights: scene.lights.clone().unwrap_or_else(|| project.lights.clone()),
        active_caption,
    }
}
