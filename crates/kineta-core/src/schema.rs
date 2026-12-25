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
    pub fov: Option<f64>,
    #[serde(rename = "focalDistance")]
    pub focal_distance: Option<f64>,
    pub aperture: Option<f64>,
    pub target: Option<Vec3>,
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
    pub intensity: f64,
    pub position: Option<Vec3>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Material3D {
    pub color: String,
    pub metalness: f64,
    pub roughness: f64,
    #[serde(rename = "emissiveIntensity")]
    pub emissive_intensity: Option<f64>,
    #[serde(default)]
    pub wireframe: bool,
    #[serde(rename = "wireframeColor")]
    pub wireframe_color: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Text2DConfig {
    pub content: String,
    #[serde(rename = "fontSize")]
    pub font_size: f64,
    pub color: String,
    pub align: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Vector2DConfig {
    pub shape: String,
    pub radius: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub fill: Option<String>,
    pub stroke: Option<String>,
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
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RigidBodyConfig {
    #[serde(rename = "bodyType")]
    pub body_type: String,
    pub mass: f64,
    pub velocity: Option<Vec3>,
    #[serde(rename = "angularVelocity")]
    pub angular_velocity: Option<Vec3>,
    pub restitution: Option<f64>,
    pub friction: Option<f64>,
    pub radius: Option<f64>,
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
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Layer {
    pub id: String,
    pub name: String,
    pub kind: String,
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
    pub radius: Option<f64>,
    pub segments: Option<u32>,
    pub material: Option<Material3D>,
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
    pub camera: Option<CameraRig>,
    pub lights: Option<Vec<LightRig>>,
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
pub struct EvaluatedLayerState {
    pub id: String,
    pub kind: String,
    pub local_time_sec: f64,
    pub position: Vec3,
    pub rotation: Vec3,
    pub scale: Vec3,
    pub opacity: f64,
    pub camera_distance: f64,
    pub layer: Layer,
}

#[derive(Debug, Clone)]
pub struct EvaluatedCaptionLine {
    pub style: String,
    pub text: String,
    pub color: String,
    pub position_y: f64,
    pub font_size: f64,
}

#[derive(Debug, Clone)]
pub struct EvaluatedFrameState {
    pub frame_index: u32,
    pub time_sec: f64,
    pub width: u32,
    pub height: u32,
    pub background_color: String,
    pub camera_pos: Vec3,
    pub camera_target: Vec3,
    pub camera_fov: f64,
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
        for (l_idx, layer) in scene.layers.iter().enumerate() {
            if !seen.insert(layer.id.clone()) {
                errors.push(format!(
                    "scenes[{}].layers[{}].id: duplicate layer id \"{}\"",
                    s_idx, l_idx, layer.id
                ));
            }
            if !matches!(
                layer.kind.as_str(),
                "2d" | "2.5d" | "2.7d" | "3d" | "particles"
            ) {
                errors.push(format!(
                    "scenes[{}].layers[{}].kind: unsupported kind \"{}\"",
                    s_idx, l_idx, layer.kind
                ));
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

struct PhysicsBodySim {
    position: Vec3,
    rotation: Vec3,
    velocity: Vec3,
    angular_velocity: Vec3,
    radius: f64,
    restitution: f64,
    friction: f64,
    body_type: String,
    start_sec: f64,
    end_sec: f64,
}

fn simulate_physics_bodies(
    project: &KinetaProject,
    frame_index: u32,
) -> HashMap<String, (Vec3, Vec3)> {
    let mut out = HashMap::new();
    let Some(world) = project.physics.as_ref() else {
        return out;
    };
    if !world.enabled {
        return out;
    }

    let fps = project.canvas.fps.max(1.0);
    let dt = 1.0 / fps;
    let substeps = world.substeps.unwrap_or(4).clamp(1, 16);
    let sub_dt = dt / (substeps as f64);
    let air_drag = world.air_drag.unwrap_or(0.04);
    let default_rest = world.restitution.unwrap_or(0.62);

    let mut bodies: Vec<(String, PhysicsBodySim)> = Vec::new();
    for scene in &project.scenes {
        for layer in &scene.layers {
            if layer.visible == Some(false) {
                continue;
            }
            let Some(phys) = layer.physics.as_ref() else {
                continue;
            };
            let radius = phys.radius.unwrap_or_else(|| {
                layer
                    .radius
                    .map(|r| r * layer.transform.scale[0].abs().max(0.1) * 0.72)
                    .unwrap_or(48.0)
            });
            bodies.push((
                layer.id.clone(),
                PhysicsBodySim {
                    position: layer.transform.position,
                    rotation: layer.transform.rotation,
                    velocity: phys.velocity.unwrap_or([0.0, 0.0, 0.0]),
                    angular_velocity: phys.angular_velocity.unwrap_or([0.0, 0.0, 0.0]),
                    radius,
                    restitution: phys.restitution.unwrap_or(default_rest),
                    friction: phys.friction.unwrap_or(0.25),
                    body_type: phys.body_type.clone(),
                    start_sec: layer.start_sec,
                    end_sec: layer.end_sec,
                },
            ));
        }
    }

    for f in 1..=frame_index {
        let frame_start = ((f - 1) as f64) * dt;
        for s in 0..substeps {
            let t = frame_start + ((s + 1) as f64) * sub_dt;
            for (_, b) in &mut bodies {
                if t < b.start_sec || t > b.end_sec {
                    continue;
                }
                if b.body_type == "dynamic" {
                    let drag = (1.0 - air_drag * sub_dt).max(0.0);
                    b.velocity[0] = (b.velocity[0] + world.gravity[0] * sub_dt) * drag;
                    b.velocity[1] = (b.velocity[1] + world.gravity[1] * sub_dt) * drag;
                    b.velocity[2] = (b.velocity[2] + world.gravity[2] * sub_dt) * drag;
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
                if let Some(floor_y) = world.floor_y {
                    if b.body_type == "dynamic" && b.position[1] < floor_y + b.radius {
                        b.position[1] = floor_y + b.radius;
                        if b.velocity[1] < 0.0 {
                            let bounce = -b.velocity[1] * b.restitution;
                            b.velocity[1] = if bounce.abs() < 6.0 { 0.0 } else { bounce };
                        }
                        let fr = (1.0 - b.friction * sub_dt * 6.0).max(0.0);
                        b.velocity[0] *= fr;
                        b.velocity[2] *= fr;
                    }
                }
            }
        }
    }

    for (id, b) in bodies {
        if b.body_type == "dynamic" || b.body_type == "kinematic" {
            out.insert(id, (b.position, b.rotation));
        }
    }
    out
}

pub fn evaluate_frame(project: &KinetaProject, frame_index: u32) -> EvaluatedFrameState {
    let fps = project.canvas.fps.max(1.0);
    let time_sec = (frame_index as f64) / fps;
    let scene = project
        .scenes
        .iter()
        .find(|s| time_sec >= s.start_sec && time_sec <= s.end_sec)
        .unwrap_or(&project.scenes[0]);

    let physics_map = simulate_physics_bodies(project, frame_index);

    let mut layer_positions = HashMap::new();
    let mut pre_layers = Vec::new();
    for layer in &scene.layers {
        if layer.visible == Some(false) {
            continue;
        }
        if time_sec < layer.start_sec || time_sec > layer.end_sec {
            continue;
        }
        let kfs = layer.keyframes.as_ref();
        let mut position = interpolate_vec3(kfs, time_sec, layer.transform.position, |p| p.position);
        let mut rotation = interpolate_vec3(kfs, time_sec, layer.transform.rotation, |p| p.rotation);
        let scale = interpolate_vec3(kfs, time_sec, layer.transform.scale, |p| p.scale);
        let opacity = interpolate_f64(kfs, time_sec, layer.opacity.unwrap_or(1.0), |p| p.opacity)
            .clamp(0.0, 1.0);

        if let Some((phys_pos, phys_rot)) = physics_map.get(&layer.id) {
            position = *phys_pos;
            rotation = *phys_rot;
        }

        layer_positions.insert(layer.id.clone(), position);
        pre_layers.push((layer, position, rotation, scale, opacity));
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

    let mut active_layers: Vec<EvaluatedLayerState> = pre_layers
        .into_iter()
        .map(|(layer, position, rotation, scale, opacity)| {
            let dx = position[0] - camera_pos[0];
            let dy = position[1] - camera_pos[1];
            let dz = position[2] - camera_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            EvaluatedLayerState {
                id: layer.id.clone(),
                kind: layer.kind.clone(),
                local_time_sec: time_sec - layer.start_sec,
                position,
                rotation,
                scale,
                opacity,
                camera_distance: dist,
                layer: layer.clone(),
            }
        })
        .collect();

    active_layers.sort_by(|a, b| b.camera_distance.total_cmp(&a.camera_distance));

    let timeline_opt = project
        .captions
        .as_ref()
        .and_then(|c| c.word_timeline.as_ref())
        .or(project.word_timeline.as_ref());

    let active_caption = timeline_opt.and_then(|words| {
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
        let emphasis = words[idx].emphasis.as_deref().unwrap_or("normal");
        let color = if emphasis == "alert" {
            cap_cfg
                .and_then(|c| c.alert_color.clone())
                .unwrap_or_else(|| "#F59E0B".to_string())
        } else if emphasis == "highlight" {
            cap_cfg
                .and_then(|c| c.highlight_color.clone())
                .unwrap_or_else(|| "#E2E4E9".to_string())
        } else {
            "#FFFFFF".to_string()
        };
        Some(EvaluatedCaptionLine {
            style,
            text: phrase,
            color,
            position_y: cap_cfg.and_then(|c| c.position_y).unwrap_or(0.84),
            font_size: cap_cfg.and_then(|c| c.font_size).unwrap_or(46.0),
        })
    });

    EvaluatedFrameState {
        frame_index,
        time_sec,
        width: project.canvas.width,
        height: project.canvas.height,
        background_color: scene
            .background_color
            .clone()
            .unwrap_or_else(|| project.canvas.background_color.clone()),
        camera_pos,
        camera_target,
        camera_fov,
        layers: active_layers,
        lights: scene.lights.clone().unwrap_or_else(|| project.lights.clone()),
        active_caption,
    }
}
