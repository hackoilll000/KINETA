use serde::{Deserialize, Serialize};
use std::collections::HashSet;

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
    #[serde(default)]
    pub wireframe: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Text2DConfig {
    pub content: String,
    #[serde(rename = "fontSize")]
    pub font_size: f64,
    pub color: String,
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
    pub text: Option<Text2DConfig>,
    pub vector: Option<Vector2DConfig>,
    #[serde(rename = "meshType")]
    pub mesh_type: Option<String>,
    pub radius: Option<f64>,
    pub material: Option<Material3D>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub title: Option<String>,
    #[serde(rename = "metricValue")]
    pub metric_value: Option<String>,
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
    pub scenes: Vec<Scene>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedLayerState {
    pub id: String,
    pub kind: String,
    pub position: Vec3,
    pub rotation: Vec3,
    pub scale: Vec3,
    pub opacity: f64,
    pub camera_distance: f64,
    pub layer: Layer,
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
            if !matches!(layer.kind.as_str(), "2d" | "2.5d" | "3d") {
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
                let dx = 3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2);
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
                (-zeta * omega0 * sec).exp() * (-1.0 * (omega_d * sec).cos() + b * (omega_d * sec).sin())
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

pub fn evaluate_frame(project: &KinetaProject, frame_index: u32) -> EvaluatedFrameState {
    let fps = project.canvas.fps.max(1.0);
    let time_sec = (frame_index as f64) / fps;
    let scene = project
        .scenes
        .iter()
        .find(|s| time_sec >= s.start_sec && time_sec <= s.end_sec)
        .unwrap_or(&project.scenes[0]);

    let cam_rig = scene.camera.as_ref().unwrap_or(&project.camera);
    let camera_pos = interpolate_vec3(cam_rig.keyframes.as_ref(), time_sec, cam_rig.position, |p| p.position);
    let camera_target = interpolate_vec3(cam_rig.keyframes.as_ref(), time_sec, cam_rig.target, |p| p.target);
    let camera_fov = interpolate_f64(cam_rig.keyframes.as_ref(), time_sec, cam_rig.fov, |p| p.fov);

    let mut active_layers = Vec::new();
    for layer in &scene.layers {
        if layer.visible == Some(false) {
            continue;
        }
        if time_sec < layer.start_sec || time_sec > layer.end_sec {
            continue;
        }
        let kfs = layer.keyframes.as_ref();
        let position = interpolate_vec3(kfs, time_sec, layer.transform.position, |p| p.position);
        let rotation = interpolate_vec3(kfs, time_sec, layer.transform.rotation, |p| p.rotation);
        let scale = interpolate_vec3(kfs, time_sec, layer.transform.scale, |p| p.scale);
        let opacity = interpolate_f64(kfs, time_sec, layer.opacity.unwrap_or(1.0), |p| p.opacity).clamp(0.0, 1.0);

        let dx = position[0] - camera_pos[0];
        let dy = position[1] - camera_pos[1];
        let dz = position[2] - camera_pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();

        active_layers.push(EvaluatedLayerState {
            id: layer.id.clone(),
            kind: layer.kind.clone(),
            position,
            rotation,
            scale,
            opacity,
            camera_distance: dist,
            layer: layer.clone(),
        });
    }

    active_layers.sort_by(|a, b| b.camera_distance.total_cmp(&a.camera_distance));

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
    }
}
