use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use std::collections::HashMap;
use std::sync::OnceLock;

use crate::schema::{
    EvaluatedBoneState, EvaluatedFrameState, EvaluatedLayerState, FractureConfig,
    HeightNoiseConfig, Layer, PostProcessConfig, ProceduralTextureConfig, Vec3,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderPass {
    Beauty,
    Depth,
    Normal,
    Wireframe,
    Silhouette,
}

static DEFAULT_FONT: OnceLock<Option<FontArc>> = OnceLock::new();

fn load_default_ttf() -> Option<&'static FontArc> {
    DEFAULT_FONT
        .get_or_init(|| {
            let candidates = [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf",
                "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            ];
            for path in candidates {
                if let Ok(bytes) = std::fs::read(path) {
                    if let Ok(font) = FontArc::try_from_vec(bytes) {
                        return Some(font);
                    }
                }
            }
            None
        })
        .as_ref()
}

fn parse_hex_rgba(hex: &str, alpha_mul: f64) -> [u8; 4] {
    let clean = hex.trim_start_matches('#');
    if clean.len() >= 6 {
        let r = u8::from_str_radix(&clean[0..2], 16).unwrap_or(18);
        let g = u8::from_str_radix(&clean[2..4], 16).unwrap_or(18);
        let b = u8::from_str_radix(&clean[4..6], 16).unwrap_or(20);
        let a = if clean.len() >= 8 {
            u8::from_str_radix(&clean[6..8], 16).unwrap_or(255)
        } else {
            255
        };
        return [
            r,
            g,
            b,
            ((a as f64) * alpha_mul).round().clamp(0.0, 255.0) as u8,
        ];
    }
    [18, 18, 20, (255.0 * alpha_mul).round() as u8]
}

fn parse_hex_rgb01(hex: &str) -> [f64; 3] {
    let rgba = parse_hex_rgba(hex, 1.0);
    [
        rgba[0] as f64 / 255.0,
        rgba[1] as f64 / 255.0,
        rgba[2] as f64 / 255.0,
    ]
}

fn blend_pixel(buf: &mut [u8], width: u32, height: u32, x: i32, y: i32, rgba: [u8; 4]) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 || rgba[3] == 0 {
        return;
    }
    let idx = ((y as u32 * width + x as u32) * 4) as usize;
    let a = (rgba[3] as f32) / 255.0;
    let inv = 1.0 - a;
    buf[idx] = ((rgba[0] as f32) * a + (buf[idx] as f32) * inv).min(255.0) as u8;
    buf[idx + 1] = ((rgba[1] as f32) * a + (buf[idx + 1] as f32) * inv).min(255.0) as u8;
    buf[idx + 2] = ((rgba[2] as f32) * a + (buf[idx + 2] as f32) * inv).min(255.0) as u8;
    buf[idx + 3] = buf[idx + 3].max(rgba[3]);
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: Vec3) -> Vec3 {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / len, v[1] / len, v[2] / len]
}

struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }
    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6D2B79F5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

fn project_point(
    p: Vec3,
    cam_pos: Vec3,
    cam_target: Vec3,
    fov_deg: f64,
    width: u32,
    height: u32,
) -> Option<(f64, f64, f64)> {
    let f = normalize([
        cam_target[0] - cam_pos[0],
        cam_target[1] - cam_pos[1],
        cam_target[2] - cam_pos[2],
    ]);
    let up = [0.0, 1.0, 0.0];
    let r = normalize(cross(f, up));
    let u = cross(r, f);

    let rel = [p[0] - cam_pos[0], p[1] - cam_pos[1], p[2] - cam_pos[2]];
    let z = dot(rel, f);
    if z <= 10.0 {
        return None;
    }
    let x_cam = dot(rel, r);
    let y_cam = dot(rel, u);

    let focal = (height as f64) / (2.0 * (fov_deg.to_radians() * 0.5).tan());
    let sx = (width as f64) * 0.5 + (x_cam / z) * focal;
    let sy = (height as f64) * 0.5 - (y_cam / z) * focal;
    Some((sx, sy, z))
}

fn project_ortho_shadow(
    p: Vec3,
    light_pos: Vec3,
    size: usize,
) -> (f64, f64, f64) {
    let f = normalize([-light_pos[0], -light_pos[1], -light_pos[2]]);
    let ref_up = if f[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let r = normalize(cross(f, ref_up));
    let u = cross(r, f);
    let rel = [p[0] - light_pos[0], p[1] - light_pos[1], p[2] - light_pos[2]];
    let lx = dot(rel, r);
    let ly = dot(rel, u);
    let lz = dot(rel, f);
    let half = 750.0;
    let sx = ((lx / half) * 0.5 + 0.5) * (size as f64);
    let sy = (0.5 - (ly / half) * 0.5) * (size as f64);
    let depth = ((lz - 50.0) / 2550.0).clamp(0.0, 1.0);
    (sx, sy, depth)
}

fn transform_point_mat4(m: &[f64; 16], p: Vec3) -> Vec3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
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

fn draw_line_thick(
    buf: &mut [u8],
    width: u32,
    height: u32,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    thickness: f64,
    color: [u8; 4],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    let rad = ((thickness - 1.0) * 0.5).floor().max(0.0) as i32;
    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        let cx = (x0 + dx * t).round() as i32;
        let cy = (y0 + dy * t).round() as i32;
        for oy in -rad..=rad {
            for ox in -rad..=rad {
                if ox * ox + oy * oy <= (rad + 1) * (rad + 1) {
                    blend_pixel(buf, width, height, cx + ox, cy + oy, color);
                }
            }
        }
    }
}

fn draw_filled_circle(
    buf: &mut [u8],
    width: u32,
    height: u32,
    cx: f64,
    cy: f64,
    radius: f64,
    fill: [u8; 4],
) {
    let r = radius.max(1.0);
    let r2 = r * r;
    let x0 = (cx - r).floor().max(0.0) as i32;
    let x1 = (cx + r).ceil().min((width as i32) - 1) as i32;
    let y0 = (cy - r).floor().max(0.0) as i32;
    let y1 = (cy + r).ceil().min((height as i32) - 1) as i32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = (x as f64) - cx;
            let dy = (y as f64) - cy;
            if dx * dx + dy * dy <= r2 {
                blend_pixel(buf, width, height, x, y, fill);
            }
        }
    }
}

fn draw_soft_radial_blob(
    buf: &mut [u8],
    width: u32,
    height: u32,
    cx: f64,
    cy: f64,
    radius: f64,
    rgb: [u8; 3],
    max_alpha: f64,
) {
    let r = radius.max(2.0);
    let inv_r2 = 1.0 / (r * r);
    let x0 = (cx - r).floor().max(0.0) as i32;
    let x1 = (cx + r).ceil().min((width as i32) - 1) as i32;
    let y0 = (cy - r).floor().max(0.0) as i32;
    let y1 = (cy + r).ceil().min((height as i32) - 1) as i32;
    for y in y0..=y1 {
        let dy = (y as f64) - cy;
        for x in x0..=x1 {
            let dx = (x as f64) - cx;
            let d2 = (dx * dx + dy * dy) * inv_r2;
            if d2 >= 1.0 {
                continue;
            }
            let falloff = (1.0 - d2) * (1.0 - d2);
            let a = (255.0 * max_alpha * falloff).round().clamp(0.0, 255.0) as u8;
            if a > 0 {
                blend_pixel(buf, width, height, x, y, [rgb[0], rgb[1], rgb[2], a]);
            }
        }
    }
}

fn draw_filled_rect(
    buf: &mut [u8],
    width: u32,
    height: u32,
    x0_raw: f64,
    y0_raw: f64,
    rw: f64,
    rh: f64,
    fill: [u8; 4],
    border: Option<[u8; 4]>,
) {
    let x0 = x0_raw.round() as i32;
    let x1 = (x0_raw + rw).round() as i32;
    let y0 = y0_raw.round() as i32;
    let y1 = (y0_raw + rh).round() as i32;

    for y in y0.max(0)..y1.min(height as i32) {
        for x in x0.max(0)..x1.min(width as i32) {
            let is_edge = x == x0 || x == x1 - 1 || y == y0 || y == y1 - 1;
            if let Some(b_col) = border.filter(|_| is_edge) {
                blend_pixel(buf, width, height, x, y, b_col);
                continue;
            }
            blend_pixel(buf, width, height, x, y, fill);
        }
    }
}

fn fill_polygon_scanline(
    buf: &mut [u8],
    width: u32,
    height: u32,
    points: &[[f64; 2]],
    fill: [u8; 4],
) {
    if points.len() < 3 || fill[3] == 0 {
        return;
    }
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in points {
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let ys = min_y.floor().max(0.0) as i32;
    let ye = max_y.ceil().min((height as i32) - 1) as i32;
    for y in ys..=ye {
        let py = (y as f64) + 0.5;
        let mut xs = Vec::new();
        for i in 0..points.len() {
            let p0 = points[i];
            let p1 = points[(i + 1) % points.len()];
            if (p0[1] <= py && p1[1] > py) || (p1[1] <= py && p0[1] > py) {
                xs.push(p0[0] + ((py - p0[1]) / (p1[1] - p0[1])) * (p1[0] - p0[0]));
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        for pair in xs.chunks_exact(2) {
            let x0 = pair[0].floor().max(0.0) as i32;
            let x1 = pair[1].ceil().min((width as i32) - 1) as i32;
            for x in x0..=x1 {
                blend_pixel(buf, width, height, x, y, fill);
            }
        }
    }
}

fn rasterize_triangle_z(
    buf: &mut [u8],
    z_buf: &mut [f64],
    width: u32,
    height: u32,
    v0: (f64, f64, f64),
    v1: (f64, f64, f64),
    v2: (f64, f64, f64),
    color: [u8; 4],
) {
    let min_x = v0.0.min(v1.0).min(v2.0).floor().max(0.0) as i32;
    let max_x = v0.0.max(v1.0).max(v2.0).ceil().min((width as i32) - 1) as i32;
    let min_y = v0.1.min(v1.1).min(v2.1).floor().max(0.0) as i32;
    let max_y = v0.1.max(v1.1).max(v2.1).ceil().min((height as i32) - 1) as i32;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let area = (v1.0 - v0.0) * (v2.1 - v0.1) - (v1.1 - v0.1) * (v2.0 - v0.0);
    if area.abs() < 0.01 {
        return;
    }
    let inv_area = 1.0 / area;

    for y in min_y..=max_y {
        let py = (y as f64) + 0.5;
        for x in min_x..=max_x {
            let px = (x as f64) + 0.5;
            let w0 = ((v1.0 - px) * (v2.1 - py) - (v1.1 - py) * (v2.0 - px)) * inv_area;
            let w1 = ((v2.0 - px) * (v0.1 - py) - (v2.1 - py) * (v0.0 - px)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 < -0.001 || w1 < -0.001 || w2 < -0.001 {
                continue;
            }
            let depth = w0 * v0.2 + w1 * v1.2 + w2 * v2.2;
            let z_idx = (y as u32 * width + x as u32) as usize;
            if depth < z_buf[z_idx] {
                z_buf[z_idx] = depth;
                blend_pixel(buf, width, height, x, y, color);
            }
        }
    }
}

fn rasterize_depth_only(
    z_buf: &mut [f64],
    size: usize,
    v0: (f64, f64, f64),
    v1: (f64, f64, f64),
    v2: (f64, f64, f64),
) {
    let min_x = v0.0.min(v1.0).min(v2.0).floor().max(0.0) as i32;
    let max_x = v0.0.max(v1.0).max(v2.0).ceil().min((size as i32) - 1) as i32;
    let min_y = v0.1.min(v1.1).min(v2.1).floor().max(0.0) as i32;
    let max_y = v0.1.max(v1.1).max(v2.1).ceil().min((size as i32) - 1) as i32;
    if min_x > max_x || min_y > max_y {
        return;
    }
    let area = (v1.0 - v0.0) * (v2.1 - v0.1) - (v1.1 - v0.1) * (v2.0 - v0.0);
    if area.abs() < 0.01 {
        return;
    }
    let inv_area = 1.0 / area;

    for y in min_y..=max_y {
        let py = (y as f64) + 0.5;
        for x in min_x..=max_x {
            let px = (x as f64) + 0.5;
            let w0 = ((v1.0 - px) * (v2.1 - py) - (v1.1 - py) * (v2.0 - px)) * inv_area;
            let w1 = ((v2.0 - px) * (v0.1 - py) - (v2.1 - py) * (v0.0 - px)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 < -0.001 || w1 < -0.001 || w2 < -0.001 {
                continue;
            }
            let d = w0 * v0.2 + w1 * v1.2 + w2 * v2.2;
            let idx = (y as usize) * size + (x as usize);
            if d < z_buf[idx] {
                z_buf[idx] = d;
            }
        }
    }
}

fn hash2i(ix: i32, iz: i32, seed: i32) -> f64 {
    let mut h = ix
        .wrapping_mul(374_761_393)
        .wrapping_add(iz.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    let uh = (h as u32) ^ ((h as u32) >> 13);
    h = (uh as i32).wrapping_mul(1_274_126_177);
    let final_u = (h as u32) ^ ((h as u32) >> 16);
    ((final_u % 100_000) as f64) / 100_000.0
}

fn hash3i(ix: i32, iy: i32, iz: i32, seed: i32) -> f64 {
    let mut h = ix
        .wrapping_mul(374_761_393)
        .wrapping_add(iy.wrapping_mul(668_265_263))
        .wrapping_add(iz.wrapping_mul(2_147_483_647))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    let uh = (h as u32) ^ ((h as u32) >> 13);
    h = (uh as i32).wrapping_mul(1_274_126_177);
    let final_u = (h as u32) ^ ((h as u32) >> 16);
    ((final_u % 100_000) as f64) / 100_000.0
}

fn noise_3d(x: f64, y: f64, z: f64, seed: i32) -> f64 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let fz = z - iz as f64;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let n000 = hash3i(ix, iy, iz, seed);
    let n100 = hash3i(ix + 1, iy, iz, seed);
    let n010 = hash3i(ix, iy + 1, iz, seed);
    let n110 = hash3i(ix + 1, iy + 1, iz, seed);
    let n001 = hash3i(ix, iy, iz + 1, seed);
    let n101 = hash3i(ix + 1, iy, iz + 1, seed);
    let n011 = hash3i(ix, iy + 1, iz + 1, seed);
    let n111 = hash3i(ix + 1, iy + 1, iz + 1, seed);

    let nx00 = n000 + (n100 - n000) * ux;
    let nx10 = n010 + (n110 - n010) * ux;
    let nx01 = n001 + (n101 - n001) * ux;
    let nx11 = n011 + (n111 - n011) * ux;
    let nxy0 = nx00 + (nx10 - nx00) * uy;
    let nxy1 = nx01 + (nx11 - nx01) * uy;
    nxy0 + (nxy1 - nxy0) * uz
}

fn fbm_3d(x: f64, y: f64, z: f64, seed: i32, octaves: u32) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    let oct = octaves.clamp(1, 6);
    for i in 0..oct {
        sum += amp * noise_3d(x * freq, y * freq, z * freq, seed.wrapping_add((i as i32) * 97));
        norm += amp;
        amp *= 0.5;
        freq *= 2.02;
    }
    sum / norm.max(1e-6)
}

fn evaluate_procedural_value(pos: Vec3, cfg: &ProceduralTextureConfig, time_sec: f64) -> f64 {
    let sc = cfg.scale.max(0.0005);
    let drift = time_sec * cfg.speed.unwrap_or(0.0);
    let sx = pos[0] * sc + drift;
    let sy = pos[1] * sc;
    let sz = pos[2] * sc + drift * 0.7;
    let seed = cfg.seed as i32;
    let oct = cfg.octaves.unwrap_or(4);

    match cfg.tex_type.as_str() {
        "worley" => {
            let ix = sx.floor() as i32;
            let iy = sy.floor() as i32;
            let iz = sz.floor() as i32;
            let mut min_d = 9.0_f64;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let px = (ix + dx) as f64 + hash3i(ix + dx, iy + dy, iz + dz, seed);
                        let py = (iy + dy) as f64 + hash3i(ix + dx, iy + dy, iz + dz, seed + 19);
                        let pz = (iz + dz) as f64 + hash3i(ix + dx, iy + dy, iz + dz, seed + 47);
                        let d = ((sx - px).powi(2) + (sy - py).powi(2) + (sz - pz).powi(2)).sqrt();
                        if d < min_d {
                            min_d = d;
                        }
                    }
                }
            }
            (1.0 - min_d).clamp(0.0, 1.0)
        }
        "wood" => {
            let r = (sx * sx + sz * sz).sqrt() + fbm_3d(sx * 0.4, sy * 0.4, sz * 0.4, seed, 3) * 3.0;
            0.5 + 0.5 * (r * 6.0).sin()
        }
        "marble" => {
            let turb = fbm_3d(sx, sy, sz, seed, oct);
            0.5 + 0.5 * ((sx + sy * 0.6 + turb * 5.0) * 2.2).sin()
        }
        "brick" => {
            let row = sy.floor() as i32;
            let bx = sx + if (row & 1) == 1 { 0.5 } else { 0.0 };
            let fx = bx - bx.floor();
            let fy = sy - sy.floor();
            if fx < 0.07 || fy < 0.1 {
                0.08
            } else {
                0.6 + 0.4 * hash2i(bx.floor() as i32, row, seed)
            }
        }
        "waterRipple" => {
            let w1 = (sx * 3.1 + drift * 2.4).sin() * (sz * 2.7 - drift * 1.9).cos();
            let w2 = fbm_3d(sx * 1.5, drift * 0.8, sz * 1.5, seed, 3) * 2.0 - 1.0;
            (0.5 + 0.25 * w1 + 0.25 * w2).clamp(0.0, 1.0)
        }
        "grid" => {
            let fx = (sx - sx.floor()).abs();
            let fz = (sz - sz.floor()).abs();
            if fx < 0.08 || fz < 0.08 { 0.9 } else { 0.15 }
        }
        _ => fbm_3d(sx, sy, sz, seed, oct),
    }
}

fn sample_plane_height(x: f64, z: f64, noise: Option<&HeightNoiseConfig>) -> f64 {
    let Some(n) = noise else {
        return 0.0;
    };
    if n.amplitude == 0.0 {
        return 0.0;
    }
    let freq = n.frequency.max(0.0001);
    let sx = x * freq;
    let sz = z * freq;
    let ix = sx.floor() as i32;
    let iz = sz.floor() as i32;
    let fx = sx - (ix as f64);
    let fz = sz - (iz as f64);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let seed = n.seed as i32;

    let n00 = hash2i(ix, iz, seed);
    let n10 = hash2i(ix + 1, iz, seed);
    let n01 = hash2i(ix, iz + 1, seed);
    let n11 = hash2i(ix + 1, iz + 1, seed);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    (nx0 + (nx1 - nx0) * uz - 0.5) * 2.0 * n.amplitude
}

fn build_cylinder_mesh(
    radius_top: f64,
    radius_bottom: f64,
    height: f64,
    radial_segs: u32,
) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let segs = radial_segs.clamp(6, 64) as usize;
    let half_h = height * 0.5;
    let mut verts = Vec::new();
    let mut tris = Vec::new();

    for y_step in 0..=1 {
        let y = if y_step == 0 { half_h } else { -half_h };
        let r = if y_step == 0 { radius_top } else { radius_bottom };
        for i in 0..=segs {
            let theta = (i as f64 / segs as f64) * std::f64::consts::TAU;
            verts.push([theta.cos() * r, y, theta.sin() * r]);
        }
    }
    let stride = segs + 1;
    for i in 0..segs {
        let top_a = i;
        let top_b = i + 1;
        let bot_a = stride + i;
        let bot_b = stride + i + 1;
        tris.push([top_a, top_b, bot_a]);
        tris.push([top_b, bot_b, bot_a]);
    }
    if radius_top > 0.001 {
        let center_idx = verts.len();
        verts.push([0.0, half_h, 0.0]);
        let ring_start = verts.len();
        for i in 0..=segs {
            let theta = (i as f64 / segs as f64) * std::f64::consts::TAU;
            verts.push([theta.cos() * radius_top, half_h, theta.sin() * radius_top]);
        }
        for i in 0..segs {
            tris.push([center_idx, ring_start + i + 1, ring_start + i]);
        }
    }
    if radius_bottom > 0.001 {
        let center_idx = verts.len();
        verts.push([0.0, -half_h, 0.0]);
        let ring_start = verts.len();
        for i in 0..=segs {
            let theta = (i as f64 / segs as f64) * std::f64::consts::TAU;
            verts.push([theta.cos() * radius_bottom, -half_h, theta.sin() * radius_bottom]);
        }
        for i in 0..segs {
            tris.push([center_idx, ring_start + i, ring_start + i + 1]);
        }
    }
    (verts, tris)
}

fn build_cloth_mesh(layer: &Layer, local_time: f64) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let Some(c) = layer.cloth.as_ref() else {
        return build_mesh_triangles_core("plane", layer);
    };
    let rows = c.rows.clamp(2, 24);
    let cols = c.cols.clamp(2, 24);
    let sp = c.spacing.max(2.0);
    let w = (cols - 1) as f64 * sp;
    let mut verts = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for col in 0..cols {
            let idx = r * cols + col;
            let x = (col as f64) * sp - w * 0.5;
            let rest_y = -(r as f64) * sp;
            let pinned = c.pin_indices.contains(&idx);
            let wave = if pinned {
                0.0
            } else {
                let weight = (r as f64) / ((rows - 1).max(1) as f64);
                (local_time * 4.2 + (col as f64) * 0.55 + (r as f64) * 0.4).sin()
                    * (c.wind[2].abs() + 18.0)
                    * 0.14
                    * weight
                    * (1.0 + c.turbulence * 0.4)
            };
            let z = wave + if pinned { 0.0 } else { c.wind[2] * 0.12 * (r as f64) };
            let y = rest_y - if pinned { 0.0 } else { 0.5 * (r as f64) };
            verts.push([x, y, z]);
        }
    }
    let mut tris = Vec::new();
    for r in 0..(rows - 1) {
        for col in 0..(cols - 1) {
            let a = r * cols + col;
            let b = a + 1;
            let d = (r + 1) * cols + col;
            let e = d + 1;
            tris.push([a, d, b]);
            tris.push([b, d, e]);
        }
    }
    (verts, tris)
}

fn build_mesh_triangles_core(mesh_type: &str, layer: &Layer) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let radius = layer.radius.unwrap_or(120.0);
    let segments = layer.radial_segments.or(layer.segments).unwrap_or(24);
    match mesh_type {
        "octahedron" => (
            vec![
                [0.0, radius, 0.0],
                [radius, 0.0, 0.0],
                [0.0, 0.0, radius],
                [-radius, 0.0, 0.0],
                [0.0, 0.0, -radius],
                [0.0, -radius, 0.0],
            ],
            vec![
                [0, 2, 1], [0, 1, 4], [0, 4, 3], [0, 3, 2],
                [5, 1, 2], [5, 4, 1], [5, 3, 4], [5, 2, 3],
            ],
        ),
        "cube" | "prismGrid" => {
            let r = radius * 0.72;
            (
                vec![
                    [-r, -r, r], [r, -r, r], [r, r, r], [-r, r, r],
                    [-r, -r, -r], [r, -r, -r], [r, r, -r], [-r, r, -r],
                ],
                vec![
                    [0, 1, 2], [0, 2, 3], [1, 5, 6], [1, 6, 2],
                    [5, 4, 7], [5, 7, 6], [4, 0, 3], [4, 3, 7],
                    [3, 2, 6], [3, 6, 7], [4, 5, 1], [4, 1, 0],
                ],
            )
        }
        "torus" => {
            let r_seg = segments.max(16) as usize;
            let t_seg = 12usize;
            let tube = radius * 0.14;
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            for i in 0..=r_seg {
                let u = (i as f64 / r_seg as f64) * std::f64::consts::TAU;
                for j in 0..=t_seg {
                    let v = (j as f64 / t_seg as f64) * std::f64::consts::TAU;
                    verts.push([
                        (radius + tube * v.cos()) * u.cos(),
                        (radius + tube * v.cos()) * u.sin(),
                        tube * v.sin(),
                    ]);
                }
            }
            let stride = t_seg + 1;
            for i in 0..r_seg {
                for j in 0..t_seg {
                    let a = i * stride + j;
                    let b = (i + 1) * stride + j;
                    let c = (i + 1) * stride + j + 1;
                    let d = i * stride + j + 1;
                    tris.push([a, b, d]);
                    tris.push([b, c, d]);
                }
            }
            (verts, tris)
        }
        "torusKnot" => {
            let tub_seg = (segments * 3).max(64) as usize;
            let rad_seg = 12usize;
            let scale = radius * 0.42;
            let tube = (radius * 0.16).max(4.0);
            let curve_pt = |u: f64| -> Vec3 {
                let p = 2.0;
                let q = 3.0;
                let r = 2.0 + (u * q).cos();
                [
                    scale * r * (u * p).cos(),
                    scale * r * (u * p).sin(),
                    scale * 1.15 * (u * q).sin(),
                ]
            };
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            for i in 0..=tub_seg {
                let u = (i as f64 / tub_seg as f64) * std::f64::consts::TAU;
                let c = curve_pt(u);
                let cn = curve_pt(u + 0.005);
                let t = normalize([cn[0] - c[0], cn[1] - c[1], cn[2] - c[2]]);
                let ref_up = if t[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
                let b = normalize(cross(t, ref_up));
                let n = cross(b, t);
                for j in 0..=rad_seg {
                    let v = (j as f64 / rad_seg as f64) * std::f64::consts::TAU;
                    let (sv, cv) = v.sin_cos();
                    verts.push([
                        c[0] + tube * (n[0] * cv + b[0] * sv),
                        c[1] + tube * (n[1] * cv + b[1] * sv),
                        c[2] + tube * (n[2] * cv + b[2] * sv),
                    ]);
                }
            }
            let stride = rad_seg + 1;
            for i in 0..tub_seg {
                for j in 0..rad_seg {
                    let a = i * stride + j;
                    let b = (i + 1) * stride + j;
                    let c = (i + 1) * stride + j + 1;
                    let d = i * stride + j + 1;
                    tris.push([a, b, d]);
                    tris.push([b, c, d]);
                }
            }
            (verts, tris)
        }
        "sphere" => {
            let rings = 12usize;
            let sectors = 20usize;
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            for r in 0..=rings {
                let phi = (r as f64 / rings as f64) * std::f64::consts::PI;
                for s in 0..=sectors {
                    let theta = (s as f64 / sectors as f64) * std::f64::consts::TAU;
                    verts.push([
                        radius * theta.cos() * phi.sin(),
                        radius * phi.cos(),
                        radius * theta.sin() * phi.sin(),
                    ]);
                }
            }
            let stride = sectors + 1;
            for r in 0..rings {
                for s in 0..sectors {
                    let a = r * stride + s;
                    let b = (r + 1) * stride + s;
                    let c = (r + 1) * stride + s + 1;
                    let d = r * stride + s + 1;
                    tris.push([a, b, d]);
                    tris.push([b, c, d]);
                }
            }
            (verts, tris)
        }
        "cylinder" => build_cylinder_mesh(
            layer.radius_top.unwrap_or(radius),
            layer.radius_bottom.unwrap_or(radius),
            layer.height.unwrap_or(radius * 2.0),
            segments,
        ),
        "cone" => build_cylinder_mesh(
            0.0,
            layer.radius_bottom.unwrap_or(radius),
            layer.height.unwrap_or(radius * 2.0),
            segments,
        ),
        "capsule" => {
            let segs = segments.clamp(8, 48) as usize;
            let hemi = 6usize;
            let total_rings = hemi * 2 + 1;
            let height = layer.height.unwrap_or(radius * 2.5);
            let cyl_half = (height * 0.5 - radius).max(0.0);
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            for r in 0..=total_rings {
                let (phi, y_off) = if r <= hemi {
                    ((r as f64 / hemi as f64) * std::f64::consts::FRAC_PI_2, cyl_half)
                } else {
                    (
                        std::f64::consts::FRAC_PI_2
                            + ((r - (hemi + 1)) as f64 / hemi as f64) * std::f64::consts::FRAC_PI_2,
                        -cyl_half,
                    )
                };
                let (sp, cp) = phi.sin_cos();
                for s in 0..=segs {
                    let theta = (s as f64 / segs as f64) * std::f64::consts::TAU;
                    verts.push([
                        theta.cos() * sp * radius,
                        y_off + cp * radius,
                        theta.sin() * sp * radius,
                    ]);
                }
            }
            let stride = segs + 1;
            for r in 0..total_rings {
                for s in 0..segs {
                    let a = r * stride + s;
                    let b = (r + 1) * stride + s;
                    let c = (r + 1) * stride + s + 1;
                    let d = r * stride + s + 1;
                    tris.push([a, b, d]);
                    tris.push([b, c, d]);
                }
            }
            (verts, tris)
        }
        "plane" => {
            let w = layer.width.unwrap_or(radius * 4.0);
            let d = layer.depth.unwrap_or(w);
            let sx = layer.subdivisions_x.unwrap_or(16).clamp(1, 96) as usize;
            let sz = layer.subdivisions_z.unwrap_or(16).clamp(1, 96) as usize;
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            for iz in 0..=sz {
                let z = (iz as f64 / sz as f64 - 0.5) * d;
                for ix in 0..=sx {
                    let x = (ix as f64 / sx as f64 - 0.5) * w;
                    let y = sample_plane_height(x, z, layer.height_noise.as_ref());
                    verts.push([x, y, z]);
                }
            }
            let stride = sx + 1;
            for iz in 0..sz {
                for ix in 0..sx {
                    let a = iz * stride + ix;
                    let b = a + 1;
                    let c = (iz + 1) * stride + ix;
                    let d = c + 1;
                    tris.push([a, c, b]);
                    tris.push([b, c, d]);
                }
            }
            (verts, tris)
        }
        _ => {
            let t = (1.0 + 5.0_f64.sqrt()) * 0.5;
            let raw = [
                [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
                [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
                [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
            ];
            let verts = raw
                .iter()
                .map(|v| {
                    let n = normalize(*v);
                    [n[0] * radius, n[1] * radius, n[2] * radius]
                })
                .collect();
            let tris = vec![
                [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
            ];
            (verts, tris)
        }
    }
}

fn build_mesh_triangles(
    layer: &Layer,
    local_time: f64,
) -> (Vec<Vec3>, Vec<[usize; 3]>, Option<Vec<[u8; 4]>>) {
    let mesh_type = layer.mesh_type.as_deref().unwrap_or("icosahedron");
    match mesh_type {
        "cloth" => {
            let (v, t) = build_cloth_mesh(layer, local_time);
            (v, t, None)
        }
        "instanced" => {
            if let Some(inst) = layer.instanced.as_ref() {
                let (base_v, base_t) = build_mesh_triangles_core(&inst.base_mesh, layer);
                let mut rng = Mulberry32::new(inst.seed);
                let count = inst.count.clamp(1, 240);
                let s_min = inst.scale_range.map(|r| r[0]).unwrap_or(0.65);
                let s_max = inst.scale_range.map(|r| r[1]).unwrap_or(1.35);
                let sway = inst.wind_sway.unwrap_or(0.0);
                let mut all_v = Vec::with_capacity(base_v.len() * count);
                let mut all_t = Vec::with_capacity(base_t.len() * count);

                for idx in 0..count {
                    let px = (rng.next_f64() - 0.5) * inst.area_size[0];
                    let py = (rng.next_f64() - 0.5) * inst.area_size[1];
                    let pz = (rng.next_f64() - 0.5) * inst.area_size[2];
                    let sc = s_min + (s_max - s_min) * rng.next_f64();
                    let yaw = (rng.next_f64() - 0.5) * 360.0;
                    let tilt = if sway > 0.0 {
                        (local_time * 2.4 + idx as f64 * 0.7).sin() * sway * 12.0
                    } else {
                        0.0
                    };
                    let m = mat4_from_trs([px, py, pz], [tilt, yaw, 0.0], [sc, sc, sc]);
                    let base_offset = all_v.len();
                    for bv in &base_v {
                        all_v.push(transform_point_mat4(&m, *bv));
                    }
                    for bt in &base_t {
                        all_t.push([
                            base_offset + bt[0],
                            base_offset + bt[1],
                            base_offset + bt[2],
                        ]);
                    }
                }
                (all_v, all_t, None)
            } else {
                let (v, t) = build_mesh_triangles_core("cube", layer);
                (v, t, None)
            }
        }
        "customMesh" => {
            let verts = layer
                .vertices
                .clone()
                .unwrap_or_else(|| vec![[-60.0, -60.0, 0.0], [60.0, -60.0, 0.0], [0.0, 80.0, 0.0]]);
            let raw_idx = layer.indices.as_deref().unwrap_or(&[]);
            let mut tris = Vec::new();
            for chunk in raw_idx.chunks_exact(3) {
                if chunk[0] < verts.len() && chunk[1] < verts.len() && chunk[2] < verts.len() {
                    tris.push([chunk[0], chunk[1], chunk[2]]);
                }
            }
            let vcols = layer.vertex_colors.as_ref().map(|cols| {
                cols.iter()
                    .map(|c| parse_hex_rgba(c, 1.0))
                    .collect::<Vec<[u8; 4]>>()
            });
            (verts, tris, vcols)
        }
        other => {
            let (v, t) = build_mesh_triangles_core(other, layer);
            (v, t, None)
        }
    }
}

fn draw_3d_ground_shadow(
    buf: &mut [u8],
    frame: &EvaluatedFrameState,
    ev: &EvaluatedLayerState,
    ground_y: f64,
) {
    if ev.layer.cast_ground_shadow != Some(true) {
        return;
    }
    let Some((gx, gy_s, gz)) = project_point(
        [ev.position[0], ground_y, ev.position[2]],
        frame.camera_pos,
        frame.camera_target,
        frame.camera_fov,
        frame.width,
        frame.height,
    ) else {
        return;
    };
    let base_rad = ev
        .layer
        .radius_bottom
        .or(ev.layer.radius)
        .unwrap_or_else(|| ev.layer.width.map(|w| w * 0.35).unwrap_or(85.0));
    let height_above = (ev.position[1] - ground_y).max(0.0);
    let shadow_scale = (1.0 - height_above / 520.0).max(0.35);
    let persp = (frame.height as f64 * 0.95) / gz.max(120.0);
    let rx = (base_rad * 1.15 * ev.scale[0].max(ev.scale[2]) * persp * shadow_scale).max(10.0);
    let ry = (rx * 0.3).max(4.0);
    let rx_i = rx.ceil() as i32;
    let ry_i = ry.ceil() as i32;
    for dy in -ry_i..=ry_i {
        for dx in -rx_i..=rx_i {
            let d2 = ((dx as f64) * (dx as f64)) / (rx * rx)
                + ((dy as f64) * (dy as f64)) / (ry * ry);
            if d2 <= 1.0 {
                let alpha = (255.0 * (1.0 - d2) * 0.52 * shadow_scale * ev.opacity) as u8;
                blend_pixel(
                    buf,
                    frame.width,
                    frame.height,
                    gx.round() as i32 + dx,
                    gy_s.round() as i32 + dy,
                    [0, 0, 0, alpha],
                );
            }
        }
    }
}

struct ShadowMap {
    size: usize,
    depth: Vec<f64>,
    light_pos: Vec3,
    bias: f64,
}

fn build_shadow_map(frame: &EvaluatedFrameState) -> Option<ShadowMap> {
    let shadow_light = frame
        .lights
        .iter()
        .find(|l| l.cast_shadow == Some(true))
        .or_else(|| frame.lights.iter().find(|l| l.kind == "directional" || l.kind == "spot"))?;
    let size = shadow_light.shadow_map_size.unwrap_or(512).clamp(256, 512) as usize;
    let light_pos = shadow_light
        .position
        .or_else(|| {
            shadow_light
                .direction
                .map(|d| [-d[0] * 900.0, -d[1] * 900.0, -d[2] * 900.0])
        })
        .unwrap_or([420.0, 620.0, 480.0]);
    let mut depth = vec![1.0_f64; size * size];

    for ev in &frame.layers {
        if ev.kind != "3d" {
            continue;
        }
        if ev.layer.mesh_type.as_deref() == Some("plane")
            || ev
                .layer
                .material
                .as_ref()
                .and_then(|m| m.shading_model.as_deref())
                == Some("water")
        {
            continue;
        }
        let (verts, tris, _) = build_mesh_triangles(&ev.layer, ev.local_time_sec);
        let proj: Vec<(f64, f64, f64)> = verts
            .iter()
            .map(|v| project_ortho_shadow(transform_point_mat4(&ev.world_matrix, *v), light_pos, size))
            .collect();
        for tri in tris {
            rasterize_depth_only(&mut depth, size, proj[tri[0]], proj[tri[1]], proj[tri[2]]);
        }
    }

    Some(ShadowMap {
        size,
        depth,
        light_pos,
        bias: shadow_light.shadow_bias.unwrap_or(0.004),
    })
}

fn sample_shadow_pcf(shadow: Option<&ShadowMap>, world_pos: Vec3) -> f64 {
    let Some(sm) = shadow else {
        return 1.0;
    };
    let (sx_f, sy_f, d) = project_ortho_shadow(world_pos, sm.light_pos, sm.size);
    if d >= 0.99 || d <= 0.01 {
        return 1.0;
    }
    let sx = sx_f.round() as i32;
    let sy = sy_f.round() as i32;
    if sx < 1 || sy < 1 || sx >= (sm.size as i32) - 1 || sy >= (sm.size as i32) - 1 {
        return 1.0;
    }
    let mut lit = 0.0;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let map_d = sm.depth[((sy + oy) as usize) * sm.size + ((sx + ox) as usize)];
            lit += if d - sm.bias <= map_d { 1.0 } else { 0.28 };
        }
    }
    lit / 9.0
}

fn build_voronoi_shards(
    cfg: &FractureConfig,
    radius: f64,
    local_time: f64,
    ground_y: f64,
) -> Vec<([f64; 16], Vec<Vec3>, Vec<[usize; 3]>)> {
    let elapsed = (local_time - cfg.trigger_time_sec).max(0.0);
    let count = cfg.shards.clamp(2, 48);
    let mut rng = Mulberry32::new(cfg.seed);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let dir = normalize([
            rng.next_f64() * 2.0 - 1.0,
            rng.next_f64() * 1.4 - 0.2,
            rng.next_f64() * 2.0 - 1.0,
        ]);
        let speed = cfg.impulse_strength * (0.55 + rng.next_f64() * 0.9);
        let ox = dir[0] * radius * 0.35 + dir[0] * speed * elapsed;
        let oy = (dir[1] * radius * 0.35 + dir[1] * speed * elapsed - 310.0 * elapsed * elapsed)
            .max(ground_y);
        let oz = dir[2] * radius * 0.35 + dir[2] * speed * elapsed;
        let rot = [
            rng.next_f64() * 360.0 * elapsed,
            rng.next_f64() * 360.0 * elapsed,
            rng.next_f64() * 360.0 * elapsed,
        ];
        let s = (radius * 0.32).max(12.0);
        let verts = vec![[0.0, s, 0.0], [-s, -s * 0.6, s * 0.7], [s, -s * 0.6, s * 0.7], [0.0, -s * 0.6, -s]];
        let tris = vec![[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]];
        out.push((mat4_from_trs([ox, oy, oz], rot, [1.0, 1.0, 1.0]), verts, tris));
    }
    out
}

fn rasterize_3d_layer(
    buf: &mut [u8],
    z_buf: &mut [f64],
    frame: &EvaluatedFrameState,
    ev: &EvaluatedLayerState,
    shadow_map: Option<&ShadowMap>,
    cam_pos: Vec3,
    cam_target: Vec3,
    pass: RenderPass,
) {
    let mat = ev.layer.material.as_ref();
    let base_rgba = parse_hex_rgba(mat.map(|m| m.color.as_str()).unwrap_or("#E2E4E9"), ev.opacity);
    let base_rgb01 = [
        base_rgba[0] as f64 / 255.0,
        base_rgba[1] as f64 / 255.0,
        base_rgba[2] as f64 / 255.0,
    ];
    let metalness = mat.map(|m| m.metalness).unwrap_or(0.5);
    let roughness = mat.map(|m| m.roughness).unwrap_or(0.35).clamp(0.05, 1.0);
    let emissive = ev
        .emissive_override
        .or_else(|| mat.and_then(|m| m.emissive_intensity))
        .unwrap_or(0.0);
    let is_wire = mat.map(|m| m.wireframe).unwrap_or(false) || pass == RenderPass::Wireframe;
    let shading_model = mat
        .and_then(|m| m.shading_model.as_deref())
        .unwrap_or("pbr");
    let cel_bands = mat.and_then(|m| m.cel_bands).unwrap_or(4).max(2) as f64;
    let outline_w = mat.and_then(|m| m.outline_width).unwrap_or(0.0);
    let outline_col = parse_hex_rgba(
        mat.and_then(|m| m.outline_color.as_deref()).unwrap_or("#0B0C10"),
        ev.opacity,
    );
    let rim_rgb = parse_hex_rgb01(mat.and_then(|m| m.rim_color.as_deref()).unwrap_or("#DCE2EE"));
    let rim_pow = mat.and_then(|m| m.rim_power).unwrap_or(3.0);
    let rim_int = mat.and_then(|m| m.rim_intensity).unwrap_or(0.0);
    let sss_rgb = parse_hex_rgb01(
        mat.and_then(|m| m.subsurface_color.as_deref())
            .unwrap_or(mat.map(|m| m.color.as_str()).unwrap_or("#E2E4E9")),
    );
    let sss_int = mat.and_then(|m| m.subsurface_intensity).unwrap_or(0.0);
    let proc_tex = mat.and_then(|m| m.procedural_texture.as_ref());

    let fog = &frame.environment.fog;
    let fog_rgba = parse_hex_rgba(&fog.color, 1.0);
    let fog_span = (fog.far - fog.near).max(1.0);

    let key_light = frame
        .lights
        .iter()
        .find(|l| l.kind == "directional" || l.kind == "spot")
        .or_else(|| frame.lights.first());
    let key_dir = normalize(
        key_light
            .and_then(|l| l.position.or(l.direction))
            .unwrap_or([360.0, 480.0, 560.0]),
    );
    let key_rgb = parse_hex_rgb01(key_light.map(|l| l.color.as_str()).unwrap_or("#FFFFFF"));
    let key_int = key_light.map(|l| l.intensity).unwrap_or(1.2);
    let amb_int = 0.28 + emissive;

    let mut batches: Vec<([f64; 16], Vec<Vec3>, Vec<[usize; 3]>, Option<Vec<[u8; 4]>>)> = Vec::new();
    if let Some(frac) = ev.layer.fracture.as_ref() {
        if ev.local_time_sec >= frac.trigger_time_sec {
            let shards = build_voronoi_shards(
                frac,
                ev.layer.radius.unwrap_or(90.0),
                ev.local_time_sec,
                ev.layer.ground_y.unwrap_or(-140.0),
            );
            for (sub_m, sv, st) in shards {
                batches.push((mat4_mul(&ev.world_matrix, &sub_m), sv, st, None));
            }
        }
    }
    if batches.is_empty() {
        let (v, t, vc) = build_mesh_triangles(&ev.layer, ev.local_time_sec);
        batches.push((ev.world_matrix, v, t, vc));
    }

    for (model_mat, verts, tris, vcols) in batches {
        let world_verts: Vec<Vec3> = verts
            .iter()
            .map(|v| transform_point_mat4(&model_mat, *v))
            .collect();
        let proj_verts: Vec<Option<(f64, f64, f64)>> = world_verts
            .iter()
            .map(|wv| {
                project_point(
                    *wv,
                    cam_pos,
                    cam_target,
                    frame.camera_fov,
                    frame.width,
                    frame.height,
                )
            })
            .collect();

        if outline_w > 0.01 && !is_wire && pass == RenderPass::Beauty {
            let expand = outline_w * 1.4;
            for tri in &tris {
                let w0 = world_verts[tri[0]];
                let w1 = world_verts[tri[1]];
                let w2 = world_verts[tri[2]];
                let n = normalize(cross(
                    [w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]],
                    [w2[0] - w0[0], w2[1] - w0[1], w2[2] - w0[2]],
                ));
                let ep0 = project_point([w0[0] + n[0] * expand, w0[1] + n[1] * expand, w0[2] + n[2] * expand], cam_pos, cam_target, frame.camera_fov, frame.width, frame.height);
                let ep1 = project_point([w1[0] + n[0] * expand, w1[1] + n[1] * expand, w1[2] + n[2] * expand], cam_pos, cam_target, frame.camera_fov, frame.width, frame.height);
                let ep2 = project_point([w2[0] + n[0] * expand, w2[1] + n[1] * expand, w2[2] + n[2] * expand], cam_pos, cam_target, frame.camera_fov, frame.width, frame.height);
                if let (Some(a), Some(b), Some(c)) = (ep0, ep1, ep2) {
                    rasterize_triangle_z(
                        buf,
                        z_buf,
                        frame.width,
                        frame.height,
                        (a.0, a.1, a.2 + 3.5),
                        (b.0, b.1, b.2 + 3.5),
                        (c.0, c.1, c.2 + 3.5),
                        outline_col,
                    );
                }
            }
        }

        for tri in tris {
            let (Some(p0), Some(p1), Some(p2)) =
                (proj_verts[tri[0]], proj_verts[tri[1]], proj_verts[tri[2]])
            else {
                continue;
            };

            if is_wire {
                draw_line_thick(buf, frame.width, frame.height, p0.0, p0.1, p1.0, p1.1, 1.2, base_rgba);
                draw_line_thick(buf, frame.width, frame.height, p1.0, p1.1, p2.0, p2.1, 1.2, base_rgba);
                draw_line_thick(buf, frame.width, frame.height, p2.0, p2.1, p0.0, p0.1, 1.2, base_rgba);
                continue;
            }

            let w0 = world_verts[tri[0]];
            let w1 = world_verts[tri[1]];
            let w2 = world_verts[tri[2]];
            let e1 = [w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]];
            let e2 = [w2[0] - w0[0], w2[1] - w0[1], w2[2] - w0[2]];
            let mut n = normalize(cross(e1, e2));
            let centroid = [
                (w0[0] + w1[0] + w2[0]) / 3.0,
                (w0[1] + w1[1] + w2[1]) / 3.0,
                (w0[2] + w1[2] + w2[2]) / 3.0,
            ];
            let view_dir = normalize([
                cam_pos[0] - centroid[0],
                cam_pos[1] - centroid[1],
                cam_pos[2] - centroid[2],
            ]);
            if dot(n, view_dir) < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }

            match pass {
                RenderPass::Depth => {
                    let view_z = (p0.2 + p1.2 + p2.2) / 3.0;
                    let d = (1.0 - (view_z - 120.0) / 1800.0).clamp(0.0, 1.0);
                    let g = (d * 255.0).round() as u8;
                    rasterize_triangle_z(buf, z_buf, frame.width, frame.height, p0, p1, p2, [g, g, g, base_rgba[3]]);
                    continue;
                }
                RenderPass::Normal => {
                    let col = [
                        ((n[0] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                        ((n[1] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                        ((n[2] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                        base_rgba[3],
                    ];
                    rasterize_triangle_z(buf, z_buf, frame.width, frame.height, p0, p1, p2, col);
                    continue;
                }
                RenderPass::Silhouette => {
                    rasterize_triangle_z(buf, z_buf, frame.width, frame.height, p0, p1, p2, [255, 255, 255, base_rgba[3]]);
                    continue;
                }
                _ => {}
            }

            let (mut ar, mut ag, mut ab) = if let Some(cols) = vcols.as_ref() {
                let c0 = cols.get(tri[0]).copied().unwrap_or(base_rgba);
                let c1 = cols.get(tri[1]).copied().unwrap_or(base_rgba);
                let c2 = cols.get(tri[2]).copied().unwrap_or(base_rgba);
                (
                    ((c0[0] as f64) + (c1[0] as f64) + (c2[0] as f64)) / 765.0,
                    ((c0[1] as f64) + (c1[1] as f64) + (c2[1] as f64)) / 765.0,
                    ((c0[2] as f64) + (c1[2] as f64) + (c2[2] as f64)) / 765.0,
                )
            } else {
                (base_rgb01[0], base_rgb01[1], base_rgb01[2])
            };

            if let Some(pt) = proc_tex {
                let tval = evaluate_procedural_value(centroid, pt, frame.time_sec);
                let ca = parse_hex_rgb01(&pt.color_a);
                let cb = parse_hex_rgb01(&pt.color_b);
                ar = ca[0] + (cb[0] - ca[0]) * tval;
                ag = ca[1] + (cb[1] - ca[1]) * tval;
                ab = ca[2] + (cb[2] - ca[2]) * tval;
                let bs = pt.bump_strength.unwrap_or(0.0);
                if bs.abs() > 0.001 {
                    let eps = 2.0;
                    let gx = evaluate_procedural_value([centroid[0] + eps, centroid[1], centroid[2]], pt, frame.time_sec) - tval;
                    let gz = evaluate_procedural_value([centroid[0], centroid[1], centroid[2] + eps], pt, frame.time_sec) - tval;
                    n = normalize([n[0] - gx * bs * 3.0, n[1], n[2] - gz * bs * 3.0]);
                }
            }

            let ndotl = dot(n, key_dir).max(0.0);
            let ndotv = dot(n, view_dir).abs().max(0.001);
            let half_v = normalize([
                key_dir[0] + view_dir[0],
                key_dir[1] + view_dir[1],
                key_dir[2] + view_dir[2],
            ]);
            let ndoth = dot(n, half_v).max(0.0);
            let shadow_vis = sample_shadow_pcf(shadow_map, centroid);
            let fresnel = (1.0 - ndotv).powf(rim_pow);

            let (mut r, mut g, mut b) = match shading_model {
                "unlit" => (ar * (1.0 + emissive), ag * (1.0 + emissive), ab * (1.0 + emissive)),
                "cel" => {
                    let stepped = (ndotl * shadow_vis * cel_bands).floor() / (cel_bands - 1.0);
                    let cel_spec = if ndoth > 0.92 { 0.32 * shadow_vis } else { 0.0 };
                    let rim = fresnel * rim_int.max(0.32);
                    let gain = amb_int * 0.85 + stepped * key_int * 0.82;
                    (
                        ar * key_rgb[0] * gain + key_rgb[0] * cel_spec + rim_rgb[0] * rim + ar * emissive,
                        ag * key_rgb[1] * gain + key_rgb[1] * cel_spec + rim_rgb[1] * rim + ag * emissive,
                        ab * key_rgb[2] * gain + key_rgb[2] * cel_spec + rim_rgb[2] * rim + ab * emissive,
                    )
                }
                "glass" | "water" => {
                    let f0 = if shading_model == "water" { 0.02 } else { 0.04 };
                    let f = f0 + (1.0 - f0) * (1.0 - ndotv).powi(4);
                    let spec = ndoth.powf(96.0) * 1.45 * shadow_vis;
                    let sky_t = (n[1] * 0.5 + 0.5).clamp(0.0, 1.0);
                    let w_diff = 0.32 + 0.68 * ndotl * shadow_vis;
                    (
                        ar * w_diff * (1.0 - f * 0.7) + (0.16 + 0.62 * sky_t) * f * 0.7 + spec + ar * emissive,
                        ag * w_diff * (1.0 - f * 0.7) + (0.24 + 0.65 * sky_t) * f * 0.7 + spec + ag * emissive,
                        ab * w_diff * (1.0 - f * 0.7) + (0.34 + 0.65 * sky_t) * f * 0.7 + spec + ab * emissive,
                    )
                }
                _ => {
                    let shininess = 14.0 + (1.0 - roughness) * 68.0;
                    let spec = ndoth.powf(shininess) * (0.18 + metalness * 0.85) * shadow_vis;
                    let diff = amb_int + ndotl * key_int * (1.0 - metalness * 0.42) * shadow_vis;
                    let sss = ((-dot(n, key_dir) + 0.5) / 1.5).max(0.0) * sss_int;
                    let rim = fresnel * rim_int;
                    (
                        ar * diff * key_rgb[0] + key_rgb[0] * spec + sss_rgb[0] * sss + rim_rgb[0] * rim,
                        ag * diff * key_rgb[1] + key_rgb[1] * spec + sss_rgb[1] * sss + rim_rgb[1] * rim,
                        ab * diff * key_rgb[2] + key_rgb[2] * spec + sss_rgb[2] * sss + rim_rgb[2] * rim,
                    )
                }
            };

            if fog.enabled {
                let view_z = (p0.2 + p1.2 + p2.2) / 3.0;
                let fog_factor = ((view_z - fog.near) / fog_span).clamp(0.0, 1.0);
                r += ((fog_rgba[0] as f64 / 255.0) - r) * fog_factor;
                g += ((fog_rgba[1] as f64 / 255.0) - g) * fog_factor;
                b += ((fog_rgba[2] as f64 / 255.0) - b) * fog_factor;
            }

            let col = [
                (r * 255.0).clamp(0.0, 255.0) as u8,
                (g * 255.0).clamp(0.0, 255.0) as u8,
                (b * 255.0).clamp(0.0, 255.0) as u8,
                base_rgba[3],
            ];
            rasterize_triangle_z(buf, z_buf, frame.width, frame.height, p0, p1, p2, col);
        }
    }
}

fn glyph_rows(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        ',' => [0, 0, 0, 0, 0b00110, 0b00100, 0b01000],
        ':' => [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        '?' => [0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0, 0b00100],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        '%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0],
        '\'' => [0b00100, 0b00100, 0b01000, 0, 0, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111],
        _ => [0; 7],
    }
}

fn draw_bitmap_text(
    buf: &mut [u8],
    width: u32,
    height: u32,
    text: &str,
    cx: f64,
    cy: f64,
    font_px: f64,
    color: [u8; 4],
    centered: bool,
    outline: Option<[u8; 4]>,
) {
    let scale = (font_px / 7.0).round().max(1.0) as i32;
    let adv = 6 * scale;
    let total_w = (text.chars().count() as i32) * adv;
    let start_x = if centered {
        (cx.round() as i32) - total_w / 2
    } else {
        cx.round() as i32
    };
    let start_y = (cy.round() as i32) - (7 * scale) / 2;

    let mut pass = |rgba: [u8; 4], ox: i32, oy: i32| {
        for (i, ch) in text.chars().enumerate() {
            let rows = glyph_rows(ch);
            let gx = start_x + (i as i32) * adv + ox;
            for (r_idx, bits) in rows.iter().enumerate() {
                for c_idx in 0..5 {
                    if (bits & (1 << (4 - c_idx))) != 0 {
                        let px0 = gx + c_idx * scale;
                        let py0 = start_y + (r_idx as i32) * scale + oy;
                        for sy in 0..scale {
                            for sx in 0..scale {
                                blend_pixel(buf, width, height, px0 + sx, py0 + sy, rgba);
                            }
                        }
                    }
                }
            }
        }
    };

    if let Some(out_col) = outline {
        for oy in -1..=1 {
            for ox in -1..=1 {
                if ox != 0 || oy != 0 {
                    pass(out_col, ox, oy);
                }
            }
        }
    }
    pass(color, 0, 0);
}

fn draw_ttf_or_bitmap_text(
    buf: &mut [u8],
    width: u32,
    height: u32,
    text: &str,
    cx: f64,
    cy: f64,
    font_px: f64,
    color: [u8; 4],
    centered: bool,
    outline: Option<[u8; 4]>,
    custom_font_path: Option<&str>,
) {
    if text.is_empty() {
        return;
    }
    let custom_font = custom_font_path
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| FontArc::try_from_vec(b).ok());
    let font_ref = custom_font.as_ref().or_else(load_default_ttf);
    let Some(font) = font_ref else {
        draw_bitmap_text(buf, width, height, text, cx, cy, font_px, color, centered, outline);
        return;
    };

    let px_scale = PxScale::from(font_px.max(8.0) as f32);
    let scaled = font.as_scaled(px_scale);
    let total_w: f32 = text.chars().map(|ch| scaled.h_advance(scaled.glyph_id(ch))).sum();
    let start_x = if centered { cx as f32 - total_w * 0.5 } else { cx as f32 };
    let baseline_y = cy as f32 + (scaled.ascent() + scaled.descent()) * 0.5;

    let mut draw_pass = |rgba: [u8; 4], ox: f32, oy: f32| {
        let mut pen_x = start_x + ox;
        for ch in text.chars() {
            let gid = scaled.glyph_id(ch);
            let adv = scaled.h_advance(gid);
            let glyph = gid.with_scale_and_position(px_scale, ab_glyph::point(pen_x, baseline_y + oy));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let a = ((rgba[3] as f32) * cov).round().clamp(0.0, 255.0) as u8;
                    if a > 1 {
                        blend_pixel(
                            buf,
                            width,
                            height,
                            bounds.min.x as i32 + gx as i32,
                            bounds.min.y as i32 + gy as i32,
                            [rgba[0], rgba[1], rgba[2], a],
                        );
                    }
                });
            }
            pen_x += adv;
        }
    };

    if let Some(out_col) = outline {
        for oy in -1..=1 {
            for ox in -1..=1 {
                if ox != 0 || oy != 0 {
                    draw_pass(out_col, ox as f32, oy as f32);
                }
            }
        }
    }
    draw_pass(color, 0.0, 0.0);
}

#[derive(Clone)]
struct SvgPolyline {
    points: Vec<[f64; 2]>,
    closed: bool,
}

fn tokenize_svg_path(d: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = d.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() || c == ',' {
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() {
            out.push(c.to_string());
            i += 1;
            continue;
        }
        let start = i;
        if c == '-' || c == '+' {
            i += 1;
        }
        while i < bytes.len() {
            let ch = bytes[i] as char;
            if ch.is_ascii_digit() || ch == '.' {
                i += 1;
            } else {
                break;
            }
        }
        if i > start {
            out.push(d[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

fn parse_svg_path_polylines(d: &str, steps: usize) -> Vec<SvgPolyline> {
    let tokens = tokenize_svg_path(d);
    let mut polys: Vec<SvgPolyline> = Vec::new();
    let mut cur: Option<SvgPolyline> = None;
    let (mut cx, mut cy) = (0.0_f64, 0.0_f64);
    let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
    let mut cmd = String::new();
    let mut idx = 0;

    let next_num = |idx: &mut usize, toks: &[String]| -> f64 {
        if *idx >= toks.len() {
            return 0.0;
        }
        let v = toks[*idx].parse::<f64>().unwrap_or(0.0);
        *idx += 1;
        v
    };

    while idx < tokens.len() {
        if tokens[idx].len() == 1 && tokens[idx].chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false) {
            cmd = tokens[idx].clone();
            idx += 1;
            if cmd == "Z" || cmd == "z" {
                if let Some(p) = cur.as_mut() {
                    p.closed = true;
                    p.points.push([sx, sy]);
                }
                cx = sx;
                cy = sy;
                continue;
            }
        } else if cmd.is_empty() {
            idx += 1;
            continue;
        }

        let rel = cmd.chars().next().map(|c| c.is_lowercase()).unwrap_or(false);
        let upper = cmd.to_ascii_uppercase();
        match upper.as_str() {
            "M" => {
                if let Some(prev) = cur.take() {
                    if prev.points.len() >= 2 {
                        polys.push(prev);
                    }
                }
                cx = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                cy = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                sx = cx;
                sy = cy;
                cur = Some(SvgPolyline { points: vec![[cx, cy]], closed: false });
                cmd = if rel { "l".to_string() } else { "L".to_string() };
            }
            "L" => {
                cx = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                cy = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                cur.get_or_insert_with(|| SvgPolyline { points: vec![[cx, cy]], closed: false })
                    .points
                    .push([cx, cy]);
            }
            "H" => {
                cx = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                cur.get_or_insert_with(|| SvgPolyline { points: vec![[cx, cy]], closed: false })
                    .points
                    .push([cx, cy]);
            }
            "V" => {
                cy = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                cur.get_or_insert_with(|| SvgPolyline { points: vec![[cx, cy]], closed: false })
                    .points
                    .push([cx, cy]);
            }
            "C" => {
                let x1 = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                let y1 = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                let x2 = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                let y2 = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                let x = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                let y = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                let poly = cur.get_or_insert_with(|| SvgPolyline { points: vec![[cx, cy]], closed: false });
                for s in 1..=steps {
                    let t = s as f64 / steps as f64;
                    let mt = 1.0 - t;
                    poly.points.push([
                        mt.powi(3) * cx + 3.0 * mt * mt * t * x1 + 3.0 * mt * t * t * x2 + t.powi(3) * x,
                        mt.powi(3) * cy + 3.0 * mt * mt * t * y1 + 3.0 * mt * t * t * y2 + t.powi(3) * y,
                    ]);
                }
                cx = x;
                cy = y;
            }
            "Q" => {
                let x1 = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                let y1 = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                let x = next_num(&mut idx, &tokens) + if rel { cx } else { 0.0 };
                let y = next_num(&mut idx, &tokens) + if rel { cy } else { 0.0 };
                let poly = cur.get_or_insert_with(|| SvgPolyline { points: vec![[cx, cy]], closed: false });
                for s in 1..=steps {
                    let t = s as f64 / steps as f64;
                    let mt = 1.0 - t;
                    poly.points.push([
                        mt * mt * cx + 2.0 * mt * t * x1 + t * t * x,
                        mt * mt * cy + 2.0 * mt * t * y1 + t * t * y,
                    ]);
                }
                cx = x;
                cy = y;
            }
            _ => {
                idx += 1;
            }
        }
    }
    if let Some(last) = cur.take() {
        if last.points.len() >= 2 {
            polys.push(last);
        }
    }
    polys
}

fn resample_polyline(poly: &SvgPolyline, count: usize) -> Vec<[f64; 2]> {
    if poly.points.len() < 2 {
        return poly.points.clone();
    }
    let mut cum = Vec::with_capacity(poly.points.len());
    cum.push(0.0);
    let mut total = 0.0;
    for i in 1..poly.points.len() {
        total += (poly.points[i][0] - poly.points[i - 1][0]).hypot(poly.points[i][1] - poly.points[i - 1][1]);
        cum.push(total);
    }
    if total < 1e-6 {
        return vec![poly.points[0]; count];
    }
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let d = (k as f64 / (count - 1).max(1) as f64) * total;
        while seg + 2 < cum.len() && cum[seg + 1] < d {
            seg += 1;
        }
        let span = (cum[seg + 1] - cum[seg]).max(1e-6);
        let u = ((d - cum[seg]) / span).clamp(0.0, 1.0);
        out.push([
            poly.points[seg][0] + (poly.points[seg + 1][0] - poly.points[seg][0]) * u,
            poly.points[seg][1] + (poly.points[seg + 1][1] - poly.points[seg][1]) * u,
        ]);
    }
    out
}

fn trim_polylines(polys: Vec<SvgPolyline>, ts: f64, te: f64, toff: f64) -> Vec<SvgPolyline> {
    let s = (ts + toff).min(te + toff).clamp(0.0, 1.0);
    let e = (ts + toff).max(te + toff).clamp(0.0, 1.0);
    if e - s <= 1e-4 {
        return Vec::new();
    }
    if s <= 0.0001 && e >= 0.9999 {
        return polys;
    }
    polys
        .into_iter()
        .filter_map(|p| {
            let pts = &p.points;
            if pts.len() < 2 {
                return None;
            }
            let mut cum = vec![0.0];
            let mut total = 0.0;
            for i in 1..pts.len() {
                total += (pts[i][0] - pts[i - 1][0]).hypot(pts[i][1] - pts[i - 1][1]);
                cum.push(total);
            }
            if total < 1e-6 {
                return None;
            }
            let d0 = s * total;
            let d1 = e * total;
            let mut out = Vec::new();
            for i in 0..(pts.len() - 1) {
                if cum[i + 1] < d0 || cum[i] > d1 {
                    continue;
                }
                let span = (cum[i + 1] - cum[i]).max(1e-6);
                let t0 = ((d0 - cum[i]) / span).clamp(0.0, 1.0);
                let t1 = ((d1 - cum[i]) / span).clamp(0.0, 1.0);
                if out.is_empty() {
                    out.push([
                        pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t0,
                        pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t0,
                    ]);
                }
                out.push([
                    pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t1,
                    pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t1,
                ]);
            }
            if out.len() >= 2 {
                Some(SvgPolyline { points: out, closed: false })
            } else {
                None
            }
        })
        .collect()
}

fn draw_skeleton_bones(
    buf: &mut [u8],
    frame: &EvaluatedFrameState,
    bones: &[EvaluatedBoneState],
    opacity: f64,
    cam_pos: Vec3,
    cam_target: Vec3,
) {
    for b in bones {
        let Some((ax, ay, az)) = project_point(b.world_head, cam_pos, cam_target, frame.camera_fov, frame.width, frame.height) else {
            continue;
        };
        let Some((bx, by, bz)) = project_point(b.world_tail, cam_pos, cam_target, frame.camera_fov, frame.width, frame.height) else {
            continue;
        };
        let persp = ((frame.height as f64) * 0.8) / ((az + bz) * 0.5).max(120.0);
        let thick = (b.radius * 2.0 * persp).max(2.0);
        draw_line_thick(buf, frame.width, frame.height, ax, ay, bx, by, thick, parse_hex_rgba(&b.color, opacity));
        draw_filled_circle(buf, frame.width, frame.height, ax, ay, (thick * 0.36).max(2.0), [11, 12, 16, (255.0 * opacity) as u8]);
    }
}

fn rasterize_volume_layer(
    buf: &mut [u8],
    frame: &EvaluatedFrameState,
    ev: &EvaluatedLayerState,
    cam_pos: Vec3,
    cam_target: Vec3,
) {
    let bounds = ev.layer.bounds_size.unwrap_or([240.0, 340.0, 240.0]);
    let nozzle = ev.layer.nozzle_position.unwrap_or([0.0, -bounds[1] * 0.35, 0.0]);
    let col_core = parse_hex_rgba(ev.layer.color_core.as_deref().unwrap_or("#FDE68A"), 1.0);
    let col_mid = parse_hex_rgba(ev.layer.color_mid.as_deref().unwrap_or("#F97316"), 1.0);
    let col_smoke = parse_hex_rgba(ev.layer.color_smoke.as_deref().unwrap_or("#475569"), 1.0);
    let buoyancy = ev.layer.buoyancy.unwrap_or(140.0);
    let mut rng = Mulberry32::new(ev.layer.seed.unwrap_or(101));
    let puffs = 44usize;

    for i in 0..puffs {
        let phase = (ev.local_time_sec * 0.9 + rng.next_f64()).fract();
        let px = ev.position[0] + nozzle[0] + (rng.next_f64() - 0.5) * bounds[0] * (0.25 + phase * 0.6);
        let py = ev.position[1] + nozzle[1] + phase * bounds[1] * (buoyancy / 140.0).clamp(0.4, 1.8);
        let pz = ev.position[2] + nozzle[2] + (rng.next_f64() - 0.5) * bounds[2] * (0.25 + phase * 0.6);
        let Some((sx, sy, z)) = project_point([px, py, pz], cam_pos, cam_target, frame.camera_fov, frame.width, frame.height) else {
            continue;
        };
        let persp = ((frame.height as f64) * 0.9) / z.max(120.0);
        let rad = (18.0 + phase * 26.0) * persp * ev.scale[0];
        let rgb = if phase < 0.32 {
            [col_core[0], col_core[1], col_core[2]]
        } else if phase < 0.68 {
            [col_mid[0], col_mid[1], col_mid[2]]
        } else {
            [col_smoke[0], col_smoke[1], col_smoke[2]]
        };
        let alpha = ((1.0 - phase) * 0.55 * ev.opacity).clamp(0.0, 0.75);
        draw_soft_radial_blob(buf, frame.width, frame.height, sx, sy, rad, rgb, alpha);
        let _ = i;
    }
}

fn rasterize_27d_stickman(
    buf: &mut [u8],
    frame: &EvaluatedFrameState,
    ev: &EvaluatedLayerState,
    cam_pos: Vec3,
    cam_target: Vec3,
) {
    let Some((sx, sy, z)) = project_point(
        ev.position,
        cam_pos,
        cam_target,
        frame.camera_fov,
        frame.width,
        frame.height,
    ) else {
        return;
    };
    let persp = (frame.height as f64 * 1.15) / z.max(120.0);

    if ev.layer.cast_ground_shadow == Some(true) {
        let gy = ev.layer.ground_y.unwrap_or(-160.0);
        if let Some((gx, gy_s, _)) = project_point(
            [ev.position[0], gy, ev.position[2]],
            cam_pos,
            cam_target,
            frame.camera_fov,
            frame.width,
            frame.height,
        ) {
            draw_filled_circle(
                buf,
                frame.width,
                frame.height,
                gx,
                gy_s,
                (38.0 * persp).max(8.0),
                [0, 0, 0, (110.0 * ev.opacity) as u8],
            );
        }
    }

    if let Some(rig) = ev.layer.rig.as_ref() {
        let t = ev.local_time_sec * rig.anim_speed.unwrap_or(1.0);
        let wave = (t * 7.5).sin();
        let ink = parse_hex_rgba(rig.ink_color.as_deref().unwrap_or("#F5F5F0"), ev.opacity);
        let vest = parse_hex_rgba(rig.vest_color.as_deref().unwrap_or("#F59E0B"), ev.opacity);
        let helmet = parse_hex_rgba(rig.helmet_color.as_deref().unwrap_or("#E2E4E9"), ev.opacity);
        let sc_x = ev.scale[0] * persp;
        let sc_y = ev.scale[1] * persp;
        let pt = |lx: f64, ly: f64| -> (f64, f64) { (sx + lx * sc_x, sy - ly * sc_y) };

        let (hip_x, hip_y) = pt(0.0, -14.0);
        let (neck_x, neck_y) = pt(0.0, 56.0);
        let (ls_x, ls_y) = pt(-16.0, 48.0);
        let (rs_x, rs_y) = pt(16.0, 48.0);
        let (lh_x, lh_y) = pt(-34.0, -4.0);
        let (rh_x, rh_y) = if rig.pose == "wave" {
            pt(48.0 + wave * 16.0, 98.0)
        } else {
            pt(34.0, -4.0)
        };
        let (lf_x, lf_y) = pt(-20.0, -108.0);
        let (rf_x, rf_y) = pt(20.0, -108.0);
        let thick = (5.0 * persp).max(2.0);

        draw_line_thick(buf, frame.width, frame.height, hip_x, hip_y, neck_x, neck_y, thick, ink);
        draw_line_thick(buf, frame.width, frame.height, ls_x, ls_y, lh_x, lh_y, thick, ink);
        draw_line_thick(buf, frame.width, frame.height, rs_x, rs_y, rh_x, rh_y, thick, ink);
        draw_line_thick(buf, frame.width, frame.height, hip_x, hip_y, lf_x, lf_y, thick, ink);
        draw_line_thick(buf, frame.width, frame.height, hip_x, hip_y, rf_x, rf_y, thick, ink);

        draw_filled_rect(
            buf,
            frame.width,
            frame.height,
            sx - 14.0 * sc_x,
            neck_y,
            28.0 * sc_x,
            56.0 * sc_y,
            vest,
            None,
        );

        let (hx, hy) = pt(0.0, 80.0);
        let hr = (19.0 * persp).max(4.0);
        draw_filled_circle(buf, frame.width, frame.height, hx, hy, hr, ink);
        draw_filled_rect(buf, frame.width, frame.height, hx - hr, hy - hr * 1.15, hr * 2.0, hr * 0.75, helmet, None);
    }
}

fn apply_god_rays_software(buf: &mut [u8], frame: &EvaluatedFrameState) {
    let cfg = &frame.environment.god_rays;
    if !cfg.enabled || cfg.intensity <= 0.01 {
        return;
    }
    let w = frame.width;
    let h = frame.height;
    let sun_dir = frame.environment.sun_direction;
    let sun_world = [
        frame.camera_target[0] + sun_dir[0] * 1400.0,
        frame.camera_target[1] + sun_dir[1] * 1400.0,
        frame.camera_target[2] + sun_dir[2] * 1400.0,
    ];
    let (sx, sy) = project_point(sun_world, frame.camera_pos, frame.camera_target, frame.camera_fov, w, h)
        .map(|(x, y, _)| (x, y))
        .unwrap_or(((w as f64) * 0.72, (h as f64) * 0.22));
    let dw = (w / 4).max(48) as usize;
    let dh = (h / 4).max(32) as usize;
    let sun_x = (sx / w as f64) * (dw as f64);
    let sun_y = (sy / h as f64) * (dh as f64);
    let sun_rgb = parse_hex_rgb01(&frame.environment.sun_color);
    let samples = cfg.samples.unwrap_or(20).clamp(8, 32);
    let decay = cfg.decay.clamp(0.75, 0.99);
    let density = cfg.density.clamp(0.1, 2.0);
    let intensity = cfg.intensity.clamp(0.0, 2.0);
    let mut rays = vec![0.0_f64; dw * dh];

    for y in 0..dh {
        for x in 0..dw {
            let mut cx = x as f64;
            let mut cy = y as f64;
            let step_x = ((cx - sun_x) / (samples as f64)) * density;
            let step_y = ((cy - sun_y) / (samples as f64)) * density;
            let mut illum = 1.0;
            let mut accum = 0.0;
            for _ in 0..samples {
                cx -= step_x;
                cy -= step_y;
                let ix = cx.round().clamp(0.0, (dw - 1) as f64) as usize;
                let iy = cy.round().clamp(0.0, (dh - 1) as f64) as usize;
                let fx = ((ix as f64 / dw as f64) * w as f64) as usize;
                let fy = ((iy as f64 / dh as f64) * h as f64) as usize;
                let si = (fy.min(h as usize - 1) * w as usize + fx.min(w as usize - 1)) * 4;
                let lum = (0.2126 * buf[si] as f64 + 0.7152 * buf[si + 1] as f64 + 0.0722 * buf[si + 2] as f64) / 255.0;
                if lum > 0.3 {
                    accum += lum * illum;
                }
                illum *= decay;
            }
            rays[y * dw + x] = ((accum / samples as f64) * intensity * 1.7).min(1.0);
        }
    }

    for y in 0..(h as usize) {
        let dy = ((y as f64 / h as f64) * dh as f64).min((dh - 1) as f64) as usize;
        for x in 0..(w as usize) {
            let dx = ((x as f64 / w as f64) * dw as f64).min((dw - 1) as f64) as usize;
            let v = rays[dy * dw + dx] * 255.0;
            let oi = (y * (w as usize) + x) * 4;
            buf[oi] = ((buf[oi] as f64) + v * sun_rgb[0]).min(255.0) as u8;
            buf[oi + 1] = ((buf[oi + 1] as f64) + v * sun_rgb[1]).min(255.0) as u8;
            buf[oi + 2] = ((buf[oi + 2] as f64) + v * sun_rgb[2]).min(255.0) as u8;
        }
    }
}

fn apply_bloom_software(buf: &mut [u8], w: u32, h: u32, threshold: f64, intensity: f64) {
    let dw = ((w / 4).max(16)) as usize;
    let dh = ((h / 4).max(16)) as usize;
    let mut bright = vec![0.0_f64; dw * dh * 3];
    let thresh255 = (threshold * 255.0).clamp(10.0, 254.0);

    for dy in 0..dh {
        let sy = ((((dy as f64) + 0.5) * (h as f64 / dh as f64)) as usize).min((h - 1) as usize);
        for dx in 0..dw {
            let sx = ((((dx as f64) + 0.5) * (w as f64 / dw as f64)) as usize).min((w - 1) as usize);
            let si = (sy * (w as usize) + sx) * 4;
            let r = buf[si] as f64;
            let g = buf[si + 1] as f64;
            let b = buf[si + 2] as f64;
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if lum > thresh255 {
                let gain = (lum - thresh255) / (255.0 - thresh255).max(1.0);
                let di = (dy * dw + dx) * 3;
                bright[di] = r * gain;
                bright[di + 1] = g * gain;
                bright[di + 2] = b * gain;
            }
        }
    }

    let mut tmp = vec![0.0_f64; bright.len()];
    let rad: i32 = 3;
    let span = (rad * 2 + 1) as f64;
    for y in 0..dh {
        for x in 0..dw {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for k in -rad..=rad {
                let sx = (x as i32 + k).clamp(0, (dw - 1) as i32) as usize;
                let si = (y * dw + sx) * 3;
                r += bright[si];
                g += bright[si + 1];
                b += bright[si + 2];
            }
            let di = (y * dw + x) * 3;
            tmp[di] = r / span;
            tmp[di + 1] = g / span;
            tmp[di + 2] = b / span;
        }
    }
    for y in 0..dh {
        for x in 0..dw {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for k in -rad..=rad {
                let sy = (y as i32 + k).clamp(0, (dh - 1) as i32) as usize;
                let si = (sy * dw + x) * 3;
                r += tmp[si];
                g += tmp[si + 1];
                b += tmp[si + 2];
            }
            let di = (y * dw + x) * 3;
            bright[di] = r / span;
            bright[di + 1] = g / span;
            bright[di + 2] = b / span;
        }
    }

    let scale_int = intensity.clamp(0.0, 1.5);
    for y in 0..(h as usize) {
        let fy = (y as f64 / h as f64) * ((dh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(dh - 1);
        let ty = fy - (y0 as f64);
        for x in 0..(w as usize) {
            let fx = (x as f64 / w as f64) * ((dw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(dw - 1);
            let tx = fx - (x0 as f64);
            let i00 = (y0 * dw + x0) * 3;
            let i10 = (y0 * dw + x1) * 3;
            let i01 = (y1 * dw + x0) * 3;
            let i11 = (y1 * dw + x1) * 3;
            let br = (bright[i00] * (1.0 - tx) + bright[i10] * tx) * (1.0 - ty)
                + (bright[i01] * (1.0 - tx) + bright[i11] * tx) * ty;
            let bg = (bright[i00 + 1] * (1.0 - tx) + bright[i10 + 1] * tx) * (1.0 - ty)
                + (bright[i01 + 1] * (1.0 - tx) + bright[i11 + 1] * tx) * ty;
            let bb = (bright[i00 + 2] * (1.0 - tx) + bright[i10 + 2] * tx) * (1.0 - ty)
                + (bright[i01 + 2] * (1.0 - tx) + bright[i11 + 2] * tx) * ty;
            let oi = (y * (w as usize) + x) * 4;
            buf[oi] = ((buf[oi] as f64) + br * scale_int).clamp(0.0, 255.0) as u8;
            buf[oi + 1] = ((buf[oi + 1] as f64) + bg * scale_int).clamp(0.0, 255.0) as u8;
            buf[oi + 2] = ((buf[oi + 2] as f64) + bb * scale_int).clamp(0.0, 255.0) as u8;
        }
    }
}

fn aces_tone_map(x: f64) -> f64 {
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

fn apply_cinema_post_process(
    buf: &mut [u8],
    w: u32,
    h: u32,
    cfg: &PostProcessConfig,
    frame_index: u32,
) {
    let tone = cfg.tone_mapping.as_deref().unwrap_or("none");
    let exposure = cfg.exposure.unwrap_or(1.0);
    let contrast = cfg.contrast.unwrap_or(1.0);
    let saturation = cfg.saturation.unwrap_or(1.0);
    let ca = cfg.chromatic_aberration.unwrap_or(0.0);
    let vignette = cfg.vignette.unwrap_or(0.0);
    let grain = cfg.film_grain.unwrap_or(0.0);
    let grade = cfg.color_grade.as_ref();

    let needs_pass = tone != "none"
        || (exposure - 1.0).abs() > 0.005
        || (contrast - 1.0).abs() > 0.005
        || (saturation - 1.0).abs() > 0.005
        || ca > 0.001
        || vignette > 0.001
        || grain > 0.001
        || grade.is_some();

    if needs_pass {
        let copy = if ca > 0.001 { Some(buf.to_vec()) } else { None };
        let ca_px = (ca * 8.0).round() as i32;
        let mut rng = Mulberry32::new(frame_index.wrapping_mul(7919).wrapping_add(1337));
        let sh = grade.and_then(|g| g.shadows_rgb).unwrap_or([1.0, 1.0, 1.0]);
        let mid = grade.and_then(|g| g.midtones_rgb).unwrap_or([1.0, 1.0, 1.0]);
        let hi = grade.and_then(|g| g.highlights_rgb).unwrap_or([1.0, 1.0, 1.0]);

        for y in 0..(h as usize) {
            let ny = (y as f64 / h as f64) * 2.0 - 1.0;
            for x in 0..(w as usize) {
                let i = (y * (w as usize) + x) * 4;
                let mut r = buf[i] as f64 / 255.0;
                let mut g = buf[i + 1] as f64 / 255.0;
                let mut b = buf[i + 2] as f64 / 255.0;

                if let Some(ref src) = copy {
                    if ca_px > 0 {
                        let rx = (x as i32 - ca_px).clamp(0, (w as i32) - 1) as usize;
                        let bx = (x as i32 + ca_px).clamp(0, (w as i32) - 1) as usize;
                        r = src[(y * (w as usize) + rx) * 4] as f64 / 255.0;
                        b = src[(y * (w as usize) + bx) * 4 + 2] as f64 / 255.0;
                    }
                }

                r *= exposure;
                g *= exposure;
                b *= exposure;
                if tone == "aces" {
                    r = aces_tone_map(r);
                    g = aces_tone_map(g);
                    b = aces_tone_map(b);
                } else if tone == "reinhard" {
                    r /= 1.0 + r;
                    g /= 1.0 + g;
                    b /= 1.0 + b;
                }

                if grade.is_some() {
                    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let w_sh = (1.0 - lum * 2.0).max(0.0);
                    let w_hi = (lum * 2.0 - 1.0).max(0.0);
                    let w_mid = (1.0 - w_sh - w_hi).max(0.0);
                    r *= sh[0] * w_sh + mid[0] * w_mid + hi[0] * w_hi;
                    g *= sh[1] * w_sh + mid[1] * w_mid + hi[1] * w_hi;
                    b *= sh[2] * w_sh + mid[2] * w_mid + hi[2] * w_hi;
                }

                r = (r - 0.5) * contrast + 0.5;
                g = (g - 0.5) * contrast + 0.5;
                b = (b - 0.5) * contrast + 0.5;
                let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                r = l + (r - l) * saturation;
                g = l + (g - l) * saturation;
                b = l + (b - l) * saturation;

                if vignette > 0.001 {
                    let nx = (x as f64 / w as f64) * 2.0 - 1.0;
                    let vig = (1.0 - (nx * nx + ny * ny) * vignette * 0.45).max(0.1);
                    r *= vig;
                    g *= vig;
                    b *= vig;
                }
                if grain > 0.001 {
                    let gn = (rng.next_f64() - 0.5) * grain * 0.16;
                    r += gn;
                    g += gn;
                    b += gn;
                }

                buf[i] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                buf[i + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                buf[i + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let lb = cfg.letterbox_aspect.unwrap_or(0.0);
    if lb > 0.5 {
        let target_h = (w as f64) / lb;
        if target_h < h as f64 {
            let bar_h = (((h as f64) - target_h) * 0.5).round() as usize;
            for y in 0..(h as usize) {
                if y < bar_h || y >= (h as usize) - bar_h {
                    let row = y * (w as usize) * 4;
                    for x in 0..(w as usize) {
                        buf[row + x * 4] = 0;
                        buf[row + x * 4 + 1] = 0;
                        buf[row + x * 4 + 2] = 0;
                        buf[row + x * 4 + 3] = 255;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_layer_to_target(
    buf: &mut [u8],
    z_buf: &mut [f64],
    frame: &EvaluatedFrameState,
    ev: &EvaluatedLayerState,
    shadow_map: Option<&ShadowMap>,
    cam_pos: Vec3,
    cam_target: Vec3,
    pass: RenderPass,
) {
    match ev.kind.as_str() {
        "3d" => {
            if pass == RenderPass::Beauty {
                draw_3d_ground_shadow(buf, frame, ev, ev.layer.ground_y.unwrap_or(-160.0));
            }
            rasterize_3d_layer(buf, z_buf, frame, ev, shadow_map, cam_pos, cam_target, pass);
            if !ev.evaluated_bones.is_empty() {
                draw_skeleton_bones(buf, frame, &ev.evaluated_bones, ev.opacity, cam_pos, cam_target);
            }
        }
        "2.7d" => {
            rasterize_27d_stickman(buf, frame, ev, cam_pos, cam_target);
            if !ev.evaluated_bones.is_empty() {
                draw_skeleton_bones(buf, frame, &ev.evaluated_bones, ev.opacity, cam_pos, cam_target);
            }
        }
        "volume" => rasterize_volume_layer(buf, frame, ev, cam_pos, cam_target),
        "2.5d" => {
            let hw = ev.layer.width.unwrap_or(400.0) * ev.scale[0] * 0.5;
            let hh = ev.layer.height.unwrap_or(220.0) * ev.scale[1] * 0.5;
            let local_corners: [Vec3; 4] = [
                [-hw, hh, 0.0],
                [hw, hh, 0.0],
                [hw, -hh, 0.0],
                [-hw, -hh, 0.0],
            ];
            let mut screen_pts = Vec::with_capacity(4);
            for lc in local_corners {
                let wp = transform_point_mat4(&ev.world_matrix, lc);
                if let Some(sp) = project_point(wp, cam_pos, cam_target, frame.camera_fov, frame.width, frame.height) {
                    screen_pts.push(sp);
                }
            }
            if screen_pts.len() == 4 {
                let c0 = screen_pts[0];
                let c1 = screen_pts[1];
                let c2 = screen_pts[2];
                let c3 = screen_pts[3];
                let fill_col = [24, 27, 32, (218.0 * ev.opacity) as u8];
                let border_col = [245, 245, 240, (64.0 * ev.opacity) as u8];
                let accent_col = parse_hex_rgba(ev.layer.accent_color.as_deref().unwrap_or("#E2E4E9"), ev.opacity);

                rasterize_triangle_z(buf, z_buf, frame.width, frame.height, c0, c1, c2, fill_col);
                rasterize_triangle_z(buf, z_buf, frame.width, frame.height, c0, c2, c3, fill_col);

                draw_line_thick(buf, frame.width, frame.height, c0.0, c0.1, c1.0, c1.1, 1.6, accent_col);
                draw_line_thick(buf, frame.width, frame.height, c1.0, c1.1, c2.0, c2.1, 1.0, border_col);
                draw_line_thick(buf, frame.width, frame.height, c2.0, c2.1, c3.0, c3.1, 1.0, border_col);
                draw_line_thick(buf, frame.width, frame.height, c3.0, c3.1, c0.0, c0.1, 1.0, border_col);

                let card_px_w = (c1.0 - c0.0).hypot(c1.1 - c0.1);
                let card_px_h = (c3.0 - c0.0).hypot(c3.1 - c0.1);
                let text_scale = (card_px_h / 220.0).clamp(0.45, 1.6);
                let left_x = (c0.0 + c3.0) * 0.5 + 16.0 * text_scale;
                let top_y = (c0.1 + c1.1) * 0.5;

                if card_px_w > 40.0 {
                    if let Some(ml) = ev.layer.metric_label.as_deref() {
                        draw_ttf_or_bitmap_text(buf, frame.width, frame.height, ml, left_x, top_y + 18.0 * text_scale, (10.0 * text_scale).max(8.0), [142, 146, 155, (255.0 * ev.opacity) as u8], false, None, None);
                    }
                    if let Some(mv) = ev.layer.metric_value.as_deref() {
                        draw_ttf_or_bitmap_text(buf, frame.width, frame.height, mv, left_x, top_y + 42.0 * text_scale, (20.0 * text_scale).max(11.0), accent_col, false, None, None);
                    }
                    if let Some(title) = ev.layer.title.as_deref() {
                        draw_ttf_or_bitmap_text(buf, frame.width, frame.height, title, left_x, top_y + card_px_h - 34.0 * text_scale, (12.0 * text_scale).max(9.0), [245, 245, 240, (255.0 * ev.opacity) as u8], false, None, None);
                    }
                    if let Some(sub) = ev.layer.subtitle.as_deref() {
                        draw_ttf_or_bitmap_text(buf, frame.width, frame.height, sub, left_x, top_y + card_px_h - 16.0 * text_scale, (10.0 * text_scale).max(8.0), [142, 146, 155, (255.0 * ev.opacity) as u8], false, None, None);
                    }
                }
            }
        }
        "particles" => {
            if ev.layer.mode.as_deref() == Some("volumetricGrid") {
                rasterize_volume_layer(buf, frame, ev, cam_pos, cam_target);
            } else if let Some(origin) = ev.layer.emitter_position {
                let world_origin = [ev.position[0] + origin[0], ev.position[1] + origin[1], ev.position[2] + origin[2]];
                let max_p = ev.layer.max_particles.unwrap_or(80).min(240);
                let emit_rate = ev.layer.emit_rate.unwrap_or(30.0).max(1.0);
                let life = ev.layer.lifetime_sec.unwrap_or(1.5).max(0.1);
                let col = parse_hex_rgba(ev.layer.color_start.as_deref().unwrap_or("#F59E0B"), ev.opacity);
                let total = ((ev.local_time_sec * emit_rate).floor() as usize) + 1;
                let start = total.saturating_sub(max_p);
                for i in start..total {
                    let age = ev.local_time_sec - (i as f64 / emit_rate);
                    if age < 0.0 || age > life {
                        continue;
                    }
                    let mut s = ev.layer.seed.unwrap_or(1337) ^ ((i as u32).wrapping_mul(0x9e3779b1));
                    s ^= s << 13;
                    s ^= s >> 17;
                    let ux = ((s & 0xffff) as f64 / 65535.0) - 0.5;
                    let uy = (s >> 16) as f64 / 65535.0;
                    let pos = [
                        world_origin[0] + ux * 240.0 * age,
                        world_origin[1] + (140.0 + uy * 200.0) * age - 160.0 * age * age,
                        world_origin[2],
                    ];
                    if let Some((px, py, z)) = project_point(pos, cam_pos, cam_target, frame.camera_fov, frame.width, frame.height) {
                        let r = ((frame.height as f64 * 0.9) / z.max(120.0) * 5.0).max(1.5);
                        draw_filled_circle(buf, frame.width, frame.height, px, py, r, col);
                    }
                }
            }
        }
        "2d" => {
            if let Some((sx, sy, z)) = project_point(ev.position, cam_pos, cam_target, frame.camera_fov, frame.width, frame.height) {
                let scale = (frame.height as f64 * 1.1) / z.max(120.0);
                if let Some(vec_cfg) = &ev.layer.vector {
                    let stroke_col = parse_hex_rgba(vec_cfg.stroke.as_deref().unwrap_or("#8E929B"), ev.opacity);
                    let stroke_w = (vec_cfg.stroke_width.unwrap_or(1.8) * scale).max(1.0);
                    if let Some(svg_d) = vec_cfg.svg_path.as_deref() {
                        let mut polys = parse_svg_path_polylines(svg_d, 12);
                        if let Some(to_d) = vec_cfg.morph_to_svg_path.as_deref() {
                            let to_polys = parse_svg_path_polylines(to_d, 12);
                            if !to_polys.is_empty() && ev.morph_progress > 0.0001 {
                                let count = polys.len().max(to_polys.len());
                                let mut morphed = Vec::with_capacity(count);
                                let t = ev.morph_progress.clamp(0.0, 1.0);
                                for idx in 0..count {
                                    let a = resample_polyline(&polys[idx.min(polys.len() - 1)], 48);
                                    let b = resample_polyline(&to_polys[idx.min(to_polys.len() - 1)], 48);
                                    let pts = a.iter().zip(b.iter()).map(|(pa, pb)| [
                                        pa[0] + (pb[0] - pa[0]) * t,
                                        pa[1] + (pb[1] - pa[1]) * t,
                                    ]).collect();
                                    morphed.push(SvgPolyline { points: pts, closed: to_polys[idx.min(to_polys.len() - 1)].closed });
                                }
                                polys = morphed;
                            }
                        }
                        polys = trim_polylines(polys, ev.trim_start, ev.trim_end, ev.trim_offset);
                        for poly in polys {
                            let scr: Vec<[f64; 2]> = poly.points.iter().map(|p| [sx + p[0] * ev.scale[0] * scale, sy + p[1] * ev.scale[1] * scale]).collect();
                            if poly.closed {
                                if let Some(fill_hex) = vec_cfg.fill.as_deref() {
                                    fill_polygon_scanline(buf, frame.width, frame.height, &scr, parse_hex_rgba(fill_hex, ev.opacity));
                                }
                            }
                            for i in 0..scr.len().saturating_sub(1) {
                                draw_line_thick(buf, frame.width, frame.height, scr[i][0], scr[i][1], scr[i + 1][0], scr[i + 1][1], stroke_w, stroke_col);
                            }
                        }
                    } else if vec_cfg.shape == "polygon" {
                        let pts: Vec<[f64; 2]> = if let Some(raw_pts) = vec_cfg.points.as_ref() {
                            raw_pts.iter().map(|p| [sx + p[0] * ev.scale[0] * scale, sy + p[1] * ev.scale[1] * scale]).collect()
                        } else {
                            let sides = vec_cfg.sides.unwrap_or(6).max(3);
                            let rad = vec_cfg.radius.unwrap_or(80.0) * ev.scale[0] * scale;
                            (0..sides).map(|idx| {
                                let a = (idx as f64 / sides as f64) * std::f64::consts::TAU - std::f64::consts::FRAC_PI_2;
                                [sx + a.cos() * rad, sy + a.sin() * rad]
                            }).collect()
                        };
                        if let Some(fill_hex) = vec_cfg.fill.as_deref() {
                            fill_polygon_scanline(buf, frame.width, frame.height, &pts, parse_hex_rgba(fill_hex, ev.opacity));
                        }
                        for i in 0..pts.len() {
                            let next = pts[(i + 1) % pts.len()];
                            draw_line_thick(buf, frame.width, frame.height, pts[i][0], pts[i][1], next[0], next[1], stroke_w, stroke_col);
                        }
                    } else {
                        let rad = vec_cfg.radius.unwrap_or(80.0) * scale;
                        let segs = 48;
                        for i in 0..segs {
                            let a0 = (i as f64 / segs as f64) * std::f64::consts::TAU;
                            let a1 = ((i + 1) as f64 / segs as f64) * std::f64::consts::TAU;
                            draw_line_thick(buf, frame.width, frame.height, sx + a0.cos() * rad, sy + a0.sin() * rad, sx + a1.cos() * rad, sy + a1.sin() * rad, 1.5, stroke_col);
                        }
                    }
                }
                if let Some(chart) = &ev.layer.chart {
                    let cw = chart.width.unwrap_or(360.0) * scale;
                    let ch = chart.height.unwrap_or(190.0) * scale;
                    let x0 = sx - cw * 0.5;
                    let y0 = sy - ch * 0.5;
                    draw_filled_rect(buf, frame.width, frame.height, x0, y0, cw, ch, [24, 27, 32, (230.0 * ev.opacity) as u8], Some([245, 245, 240, (50.0 * ev.opacity) as u8]));
                    if let Some(title) = chart.title.as_deref() {
                        draw_ttf_or_bitmap_text(buf, frame.width, frame.height, title, x0 + 16.0 * scale, y0 + 16.0 * scale, (11.0 * scale).max(8.0), [226, 228, 233, 255], false, None, None);
                    }
                    let max_val = chart.max_value.unwrap_or_else(|| chart.data.iter().map(|d| d.value).fold(1.0_f64, f64::max));
                    let prog = chart.animate_progress.unwrap_or(1.0).clamp(0.0, 1.0);
                    let pad = 22.0 * scale;
                    let plot_w = (cw - pad * 2.0).max(1.0);
                    let plot_h = (ch - pad * 2.0 - 14.0 * scale).max(1.0);
                    let base_y = y0 + ch - pad;

                    if chart.chart_type == "bar" {
                        let slot = plot_w / (chart.data.len().max(1) as f64);
                        let bw = (slot * 0.56).max(6.0);
                        for (idx, d) in chart.data.iter().enumerate() {
                            let bh = ((d.value / max_val.max(0.001)) * plot_h * prog).max(2.0);
                            let bx = x0 + pad + (idx as f64) * slot + (slot - bw) * 0.5;
                            let col = parse_hex_rgba(d.color.as_deref().unwrap_or("#E2E4E9"), ev.opacity);
                            draw_filled_rect(buf, frame.width, frame.height, bx, base_y - bh, bw, bh, col, None);
                            draw_ttf_or_bitmap_text(buf, frame.width, frame.height, &d.label, bx + bw * 0.5, base_y + 10.0 * scale, (9.0 * scale).max(8.0), [142, 146, 155, 255], true, None, None);
                        }
                    } else if chart.data.len() >= 2 {
                        let line_col = [226, 228, 233, (255.0 * ev.opacity) as u8];
                        for i in 0..(chart.data.len() - 1) {
                            let xa = x0 + pad + (i as f64 / (chart.data.len() - 1) as f64) * plot_w;
                            let ya = base_y - (chart.data[i].value / max_val.max(0.001)) * plot_h * prog;
                            let xb = x0 + pad + ((i + 1) as f64 / (chart.data.len() - 1) as f64) * plot_w;
                            let yb = base_y - (chart.data[i + 1].value / max_val.max(0.001)) * plot_h * prog;
                            draw_line_thick(buf, frame.width, frame.height, xa, ya, xb, yb, 2.0, line_col);
                        }
                    }
                }
                if let Some(txt) = &ev.layer.text {
                    let font_px = (txt.font_size * 0.62 * ev.scale[0] * scale).max(9.0);
                    let col = parse_hex_rgba(&txt.color, ev.opacity);
                    let stroke = txt.stroke_color.as_deref().map(|s| parse_hex_rgba(s, ev.opacity)).or(Some([0, 0, 0, (180.0 * ev.opacity) as u8]));
                    draw_ttf_or_bitmap_text(
                        buf,
                        frame.width,
                        frame.height,
                        &txt.content,
                        sx,
                        sy,
                        font_px,
                        col,
                        txt.align.as_deref().unwrap_or("center") == "center",
                        stroke,
                        txt.font_path.as_deref(),
                    );
                }
            }
        }
        _ => {}
    }
}

/// Deterministic Tier-3 CPU RGBA software rasterizer for headless servers and Android Termux ARM64.
pub fn render_frame_rgba_software(frame: &EvaluatedFrameState) -> Vec<u8> {
    render_frame_rgba_software_pass(frame, RenderPass::Beauty)
}

pub fn render_frame_rgba_software_pass(frame: &EvaluatedFrameState, pass: RenderPass) -> Vec<u8> {
    let pixel_count = (frame.width as usize) * (frame.height as usize);
    let mut buf = vec![0u8; pixel_count * 4];
    let mut z_buf = vec![f64::INFINITY; pixel_count];

    if pass != RenderPass::Beauty {
        let bg: [u8; 4] = if pass == RenderPass::Silhouette { [0, 0, 0, 255] } else { [11, 12, 16, 255] };
        for chunk in buf.chunks_exact_mut(4) {
            chunk.copy_from_slice(&bg);
        }
    } else {
        let sky_top = parse_hex_rgba(&frame.environment.sky_top_color, 1.0);
        let sky_bot = parse_hex_rgba(&frame.environment.sky_bottom_color, 1.0);
        for y in 0..frame.height {
            let t = if frame.height > 1 { (y as f64) / ((frame.height - 1) as f64) } else { 0.0 };
            let row_col = [
                ((sky_top[0] as f64) + ((sky_bot[0] as f64) - (sky_top[0] as f64)) * t).round() as u8,
                ((sky_top[1] as f64) + ((sky_bot[1] as f64) - (sky_top[1] as f64)) * t).round() as u8,
                ((sky_top[2] as f64) + ((sky_bot[2] as f64) - (sky_top[2] as f64)) * t).round() as u8,
                255,
            ];
            let row_start = (y as usize) * (frame.width as usize) * 4;
            for x in 0..(frame.width as usize) {
                let idx = row_start + x * 4;
                buf[idx..idx + 4].copy_from_slice(&row_col);
            }
        }
    }

    let shadow_map = if pass == RenderPass::Beauty {
        build_shadow_map(frame)
    } else {
        None
    };

    if pass == RenderPass::Beauty
        && frame.environment.reflections.enabled
        && frame.environment.reflections.intensity > 0.01
    {
        let plane_y = frame.environment.reflections.plane_y.unwrap_or(-160.0);
        let mut refl_buf = vec![0u8; pixel_count * 4];
        let mut refl_z = vec![f64::INFINITY; pixel_count];
        let refl_cam = [frame.camera_pos[0], 2.0 * plane_y - frame.camera_pos[1], frame.camera_pos[2]];
        let refl_tgt = [frame.camera_target[0], 2.0 * plane_y - frame.camera_target[1], frame.camera_target[2]];
        for ev in &frame.layers {
            if ev.kind == "3d" {
                if ev.layer.mesh_type.as_deref() == Some("plane")
                    || ev.layer.material.as_ref().and_then(|m| m.shading_model.as_deref()) == Some("water")
                {
                    continue;
                }
                rasterize_3d_layer(&mut refl_buf, &mut refl_z, frame, ev, None, refl_cam, refl_tgt, RenderPass::Beauty);
            } else if ev.kind == "2.7d" {
                rasterize_27d_stickman(&mut refl_buf, frame, ev, refl_cam, refl_tgt);
            }
        }
        let r_scale = (frame.environment.reflections.intensity * 0.68).clamp(0.0, 1.0);
        for i in (0..buf.len()).step_by(4) {
            let a = (refl_buf[i + 3] as f64 / 255.0) * r_scale;
            if a > 0.005 {
                buf[i] = ((refl_buf[i] as f64) * a + (buf[i] as f64) * (1.0 - a)).round() as u8;
                buf[i + 1] = ((refl_buf[i + 1] as f64) * a + (buf[i + 1] as f64) * (1.0 - a)).round() as u8;
                buf[i + 2] = ((refl_buf[i + 2] as f64) * a + (buf[i + 2] as f64) * (1.0 - a)).round() as u8;
            }
        }
    }

    let mut by_id: HashMap<&str, &EvaluatedLayerState> = HashMap::new();
    for ev in &frame.layers {
        by_id.insert(ev.id.as_str(), ev);
    }

    for ev in &frame.layers {
        if let Some(mask) = ev.layer.mask.as_ref() {
            if let Some(mask_target) = by_id.get(mask.target_layer_id.as_str()) {
                let mut work_buf = vec![0u8; pixel_count * 4];
                let mut mask_buf = vec![0u8; pixel_count * 4];
                let mut temp_z1 = z_buf.clone();
                let mut temp_z2 = z_buf.clone();
                render_layer_to_target(&mut work_buf, &mut temp_z1, frame, ev, shadow_map.as_ref(), frame.camera_pos, frame.camera_target, pass);
                render_layer_to_target(&mut mask_buf, &mut temp_z2, frame, mask_target, shadow_map.as_ref(), frame.camera_pos, frame.camera_target, pass);
                for i in (0..buf.len()).step_by(4) {
                    if work_buf[i + 3] == 0 {
                        continue;
                    }
                    let mut ma = mask_buf[i + 3] as f64 / 255.0;
                    if mask.mode == "luma" {
                        let lum = (0.2126 * mask_buf[i] as f64 + 0.7152 * mask_buf[i + 1] as f64 + 0.0722 * mask_buf[i + 2] as f64) / 255.0;
                        ma *= lum;
                    } else if mask.mode == "alphaInverted" {
                        ma = 1.0 - ma;
                    }
                    let sa = (work_buf[i + 3] as f64 / 255.0) * ma;
                    if sa > 0.005 {
                        let inv = 1.0 - sa;
                        buf[i] = ((work_buf[i] as f64) * sa + (buf[i] as f64) * inv).round() as u8;
                        buf[i + 1] = ((work_buf[i + 1] as f64) * sa + (buf[i + 1] as f64) * inv).round() as u8;
                        buf[i + 2] = ((work_buf[i + 2] as f64) * sa + (buf[i + 2] as f64) * inv).round() as u8;
                    }
                }
                continue;
            }
        }
        render_layer_to_target(&mut buf, &mut z_buf, frame, ev, shadow_map.as_ref(), frame.camera_pos, frame.camera_target, pass);
    }

    if pass == RenderPass::Beauty {
        apply_god_rays_software(&mut buf, frame);

        if frame.environment.bloom.enabled && frame.environment.bloom.intensity > 0.01 {
            apply_bloom_software(
                &mut buf,
                frame.width,
                frame.height,
                frame.environment.bloom.threshold,
                frame.environment.bloom.intensity,
            );
        }

        apply_cinema_post_process(&mut buf, frame.width, frame.height, &frame.environment.post_process, frame.frame_index);

        if let Some(cap) = frame.active_caption.as_ref() {
            let cy = (frame.height as f64) * cap.position_y;
            let font_px = ((cap.font_size * (frame.width as f64)) / 1280.0 * 0.72).max(12.0);
            let col = parse_hex_rgba(&cap.color, 1.0);
            draw_ttf_or_bitmap_text(
                &mut buf,
                frame.width,
                frame.height,
                &cap.text,
                (frame.width as f64) * 0.5,
                cy,
                font_px,
                col,
                true,
                if cap.style == "word-pop-stroke" {
                    Some([0, 0, 0, 255])
                } else {
                    None
                },
                None,
            );
        }
    }

    buf
}
