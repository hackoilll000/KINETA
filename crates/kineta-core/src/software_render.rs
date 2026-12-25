use crate::schema::{EvaluatedFrameState, EvaluatedLayerState, Vec3};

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
    buf[idx + 3] = 255;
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

fn transform_trs(v: Vec3, pos: Vec3, rot_deg: Vec3, scale: Vec3) -> Vec3 {
    let mut p = [v[0] * scale[0], v[1] * scale[1], v[2] * scale[2]];
    let (rx, ry, rz) = (
        rot_deg[0].to_radians(),
        rot_deg[1].to_radians(),
        rot_deg[2].to_radians(),
    );
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    let y1 = p[1] * cx - p[2] * sx;
    let z1 = p[1] * sx + p[2] * cx;
    p[1] = y1;
    p[2] = z1;

    let x2 = p[0] * cy + p[2] * sy;
    let z2 = -p[0] * sy + p[2] * cy;
    p[0] = x2;
    p[2] = z2;

    let x3 = p[0] * cz - p[1] * sz;
    let y3 = p[0] * sz + p[1] * cz;
    [x3 + pos[0], y3 + pos[1], p[2] + pos[2]]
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
            if is_edge {
                if let Some(b_col) = border {
                    blend_pixel(buf, width, height, x, y, b_col);
                    continue;
                }
            }
            blend_pixel(buf, width, height, x, y, fill);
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

fn build_mesh_triangles(mesh_type: &str, radius: f64, segments: u32) -> (Vec<Vec3>, Vec<[usize; 3]>) {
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
        "torus" | "torusKnot" => {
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

fn rasterize_3d_layer(
    buf: &mut [u8],
    z_buf: &mut [f64],
    frame: &EvaluatedFrameState,
    ev: &EvaluatedLayerState,
) {
    let mesh_type = ev.layer.mesh_type.as_deref().unwrap_or("icosahedron");
    let radius = ev.layer.radius.unwrap_or(120.0);
    let segments = ev.layer.segments.unwrap_or(24);
    let (verts, tris) = build_mesh_triangles(mesh_type, radius, segments);

    let mat = ev.layer.material.as_ref();
    let base_rgba = parse_hex_rgba(mat.map(|m| m.color.as_str()).unwrap_or("#E2E4E9"), ev.opacity);
    let metalness = mat.map(|m| m.metalness).unwrap_or(0.5);
    let roughness = mat.map(|m| m.roughness).unwrap_or(0.35);
    let emissive = mat.and_then(|m| m.emissive_intensity).unwrap_or(0.0);
    let is_wire = mat.map(|m| m.wireframe).unwrap_or(false);

    let key_light = frame
        .lights
        .iter()
        .find(|l| l.kind == "directional")
        .or_else(|| frame.lights.first());
    let key_dir = normalize(
        key_light
            .and_then(|l| l.position)
            .unwrap_or([360.0, 480.0, 560.0]),
    );
    let key_int = key_light.map(|l| l.intensity).unwrap_or(1.2);
    let amb_int = 0.28 + emissive;

    let world_verts: Vec<Vec3> = verts
        .iter()
        .map(|v| transform_trs(*v, ev.position, ev.rotation, ev.scale))
        .collect();
    let proj_verts: Vec<Option<(f64, f64, f64)>> = world_verts
        .iter()
        .map(|wv| {
            project_point(
                *wv,
                frame.camera_pos,
                frame.camera_target,
                frame.camera_fov,
                frame.width,
                frame.height,
            )
        })
        .collect();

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
            frame.camera_pos[0] - centroid[0],
            frame.camera_pos[1] - centroid[1],
            frame.camera_pos[2] - centroid[2],
        ]);
        if dot(n, view_dir) < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }

        let ndotl = dot(n, key_dir).max(0.0);
        let half_v = normalize([
            key_dir[0] + view_dir[0],
            key_dir[1] + view_dir[1],
            key_dir[2] + view_dir[2],
        ]);
        let shininess = 14.0 + (1.0 - roughness.clamp(0.05, 1.0)) * 64.0;
        let spec = dot(n, half_v).max(0.0).powf(shininess) * (0.2 + metalness * 0.85);
        let shade = amb_int + ndotl * key_int * (1.0 - metalness * 0.4);

        let col = [
            ((base_rgba[0] as f64) * shade + 240.0 * spec).clamp(0.0, 255.0) as u8,
            ((base_rgba[1] as f64) * shade + 240.0 * spec).clamp(0.0, 255.0) as u8,
            ((base_rgba[2] as f64) * shade + 240.0 * spec).clamp(0.0, 255.0) as u8,
            base_rgba[3],
        ];
        rasterize_triangle_z(buf, z_buf, frame.width, frame.height, p0, p1, p2, col);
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

fn rasterize_27d_stickman(buf: &mut [u8], frame: &EvaluatedFrameState, ev: &EvaluatedLayerState) {
    let Some((sx, sy, z)) = project_point(
        ev.position,
        frame.camera_pos,
        frame.camera_target,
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
            frame.camera_pos,
            frame.camera_target,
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

/// Deterministic Tier-3 CPU RGBA software rasterizer for headless servers and Android Termux ARM64.
pub fn render_frame_rgba_software(frame: &EvaluatedFrameState) -> Vec<u8> {
    let pixel_count = (frame.width as usize) * (frame.height as usize);
    let mut buf = vec![0u8; pixel_count * 4];
    let mut z_buf = vec![f64::INFINITY; pixel_count];

    let bg = parse_hex_rgba(&frame.background_color, 1.0);
    for chunk in buf.chunks_exact_mut(4) {
        chunk.copy_from_slice(&bg);
    }

    for ev in &frame.layers {
        match ev.kind.as_str() {
            "3d" => rasterize_3d_layer(&mut buf, &mut z_buf, frame, ev),
            "2.7d" => rasterize_27d_stickman(&mut buf, frame, ev),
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
                    let wp = transform_trs(lc, ev.position, ev.rotation, [1.0, 1.0, 1.0]);
                    if let Some(sp) = project_point(
                        wp,
                        frame.camera_pos,
                        frame.camera_target,
                        frame.camera_fov,
                        frame.width,
                        frame.height,
                    ) {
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
                    let accent_col = parse_hex_rgba(
                        ev.layer.accent_color.as_deref().unwrap_or("#E2E4E9"),
                        ev.opacity,
                    );

                    rasterize_triangle_z(&mut buf, &mut z_buf, frame.width, frame.height, c0, c1, c2, fill_col);
                    rasterize_triangle_z(&mut buf, &mut z_buf, frame.width, frame.height, c0, c2, c3, fill_col);

                    draw_line_thick(&mut buf, frame.width, frame.height, c0.0, c0.1, c1.0, c1.1, 1.6, accent_col);
                    draw_line_thick(&mut buf, frame.width, frame.height, c1.0, c1.1, c2.0, c2.1, 1.0, border_col);
                    draw_line_thick(&mut buf, frame.width, frame.height, c2.0, c2.1, c3.0, c3.1, 1.0, border_col);
                    draw_line_thick(&mut buf, frame.width, frame.height, c3.0, c3.1, c0.0, c0.1, 1.0, border_col);

                    let card_px_w = (c1.0 - c0.0).hypot(c1.1 - c0.1);
                    let card_px_h = (c3.0 - c0.0).hypot(c3.1 - c0.1);
                    let text_scale = (card_px_h / 220.0).clamp(0.45, 1.6);
                    let left_x = (c0.0 + c3.0) * 0.5 + 16.0 * text_scale;
                    let top_y = (c0.1 + c1.1) * 0.5;

                    if card_px_w > 40.0 {
                        if let Some(ml) = ev.layer.metric_label.as_deref() {
                            draw_bitmap_text(
                                &mut buf,
                                frame.width,
                                frame.height,
                                ml,
                                left_x,
                                top_y + 18.0 * text_scale,
                                (9.0 * text_scale).max(7.0),
                                [142, 146, 155, (255.0 * ev.opacity) as u8],
                                false,
                                None,
                            );
                        }
                        if let Some(mv) = ev.layer.metric_value.as_deref() {
                            draw_bitmap_text(
                                &mut buf,
                                frame.width,
                                frame.height,
                                mv,
                                left_x,
                                top_y + 38.0 * text_scale,
                                (18.0 * text_scale).max(10.0),
                                accent_col,
                                false,
                                None,
                            );
                        }
                        if let Some(title) = ev.layer.title.as_deref() {
                            draw_bitmap_text(
                                &mut buf,
                                frame.width,
                                frame.height,
                                title,
                                left_x,
                                top_y + card_px_h - 34.0 * text_scale,
                                (11.0 * text_scale).max(8.0),
                                [245, 245, 240, (255.0 * ev.opacity) as u8],
                                false,
                                None,
                            );
                        }
                        if let Some(sub) = ev.layer.subtitle.as_deref() {
                            draw_bitmap_text(
                                &mut buf,
                                frame.width,
                                frame.height,
                                sub,
                                left_x,
                                top_y + card_px_h - 16.0 * text_scale,
                                (9.0 * text_scale).max(7.0),
                                [142, 146, 155, (255.0 * ev.opacity) as u8],
                                false,
                                None,
                            );
                        }
                    }
                }
            }
            "particles" => {
                if let Some(origin) = ev.layer.emitter_position {
                    let world_origin = [
                        ev.position[0] + origin[0],
                        ev.position[1] + origin[1],
                        ev.position[2] + origin[2],
                    ];
                    let max_p = ev.layer.max_particles.unwrap_or(80).min(240);
                    let emit_rate = ev.layer.emit_rate.unwrap_or(30.0).max(1.0);
                    let life = ev.layer.lifetime_sec.unwrap_or(1.5).max(0.1);
                    let col = parse_hex_rgba(
                        ev.layer.color_start.as_deref().unwrap_or("#F59E0B"),
                        ev.opacity,
                    );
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
                        let uy = ((s >> 16) as f64 / 65535.0);
                        let pos = [
                            world_origin[0] + ux * 240.0 * age,
                            world_origin[1] + (140.0 + uy * 200.0) * age - 160.0 * age * age,
                            world_origin[2],
                        ];
                        if let Some((px, py, z)) = project_point(
                            pos,
                            frame.camera_pos,
                            frame.camera_target,
                            frame.camera_fov,
                            frame.width,
                            frame.height,
                        ) {
                            let r = ((frame.height as f64 * 0.9) / z.max(120.0) * 5.0).max(1.5);
                            draw_filled_circle(&mut buf, frame.width, frame.height, px, py, r, col);
                        }
                    }
                }
            }
            "2d" => {
                if let Some((sx, sy, z)) = project_point(
                    ev.position,
                    frame.camera_pos,
                    frame.camera_target,
                    frame.camera_fov,
                    frame.width,
                    frame.height,
                ) {
                    let scale = (frame.height as f64 * 1.1) / z.max(120.0);
                    if let Some(vec_cfg) = &ev.layer.vector {
                        let rad = vec_cfg.radius.unwrap_or(80.0) * scale;
                        let col = parse_hex_rgba(
                            vec_cfg.stroke.as_deref().unwrap_or("#8E929B"),
                            ev.opacity,
                        );
                        let segs = 48;
                        for i in 0..segs {
                            let a0 = (i as f64 / segs as f64) * std::f64::consts::TAU;
                            let a1 = ((i + 1) as f64 / segs as f64) * std::f64::consts::TAU;
                            draw_line_thick(
                                &mut buf,
                                frame.width,
                                frame.height,
                                sx + a0.cos() * rad,
                                sy + a0.sin() * rad,
                                sx + a1.cos() * rad,
                                sy + a1.sin() * rad,
                                1.5,
                                col,
                            );
                        }
                    }
                    if let Some(chart) = &ev.layer.chart {
                        let cw = chart.width.unwrap_or(360.0) * scale;
                        let ch = chart.height.unwrap_or(190.0) * scale;
                        let x0 = sx - cw * 0.5;
                        let y0 = sy - ch * 0.5;
                        draw_filled_rect(
                            &mut buf,
                            frame.width,
                            frame.height,
                            x0,
                            y0,
                            cw,
                            ch,
                            [24, 27, 32, (230.0 * ev.opacity) as u8],
                            Some([245, 245, 240, (50.0 * ev.opacity) as u8]),
                        );
                        if let Some(title) = chart.title.as_deref() {
                            draw_bitmap_text(
                                &mut buf,
                                frame.width,
                                frame.height,
                                title,
                                x0 + 16.0 * scale,
                                y0 + 16.0 * scale,
                                (10.0 * scale).max(7.0),
                                [226, 228, 233, 255],
                                false,
                                None,
                            );
                        }
                        let max_val = chart
                            .max_value
                            .unwrap_or_else(|| chart.data.iter().map(|d| d.value).fold(1.0_f64, f64::max));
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
                                let col = parse_hex_rgba(
                                    d.color.as_deref().unwrap_or("#E2E4E9"),
                                    ev.opacity,
                                );
                                draw_filled_rect(&mut buf, frame.width, frame.height, bx, base_y - bh, bw, bh, col, None);
                                draw_bitmap_text(
                                    &mut buf,
                                    frame.width,
                                    frame.height,
                                    &d.label,
                                    bx + bw * 0.5,
                                    base_y + 8.0 * scale,
                                    (8.0 * scale).max(7.0),
                                    [142, 146, 155, 255],
                                    true,
                                    None,
                                );
                            }
                        } else if chart.data.len() >= 2 {
                            let line_col = [226, 228, 233, (255.0 * ev.opacity) as u8];
                            for i in 0..(chart.data.len() - 1) {
                                let xa = x0 + pad + (i as f64 / (chart.data.len() - 1) as f64) * plot_w;
                                let ya = base_y - (chart.data[i].value / max_val.max(0.001)) * plot_h * prog;
                                let xb = x0 + pad + ((i + 1) as f64 / (chart.data.len() - 1) as f64) * plot_w;
                                let yb = base_y - (chart.data[i + 1].value / max_val.max(0.001)) * plot_h * prog;
                                draw_line_thick(&mut buf, frame.width, frame.height, xa, ya, xb, yb, 2.0, line_col);
                            }
                        }
                    }
                    if let Some(txt) = &ev.layer.text {
                        let font_px = (txt.font_size * 0.56 * ev.scale[0] * scale).max(8.0);
                        let col = parse_hex_rgba(&txt.color, ev.opacity);
                        draw_bitmap_text(
                            &mut buf,
                            frame.width,
                            frame.height,
                            &txt.content,
                            sx,
                            sy,
                            font_px,
                            col,
                            txt.align.as_deref().unwrap_or("center") == "center",
                            Some([0, 0, 0, (180.0 * ev.opacity) as u8]),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(cap) = frame.active_caption.as_ref() {
        let cy = (frame.height as f64) * cap.position_y;
        let font_px = ((cap.font_size * (frame.width as f64)) / 1280.0 * 0.68).max(11.0);
        let col = parse_hex_rgba(&cap.color, 1.0);
        draw_bitmap_text(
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
        );
    }

    buf
}
