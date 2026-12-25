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
        return [r, g, b, ((a as f64) * alpha_mul).round().clamp(0.0, 255.0) as u8];
    }
    [18, 18, 20, (255.0 * alpha_mul).round() as u8]
}

fn blend_pixel(buf: &mut [u8], width: u32, height: u32, x: i32, y: i32, rgba: [u8; 4]) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let idx = ((y as u32 * width + x as u32) * 4) as usize;
    let a = (rgba[3] as f32) / 255.0;
    let inv = 1.0 - a;
    buf[idx] = ((rgba[0] as f32) * a + (buf[idx] as f32) * inv) as u8;
    buf[idx + 1] = ((rgba[1] as f32) * a + (buf[idx + 1] as f32) * inv) as u8;
    buf[idx + 2] = ((rgba[2] as f32) * a + (buf[idx + 2] as f32) * inv) as u8;
    buf[idx + 3] = 255;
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

fn draw_filled_rect(
    buf: &mut [u8],
    width: u32,
    height: u32,
    cx: f64,
    cy: f64,
    rw: f64,
    rh: f64,
    fill: [u8; 4],
    border: Option<[u8; 4]>,
) {
    let x0 = (cx - rw * 0.5).round() as i32;
    let x1 = (cx + rw * 0.5).round() as i32;
    let y0 = (cy - rh * 0.5).round() as i32;
    let y1 = (cy + rh * 0.5).round() as i32;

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

fn draw_line(
    buf: &mut [u8],
    width: u32,
    height: u32,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    color: [u8; 4],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        let x = (x0 + dx * t).round() as i32;
        let y = (y0 + dy * t).round() as i32;
        blend_pixel(buf, width, height, x, y, color);
    }
}

fn rasterize_3d_layer(buf: &mut [u8], frame: &EvaluatedFrameState, ev: &EvaluatedLayerState) {
    let r = ev.layer.radius.unwrap_or(120.0) * ev.scale[0];
    let rx = ev.rotation[0].to_radians();
    let ry = ev.rotation[1].to_radians();

    let raw_verts: [Vec3; 6] = [
        [0.0, r, 0.0],
        [r, 0.0, 0.0],
        [0.0, 0.0, r],
        [-r, 0.0, 0.0],
        [0.0, 0.0, -r],
        [0.0, -r, 0.0],
    ];
    let edges: [(usize, usize); 12] = [
        (0, 1), (0, 2), (0, 3), (0, 4),
        (5, 1), (5, 2), (5, 3), (5, 4),
        (1, 2), (2, 3), (3, 4), (4, 1),
    ];

    let mut projected = Vec::with_capacity(raw_verts.len());
    for v in raw_verts {
        let y1 = v[1] * rx.cos() - v[2] * rx.sin();
        let z1 = v[1] * rx.sin() + v[2] * rx.cos();
        let x2 = v[0] * ry.cos() + z1 * ry.sin();
        let z2 = -v[0] * ry.sin() + z1 * ry.cos();
        let world = [
            ev.position[0] + x2,
            ev.position[1] + y1,
            ev.position[2] + z2,
        ];
        projected.push(project_point(
            world,
            frame.camera_pos,
            frame.camera_target,
            frame.camera_fov,
            frame.width,
            frame.height,
        ));
    }

    let color_hex = ev
        .layer
        .material
        .as_ref()
        .map(|m| m.color.as_str())
        .unwrap_or("#E2E4E9");
    let col = parse_hex_rgba(color_hex, ev.opacity);
    for (a, b) in edges {
        if let (Some(pa), Some(pb)) = (projected[a], projected[b]) {
            draw_line(buf, frame.width, frame.height, pa.0, pa.1, pb.0, pb.1, col);
        }
    }
}

/// Deterministic Tier-3 CPU RGBA software rasterizer for headless servers and Android Termux ARM64.
pub fn render_frame_rgba_software(frame: &EvaluatedFrameState) -> Vec<u8> {
    let pixel_count = (frame.width as usize) * (frame.height as usize);
    let mut buf = vec![0u8; pixel_count * 4];
    let bg = parse_hex_rgba(&frame.background_color, 1.0);
    for chunk in buf.chunks_exact_mut(4) {
        chunk.copy_from_slice(&bg);
    }

    for ev in &frame.layers {
        match ev.kind.as_str() {
            "3d" => rasterize_3d_layer(&mut buf, frame, ev),
            "2.5d" => {
                if let Some((sx, sy, z)) = project_point(
                    ev.position,
                    frame.camera_pos,
                    frame.camera_target,
                    frame.camera_fov,
                    frame.width,
                    frame.height,
                ) {
                    let scale = (frame.height as f64 * 1.15) / z.max(120.0);
                    let w = ev.layer.width.unwrap_or(400.0) * ev.scale[0] * scale;
                    let h = ev.layer.height.unwrap_or(220.0) * ev.scale[1] * scale;
                    draw_filled_rect(
                        &mut buf,
                        frame.width,
                        frame.height,
                        sx,
                        sy,
                        w,
                        h,
                        [24, 27, 32, (205.0 * ev.opacity) as u8],
                        Some([245, 245, 240, (42.0 * ev.opacity) as u8]),
                    );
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
                            draw_line(
                                &mut buf,
                                frame.width,
                                frame.height,
                                sx + a0.cos() * rad,
                                sy + a0.sin() * rad,
                                sx + a1.cos() * rad,
                                sy + a1.sin() * rad,
                                col,
                            );
                        }
                    } else if let Some(txt) = &ev.layer.text {
                        let bar_w = (txt.content.len() as f64) * txt.font_size * 0.45 * scale;
                        let bar_h = txt.font_size * 0.7 * scale;
                        let col = parse_hex_rgba(&txt.color, ev.opacity * 0.85);
                        draw_filled_rect(&mut buf, frame.width, frame.height, sx, sy, bar_w, bar_h, col, None);
                    }
                }
            }
            _ => {}
        }
    }

    buf
}
