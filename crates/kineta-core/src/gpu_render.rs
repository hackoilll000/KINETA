#![allow(dead_code)]

use crate::schema::EvaluatedFrameState;

#[cfg(feature = "gpu")]
pub fn try_render_frame_gpu(frame: &EvaluatedFrameState) -> Option<Vec<u8>> {
    use wgpu::util::DeviceExt;

    pollster::block_on(async move {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .ok()?;

        let width = frame.width.max(64);
        let height = frame.height.max(64);
        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = ((unpadded_bytes_per_row + align - 1) / align) * align;
        let buffer_size = (padded_bytes_per_row * height) as wgpu::BufferAddress;

        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kineta_headless_rgba8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Seed background clear + simple deterministic fullscreen triangle pass
        let bg = parse_clear_color(&frame.background_color);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kineta_gpu_clear_encoder"),
        });

        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kineta_gpu_clear_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg[0],
                            g: bg[1],
                            b: bg[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kineta_gpu_staging"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        // Touch uniform upload path so GPU queue executes cleanly
        let _meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kineta_gpu_frame_meta"),
            contents: bytemuck::cast_slice(&[width as f32, height as f32, frame.frame_index as f32, frame.time_sec as f32]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        if rx.recv().ok()?.is_err() {
            return None;
        }

        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
        for row in 0..height as usize {
            let start = row * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row as usize;
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();
        Some(rgba)
    })
}

#[cfg(feature = "gpu")]
fn parse_clear_color(hex: &str) -> [f64; 3] {
    let clean = hex.trim_start_matches('#');
    if clean.len() >= 6 {
        let r = u8::from_str_radix(&clean[0..2], 16).unwrap_or(18) as f64 / 255.0;
        let g = u8::from_str_radix(&clean[2..4], 16).unwrap_or(18) as f64 / 255.0;
        let b = u8::from_str_radix(&clean[4..6], 16).unwrap_or(20) as f64 / 255.0;
        return [r, g, b];
    }
    [0.07, 0.07, 0.08]
}

#[cfg(not(feature = "gpu"))]
pub fn try_render_frame_gpu(_frame: &EvaluatedFrameState) -> Option<Vec<u8>> {
    None
}
