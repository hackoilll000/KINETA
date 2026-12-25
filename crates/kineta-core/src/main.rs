mod cache;
mod ffmpeg;
mod frame_cache;
mod gpu_render;
mod schema;
mod software_render;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::{Command as StdCommand, ExitCode};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use cache::DeltaCache;
use ffmpeg::{probe_hardware_encoder, AudioMuxTrack, FfmpegPipe};
use frame_cache::FrameCache;
use schema::{
    evaluate_frame, evaluate_frame_with_physics, prebake_physics_timeline, validate_project,
    KinetaProject,
};
use software_render::{
    render_project_frame_rgba, render_project_frame_rgba_with_context, RenderContext, RenderPass,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Auto,
    Webgpu,
    Webgl2,
    Cpu,
    Rust,
    Js,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PresetArg {
    Standard,
    LowMem,
}

#[derive(Parser, Debug)]
#[command(
    name = "kineta",
    version,
    about = "Deterministic AI-native 2D/2.5D/2.7D/3D/characterRig/video motion engine CLI"
)]
struct Cli {
    /// Emit strict machine-readable JSON on stdout (logs stay on stderr)
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Validate a *.kineta.json scene file and emit path-aware diagnostics
    Validate { input: PathBuf },
    /// Render a single frame to disk or emit hash metadata
    Frame {
        input: PathBuf,
        #[arg(long, default_value_t = 0)]
        frame_index: u32,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Deterministically render a *.kineta.json scene with SHA-256 frame cache & multi-core workers
    Render {
        input: PathBuf,
        #[arg(short, long, default_value = "output.mp4")]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, value_enum, default_value_t = PresetArg::Standard)]
        preset: PresetArg,
        /// Number of frame-worker threads (0 = auto-detect CPU cores)
        #[arg(long, default_value_t = 0)]
        workers: usize,
        #[arg(long, default_value_t = 512)]
        max_memory_mb: usize,
        #[arg(long, default_value = ".kineta-cache")]
        cache_dir: PathBuf,
        /// Proxy resolution scale factor (0.1 .. 1.0)
        #[arg(long, default_value_t = 1.0)]
        proxy: f64,
        /// Optional FPS override for draft/proxy renders
        #[arg(long)]
        fps_override: Option<f64>,
        /// Bypass frame cache reads/writes
        #[arg(long, default_value_t = false)]
        no_cache: bool,
    },
    /// Inspect or clean the .kineta-cache/ render cache
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },
    /// Self-diagnose OS, architecture, FFmpeg hardware encoders, and backend readiness
    Doctor,
    /// Launch the built-in KINETA Model Context Protocol (MCP) server
    Mcp {
        #[arg(long, default_value_t = false)]
        http: bool,
        #[arg(long, default_value_t = 4177)]
        port: u16,
    },
}

#[derive(Subcommand, Debug)]
enum CacheAction {
    Status {
        #[arg(long, default_value = ".kineta-cache")]
        cache_dir: PathBuf,
    },
    Clean {
        #[arg(long, default_value = ".kineta-cache")]
        cache_dir: PathBuf,
    },
}

fn check_ffmpeg_available() -> bool {
    StdCommand::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn load_and_validate(input: &PathBuf) -> Result<(KinetaProject, Vec<String>)> {
    let raw = fs::read_to_string(input)
        .with_context(|| format!("Unable to read {}", input.display()))?;
    let project: KinetaProject = serde_json::from_str(&raw)
        .with_context(|| format!("Invalid JSON syntax in {}", input.display()))?;
    let errors = validate_project(&project);
    Ok((project, errors))
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let json_mode = cli.json;

    match run(cli).await {
        Ok(code) => code,
        Err(err) => {
            if json_mode {
                println!(
                    "{}",
                    json!({
                        "ok": false,
                        "exitCode": 4,
                        "error": err.to_string(),
                    })
                );
            } else {
                eprintln!("ERROR: {:#}", err);
            }
            ExitCode::from(4)
        }
    }
}

fn resolve_mcp_entrypoint() -> Result<PathBuf> {
    let candidates_in_root = |root: &std::path::Path| -> [PathBuf; 2] {
        [
            root.join("packages/kineta-mcp/dist/index.js"),
            root.join("packages/kineta-mcp/src/index.ts"),
        ]
    };

    if let Some(home) = std::env::var_os("KINETA_HOME") {
        let home_path = PathBuf::from(home);
        for direct in [
            home_path.join("dist/index.js"),
            home_path.join("packages/kineta-mcp/dist/index.js"),
            home_path.join("packages/kineta-mcp/src/index.ts"),
        ] {
            if direct.is_file() {
                return Ok(direct);
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for dir in cwd.ancestors() {
            for candidate in candidates_in_root(dir) {
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors() {
            for candidate in candidates_in_root(dir) {
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    anyhow::bail!(
        "Unable to locate kineta-mcp entrypoint. Set KINETA_HOME to the KINETA repository root or run from inside the workspace."
    )
}

async fn run(cli: Cli) -> Result<ExitCode> {
    let json_mode = cli.json;

    match cli.command {
        Commands::Doctor => {
            let ffmpeg_ok = check_ffmpeg_available();
            let node_ok = StdCommand::new("node")
                .arg("--version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let (hw_encoder, hw_available) = if ffmpeg_ok {
                probe_hardware_encoder()
            } else {
                ("none", false)
            };
            let cache_exists = PathBuf::from(".kineta-cache").exists();
            let cpu_cores = num_cpus::get().max(1);
            let payload = json!({
                "ok": ffmpeg_ok,
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "cpuCores": cpu_cores,
                "ffmpegAvailable": ffmpeg_ok,
                "videoEncoder": hw_encoder,
                "hardwareEncoderAvailable": hw_available,
                "nodeAvailable": node_ok,
                "defaultBackend": "cpu",
                "gpuFeatureEnabled": cfg!(feature = "gpu"),
                "cachePresent": cache_exists,
            });
            if json_mode {
                println!("{}", payload);
            } else {
                println!(
                    "KINETA Doctor: os={} arch={} cores={} ffmpeg={} encoder={} (hw={}) node={} gpuFeature={} cache={}",
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    cpu_cores,
                    if ffmpeg_ok { "ok" } else { "missing" },
                    hw_encoder,
                    hw_available,
                    if node_ok { "ok" } else { "missing" },
                    cfg!(feature = "gpu"),
                    if cache_exists { "present" } else { "empty" }
                );
            }
            return Ok(if ffmpeg_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(3)
            });
        }

        Commands::Mcp { http, port } => {
            let entrypoint = resolve_mcp_entrypoint()?;
            let is_js = entrypoint
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("js") || ext.eq_ignore_ascii_case("mjs"))
                .unwrap_or(false);

            let mut cmd = if is_js {
                StdCommand::new("node")
            } else {
                let mut tsx_cmd = StdCommand::new(if cfg!(windows) { "npx.cmd" } else { "npx" });
                tsx_cmd.arg("tsx");
                tsx_cmd
            };

            cmd.arg(&entrypoint).arg("--kineta-mcp");
            if http {
                cmd.arg("--http").arg("--port").arg(port.to_string());
            }

            let status = cmd.status().with_context(|| {
                format!(
                    "Failed to launch kineta-mcp from {}",
                    entrypoint.display()
                )
            })?;
            return Ok(if status.success() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(4)
            });
        }

        Commands::Validate { input } => {
            let (project, errors) = load_and_validate(&input)?;
            if errors.is_empty() {
                if json_mode {
                    println!(
                        "{}",
                        json!({
                            "ok": true,
                            "title": project.meta.title,
                            "width": project.canvas.width,
                            "height": project.canvas.height,
                            "fps": project.canvas.fps,
                            "durationSeconds": project.canvas.duration_seconds,
                            "errors": []
                        })
                    );
                } else {
                    println!(
                        "VALID: {} ({}x{} @ {} fps, {}s)",
                        project.meta.title,
                        project.canvas.width,
                        project.canvas.height,
                        project.canvas.fps,
                        project.canvas.duration_seconds
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }

            if json_mode {
                println!(
                    "{}",
                    json!({
                        "ok": false,
                        "exitCode": 2,
                        "errors": errors,
                    })
                );
            } else {
                for err in &errors {
                    eprintln!("ERROR {}", err);
                }
            }
            return Ok(ExitCode::from(2));
        }

        Commands::Frame {
            input,
            frame_index,
            output,
        } => {
            let (project, errors) = load_and_validate(&input)?;
            if !errors.is_empty() {
                if json_mode {
                    println!("{}", json!({ "ok": false, "exitCode": 2, "errors": errors }));
                }
                return Ok(ExitCode::from(2));
            }
            let timeline = prebake_physics_timeline(&project, frame_index + 1);
            let phys = timeline.get(frame_index as usize);
            let eval = evaluate_frame_with_physics(&project, frame_index, phys);
            let blake3_hash = DeltaCache::compute_frame_hash(&eval);
            let sha256_hash = FrameCache::compute_frame_hash(&eval, "beauty", 1.0);
            let rgba = render_project_frame_rgba(
                &project,
                frame_index,
                phys,
                RenderPass::Beauty,
                input.parent(),
            );

            if let Some(out_path) = output {
                fs::write(&out_path, &rgba)
                    .with_context(|| format!("Failed to write {}", out_path.display()))?;
            }

            if json_mode {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "frameIndex": frame_index,
                        "timeSec": eval.time_sec,
                        "width": eval.width,
                        "height": eval.height,
                        "blake3": blake3_hash,
                        "sha256": sha256_hash,
                        "byteLength": rgba.len(),
                    })
                );
            } else {
                println!(
                    "Frame {} ({:.3}s) | {}x{} | sha256:{} | blake3:{}",
                    frame_index, eval.time_sec, eval.width, eval.height, sha256_hash, blake3_hash
                );
            }
            return Ok(ExitCode::SUCCESS);
        }

        Commands::Render {
            input,
            output,
            backend,
            preset,
            workers,
            max_memory_mb,
            cache_dir,
            proxy,
            fps_override,
            no_cache,
        } => {
            if !check_ffmpeg_available() {
                if json_mode {
                    println!(
                        "{}",
                        json!({
                            "ok": false,
                            "exitCode": 3,
                            "error": "ffmpeg binary not found on PATH."
                        })
                    );
                } else {
                    eprintln!("ERROR: ffmpeg binary not found on PATH.");
                }
                return Ok(ExitCode::from(3));
            }

            let (mut project_raw, errors) = load_and_validate(&input)?;
            if !errors.is_empty() {
                if json_mode {
                    println!("{}", json!({ "ok": false, "exitCode": 2, "errors": errors }));
                } else {
                    for err in &errors {
                        eprintln!("ERROR {}", err);
                    }
                }
                return Ok(ExitCode::from(2));
            }

            let proxy_scale = proxy.clamp(0.1, 1.0);
            if (proxy_scale - 1.0).abs() > 1e-4 {
                let sw = (((project_raw.canvas.width as f64) * proxy_scale) / 2.0).round() as u32 * 2;
                let sh = (((project_raw.canvas.height as f64) * proxy_scale) / 2.0).round() as u32 * 2;
                project_raw.canvas.width = sw.clamp(64, 3840);
                project_raw.canvas.height = sh.clamp(64, 3840);
            }
            if let Some(fps_ov) = fps_override {
                if fps_ov >= 1.0 && fps_ov.is_finite() {
                    project_raw.canvas.fps = fps_ov.clamp(1.0, 120.0);
                }
            }

            let project = Arc::new(project_raw);
            let frame_cache = Arc::new(FrameCache::open(&cache_dir)?);
            let project_hash = Arc::new(FrameCache::compute_project_hash(&project));
            let total_frames = (project.canvas.duration_seconds * project.canvas.fps)
                .round()
                .max(1.0) as u32;
            let frame_bytes = (project.canvas.width as usize) * (project.canvas.height as usize) * 4;
            let max_inflight = ((max_memory_mb * 1024 * 1024) / frame_bytes.max(1)).max(1);
            let requested_workers = if workers == 0 {
                num_cpus::get().max(1)
            } else {
                workers
            };
            let effective_workers = match preset {
                PresetArg::LowMem => 1,
                PresetArg::Standard => requested_workers.max(1).min(max_inflight),
            };
            let (encoder_name, hw_encoder) = probe_hardware_encoder();

            eprintln!(
                "KINETA render: {} | {}x{} @ {:.2}fps | {} frames | backend={:?} | encoder={} (hw={}) | workers={} | proxy={:.2} | mem-cap={}MB",
                project.meta.title,
                project.canvas.width,
                project.canvas.height,
                project.canvas.fps,
                total_frames,
                backend,
                encoder_name,
                hw_encoder,
                effective_workers,
                proxy_scale,
                max_memory_mb
            );

            let ffmpeg_preset = match preset {
                PresetArg::LowMem => "ultrafast",
                PresetArg::Standard => "medium",
            };

            let input_dir_buf = input
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("."));
            let mut mux_tracks: Vec<AudioMuxTrack> = Vec::new();
            let track_iter = project
                .audio_tracks
                .iter()
                .flatten()
                .chain(project.audio.iter().flatten());
            for trk in track_iter {
                let Some(src) = trk.src.as_deref() else {
                    continue;
                };
                let raw_path = PathBuf::from(src);
                let resolved = if raw_path.is_absolute() && raw_path.is_file() {
                    Some(raw_path)
                } else {
                    let rel_input = input_dir_buf.join(&raw_path);
                    if rel_input.is_file() {
                        Some(rel_input)
                    } else if raw_path.is_file() {
                        Some(raw_path)
                    } else {
                        None
                    }
                };
                if let Some(path) = resolved {
                    mux_tracks.push(AudioMuxTrack {
                        id: trk.id.clone(),
                        path,
                        start_sec: trk.start_sec.max(0.0),
                        volume: trk.volume.unwrap_or(1.0),
                        fade_in_sec: trk.fade_in_sec,
                        fade_out_sec: trk.fade_out_sec,
                        trim_start_sec: trk.trim_start_sec,
                        trim_end_sec: trk.trim_end_sec,
                        duck_under_track_id: trk.duck_under_track_id.clone(),
                        duck_db: trk.duck_db,
                        reverb: trk.reverb,
                        master_preset: trk.master_preset.clone(),
                    });
                } else {
                    eprintln!("WARN: skipping missing audio track '{}' ({})", trk.id, src);
                }
            }

            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }

            let mut pipe = FfmpegPipe::spawn(
                project.canvas.width,
                project.canvas.height,
                project.canvas.fps,
                project.canvas.duration_seconds,
                &output,
                ffmpeg_preset,
                &mux_tracks,
                project.audio_master_preset.as_deref(),
            )
            .await?;

            let physics_timeline = Arc::new(prebake_physics_timeline(&project, total_frames));
            let base_dir_arc = Arc::new(input_dir_buf);

            // Bounded producer-consumer ring buffer feeding ordered frames 0..N-1 to FFmpeg stdin
            let ring_capacity = (effective_workers * 2).clamp(2, 16);
            let (tx, mut rx) =
                tokio::sync::mpsc::channel::<Result<(u32, Vec<u8>, bool)>>(ring_capacity);
            let next_frame_idx = Arc::new(AtomicU32::new(0));

            let producer_project = Arc::clone(&project);
            let producer_timeline = Arc::clone(&physics_timeline);
            let producer_cache = Arc::clone(&frame_cache);
            let producer_proj_hash = Arc::clone(&project_hash);
            let producer_base_dir = Arc::clone(&base_dir_arc);

            let producer_handle = tokio::task::spawn_blocking(move || {
                std::thread::scope(|scope| {
                    for _ in 0..effective_workers {
                        let tx_w = tx.clone();
                        let proj = Arc::clone(&producer_project);
                        let timeline = Arc::clone(&producer_timeline);
                        let cache = Arc::clone(&producer_cache);
                        let proj_hash = Arc::clone(&producer_proj_hash);
                        let base_dir = Arc::clone(&producer_base_dir);
                        let cursor = Arc::clone(&next_frame_idx);

                        scope.spawn(move || {
                            let mut ctx =
                                RenderContext::new(proj.canvas.width, proj.canvas.height);
                            let expected_len =
                                (proj.canvas.width as usize) * (proj.canvas.height as usize) * 4;
                            loop {
                                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                                if idx >= total_frames {
                                    break;
                                }
                                let phys = timeline.get(idx as usize);
                                let eval = evaluate_frame_with_physics(&proj, idx, phys);
                                let fhash = FrameCache::compute_frame_hash(
                                    &eval,
                                    "beauty",
                                    proxy_scale,
                                );

                                if !no_cache {
                                    if let Some(cached) = cache.get(&proj_hash, &fhash, expected_len)
                                    {
                                        if tx_w.blocking_send(Ok((idx, cached, true))).is_err() {
                                            break;
                                        }
                                        continue;
                                    }
                                }

                                let gpu_rgba = if matches!(backend, BackendArg::Webgpu) {
                                    gpu_render::try_render_frame_gpu(&eval)
                                } else {
                                    None
                                };
                                let rgba = gpu_rgba.unwrap_or_else(|| {
                                    render_project_frame_rgba_with_context(
                                        &mut ctx,
                                        &proj,
                                        idx,
                                        phys,
                                        RenderPass::Beauty,
                                        Some(base_dir.as_path()),
                                    )
                                });

                                if !no_cache {
                                    if let Err(err) = cache.put(&proj_hash, &fhash, &rgba) {
                                        let _ = tx_w.blocking_send(Err(err));
                                        break;
                                    }
                                }
                                if tx_w.blocking_send(Ok((idx, rgba, false))).is_err() {
                                    break;
                                }
                            }
                        });
                    }
                    drop(tx);
                });
            });

            let mut reorder_buf: BTreeMap<u32, (Vec<u8>, bool)> = BTreeMap::new();
            let mut next_write_idx = 0u32;
            let mut cache_hits = 0u32;
            let mut rendered_frames = 0u32;

            while let Some(msg) = rx.recv().await {
                let (idx, rgba, hit) = msg?;
                reorder_buf.insert(idx, (rgba, hit));
                while let Some((ordered_rgba, ordered_hit)) = reorder_buf.remove(&next_write_idx) {
                    if ordered_hit {
                        cache_hits += 1;
                    } else {
                        rendered_frames += 1;
                    }
                    pipe.write_frame(&ordered_rgba).await?;
                    next_write_idx += 1;
                }
            }

            producer_handle.await.context("Worker pool thread panicked")?;
            if next_write_idx != total_frames {
                bail!(
                    "Incomplete frame stream: wrote {} of {} frames",
                    next_write_idx,
                    total_frames
                );
            }

            pipe.finish().await?;

            if json_mode {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "engineUsed": "rust-parallel",
                        "videoEncoder": encoder_name,
                        "isHardwareEncoder": hw_encoder,
                        "workersUsed": effective_workers,
                        "output": output.display().to_string(),
                        "totalFrames": total_frames,
                        "cacheHits": cache_hits,
                        "renderedFrames": rendered_frames,
                        "width": project.canvas.width,
                        "height": project.canvas.height,
                        "fps": project.canvas.fps,
                        "proxyScale": proxy_scale,
                    })
                );
            } else {
                println!(
                    "DONE: {} (encoder: {}, hw: {}, workers: {}, cache hits: {}, rendered: {})",
                    output.display(),
                    encoder_name,
                    hw_encoder,
                    effective_workers,
                    cache_hits,
                    rendered_frames
                );
            }
            return Ok(ExitCode::SUCCESS);
        }

        Commands::Cache { action } => match action {
            CacheAction::Status { cache_dir } => {
                let fc = FrameCache::open(&cache_dir)?;
                let fc_stats = fc.stats()?;
                let dc = DeltaCache::open(&cache_dir)?;
                let dc_stats = dc.stats()?;
                let total_entries = fc_stats.total_entries;
                let total_bytes = fc_stats.total_bytes.max(dc_stats.total_bytes);
                if json_mode {
                    println!(
                        "{}",
                        json!({
                            "ok": true,
                            "cacheDir": cache_dir.display().to_string(),
                            "entries": total_entries,
                            "totalBytes": total_bytes,
                        })
                    );
                } else {
                    println!(
                        "Cache directory: {} | Entries: {} | Size: {:.2} MB",
                        cache_dir.display(),
                        total_entries,
                        (total_bytes as f64) / (1024.0 * 1024.0)
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
            CacheAction::Clean { cache_dir } => {
                let dc = DeltaCache::open(&cache_dir)?;
                let mut removed = dc.clean()?;
                let fc = FrameCache::open(&cache_dir)?;
                let stats_before = fc.stats()?;
                if cache_dir.exists() {
                    let _ = fs::remove_dir_all(&cache_dir);
                    fs::create_dir_all(&cache_dir)?;
                }
                removed = removed.max(stats_before.total_entries);
                if json_mode {
                    println!(
                        "{}",
                        json!({
                            "ok": true,
                            "cacheDir": cache_dir.display().to_string(),
                            "removed": removed,
                        })
                    );
                } else {
                    println!(
                        "Removed {} cached frame(s) from {}",
                        removed,
                        cache_dir.display()
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_project() -> KinetaProject {
        let json_str = r#"{
            "version": "1.0",
            "meta": { "title": "Unit Test Scene", "author": "AYUSH MONDAL", "seed": 42 },
            "canvas": { "width": 160, "height": 90, "fps": 24, "durationSeconds": 1.0, "backgroundColor": "#121214" },
            "camera": { "position": [0, 0, 420], "target": [0, 0, 0], "fov": 45, "near": 10, "far": 4000 },
            "lights": [{ "id": "key", "type": "directional", "color": "#FFFFFF", "intensity": 1.1, "position": [200, 300, 400] }],
            "scenes": [{
                "id": "s1",
                "name": "Main",
                "startSec": 0,
                "endSec": 1.0,
                "layers": [{
                    "id": "cube",
                    "name": "Cube",
                    "kind": "3d",
                    "meshType": "cube",
                    "radius": 60,
                    "startSec": 0,
                    "endSec": 1.0,
                    "transform": { "position": [0, 0, 0], "rotation": [15, 25, 0], "scale": [1, 1, 1] },
                    "material": { "color": "#F59E0B", "metalness": 0.4, "roughness": 0.3 }
                }]
            }]
        }"#;
        serde_json::from_str(json_str).expect("valid sample project")
    }

    #[test]
    fn deterministic_software_render_with_context() {
        let proj = sample_project();
        assert!(validate_project(&proj).is_empty());
        let mut ctx = RenderContext::new(proj.canvas.width, proj.canvas.height);
        let a = render_project_frame_rgba_with_context(&mut ctx, &proj, 5, None, RenderPass::Beauty, None);
        let b = render_project_frame_rgba(&proj, 5, None, RenderPass::Beauty, None);
        assert_eq!(a.len(), 160 * 90 * 4);
        assert_eq!(a, b);
    }

    #[test]
    fn frame_cache_key_changes_with_layer_transform() {
        let mut proj = sample_project();
        let ev1 = evaluate_frame(&proj, 0);
        let h1 = FrameCache::compute_frame_hash(&ev1, "beauty", 1.0);
        proj.scenes[0].layers[0].transform.position[0] += 25.0;
        let ev2 = evaluate_frame(&proj, 0);
        let h2 = FrameCache::compute_frame_hash(&ev2, "beauty", 1.0);
        assert_ne!(h1, h2);
    }
}
