mod cache;
mod ffmpeg;
mod schema;
mod software_render;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::{Command as StdCommand, ExitCode};
use std::sync::Arc;
use tokio::sync::Semaphore;

use cache::DeltaCache;
use ffmpeg::{AudioMuxTrack, FfmpegPipe};
use schema::{
    evaluate_frame, evaluate_frame_with_physics, prebake_physics_timeline, validate_project,
    KinetaProject,
};
use software_render::render_frame_rgba_software;

#[derive(Debug, Clone, ValueEnum)]
enum BackendArg {
    Auto,
    Webgpu,
    Webgl2,
    Cpu,
}

#[derive(Debug, Clone, ValueEnum)]
enum PresetArg {
    Standard,
    LowMem,
}

#[derive(Parser, Debug)]
#[command(
    name = "kineta",
    version,
    about = "Deterministic AI-native 2D/2.5D/2.7D/3D motion engine CLI"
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
    /// Deterministically render a *.kineta.json scene with Blake3 delta caching
    Render {
        input: PathBuf,
        #[arg(short, long, default_value = "output.mp4")]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, value_enum, default_value_t = PresetArg::Standard)]
        preset: PresetArg,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 512)]
        max_memory_mb: usize,
        #[arg(long, default_value = ".kineta-cache")]
        cache_dir: PathBuf,
    },
    /// Inspect or clean the .kineta-cache/ delta render cache
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },
    /// Self-diagnose OS, architecture, FFmpeg availability, and backend readiness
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
            let cache_exists = PathBuf::from(".kineta-cache").exists();
            let payload = json!({
                "ok": ffmpeg_ok,
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "ffmpegAvailable": ffmpeg_ok,
                "nodeAvailable": node_ok,
                "defaultBackend": "cpu",
                "cachePresent": cache_exists,
            });
            if json_mode {
                println!("{}", payload);
            } else {
                println!(
                    "KINETA Doctor: os={} arch={} ffmpeg={} node={} cache={}",
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    if ffmpeg_ok { "ok" } else { "missing" },
                    if node_ok { "ok" } else { "missing" },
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
            let eval = evaluate_frame(&project, frame_index);
            let hash = DeltaCache::compute_frame_hash(&eval);
            let rgba = render_frame_rgba_software(&eval);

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
                        "blake3": hash,
                        "byteLength": rgba.len(),
                    })
                );
            } else {
                println!(
                    "Frame {} ({:.3}s) | {}x{} | blake3:{}",
                    frame_index, eval.time_sec, eval.width, eval.height, hash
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

            let (project_raw, errors) = load_and_validate(&input)?;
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

            let project = Arc::new(project_raw);
            let cache = Arc::new(DeltaCache::open(&cache_dir)?);
            let total_frames = (project.canvas.duration_seconds * project.canvas.fps)
                .round()
                .max(1.0) as u32;
            let frame_bytes = (project.canvas.width as usize) * (project.canvas.height as usize) * 4;
            let max_inflight = ((max_memory_mb * 1024 * 1024) / frame_bytes.max(1)).max(1);
            let effective_workers = match preset {
                PresetArg::LowMem => 1.min(workers.max(1)),
                PresetArg::Standard => workers.max(1).min(max_inflight),
            };

            eprintln!(
                "KINETA render: {} | {} frames | backend={:?} | workers={} | mem-cap={}MB",
                project.meta.title, total_frames, backend, effective_workers, max_memory_mb
            );

            let ffmpeg_preset = match preset {
                PresetArg::LowMem => "ultrafast",
                PresetArg::Standard => "medium",
            };

            let input_dir = input.parent().unwrap_or_else(|| std::path::Path::new("."));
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
                    let rel_input = input_dir.join(&raw_path);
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
                    });
                } else {
                    eprintln!("WARN: skipping missing audio track '{}' ({})", trk.id, src);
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
            )
            .await?;

            let physics_timeline = Arc::new(prebake_physics_timeline(&project, total_frames));
            let sem = Arc::new(Semaphore::new(effective_workers));
            let mut cache_hits = 0u32;
            let mut rendered_frames = 0u32;

            let mut start = 0u32;
            while start < total_frames {
                let end = (start + effective_workers as u32).min(total_frames);
                let mut handles = Vec::new();

                for idx in start..end {
                    let proj = Arc::clone(&project);
                    let timeline = Arc::clone(&physics_timeline);
                    let c = Arc::clone(&cache);
                    let permit = Arc::clone(&sem).acquire_owned().await?;
                    handles.push(tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let eval = evaluate_frame_with_physics(
                            &proj,
                            idx,
                            timeline.get(idx as usize),
                        );
                        let hash = DeltaCache::compute_frame_hash(&eval);
                        if let Some(cached) = c.get(&hash) {
                            return Ok::<(Vec<u8>, bool), anyhow::Error>((cached, true));
                        }
                        let rgba = render_frame_rgba_software(&eval);
                        c.put(&hash, &rgba)?;
                        Ok((rgba, false))
                    }));
                }

                for h in handles {
                    let (rgba, hit) = h.await??;
                    if hit {
                        cache_hits += 1;
                    } else {
                        rendered_frames += 1;
                    }
                    pipe.write_frame(&rgba).await?;
                }
                start = end;
            }

            pipe.finish().await?;

            if json_mode {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "output": output.display().to_string(),
                        "totalFrames": total_frames,
                        "cacheHits": cache_hits,
                        "renderedFrames": rendered_frames,
                        "width": project.canvas.width,
                        "height": project.canvas.height,
                        "fps": project.canvas.fps,
                    })
                );
            } else {
                println!(
                    "DONE: {} (cache hits: {}, rendered: {})",
                    output.display(),
                    cache_hits,
                    rendered_frames
                );
            }
            return Ok(ExitCode::SUCCESS);
        }

        Commands::Cache { action } => match action {
            CacheAction::Status { cache_dir } => {
                let cache = DeltaCache::open(&cache_dir)?;
                let stats = cache.stats()?;
                if json_mode {
                    println!(
                        "{}",
                        json!({
                            "ok": true,
                            "cacheDir": cache_dir.display().to_string(),
                            "entries": stats.total_entries,
                            "totalBytes": stats.total_bytes,
                        })
                    );
                } else {
                    println!(
                        "Cache directory: {} | Entries: {} | Size: {:.2} MB",
                        cache_dir.display(),
                        stats.total_entries,
                        (stats.total_bytes as f64) / (1024.0 * 1024.0)
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
            CacheAction::Clean { cache_dir } => {
                let cache = DeltaCache::open(&cache_dir)?;
                let removed = cache.clean()?;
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
