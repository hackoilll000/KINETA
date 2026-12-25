use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};

#[derive(Debug, Clone)]
pub struct AudioMuxTrack {
    pub id: String,
    pub path: PathBuf,
    pub start_sec: f64,
    pub volume: f64,
    pub fade_in_sec: Option<f64>,
    pub fade_out_sec: Option<f64>,
    pub trim_start_sec: Option<f64>,
    pub trim_end_sec: Option<f64>,
    pub duck_under_track_id: Option<String>,
    pub duck_db: Option<f64>,
    pub reverb: Option<f64>,
}

pub struct FfmpegPipe {
    child: Child,
    stdin: ChildStdin,
}

fn build_track_filter_ops(track: &AudioMuxTrack, project_duration_sec: f64) -> String {
    let mut ops: Vec<String> = Vec::new();

    let trim_start = track.trim_start_sec.map(|v| v.max(0.0));
    let trim_end = track.trim_end_sec.map(|v| v.max(0.0));
    if trim_start.is_some() || trim_end.is_some() {
        let mut trim_parts = Vec::new();
        if let Some(ts) = trim_start {
            trim_parts.push(format!("start={:.3}", ts));
        }
        if let Some(te) = trim_end {
            let safe_te = te.max(trim_start.unwrap_or(0.0) + 0.01);
            trim_parts.push(format!("end={:.3}", safe_te));
        }
        ops.push(format!("atrim={}", trim_parts.join(":")));
        ops.push("asetpts=PTS-STARTPTS".to_string());
    }

    if let Some(fade_in) = track.fade_in_sec {
        if fade_in > 0.005 {
            ops.push(format!("afade=t=in:st=0:d={:.3}", fade_in.max(0.01)));
        }
    }

    if let Some(fade_out) = track.fade_out_sec {
        if fade_out > 0.005 {
            let d = fade_out.max(0.01);
            let clip_len = match (trim_start, trim_end) {
                (Some(s), Some(e)) => (e - s).max(d),
                (None, Some(e)) => e.max(d),
                _ => (project_duration_sec - track.start_sec.max(0.0)).max(d),
            };
            let st = (clip_len - d).max(0.0);
            ops.push(format!("afade=t=out:st={:.3}:d={:.3}", st, d));
        }
    }

    if let Some(rev) = track.reverb {
        if rev > 0.01 {
            let decay = (rev.clamp(0.0, 1.0) * 0.65).clamp(0.05, 0.70);
            ops.push(format!("aecho=0.80:0.88:60:{:.3}", decay));
        }
    }

    let delay_ms = (track.start_sec.max(0.0) * 1000.0).round() as u64;
    if delay_ms > 0 {
        ops.push(format!("adelay={}|{}", delay_ms, delay_ms));
    }

    let vol = track.volume.clamp(0.0, 2.0);
    ops.push(format!("volume={:.3}", vol));
    ops.push("aformat=sample_rates=48000:sample_fmts=fltp:channel_layouts=stereo".to_string());

    ops.join(",")
}

impl FfmpegPipe {
    pub async fn spawn(
        width: u32,
        height: u32,
        fps: f64,
        project_duration_sec: f64,
        output_path: &Path,
        preset: &str,
        audio_tracks: &[AudioMuxTrack],
    ) -> Result<Self> {
        let size_arg = format!("{}x{}", width, height);
        let fps_arg = format!("{:.3}", fps);

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "-",
        ]);

        for track in audio_tracks {
            cmd.arg("-i").arg(&track.path);
        }

        cmd.args([
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]);

        if !audio_tracks.is_empty() {
            let mut id_to_idx: HashMap<&str, usize> = HashMap::new();
            for (idx, trk) in audio_tracks.iter().enumerate() {
                id_to_idx.insert(trk.id.as_str(), idx);
            }

            let mut sc_consumers: Vec<Vec<usize>> = vec![Vec::new(); audio_tracks.len()];
            for (idx, trk) in audio_tracks.iter().enumerate() {
                if let Some(target_id) = trk.duck_under_track_id.as_deref() {
                    if let Some(&sc_idx) = id_to_idx.get(target_id) {
                        if sc_idx != idx {
                            sc_consumers[sc_idx].push(idx);
                        }
                    }
                }
            }

            let mut filter_parts: Vec<String> = Vec::new();
            let mut main_labels: Vec<String> = vec![String::new(); audio_tracks.len()];
            let mut sc_labels_for_ducker: HashMap<usize, String> = HashMap::new();

            for (idx, trk) in audio_tracks.iter().enumerate() {
                let input_idx = idx + 1;
                let ops = build_track_filter_ops(trk, project_duration_sec);
                let consumers = &sc_consumers[idx];
                if consumers.is_empty() {
                    let lbl = format!("a{}_main", idx);
                    filter_parts.push(format!("[{}:a]{}[{}]", input_idx, ops, lbl));
                    main_labels[idx] = lbl;
                } else {
                    let split_count = 1 + consumers.len();
                    let main_lbl = format!("a{}_main", idx);
                    let mut out_pads = format!("[{}]", main_lbl);
                    for (c_k, &ducker_idx) in consumers.iter().enumerate() {
                        let sc_lbl = format!("a{}_sc{}", idx, c_k);
                        out_pads.push_str(&format!("[{}]", sc_lbl));
                        sc_labels_for_ducker.insert(ducker_idx, sc_lbl);
                    }
                    filter_parts.push(format!(
                        "[{}:a]{},asplit={}{}",
                        input_idx, ops, split_count, out_pads
                    ));
                    main_labels[idx] = main_lbl;
                }
            }

            let mut final_labels: Vec<String> = Vec::with_capacity(audio_tracks.len());
            for (idx, trk) in audio_tracks.iter().enumerate() {
                if let Some(sc_lbl) = sc_labels_for_ducker.get(&idx) {
                    let duck_mag = trk.duck_db.unwrap_or(-12.0).abs().clamp(1.0, 36.0);
                    let ratio = (1.0 + duck_mag / 3.0).clamp(2.0, 16.0);
                    let final_lbl = format!("a{}_duck", idx);
                    filter_parts.push(format!(
                        "[{}][{}]sidechaincompress=threshold=0.04:ratio={:.2}:attack=20:release=250[{}]",
                        main_labels[idx], sc_lbl, ratio, final_lbl
                    ));
                    final_labels.push(format!("[{}]", final_lbl));
                } else {
                    final_labels.push(format!("[{}]", main_labels[idx]));
                }
            }

            if final_labels.len() == 1 {
                filter_parts.push(format!(
                    "{}loudnorm=I=-15:TP=-1.5:LRA=9[aout]",
                    final_labels[0]
                ));
            } else {
                filter_parts.push(format!(
                    "{}amix=inputs={}:duration=longest:dropout_transition=0,loudnorm=I=-15:TP=-1.5:LRA=9[aout]",
                    final_labels.join(""),
                    final_labels.len()
                ));
            }

            let filter_complex = filter_parts.join(";");
            cmd.args([
                "-filter_complex",
                &filter_complex,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "192k",
                "-shortest",
            ]);
        }

        cmd.arg(output_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());

        let mut child = cmd
            .spawn()
            .context("Failed to spawn ffmpeg. Ensure ffmpeg is installed and on PATH.")?;
        let stdin = child
            .stdin
            .take()
            .context("Failed to acquire stdin pipe for ffmpeg.")?;

        Ok(Self { child, stdin })
    }

    pub async fn write_frame(&mut self, rgba: &[u8]) -> Result<()> {
        self.stdin
            .write_all(rgba)
            .await
            .context("Failed to stream RGBA frame buffer to ffmpeg stdin.")
    }

    pub async fn finish(mut self) -> Result<()> {
        self.stdin.flush().await?;
        drop(self.stdin);
        let status = self.child.wait().await?;
        if !status.success() {
            bail!("ffmpeg exited with non-zero status: {}", status);
        }
        Ok(())
    }
}
