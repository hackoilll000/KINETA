use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};

#[derive(Debug, Clone)]
pub struct AudioMuxTrack {
    pub path: PathBuf,
    pub start_sec: f64,
    pub volume: f64,
}

pub struct FfmpegPipe {
    child: Child,
    stdin: ChildStdin,
}

impl FfmpegPipe {
    pub async fn spawn(
        width: u32,
        height: u32,
        fps: f64,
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
            if audio_tracks.len() == 1 {
                let track = &audio_tracks[0];
                let delay_ms = (track.start_sec.max(0.0) * 1000.0).round() as u64;
                let vol = track.volume.clamp(0.0, 2.0);
                let af = format!("adelay={}|{},volume={:.3}", delay_ms, delay_ms, vol);
                cmd.args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-af",
                    &af,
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
            } else {
                let mut filter_parts = Vec::with_capacity(audio_tracks.len() + 1);
                let mut mix_inputs = String::new();
                for (idx, track) in audio_tracks.iter().enumerate() {
                    let input_idx = idx + 1;
                    let delay_ms = (track.start_sec.max(0.0) * 1000.0).round() as u64;
                    let vol = track.volume.clamp(0.0, 2.0);
                    filter_parts.push(format!(
                        "[{}:a]adelay={}|{},volume={:.3}[a{}]",
                        input_idx, delay_ms, delay_ms, vol, idx
                    ));
                    mix_inputs.push_str(&format!("[a{}]", idx));
                }
                filter_parts.push(format!(
                    "{}amix=inputs={}:duration=longest:dropout_transition=0[aout]",
                    mix_inputs,
                    audio_tracks.len()
                ));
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
