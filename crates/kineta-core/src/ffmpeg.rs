use anyhow::{bail, Context, Result};
use std::path::Path;
use std::process::Stdio;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};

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
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(output_path)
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
