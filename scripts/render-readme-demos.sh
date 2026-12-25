#!/usr/bin/env bash
set -euo pipefail

mkdir -p assets/showcase

echo "[KINETA] Rendering showcase.kineta.json via kineta-core..."
cargo run --release --manifest-path crates/kineta-core/Cargo.toml -- \
  render examples/showcase.kineta.json \
  -o assets/showcase/showcase.mp4 \
  --backend cpu \
  --workers 4 \
  --max-memory-mb 512

echo "[KINETA] Generating optimized animated WebP & GIF previews for README..."
ffmpeg -y -i assets/showcase/showcase.mp4 \
  -vf "fps=24,scale=960:-1:flags=lanczos" \
  -loop 0 assets/showcase/showcase.webp

ffmpeg -y -i assets/showcase/showcase.mp4 \
  -vf "fps=20,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse" \
  assets/showcase/showcase.gif

echo "[KINETA] Rendered assets/showcase/showcase.{mp4,webp,gif}"
