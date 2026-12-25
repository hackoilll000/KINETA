#!/usr/bin/env bash
set -euo pipefail

echo "[KINETA] Installing dependencies for Android Termux (ARM64)..."
pkg update -y
pkg install -y rust ffmpeg nodejs-lts git clang pkg-config

echo "[KINETA] Building memory-bounded Rust CLI (kineta-core)..."
cargo build --release --manifest-path crates/kineta-core/Cargo.toml

mkdir -p "$HOME/.local/bin"
cp target/release/kineta "$HOME/.local/bin/kineta"
chmod +x "$HOME/.local/bin/kineta"

echo "[KINETA] Done! Add \$HOME/.local/bin to PATH and run:"
echo "  kineta render examples/vertical-short.kineta.json -o out.mp4 --backend cpu --preset low-mem --max-memory-mb 512"
