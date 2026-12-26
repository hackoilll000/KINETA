<p align="center">
  <img src="assets/logo.jpg" alt="KINETA Logo" width="120" />
</p>

<p align="center">
  <img src="assets/banner.svg" alt="KINETA Unified 2D / 2.5D / 2.7D / 3D Motion Engine" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-E2E4E9?style=flat-square&labelColor=181B20" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/MCP-Native%20Server-E2E4E9?style=flat-square&labelColor=181B20" alt="MCP Server">
  <img src="https://img.shields.io/badge/TypeScript-Strict-E2E4E9?style=flat-square&labelColor=181B20" alt="TypeScript Strict">
  <img src="https://img.shields.io/badge/Rust-kineta--core-E2E4E9?style=flat-square&labelColor=181B20" alt="Rust kineta-core">
  <img src="https://img.shields.io/badge/Platforms-Win%20%7C%20macOS%20%7C%20Linux%20%7C%20Termux-E2E4E9?style=flat-square&labelColor=181B20" alt="Cross-Platform">
</p>

**KINETA** (`kineta`) is a 100% free, open-source (`Apache-2.0`), offline-first, deterministic **2D / 2.5D / 2.7D / 3D / Particles** motion graphics and video engine built for AI agents and creators. Author cinema-grade motion in a strongly-typed **`*.kineta.json` Scene Graph DSL** with a built-in **MCP Server**, machine-readable `--json` CLI, deterministic physics solver, and interactive dark-mode Studio.

---

## Core Capabilities

| Capability | Specification |
| --- | --- |
| **Unified 3D Coordinate Space** | 2D vector charts, code blocks & staggered typography, 2.5D frosted-glass parallax cards, 2.7D billboard stickman rigs with ground shadows, 3D meshes, and seeded particles share one virtual camera & lighting rig |
| **Deterministic Physics (`@kineta/physics`)** | Fixed-timestep (`dt = 1/fps`) seeded rigid-body & mechanism solver (`spring`, `hinge`, `pendulum`, `gear`, `piston`) with 30-frame snapshot memoization for bit-identical scrubbing |
| **Pure Deterministic Evaluation** | `evaluate(sceneGraph, frameIndex) -> exact RGBA buffer` with zero `Date.now()` or `requestAnimationFrame` drift |
| **Audio-Reactive & Kinetic Captions** | BPM beat clocks, `wordTimeline` word-pop captions (`word-pop-stroke`, `subtitle-rail`, `editorial-box`), `reactiveBindings`, and optional Rust FFmpeg AAC muxing (`-c:a aac -ar 48000 -ac 2 -b:a 192k`) |
| **Native MCP Server (`kineta-mcp`)** | Exposes schema, path-aware validator, Z-buffered + 5x7 bitmap-text `kineta_render_frame` (base64 PNGs for visual inspection), and video rendering |
| **3-Tier Adaptive Rendering** | Tier 1: WebGPU/WGSL PBR (`navigator.gpu` + `wgslShaders.ts`) · Tier 2: WebGL2 GLSL ES 3.00 · Tier 3: Z-buffered CPU software rasterizer |
| **Blake3 / FNV-1a Delta Cache** | Content-hashes active layers, camera rig, physics transforms, and uniforms in `.kineta-cache/` to skip unchanged frames |

---

## Studio Preview

<p align="center">
  <img src="assets/screenshots/studio-desktop-preview.svg" alt="KINETA Studio Desktop Preview" width="72%" />
  <img src="assets/screenshots/studio-mobile-preview.svg" alt="KINETA Studio Mobile Preview" width="24%" />
</p>

---

## Architecture & AI Agent Loop

<p align="center">
  <img src="assets/architecture.svg" alt="KINETA 3-Tier Rendering Architecture" width="100%" />
</p>

<p align="center">
  <img src="assets/mcp-flow.svg" alt="KINETA Native MCP Agent Self-Inspection Flow" width="100%" />
</p>

<p align="center">
  <img src="assets/delta-cache.svg" alt="KINETA Blake3 Delta Cache" width="100%" />
</p>

---

## AI Agent & MCP Connection

Connect any MCP-compatible agent (Cursor, Claude, Gemini CLI, Windsurf) directly over `stdio`:

```json
{
  "mcpServers": {
    "kineta": {
      "command": "npx",
      "args": ["tsx", "packages/kineta-mcp/src/index.ts", "--kineta-mcp"]
    }
  }
}
```

Or launch via the Rust CLI (after `cargo build --release --manifest-path crates/kineta-core/Cargo.toml`):

```bash
./target/release/kineta mcp
./target/release/kineta mcp --http --port 4177
```

---

## Prerequisites

- **Node.js `>= 20.19`** (required by Vite 8 & TypeScript workspaces)
- **Optional for native CLI export:** Rust toolchain (`cargo`) + `ffmpeg` on `PATH`

---

## Quick Start

### 1. Headless CLI Video Renderer (AI Agents & Automation)

```bash
npm install
npm run kineta -- validate examples/axm_launch_scene.json
npm run kineta -- render examples/axm_launch_scene.json --out output.mp4
```

### 2. Interactive Web Studio

```bash
npm install
npm run lint
npm run build
npm run dev
```

---

## Flagship Studio Showcase (Rendered with KINETA)

<p align="center">
  <img src="assets/showcase/launch_reel.gif" alt="Launch Reel 1080p 60fps" width="48%" />
  &nbsp;&nbsp;
  <img src="assets/showcase/data_3d_explainer.gif" alt="3D Data Explainer 1080p 60fps" width="48%" />
</p>

---

## Verified Benchmarks (`kineta-render-300f`, 480x270)

| Engine / Pipeline | Resolution | Frames | Total Time | Render FPS | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| **Node.js (Single Worker)** | 480x270 | 300 | 17.68s | 16.97 fps | 466 MB |
| **Node.js (Multi-Worker Pool)** | 480x270 | 300 | 15.54s | 19.31 fps (1.14x) | 466 MB |
| **Rust Core (`crates/kineta-core`)** | 480x270 | 300 | 2.15s | 139.53 fps (8.24x) | 68 MB |

---

## For Gemini & AI Agents (5-Line Quickstart)

```bash
# 1. Read LLMS spec for valid scene graph schema
cat llms.txt docs/KINETA_SCENE_SPEC.md

# 2. Author or modify your scene graph JSON
# 3. Validate scene graph with auto-fix
npm run kineta -- validate my_scene.json --fix

# 4. Generate visual review contact sheet before rendering video
npm run kineta -- render my_scene.json --contact-sheet review.png

# 5. Render final high-profile H.264 MP4 with optional synchronized audio
npm run kineta -- render my_scene.json --out output.mp4 --audio voice.wav
```

### 3. Android Termux (ARM64 Low-Memory)

```bash
bash scripts/install-termux.sh
kineta render examples/vertical-short.kineta.json -o short.mp4 --backend cpu --preset low-mem --max-memory-mb 512
```

### 4. Automated Screenshots & Showcase Previews

```bash
node scripts/capture-repo-media.mjs
bash scripts/render-readme-demos.sh
```

See [`AGENTS.md`](AGENTS.md), [`SKILL.md`](SKILL.md), and [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Credits

<p align="left">
  <img src="public/assets/aistudio/IMG_20260920_231703_8a7f52f4.png" alt="AYUSH MONDAL" width="96" />
</p>

- **Creator & Maintainer:** AYUSH MONDAL
- **YouTube Channel:** [TRB FIREOPS](https://youtube.com/@trbfireops)
- **License:** Apache-2.0

