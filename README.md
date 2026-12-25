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

**KINETA** (`kineta`) is a 100% free, open-source (`Apache-2.0`), offline-first, deterministic **2D / 2.5D / 2.7D / 3D** motion graphics and video engine built for AI agents and creators. Author cinema-grade motion in a strongly-typed **`*.kineta.json` Scene Graph DSL** with a built-in **MCP Server**, machine-readable `--json` CLI, and interactive dark-mode Studio.

---

## Core Capabilities

| Capability | Specification |
| --- | --- |
| **Unified 3D Coordinate Space** | 2D vector graphics & staggered typography, 2.5D/2.7D frosted-glass parallax cards, and 3D meshes share one virtual camera & lighting rig |
| **Pure Deterministic Evaluation** | `evaluate(sceneGraph, frameIndex) -> exact RGBA buffer` with zero `Date.now()` or `requestAnimationFrame` drift |
| **Native MCP Server (`kineta-mcp`)** | Exposes schema, path-aware validator, `kineta_render_frame` (returns base64 PNGs for visual inspection), and video rendering |
| **3-Tier Adaptive Rendering** | Tier 1: WebGPU/WGSL · Tier 2: WebGL2 GLSL ES 3.00 · Tier 3: Bounded-memory CPU software rasterizer |
| **Blake3 Delta Render Cache** | Content-hashes active layers, camera rig, and uniforms in `.kineta-cache/` to skip unchanged frames |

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

Or launch via the Rust CLI:

```bash
kineta mcp
kineta mcp --http --port 4177
```

---

## Quick Start

### 1. Interactive Web Studio (Desktop & Mobile Browser)

```bash
npm install
npm run dev
```

### 2. Native Rust CLI (`crates/kineta-core`)

```bash
cargo build --release --manifest-path crates/kineta-core/Cargo.toml
./target/release/kineta doctor --json
./target/release/kineta validate examples/showcase.kineta.json --json
./target/release/kineta render examples/showcase.kineta.json -o output.mp4 --backend auto --max-memory-mb 512 --json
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

- **Creator & Maintainer:** AYUSH MONDAL
- **YouTube Channel:** [TRB FIREOPS](https://youtube.com/@trbfireops)
- **License:** Apache-2.0

