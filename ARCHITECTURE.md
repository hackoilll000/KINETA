# KINETA Architecture

## 1. Pure-Function Frame Evaluation & Physics

KINETA treats video rendering as a pure mathematical projection:

`evaluateSceneFrame(project, frameIndex) -> EvaluatedFrame`

Time is derived strictly from `frameIndex / fps`. Seeded camera shake uses deterministic 1D value noise hashed from integer coordinates and `camera.shake.seed`, and `@kineta/physics` advances rigid-body and mechanism constraints (`spring`, `hinge`, `pendulum`, `gear`, `piston`) at fixed `dt = 1 / fps` with 30-frame snapshot memoization so forward and backward scrubbing yield identical transforms.

## 2. Unified Hybrid Depth Compositing

All layers (`2d`, `2.5d`, `2.7d`, `3d`, `particles`) share one `viewProj = perspective * lookAt` matrix:
1. Active layers in `[startSec, endSec]` are sorted back-to-front by Euclidean camera distance.
2. `3d` layers render through the adaptive `WebGPU (WGSL PBR) -> WebGL2 -> CPU` pipeline (and Z-buffered Phong software rasterization in headless MCP/Rust modes).
3. `2.7d` layers project camera-facing billboard stickman rigs and cast elliptical ground shadows onto the 3D floor plane.
4. `2.5d` glass cards render tilted perspective planes with backdrop blur, bevel highlights, and drop shadows.
5. `2d` charts, code blocks, vectors, staggered kinetic typography, `particles`, and `wordTimeline` captions composite in the same camera space with optical DOF blur when `camera.dof.enabled` is true.

## 3. Blake3 Delta Cache & Bounded Memory Streaming

`crates/kineta-core` hashes evaluated frame state (`width`, `height`, `backgroundColor`, camera rig, and quantized layer transforms) with Blake3 into `.kineta-cache/<hash>.rgba`. Unchanged frames are served directly from disk and streamed sequentially into `ffmpeg` over `stdin` (`-f rawvideo -pix_fmt rgba`), with optional `audioTracks` muxed at AAC 48kHz stereo 192kbps while keeping RAM usage bounded by `--max-memory-mb`.
