# KINETA Architecture

## 1. Pure-Function Frame Evaluation

KINETA treats video rendering as a pure mathematical projection:

`evaluateSceneFrame(project, frameIndex) -> EvaluatedFrame`

Time is derived strictly from `frameIndex / fps`. Seeded camera shake uses deterministic 1D value noise hashed from integer coordinates and `camera.shake.seed`, ensuring identical pixels across runs and platforms.

## 2. Unified Hybrid Depth Compositing

All layers (`2d`, `2.5d`, `3d`) share one `viewProj = perspective * lookAt` matrix:
1. Active layers in `[startSec, endSec]` are sorted back-to-front by Euclidean camera distance.
2. `3d` layers render into a depth-buffered WebGL2 context (or Tier-3 software triangle rasterizer) using physically inspired Key/Fill/Rim lighting.
3. `2.5d` glass cards sample the already-composited backdrop buffer behind their projected rectangle, apply Gaussian blur, bevel highlights, and cast drop shadows.
4. `2d` vector shapes and staggered character/word kinetic typography project into the same camera space with optical DOF blur when `camera.dof.enabled` is true.

## 3. Blake3 Delta Cache & Bounded Memory Streaming

`crates/kineta-core` hashes evaluated frame state (`width`, `height`, `backgroundColor`, camera rig, and quantized layer transforms) with Blake3 into `.kineta-cache/<hash>.rgba`. Unchanged frames are served directly from disk and streamed sequentially into `ffmpeg` over `stdin` (`-f rawvideo -pix_fmt rgba`), keeping RAM usage bounded by `--max-memory-mb`.
