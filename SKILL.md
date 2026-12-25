---
name: kineta-motion-engine
description: >
  Author, validate, visually inspect, and render deterministic 2D, 2.5D, 2.7D,
  3D, and particle motion graphics videos via *.kineta.json scenes, the native
  KINETA MCP server, and the kineta CLI.
---

# KINETA Motion Engine Skill

## Available Interfaces

1. **MCP Server (`npx tsx packages/kineta-mcp/src/index.ts --kineta-mcp` or `kineta mcp`)**
   - `kineta_get_schema`: Read Draft 2020-12 JSON Schema
   - `kineta_validate_scene`: Validate JSON scene and receive path-aware fix hints
   - `kineta_render_frame`: Render a single frame (`frameIndex` or `timeSec`) and receive a base64 PNG image for visual self-inspection
   - `kineta_render_video`: Execute full delta-cached MP4 render
   - `kineta_list_templates`: Inspect `examples/*.kineta.json`
   - `kineta_cache_inspect`: Inspect or prune `.kineta-cache/`

2. **Machine-First CLI (`--json`)**
   - `kineta doctor --json`
   - `kineta validate scene.kineta.json --json`
   - `kineta frame scene.kineta.json --frame-index 90 --json`
   - `kineta render scene.kineta.json -o out.mp4 --backend auto --max-memory-mb 512 --json`

## Recommended Agentic Authoring Loop

1. Start from `examples/showcase.kineta.json`, `examples/physics-27d-showcase.kineta.json`, `examples/vertical-short.kineta.json`, or `examples/tech-explainer.kineta.json`.
2. Call `kineta_validate_scene` to verify structure and fix any reported JSON paths.
3. Call `kineta_render_frame` at key timestamps (e.g. intro, midpoint, outro) and visually verify framing, legibility, and depth separation.
4. Trigger `kineta_render_video` or `kineta render` to produce the final deterministic output.
