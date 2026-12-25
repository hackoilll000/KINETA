# AGENTS.md — KINETA Authoring Guide for AI Agents

This document defines the exact rules for AI agents authoring or repairing `*.kineta.json` scene graphs.

## 1. Self-Inspection Workflow via MCP

1. Call `kineta_get_schema` or read `packages/kineta-schema/schema/kineta.schema.json`.
2. Author or modify a `*.kineta.json` scene (templates: `examples/showcase.kineta.json`, `examples/physics-27d-showcase.kineta.json`, `examples/vertical-short.kineta.json`, `examples/tech-explainer.kineta.json`) using unified `2d`, `2.5d`, `2.7d`, `3d`, and `particles` layers, optional deterministic `physics`, and `captions`/`wordTimeline`.
3. Call `kineta_validate_scene` to verify structure and fix any reported JSON path errors.
4. Call `kineta_render_frame` at key timestamps to inspect the returned **base64 PNG** visually for framing, contrast, and Z-depth separation.
5. Call `kineta_render_video` or run `kineta render <scene> -o out.mp4 --json`.

## 2. Unified 3D Coordinate System

- Origin `[0, 0, 0]` is the center of the composition.
- `+Y` is up, `+X` is right, `+Z` moves toward the camera.
- Standard 16:9 camera defaults: `"position": [0, 40, 1180]`, `"target": [0, 0, 0]`, `"fov": 44`.
- Place background 2D/2.5D planes at negative Z (`-350` to `-100`), 3D centerpiece meshes near `0`, and foreground 2.5D HUD cards & 2D kinetic titles at positive Z (`+120` to `+240`).

## 3. Machine-Readable CLI Exit Codes (`--json`)

- `0`: Success
- `2`: Schema validation error
- `3`: Missing external dependency (`ffmpeg`)
- `4`: Runtime or render error

## Credits

Created by **AYUSH MONDAL** · YouTube: [TRB FIREOPS](https://youtube.com/@trbfireops)

