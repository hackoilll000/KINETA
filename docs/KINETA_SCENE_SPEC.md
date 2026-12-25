# KINETA Scene Specification (`*.kineta.json`)

KINETA scenes are strongly-typed, 100% deterministic JSON scene graphs (`KinetaProject`) representing multi-layer motion graphics, 3D meshes, particle simulations, and kinetic typography.

## Top-Level Schema (`KinetaProject`)

```json
{
  "$schema": "https://raw.githubusercontent.com/hackoilll000/kineta/main/packages/kineta-schema/schema/kineta.schema.json",
  "version": "1.0",
  "meta": {
    "title": "Scene Title",
    "author": "Author Name",
    "description": "Short description",
    "seed": 42
  },
  "canvas": {
    "width": 1920,
    "height": 1080,
    "fps": 30,
    "durationSeconds": 5.0,
    "backgroundColor": "#0b0d12"
  },
  "camera": {
    "position": [0, 40, 1180],
    "target": [0, 0, 0],
    "fov": 44,
    "rigMode": "free"
  },
  "lights": [...],
  "environment": {...},
  "scenes": [...]
}
```

## Layer Kinds (`kind`)

1. **`2d`**: Text, shapes (`rect`, `circle`, `svgPath`), charts, and code blocks with staggered typography.
2. **`2.5d`**: Frosted glass parallax cards, image planes, and HUD panels with blur and shadow config.
3. **`2.7d`**: Camera-facing billboards, shadow planes, and stickman character rigs with poses/expressions.
4. **`3d`**: Procedural meshes (`torusKnot`, `cube`, `sphere`, `cylinder`, `cone`, `icosahedron`, `cloth`, `instanced`) with PBR/cel/water materials.
5. **`particles`**: Seeded particle emitters (`sparks`, `smoke`, `confetti`, `rain`).
6. **`volume`**: Volumetric fluid/smoke/fire simulation grids.
7. **`characterRig`**: Full-featured 2D/3D character rigs with lip-sync and auto-blink.
8. **`video`**: Insert external video clips with optional chroma-keying.

## Keyframes & Easing

Layers support an optional `keyframes` array specifying properties at specific timestamps (`timeSec`) with easing curves (`linear`, `easeInCubic`, `easeOutCubic`, `easeInOutCubic`, `power4.in`, `power4.out`, `spring`).

## Headless CLI Render

Render videos automatically via CLI:
```bash
npm run kineta -- validate examples/axm_launch_scene.json
npm run kineta -- render examples/axm_launch_scene.json --out output.mp4 --fps 30
```
