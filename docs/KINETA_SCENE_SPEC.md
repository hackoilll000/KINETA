# KINETA Scene Specification (`*.kineta.json`)

KINETA scenes are strongly-typed, 100% deterministic JSON scene graphs (`KinetaProject`) representing multi-layer motion graphics, 3D meshes, particle simulations, and kinetic typography.

## Top-Level Schema (`KinetaProject`)

```json
{
  "$schema": "https://raw.githubusercontent.com/hackoilll000/kineta/main/packages/kineta-schema/schema/kineta.schema.json",
  "version": "1.0",
  "meta": {
    "title": "Scene Title",
    "author": "AYUSH MONDAL",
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
    "rigMode": "free",
    "keyframes": [
      {
        "timeSec": 0.0,
        "easing": "easeInOutCubic",
        "properties": { "position": [0, 40, 1180], "target": [0, 0, 0], "fov": 44 }
      },
      {
        "timeSec": 5.0,
        "easing": "easeInOutCubic",
        "properties": { "position": [200, 120, 900], "target": [0, 20, 0], "fov": 50 }
      }
    ]
  },
  "environment": {
    "grid": {
      "enabled": true,
      "color": "#38bdf8",
      "opacity": 0.35,
      "speed": 1.0
    }
  },
  "scenes": [
    {
      "id": "scene_1",
      "name": "Main Scene",
      "startSec": 0.0,
      "endSec": 5.0,
      "transition": {
        "type": "crossfade",
        "durationSec": 0.4
      },
      "layers": [...]
    }
  ],
  "captions": [
    {
      "word": "KINETA",
      "startSec": 0.5,
      "endSec": 1.5,
      "emphasis": "highlight"
    }
  ]
}
```

## Headless CLI Render & Automation

Render videos automatically via CLI:
```bash
npm run kineta -- validate examples/axm_launch_scene.json
npm run kineta -- render examples/axm_launch_scene.json --out output.mp4 --workers auto --aspect 16:9 --audio assets/voice.wav
```
- `--workers <n|auto>`: Multi-core parallel background thread rendering.
- `--aspect <16:9|9:16|1:1>`: Social aspect-ratio layout adjustment.
- `--no-cache`: Bypass delta cache to force fresh render.
