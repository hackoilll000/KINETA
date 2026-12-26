# KINETA Scene Specification (`*.kineta.json`) — AI-Agent Complete Guide

KINETA is an offline-first, deterministic 2D / 2.5D / 2.7D / 3D motion graphics and video engine. AI agents (Gemini, Claude, GPT) can author fully compliant motion graphics by following this specification.

---

## 1. Top-Level Schema Structure (`KinetaProject`)

```json
{
  "$schema": "https://raw.githubusercontent.com/hackoilll000/KINETA/main/packages/kineta-schema/schema/kineta.schema.json",
  "version": "1.0",
  "meta": {
    "title": "Project Title",
    "author": "Author Name",
    "description": "Description",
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
      }
    ]
  },
  "environment": {
    "grid": {
      "enabled": true,
      "color": "#38bdf8",
      "opacity": 0.35,
      "speed": 1.0
    },
    "bloom": { "enabled": true, "threshold": 0.82, "intensity": 0.45 },
    "postProcess": { "toneMapping": "aces", "exposure": 1.1, "contrast": 1.15 }
  },
  "audio": [
    {
      "id": "voice_1",
      "src": "assets/voice.wav",
      "startSec": 0.0,
      "volume": 1.0
    },
    {
      "id": "bgm_1",
      "src": "assets/bgm.mp3",
      "startSec": 0.0,
      "volume": 0.35,
      "duckUnderTrackId": "voice_1",
      "duckDb": -14
    }
  ],
  "captions": {
    "enabled": true,
    "style": "word-pop-stroke",
    "wordTimeline": [
      { "word": "KINETA", "startSec": 0.2, "endSec": 0.8, "emphasis": "highlight" }
    ]
  },
  "scenes": [
    {
      "id": "scene_1",
      "name": "Intro Scene",
      "startSec": 0.0,
      "endSec": 5.0,
      "transition": {
        "type": "crossfade",
        "durationSec": 0.4
      },
      "layers": [...]
    }
  ]
}
```

---

## 2. Layer Types & Primitives (`kind`)

### A. `2d` Layers (`text`, `vector`, `chart`, `codeBlock`)
- **Text**: `{ content, fontSize, fontWeight, align, color, staggerBy: "word"|"char" }`
- **Vector**: `{ shape: "rect"|"circle"|"ring"|"polygon"|"svgPath", width, height, radius, fill, stroke }`
- **Chart**: `{ type: "bar"|"line", data: [{ label, value }], title }`
- **CodeBlock**: `{ language: "typescript", code, fontSize, highlightLines: [1, 2] }`

### B. `2.5d` Layers (`glassCard`, `imagePlane`, `hudPanel`)
- **Glass Card**: `{ planeType: "glassCard", width, height, cornerRadius, title, subtitle, metricValue, metricLabel, accentColor, glass: { blur, tint, opacity, borderColor } }`
- **Image Plane**: `{ planeType: "imagePlane", imageSrc: "assets/logo.png"|"https://...", width, height, fit: "cover"|"contain"|"fill", cornerRadius, shadow }`

### C. `2.7d` Layers (`stickman`, `sprite`, `skeleton`)
- **Stickman Rig**: `{ rig: { type: "stickman", pose: "stand"|"walk"|"point"|"wave", expression: "happy"|"serious" } }`

### D. `3d` Layers (`meshType`: `torusKnot` | `cube` | `sphere` | `cylinder` | `cone` | `icosahedron` | `cloth` | `gltf`)
- **3D Mesh**: `{ meshType: "torusKnot", radius, height, material: { color, metalness, roughness, shadingModel: "pbr"|"cel"|"water", rimColor } }`

### E. `particles` Layers
- **Particles**: `{ preset: "sparks"|"smoke"|"confetti"|"rain", emitRate, maxParticles, colorStart, colorEnd }`

---

## 3. Coordinate System & Safe Zone
- Origin `[0, 0, 0]` is the center of the composition. `+Y` is up, `+X` is right, `+Z` moves toward the camera.
- **Safe Zone**: Automatic margin enforcement (default `5%` margin) prevents text and cards from clipping off-screen.

---

## 4. Starter Templates (Copy-Pasteable)

### 16:9 Tech Product Launch
```json
{
  "$schema": "https://raw.githubusercontent.com/hackoilll000/KINETA/main/packages/kineta-schema/schema/kineta.schema.json",
  "version": "1.0",
  "meta": { "title": "Tech Launch 16:9", "seed": 42 },
  "canvas": { "width": 1920, "height": 1080, "fps": 30, "durationSeconds": 3.0, "backgroundColor": "#0b0d12" },
  "camera": { "position": [0, 40, 1180], "target": [0, 0, 0], "fov": 44 },
  "scenes": [{
    "id": "s1", "name": "Launch", "startSec": 0.0, "endSec": 3.0,
    "layers": [{
      "id": "t1", "name": "Title", "kind": "2d", "startSec": 0.0, "endSec": 3.0,
      "transform": { "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1] },
      "text": { "content": "AI-Native Motion Engine", "fontSize": 64, "fontWeight": 700, "color": "#38bdf8", "align": "center" }
    }]
  }]
}
```

### 9:16 Vertical Short
```json
{
  "$schema": "https://raw.githubusercontent.com/hackoilll000/KINETA/main/packages/kineta-schema/schema/kineta.schema.json",
  "version": "1.0",
  "meta": { "title": "Vertical Short 9:16", "seed": 42 },
  "canvas": { "width": 1080, "height": 1920, "fps": 30, "durationSeconds": 3.0, "backgroundColor": "#0b0d12" },
  "camera": { "position": [0, 0, 1200], "target": [0, 0, 0], "fov": 50 },
  "scenes": [{
    "id": "s1", "name": "Short", "startSec": 0.0, "endSec": 3.0,
    "layers": [{
      "id": "c1", "name": "Card", "kind": "2.5d", "planeType": "glassCard", "startSec": 0.0, "endSec": 3.0,
      "width": 800, "height": 400, "cornerRadius": 20, "title": "REELS / SHORTS", "metricValue": "60 FPS",
      "transform": { "position": [0, 200, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1] }
    }]
  }]
}
```

### 1:1 Square Promo
```json
{
  "$schema": "https://raw.githubusercontent.com/hackoilll000/KINETA/main/packages/kineta-schema/schema/kineta.schema.json",
  "version": "1.0",
  "meta": { "title": "Square Promo 1:1", "seed": 42 },
  "canvas": { "width": 1080, "height": 1080, "fps": 30, "durationSeconds": 3.0, "backgroundColor": "#0b0d12" },
  "camera": { "position": [0, 0, 1100], "target": [0, 0, 0], "fov": 46 },
  "scenes": [{
    "id": "s1", "name": "Promo", "startSec": 0.0, "endSec": 3.0,
    "layers": [{
      "id": "m1", "name": "Mesh", "kind": "3d", "meshType": "torusKnot", "startSec": 0.0, "endSec": 3.0,
      "radius": 240, "material": { "color": "#f8fafc", "metalness": 0.9, "roughness": 0.1 },
      "transform": { "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1] }
    }]
  }]
}
```

---

## 5. Headless CLI Commands
- Validate: `npm run kineta -- validate scene.json [--fix]`
- Render: `npm run kineta -- render scene.json --out output.mp4 --workers auto --aspect 16:9 --audio voice.wav --bgm bgm.mp3 --contact-sheet review.png`
