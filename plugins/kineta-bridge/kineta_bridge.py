#!/usr/bin/env python3
"""
KINETA Bridge — Zero-dependency Python 3.10+ JSON-RPC 2.0 stdio plugin SDK.
Enables offline local scripts (Whisper captions, local TTS, procedural math paths)
to inspect and inject timed layers/markers into *.kineta.json scenes.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List


class KinetaBridgeServer:
    def __init__(self) -> None:
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
        self.register("ping", lambda _params: {"status": "ok", "protocol": "jsonrpc-2.0"})
        self.register("inject_captions", self._handle_inject_captions)
        self.register("inject_beat_markers", self._handle_inject_beat_markers)
        self.register("generate_orbit_keyframes", self._handle_generate_orbit_keyframes)

    def register(self, method: str, fn: Callable[[Dict[str, Any]], Any]) -> None:
        self._handlers[method] = fn

    def _handle_inject_captions(self, params: Dict[str, Any]) -> Dict[str, Any]:
        scene_path = Path(params["scenePath"])
        words: List[Dict[str, Any]] = params["words"]
        y_pos = float(params.get("y", -320))
        font_size = float(params.get("fontSize", 44))

        project = json.loads(scene_path.read_text(encoding="utf-8"))
        if not project.get("scenes"):
            raise ValueError("Project contains no scenes.")

        target_scene = project["scenes"][0]
        existing_ids = {l["id"] for l in target_scene["layers"]}

        injected = 0
        for idx, item in enumerate(words):
            layer_id = f"caption-word-{idx}"
            if layer_id in existing_ids:
                continue
            start_sec = float(item["startSec"])
            end_sec = float(item["endSec"])
            text = str(item["word"])
            target_scene["layers"].append(
                {
                    "id": layer_id,
                    "name": f"Caption: {text}",
                    "kind": "2d",
                    "startSec": start_sec,
                    "endSec": end_sec,
                    "transform": {
                        "position": [0, y_pos, 180],
                        "rotation": [0, 0, 0],
                        "scale": [1, 1, 1],
                    },
                    "text": {
                        "content": text,
                        "fontFamily": "Plus Jakarta Sans",
                        "fontSize": font_size,
                        "fontWeight": 700,
                        "letterSpacing": 2,
                        "align": "center",
                        "color": "#F5F5F0",
                        "staggerBy": "char",
                        "staggerDelaySec": 0.02,
                        "staggerDurationSec": 0.25,
                        "staggerOffsetY": 14,
                    },
                    "keyframes": [
                        {"timeSec": start_sec, "properties": {"opacity": 0}},
                        {
                            "timeSec": min(end_sec, start_sec + 0.14),
                            "easing": "power4.out",
                            "properties": {"opacity": 1},
                        },
                    ],
                }
            )
            injected += 1

        scene_path.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
        return {"scenePath": str(scene_path), "injectedLayers": injected}

    def _handle_inject_beat_markers(self, params: Dict[str, Any]) -> Dict[str, Any]:
        scene_path = Path(params["scenePath"])
        bpm = float(params.get("bpm", 120.0))
        duration = float(params.get("durationSeconds", 10.0))
        interval = 60.0 / max(20.0, bpm)

        project = json.loads(scene_path.read_text(encoding="utf-8"))
        markers = []
        t = 0.0
        beat = 1
        while t <= duration:
            markers.append(
                {
                    "timeSec": round(t, 4),
                    "label": f"Beat {beat:02d}",
                    "intensity": 1.0 if (beat - 1) % 4 == 0 else 0.65,
                }
            )
            t += interval
            beat += 1

        audio_tracks = project.setdefault("audio", [])
        if audio_tracks:
            audio_tracks[0]["bpm"] = bpm
            audio_tracks[0]["markers"] = markers
        else:
            audio_tracks.append(
                {
                    "id": "bpm-grid",
                    "name": f"BPM {int(bpm)} Beat Grid",
                    "startSec": 0,
                    "bpm": bpm,
                    "markers": markers,
                }
            )

        scene_path.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
        return {"markersCount": len(markers), "bpm": bpm}

    def _handle_generate_orbit_keyframes(self, params: Dict[str, Any]) -> Dict[str, Any]:
        radius = float(params.get("radius", 1100))
        height = float(params.get("height", 40))
        duration = float(params.get("durationSeconds", 10.0))
        steps = max(2, int(params.get("steps", 8)))

        keyframes = []
        for i in range(steps + 1):
            t = (i / steps) * duration
            angle = (i / steps) * math.tau
            keyframes.append(
                {
                    "timeSec": round(t, 3),
                    "easing": "linear",
                    "properties": {
                        "position": [
                            round(math.sin(angle) * radius, 2),
                            round(height + math.sin(angle * 2.0) * 35.0, 2),
                            round(math.cos(angle) * radius, 2),
                        ],
                        "target": [0, 0, 0],
                    },
                }
            )
        return {"keyframes": keyframes}

    def dispatch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}
        if method not in self._handlers:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        try:
            result = self._handlers[method](params)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            try:
                req = json.loads(text)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                resp = self.dispatch(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    KinetaBridgeServer().serve_stdio()
