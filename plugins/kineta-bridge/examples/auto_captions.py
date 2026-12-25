#!/usr/bin/env python3
"""
Sample offline Whisper-style word timestamp & beat marker injector using KinetaBridgeServer.
Run directly without external pip dependencies:
  python3 plugins/kineta-bridge/examples/auto_captions.py examples/showcase.kineta.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kineta_bridge import KinetaBridgeServer


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: auto_captions.py <path/to/scene.kineta.json>")
        sys.exit(1)

    target = Path(sys.argv[1])
    sample_words = [
        {"word": "PURE", "startSec": 0.4, "endSec": 1.3},
        {"word": "DETERMINISTIC", "startSec": 1.4, "endSec": 2.7},
        {"word": "MOTION", "startSec": 2.8, "endSec": 4.2},
    ]

    server = KinetaBridgeServer()
    response = server.dispatch(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "inject_captions",
            "params": {
                "scenePath": str(target),
                "words": sample_words,
                "y": -260,
                "fontSize": 36,
            },
        }
    )
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
