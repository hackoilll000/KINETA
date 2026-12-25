# KINETA Python Bridge (`kineta-bridge`)

Zero-dependency Python 3.10+ JSON-RPC 2.0 `stdio` SDK for local offline workflows (Whisper word-level subtitle timestamps, local TTS voiceover timing, BPM beat grids, and procedural orbital keyframes).

## Start the stdio RPC server

```bash
python3 plugins/kineta-bridge/kineta_bridge.py
```

Send newline-delimited JSON-RPC 2.0 requests over `stdin`:

```json
{"jsonrpc":"2.0","id":1,"method":"inject_beat_markers","params":{"scenePath":"examples/showcase.kineta.json","bpm":120,"durationSeconds":10}}
```
