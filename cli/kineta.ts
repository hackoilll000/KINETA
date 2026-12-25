import fs from 'node:fs';
import path from 'node:path';
import { renderVideoNodeFfmpeg } from '@kineta/mcp';
import { validateKinetaProject, type KinetaProject } from '@kineta/schema';

async function main() {
  const args = process.argv.slice(2);
  const cmd = args[0];

  if (!cmd || cmd === 'help' || cmd === '--help') {
    console.log(`
KINETA Headless CLI v1.0 (AI-Native Deterministic Motion Engine)
Usage:
  npm run kineta -- validate <scene.json>
  npm run kineta -- render <scene.json> --out <output.mp4> [--audio <audio.wav>] [--fps <fps>] [--proxy <scale>] [--preset <standard|low-mem>]
    `);
    process.exit(0);
  }

  if (cmd === 'validate') {
    const scenePath = args[1];
    if (!scenePath) {
      console.error('Error: missing scene JSON path for validation.');
      process.exit(2);
    }
    const abs = path.resolve(process.cwd(), scenePath);
    if (!fs.existsSync(abs)) {
      console.error(`Error: scene file not found: ${abs}`);
      process.exit(2);
    }
    try {
      const json = JSON.parse(fs.readFileSync(abs, 'utf-8'));
      const res = validateKinetaProject(json);
      if (!res.valid) {
        console.error(JSON.stringify({ valid: false, issues: res.issues }, null, 2));
        process.exit(2);
      }
      console.log(`[PASS] Scene is valid: ${scenePath} (0 schema errors)`);
      process.exit(0);
    } catch (err) {
      console.error(`Error parsing scene JSON: ${err instanceof Error ? err.message : err}`);
      process.exit(2);
    }
  }

  if (cmd === 'render') {
    const scenePath = args[1];
    if (!scenePath) {
      console.error('Error: missing scene JSON path for rendering.');
      process.exit(4);
    }
    let outputPath = 'output.mp4';
    let audioPath: string | undefined = undefined;
    let fpsOverride: number | undefined = undefined;
    let proxyScale: number | undefined = undefined;
    let preset: 'standard' | 'low-mem' = 'standard';

    for (let i = 2; i < args.length; i++) {
      const a = args[i];
      if ((a === '--out' || a === '-o') && args[i + 1]) {
        outputPath = args[i + 1];
        i++;
      } else if (a === '--audio' && args[i + 1]) {
        audioPath = args[i + 1];
        i++;
      } else if (a === '--fps' && args[i + 1]) {
        fpsOverride = Number(args[i + 1]);
        i++;
      } else if (a === '--proxy' && args[i + 1]) {
        proxyScale = Number(args[i + 1]);
        i++;
      } else if (a === '--preset' && args[i + 1]) {
        preset = args[i + 1] === 'low-mem' ? 'low-mem' : 'standard';
        i++;
      }
    }

    const abs = path.resolve(process.cwd(), scenePath);
    if (!fs.existsSync(abs)) {
      console.error(`Error: scene file not found: ${abs}`);
      process.exit(4);
    }

    try {
      const json = JSON.parse(fs.readFileSync(abs, 'utf-8')) as KinetaProject;
      const res = validateKinetaProject(json);
      if (!res.valid) {
        console.error(`Error: scene validation failed before render:`, JSON.stringify(res.issues, null, 2));
        process.exit(2);
      }

      if (audioPath) {
        const absAudio = path.resolve(process.cwd(), audioPath);
        if (fs.existsSync(absAudio)) {
          json.audioTracks = [
            ...(json.audioTracks ?? []),
            {
              id: 'cli_audio_1',
              src: absAudio,
              startSec: 0,
              volume: 1.0,
            },
          ];
        }
      }

      console.log(`[KINETA CLI] Rendering video from ${scenePath} -> ${outputPath}...`);
      const summary = await renderVideoNodeFfmpeg(json, path.dirname(abs), outputPath, {
        preset,
        proxyScale,
        fpsOverride,
      });

      console.log(`[PASS] Video successfully rendered:`, summary);
      process.exit(0);
    } catch (err) {
      console.error(`Error during video render:`, err instanceof Error ? err.stack || err.message : err);
      process.exit(4);
    }
  }

  console.error(`Unknown command: ${cmd}`);
  process.exit(4);
}

main().catch((err) => {
  console.error('Fatal CLI error:', err);
  process.exit(4);
});
