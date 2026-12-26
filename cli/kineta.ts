import { execFile } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { renderVideoNodeFfmpeg, createRenderContext, renderHeadlessPreviewRgba, encodeRgbaToPng } from '@kineta/mcp';
import { validateKinetaProject, getTotalFrameCount, type KinetaProject } from '@kineta/schema';

const execFileAsync = promisify(execFile);
const REPO_ROOT = process.cwd();

function pruneCacheDir(cacheDirPath: string): void {
  try {
    if (!fs.existsSync(cacheDirPath)) return;
    const stats = fs.statSync(cacheDirPath);
    if (!stats.isDirectory()) return;

    let totalSize = 0;
    const now = Date.now();
    const maxAgeMs = 24 * 60 * 60 * 1000; // 24 hours
    const maxSizeBytes = 500 * 1024 * 1024; // 500 MB

    const entries = fs.readdirSync(cacheDirPath, { withFileTypes: true });
    for (const ent of entries) {
      const fullPath = path.join(cacheDirPath, ent.name);
      try {
        const st = fs.statSync(fullPath);
        if (st.isFile()) {
          totalSize += st.size;
          const age = now - st.mtimeMs;
          if (age > maxAgeMs || totalSize > maxSizeBytes) {
            fs.unlinkSync(fullPath);
          }
        }
      } catch {
        // Ignore individual file errors during prune
      }
    }
  } catch {
    // Ignore cache prune errors
  }
}

function autoFixProject(raw: any): { fixed: any; repairedCount: number } {
  let repairedCount = 0;
  const fixed = structuredClone(raw);

  if (!fixed.version) {
    fixed.version = '1.0';
    repairedCount++;
  }
  if (!fixed.meta) {
    fixed.meta = { title: 'Untitled KINETA Scene', seed: 42 };
    repairedCount++;
  }
  if (!fixed.canvas) {
    fixed.canvas = { width: 1920, height: 1080, fps: 30, durationSeconds: 5.0, backgroundColor: '#0b0d12' };
    repairedCount++;
  }
  if (!fixed.camera) {
    fixed.camera = { position: [0, 40, 1180], target: [0, 0, 0], fov: 44 };
    repairedCount++;
  }
  if (!Array.isArray(fixed.scenes) || fixed.scenes.length === 0) {
    fixed.scenes = [
      {
        id: 'scene_default',
        name: 'Default Scene',
        startSec: 0,
        endSec: fixed.canvas.durationSeconds ?? 5.0,
        layers: [],
      },
    ];
    repairedCount++;
  }

  for (const scene of fixed.scenes) {
    if (!Array.isArray(scene.layers)) {
      scene.layers = [];
      repairedCount++;
    }
    for (const l of scene.layers) {
      if (!l.transform) {
        l.transform = { position: [0, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] };
        repairedCount++;
      }
    }
  }

  return { fixed, repairedCount };
}

async function generateContactSheet(project: KinetaProject, outputPngPath: string): Promise<void> {
  const cols = 3;
  const rows = 3;
  const tileW = 480;
  const tileH = 270;
  const pad = 12;
  const sheetW = cols * tileW + (cols + 1) * pad;
  const sheetH = rows * tileH + (rows + 1) * pad;
  const sheetRgba = new Uint8Array(sheetW * sheetH * 4);

  for (let i = 0; i < sheetW * sheetH; i++) {
    const idx = i * 4;
    sheetRgba[idx] = 18;
    sheetRgba[idx + 1] = 18;
    sheetRgba[idx + 2] = 20;
    sheetRgba[idx + 3] = 255;
  }

  const totalFrames = getTotalFrameCount(project);
  const ctx = createRenderContext(tileW, tileH);
  const baseDir = process.cwd();

  for (let i = 0; i < 9; i++) {
    const frameIndex = Math.min(totalFrames - 1, Math.floor((i / 8) * (totalFrames - 1)));
    const rendered = renderHeadlessPreviewRgba(project, frameIndex, tileW, 'beauty', { ctx, baseDir });
    const frameRgba = rendered.rgba;
    const col = i % cols;
    const row = Math.floor(i / cols);
    const startX = pad + col * (tileW + pad);
    const startY = pad + row * (tileH + pad);

    for (let ty = 0; ty < tileH; ty++) {
      for (let tx = 0; tx < tileW; tx++) {
        const srcIdx = (ty * tileW + tx) * 4;
        const dstX = startX + tx;
        const dstY = startY + ty;
        const dstIdx = (dstY * sheetW + dstX) * 4;
        sheetRgba[dstIdx + 0] = frameRgba[srcIdx + 0];
        sheetRgba[dstIdx + 1] = frameRgba[srcIdx + 1];
        sheetRgba[dstIdx + 2] = frameRgba[srcIdx + 2];
        sheetRgba[dstIdx + 3] = frameRgba[srcIdx + 3];
      }
    }
  }

  const pngBytes = encodeRgbaToPng(sheetW, sheetH, sheetRgba);
  fs.writeFileSync(path.resolve(REPO_ROOT, outputPngPath), pngBytes);
}

async function main() {
  const args = process.argv.slice(2);
  const cmd = args[0];

  if (!cmd || cmd === 'help' || cmd === '--help') {
    console.log(`
KINETA Headless CLI v1.0.0 (AI-Native Deterministic Motion Engine)
Usage:
  npm run kineta -- validate <scene.json> [--fix]
  npm run kineta -- render <scene.json> --out <output.mp4> [--audio <voice.wav>] [--bgm <bgm.mp3>] [--contact-sheet <review.png>] [--engine auto|rust|node] [--fps <fps>] [--proxy <scale>] [--workers <n|auto>] [--aspect <16:9|9:16|1:1>] [--no-cache] [--preset standard|draft|low-mem]
    `);
    process.exit(0);
  }

  if (cmd === 'validate') {
    const scenePath = args[1];
    const wantFix = args.includes('--fix');
    if (!scenePath) {
      console.error('Error: missing scene JSON path for validation.');
      process.exit(2);
    }
    const abs = path.resolve(REPO_ROOT, scenePath);
    if (!fs.existsSync(abs)) {
      console.error(`Error: scene file not found: ${abs}`);
      process.exit(2);
    }
    try {
      const rawText = fs.readFileSync(abs, 'utf-8');
      let json = JSON.parse(rawText);
      let res = validateKinetaProject(json);

      if (!res.valid && wantFix) {
        const { fixed, repairedCount } = autoFixProject(json);
        json = fixed;
        res = validateKinetaProject(json);
        if (res.valid || repairedCount > 0) {
          fs.writeFileSync(abs, JSON.stringify(json, null, 2), 'utf-8');
          console.log(`[FIXED] Auto-repaired ${repairedCount} schema issues in ${scenePath}.`);
        }
      }

      if (!res.valid) {
        console.error(JSON.stringify({ valid: false, issues: res.issues }, null, 2));
        process.exit(2);
      }
      console.log(`[PASS] Scene is valid: ${scenePath} (0 schema errors)`);
      process.exit(0);
    } catch (err) {
      console.error(`Error parsing/validating scene JSON: ${err instanceof Error ? err.message : err}`);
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
    let bgmPath: string | undefined = undefined;
    let contactSheetPath: string | undefined = undefined;
    let fpsOverride: number | undefined = undefined;
    let proxyScale: number | undefined = undefined;
    let workersArg: number | 'auto' = 'auto';
    let aspectArg: string | undefined = undefined;
    let engineArg: 'auto' | 'rust' | 'node' = 'auto';
    let useCache = true;
    let preset: 'standard' | 'draft' | 'low-mem' = 'standard';

    for (let i = 2; i < args.length; i++) {
      const a = args[i];
      if ((a === '--out' || a === '-o') && args[i + 1]) {
        outputPath = args[i + 1];
        i++;
      } else if (a === '--audio' && args[i + 1]) {
        audioPath = args[i + 1];
        i++;
      } else if (a === '--bgm' && args[i + 1]) {
        bgmPath = args[i + 1];
        i++;
      } else if (a === '--contact-sheet' && args[i + 1]) {
        contactSheetPath = args[i + 1];
        i++;
      } else if (a === '--fps' && args[i + 1]) {
        fpsOverride = Number(args[i + 1]);
        i++;
      } else if (a === '--proxy' && args[i + 1]) {
        proxyScale = Number(args[i + 1]);
        i++;
      } else if (a === '--workers' && args[i + 1]) {
        const val = args[i + 1];
        workersArg = val === 'auto' ? 'auto' : Math.max(1, Number(val) || 1);
        i++;
      } else if (a === '--aspect' && args[i + 1]) {
        aspectArg = args[i + 1];
        i++;
      } else if (a === '--engine' && args[i + 1]) {
        const e = args[i + 1].toLowerCase();
        if (e === 'rust' || e === 'node' || e === 'auto') {
          engineArg = e;
        }
        i++;
      } else if (a === '--no-cache') {
        useCache = false;
      } else if (a === '--preset' && args[i + 1]) {
        const p = args[i + 1];
        preset = p === 'draft' || p === 'low-mem' ? p : 'standard';
        i++;
      }
    }

    const abs = path.resolve(REPO_ROOT, scenePath);
    if (!fs.existsSync(abs)) {
      console.error(`Error: scene file not found: ${abs}`);
      process.exit(4);
    }

    if (useCache) {
      pruneCacheDir(path.resolve(REPO_ROOT, '.kineta-cache'));
    }

    try {
      const json = JSON.parse(fs.readFileSync(abs, 'utf-8')) as KinetaProject;

      if (aspectArg) {
        if (aspectArg === '9:16') {
          json.canvas.width = 1080;
          json.canvas.height = 1920;
        } else if (aspectArg === '1:1') {
          json.canvas.width = 1080;
          json.canvas.height = 1080;
        } else if (aspectArg === '16:9') {
          json.canvas.width = 1920;
          json.canvas.height = 1080;
        }
      }

      const res = validateKinetaProject(json);
      if (!res.valid) {
        console.error(`Error: scene validation failed before render:`, JSON.stringify(res.issues, null, 2));
        process.exit(2);
      }

      if (audioPath) {
        const absAudio = path.resolve(REPO_ROOT, audioPath);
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

      if (bgmPath) {
        const absBgm = path.resolve(REPO_ROOT, bgmPath);
        if (fs.existsSync(absBgm)) {
          json.audioTracks = [
            ...(json.audioTracks ?? []),
            {
              id: 'cli_bgm_1',
              src: absBgm,
              startSec: 0,
              volume: 0.35,
              duckUnderTrackId: audioPath ? 'cli_audio_1' : undefined,
              duckDb: -14,
            },
          ];
        }
      }

      if (contactSheetPath) {
        console.log(`[KINETA CLI] Generating visual self-review contact sheet -> ${contactSheetPath}...`);
        await generateContactSheet(json, contactSheetPath);
      }

      // Check Rust core binary availability for auto routing
      const rustBinCandidates = [
        path.resolve(REPO_ROOT, 'crates/kineta-core/target/release/kineta'),
        path.resolve(REPO_ROOT, 'crates/kineta-core/target/release/kineta-core'),
        path.resolve(REPO_ROOT, 'target/release/kineta'),
        path.resolve(REPO_ROOT, 'bin/kineta'),
      ];
      const rustBinPath = rustBinCandidates.find((p) => fs.existsSync(p) && fs.statSync(p).isFile());
      const useRustEngine = engineArg === 'rust' || (engineArg === 'auto' && Boolean(rustBinPath));

      if (useRustEngine && rustBinPath) {
        console.log(`[KINETA CLI] Engine: Rust Core (${rustBinPath}) -> ${scenePath} -> ${outputPath}`);
        const rustArgs = [
          'render',
          scenePath,
          '-o',
          outputPath,
          '--backend',
          'auto',
          '--preset',
          preset === 'draft' ? 'low-mem' : preset,
          ...(proxyScale ? ['--proxy', String(proxyScale)] : []),
          ...(fpsOverride ? ['--fps-override', String(fpsOverride)] : []),
          ...(useCache ? [] : ['--no-cache']),
          '--json',
        ];
        const { stdout } = await execFileAsync(rustBinPath, rustArgs, { cwd: REPO_ROOT });
        console.log(`[PASS] Rust Core render summary:`, stdout.trim());
        process.exit(0);
      } else if (engineArg === 'rust' && !rustBinPath) {
        console.error(`Error: requested Rust engine but binary not found. Build via: cargo build --release --manifest-path crates/kineta-core/Cargo.toml`);
        process.exit(4);
      }

      const effectiveWorkers =
        workersArg === 'auto' ? Math.max(1, os.cpus().length - 1) : workersArg;

      console.log(`[KINETA CLI] Engine: Node Worker Pool (workers=${effectiveWorkers}, aspect=${json.canvas.width}x${json.canvas.height}) -> ${scenePath} -> ${outputPath}`);
      const summary = await renderVideoNodeFfmpeg(json, path.dirname(abs), outputPath, {
        preset: preset === 'draft' ? 'low-mem' : preset,
        proxyScale,
        fpsOverride,
        workers: effectiveWorkers,
        useCache,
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
