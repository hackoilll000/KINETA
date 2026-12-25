import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { bakePhysicsTimeline } from '@kineta/physics';
import type { KinetaProject } from '@kineta/schema';
import {
  createRenderContext,
  renderHeadlessPreviewRgba,
} from '../packages/kineta-mcp/src/headlessRenderer';
import type {
  RenderWorkerInitData,
  RenderWorkerRequest,
  RenderWorkerResponse,
} from '../packages/kineta-mcp/src/renderWorker';

function peakRssMb(): number {
  return Number((process.memoryUsage().rss / (1024 * 1024)).toFixed(1));
}

async function runWorkerPoolFrames(
  project: KinetaProject,
  frameCount: number,
  width: number,
  workersCount: number,
  sampleSet: Set<number>
): Promise<{ elapsedMs: number; sampleHashes: Map<number, string> }> {
  const height = Math.max(
    64,
    Math.round((width * (project.canvas.height / Math.max(1, project.canvas.width))) / 2) * 2
  );
  const bakedPhysics = project.physics?.enabled
    ? bakePhysicsTimeline(project, frameCount)
    : undefined;

  const initData: RenderWorkerInitData = {
    project,
    renderWidth: width,
    renderHeight: height,
    proxyScale: width / Math.max(1, project.canvas.width),
    renderPass: 'beauty',
    baseDir: process.cwd(),
    projectCacheId: 'bench-render',
    bakedPhysics,
  };

  const workerScript = path.resolve(process.cwd(), 'packages/kineta-mcp/src/renderWorker.ts');
  const execArgv = process.execArgv.filter(
    (arg) => arg !== '-e' && arg !== '--eval' && arg !== '-p' && arg !== '--print'
  );
  const workers = Array.from({ length: workersCount }, () =>
    new Worker(workerScript, { workerData: initData, execArgv })
  );

  const sampleHashes = new Map<number, string>();
  const t0 = performance.now();

  await new Promise<void>((resolve, reject) => {
    let nextFrame = 0;
    let doneCount = 0;

    const cleanup = () => {
      for (const w of workers) {
        try {
          w.postMessage({ type: 'shutdown' } satisfies RenderWorkerRequest);
        } catch {
          // ignore
        }
        void w.terminate();
      }
    };

    const dispatch = (w: Worker) => {
      if (nextFrame >= frameCount) return;
      const f = nextFrame++;
      w.postMessage({ type: 'render', jobId: f, frameIndex: f } satisfies RenderWorkerRequest);
    };

    for (const w of workers) {
      w.on('message', (msg: RenderWorkerResponse) => {
        if (sampleSet.has(msg.frameIndex)) {
          sampleHashes.set(
            msg.frameIndex,
            crypto.createHash('sha256').update(msg.rgba).digest('hex').slice(0, 16)
          );
        }
        doneCount++;
        if (doneCount >= frameCount) {
          cleanup();
          resolve();
        } else {
          dispatch(w);
        }
      });
      w.on('error', (err) => {
        cleanup();
        reject(err);
      });
      dispatch(w);
    }
  });

  return { elapsedMs: performance.now() - t0, sampleHashes };
}

async function main(): Promise<void> {
  const scenePath = path.resolve(process.cwd(), 'examples/cinema-v1-showcase.kineta.json');
  const baseProject = JSON.parse(fs.readFileSync(scenePath, 'utf-8')) as KinetaProject;
  const project: KinetaProject = {
    ...baseProject,
    canvas: { ...baseProject.canvas, fps: 30, durationSeconds: 10 },
  };
  const totalFrames = 300;
  const width = 480;
  const height = Math.max(
    64,
    Math.round((width * (project.canvas.height / Math.max(1, project.canvas.width))) / 2) * 2
  );
  const sampleFrames = new Set([0, 48, 96, 180, 299]);
  const singleHashes = new Map<number, string>();

  const ctx = createRenderContext(width, height);
  const bakedPhysics = project.physics?.enabled
    ? bakePhysicsTimeline(project, totalFrames)
    : undefined;

  const tSingleStart = performance.now();
  for (let f = 0; f < totalFrames; f++) {
    const res = renderHeadlessPreviewRgba(project, f, width, 'beauty', {
      ctx,
      bakedPhysicsTimeline: bakedPhysics,
    });
    if (sampleFrames.has(f)) {
      singleHashes.set(f, crypto.createHash('sha256').update(res.rgba).digest('hex').slice(0, 16));
    }
  }
  const singleMs = performance.now() - tSingleStart;
  const singleFps = totalFrames / (singleMs / 1000);

  const workerCount = Math.max(2, Math.min(8, os.cpus().length - 1));
  const multi = await runWorkerPoolFrames(project, totalFrames, width, workerCount, sampleFrames);
  const multiFps = totalFrames / (multi.elapsedMs / 1000);
  const speedup = singleMs / Math.max(1, multi.elapsedMs);

  for (const f of sampleFrames) {
    assert.equal(
      singleHashes.get(f),
      multi.sampleHashes.get(f),
      `Determinism parity mismatch at frame ${f}`
    );
  }

  console.log(
    JSON.stringify(
      {
        benchmark: 'kineta-render-300f',
        resolution: `${width}x${height}`,
        frames: totalFrames,
        singleWorkerMs: Number(singleMs.toFixed(1)),
        singleWorkerFps: Number(singleFps.toFixed(2)),
        workers: workerCount,
        multiWorkerMs: Number(multi.elapsedMs.toFixed(1)),
        multiWorkerFps: Number(multiFps.toFixed(2)),
        speedup: `${speedup.toFixed(2)}x`,
        peakRssMb: peakRssMb(),
        sampleParityVerified: [...sampleFrames],
      },
      null,
      2
    )
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
