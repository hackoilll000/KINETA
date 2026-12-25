import { evaluateSceneFrame, getTotalFrameCount, type KinetaProject } from '@kineta/schema';
import { KinetaRenderer } from './renderer';
import type { RenderBackend } from './wgslShaders';
import type { KinetaWorkerPool } from './workerPool';

export interface BenchmarkResult {
  width: number;
  height: number;
  frames: number;
  beforeFps: number;
  beforeAvgMs: number;
  afterFps: number;
  afterAvgMs: number;
  speedup: number;
  cacheHitRate: number;
  activeWorkers: number;
  usingWorkers: boolean;
  backendUsed: 'webgpu' | 'webgl2' | 'cpu';
  evalPrefetchMs: number;
}

function yieldToUi(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame !== 'undefined') {
      requestAnimationFrame(() => resolve());
    } else {
      resolve();
    }
  });
}

/**
 * Runs a real 1920x1080 stress-test benchmark comparing:
 * - Before: uncached synchronous main-thread evaluation + redrawing every layer
 * - After: worker-pool prefetched evaluation + zero-alloc typed buffers + dirty-layer cache
 */
export async function run1080pStressBenchmark(
  project: KinetaProject,
  workerPool: KinetaWorkerPool,
  backend: RenderBackend,
  onProgress?: (label: string) => void
): Promise<BenchmarkResult> {
  const width = 1920;
  const height = 1080;
  const benchProject: KinetaProject = structuredClone(project);
  benchProject.canvas.width = width;
  benchProject.canvas.height = height;

  const totalFrames = Math.max(1, getTotalFrameCount(benchProject));
  const frameCount = Math.min(12, Math.max(6, totalFrames));
  const sampleFrames: number[] = [];
  for (let i = 0; i < frameCount; i++) {
    // Repeat a short window twice so static/unchanged layers realistically exercise dirty caching
    const offset = i % Math.min(4, frameCount);
    sampleFrames.push(Math.min(totalFrames - 1, Math.floor((offset / 4) * totalFrames)));
  }

  const canvasA = document.createElement('canvas');
  canvasA.width = width;
  canvasA.height = height;
  const rendererA = new KinetaRenderer(canvasA, { preserveDrawingBuffer: true });

  const canvasB = document.createElement('canvas');
  canvasB.width = width;
  canvasB.height = height;
  const rendererB = new KinetaRenderer(canvasB, { preserveDrawingBuffer: true });

  let backendUsed: 'webgpu' | 'webgl2' | 'cpu' = 'cpu';

  try {
    // --- Pass A: Baseline (uncached sync main-thread eval + layer cache disabled) ---
    onProgress?.('Measuring baseline (sync, uncached)...');
    let beforeTotalMs = 0;
    for (let i = 0; i < sampleFrames.length; i++) {
      const f = sampleFrames[i];
      const t0 = performance.now();
      const evaluated = evaluateSceneFrame(benchProject, f);
      const evalMs = performance.now() - t0;
      const stats = rendererA.renderFrame(benchProject, f, {
        backend,
        showSafeFrames: false,
        showDepthGrid: false,
        evaluated,
        evalTimeMs: evalMs,
        workerEvaluated: false,
        disableLayerCache: true,
      });
      beforeTotalMs += performance.now() - t0;
      backendUsed = stats.backendUsed;
      if (i % 2 === 1) await yieldToUi();
    }

    // --- Pass B: Optimized (worker pool parallel prefetch + dirty-layer cache) ---
    onProgress?.('Measuring optimized (workers + cache)...');
    workerPool.clearCache();
    const tPrefetch0 = performance.now();
    const prefetched = await workerPool.prefetchFrames(benchProject, sampleFrames);
    const evalPrefetchMs = performance.now() - tPrefetch0;

    let drawTotalMs = 0;
    let lastCacheHitRate = 0;
    for (let i = 0; i < sampleFrames.length; i++) {
      const f = sampleFrames[i];
      const t0 = performance.now();
      const stats = rendererB.renderFrame(benchProject, f, {
        backend,
        showSafeFrames: false,
        showDepthGrid: false,
        evaluated: prefetched[i],
        evalTimeMs: evalPrefetchMs / sampleFrames.length,
        workerEvaluated: workerPool.isUsingWorkers(),
        disableLayerCache: false,
      });
      drawTotalMs += performance.now() - t0;
      backendUsed = stats.backendUsed;
      lastCacheHitRate = stats.cacheHitRate;
      if (i % 2 === 1) await yieldToUi();
    }

    const beforeAvgMs = beforeTotalMs / sampleFrames.length;
    const afterTotalMs = drawTotalMs + evalPrefetchMs;
    const afterAvgMs = Math.max(0.05, afterTotalMs / sampleFrames.length);
    const beforeFps = beforeAvgMs > 0 ? 1000 / beforeAvgMs : 0;
    const afterFps = 1000 / afterAvgMs;
    const speedup = beforeAvgMs / afterAvgMs;

    return {
      width,
      height,
      frames: sampleFrames.length,
      beforeFps,
      beforeAvgMs,
      afterFps,
      afterAvgMs,
      speedup,
      cacheHitRate: lastCacheHitRate,
      activeWorkers: workerPool.getWorkerCount(),
      usingWorkers: workerPool.isUsingWorkers(),
      backendUsed,
      evalPrefetchMs,
    };
  } finally {
    rendererA.dispose();
    rendererB.dispose();
  }
}
