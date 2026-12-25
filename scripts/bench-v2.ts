import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { bakePhysicsTimeline } from '@kineta/physics';
import { evaluateSceneFrame, type KinetaProject } from '@kineta/schema';
import {
  computeFrameCacheHash,
  computeProjectCacheId,
  FrameCache,
} from '../packages/kineta-mcp/src/frameCache';
import {
  createRenderContext,
  renderHeadlessPreviewRgba,
} from '../packages/kineta-mcp/src/headlessRenderer';

function peakRssMb(): number {
  return Number((process.memoryUsage().rss / (1024 * 1024)).toFixed(1));
}

function benchResolution(
  baseProject: KinetaProject,
  width: number,
  height: number,
  framesCount: number,
  cacheRoot: string
): Record<string, unknown> {
  const proj: KinetaProject = {
    ...structuredClone(baseProject),
    canvas: { ...baseProject.canvas, width, height },
  };
  const projCacheId = computeProjectCacheId(proj);
  const cache = new FrameCache(cacheRoot);
  const ctx = createRenderContext(width, height);
  const baked = proj.physics?.enabled ? bakePhysicsTimeline(proj, framesCount) : undefined;
  const expectedBytes = width * height * 4;

  // Cold beauty pass (populates FrameCache)
  const tColdStart = performance.now();
  for (let f = 0; f < framesCount; f++) {
    const ev = evaluateSceneFrame(proj, f, { bakedPhysicsTimeline: baked });
    const fhash = computeFrameCacheHash(ev, { renderPass: 'beauty', width, height });
    const res = renderHeadlessPreviewRgba(proj, f, width, 'beauty', {
      ctx,
      bakedPhysicsTimeline: baked,
    });
    cache.put(
      projCacheId,
      fhash,
      new Uint8ClampedArray(res.rgba.buffer, res.rgba.byteOffset, res.rgba.byteLength)
    );
  }
  const coldMs = performance.now() - tColdStart;

  // Warm FrameCache replay
  const tWarmStart = performance.now();
  let hits = 0;
  for (let f = 0; f < framesCount; f++) {
    const ev = evaluateSceneFrame(proj, f, { bakedPhysicsTimeline: baked });
    const fhash = computeFrameCacheHash(ev, { renderPass: 'beauty', width, height });
    const hit = cache.get(projCacheId, fhash, expectedBytes);
    assert.ok(hit, `Expected warm cache hit at frame ${f}`);
    hits++;
  }
  const warmMs = performance.now() - tWarmStart;

  // Half-res SSAO + DoF pass overhead
  const ssaoProj = structuredClone(proj);
  ssaoProj.environment = {
    ...(ssaoProj.environment ?? {}),
    ssao: { enabled: true, radius: 18, intensity: 0.65, bias: 4, samples: 8, seed: 1337 },
  };
  ssaoProj.depthOfField = { enabled: true, focalDistance: 460, aperture: 0.45, maxBlur: 5 };
  const tPostStart = performance.now();
  for (let f = 0; f < framesCount; f++) {
    renderHeadlessPreviewRgba(ssaoProj, f, width, 'beauty', {
      ctx,
      bakedPhysicsTimeline: baked,
    });
  }
  const ssaoDofMs = performance.now() - tPostStart;

  return {
    resolution: `${width}x${height}`,
    frames: framesCount,
    coldMs: Number(coldMs.toFixed(1)),
    coldFps: Number((framesCount / (coldMs / 1000)).toFixed(2)),
    warmCacheHits: hits,
    warmMs: Number(warmMs.toFixed(1)),
    warmFps: Number((framesCount / (warmMs / 1000)).toFixed(2)),
    ssaoPlusDofMs: Number(ssaoDofMs.toFixed(1)),
    ssaoPlusDofOverheadPct: Number((((ssaoDofMs - coldMs) / Math.max(1, coldMs)) * 100).toFixed(1)),
    peakRssMb: peakRssMb(),
  };
}

async function main(): Promise<void> {
  const scenePath = path.resolve(process.cwd(), 'examples/cinema-v1-showcase.kineta.json');
  const baseProject = JSON.parse(fs.readFileSync(scenePath, 'utf-8')) as KinetaProject;
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'kineta-bench-v2-'));

  try {
    const vertical = benchResolution(baseProject, 720, 1280, 12, tmpCache);
    const fullHd = benchResolution(baseProject, 1920, 1080, 8, tmpCache);
    console.log(
      JSON.stringify(
        {
          benchmark: 'kineta-v2-studio-turbo',
          profiles: [vertical, fullHd],
          peakRssMb: peakRssMb(),
        },
        null,
        2
      )
    );
  } finally {
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
