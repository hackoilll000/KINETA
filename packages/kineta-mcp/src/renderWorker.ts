import { parentPort, workerData } from 'node:worker_threads';
import type { BakedPhysicsTimeline } from '@kineta/physics';
import {
  type AudioFrameFeatures,
  evaluateSceneFrame,
  type KinetaProject,
  type RenderPassMode,
} from '@kineta/schema';
import { computeFrameCacheHash, FrameCache } from './frameCache';
import {
  createRenderContext,
  renderHeadlessPreviewRgba,
} from './headlessRenderer';

export interface RenderWorkerInitData {
  project: KinetaProject;
  renderWidth: number;
  renderHeight: number;
  proxyScale: number;
  renderPass: RenderPassMode;
  baseDir: string;
  projectCacheId: string;
  cacheDir?: string;
  bakedPhysics?: BakedPhysicsTimeline;
  assetFingerprints?: Record<string, string>;
  audioFeaturesByTrack?: Record<string, AudioFrameFeatures>;
}

export interface RenderWorkerRequest {
  type: 'render' | 'shutdown';
  jobId?: number;
  frameIndex?: number;
}

export interface RenderWorkerResponse {
  jobId: number;
  frameIndex: number;
  cacheHit: boolean;
  rgba: Uint8Array;
}

if (parentPort && workerData) {
  const init = workerData as RenderWorkerInitData;
  const ctx = createRenderContext(init.renderWidth, init.renderHeight);
  const frameCache = init.cacheDir ? new FrameCache(init.cacheDir) : null;
  const expectedBytes = ctx.width * ctx.height * 4;

  parentPort.on('message', (msg: RenderWorkerRequest) => {
    if (msg.type === 'shutdown') {
      process.exit(0);
    }
    if (msg.type !== 'render' || typeof msg.frameIndex !== 'number' || typeof msg.jobId !== 'number') {
      return;
    }

    const frameIndex = msg.frameIndex;
    const jobId = msg.jobId;

    const evalOpts = {
      bakedPhysicsTimeline: init.bakedPhysics,
      audioFeaturesByTrack: init.audioFeaturesByTrack,
    };

    let outRgba: Uint8Array | null = null;
    let cacheHit = false;

    if (frameCache) {
      const evaluated = evaluateSceneFrame(init.project, frameIndex, evalOpts);
      const frameHash = computeFrameCacheHash(evaluated, {
        renderPass: init.renderPass,
        proxyScale: init.proxyScale,
        width: ctx.width,
        height: ctx.height,
        assetFingerprints: init.assetFingerprints,
      });
      const cached = frameCache.get(init.projectCacheId, frameHash, expectedBytes);
      if (cached) {
        outRgba = new Uint8Array(cached.buffer, cached.byteOffset, cached.byteLength).slice();
        cacheHit = true;
      } else {
        const res = renderHeadlessPreviewRgba(
          init.project,
          frameIndex,
          ctx.width,
          init.renderPass,
          {
            ctx,
            baseDir: init.baseDir,
            bakedPhysicsTimeline: init.bakedPhysics,
            audioFeaturesByTrack: init.audioFeaturesByTrack,
          }
        );
        frameCache.put(
          init.projectCacheId,
          frameHash,
          new Uint8ClampedArray(res.rgba.buffer, res.rgba.byteOffset, res.rgba.byteLength)
        );
        // Copy out before transferring ownership so ctx.rgba remains reusable
        outRgba = res.rgba.slice();
      }
    } else {
      const res = renderHeadlessPreviewRgba(
        init.project,
        frameIndex,
        ctx.width,
        init.renderPass,
        {
          ctx,
          baseDir: init.baseDir,
          bakedPhysicsTimeline: init.bakedPhysics,
          audioFeaturesByTrack: init.audioFeaturesByTrack,
        }
      );
      outRgba = res.rgba.slice();
    }

    const reply: RenderWorkerResponse = {
      jobId,
      frameIndex,
      cacheHit,
      rgba: outRgba,
    };
    parentPort?.postMessage(reply, [outRgba.buffer as ArrayBuffer]);
  });
}
