import { mulberry32 } from '@kineta/physics';
import {
  evaluateSceneFrame,
  type EvaluatedBoneState,
  type EvaluatedCamera,
  type EvaluatedCaptionState,
  type EvaluatedFrame,
  type EvaluatedLayer,
  type EvaluatedVolumeVoxel,
  type FogConfig,
  type KinetaProject,
  type Layer25D,
  type Layer27D,
  type Layer2D,
  type Layer3D,
  type ParticleLayer,
  type PostProcessConfig,
  type RenderPassMode,
  type Vec3,
} from '@kineta/schema';
import { render3DMeshSoftware } from './cpuFallback';
import {
  mat4LookAtInto,
  mat4MultiplyInto,
  mat4PerspectiveInto,
  projectWorldPoint,
  type Mat4,
} from './math3d';
import { computeStickmanGeometry } from './stickman27d';
import {
  morphSvgPolylines,
  parseSvgPathToPolylines,
  trimSvgPolylines,
  type SvgPolyline,
} from './svgPaths';
import { parseHexColorRgb, WebGL2MeshPipeline } from './webgl2Pipeline';
import { WebGPUMeshPipeline } from './webgpuPipeline';
import type { RenderBackend } from './wgslShaders';

export interface RenderOptions {
  backend?: RenderBackend;
  renderPass?: RenderPassMode;
  showSafeFrames?: boolean;
  showDepthGrid?: boolean;
  cameraOrbitOffset?: [number, number];
  cameraZoomScale?: number;
  /** Optional pre-evaluated frame produced off the main thread by KinetaWorkerPool. */
  evaluated?: EvaluatedFrame;
  /** Time spent evaluating this frame (ms), used for HUD breakdown. */
  evalTimeMs?: number;
  /** True when the supplied evaluated frame originated from a Web Worker. */
  workerEvaluated?: boolean;
  /** Disable dirty-flag layer caching (used for baseline benchmarking). */
  disableLayerCache?: boolean;
}

export interface RenderStats {
  frameIndex: number;
  timeSec: number;
  contentHash: string;
  renderTimeMs: number;
  evalTimeMs: number;
  drawTimeMs: number;
  activeLayerCount: number;
  backendUsed: 'webgpu' | 'webgl2' | 'cpu';
  gpuAccelerated: boolean;
  workerEvaluated: boolean;
  cacheHits: number;
  cacheMisses: number;
  cacheHitRate: number;
  evaluated: EvaluatedFrame;
}

interface LayerCacheEntry {
  key: string;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  lastUsedTick: number;
}

const MAX_LAYER_CACHE_ENTRIES = 24;
const ACES_LUT_SIZE = 4096;
const ACES_LUT_MAX_INPUT = 8.0;

function fnv1aUpdate(h: number, str: string): number {
  let hash = h >>> 0;
  for (let i = 0; i < str.length; i++) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

function hashNum(h: number, n: number): number {
  const rounded = Math.round(n * 100);
  let hash = h ^ (rounded & 0xffff);
  hash = Math.imul(hash, 0x01000193) >>> 0;
  hash ^= (rounded >>> 16) & 0xffff;
  return Math.imul(hash, 0x01000193) >>> 0;
}

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

function acesToneMapChannel(x: number): number {
  const a = 2.51;
  const b = 0.03;
  const c = 2.43;
  const d = 0.59;
  const e = 0.14;
  return Math.max(0, Math.min(1, (x * (a * x + b)) / (x * (c * x + d) + e)));
}

export class KinetaRenderer {
  private targetCanvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private backdropCanvas: HTMLCanvasElement;
  private backdropCtx: CanvasRenderingContext2D;
  private bloomCanvas: HTMLCanvasElement;
  private bloomCtx: CanvasRenderingContext2D;
  private workCanvas: HTMLCanvasElement;
  private workCtx: CanvasRenderingContext2D;
  private maskCanvas: HTMLCanvasElement;
  private maskCtx: CanvasRenderingContext2D;
  private webgpuPipeline: WebGPUMeshPipeline;
  private webglPipeline: WebGL2MeshPipeline;

  // Phase 2: Pre-allocated zero-GC scratch buffers & lookup tables
  private readonly projMat = new Float32Array(16);
  private readonly viewMat = new Float32Array(16);
  private readonly viewProjMat = new Float32Array(16);
  private readonly reflProjMat = new Float32Array(16);
  private readonly reflViewMat = new Float32Array(16);
  private readonly reflViewProjMat = new Float32Array(16);
  private readonly acesLut = new Float32Array(ACES_LUT_SIZE);
  private godRaysImageData: ImageData | null = null;
  private bloomScratchBytes = new Uint8ClampedArray(0);
  private postProcessCaCopy = new Uint8ClampedArray(0);
  private readonly svgPathCache = new Map<string, SvgPolyline[]>();
  private readonly glyphWidthScratch: number[] = [];

  // Phase 2: Dirty-flag per-layer offscreen cache
  private readonly layerCache = new Map<string, LayerCacheEntry>();
  private cacheTick = 0;
  private totalCacheHits = 0;
  private totalCacheMisses = 0;

  constructor(
    canvas: HTMLCanvasElement,
    options: { preserveDrawingBuffer?: boolean } = {}
  ) {
    this.targetCanvas = canvas;
    const ctx = canvas.getContext('2d', {
      willReadFrequently: options.preserveDrawingBuffer ?? false,
    });
    if (!ctx) {
      throw new Error('KINETA: Unable to acquire 2D compositing context.');
    }
    this.ctx = ctx;

    this.backdropCanvas = document.createElement('canvas');
    const bCtx = this.backdropCanvas.getContext('2d');
    if (!bCtx) {
      throw new Error('KINETA: Unable to acquire offscreen backdrop context.');
    }
    this.backdropCtx = bCtx;

    this.bloomCanvas = document.createElement('canvas');
    const blCtx = this.bloomCanvas.getContext('2d', { willReadFrequently: true });
    if (!blCtx) {
      throw new Error('KINETA: Unable to acquire offscreen bloom context.');
    }
    this.bloomCtx = blCtx;

    this.workCanvas = document.createElement('canvas');
    const wCtx = this.workCanvas.getContext('2d', { willReadFrequently: true });
    if (!wCtx) {
      throw new Error('KINETA: Unable to acquire offscreen layer work context.');
    }
    this.workCtx = wCtx;

    this.maskCanvas = document.createElement('canvas');
    const mCtx = this.maskCanvas.getContext('2d', { willReadFrequently: true });
    if (!mCtx) {
      throw new Error('KINETA: Unable to acquire offscreen mask context.');
    }
    this.maskCtx = mCtx;

    this.webgpuPipeline = new WebGPUMeshPipeline();
    this.webglPipeline = new WebGL2MeshPipeline({
      preserveDrawingBuffer: options.preserveDrawingBuffer ?? false,
    });

    // Precompute ACES Filmic tone-mapping LUT once (eliminates millions of divisions per 1080p frame)
    for (let i = 0; i < ACES_LUT_SIZE; i++) {
      const x = (i / (ACES_LUT_SIZE - 1)) * ACES_LUT_MAX_INPUT;
      this.acesLut[i] = acesToneMapChannel(x);
    }
  }

  public invalidateLayerCache(): void {
    this.layerCache.clear();
  }

  public getCacheStats(): { hits: number; misses: number; hitRate: number; entries: number } {
    const total = this.totalCacheHits + this.totalCacheMisses;
    return {
      hits: this.totalCacheHits,
      misses: this.totalCacheMisses,
      hitRate: total > 0 ? (this.totalCacheHits / total) * 100 : 0,
      entries: this.layerCache.size,
    };
  }

  public renderFrame(
    project: KinetaProject,
    frameIndex: number,
    options: RenderOptions = {}
  ): RenderStats {
    const t0 = performance.now();
    const evalT0 = t0;
    const evaluated = options.evaluated ?? evaluateSceneFrame(project, frameIndex);
    const evalTimeMs = options.evalTimeMs ?? performance.now() - evalT0;
    const drawT0 = performance.now();
    const { width, height, fps } = evaluated;
    const renderPass: RenderPassMode = options.renderPass ?? 'beauty';

    if (this.targetCanvas.width !== width || this.targetCanvas.height !== height) {
      this.targetCanvas.width = width;
      this.targetCanvas.height = height;
      this.layerCache.clear();
    }

    const camera = { ...evaluated.camera };
    if (options.cameraOrbitOffset || (options.cameraZoomScale && options.cameraZoomScale !== 1)) {
      const [yawDeg, pitchDeg] = options.cameraOrbitOffset ?? [0, 0];
      const zoom = options.cameraZoomScale ?? 1;
      const dx = camera.position[0] - camera.target[0];
      const dy = camera.position[1] - camera.target[1];
      const dz = camera.position[2] - camera.target[2];
      const dist = Math.hypot(dx, dy, dz) * zoom;
      const baseYaw = Math.atan2(dx, dz);
      const basePitch = Math.asin(Math.max(-0.98, Math.min(0.98, dy / Math.max(1, Math.hypot(dx, dy, dz)))));
      const yaw = baseYaw + (yawDeg * Math.PI) / 180;
      const pitch = Math.max(-1.2, Math.min(1.2, basePitch + (pitchDeg * Math.PI) / 180));
      camera.position = [
        camera.target[0] + dist * Math.cos(pitch) * Math.sin(yaw),
        camera.target[1] + dist * Math.sin(pitch),
        camera.target[2] + dist * Math.cos(pitch) * Math.cos(yaw),
      ];
    }

    const aspect = width / Math.max(1, height);
    mat4PerspectiveInto(this.projMat, camera.fov, aspect, camera.near, camera.far);
    mat4LookAtInto(this.viewMat, camera.position, camera.target);
    const viewProj = mat4MultiplyInto(this.viewProjMat, this.projMat, this.viewMat);

    const ctx = this.ctx;
    ctx.save();
    ctx.clearRect(0, 0, width, height);

    const { skyTopColor, skyBottomColor, fog, bloom, godRays, reflections, postProcess } =
      evaluated.environment;

    if (renderPass !== 'beauty') {
      ctx.fillStyle = renderPass === 'silhouette' ? '#000000' : '#0B0C10';
      ctx.fillRect(0, 0, width, height);
    } else if (skyTopColor !== skyBottomColor) {
      const skyGrad = ctx.createLinearGradient(0, 0, 0, height);
      skyGrad.addColorStop(0, skyTopColor);
      skyGrad.addColorStop(1, skyBottomColor);
      ctx.fillStyle = skyGrad;
      ctx.fillRect(0, 0, width, height);
    } else {
      ctx.fillStyle = evaluated.backgroundColor || '#121214';
      ctx.fillRect(0, 0, width, height);
    }

    if (renderPass === 'beauty') {
      const grad = ctx.createRadialGradient(
        width * 0.5,
        height * 0.45,
        Math.min(width, height) * 0.08,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.75
      );
      grad.addColorStop(0, 'rgba(226, 228, 233, 0.045)');
      grad.addColorStop(1, 'rgba(0, 0, 0, 0.28)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, width, height);
    }

    if (options.showDepthGrid && renderPass === 'beauty') {
      this.drawDepthGrid(ctx, viewProj, width, height, project.physics?.floorY ?? -220);
    }

    const requestedBackend = options.backend ?? 'auto';
    const canWebGPU = this.webgpuPipeline.isAvailable();
    const canWebGL2 = this.webglPipeline.isAvailable();

    const backendUsed: RenderStats['backendUsed'] =
      requestedBackend === 'cpu'
        ? 'cpu'
        : (requestedBackend === 'auto' || requestedBackend === 'webgpu') && canWebGPU && renderPass === 'beauty'
          ? 'webgpu'
          : canWebGL2
            ? 'webgl2'
            : 'cpu';

    if (backendUsed === 'webgl2') {
      this.webglPipeline.prepareShadowPass(evaluated.layers, evaluated.lights, frameIndex, fps);
    }

    const defaultFloorY = project.physics?.floorY ?? -160;

    // Planar mirror / water reflections pass before foreground draw
    if (reflections.enabled && reflections.intensity > 0.01 && renderPass === 'beauty') {
      this.renderPlanarReflections(
        ctx,
        width,
        height,
        camera,
        viewProj,
        evaluated,
        reflections.planeY ?? defaultFloorY,
        reflections.intensity,
        reflections.roughness ?? 0.15,
        backendUsed,
        frameIndex,
        fps,
        fog
      );
    }

    const layerById = new Map<string, EvaluatedLayer>();
    for (const l of evaluated.layers) layerById.set(l.id, l);

    const drawLayerOnto = (targetCtx: CanvasRenderingContext2D, evLayer: EvaluatedLayer) => {
      const dofBlur = this.computeDofBlur(camera, evLayer.cameraDistance);
      const totalBlur = evLayer.blur + dofBlur;

      targetCtx.save();
      if (totalBlur > 0.25) {
        targetCtx.filter = `blur(${totalBlur.toFixed(1)}px)`;
      }
      const bm = evLayer.layer.blendMode;
      if (bm === 'add') targetCtx.globalCompositeOperation = 'lighter';
      else if (bm === 'screen') targetCtx.globalCompositeOperation = 'screen';
      else if (bm === 'multiply') targetCtx.globalCompositeOperation = 'multiply';

      if (evLayer.kind === '3d') {
        if (evLayer.layer.castGroundShadow && renderPass === 'beauty') {
          this.draw3DGroundShadow(
            targetCtx,
            viewProj,
            width,
            height,
            evLayer,
            evLayer.layer.groundY ?? defaultFloorY
          );
        }
        if (backendUsed === 'webgpu') {
          const gpuCanvas = this.webgpuPipeline.renderSingleMesh(
            width,
            height,
            camera,
            evaluated.lights,
            evLayer,
            fog,
            frameIndex,
            fps
          );
          if (gpuCanvas) {
            targetCtx.drawImage(gpuCanvas, 0, 0, width, height);
          } else {
            render3DMeshSoftware(
              targetCtx,
              width,
              height,
              camera,
              evaluated.lights,
              evLayer,
              fog,
              frameIndex,
              fps,
              renderPass
            );
          }
        } else if (backendUsed === 'webgl2') {
          const glCanvas = this.webglPipeline.renderSingleMesh(
            width,
            height,
            camera,
            evaluated.lights,
            evLayer,
            fog,
            frameIndex,
            fps,
            renderPass
          );
          if (glCanvas) {
            targetCtx.drawImage(glCanvas, 0, 0, width, height);
          } else {
            render3DMeshSoftware(
              targetCtx,
              width,
              height,
              camera,
              evaluated.lights,
              evLayer,
              fog,
              frameIndex,
              fps,
              renderPass
            );
          }
        } else {
          render3DMeshSoftware(
            targetCtx,
            width,
            height,
            camera,
            evaluated.lights,
            evLayer,
            fog,
            frameIndex,
            fps,
            renderPass
          );
        }
        if (
          evLayer.evaluatedBones &&
          evLayer.evaluatedBones.length > 0 &&
          !(evLayer.layer as Layer3D).skinWeights
        ) {
          this.renderSkeletonBones(targetCtx, viewProj, width, height, evLayer.evaluatedBones, evLayer.opacity);
        }
      } else if (evLayer.kind === '2.5d') {
        this.render25DPlane(targetCtx, viewProj, width, height, camera.position, evLayer);
      } else if (evLayer.kind === '2.7d') {
        this.render27DLayer(targetCtx, viewProj, width, height, camera.position, evLayer);
        if (evLayer.evaluatedBones && evLayer.evaluatedBones.length > 0) {
          this.renderSkeletonBones(targetCtx, viewProj, width, height, evLayer.evaluatedBones, evLayer.opacity);
        }
      } else if (evLayer.kind === 'particles') {
        if (evLayer.volumeVoxels && evLayer.volumeVoxels.length > 0) {
          this.renderVolumeVoxels(targetCtx, viewProj, width, height, evLayer.volumeVoxels, evLayer.opacity);
        } else {
          this.renderParticlesLayer(targetCtx, viewProj, width, height, evLayer);
        }
      } else if (evLayer.kind === 'volume') {
        if (evLayer.volumeVoxels && evLayer.volumeVoxels.length > 0) {
          this.renderVolumeVoxels(targetCtx, viewProj, width, height, evLayer.volumeVoxels, evLayer.opacity);
        }
      } else if (evLayer.kind === '2d') {
        this.render2DLayer(targetCtx, viewProj, width, height, camera.position, evLayer);
      }

      targetCtx.restore();
    };

    let frameCacheHits = 0;
    let frameCacheMisses = 0;
    const allowLayerCache = !options.disableLayerCache && renderPass === 'beauty';

    for (const evLayer of evaluated.layers) {
      const maskCfg = evLayer.layer.mask;
      const maskTarget = maskCfg ? layerById.get(maskCfg.targetLayerId) : undefined;
      if (maskCfg && maskTarget) {
        frameCacheMisses += 1;
        this.totalCacheMisses += 1;
        if (this.workCanvas.width !== width || this.workCanvas.height !== height) {
          this.workCanvas.width = width;
          this.workCanvas.height = height;
          this.maskCanvas.width = width;
          this.maskCanvas.height = height;
        }
        this.workCtx.clearRect(0, 0, width, height);
        this.maskCtx.clearRect(0, 0, width, height);
        drawLayerOnto(this.workCtx, evLayer);
        drawLayerOnto(this.maskCtx, maskTarget);

        if (maskCfg.mode === 'luma') {
          const mImg = this.maskCtx.getImageData(0, 0, width, height);
          const md = mImg.data;
          for (let i = 0; i < md.length; i += 4) {
            const lum = Math.round(0.2126 * md[i] + 0.7152 * md[i + 1] + 0.0722 * md[i + 2]);
            md[i + 3] = Math.round((lum * md[i + 3]) / 255);
          }
          this.maskCtx.putImageData(mImg, 0, 0);
        }

        this.workCtx.save();
        this.workCtx.globalCompositeOperation =
          maskCfg.mode === 'alphaInverted' ? 'destination-out' : 'destination-in';
        this.workCtx.drawImage(this.maskCanvas, 0, 0);
        this.workCtx.restore();
        ctx.drawImage(this.workCanvas, 0, 0);
      } else if (allowLayerCache && this.isLayerCacheable(evLayer)) {
        const cacheKey = this.computeLayerCacheKey(
          evLayer,
          viewProj,
          camera,
          width,
          height,
          backendUsed,
          renderPass,
          frameIndex
        );
        const cached = this.layerCache.get(evLayer.id);
        this.cacheTick += 1;
        if (cached && cached.key === cacheKey && cached.width === width && cached.height === height) {
          cached.lastUsedTick = this.cacheTick;
          ctx.drawImage(cached.canvas, 0, 0);
          frameCacheHits += 1;
          this.totalCacheHits += 1;
        } else {
          const entry = this.acquireLayerCacheEntry(evLayer.id, width, height);
          entry.ctx.clearRect(0, 0, width, height);
          drawLayerOnto(entry.ctx, evLayer);
          entry.key = cacheKey;
          entry.lastUsedTick = this.cacheTick;
          ctx.drawImage(entry.canvas, 0, 0);
          frameCacheMisses += 1;
          this.totalCacheMisses += 1;
        }
      } else {
        drawLayerOnto(ctx, evLayer);
        frameCacheMisses += 1;
        this.totalCacheMisses += 1;
      }
    }

    if (renderPass === 'beauty') {
      if (godRays.enabled && godRays.intensity > 0.01) {
        this.applyGodRaysPass(
          ctx,
          viewProj,
          camera,
          width,
          height,
          evaluated.environment.sunDirection,
          evaluated.environment.sunColor,
          godRays
        );
      }

      if (bloom.enabled && bloom.intensity > 0.01) {
        this.applyBloomPass(ctx, width, height, bloom.threshold, bloom.intensity);
      }

      this.applyCinemaPostProcess(ctx, width, height, postProcess, frameIndex);

      if (evaluated.activeCaption) {
        this.renderKineticCaption(ctx, width, height, evaluated.activeCaption);
      }
    }

    if (options.showSafeFrames) {
      this.drawSafeFrames(ctx, width, height);
    }

    ctx.restore();

    const drawTimeMs = performance.now() - drawT0;
    const totalCacheOps = frameCacheHits + frameCacheMisses;

    return {
      frameIndex: evaluated.frameIndex,
      timeSec: evaluated.timeSec,
      contentHash: evaluated.contentHash,
      renderTimeMs: evalTimeMs + drawTimeMs,
      evalTimeMs,
      drawTimeMs,
      activeLayerCount: evaluated.layers.length,
      backendUsed,
      gpuAccelerated: backendUsed === 'webgpu' || backendUsed === 'webgl2',
      workerEvaluated: Boolean(options.workerEvaluated),
      cacheHits: frameCacheHits,
      cacheMisses: frameCacheMisses,
      cacheHitRate: totalCacheOps > 0 ? (frameCacheHits / totalCacheOps) * 100 : 0,
      evaluated,
    };
  }

  private isLayerCacheable(evLayer: EvaluatedLayer): boolean {
    if (evLayer.kind === 'particles' || evLayer.kind === 'volume') return false;
    if (evLayer.kind === '2.5d') {
      const glass = (evLayer.layer as Layer25D).glass;
      // Frosted backdrop-blur glass depends on live pixels behind it
      if (glass && glass.blur > 0) return false;
    }
    return true;
  }

  private computeLayerCacheKey(
    evLayer: EvaluatedLayer,
    viewProj: Mat4,
    camera: EvaluatedCamera,
    width: number,
    height: number,
    backendUsed: RenderStats['backendUsed'],
    renderPass: RenderPassMode,
    frameIndex: number
  ): string {
    let h = 0x811c9dc5;
    h = fnv1aUpdate(h, evLayer.id);
    h = fnv1aUpdate(h, evLayer.kind);
    h = fnv1aUpdate(h, backendUsed);
    h = fnv1aUpdate(h, renderPass);
    h = hashNum(h, width);
    h = hashNum(h, height);
    h = hashNum(h, evLayer.opacity);
    h = hashNum(h, evLayer.blur);
    h = hashNum(h, this.computeDofBlur(camera, evLayer.cameraDistance));
    h = hashNum(h, evLayer.position[0]);
    h = hashNum(h, evLayer.position[1]);
    h = hashNum(h, evLayer.position[2]);
    h = hashNum(h, evLayer.rotation[0]);
    h = hashNum(h, evLayer.rotation[1]);
    h = hashNum(h, evLayer.rotation[2]);
    h = hashNum(h, evLayer.scale[0]);
    h = hashNum(h, evLayer.scale[1]);
    h = hashNum(h, evLayer.scale[2]);
    h = hashNum(h, evLayer.morphProgress ?? 0);
    h = hashNum(h, evLayer.trimStart ?? 0);
    h = hashNum(h, evLayer.trimEnd ?? 1);
    h = hashNum(h, evLayer.trimOffset ?? 0);
    h = hashNum(h, evLayer.chartProgress ?? 1);
    h = hashNum(h, evLayer.codeRevealProgress ?? 1);
    if (evLayer.layer.blendMode) h = fnv1aUpdate(h, evLayer.layer.blendMode);

    // Camera matrix hash
    for (let i = 0; i < 16; i += 1) {
      h = hashNum(h, viewProj[i]);
    }

    // Time-varying sub-properties
    if (evLayer.kind === '2.7d') {
      h = hashNum(h, evLayer.localTimeSec);
    } else if (evLayer.kind === '3d') {
      const l3 = evLayer.layer as Layer3D;
      const procTex = l3.material.proceduralTexture;
      const animatedProcTex = typeof procTex === 'object' && procTex !== null && Boolean(procTex.speed);
      const animatedMesh =
        l3.meshType === 'cloth' ||
        l3.meshType === 'instanced' ||
        l3.material.shadingModel === 'water' ||
        animatedProcTex ||
        Boolean(l3.skinWeights?.length);
      if (animatedMesh) {
        h = hashNum(h, frameIndex);
      }
      h = fnv1aUpdate(h, l3.material.color ?? '');
    } else if (evLayer.kind === '2d' && evLayer.glyphs) {
      for (const g of evLayer.glyphs) {
        h = hashNum(h, g.opacity);
        h = hashNum(h, g.offsetY);
      }
    }

    return h.toString(16);
  }

  private acquireLayerCacheEntry(layerId: string, width: number, height: number): LayerCacheEntry {
    const existing = this.layerCache.get(layerId);
    if (existing) {
      if (existing.width !== width || existing.height !== height) {
        existing.canvas.width = width;
        existing.canvas.height = height;
        existing.width = width;
        existing.height = height;
      }
      return existing;
    }

    if (this.layerCache.size >= MAX_LAYER_CACHE_ENTRIES) {
      let oldestId = '';
      let oldestTick = Infinity;
      for (const [id, entry] of this.layerCache.entries()) {
        if (entry.lastUsedTick < oldestTick) {
          oldestTick = entry.lastUsedTick;
          oldestId = id;
        }
      }
      if (oldestId) {
        this.layerCache.delete(oldestId);
      }
    }

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('KINETA: Unable to allocate layer cache canvas.');
    }
    const created: LayerCacheEntry = {
      key: '',
      canvas,
      ctx,
      width,
      height,
      lastUsedTick: this.cacheTick,
    };
    this.layerCache.set(layerId, created);
    return created;
  }

  private renderPlanarReflections(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    camera: EvaluatedCamera,
    _viewProj: Mat4,
    evaluated: EvaluatedFrame,
    planeY: number,
    intensity: number,
    roughness: number,
    backendUsed: RenderStats['backendUsed'],
    frameIndex: number,
    fps: number,
    fog: FogConfig
  ): void {
    if (this.workCanvas.width !== width || this.workCanvas.height !== height) {
      this.workCanvas.width = width;
      this.workCanvas.height = height;
    }
    const wCtx = this.workCtx;
    wCtx.clearRect(0, 0, width, height);

    const reflectedCam: EvaluatedCamera = {
      ...camera,
      position: [camera.position[0], 2 * planeY - camera.position[1], camera.position[2]],
      target: [camera.target[0], 2 * planeY - camera.target[1], camera.target[2]],
    };
    mat4PerspectiveInto(
      this.reflProjMat,
      reflectedCam.fov,
      width / Math.max(1, height),
      reflectedCam.near,
      reflectedCam.far
    );
    mat4LookAtInto(this.reflViewMat, reflectedCam.position, reflectedCam.target);
    const rViewProj = mat4MultiplyInto(this.reflViewProjMat, this.reflProjMat, this.reflViewMat);

    for (const evLayer of evaluated.layers) {
      if (evLayer.kind === '3d') {
        const layer3d = evLayer.layer as Layer3D;
        if (layer3d.material.shadingModel === 'water' || layer3d.meshType === 'plane') {
          continue;
        }
        if (backendUsed === 'webgl2') {
          const glCanvas = this.webglPipeline.renderSingleMesh(
            width,
            height,
            reflectedCam,
            evaluated.lights,
            evLayer,
            fog,
            frameIndex,
            fps,
            'beauty'
          );
          if (glCanvas) wCtx.drawImage(glCanvas, 0, 0, width, height);
        } else {
          render3DMeshSoftware(
            wCtx,
            width,
            height,
            reflectedCam,
            evaluated.lights,
            evLayer,
            fog,
            frameIndex,
            fps,
            'beauty'
          );
        }
      } else if (evLayer.kind === '2.7d') {
        this.render27DLayer(wCtx, rViewProj, width, height, reflectedCam.position, evLayer);
      }
    }

    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, intensity * 0.72));
    if (roughness > 0.02) {
      ctx.filter = `blur(${(roughness * 14).toFixed(1)}px)`;
    }
    ctx.drawImage(this.workCanvas, 0, 0);
    ctx.restore();
  }

  private renderSkeletonBones(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    bones: EvaluatedBoneState[],
    opacity: number
  ): void {
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const bone of bones) {
      const a = projectWorldPoint(bone.worldHead, viewProj, width, height);
      const b = projectWorldPoint(bone.worldTail, viewProj, width, height);
      if (!a.visible && !b.visible) continue;
      const persp = Math.max(0.25, (height * 0.8) / Math.max(120, (a.w + b.w) * 0.5));
      const strokeW = Math.max(2, bone.radius * 2 * persp);
      ctx.strokeStyle = bone.color;
      ctx.lineWidth = strokeW;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();

      ctx.fillStyle = '#0B0C10';
      ctx.beginPath();
      ctx.arc(a.x, a.y, Math.max(2, strokeW * 0.38), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  private renderVolumeVoxels(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    voxels: EvaluatedVolumeVoxel[],
    layerOpacity: number
  ): void {
    for (const vox of voxels) {
      const proj = projectWorldPoint(vox.position, viewProj, width, height);
      if (!proj.visible) continue;
      const persp = Math.max(0.25, (height * 0.9) / Math.max(120, proj.w));
      const r = Math.max(3, vox.radius * persp);
      const alpha = Math.max(0, Math.min(1, vox.opacity * layerOpacity));
      if (alpha <= 0.01) continue;

      const rgb = parseHexColorRgb(vox.colorHex);
      const r8 = Math.round(rgb[0] * 255);
      const g8 = Math.round(rgb[1] * 255);
      const b8 = Math.round(rgb[2] * 255);

      ctx.save();
      const grad = ctx.createRadialGradient(proj.x, proj.y, 0, proj.x, proj.y, r);
      grad.addColorStop(0, `rgba(${r8}, ${g8}, ${b8}, ${alpha.toFixed(3)})`);
      grad.addColorStop(0.55, `rgba(${r8}, ${g8}, ${b8}, ${(alpha * 0.45).toFixed(3)})`);
      grad.addColorStop(1, `rgba(${r8}, ${g8}, ${b8}, 0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(proj.x, proj.y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  private applyGodRaysPass(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    camera: EvaluatedCamera,
    width: number,
    height: number,
    sunDirection: Vec3,
    sunColor: string,
    cfg: { intensity: number; decay: number; density: number; samples?: number }
  ): void {
    const sunWorld: Vec3 = [
      camera.target[0] + sunDirection[0] * 1400,
      camera.target[1] + sunDirection[1] * 1400,
      camera.target[2] + sunDirection[2] * 1400,
    ];
    const proj = projectWorldPoint(sunWorld, viewProj, width, height);
    const sx = proj.visible ? proj.x : width * 0.72;
    const sy = proj.visible ? proj.y : height * 0.22;

    const bw = Math.max(80, Math.round(width * 0.25));
    const bh = Math.max(45, Math.round(height * 0.25));
    if (this.bloomCanvas.width !== bw || this.bloomCanvas.height !== bh) {
      this.bloomCanvas.width = bw;
      this.bloomCanvas.height = bh;
    }

    const bCtx = this.bloomCtx;
    bCtx.clearRect(0, 0, bw, bh);
    bCtx.drawImage(this.targetCanvas, 0, 0, bw, bh);
    const srcImg = bCtx.getImageData(0, 0, bw, bh);
    const src = srcImg.data;
    if (!this.godRaysImageData || this.godRaysImageData.width !== bw || this.godRaysImageData.height !== bh) {
      this.godRaysImageData = bCtx.createImageData(bw, bh);
    }
    const outImg = this.godRaysImageData;
    const out = outImg.data;

    const sunX = (sx / width) * bw;
    const sunY = (sy / height) * bh;
    const sunRgb = parseHexColorRgb(sunColor);
    const samples = Math.max(8, Math.min(36, cfg.samples ?? 20));
    const decay = Math.max(0.75, Math.min(0.99, cfg.decay));
    const density = Math.max(0.1, Math.min(2, cfg.density));
    const intensity = Math.max(0, Math.min(2, cfg.intensity));

    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        let cx = x;
        let cy = y;
        const stepX = ((x - sunX) / samples) * density;
        const stepY = ((y - sunY) / samples) * density;
        let illum = 1.0;
        let accum = 0;
        for (let s = 0; s < samples; s++) {
          cx -= stepX;
          cy -= stepY;
          const ix = Math.max(0, Math.min(bw - 1, Math.round(cx)));
          const iy = Math.max(0, Math.min(bh - 1, Math.round(cy)));
          const idx = (iy * bw + ix) * 4;
          const lum = (0.2126 * src[idx] + 0.7152 * src[idx + 1] + 0.0722 * src[idx + 2]) / 255;
          const mask = lum > 0.3 ? lum : 0;
          accum += mask * illum;
          illum *= decay;
        }
        const di = (y * bw + x) * 4;
        const rayVal = Math.min(1, (accum / samples) * intensity * 1.85);
        out[di] = Math.round(rayVal * sunRgb[0] * 255);
        out[di + 1] = Math.round(rayVal * sunRgb[1] * 255);
        out[di + 2] = Math.round(rayVal * sunRgb[2] * 255);
        out[di + 3] = 255;
      }
    }

    bCtx.putImageData(outImg, 0, 0);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.bloomCanvas, 0, 0, width, height);
    ctx.restore();
  }

  private applyCinemaPostProcess(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    cfg: PostProcessConfig,
    frameIndex: number
  ): void {
    const tone = cfg.toneMapping ?? 'none';
    const exposure = cfg.exposure ?? 1;
    const contrast = cfg.contrast ?? 1;
    const saturation = cfg.saturation ?? 1;
    const ca = cfg.chromaticAberration ?? 0;
    const vignette = cfg.vignette ?? 0;
    const grain = cfg.filmGrain ?? 0;
    const grade = cfg.colorGrade;

    const needsPixelPass =
      tone !== 'none' ||
      Math.abs(exposure - 1) > 0.005 ||
      Math.abs(contrast - 1) > 0.005 ||
      Math.abs(saturation - 1) > 0.005 ||
      ca > 0.001 ||
      vignette > 0.001 ||
      grain > 0.001 ||
      Boolean(grade);

    if (needsPixelPass) {
      const img = ctx.getImageData(0, 0, width, height);
      const data = img.data;
      let copy: Uint8ClampedArray | null = null;
      if (ca > 0.001) {
        if (this.postProcessCaCopy.length < data.length) {
          this.postProcessCaCopy = new Uint8ClampedArray(data.length);
        }
        this.postProcessCaCopy.set(data);
        copy = this.postProcessCaCopy;
      }
      const caPx = Math.round(ca * 8);
      const rng = mulberry32((frameIndex * 7919 + 1337) >>> 0);
      const sh = grade?.shadowsRgb ?? [1, 1, 1];
      const mid = grade?.midtonesRgb ?? [1, 1, 1];
      const hi = grade?.highlightsRgb ?? [1, 1, 1];
      const lutScale = (ACES_LUT_SIZE - 1) / ACES_LUT_MAX_INPUT;
      const acesLut = this.acesLut;

      for (let y = 0; y < height; y++) {
        const ny = (y / height) * 2 - 1;
        for (let x = 0; x < width; x++) {
          const i = (y * width + x) * 4;
          let r = data[i] / 255;
          let g = data[i + 1] / 255;
          let b = data[i + 2] / 255;

          if (copy && caPx > 0) {
            const rx = Math.max(0, Math.min(width - 1, x - caPx));
            const bx = Math.max(0, Math.min(width - 1, x + caPx));
            r = copy[(y * width + rx) * 4] / 255;
            b = copy[(y * width + bx) * 4 + 2] / 255;
          }

          r *= exposure;
          g *= exposure;
          b *= exposure;

          if (tone === 'aces') {
            const ri = Math.max(0, Math.min(ACES_LUT_SIZE - 1, (r * lutScale) | 0));
            const gi = Math.max(0, Math.min(ACES_LUT_SIZE - 1, (g * lutScale) | 0));
            const bi = Math.max(0, Math.min(ACES_LUT_SIZE - 1, (b * lutScale) | 0));
            r = acesLut[ri];
            g = acesLut[gi];
            b = acesLut[bi];
          } else if (tone === 'reinhard') {
            r = r / (1 + r);
            g = g / (1 + g);
            b = b / (1 + b);
          }

          if (grade) {
            const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            const wSh = Math.max(0, 1 - lum * 2);
            const wHi = Math.max(0, lum * 2 - 1);
            const wMid = Math.max(0, 1 - wSh - wHi);
            r *= sh[0] * wSh + mid[0] * wMid + hi[0] * wHi;
            g *= sh[1] * wSh + mid[1] * wMid + hi[1] * wHi;
            b *= sh[2] * wSh + mid[2] * wMid + hi[2] * wHi;
          }

          r = (r - 0.5) * contrast + 0.5;
          g = (g - 0.5) * contrast + 0.5;
          b = (b - 0.5) * contrast + 0.5;

          const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          r = l + (r - l) * saturation;
          g = l + (g - l) * saturation;
          b = l + (b - l) * saturation;

          if (vignette > 0.001) {
            const nx = (x / width) * 2 - 1;
            const distSq = nx * nx + ny * ny;
            const vig = Math.max(0.1, 1 - distSq * vignette * 0.45);
            r *= vig;
            g *= vig;
            b *= vig;
          }

          if (grain > 0.001) {
            const gNoise = (rng() - 0.5) * grain * 0.16;
            r += gNoise;
            g += gNoise;
            b += gNoise;
          }

          data[i] = Math.max(0, Math.min(255, Math.round(r * 255)));
          data[i + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
          data[i + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
        }
      }
      ctx.putImageData(img, 0, 0);
    }

    const letterbox = cfg.letterboxAspect ?? 0;
    if (letterbox > 0.5) {
      const targetH = width / letterbox;
      if (targetH < height) {
        const barH = Math.round((height - targetH) * 0.5);
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, width, barH);
        ctx.fillRect(0, height - barH, width, barH);
      }
    }
  }

  private draw3DGroundShadow(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    evLayer: EvaluatedLayer,
    groundY: number
  ): void {
    const layer = evLayer.layer;
    if (layer.kind !== '3d') return;
    const shadowProj = projectWorldPoint(
      [evLayer.position[0], groundY, evLayer.position[2]],
      viewProj,
      width,
      height
    );
    if (!shadowProj.visible) return;
    const baseRad = layer.radiusBottom ?? layer.radius ?? (layer.width ? layer.width * 0.35 : 85);
    const heightAboveFloor = Math.max(0, evLayer.position[1] - groundY);
    const shadowScale = Math.max(0.35, 1 - heightAboveFloor / 520);
    const persp = Math.max(0.2, (height * 0.95) / Math.max(120, shadowProj.w));
    const rx = Math.max(14, baseRad * 1.15 * Math.max(evLayer.scale[0], evLayer.scale[2]) * persp * shadowScale);
    const ry = rx * 0.32;

    ctx.save();
    ctx.globalAlpha = evLayer.opacity * 0.52 * shadowScale;
    const grad = ctx.createRadialGradient(shadowProj.x, shadowProj.y, rx * 0.1, shadowProj.x, shadowProj.y, rx);
    grad.addColorStop(0, 'rgba(0, 0, 0, 0.72)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(shadowProj.x, shadowProj.y, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  private applyBloomPass(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    threshold: number,
    intensity: number
  ): void {
    const bw = Math.max(64, Math.round(width * 0.25));
    const bh = Math.max(36, Math.round(height * 0.25));
    if (this.bloomCanvas.width !== bw || this.bloomCanvas.height !== bh) {
      this.bloomCanvas.width = bw;
      this.bloomCanvas.height = bh;
    }

    const bCtx = this.bloomCtx;
    bCtx.clearRect(0, 0, bw, bh);
    bCtx.drawImage(this.targetCanvas, 0, 0, bw, bh);
    const img = bCtx.getImageData(0, 0, bw, bh);
    const data = img.data;
    const thresh255 = Math.max(10, Math.min(254, threshold * 255));

    for (let i = 0; i < data.length; i += 4) {
      const lum = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      if (lum <= thresh255) {
        data[i] = 0;
        data[i + 1] = 0;
        data[i + 2] = 0;
        data[i + 3] = 0;
      } else {
        const gain = (lum - thresh255) / Math.max(1, 255 - thresh255);
        data[i] = Math.min(255, Math.round(data[i] * gain));
        data[i + 1] = Math.min(255, Math.round(data[i + 1] * gain));
        data[i + 2] = Math.min(255, Math.round(data[i + 2] * gain));
        data[i + 3] = 255;
      }
    }

    if (this.bloomScratchBytes.length < data.length) {
      this.bloomScratchBytes = new Uint8ClampedArray(data.length);
    }
    const tmp = this.bloomScratchBytes;
    const rad = 3;
    const span = rad * 2 + 1;
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        let r = 0, g = 0, b = 0;
        for (let k = -rad; k <= rad; k++) {
          const sx = Math.max(0, Math.min(bw - 1, x + k));
          const si = (y * bw + sx) * 4;
          r += data[si];
          g += data[si + 1];
          b += data[si + 2];
        }
        const di = (y * bw + x) * 4;
        tmp[di] = r / span;
        tmp[di + 1] = g / span;
        tmp[di + 2] = b / span;
        tmp[di + 3] = 255;
      }
    }
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        let r = 0, g = 0, b = 0;
        for (let k = -rad; k <= rad; k++) {
          const sy = Math.max(0, Math.min(bh - 1, y + k));
          const si = (sy * bw + x) * 4;
          r += tmp[si];
          g += tmp[si + 1];
          b += tmp[si + 2];
        }
        const di = (y * bw + x) * 4;
        data[di] = r / span;
        data[di + 1] = g / span;
        data[di + 2] = b / span;
        data[di + 3] = 255;
      }
    }

    bCtx.putImageData(img, 0, 0);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = Math.max(0, Math.min(1.5, intensity));
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.bloomCanvas, 0, 0, width, height);
    ctx.restore();
  }

  public captureFrameRGBA(
    project: KinetaProject,
    frameIndex: number,
    options: RenderOptions = {}
  ): Uint8ClampedArray {
    this.renderFrame(project, frameIndex, options);
    const img = this.ctx.getImageData(
      0,
      0,
      this.targetCanvas.width,
      this.targetCanvas.height
    );
    return img.data;
  }

  private computeDofBlur(
    camera: EvaluatedFrame['camera'],
    layerDist: number
  ): number {
    if (!camera.dof.enabled || camera.dof.aperture <= 0) return 0;
    const delta = Math.abs(layerDist - camera.dof.focalDistance);
    if (delta < 75) return 0;
    const blur = ((delta - 75) / 360) * camera.dof.aperture * camera.dof.maxBlur;
    return Math.min(camera.dof.maxBlur, Math.max(0, blur));
  }

  private computePerspectiveScale(
    pos: Vec3,
    camPos: Vec3,
    fovDeg: number,
    height: number
  ): number {
    const dist = Math.max(80, Math.hypot(pos[0] - camPos[0], pos[1] - camPos[1], pos[2] - camPos[2]));
    const focalLen = height / (2 * Math.tan((fovDeg * Math.PI) / 360));
    return focalLen / dist;
  }

  private render27DLayer(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    camPos: Vec3,
    evLayer: EvaluatedLayer
  ): void {
    const layer = evLayer.layer as Layer27D;
    const perspScale = this.computePerspectiveScale(evLayer.position, camPos, 45, height);

    if (layer.castGroundShadow) {
      const groundY = layer.groundY ?? -160;
      const shadowOrigin: Vec3 = [evLayer.position[0], groundY, evLayer.position[2]];
      const shadowProj = projectWorldPoint(shadowOrigin, viewProj, width, height);
      if (shadowProj.visible) {
        const heightAboveFloor = Math.max(0, evLayer.position[1] - groundY);
        const shadowScale = Math.max(0.4, 1 - heightAboveFloor / 500);
        const rx = Math.max(18, (layer.width ?? 120) * 0.42 * evLayer.scale[0] * perspScale * shadowScale);
        const ry = rx * 0.3;

        ctx.save();
        ctx.globalAlpha = evLayer.opacity * 0.55 * shadowScale;
        const grad = ctx.createRadialGradient(
          shadowProj.x,
          shadowProj.y,
          rx * 0.1,
          shadowProj.x,
          shadowProj.y,
          rx
        );
        grad.addColorStop(0, 'rgba(0, 0, 0, 0.72)');
        grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.ellipse(shadowProj.x, shadowProj.y, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    const projected = projectWorldPoint(evLayer.position, viewProj, width, height);
    if (!projected.visible) return;

    ctx.save();
    ctx.globalAlpha = evLayer.opacity;
    ctx.translate(projected.x, projected.y);

    if (layer.billboard === 'none') {
      const ryRad = (evLayer.rotation[1] * Math.PI) / 180;
      ctx.scale(Math.max(0.2, Math.cos(ryRad)), 1);
      ctx.rotate((evLayer.rotation[2] * Math.PI) / 180);
    } else if (layer.billboard === 'cylindrical-y') {
      ctx.rotate((evLayer.rotation[2] * Math.PI) / 180);
    }

    ctx.scale(evLayer.scale[0] * perspScale, evLayer.scale[1] * perspScale);

    if (layer.rig?.type === 'stickman') {
      const geom = computeStickmanGeometry(layer.rig, evLayer.localTimeSec, 1);

      ctx.save();
      ctx.scale(1, -1);

      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (const seg of geom.segments) {
        ctx.strokeStyle = seg.color;
        ctx.lineWidth = seg.thickness;
        ctx.beginPath();
        ctx.moveTo(seg.x0, seg.y0);
        ctx.lineTo(seg.x1, seg.y1);
        ctx.stroke();
      }

      ctx.fillStyle = geom.vestColor;
      ctx.beginPath();
      ctx.moveTo(geom.vestQuad[0][0], geom.vestQuad[0][1]);
      for (let i = 1; i < geom.vestQuad.length; i++) {
        ctx.lineTo(geom.vestQuad[i][0], geom.vestQuad[i][1]);
      }
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = '#121214';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = '#181B20';
      ctx.strokeStyle = geom.inkColor;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(geom.headCenter[0], geom.headCenter[1], geom.headRadius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = geom.helmetColor;
      ctx.beginPath();
      ctx.arc(geom.helmetArcCenter[0], geom.helmetArcCenter[1], geom.helmetRadius, 0.1, Math.PI - 0.1);
      ctx.closePath();
      ctx.fill();

      const hx = geom.headCenter[0];
      const hy = geom.headCenter[1];
      ctx.fillStyle = geom.inkColor;
      ctx.beginPath();
      ctx.arc(hx - 6, hy + 2, 2.2, 0, Math.PI * 2);
      ctx.arc(hx + 6, hy + 2, 2.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = geom.inkColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (geom.expression === 'happy') {
        ctx.arc(hx, hy - 3, 6.5, Math.PI * 1.15, Math.PI * 1.85);
      } else if (geom.expression === 'shock') {
        ctx.arc(hx, hy - 6, 4.2, 0, Math.PI * 2);
      } else if (geom.expression === 'worried') {
        ctx.arc(hx, hy - 10, 6.5, Math.PI * 0.15, Math.PI * 0.85);
      } else {
        ctx.moveTo(hx - 5, hy - 6);
        ctx.lineTo(hx + 5, hy - 6);
      }
      ctx.stroke();
      ctx.restore();
    }

    if (layer.sprite?.label) {
      const badgeW = Math.max(96, layer.sprite.label.length * 9 + 24);
      const badgeH = 26;
      const badgeY = -148;
      drawRoundedRectPath(ctx, -badgeW / 2, badgeY, badgeW, badgeH, 6);
      ctx.fillStyle = '#181B20';
      ctx.fill();
      ctx.strokeStyle = layer.sprite.badgeColor ?? '#E2E4E9';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillStyle = '#F5F5F0';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(layer.sprite.label, 0, badgeY + badgeH / 2);
    }

    ctx.restore();
  }

  private renderParticlesLayer(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    evLayer: EvaluatedLayer
  ): void {
    const layer = evLayer.layer as ParticleLayer;
    const particles = evLayer.particles ?? [];
    if (particles.length === 0) return;

    for (const p of particles) {
      const proj = projectWorldPoint(p.position, viewProj, width, height);
      if (!proj.visible) continue;

      const persp = Math.max(0.25, (height * 0.85) / Math.max(120, proj.w));
      const r = Math.max(1.5, p.size * persp);

      ctx.save();
      ctx.globalAlpha = evLayer.opacity * p.opacity;
      ctx.translate(proj.x, proj.y);

      if (layer.preset === 'sparks') {
        const vx = p.velocity[0];
        const vy = -p.velocity[1];
        const len = Math.max(r * 2.2, Math.min(28, Math.hypot(vx, vy) * 0.04 * persp));
        const ang = Math.atan2(vy, vx);
        ctx.rotate(ang);
        ctx.strokeStyle = p.colorHex;
        ctx.lineWidth = Math.max(1.5, r * 0.55);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(-len, 0);
        ctx.lineTo(0, 0);
        ctx.stroke();
        ctx.fillStyle = '#FFFFFF';
        ctx.beginPath();
        ctx.arc(0, 0, Math.max(1, r * 0.45), 0, Math.PI * 2);
        ctx.fill();
      } else if (layer.preset === 'confetti') {
        ctx.rotate((p.rotationDeg * Math.PI) / 180);
        ctx.fillStyle = p.colorHex;
        ctx.fillRect(-r * 0.8, -r * 0.45, r * 1.6, r * 0.9);
      } else if (layer.preset === 'shockwave') {
        ctx.strokeStyle = p.colorHex;
        ctx.lineWidth = Math.max(1.5, r * 0.35);
        ctx.beginPath();
        ctx.arc(0, 0, r * 1.5, 0, Math.PI * 2);
        ctx.stroke();
      } else if (layer.preset === 'rain') {
        ctx.strokeStyle = p.colorHex;
        ctx.lineWidth = Math.max(1, r * 0.3);
        ctx.beginPath();
        ctx.moveTo(0, -r * 3.5);
        ctx.lineTo(0, r * 3.5);
        ctx.stroke();
      } else {
        const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, r * 1.4);
        grad.addColorStop(0, p.colorHex);
        grad.addColorStop(1, 'rgba(18, 18, 20, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(0, 0, r * 1.4, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.restore();
    }
  }

  private render25DPlane(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    camPos: Vec3,
    evLayer: EvaluatedLayer
  ): void {
    const layer = evLayer.layer as Layer25D;
    const projected = projectWorldPoint(evLayer.position, viewProj, width, height);
    if (!projected.visible) return;

    const dist = Math.max(120, evLayer.cameraDistance);
    const perspScale = (height * 1.15) / dist;
    const w = layer.width * evLayer.scale[0] * perspScale;
    const h = layer.height * evLayer.scale[1] * perspScale;
    const cornerR = (layer.cornerRadius ?? 16) * perspScale;

    const ryRad = (evLayer.rotation[1] * Math.PI) / 180;
    const rxRad = (evLayer.rotation[0] * Math.PI) / 180;
    const rzRad = (evLayer.rotation[2] * Math.PI) / 180;
    const tiltScaleX = Math.max(0.2, Math.cos(ryRad));
    const tiltScaleY = Math.max(0.2, Math.cos(rxRad));
    const skewY = Math.sin(ryRad) * 0.16;

    ctx.save();
    ctx.globalAlpha = evLayer.opacity;
    ctx.translate(projected.x, projected.y);
    ctx.rotate(rzRad);
    ctx.transform(tiltScaleX, skewY, 0, tiltScaleY, 0, 0);

    const x = -w / 2;
    const y = -h / 2;

    if (layer.shadow?.enabled) {
      ctx.save();
      ctx.shadowColor = layer.shadow.color || 'rgba(0, 0, 0, 0.55)';
      ctx.shadowBlur = (layer.shadow.blur ?? 36) * perspScale;
      ctx.shadowOffsetX = (layer.shadow.offsetX ?? 0) * perspScale;
      ctx.shadowOffsetY = (layer.shadow.offsetY ?? 20) * perspScale;
      drawRoundedRectPath(ctx, x, y, w, h, cornerR);
      ctx.fillStyle = 'rgba(18, 18, 20, 0.9)';
      ctx.fill();
      ctx.restore();
    }

    const glass = layer.glass ?? {
      blur: 16,
      tint: '#181B20',
      opacity: 0.78,
      borderColor: 'rgba(245, 245, 240, 0.14)',
      borderWidth: 1,
      bevelHighlight: 0.25,
    };

    if (glass.blur > 0) {
      if (this.backdropCanvas.width !== width || this.backdropCanvas.height !== height) {
        this.backdropCanvas.width = width;
        this.backdropCanvas.height = height;
      }
      this.backdropCtx.clearRect(0, 0, width, height);
      this.backdropCtx.drawImage(this.targetCanvas, 0, 0);

      ctx.save();
      drawRoundedRectPath(ctx, x, y, w, h, cornerR);
      ctx.clip();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.filter = `blur(${Math.max(2, glass.blur * perspScale * 0.7).toFixed(1)}px)`;
      ctx.drawImage(this.backdropCanvas, 0, 0);
      ctx.restore();
    }

    drawRoundedRectPath(ctx, x, y, w, h, cornerR);
    ctx.fillStyle = glass.tint || '#181B20';
    ctx.globalAlpha = evLayer.opacity * (glass.opacity ?? 0.78);
    ctx.fill();

    ctx.globalAlpha = evLayer.opacity;
    const bevel = ctx.createLinearGradient(x, y, x, y + h);
    bevel.addColorStop(0, `rgba(245, 245, 240, ${(glass.bevelHighlight ?? 0.25) * 0.22})`);
    bevel.addColorStop(0.4, 'rgba(245, 245, 240, 0.02)');
    bevel.addColorStop(1, 'rgba(0, 0, 0, 0.18)');
    ctx.fillStyle = bevel;
    ctx.fill();

    ctx.strokeStyle = glass.borderColor ?? 'rgba(245, 245, 240, 0.14)';
    ctx.lineWidth = Math.max(1, (glass.borderWidth ?? 1) * perspScale);
    ctx.stroke();

    const padX = 28 * perspScale;
    const padY = 26 * perspScale;
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';

    if (layer.metricLabel) {
      ctx.font = `500 ${Math.max(9, Math.round(11 * perspScale))}px "JetBrains Mono", monospace`;
      ctx.fillStyle = '#8E929B';
      ctx.fillText(layer.metricLabel, x + padX, y + padY);
    }

    if (layer.metricValue) {
      ctx.font = `700 ${Math.max(14, Math.round(28 * perspScale))}px "Plus Jakarta Sans", sans-serif`;
      ctx.fillStyle = layer.accentColor ?? '#F5F5F0';
      ctx.fillText(layer.metricValue, x + padX, y + padY + 20 * perspScale);
    }

    if (layer.title) {
      ctx.font = `600 ${Math.max(11, Math.round(15 * perspScale))}px "Plus Jakarta Sans", sans-serif`;
      ctx.fillStyle = '#F5F5F0';
      ctx.fillText(layer.title, x + padX, y + h - padY - 38 * perspScale);
    }

    if (layer.subtitle) {
      ctx.font = `400 ${Math.max(10, Math.round(13 * perspScale))}px "JetBrains Mono", monospace`;
      ctx.fillStyle = '#8E929B';
      ctx.fillText(layer.subtitle, x + padX, y + h - padY - 14 * perspScale);
    }

    const tickLen = 14 * perspScale;
    ctx.strokeStyle = 'rgba(226, 228, 233, 0.35)';
    ctx.lineWidth = Math.max(1, 1.5 * perspScale);
    ctx.beginPath();
    ctx.moveTo(x + w - padX - tickLen, y + padY + 4 * perspScale);
    ctx.lineTo(x + w - padX, y + padY + 4 * perspScale);
    ctx.lineTo(x + w - padX, y + padY + 4 * perspScale + tickLen);
    ctx.stroke();

    ctx.restore();
    void camPos;
  }

  private render2DLayer(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    camPos: Vec3,
    evLayer: EvaluatedLayer
  ): void {
    const layer = evLayer.layer as Layer2D;
    const projected = projectWorldPoint(evLayer.position, viewProj, width, height);
    if (!projected.visible) return;

    const dist = Math.max(120, evLayer.cameraDistance);
    const perspScale = this.computePerspectiveScale(evLayer.position, camPos, 45, height);
    const scaleFactor = Math.max(0.25, Math.min(3.5, perspScale || (height * 1.1) / dist));

    ctx.save();
    ctx.translate(projected.x, projected.y);
    ctx.rotate((evLayer.rotation[2] * Math.PI) / 180);
    ctx.scale(evLayer.scale[0] * scaleFactor, evLayer.scale[1] * scaleFactor);
    ctx.globalAlpha = evLayer.opacity;

    if (layer.vector) {
      const v = layer.vector;
      if (v.shape === 'svgPath' && v.svgPath) {
        let polys = this.svgPathCache.get(v.svgPath);
        if (!polys) {
          polys = parseSvgPathToPolylines(v.svgPath);
          this.svgPathCache.set(v.svgPath, polys);
        }
        if (v.morphToSvgPath) {
          let toPolys = this.svgPathCache.get(v.morphToSvgPath);
          if (!toPolys) {
            toPolys = parseSvgPathToPolylines(v.morphToSvgPath);
            this.svgPathCache.set(v.morphToSvgPath, toPolys);
          }
          polys = morphSvgPolylines(polys, toPolys, evLayer.morphProgress ?? v.morphProgress ?? 0);
        }
        const trimmed = trimSvgPolylines(
          polys,
          evLayer.trimStart ?? v.trimStart ?? 0,
          evLayer.trimEnd ?? v.trimEnd ?? 1,
          evLayer.trimOffset ?? v.trimOffset ?? 0
        );
        ctx.beginPath();
        for (const poly of trimmed) {
          if (poly.points.length < 2) continue;
          ctx.moveTo(poly.points[0][0], poly.points[0][1]);
          for (let i = 1; i < poly.points.length; i++) {
            ctx.lineTo(poly.points[i][0], poly.points[i][1]);
          }
          if (poly.closed) ctx.closePath();
        }
      } else if (v.shape === 'polygon') {
        const sides = Math.max(3, Math.round(v.sides ?? 6));
        const r = v.radius ?? 100;
        ctx.beginPath();
        if (v.points && v.points.length >= 3) {
          ctx.moveTo(v.points[0][0], v.points[0][1]);
          for (let i = 1; i < v.points.length; i++) ctx.lineTo(v.points[i][0], v.points[i][1]);
          ctx.closePath();
        } else {
          for (let i = 0; i < sides; i++) {
            const ang = (i / sides) * Math.PI * 2 - Math.PI / 2;
            const px = Math.cos(ang) * r;
            const py = Math.sin(ang) * r;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.closePath();
        }
      } else {
        ctx.beginPath();
        if (v.shape === 'circle' || v.shape === 'ring') {
          const r = v.radius ?? 100;
          ctx.arc(0, 0, r, 0, Math.PI * 2);
          if (v.shape === 'ring' && v.innerRadius && v.innerRadius < r) {
            ctx.moveTo(v.innerRadius, 0);
            ctx.arc(0, 0, v.innerRadius, 0, Math.PI * 2, true);
          }
        } else if (v.shape === 'rect') {
          const rw = v.width ?? 200;
          const rh = v.height ?? 120;
          drawRoundedRectPath(ctx, -rw / 2, -rh / 2, rw, rh, v.cornerRadius ?? 0);
        } else if (v.shape === 'line') {
          const rw = v.width ?? 240;
          ctx.moveTo(-rw / 2, 0);
          ctx.lineTo(rw / 2, 0);
        }
      }
      if (v.fill) {
        ctx.fillStyle = v.fill;
        ctx.fill();
      }
      if (v.stroke) {
        ctx.strokeStyle = v.stroke;
        ctx.lineWidth = v.strokeWidth ?? 2;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.stroke();
      }
    }

    if (layer.chart) {
      const c = layer.chart;
      const cw = c.width ?? 380;
      const ch = c.height ?? 210;
      const prog = evLayer.chartProgress ?? 1;
      const x0 = -cw / 2;
      const y0 = -ch / 2;

      drawRoundedRectPath(ctx, x0, y0, cw, ch, 12);
      ctx.fillStyle = 'rgba(24, 27, 32, 0.92)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(245, 245, 240, 0.12)';
      ctx.lineWidth = 1;
      ctx.stroke();

      const pad = 28;
      const plotW = cw - pad * 2;
      const plotH = ch - pad * 2 - 18;
      const plotY0 = y0 + pad + 12;
      const maxVal = c.maxValue ?? Math.max(1, ...c.data.map((d) => d.value));

      if (c.title) {
        ctx.font = '600 12px "JetBrains Mono", monospace';
        ctx.fillStyle = '#E2E4E9';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(c.title, x0 + pad, y0 + 12);
      }

      if (c.type === 'bar') {
        const count = Math.max(1, c.data.length);
        const slotW = plotW / count;
        const barW = Math.max(10, slotW * 0.56);
        c.data.forEach((d, idx) => {
          const bh = Math.max(2, (d.value / maxVal) * plotH * prog);
          const bx = x0 + pad + idx * slotW + (slotW - barW) / 2;
          const by = plotY0 + plotH - bh;
          drawRoundedRectPath(ctx, bx, by, barW, bh, 4);
          ctx.fillStyle = d.color ?? '#E2E4E9';
          ctx.fill();
          ctx.font = '500 10px "JetBrains Mono", monospace';
          ctx.fillStyle = '#8E929B';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillText(d.label, bx + barW / 2, plotY0 + plotH + 6);
        });
      } else {
        const count = Math.max(2, c.data.length);
        ctx.strokeStyle = '#E2E4E9';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        c.data.forEach((d, idx) => {
          const px = x0 + pad + (idx / (count - 1)) * plotW;
          const py = plotY0 + plotH - (d.value / maxVal) * plotH * prog;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
    }

    if (layer.codeBlock) {
      const cb = layer.codeBlock;
      const cw = cb.width ?? 420;
      const ch = cb.height ?? 200;
      const x0 = -cw / 2;
      const y0 = -ch / 2;
      const fontSize = cb.fontSize ?? 13;
      const reveal = evLayer.codeRevealProgress ?? 1;

      drawRoundedRectPath(ctx, x0, y0, cw, ch, 12);
      ctx.fillStyle = '#181B20';
      ctx.fill();
      ctx.strokeStyle = 'rgba(245, 245, 240, 0.14)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = `600 10px "JetBrains Mono", monospace`;
      ctx.fillStyle = '#8E929B';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(cb.language.toUpperCase(), x0 + 16, y0 + 10);

      const lines = cb.code.split('\n');
      const totalChars = cb.code.length;
      let charsRemaining = Math.floor(totalChars * reveal);
      const hiSet = new Set(cb.highlightLines ?? []);

      lines.forEach((line, idx) => {
        const ly = y0 + 34 + idx * (fontSize + 7);
        if (ly + fontSize > y0 + ch - 10) return;
        if (hiSet.has(idx + 1)) {
          ctx.fillStyle = 'rgba(226, 228, 233, 0.1)';
          ctx.fillRect(x0 + 8, ly - 2, cw - 16, fontSize + 4);
        }
        const visibleText = line.slice(0, Math.max(0, charsRemaining));
        charsRemaining -= line.length + 1;
        ctx.font = `400 ${fontSize}px "JetBrains Mono", monospace`;
        ctx.fillStyle = hiSet.has(idx + 1) ? '#F5F5F0' : '#B8C2D4';
        ctx.fillText(`${String(idx + 1).padStart(2, '0')}  ${visibleText}`, x0 + 16, ly);
      });
    }

    if (layer.text) {
      const t = layer.text;
      const fontSize = t.fontSize || 48;
      const weight = t.fontWeight ?? 600;
      const family = t.fontFamily ?? 'Plus Jakarta Sans';
      ctx.font = `${weight} ${fontSize}px "${family}", sans-serif`;
      ctx.textBaseline = 'middle';
      const spacing = t.letterSpacing ?? 0;

      const glyphs = evLayer.glyphs ?? [
        { text: t.content, index: 0, progress: 1, opacity: 1, offsetY: 0 },
      ];

      this.glyphWidthScratch.length = glyphs.length;
      let totalWidth = 0;
      for (let i = 0; i < glyphs.length; i++) {
        const w = ctx.measureText(glyphs[i].text).width + glyphs[i].text.length * spacing;
        this.glyphWidthScratch[i] = w;
        totalWidth += w;
      }
      const widths = this.glyphWidthScratch;

      let cursorX =
        t.align === 'left'
          ? 0
          : t.align === 'right'
            ? -totalWidth
            : -totalWidth / 2;

      ctx.textAlign = 'left';
      for (let i = 0; i < glyphs.length; i++) {
        const g = glyphs[i];
        const gw = widths[i];
        if (g.opacity > 0.01) {
          ctx.save();
          ctx.globalAlpha = evLayer.opacity * g.opacity;
          ctx.fillStyle = t.color || '#F5F5F0';
          if (t.strokeColor && (t.strokeWidth ?? 0) > 0) {
            ctx.strokeStyle = t.strokeColor;
            ctx.lineWidth = t.strokeWidth ?? 2;
            ctx.lineJoin = 'round';
            ctx.strokeText(g.text, cursorX, g.offsetY);
          }
          if (spacing !== 0 && g.text.length > 1) {
            let charX = cursorX;
            for (const ch of g.text) {
              ctx.fillText(ch, charX, g.offsetY);
              charX += ctx.measureText(ch).width + spacing;
            }
          } else {
            ctx.fillText(g.text, cursorX, g.offsetY);
          }
          ctx.restore();
        }
        cursorX += gw;
      }
    }

    ctx.restore();
  }

  private renderKineticCaption(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    caption: EvaluatedCaptionState
  ): void {
    if (caption.words.length === 0) return;

    const scaleBase = Math.max(0.55, width / 1280);
    const fontSize = Math.round(caption.fontSize * scaleBase);
    const cy = height * caption.positionY;

    ctx.save();
    ctx.font = `800 ${fontSize}px "Plus Jakarta Sans", sans-serif`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';

    const gap = Math.round(fontSize * 0.34);
    const widths = caption.words.map((w) => ctx.measureText(w.word.toUpperCase()).width * w.popScale);
    const totalW = widths.reduce((acc, v) => acc + v, 0) + gap * Math.max(0, caption.words.length - 1);

    if (caption.style === 'subtitle-rail') {
      ctx.fillStyle = 'rgba(18, 18, 20, 0.78)';
      ctx.fillRect(0, cy - fontSize * 0.9, width, fontSize * 1.8);
    } else if (caption.style === 'editorial-box') {
      const boxW = totalW + 44;
      const boxH = fontSize * 1.55;
      drawRoundedRectPath(ctx, (width - boxW) / 2, cy - boxH / 2, boxW, boxH, 10);
      ctx.fillStyle = 'rgba(24, 27, 32, 0.92)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(245, 245, 240, 0.16)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    let cursorX = (width - totalW) / 2;
    caption.words.forEach((w, idx) => {
      const label = w.word.toUpperCase();
      const drawnW = widths[idx];
      ctx.save();
      ctx.translate(cursorX + drawnW / 2, cy);
      ctx.scale(w.popScale, w.popScale);
      ctx.textAlign = 'center';

      if (caption.style === 'word-pop-stroke') {
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#000000';
        ctx.lineWidth = Math.max(4, fontSize * 0.22);
        ctx.strokeText(label, 0, 0);
      }

      if (w.active) {
        ctx.fillStyle =
          w.emphasis === 'alert'
            ? caption.alertColor
            : w.emphasis === 'highlight'
              ? caption.highlightColor
              : '#FFFFFF';
      } else {
        ctx.fillStyle = 'rgba(245, 245, 240, 0.65)';
      }
      ctx.fillText(label, 0, 0);
      ctx.restore();

      cursorX += drawnW + gap;
    });

    ctx.restore();
  }

  private drawDepthGrid(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number,
    yFloor = -220
  ): void {
    ctx.save();
    ctx.strokeStyle = 'rgba(226, 228, 233, 0.09)';
    ctx.lineWidth = 1;
    const extent = 900;
    const step = 150;

    for (let x = -extent; x <= extent; x += step) {
      const a = projectWorldPoint([x, yFloor, -extent], viewProj, width, height);
      const b = projectWorldPoint([x, yFloor, extent], viewProj, width, height);
      if (a.visible && b.visible) {
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }

    for (let z = -extent; z <= extent; z += step) {
      const a = projectWorldPoint([-extent, yFloor, z], viewProj, width, height);
      const b = projectWorldPoint([extent, yFloor, z], viewProj, width, height);
      if (a.visible && b.visible) {
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  private drawSafeFrames(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number
  ): void {
    ctx.save();
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 1;

    ctx.strokeStyle = 'rgba(226, 228, 233, 0.22)';
    ctx.strokeRect(width * 0.05, height * 0.05, width * 0.9, height * 0.9);

    ctx.strokeStyle = 'rgba(226, 228, 233, 0.14)';
    ctx.strokeRect(width * 0.1, height * 0.1, width * 0.8, height * 0.8);

    ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(245, 245, 240, 0.25)';
    ctx.beginPath();
    ctx.moveTo(width / 2 - 14, height / 2);
    ctx.lineTo(width / 2 + 14, height / 2);
    ctx.moveTo(width / 2, height / 2 - 14);
    ctx.lineTo(width / 2, height / 2 + 14);
    ctx.stroke();

    ctx.restore();
  }

  public dispose(): void {
    this.layerCache.clear();
    this.svgPathCache.clear();
    this.godRaysImageData = null;
    this.webgpuPipeline.dispose();
    this.webglPipeline.dispose();
  }
}
