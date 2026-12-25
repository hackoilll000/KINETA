import {
  evaluateSceneFrame,
  type EvaluatedCaptionState,
  type EvaluatedFrame,
  type EvaluatedLayer,
  type KinetaProject,
  type Layer25D,
  type Layer27D,
  type Layer2D,
  type ParticleLayer,
  type Vec3,
} from '@kineta/schema';
import { render3DMeshSoftware } from './cpuFallback';
import {
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  projectWorldPoint,
  type Mat4,
} from './math3d';
import { computeStickmanGeometry } from './stickman27d';
import { WebGL2MeshPipeline } from './webgl2Pipeline';
import { WebGPUMeshPipeline } from './webgpuPipeline';
import type { RenderBackend } from './wgslShaders';

export interface RenderOptions {
  backend?: RenderBackend;
  showSafeFrames?: boolean;
  showDepthGrid?: boolean;
  cameraOrbitOffset?: [number, number];
  cameraZoomScale?: number;
}

export interface RenderStats {
  frameIndex: number;
  timeSec: number;
  contentHash: string;
  renderTimeMs: number;
  activeLayerCount: number;
  backendUsed: 'webgpu' | 'webgl2' | 'cpu';
  evaluated: EvaluatedFrame;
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

export class KinetaRenderer {
  private targetCanvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private backdropCanvas: HTMLCanvasElement;
  private backdropCtx: CanvasRenderingContext2D;
  private bloomCanvas: HTMLCanvasElement;
  private bloomCtx: CanvasRenderingContext2D;
  private webgpuPipeline: WebGPUMeshPipeline;
  private webglPipeline: WebGL2MeshPipeline;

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

    this.webgpuPipeline = new WebGPUMeshPipeline();
    this.webglPipeline = new WebGL2MeshPipeline({
      preserveDrawingBuffer: options.preserveDrawingBuffer ?? false,
    });
  }

  public renderFrame(
    project: KinetaProject,
    frameIndex: number,
    options: RenderOptions = {}
  ): RenderStats {
    const t0 = performance.now();
    const evaluated = evaluateSceneFrame(project, frameIndex);
    const { width, height } = evaluated;

    if (this.targetCanvas.width !== width || this.targetCanvas.height !== height) {
      this.targetCanvas.width = width;
      this.targetCanvas.height = height;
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
    const viewProj = mat4Multiply(
      mat4Perspective(camera.fov, aspect, camera.near, camera.far),
      mat4LookAt(camera.position, camera.target)
    );

    const ctx = this.ctx;
    ctx.save();
    ctx.clearRect(0, 0, width, height);

    const { skyTopColor, skyBottomColor, fog, bloom } = evaluated.environment;
    if (skyTopColor !== skyBottomColor) {
      const skyGrad = ctx.createLinearGradient(0, 0, 0, height);
      skyGrad.addColorStop(0, skyTopColor);
      skyGrad.addColorStop(1, skyBottomColor);
      ctx.fillStyle = skyGrad;
    } else {
      ctx.fillStyle = evaluated.backgroundColor || '#121214';
    }
    ctx.fillRect(0, 0, width, height);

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

    if (options.showDepthGrid) {
      this.drawDepthGrid(ctx, viewProj, width, height, project.physics?.floorY ?? -220);
    }

    const requestedBackend = options.backend ?? 'auto';
    const canWebGPU = this.webgpuPipeline.isAvailable();
    const canWebGL2 = this.webglPipeline.isAvailable();

    const backendUsed: RenderStats['backendUsed'] =
      requestedBackend === 'cpu'
        ? 'cpu'
        : (requestedBackend === 'auto' || requestedBackend === 'webgpu') && canWebGPU
          ? 'webgpu'
          : canWebGL2
            ? 'webgl2'
            : 'cpu';

    const defaultFloorY = project.physics?.floorY ?? -160;

    for (const evLayer of evaluated.layers) {
      const dofBlur = this.computeDofBlur(camera, evLayer.cameraDistance);
      const totalBlur = evLayer.blur + dofBlur;

      ctx.save();
      if (totalBlur > 0.25) {
        ctx.filter = `blur(${totalBlur.toFixed(1)}px)`;
      }

      if (evLayer.kind === '3d') {
        if (evLayer.layer.castGroundShadow) {
          this.draw3DGroundShadow(
            ctx,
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
            fog
          );
          if (gpuCanvas) {
            ctx.drawImage(gpuCanvas, 0, 0, width, height);
          } else {
            render3DMeshSoftware(ctx, width, height, camera, evaluated.lights, evLayer, fog);
          }
        } else if (backendUsed === 'webgl2') {
          const glCanvas = this.webglPipeline.renderSingleMesh(
            width,
            height,
            camera,
            evaluated.lights,
            evLayer,
            fog
          );
          if (glCanvas) {
            ctx.drawImage(glCanvas, 0, 0, width, height);
          } else {
            render3DMeshSoftware(ctx, width, height, camera, evaluated.lights, evLayer, fog);
          }
        } else {
          render3DMeshSoftware(ctx, width, height, camera, evaluated.lights, evLayer, fog);
        }
      } else if (evLayer.kind === '2.5d') {
        this.render25DPlane(ctx, viewProj, width, height, camera.position, evLayer);
      } else if (evLayer.kind === '2.7d') {
        this.render27DLayer(ctx, viewProj, width, height, camera.position, evLayer);
      } else if (evLayer.kind === 'particles') {
        this.renderParticlesLayer(ctx, viewProj, width, height, evLayer);
      } else if (evLayer.kind === '2d') {
        this.render2DLayer(ctx, viewProj, width, height, camera.position, evLayer);
      }

      ctx.restore();
    }

    if (bloom.enabled && bloom.intensity > 0.01) {
      this.applyBloomPass(ctx, width, height, bloom.threshold, bloom.intensity);
    }

    if (evaluated.activeCaption) {
      this.renderKineticCaption(ctx, width, height, evaluated.activeCaption);
    }

    if (options.showSafeFrames) {
      this.drawSafeFrames(ctx, width, height);
    }

    ctx.restore();

    return {
      frameIndex: evaluated.frameIndex,
      timeSec: evaluated.timeSec,
      contentHash: evaluated.contentHash,
      renderTimeMs: performance.now() - t0,
      activeLayerCount: evaluated.layers.length,
      backendUsed,
      evaluated,
    };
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

    // Bright-pass threshold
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

    // Separable 5-tap box blur (horizontal then vertical)
    const tmp = new Uint8ClampedArray(data.length);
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

    // 1. Optional elliptical ground shadow onto 3D floor plane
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

    // 2. Project sprite / rig center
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

      // Draw Y-up stickman geometry by flipping Y to Canvas Y-down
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

      // Safety vest polygon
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

      // Head
      ctx.fillStyle = '#181B20';
      ctx.strokeStyle = geom.inkColor;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(geom.headCenter[0], geom.headCenter[1], geom.headRadius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Helmet dome
      ctx.fillStyle = geom.helmetColor;
      ctx.beginPath();
      ctx.arc(geom.helmetArcCenter[0], geom.helmetArcCenter[1], geom.helmetRadius, 0.1, Math.PI - 0.1);
      ctx.closePath();
      ctx.fill();

      // Facial expression in Y-up coordinates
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
      if (v.fill) {
        ctx.fillStyle = v.fill;
        ctx.fill();
      }
      if (v.stroke) {
        ctx.strokeStyle = v.stroke;
        ctx.lineWidth = v.strokeWidth ?? 2;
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

      const widths = glyphs.map((g) => ctx.measureText(g.text).width + g.text.length * spacing);
      const totalWidth = widths.reduce((sum, w) => sum + w, 0);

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
    this.webgpuPipeline.dispose();
    this.webglPipeline.dispose();
  }
}
