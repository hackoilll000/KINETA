import {
  evaluateSceneFrame,
  type EvaluatedFrame,
  type EvaluatedLayer,
  type KinetaProject,
  type Layer25D,
  type Layer2D,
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
import { WebGL2MeshPipeline } from './webgl2Pipeline';
import { WebGPUMeshPipeline } from './webgpuPipeline';
import type { RenderBackend } from './wgslShaders';

export interface RenderOptions {
  backend?: RenderBackend;
  showSafeFrames?: boolean;
  showDepthGrid?: boolean;
  cameraOrbitOffset?: [number, number]; // [yawDeg, pitchDeg] interactive preview orbit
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

    // Apply optional interactive camera orbit offset for Studio viewport inspection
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

    // Background fill + subtle studio radial vignette
    ctx.fillStyle = evaluated.backgroundColor || '#121214';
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
    grad.addColorStop(1, 'rgba(0, 0, 0, 0.35)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    if (options.showDepthGrid) {
      this.drawDepthGrid(ctx, viewProj, width, height);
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

    // Composite all depth-sorted layers in shared 3D space
    for (const evLayer of evaluated.layers) {
      const dofBlur = this.computeDofBlur(camera, evLayer.cameraDistance);
      const totalBlur = evLayer.blur + dofBlur;

      ctx.save();
      if (totalBlur > 0.25) {
        ctx.filter = `blur(${totalBlur.toFixed(1)}px)`;
      }

      if (evLayer.kind === '3d') {
        if (backendUsed === 'webgpu') {
          const gpuCanvas = this.webgpuPipeline.renderSingleMesh(
            width,
            height,
            camera,
            evaluated.lights,
            evLayer
          );
          if (gpuCanvas) {
            ctx.drawImage(gpuCanvas, 0, 0, width, height);
          } else {
            render3DMeshSoftware(ctx, width, height, camera, evaluated.lights, evLayer);
          }
        } else if (backendUsed === 'webgl2') {
          const glCanvas = this.webglPipeline.renderSingleMesh(
            width,
            height,
            camera,
            evaluated.lights,
            evLayer
          );
          if (glCanvas) {
            ctx.drawImage(glCanvas, 0, 0, width, height);
          } else {
            render3DMeshSoftware(ctx, width, height, camera, evaluated.lights, evLayer);
          }
        } else {
          render3DMeshSoftware(ctx, width, height, camera, evaluated.lights, evLayer);
        }
      } else if (evLayer.kind === '2.5d') {
        this.render25DPlane(ctx, viewProj, width, height, camera.position, evLayer);
      } else if (evLayer.kind === '2d') {
        this.render2DLayer(ctx, viewProj, width, height, camera.position, evLayer);
      }

      ctx.restore();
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

    // 2.5D pseudo-3D tilt compression from Y/X rotation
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

    // Cast shadow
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

    // Real frosted glass backdrop blur sampling from rendered buffer behind this card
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

    // Tinted glass fill
    drawRoundedRectPath(ctx, x, y, w, h, cornerR);
    ctx.fillStyle = glass.tint || '#181B20';
    ctx.globalAlpha = evLayer.opacity * (glass.opacity ?? 0.78);
    ctx.fill();

    // Subtle specular top bevel gradient
    ctx.globalAlpha = evLayer.opacity;
    const bevel = ctx.createLinearGradient(x, y, x, y + h);
    bevel.addColorStop(0, `rgba(245, 245, 240, ${(glass.bevelHighlight ?? 0.25) * 0.22})`);
    bevel.addColorStop(0.4, 'rgba(245, 245, 240, 0.02)');
    bevel.addColorStop(1, 'rgba(0, 0, 0, 0.18)');
    ctx.fillStyle = bevel;
    ctx.fill();

    // Crisp hairline border
    ctx.strokeStyle = glass.borderColor ?? 'rgba(245, 245, 240, 0.14)';
    ctx.lineWidth = Math.max(1, (glass.borderWidth ?? 1) * perspScale);
    ctx.stroke();

    // Card Typography Content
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

    // Subtle parallax corner tick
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

      // Measure total width including letterSpacing
      const widths = glyphs.map((g) => ctx.measureText(g.text).width + (g.text.length * spacing));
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

  private drawDepthGrid(
    ctx: CanvasRenderingContext2D,
    viewProj: Mat4,
    width: number,
    height: number
  ): void {
    ctx.save();
    ctx.strokeStyle = 'rgba(226, 228, 233, 0.09)';
    ctx.lineWidth = 1;
    const yFloor = -220;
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

    // 90% Action Safe
    ctx.strokeStyle = 'rgba(226, 228, 233, 0.22)';
    ctx.strokeRect(width * 0.05, height * 0.05, width * 0.9, height * 0.9);

    // 80% Title Safe
    ctx.strokeStyle = 'rgba(226, 228, 233, 0.14)';
    ctx.strokeRect(width * 0.1, height * 0.1, width * 0.8, height * 0.8);

    // Center reticle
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
