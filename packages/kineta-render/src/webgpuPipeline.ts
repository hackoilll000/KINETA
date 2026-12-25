import type { EvaluatedCamera, EvaluatedLayer, LightRig, Vec3 } from '@kineta/schema';
import {
  getProceduralMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  vec3Normalize,
} from './math3d';
import { parseHexColorRgb } from './webgl2Pipeline';
import { KINETA_WGSL_PBR_SHADER } from './wgslShaders';

interface GpuLikeBuffer {
  destroy(): void;
}
interface GpuLikeTexture {
  createView(): unknown;
  destroy(): void;
}
interface GpuLikeDevice {
  createShaderModule(desc: { code: string }): unknown;
  createRenderPipeline(desc: Record<string, unknown>): unknown;
  createBuffer(desc: { size: number; usage: number }): GpuLikeBuffer;
  createTexture(desc: Record<string, unknown>): GpuLikeTexture;
  createBindGroup(desc: Record<string, unknown>): unknown;
  createCommandEncoder(): {
    beginRenderPass(desc: Record<string, unknown>): {
      setPipeline(p: unknown): void;
      setBindGroup(idx: number, bg: unknown): void;
      setVertexBuffer(slot: number, buf: GpuLikeBuffer): void;
      setIndexBuffer(buf: GpuLikeBuffer, fmt: string): void;
      drawIndexed(count: number): void;
      end(): void;
    };
    finish(): unknown;
  };
  queue: {
    writeBuffer(buf: GpuLikeBuffer, offset: number, data: ArrayBufferView): void;
    submit(cmds: unknown[]): void;
  };
  destroy(): void;
}
interface GpuCanvasContext {
  configure(desc: Record<string, unknown>): void;
  getCurrentTexture(): { createView(): unknown };
}

const GPU_BUFFER_USAGE = {
  VERTEX: 0x0020,
  INDEX: 0x0010,
  UNIFORM: 0x0040,
  COPY_DST: 0x0008,
};
const GPU_TEXTURE_USAGE = {
  RENDER_ATTACHMENT: 0x0010,
};

/**
 * Tier-1 WebGPU + WGSL 3D mesh pipeline.
 * Lazily acquires GPUAdapter/GPUDevice via navigator.gpu and falls back cleanly if unavailable.
 */
export class WebGPUMeshPipeline {
  private canvas: HTMLCanvasElement;
  private context: GpuCanvasContext | null = null;
  private device: GpuLikeDevice | null = null;
  private pipeline: unknown = null;
  private uniformBuffer: GpuLikeBuffer | null = null;
  private depthTexture: GpuLikeTexture | null = null;
  private depthSize: [number, number] = [0, 0];
  private format = 'bgra8unorm';
  private initStarted = false;
  private ready = false;

  constructor() {
    this.canvas = document.createElement('canvas');
    void this.initAsync();
  }

  public isAvailable(): boolean {
    return this.ready && Boolean(this.device && this.context && this.pipeline);
  }

  private async initAsync(): Promise<void> {
    if (this.initStarted || typeof navigator === 'undefined' || !('gpu' in navigator)) {
      return;
    }
    this.initStarted = true;
    try {
      const gpu = (
        navigator as unknown as {
          gpu?: {
            requestAdapter: () => Promise<{ requestDevice: () => Promise<GpuLikeDevice> } | null>;
            getPreferredCanvasFormat?: () => string;
          };
        }
      ).gpu;
      if (!gpu) return;

      const adapter = await gpu.requestAdapter();
      if (!adapter) return;
      const device = await adapter.requestDevice();
      const ctx = this.canvas.getContext('webgpu') as unknown as GpuCanvasContext | null;
      if (!ctx) return;

      this.format = gpu.getPreferredCanvasFormat ? gpu.getPreferredCanvasFormat() : 'bgra8unorm';
      ctx.configure({
        device,
        format: this.format,
        alphaMode: 'premultiplied',
      });

      const shaderModule = device.createShaderModule({ code: KINETA_WGSL_PBR_SHADER });
      const pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: {
          module: shaderModule,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 12,
              attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
            },
            {
              arrayStride: 12,
              attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x3' }],
            },
          ],
        },
        fragment: {
          module: shaderModule,
          entryPoint: 'fs_main',
          targets: [
            {
              format: this.format,
              blend: {
                color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              },
            },
          ],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          depthWriteEnabled: true,
          depthCompare: 'less',
          format: 'depth24plus',
        },
      });

      const uniformBuffer = device.createBuffer({
        size: 256,
        usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
      });

      this.device = device;
      this.context = ctx;
      this.pipeline = pipeline;
      this.uniformBuffer = uniformBuffer;
      this.ready = true;
    } catch {
      this.ready = false;
    }
  }

  public renderSingleMesh(
    width: number,
    height: number,
    camera: EvaluatedCamera,
    lights: LightRig[],
    evLayer: EvaluatedLayer
  ): HTMLCanvasElement | null {
    if (!this.isAvailable() || !this.device || !this.context || !this.uniformBuffer) {
      return null;
    }
    if (evLayer.layer.kind !== '3d') return null;

    const device = this.device;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.context.configure({
        device,
        format: this.format,
        alphaMode: 'premultiplied',
      });
    }

    if (this.depthSize[0] !== width || this.depthSize[1] !== height || !this.depthTexture) {
      this.depthTexture?.destroy();
      this.depthTexture = device.createTexture({
        size: [width, height],
        format: 'depth24plus',
        usage: GPU_TEXTURE_USAGE.RENDER_ATTACHMENT,
      });
      this.depthSize = [width, height];
    }

    const aspect = width / Math.max(1, height);
    const proj = mat4Perspective(camera.fov, aspect, camera.near, camera.far);
    const view = mat4LookAt(camera.position, camera.target);
    const viewProj = mat4Multiply(proj, view);
    const model = mat4FromTRS(evLayer.position, evLayer.rotation, evLayer.scale);

    const key = lights.find((l) => l.type === 'directional') ?? lights[0];
    const rim = lights.find((l) => l.type === 'point');
    const keyDir = vec3Normalize((key?.position as Vec3 | undefined) ?? [400, 500, 600]);
    const rimPos = (rim?.position as Vec3 | undefined) ?? [-420, -240, -320];
    const keyRgb = parseHexColorRgb(key?.color ?? '#F5F5F0');
    const rimRgb = parseHexColorRgb(rim?.color ?? '#B8C2D4');
    const mat = evLayer.layer.material;
    const baseRgb = parseHexColorRgb(mat.color);

    // Pack FrameUniforms (56 floats = 224 bytes, padded to 256)
    const uniforms = new Float32Array(64);
    uniforms.set(viewProj, 0);
    uniforms.set(model, 16);
    uniforms.set([camera.position[0], camera.position[1], camera.position[2], 1], 32);
    uniforms.set([keyDir[0], keyDir[1], keyDir[2], 0], 36);
    uniforms.set([keyRgb[0], keyRgb[1], keyRgb[2], key?.intensity ?? 1.2], 40);
    uniforms.set([rimPos[0], rimPos[1], rimPos[2], 1], 44);
    uniforms.set([rimRgb[0], rimRgb[1], rimRgb[2], rim?.intensity ?? 0.9], 48);
    uniforms.set([baseRgb[0], baseRgb[1], baseRgb[2], 1], 52);
    uniforms.set(
      [
        mat.metalness,
        mat.roughness,
        evLayer.emissiveIntensityOverride ?? mat.emissiveIntensity ?? 0,
        evLayer.opacity,
      ],
      56
    );
    device.queue.writeBuffer(this.uniformBuffer, 0, uniforms);

    const mesh = getProceduralMesh(
      evLayer.layer.meshType,
      evLayer.layer.radius ?? 120,
      evLayer.layer.segments ?? 24
    );

    const posBuf = device.createBuffer({
      size: Math.max(16, Math.ceil(mesh.positions.byteLength / 4) * 4),
      usage: GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(posBuf, 0, mesh.positions);

    const normBuf = device.createBuffer({
      size: Math.max(16, Math.ceil(mesh.normals.byteLength / 4) * 4),
      usage: GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(normBuf, 0, mesh.normals);

    const idxBytes = Math.max(16, Math.ceil(mesh.indices.byteLength / 4) * 4);
    const idxBuf = device.createBuffer({
      size: idxBytes,
      usage: GPU_BUFFER_USAGE.INDEX | GPU_BUFFER_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(idxBuf, 0, mesh.indices);

    const layout = (this.pipeline as { getBindGroupLayout(i: number): unknown }).getBindGroupLayout(0);
    const bindGroup = device.createBindGroup({
      layout,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, posBuf);
    pass.setVertexBuffer(1, normBuf);
    pass.setIndexBuffer(idxBuf, 'uint16');
    pass.drawIndexed(mesh.indices.length);
    pass.end();

    device.queue.submit([encoder.finish()]);

    posBuf.destroy();
    normBuf.destroy();
    idxBuf.destroy();

    return this.canvas;
  }

  public dispose(): void {
    this.depthTexture?.destroy();
    this.uniformBuffer?.destroy();
    this.device?.destroy();
    this.depthTexture = null;
    this.uniformBuffer = null;
    this.device = null;
    this.ready = false;
  }
}
