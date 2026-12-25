import { evaluateVoronoiFracture } from '@kineta/physics';
import type {
  EvaluatedCamera,
  EvaluatedLayer,
  FogConfig,
  Layer3D,
  LightRig,
  ProceduralTextureType,
  ShadingModel,
  Vec3,
} from '@kineta/schema';
import {
  getLayerMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  type MeshGeometry,
  vec3Normalize,
} from './math3d';
import { applyLinearBlendSkinning } from './skeleton';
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

interface CachedGpuMeshBuffers {
  posBuf: GpuLikeBuffer;
  normBuf: GpuLikeBuffer;
  colorBuf: GpuLikeBuffer;
  idxBuf: GpuLikeBuffer;
  indexCount: number;
  hasVertexColors: boolean;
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

function shadingModelToId(model?: ShadingModel): number {
  switch (model) {
    case 'cel':
      return 1;
    case 'unlit':
      return 2;
    case 'glass':
      return 3;
    case 'water':
      return 4;
    default:
      return 0;
  }
}

function procTextureToId(type?: ProceduralTextureType): number {
  switch (type) {
    case 'perlin':
      return 1;
    case 'worley':
      return 2;
    case 'wood':
      return 3;
    case 'marble':
      return 4;
    case 'brick':
      return 5;
    case 'waterRipple':
      return 6;
    case 'grid':
      return 7;
    default:
      return 0;
  }
}

function layerMeshCacheKey(layer: Layer3D, frameIndex: number): string {
  const radius = layer.radius ?? 120;
  const segs = layer.radialSegments ?? layer.segments ?? 24;
  if (layer.meshType === 'cloth') return `cloth:${layer.id}:${frameIndex}`;
  if (layer.meshType === 'instanced') return `inst:${layer.id}:${frameIndex}`;
  if (layer.skinWeights && layer.skinWeights.length > 0) return `skinned:${layer.id}:${frameIndex}`;
  switch (layer.meshType) {
    case 'cylinder':
      return `cyl:${layer.radiusTop ?? radius}:${layer.radiusBottom ?? radius}:${layer.height ?? radius * 2}:${segs}`;
    case 'cone':
      return `cone:${layer.radiusBottom ?? radius}:${layer.height ?? radius * 2}:${segs}`;
    case 'capsule':
      return `cap:${radius}:${layer.height ?? radius * 2.5}:${segs}`;
    case 'plane': {
      const n = layer.heightNoise;
      return `plane:${layer.width ?? radius * 4}:${layer.depth ?? layer.width ?? radius * 4}:${layer.subdivisionsX ?? 16}:${layer.subdivisionsZ ?? 16}:${n ? `${n.amplitude}:${n.frequency}:${n.seed}` : 'flat'}`;
    }
    case 'customMesh':
      return `custom:${layer.id}:${layer.vertices?.length ?? 0}:${layer.indices?.length ?? 0}:${layer.vertexColors?.length ?? 0}`;
    case 'gltf':
      return `gltf:${layer.id}:${layer.gltfUrl ?? 'inline'}`;
    default:
      return `${layer.meshType}:${Math.round(radius)}:${segs}`;
  }
}

function destroyCachedBuffers(buf: CachedGpuMeshBuffers): void {
  buf.posBuf.destroy();
  buf.normBuf.destroy();
  buf.colorBuf.destroy();
  buf.idxBuf.destroy();
}

/**
 * Tier-1 WebGPU + WGSL 3D mesh pipeline (PBR + NPR Cel + Outlines + Procedural 3D Textures).
 */
export class WebGPUMeshPipeline {
  private canvas: HTMLCanvasElement;
  private context: GpuCanvasContext | null = null;
  private device: GpuLikeDevice | null = null;
  private pipeline: unknown = null;
  private outlinePipeline: unknown = null;
  private uniformBuffer: GpuLikeBuffer | null = null;
  private depthTexture: GpuLikeTexture | null = null;
  private depthSize: [number, number] = [0, 0];
  private meshBufferCache = new Map<string, CachedGpuMeshBuffers>();
  private dynamicLayerBuffers = new Map<string, { key: string; buffers: CachedGpuMeshBuffers }>();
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
      const vertexBuffers = [
        {
          arrayStride: 12,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        },
        {
          arrayStride: 12,
          attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x3' }],
        },
        {
          arrayStride: 12,
          attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x3' }],
        },
      ];
      const targets = [
        {
          format: this.format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        },
      ];
      const depthStencil = {
        depthWriteEnabled: true,
        depthCompare: 'less',
        format: 'depth24plus',
      };

      const pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: shaderModule, entryPoint: 'vs_main', buffers: vertexBuffers },
        fragment: { module: shaderModule, entryPoint: 'fs_main', targets },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil,
      });

      const outlinePipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: shaderModule, entryPoint: 'vs_outline', buffers: vertexBuffers },
        fragment: { module: shaderModule, entryPoint: 'fs_outline', targets },
        primitive: { topology: 'triangle-list', cullMode: 'front' },
        depthStencil,
      });

      const uniformBuffer = device.createBuffer({
        size: 368,
        usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
      });

      this.device = device;
      this.context = ctx;
      this.pipeline = pipeline;
      this.outlinePipeline = outlinePipeline;
      this.uniformBuffer = uniformBuffer;
      this.ready = true;
    } catch {
      this.ready = false;
    }
  }

  private uploadMeshBuffers(device: GpuLikeDevice, mesh: MeshGeometry): CachedGpuMeshBuffers {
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

    const hasVertexColors = Boolean(mesh.colors && mesh.colors.length === mesh.positions.length);
    const colorData =
      hasVertexColors && mesh.colors
        ? mesh.colors
        : new Float32Array(mesh.positions.length).fill(1);
    const colorBuf = device.createBuffer({
      size: Math.max(16, Math.ceil(colorData.byteLength / 4) * 4),
      usage: GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(colorBuf, 0, colorData);

    const idxBytes = Math.max(16, Math.ceil(mesh.indices.byteLength / 4) * 4);
    const idxBuf = device.createBuffer({
      size: idxBytes,
      usage: GPU_BUFFER_USAGE.INDEX | GPU_BUFFER_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(idxBuf, 0, mesh.indices);

    return {
      posBuf,
      normBuf,
      colorBuf,
      idxBuf,
      indexCount: mesh.indices.length,
      hasVertexColors,
    };
  }

  private getOrCreateMeshBuffers(
    device: GpuLikeDevice,
    evLayer: EvaluatedLayer,
    frameIndex: number,
    fps: number
  ): CachedGpuMeshBuffers {
    const layer = evLayer.layer as Layer3D;
    const isDynamic =
      layer.meshType === 'cloth' ||
      layer.meshType === 'instanced' ||
      Boolean(layer.skinWeights && layer.skinWeights.length > 0);
    const key = layerMeshCacheKey(layer, frameIndex);

    if (isDynamic) {
      const prev = this.dynamicLayerBuffers.get(layer.id);
      if (prev && prev.key === key) return prev.buffers;
      if (prev) destroyCachedBuffers(prev.buffers);

      const baseMesh = getLayerMesh(layer, frameIndex, fps);
      const skinnedPos =
        layer.skinWeights && evLayer.evaluatedBones
          ? applyLinearBlendSkinning(baseMesh.positions, layer.skinWeights, evLayer.evaluatedBones)
          : baseMesh.positions;
      const mesh: MeshGeometry = { ...baseMesh, positions: skinnedPos };
      const buffers = this.uploadMeshBuffers(device, mesh);
      this.dynamicLayerBuffers.set(layer.id, { key, buffers });
      return buffers;
    }

    const existing = this.meshBufferCache.get(key);
    if (existing) return existing;

    const mesh = getLayerMesh(layer, frameIndex, fps);
    const cached = this.uploadMeshBuffers(device, mesh);
    this.meshBufferCache.set(key, cached);
    return cached;
  }

  public renderSingleMesh(
    width: number,
    height: number,
    camera: EvaluatedCamera,
    lights: LightRig[],
    evLayer: EvaluatedLayer,
    fog?: FogConfig,
    frameIndex = 0,
    fps = 30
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
    const baseModel =
      evLayer.worldMatrix.length === 16
        ? new Float32Array(evLayer.worldMatrix)
        : mat4FromTRS(evLayer.position, evLayer.rotation, evLayer.scale);

    const layer = evLayer.layer;
    // If shattered fracture, draw shards cleanly via merged shard mesh or fallback to base mesh before triggerTimeSec
    let meshBuffers: CachedGpuMeshBuffers;
    if (layer.fracture && evLayer.localTimeSec >= layer.fracture.triggerTimeSec) {
      const frac = evaluateVoronoiFracture(
        layer.fracture,
        layer.radius ?? 90,
        evLayer.localTimeSec,
        -620,
        layer.groundY ?? -140
      );
      const posList: number[] = [];
      const normList: number[] = [];
      const idxList: number[] = [];
      for (const sh of frac.shards) {
        const sm = mat4FromTRS(sh.offset, sh.rotationDeg, [1, 1, 1]);
        const vBase = posList.length / 3;
        for (let v = 0; v < sh.vertices.length; v += 3) {
          const p = [sh.vertices[v], sh.vertices[v + 1], sh.vertices[v + 2]];
          posList.push(
            sm[0] * p[0] + sm[4] * p[1] + sm[8] * p[2] + sm[12],
            sm[1] * p[0] + sm[5] * p[1] + sm[9] * p[2] + sm[13],
            sm[2] * p[0] + sm[6] * p[1] + sm[10] * p[2] + sm[14]
          );
          normList.push(0, 1, 0);
        }
        for (let idx = 0; idx < sh.indices.length; idx++) {
          idxList.push(vBase + sh.indices[idx]);
        }
      }
      const prev = this.dynamicLayerBuffers.get(`frac:${layer.id}`);
      if (prev) destroyCachedBuffers(prev.buffers);
      meshBuffers = this.uploadMeshBuffers(device, {
        positions: new Float32Array(posList),
        normals: new Float32Array(normList),
        indices: new Uint32Array(idxList),
        wireEdges: new Uint32Array(0),
      });
      this.dynamicLayerBuffers.set(`frac:${layer.id}`, {
        key: `frac:${frameIndex}`,
        buffers: meshBuffers,
      });
    } else {
      meshBuffers = this.getOrCreateMeshBuffers(device, evLayer, frameIndex, fps);
    }

    const key = lights.find((l) => l.type === 'directional' || l.type === 'spot') ?? lights[0];
    const rim = lights.find((l) => l.type === 'point');
    const keyDir = vec3Normalize(
      (key?.position as Vec3 | undefined) ?? (key?.direction as Vec3 | undefined) ?? [400, 500, 600]
    );
    const rimPos = (rim?.position as Vec3 | undefined) ?? [-420, -240, -320];
    const keyRgb = parseHexColorRgb(key?.color ?? '#F5F5F0');
    const rimRgb = parseHexColorRgb(rim?.color ?? '#B8C2D4');
    const mat = layer.material;
    const baseRgb = parseHexColorRgb(evLayer.colorOverride ?? mat.color);
    const fogRgb = parseHexColorRgb(fog?.color ?? '#121214');
    const sssRgb = parseHexColorRgb(mat.subsurfaceColor ?? mat.color);
    const rawProc = mat.proceduralTexture;
    const proc = typeof rawProc === 'string' ? { type: rawProc } : rawProc;
    const procColorA = parseHexColorRgb(proc?.colorA ?? mat.color);
    const procColorB = parseHexColorRgb(proc?.colorB ?? '#FFFFFF');
    const outlineRgb = parseHexColorRgb(mat.outlineColor ?? '#0B0C10');

    const uniforms = new Float32Array(92);
    uniforms.set(viewProj, 0);
    uniforms.set(baseModel, 16);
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
    uniforms.set([fogRgb[0], fogRgb[1], fogRgb[2], fog?.enabled ? 1 : 0], 60);
    uniforms.set(
      [
        fog?.near ?? 400,
        fog?.far ?? 2000,
        meshBuffers.hasVertexColors ? 1 : 0,
        frameIndex / Math.max(1, fps),
      ],
      64
    );
    uniforms.set(
      [
        shadingModelToId(mat.shadingModel),
        mat.celBands ?? 4,
        mat.rimPower ?? 3,
        mat.rimIntensity ?? 0.25,
      ],
      68
    );
    uniforms.set([sssRgb[0], sssRgb[1], sssRgb[2], mat.subsurfaceIntensity ?? 0], 72);
    uniforms.set([procColorA[0], procColorA[1], procColorA[2], procTextureToId(proc?.type)], 76);
    uniforms.set([procColorB[0], procColorB[1], procColorB[2], proc?.scale ?? 0.02], 80);
    uniforms.set(
      [proc?.seed ?? 1, mat.bumpStrength ?? proc?.bumpStrength ?? 0, proc?.speed ?? 0, mat.outlineWidth ?? 0],
      84
    );
    uniforms.set([outlineRgb[0], outlineRgb[1], outlineRgb[2], mat.ior ?? 1.45], 88);
    device.queue.writeBuffer(this.uniformBuffer, 0, uniforms);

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

    if ((mat.outlineWidth ?? 0) > 0.01 && this.outlinePipeline) {
      const outLayout = (
        this.outlinePipeline as { getBindGroupLayout(i: number): unknown }
      ).getBindGroupLayout(0);
      const outBindGroup = device.createBindGroup({
        layout: outLayout,
        entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
      });
      pass.setPipeline(this.outlinePipeline);
      pass.setBindGroup(0, outBindGroup);
      pass.setVertexBuffer(0, meshBuffers.posBuf);
      pass.setVertexBuffer(1, meshBuffers.normBuf);
      pass.setVertexBuffer(2, meshBuffers.colorBuf);
      pass.setIndexBuffer(meshBuffers.idxBuf, 'uint32');
      pass.drawIndexed(meshBuffers.indexCount);
    }

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, meshBuffers.posBuf);
    pass.setVertexBuffer(1, meshBuffers.normBuf);
    pass.setVertexBuffer(2, meshBuffers.colorBuf);
    pass.setIndexBuffer(meshBuffers.idxBuf, 'uint32');
    pass.drawIndexed(meshBuffers.indexCount);
    pass.end();

    device.queue.submit([encoder.finish()]);

    return this.canvas;
  }

  public dispose(): void {
    for (const cached of this.meshBufferCache.values()) {
      destroyCachedBuffers(cached);
    }
    for (const entry of this.dynamicLayerBuffers.values()) {
      destroyCachedBuffers(entry.buffers);
    }
    this.meshBufferCache.clear();
    this.dynamicLayerBuffers.clear();
    this.depthTexture?.destroy();
    this.uniformBuffer?.destroy();
    this.device?.destroy();
    this.depthTexture = null;
    this.uniformBuffer = null;
    this.device = null;
    this.ready = false;
  }
}
