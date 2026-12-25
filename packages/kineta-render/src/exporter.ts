import { getTotalFrameCount, type KinetaProject } from '@kineta/schema';
import { KinetaRenderer } from './renderer';
import type { RenderBackend } from './wgslShaders';
import { KinetaWorkerPool } from './workerPool';
import { KinetaWorkerPool } from './workerPool';

export interface ExportProgress {
  currentFrame: number;
  totalFrames: number;
  percent: number;
  phase: 'rendering' | 'encoding' | 'complete';
}

export function exportSingleFramePng(
  canvas: HTMLCanvasElement,
  filename: string
): void {
  const url = canvas.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
}

// --- Minimal zero-dependency deterministic EBML / WebM video muxer ---

function encodeVint(value: number): Uint8Array {
  if (value < 0x7f) return new Uint8Array([0x80 | value]);
  if (value < 0x3fff) return new Uint8Array([0x40 | (value >> 8), value & 0xff]);
  if (value < 0x1fffff) {
    return new Uint8Array([0x20 | (value >> 16), (value >> 8) & 0xff, value & 0xff]);
  }
  return new Uint8Array([
    0x10 | (value >>> 24),
    (value >>> 16) & 0xff,
    (value >>> 8) & 0xff,
    value & 0xff,
  ]);
}

function encodeSizeUnknown(): Uint8Array {
  return new Uint8Array([0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
}

function encodeUint(value: number): Uint8Array {
  if (value === 0) return new Uint8Array([0]);
  const bytes: number[] = [];
  let v = Math.floor(value);
  while (v > 0) {
    bytes.unshift(v & 0xff);
    v = Math.floor(v / 256);
  }
  return new Uint8Array(bytes);
}

function encodeFloat64(value: number): Uint8Array {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, value, false);
  return new Uint8Array(buf);
}

function encodeAscii(str: string): Uint8Array {
  const out = new Uint8Array(str.length);
  for (let i = 0; i < str.length; i++) {
    out[i] = str.charCodeAt(i) & 0x7f;
  }
  return out;
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

function ebmlElement(idHex: number[], payload: Uint8Array): Uint8Array {
  return concatBytes([new Uint8Array(idHex), encodeVint(payload.length), payload]);
}

class MinimalWebMMuxer {
  private readonly clusters: Uint8Array[] = [];
  private currentClusterTimeMs = 0;
  private currentBlocks: Uint8Array[] = [];
  private readonly codecId: string;
  private readonly width: number;
  private readonly height: number;
  private readonly durationMs: number;

  constructor(width: number, height: number, durationMs: number, codecId: 'V_VP8' | 'V_VP9') {
    this.width = width;
    this.height = height;
    this.durationMs = durationMs;
    this.codecId = codecId;
  }

  public addVideoChunk(data: Uint8Array, timestampUs: number, isKeyFrame: boolean): void {
    const timeMs = Math.max(0, Math.round(timestampUs / 1000));
    if (
      this.currentBlocks.length === 0 ||
      timeMs - this.currentClusterTimeMs > 10000 ||
      (isKeyFrame && timeMs > this.currentClusterTimeMs)
    ) {
      this.flushCluster();
      this.currentClusterTimeMs = timeMs;
    }

    const relMs = Math.max(-32768, Math.min(32767, timeMs - this.currentClusterTimeMs));
    const header = new Uint8Array(4);
    header[0] = 0x81; // Track #1 as VINT
    header[1] = (relMs >> 8) & 0xff;
    header[2] = relMs & 0xff;
    header[3] = isKeyFrame ? 0x80 : 0x00;

    const simpleBlock = ebmlElement([0xa3], concatBytes([header, data]));
    this.currentBlocks.push(simpleBlock);
  }

  private flushCluster(): void {
    if (this.currentBlocks.length === 0) return;
    const timecodeEl = ebmlElement([0xe7], encodeUint(this.currentClusterTimeMs));
    const clusterPayload = concatBytes([timecodeEl, ...this.currentBlocks]);
    this.clusters.push(ebmlElement([0x1f, 0x43, 0xb6, 0x75], clusterPayload));
    this.currentBlocks = [];
  }

  public finalize(): Blob {
    this.flushCluster();

    const ebmlHeader = ebmlElement(
      [0x1a, 0x45, 0xdf, 0xa3],
      concatBytes([
        ebmlElement([0x42, 0x86], encodeUint(1)), // EBMLVersion
        ebmlElement([0x42, 0xf7], encodeUint(1)), // EBMLReadVersion
        ebmlElement([0x42, 0xf2], encodeUint(4)), // EBMLMaxIDLength
        ebmlElement([0x42, 0xf3], encodeUint(8)), // EBMLMaxSizeLength
        ebmlElement([0x42, 0x82], encodeAscii('webm')), // DocType
        ebmlElement([0x42, 0x87], encodeUint(4)), // DocTypeVersion
        ebmlElement([0x42, 0x85], encodeUint(2)), // DocTypeReadVersion
      ])
    );

    const segmentInfo = ebmlElement(
      [0x15, 0x49, 0xa9, 0x66],
      concatBytes([
        ebmlElement([0x2a, 0xd7, 0xb1], encodeUint(1_000_000)), // TimecodeScale = 1ms
        ebmlElement([0x4d, 0x80], encodeAscii('KINETA')), // MuxingApp
        ebmlElement([0x57, 0x41], encodeAscii('KINETA WebCodecs')), // WritingApp
        ebmlElement([0x44, 0x89], encodeFloat64(this.durationMs)), // Duration
      ])
    );

    const videoSettings = ebmlElement(
      [0xe0],
      concatBytes([
        ebmlElement([0xb0], encodeUint(this.width)),
        ebmlElement([0xba], encodeUint(this.height)),
      ])
    );

    const trackEntry = ebmlElement(
      [0xae],
      concatBytes([
        ebmlElement([0xd7], encodeUint(1)), // TrackNumber
        ebmlElement([0x73, 0xc5], encodeUint(1)), // TrackUID
        ebmlElement([0x83], encodeUint(1)), // TrackType: video
        ebmlElement([0x9c], encodeUint(0)), // FlagLacing: false
        ebmlElement([0x86], encodeAscii(this.codecId)), // CodecID
        videoSettings,
      ])
    );

    const tracks = ebmlElement([0x16, 0x54, 0xae, 0x6b], trackEntry);
    const segmentHeader = concatBytes([new Uint8Array([0x18, 0x53, 0x80, 0x67]), encodeSizeUnknown()]);

    const fileBytes = concatBytes([
      ebmlHeader,
      segmentHeader,
      segmentInfo,
      tracks,
      ...this.clusters,
    ]);
    return new Blob([fileBytes.buffer as ArrayBuffer], { type: 'video/webm' });
  }
}

function nextAnimationFrame(): Promise<number> {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

async function setupProjectAudioStream(
  project: KinetaProject
): Promise<{ stream: MediaStream; audioCtx: AudioContext; startAt: (offsetSec?: number) => void } | null> {
  const tracks = [...(project.audioTracks ?? []), ...(project.audio ?? [])].filter((t) => Boolean(t.src));
  if (tracks.length === 0 || typeof AudioContext === 'undefined') {
    return null;
  }

  const audioCtx = new AudioContext();
  const dest = audioCtx.createMediaStreamDestination();
  const decoded: Array<{ buffer: AudioBuffer; startSec: number; volume: number }> = [];

  for (const trk of tracks) {
    if (!trk.src) continue;
    try {
      const res = await fetch(trk.src);
      if (!res.ok) continue;
      const arr = await res.arrayBuffer();
      const buffer = await audioCtx.decodeAudioData(arr);
      decoded.push({
        buffer,
        startSec: Math.max(0, trk.startSec ?? 0),
        volume: Math.max(0, Math.min(2, trk.volume ?? 1)),
      });
    } catch {
      // Skip unreadable/CORS-blocked audio URL gracefully
    }
  }

  if (decoded.length === 0) {
    await audioCtx.close().catch(() => undefined);
    return null;
  }

  return {
    stream: dest.stream,
    audioCtx,
    startAt: () => {
      const now = audioCtx.currentTime;
      for (const item of decoded) {
        const srcNode = audioCtx.createBufferSource();
        srcNode.buffer = item.buffer;
        const gainNode = audioCtx.createGain();
        gainNode.gain.value = item.volume;
        srcNode.connect(gainNode);
        gainNode.connect(dest);
        srcNode.start(now + item.startSec);
      }
    },
  };
}

async function exportViaWebCodecs(
  project: KinetaProject,
  backend: RenderBackend,
  onProgress: (p: ExportProgress) => void,
  signal?: AbortSignal
): Promise<Blob> {
  const totalFrames = getTotalFrameCount(project);
  const fps = Math.max(1, project.canvas.fps);
  const width = project.canvas.width;
  const height = project.canvas.height;

  const vp9Config: VideoEncoderConfig = {
    codec: 'vp09.00.10.08',
    width,
    height,
    bitrate: 12_000_000,
    framerate: fps,
  };
  const vp8Config: VideoEncoderConfig = {
    codec: 'vp8',
    width,
    height,
    bitrate: 12_000_000,
    framerate: fps,
  };

  let chosenConfig: VideoEncoderConfig | null = null;
  let codecId: 'V_VP8' | 'V_VP9' = 'V_VP8';

  const vp9Support = await VideoEncoder.isConfigSupported(vp9Config);
  if (vp9Support.supported) {
    chosenConfig = vp9Config;
    codecId = 'V_VP9';
  } else {
    const vp8Support = await VideoEncoder.isConfigSupported(vp8Config);
    if (vp8Support.supported) {
      chosenConfig = vp8Config;
      codecId = 'V_VP8';
    }
  }

  if (!chosenConfig) {
    throw new Error('No supported WebCodecs VP8/VP9 encoder configuration available.');
  }

  const offscreen = document.createElement('canvas');
  offscreen.width = width;
  offscreen.height = height;
  const renderer = new KinetaRenderer(offscreen, { preserveDrawingBuffer: true });
  const muxer = new MinimalWebMMuxer(
    width,
    height,
    project.canvas.durationSeconds * 1000,
    codecId
  );

  let encodeError: Error | null = null;
  const encoder = new VideoEncoder({
    output: (chunk) => {
      const bytes = new Uint8Array(chunk.byteLength);
      chunk.copyTo(bytes);
      muxer.addVideoChunk(bytes, chunk.timestamp, chunk.type === 'key');
    },
    error: (err) => {
      encodeError = err instanceof Error ? err : new Error(String(err));
    },
  });

  encoder.configure(chosenConfig);

  const workerPool = new KinetaWorkerPool({ maxCachedFrames: 32 });
  const frameDurUs = Math.round(1_000_000 / fps);
  const keyInterval = Math.max(1, Math.round(fps * 2));
  const batchSize = Math.max(4, workerPool.getWorkerCount() * 2);

  try {
    for (let batchStart = 0; batchStart < totalFrames; batchStart += batchSize) {
      if (signal?.aborted) {
        throw new Error('Export cancelled by user.');
      }
      if (encodeError) {
        throw encodeError;
      }

      const indices: number[] = [];
      const batchEnd = Math.min(totalFrames, batchStart + batchSize);
      for (let f = batchStart; f < batchEnd; f++) {
        indices.push(f);
      }

      const prefetched = await workerPool.prefetchFrames(project, indices);

      for (let i = 0; i < indices.length; i++) {
        const f = indices[i];
        if (signal?.aborted) {
          throw new Error('Export cancelled by user.');
        }
        if (encodeError) {
          throw encodeError;
        }

        renderer.renderFrame(project, f, {
          backend,
          showSafeFrames: false,
          showDepthGrid: false,
          evaluated: prefetched[i],
          workerEvaluated: workerPool.isUsingWorkers(),
        });

        const timestampUs = Math.round((f * 1_000_000) / fps);
        const videoFrame = new VideoFrame(offscreen, {
          timestamp: timestampUs,
          duration: frameDurUs,
        });
        encoder.encode(videoFrame, { keyFrame: f % keyInterval === 0 });
        videoFrame.close();

        onProgress({
          currentFrame: f + 1,
          totalFrames,
          percent: Math.round(((f + 1) / totalFrames) * 100),
          phase: 'rendering',
        });

        if (encoder.encodeQueueSize > 8) {
          await encoder.flush();
        } else if (f % 4 === 3) {
          await nextAnimationFrame();
        }
      }
    }

    onProgress({
      currentFrame: totalFrames,
      totalFrames,
      percent: 100,
      phase: 'encoding',
    });

    await encoder.flush();
    if (encodeError) {
      throw encodeError;
    }
  } finally {
    if (encoder.state !== 'closed') {
      encoder.close();
    }
    workerPool.dispose();
    renderer.dispose();
  }

  const blob = muxer.finalize();
  onProgress({
    currentFrame: totalFrames,
    totalFrames,
    percent: 100,
    phase: 'complete',
  });
  return blob;
}

async function exportViaMediaRecorderRaf(
  project: KinetaProject,
  backend: RenderBackend,
  onProgress: (p: ExportProgress) => void,
  signal?: AbortSignal
): Promise<Blob> {
  const totalFrames = getTotalFrameCount(project);
  const fps = Math.max(1, project.canvas.fps);
  const stepMs = 1000 / fps;

  const offscreen = document.createElement('canvas');
  offscreen.width = project.canvas.width;
  offscreen.height = project.canvas.height;
  const renderer = new KinetaRenderer(offscreen, { preserveDrawingBuffer: true });

  const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
    ? 'video/webm;codecs=vp9'
    : 'video/webm';

  const videoStream = offscreen.captureStream(fps);
  const audioSetup = await setupProjectAudioStream(project);
  const combinedStream = audioSetup
    ? new MediaStream([...videoStream.getVideoTracks(), ...audioSetup.stream.getAudioTracks()])
    : videoStream;

  const recorder = new MediaRecorder(combinedStream, {
    mimeType,
    videoBitsPerSecond: 12_000_000,
  });

  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (ev) => {
    if (ev.data.size > 0) chunks.push(ev.data);
  };

  const stopped = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType }));
    recorder.onerror = () => reject(new Error('WebM encoding failed in MediaRecorder.'));
  });

  recorder.start();
  audioSetup?.startAt(0);

  try {
    let lastFrameTime = performance.now();
    for (let f = 0; f < totalFrames; f++) {
      if (signal?.aborted) {
        recorder.stop();
        throw new Error('Export cancelled by user.');
      }

      renderer.renderFrame(project, f, {
        backend,
        showSafeFrames: false,
        showDepthGrid: false,
      });

      onProgress({
        currentFrame: f + 1,
        totalFrames,
        percent: Math.round(((f + 1) / totalFrames) * 100),
        phase: 'rendering',
      });

      // Deterministic rAF-paced frame cadence without setTimeout
      while (performance.now() - lastFrameTime < stepMs) {
        if (signal?.aborted) break;
        await nextAnimationFrame();
      }
      lastFrameTime = performance.now();
    }
  } finally {
    if (recorder.state !== 'inactive') {
      recorder.stop();
    }
    if (audioSetup) {
      await audioSetup.audioCtx.close().catch(() => undefined);
    }
    renderer.dispose();
  }

  onProgress({
    currentFrame: totalFrames,
    totalFrames,
    percent: 100,
    phase: 'encoding',
  });

  const blob = await stopped;
  onProgress({
    currentFrame: totalFrames,
    totalFrames,
    percent: 100,
    phase: 'complete',
  });
  return blob;
}

/**
 * Deterministic frame-by-frame WebM video exporter.
 * Uses WebCodecs VideoEncoder + deterministic EBML/WebM muxing when available (unless external
 * audio tracks require real-time AudioContext muxing), with a rAF-paced MediaRecorder fallback.
 */
export async function exportDeterministicWebM(
  project: KinetaProject,
  backend: RenderBackend,
  onProgress: (p: ExportProgress) => void,
  signal?: AbortSignal
): Promise<Blob> {
  const hasPlayableAudioSrc = [...(project.audioTracks ?? []), ...(project.audio ?? [])].some(
    (t) => Boolean(t.src)
  );
  const canWebCodecs =
    typeof VideoEncoder !== 'undefined' && typeof VideoFrame !== 'undefined';

  if (canWebCodecs && !hasPlayableAudioSrc) {
    try {
      return await exportViaWebCodecs(project, backend, onProgress, signal);
    } catch {
      if (signal?.aborted) throw new Error('Export cancelled by user.');
      return await exportViaMediaRecorderRaf(project, backend, onProgress, signal);
    }
  }

  return await exportViaMediaRecorderRaf(project, backend, onProgress, signal);
}
