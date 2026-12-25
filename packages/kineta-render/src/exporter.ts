import { getTotalFrameCount } from '../../kineta-schema/src/evaluator';
import type { KinetaProject } from '../../kineta-schema/src/types';
import { KinetaRenderer } from './renderer';
import type { RenderBackend } from './wgslShaders';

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

/**
 * Deterministic frame-by-frame WebM video exporter driven at exact scene FPS.
 * Renders every frame cleanly to an offscreen canvas without viewport guides.
 */
export async function exportDeterministicWebM(
  project: KinetaProject,
  backend: RenderBackend,
  onProgress: (p: ExportProgress) => void,
  signal?: AbortSignal
): Promise<Blob> {
  const totalFrames = getTotalFrameCount(project);
  const fps = Math.max(1, project.canvas.fps);

  const offscreen = document.createElement('canvas');
  offscreen.width = project.canvas.width;
  offscreen.height = project.canvas.height;
  const renderer = new KinetaRenderer(offscreen);

  const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
    ? 'video/webm;codecs=vp9'
    : 'video/webm';

  const stream = offscreen.captureStream(fps);
  const recorder = new MediaRecorder(stream, {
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

  const frameDelayMs = Math.max(8, Math.round(1000 / fps));
  try {
    for (let f = 0; f < totalFrames; f++) {
      if (signal?.aborted) {
        recorder.stop();
        renderer.dispose();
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
      await new Promise((r) => setTimeout(r, frameDelayMs));
    }
  } finally {
    if (recorder.state !== 'inactive') {
      recorder.stop();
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
