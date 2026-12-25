import { Check, Code2, Copy, Download, Film, Image as ImageIcon, X } from 'lucide-react';
import { useRef, useState } from 'react';
import {
  buildAxmCliSnippet,
  exportProjectToAxm,
  getAxmProjectSlug,
} from '@/packages/kineta-render/src/axmExporter';
import {
  exportDeterministicWebM,
  exportSingleFramePng,
  type ExportProgress,
} from '@/packages/kineta-render/src/exporter';
import type { RenderBackend } from '@/packages/kineta-render/src/wgslShaders';
import type { KinetaProject } from '@/packages/kineta-schema/src/types';

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
  project: KinetaProject;
  currentFrame: number;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  backend: RenderBackend;
}

export function ExportModal({
  open,
  onClose,
  project,
  currentFrame,
  canvasRef,
  backend,
}: ExportModalProps) {
  const [exporting, setExporting] = useState(false);
  const [progress, setProgress] = useState<ExportProgress | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);
  const [copiedAxm, setCopiedAxm] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  if (!open) return null;

  const slug = getAxmProjectSlug(project);
  const cliCommand = `kineta render ${slug}.kineta.json -o ${slug}.mp4 --backend ${backend} --max-memory-mb 512`;
  const axmCommand = buildAxmCliSnippet(slug);

  const handleDownloadFrame = () => {
    if (!canvasRef.current) return;
    exportSingleFramePng(
      canvasRef.current,
      `${slug}-frame-${String(currentFrame).padStart(4, '0')}.png`
    );
  };

  const handleExportVideo = async () => {
    setErrorMsg(null);
    setExporting(true);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const blob = await exportDeterministicWebM(
        project,
        backend,
        (p) => setProgress(p),
        controller.signal
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${slug}.webm`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Export failed.');
    } finally {
      setExporting(false);
      abortRef.current = null;
    }
  };

  const handleCopyCli = async () => {
    try {
      await navigator.clipboard.writeText(cliCommand);
      setCopiedCli(true);
      setTimeout(() => setCopiedCli(false), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleExportAxm = () => {
    const source = exportProjectToAxm(project);
    const blob = new Blob([source], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${slug}.axm`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  const handleCopyAxm = async () => {
    try {
      await navigator.clipboard.writeText(axmCommand);
      setCopiedAxm(true);
      setTimeout(() => setCopiedAxm(false), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleExportAxm = () => {
    const source = exportProjectToAxm(project);
    const blob = new Blob([source], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${slug}.axm`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  const handleCopyAxm = async () => {
    try {
      await navigator.clipboard.writeText(axmCommand);
      setCopiedAxm(true);
      setTimeout(() => setCopiedAxm(false), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="export-modal-title"
      className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
    >
      <div className="w-full max-w-lg rounded-xl bg-[#181B20] border border-[#F5F5F0]/[0.12] shadow-2xl overflow-hidden">
        <div className="px-5 py-4 border-b border-[#F5F5F0]/[0.08] flex items-center justify-between">
          <div>
            <h2 id="export-modal-title" className="font-display text-base font-semibold text-[#F5F5F0]">
              Offline Deterministic Export
            </h2>
            <p className="text-xs text-[#8E929B] tabular-nums mt-0.5">
              {project.canvas.width} × {project.canvas.height} · {project.canvas.fps} fps ·{' '}
              {project.canvas.durationSeconds}s
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              abortRef.current?.abort();
              onClose();
            }}
            aria-label="Close export modal"
            className="p-2 rounded-lg text-[#8E929B] hover:text-[#F5F5F0] hover:bg-[#121214] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <button
              type="button"
              onClick={handleDownloadFrame}
              disabled={exporting}
              className="flex flex-col items-start gap-2 p-4 rounded-lg bg-[#121214] border border-[#F5F5F0]/[0.08] hover:border-[#E2E4E9]/40 transition-colors text-left cursor-pointer disabled:opacity-50"
            >
              <ImageIcon className="w-4 h-4 text-[#E2E4E9]" aria-hidden="true" />
              <div>
                <p className="text-xs font-semibold text-[#F5F5F0]">Current Frame PNG</p>
                <p className="text-[11px] text-[#8E929B] mt-0.5 tabular-nums">
                  Lossless snapshot of frame {currentFrame}
                </p>
              </div>
            </button>

            <button
              type="button"
              onClick={handleExportVideo}
              disabled={exporting}
              className="flex flex-col items-start gap-2 p-4 rounded-lg bg-[#E2E4E9] text-[#121214] hover:bg-[#F5F5F0] transition-colors text-left cursor-pointer disabled:opacity-60"
            >
              <Film className="w-4 h-4" aria-hidden="true" />
              <div>
                <p className="text-xs font-semibold">Full Video (WebM)</p>
                <p className="text-[11px] text-[#121214]/75 mt-0.5">
                  Deterministic frame-stepped render
                </p>
              </div>
            </button>
          </div>

          {exporting && progress && (
            <div className="p-3.5 rounded-lg bg-[#121214] border border-[#F5F5F0]/[0.08] space-y-2">
              <div className="flex items-center justify-between text-xs tabular-nums">
                <span className="text-[#F5F5F0] font-medium">
                  {progress.phase === 'encoding'
                    ? 'Finalizing WebM stream...'
                    : `Rendering frame ${progress.currentFrame} of ${progress.totalFrames}`}
                </span>
                <span className="font-mono text-[#E2E4E9]">{progress.percent}%</span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-[#181B20] overflow-hidden">
                <div
                  className="h-full bg-[#E2E4E9] transition-all duration-150"
                  style={{ width: `${progress.percent}%` }}
                />
              </div>
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="text-[11px] text-[#8E929B] hover:text-[#F5F5F0] cursor-pointer"
                >
                  Cancel export
                </button>
              </div>
            </div>
          )}

          {errorMsg && (
            <p className="text-xs text-red-300 bg-red-950/30 border border-red-400/20 rounded-lg px-3 py-2">
              {errorMsg}
            </p>
          )}

          <div className="pt-2 border-t border-[#F5F5F0]/[0.08] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-[#F5F5F0]">
                Native CLI (Delta Cache + FFmpeg MP4)
              </span>
              <button
                type="button"
                onClick={handleCopyCli}
                className="inline-flex items-center gap-1 text-[11px] text-[#8E929B] hover:text-[#F5F5F0] cursor-pointer"
              >
                {copiedCli ? (
                  <Check className="w-3 h-3 text-[#E2E4E9]" aria-hidden="true" />
                ) : (
                  <Copy className="w-3 h-3" aria-hidden="true" />
                )}
                <span>{copiedCli ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
            <pre className="p-3 rounded-lg bg-[#121214] border border-[#F5F5F0]/[0.08] text-[11px] font-mono text-[#E2E4E9] overflow-x-auto">
              {cliCommand}
            </pre>
            <div className="flex items-center justify-between text-[11px] text-[#8E929B]">
              <span>Download JSON scene for CLI rendering</span>
              <button
                type="button"
                onClick={() => {
                  const blob = new Blob([JSON.stringify(project, null, 2)], {
                    type: 'application/json',
                  });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = url;
                  a.download = `${slug}.kineta.json`;
                  a.click();
                  setTimeout(() => URL.revokeObjectURL(url), 4000);
                }}
                className="inline-flex items-center gap-1 text-[#E2E4E9] hover:underline cursor-pointer"
              >
                <Download className="w-3 h-3" aria-hidden="true" />
                <span>Save .kineta.json</span>
              </button>
            </div>
          </div>

          <div className="pt-2 border-t border-[#F5F5F0]/[0.08] space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#F5F5F0]">
                <Code2 className="w-3.5 h-3.5 text-[#E2E4E9]" aria-hidden="true" />
                AXM-LANG v4.1.0 Native Bridge
              </span>
              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  onClick={handleCopyAxm}
                  className="inline-flex items-center gap-1 text-[11px] text-[#8E929B] hover:text-[#F5F5F0] cursor-pointer"
                >
                  {copiedAxm ? (
                    <Check className="w-3 h-3 text-[#E2E4E9]" aria-hidden="true" />
                  ) : (
                    <Copy className="w-3 h-3" aria-hidden="true" />
                  )}
                  <span>{copiedAxm ? 'Copied' : 'Copy'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleExportAxm}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#121214] border border-[#F5F5F0]/[0.14] text-[11px] font-medium text-[#E2E4E9] hover:border-[#E2E4E9]/50 cursor-pointer"
                >
                  <Download className="w-3 h-3" aria-hidden="true" />
                  <span>Export Scene to AXM (.axm)</span>
                </button>
              </div>
            </div>
            <pre className="p-2.5 rounded-lg bg-[#121214] border border-[#F5F5F0]/[0.08] text-[11px] font-mono text-[#E2E4E9] overflow-x-auto">
              {axmCommand}
            </pre>
          </div>

          <div className="pt-2 border-t border-[#F5F5F0]/[0.08] flex items-center justify-between gap-3 text-[11px] text-[#8E929B]">
            <span>Credits</span>
            <span className="inline-flex items-center gap-2 text-[#F5F5F0]">
              <img
                src="/assets/aistudio/IMG_20260920_231703_8a7f52f4.png"
                alt="AYUSH MONDAL"
                className="w-6 h-6 rounded-full object-cover object-top border border-[#F5F5F0]/[0.16] shrink-0"
              />
              <span>
                AYUSH MONDAL · YouTube:{' '}
                <a
                  href="https://youtube.com/@trbfireops"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-[#E2E4E9] hover:underline"
                >
                  TRB FIREOPS
                </a>
              </span>
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
