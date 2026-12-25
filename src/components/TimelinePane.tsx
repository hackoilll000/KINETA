import {
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  Repeat,
  SkipBack,
} from 'lucide-react';
import { useRef, useState } from 'react';
import { formatTimecode } from '@/packages/kineta-schema/src/evaluator';
import type { KinetaProject } from '@/packages/kineta-schema/src/types';

interface TimelinePaneProps {
  project: KinetaProject;
  currentFrame: number;
  totalFrames: number;
  isPlaying: boolean;
  loop: boolean;
  onTogglePlay: () => void;
  onToggleLoop: () => void;
  onSeekFrame: (frame: number) => void;
  onStepFrame: (delta: number) => void;
}

export function TimelinePane({
  project,
  currentFrame,
  totalFrames,
  isPlaying,
  loop,
  onTogglePlay,
  onToggleLoop,
  onSeekFrame,
  onStepFrame,
}: TimelinePaneProps) {
  const [zoom, setZoom] = useState(1);
  const trackContainerRef = useRef<HTMLDivElement>(null);
  const isScrubbingRef = useRef(false);

  const duration = Math.max(0.1, project.canvas.durationSeconds);
  const fps = Math.max(1, project.canvas.fps);
  const layers = project.scenes[0]?.layers ?? [];
  const audioMarkers = [...(project.audioTracks ?? []), ...(project.audio ?? [])].flatMap((track) =>
    (track.markers ?? []).map((m) => ({
      ...m,
      absTime: track.startSec + m.timeSec,
    }))
  );

  const playheadPercent = totalFrames > 1 ? (currentFrame / (totalFrames - 1)) * 100 : 0;

  const seekFromClientX = (clientX: number) => {
    const el = trackContainerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
    onSeekFrame(Math.round(ratio * (totalFrames - 1)));
  };

  const handleRulerPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    isScrubbingRef.current = true;
    seekFromClientX(e.clientX);
  };

  const handleRulerPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isScrubbingRef.current) return;
    seekFromClientX(e.clientX);
  };

  const handleRulerPointerUp = () => {
    isScrubbingRef.current = false;
  };

  const secondTicks = Array.from({ length: Math.floor(duration) + 1 }, (_, s) => s);

  return (
    <section
      aria-label="Multi-Track Timeline"
      className="flex-1 lg:flex-none lg:h-52 shrink-0 bg-[#181B20] border-t border-[#F5F5F0]/[0.08] flex flex-col min-h-0"
    >
      {/* Transport Bar */}
      <div className="h-11 px-4 border-b border-[#F5F5F0]/[0.08] flex items-center justify-between gap-4 shrink-0">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onSeekFrame(0)}
            title="Jump to start"
            className="min-w-[36px] min-h-[36px] sm:min-w-[32px] sm:min-h-[32px] flex items-center justify-center rounded text-[#8E929B] hover:text-[#F5F5F0] hover:bg-[#F5F5F0]/[0.06] transition-colors cursor-pointer"
          >
            <SkipBack className="w-4 h-4" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={() => onStepFrame(-1)}
            title="Previous frame"
            className="min-w-[36px] min-h-[36px] sm:min-w-[32px] sm:min-h-[32px] flex items-center justify-center rounded text-[#8E929B] hover:text-[#F5F5F0] hover:bg-[#F5F5F0]/[0.06] transition-colors cursor-pointer"
          >
            <ChevronLeft className="w-4 h-4" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={onTogglePlay}
            title={isPlaying ? 'Pause' : 'Play'}
            className="min-w-[40px] min-h-[36px] sm:min-h-[32px] px-3 flex items-center justify-center gap-1.5 rounded-md bg-[#E2E4E9] text-[#121214] text-xs font-semibold hover:bg-[#F5F5F0] transition-colors cursor-pointer"
          >
            {isPlaying ? (
              <Pause className="w-3.5 h-3.5" aria-hidden="true" />
            ) : (
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span className="hidden sm:inline">{isPlaying ? 'Pause' : 'Play'}</span>
          </button>

          <button
            type="button"
            onClick={() => onStepFrame(1)}
            title="Next frame"
            className="min-w-[36px] min-h-[36px] sm:min-w-[32px] sm:min-h-[32px] flex items-center justify-center rounded text-[#8E929B] hover:text-[#F5F5F0] hover:bg-[#F5F5F0]/[0.06] transition-colors cursor-pointer"
          >
            <ChevronRight className="w-4 h-4" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={onToggleLoop}
            title="Toggle Loop"
            aria-pressed={loop}
            className={`min-w-[36px] min-h-[36px] sm:min-w-[32px] sm:min-h-[32px] flex items-center justify-center rounded transition-colors cursor-pointer ${
              loop
                ? 'text-[#F5F5F0] bg-[#F5F5F0]/[0.1]'
                : 'text-[#8E929B] hover:text-[#F5F5F0]'
            }`}
          >
            <Repeat className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>

        <div className="flex items-center gap-3 font-mono text-xs tabular-nums">
          <span className="text-[#F5F5F0] font-medium">
            {formatTimecode(currentFrame, fps)}
          </span>
          <span className="text-[#8E929B] hidden sm:inline">
            Frame {currentFrame} / {totalFrames - 1}
          </span>
        </div>

        <div className="hidden sm:flex items-center gap-2 text-[11px] text-[#8E929B] tabular-nums">
          <span>Zoom</span>
          <input
            type="range"
            min={1}
            max={3}
            step={0.25}
            value={zoom}
            onChange={(e) => setZoom(Number(e.target.value))}
            aria-label="Timeline zoom"
            className="w-20 accent-[#E2E4E9] cursor-pointer"
          />
          <span className="font-mono w-7 text-right">{zoom.toFixed(1)}×</span>
        </div>
      </div>

      {/* Scrollable Tracks & Scrubbable Ruler */}
      <div className="flex-1 min-h-0 overflow-auto relative bg-[#121214]/80">
        <div
          className="min-w-full flex"
          style={{ width: `${zoom * 100}%` }}
        >
          {/* Left Sticky Track Labels */}
          <div className="w-36 sm:w-44 shrink-0 sticky left-0 z-20 bg-[#181B20] border-r border-[#F5F5F0]/[0.08]">
            <div className="h-7 px-3 border-b border-[#F5F5F0]/[0.08] flex items-center text-[10px] font-mono text-[#8E929B]">
              TIMECODE
            </div>
            {audioMarkers.length > 0 && (
              <div className="h-7 px-3 border-b border-[#F5F5F0]/[0.06] flex items-center text-[11px] text-[#8E929B] truncate">
                Audio Markers
              </div>
            )}
            {layers.map((layer) => (
              <div
                key={layer.id}
                className="h-7 px-3 border-b border-[#F5F5F0]/[0.05] flex items-center justify-between gap-1 text-[11px]"
              >
                <span className="text-[#F5F5F0] truncate">{layer.name}</span>
                <span className="text-[10px] font-mono text-[#8E929B] shrink-0">
                  {layer.kind}
                </span>
              </div>
            ))}
          </div>

          {/* Right Scrubbable Lanes */}
          <div ref={trackContainerRef} className="flex-1 relative min-w-0 select-none">
            {/* Ruler */}
            <div
              onPointerDown={handleRulerPointerDown}
              onPointerMove={handleRulerPointerMove}
              onPointerUp={handleRulerPointerUp}
              onPointerCancel={handleRulerPointerUp}
              className="h-7 border-b border-[#F5F5F0]/[0.08] bg-[#181B20]/60 relative cursor-ew-resize"
            >
              {secondTicks.map((s) => {
                const leftPct = (s / duration) * 100;
                return (
                  <div
                    key={s}
                    style={{ left: `${leftPct}%` }}
                    className="absolute top-0 bottom-0 border-l border-[#F5F5F0]/[0.14] pl-1 flex items-center"
                  >
                    <span className="text-[10px] font-mono text-[#8E929B] tabular-nums">
                      {s}s
                    </span>
                  </div>
                );
              })}
            </div>

            {/* Audio Markers Lane */}
            {audioMarkers.length > 0 && (
              <div className="h-7 border-b border-[#F5F5F0]/[0.06] relative">
                {audioMarkers.map((m, idx) => {
                  const leftPct = Math.min(100, Math.max(0, (m.absTime / duration) * 100));
                  return (
                    <button
                      key={`${m.label}-${idx}`}
                      type="button"
                      onClick={() => onSeekFrame(Math.round(m.absTime * fps))}
                      style={{ left: `${leftPct}%` }}
                      title={`${m.label}${m.word ? `: ${m.word}` : ''} (${m.absTime.toFixed(2)}s)`}
                      className="absolute top-1.5 -translate-x-1/2 px-1.5 py-0.5 rounded bg-[#E2E4E9]/15 border border-[#E2E4E9]/30 text-[10px] font-mono text-[#E2E4E9] hover:bg-[#E2E4E9]/30 transition-colors cursor-pointer whitespace-nowrap"
                    >
                      {m.word ?? m.label}
                    </button>
                  );
                })}
              </div>
            )}

            {/* Layer Duration & Keyframe Lanes */}
            {layers.map((layer) => {
              const startPct = Math.max(0, (layer.startSec / duration) * 100);
              const endPct = Math.min(100, (layer.endSec / duration) * 100);
              const widthPct = Math.max(2, endPct - startPct);

              return (
                <div
                  key={layer.id}
                  onPointerDown={handleRulerPointerDown}
                  className="h-7 border-b border-[#F5F5F0]/[0.05] relative cursor-pointer"
                >
                  <div
                    style={{ left: `${startPct}%`, width: `${widthPct}%` }}
                    className={`absolute top-1.5 bottom-1.5 rounded border ${
                      layer.visible === false
                        ? 'bg-[#181B20]/40 border-[#F5F5F0]/[0.06] opacity-50'
                        : 'bg-[#181B20] border-[#E2E4E9]/25'
                    }`}
                  >
                    {(layer.keyframes ?? []).map((kf, kIdx) => {
                      const span = Math.max(0.01, layer.endSec - layer.startSec);
                      const relPct = Math.min(
                        100,
                        Math.max(0, ((kf.timeSec - layer.startSec) / span) * 100)
                      );
                      return (
                        <span
                          key={kIdx}
                          style={{ left: `${relPct}%` }}
                          title={`Keyframe @ ${kf.timeSec}s`}
                          className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-2 h-2 rotate-45 bg-[#E2E4E9]"
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}

            {/* Deterministic Playhead Line */}
            <div
              style={{ left: `${playheadPercent}%` }}
              className="pointer-events-none absolute top-0 bottom-0 w-px bg-[#E2E4E9] z-10"
            >
              <div className="w-2.5 h-2.5 -translate-x-1/2 bg-[#E2E4E9] rotate-45 -mt-0.5" />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
