import { Activity, Grid3x3, Maximize2, RotateCcw, Scan } from 'lucide-react';
import { useRef, useState } from 'react';
import type { BenchmarkResult } from '@/packages/kineta-render/src/benchmark';
import type { RenderStats } from '@/packages/kineta-render/src/renderer';
import type { RenderBackend } from '@/packages/kineta-render/src/wgslShaders';
import type { WorkerPoolStats } from '@/packages/kineta-render/src/workerPool';
import { PerformanceHud } from './PerformanceHud';

interface ViewportPaneProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  width: number;
  height: number;
  fps: number;
  totalFrames: number;
  renderStats: RenderStats | null;
  backend: RenderBackend;
  onChangeBackend: (b: RenderBackend) => void;
  showSafeFrames: boolean;
  onToggleSafeFrames: () => void;
  showDepthGrid: boolean;
  onToggleDepthGrid: () => void;
  orbitOffset: [number, number];
  onChangeOrbit: (next: [number, number]) => void;
  zoomScale: number;
  onChangeZoom: (next: number) => void;
  hudOpen: boolean;
  onToggleHud: () => void;
  liveFps: number;
  workerStats: WorkerPoolStats | null;
  onRunBenchmark: (onProgress: (label: string) => void) => Promise<BenchmarkResult>;
}

export function ViewportPane({
  canvasRef,
  width,
  height,
  fps,
  totalFrames,
  renderStats,
  backend,
  onChangeBackend,
  showSafeFrames,
  onToggleSafeFrames,
  showDepthGrid,
  onToggleDepthGrid,
  orbitOffset,
  onChangeOrbit,
  zoomScale,
  onChangeZoom,
  hudOpen,
  onToggleHud,
  liveFps,
  workerStats,
  onRunBenchmark,
}: ViewportPaneProps) {
  const draggingRef = useRef<{ x: number; y: number; startOrbit: [number, number] } | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = {
      x: e.clientX,
      y: e.clientY,
      startOrbit: orbitOffset,
    };
    setIsDragging(true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    const dx = e.clientX - draggingRef.current.x;
    const dy = e.clientY - draggingRef.current.y;
    onChangeOrbit([
      draggingRef.current.startOrbit[0] - dx * 0.25,
      Math.max(-55, Math.min(55, draggingRef.current.startOrbit[1] + dy * 0.2)),
    ]);
  };

  const handlePointerUp = () => {
    draggingRef.current = null;
    setIsDragging(false);
  };

  const hasCustomOrbit =
    Math.abs(orbitOffset[0]) > 0.1 ||
    Math.abs(orbitOffset[1]) > 0.1 ||
    Math.abs(zoomScale - 1) > 0.01;

  return (
    <section
      aria-label="Unified Motion Viewport"
      className="relative flex-1 flex flex-col bg-[#121214] min-w-0 min-h-0 overflow-hidden"
    >
      {/* Top Viewport Controls */}
      <div className="h-10 px-4 border-b border-[#F5F5F0]/[0.08] bg-[#181B20]/90 flex items-center justify-between gap-4 shrink-0 z-10">
        <div className="flex items-center gap-2 text-xs text-[#8E929B] tabular-nums truncate">
          <span className="text-[#F5F5F0] font-medium whitespace-nowrap">
            {width} × {height}
          </span>
          <span aria-hidden="true">·</span>
          <span className="whitespace-nowrap">{fps} fps</span>
          {renderStats && (
            <>
              <span aria-hidden="true" className="hidden sm:inline">·</span>
              <span className="hidden sm:inline font-mono whitespace-nowrap">
                #{renderStats.contentHash.slice(0, 8)}
              </span>
              <span aria-hidden="true" className="hidden md:inline">·</span>
              <span className="hidden md:inline whitespace-nowrap">
                {renderStats.renderTimeMs.toFixed(1)} ms
              </span>
            </>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <div
            role="group"
            aria-label="Render backend"
            className="hidden sm:flex items-center bg-[#121214] rounded-md p-0.5 border border-[#F5F5F0]/[0.08]"
          >
            {(['auto', 'webgpu', 'webgl2', 'cpu'] as RenderBackend[]).map((tier) => (
              <button
                key={tier}
                type="button"
                onClick={() => onChangeBackend(tier)}
                className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors uppercase cursor-pointer whitespace-nowrap shrink-0 ${
                  backend === tier
                    ? 'bg-[#E2E4E9] text-[#121214]'
                    : 'text-[#8E929B] hover:text-[#F5F5F0]'
                }`}
              >
                {tier}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onToggleDepthGrid}
            title="Toggle 3D Perspective Grid"
            aria-pressed={showDepthGrid}
            className={`p-1.5 rounded-md border transition-colors cursor-pointer ${
              showDepthGrid
                ? 'bg-[#E2E4E9] text-[#121214] border-transparent'
                : 'bg-[#121214] text-[#8E929B] border-[#F5F5F0]/[0.08] hover:text-[#F5F5F0]'
            }`}
          >
            <Grid3x3 className="w-3.5 h-3.5" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={onToggleSafeFrames}
            title="Toggle Safe Frame Guides"
            aria-pressed={showSafeFrames}
            className={`p-1.5 rounded-md border transition-colors cursor-pointer ${
              showSafeFrames
                ? 'bg-[#E2E4E9] text-[#121214] border-transparent'
                : 'bg-[#121214] text-[#8E929B] border-[#F5F5F0]/[0.08] hover:text-[#F5F5F0]'
            }`}
          >
            <Scan className="w-3.5 h-3.5" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={onToggleHud}
            title="Toggle Performance HUD"
            aria-pressed={hudOpen}
            className={`p-1.5 rounded-md border transition-colors cursor-pointer ${
              hudOpen
                ? 'bg-[#E2E4E9] text-[#121214] border-transparent'
                : 'bg-[#121214] text-[#8E929B] border-[#F5F5F0]/[0.08] hover:text-[#F5F5F0]'
            }`}
          >
            <Activity className="w-3.5 h-3.5" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={onToggleHud}
            title="Toggle Performance HUD"
            aria-pressed={hudOpen}
            className={`p-1.5 rounded-md border transition-colors cursor-pointer ${
              hudOpen
                ? 'bg-[#E2E4E9] text-[#121214] border-transparent'
                : 'bg-[#121214] text-[#8E929B] border-[#F5F5F0]/[0.08] hover:text-[#F5F5F0]'
            }`}
          >
            <Activity className="w-3.5 h-3.5" aria-hidden="true" />
          </button>

          {hasCustomOrbit && (
            <button
              type="button"
              onClick={() => {
                onChangeOrbit([0, 0]);
                onChangeZoom(1);
              }}
              title="Reset Camera Orbit"
              className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium rounded-md bg-[#121214] text-[#E2E4E9] border border-[#F5F5F0]/[0.14] hover:bg-[#181B20] transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3 h-3" aria-hidden="true" />
              <span>Reset Camera</span>
            </button>
          )}
        </div>
      </div>

      <PerformanceHud
        open={hudOpen}
        liveFps={liveFps}
        renderStats={renderStats}
        workerStats={workerStats}
        onRunBenchmark={onRunBenchmark}
      />

      {/* Main Canvas Stage */}
      <div
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={() => {
          onChangeOrbit([0, 0]);
          onChangeZoom(1);
        }}
        className={`relative flex-1 min-h-0 flex items-center justify-center p-4 lg:p-6 select-none ${
          isDragging ? 'cursor-grabbing' : 'cursor-grab'
        }`}
      >
        <div
          className="relative flex items-center justify-center max-w-full max-h-full rounded-lg overflow-hidden border border-[#F5F5F0]/[0.1] bg-[#121214] shadow-2xl"
          style={{
            aspectRatio: `${width} / ${height}`,
            height: height > width ? '100%' : 'auto',
            width: width >= height ? '100%' : 'auto',
          }}
        >
          <canvas
            ref={canvasRef}
            className="w-full h-full block object-contain"
          />
        </div>

        {/* Floating Camera & Backend Overlay */}
        <div className="pointer-events-none absolute bottom-3 left-4 right-4 flex items-center justify-between text-[11px] text-[#8E929B] tabular-nums">
          <div className="px-2.5 py-1 rounded-md bg-[#181B20]/90 border border-[#F5F5F0]/[0.08] flex items-center gap-2">
            <Maximize2 className="w-3 h-3 text-[#E2E4E9]" aria-hidden="true" />
            <span>
              Drag to orbit · Frame {(renderStats?.frameIndex ?? 0) + 1} / {totalFrames}
            </span>
          </div>
          {renderStats && (
            <div className="hidden sm:flex px-2.5 py-1 rounded-md bg-[#181B20]/90 border border-[#F5F5F0]/[0.08] items-center gap-2">
              <span>{renderStats.backendUsed.toUpperCase()}</span>
              <span aria-hidden="true">·</span>
              <span>{renderStats.activeLayerCount} active layers</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
