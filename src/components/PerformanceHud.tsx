import { Activity, Cpu, Gauge, Play, Zap } from 'lucide-react';
import { useState } from 'react';
import type { BenchmarkResult } from '@/packages/kineta-render/src/benchmark';
import type { RenderStats } from '@/packages/kineta-render/src/renderer';
import type { WorkerPoolStats } from '@/packages/kineta-render/src/workerPool';

interface PerformanceHudProps {
  open: boolean;
  liveFps: number;
  renderStats: RenderStats | null;
  workerStats: WorkerPoolStats | null;
  onRunBenchmark: (onProgress: (label: string) => void) => Promise<BenchmarkResult>;
}

export function PerformanceHud({
  open,
  liveFps,
  renderStats,
  workerStats,
  onRunBenchmark,
}: PerformanceHudProps) {
  const [running, setRunning] = useState(false);
  const [progressLabel, setProgressLabel] = useState<string>('');
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!open) return null;

  const handleBenchmark = async () => {
    setRunning(true);
    setErrorMsg(null);
    setProgressLabel('Preparing 1920×1080 stress test...');
    try {
      const res = await onRunBenchmark((label) => setProgressLabel(label));
      setResult(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Benchmark failed.');
    } finally {
      setRunning(false);
      setProgressLabel('');
    }
  };

  const cacheRate = renderStats?.cacheHitRate ?? 0;
  const workerCount = workerStats?.activeWorkers ?? 1;
  const usingWorkers = workerStats?.usingWorkers ?? false;

  return (
    <aside
      aria-label="Performance HUD"
      className="absolute top-12 right-3 z-20 w-[268px] rounded-lg bg-[#121214]/95 border border-[#F5F5F0]/[0.14] shadow-2xl p-3 text-[11px] text-[#F5F5F0] tabular-nums space-y-2.5"
    >
      <div className="flex items-center justify-between border-b border-[#F5F5F0]/[0.08] pb-2">
        <span className="inline-flex items-center gap-1.5 font-semibold tracking-wide text-[#E2E4E9]">
          <Activity className="w-3.5 h-3.5" aria-hidden="true" />
          PERFORMANCE HUD
        </span>
        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[#181B20] border border-[#F5F5F0]/[0.08] text-[#8E929B]">
          {renderStats ? (renderStats.gpuAccelerated ? 'GPU' : 'CPU') : 'IDLE'}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div className="p-2 rounded bg-[#181B20] border border-[#F5F5F0]/[0.08]">
          <div className="text-[10px] text-[#8E929B]">Live FPS</div>
          <div className="text-sm font-mono font-semibold text-[#F5F5F0] mt-0.5">
            {liveFps > 0 ? liveFps.toFixed(1) : renderStats && renderStats.renderTimeMs > 0 ? Math.min(120, 1000 / renderStats.renderTimeMs).toFixed(1) : '0.0'}
          </div>
        </div>
        <div className="p-2 rounded bg-[#181B20] border border-[#F5F5F0]/[0.08]">
          <div className="text-[10px] text-[#8E929B]">Frame Time</div>
          <div className="text-sm font-mono font-semibold text-[#F5F5F0] mt-0.5">
            {renderStats ? `${renderStats.renderTimeMs.toFixed(1)} ms` : '—'}
          </div>
        </div>
      </div>

      <div className="space-y-1 text-[#8E929B]">
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-1">
            <Cpu className="w-3 h-3" aria-hidden="true" />
            Eval / Draw
          </span>
          <span className="font-mono text-[#E2E4E9]">
            {renderStats ? `${renderStats.evalTimeMs.toFixed(1)} / ${renderStats.drawTimeMs.toFixed(1)} ms` : '—'}
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-1">
            <Zap className="w-3 h-3" aria-hidden="true" />
            Workers
          </span>
          <span className="font-mono text-[#E2E4E9]">
            {workerCount} ({usingWorkers ? 'pool' : 'sync'})
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-1">
            <Gauge className="w-3 h-3" aria-hidden="true" />
            Layer Cache Hit
          </span>
          <span className="font-mono text-[#E2E4E9]">
            {cacheRate.toFixed(0)}% ({renderStats?.cacheHits ?? 0}/{(renderStats?.cacheHits ?? 0) + (renderStats?.cacheMisses ?? 0)})
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span>Eval Cache Frames</span>
          <span className="font-mono text-[#E2E4E9]">{workerStats?.cachedFrames ?? 0}</span>
        </div>
        <div className="flex items-center justify-between">
          <span>Backend</span>
          <span className="font-mono text-[#E2E4E9] uppercase">{renderStats?.backendUsed ?? 'cpu'}</span>
        </div>
      </div>

      <button
        type="button"
        onClick={handleBenchmark}
        disabled={running}
        className="w-full inline-flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-md bg-[#E2E4E9] text-[#121214] font-semibold hover:bg-[#F5F5F0] disabled:opacity-60 transition-colors cursor-pointer"
      >
        <Play className="w-3 h-3" aria-hidden="true" />
        <span>{running ? 'Running 1080p Test...' : 'Run 1080p Benchmark'}</span>
      </button>

      {running && progressLabel && (
        <p className="text-[10px] text-[#8E929B] text-center">{progressLabel}</p>
      )}

      {errorMsg && (
        <p className="text-[10px] text-red-300 bg-red-950/40 border border-red-400/20 rounded px-2 py-1">
          {errorMsg}
        </p>
      )}

      {result && (
        <div className="p-2 rounded bg-[#181B20] border border-[#F5F5F0]/[0.1] space-y-1 text-[10px]">
          <div className="flex items-center justify-between font-semibold text-[#E2E4E9]">
            <span>{result.width}×{result.height} ({result.frames} frames)</span>
            <span className="font-mono">{result.speedup.toFixed(2)}×</span>
          </div>
          <div className="flex items-center justify-between text-[#8E929B]">
            <span>Before (sync, uncached)</span>
            <span className="font-mono text-[#F5F5F0]">
              {result.beforeFps.toFixed(1)} fps · {result.beforeAvgMs.toFixed(1)} ms
            </span>
          </div>
          <div className="flex items-center justify-between text-[#8E929B]">
            <span>After (workers + cache)</span>
            <span className="font-mono text-[#E2E4E9]">
              {result.afterFps.toFixed(1)} fps · {result.afterAvgMs.toFixed(1)} ms
            </span>
          </div>
          <div className="flex items-center justify-between text-[#8E929B] pt-0.5 border-t border-[#F5F5F0]/[0.06]">
            <span>{result.activeWorkers} workers · {result.backendUsed.toUpperCase()}</span>
            <span className="font-mono text-[#E2E4E9]">Hit {result.cacheHitRate.toFixed(0)}%</span>
          </div>
        </div>
      )}
    </aside>
  );
}
