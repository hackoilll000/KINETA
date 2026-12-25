import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import cinemaV1Json from '@/examples/cinema-v1-showcase.kineta.json';
import forestShowcaseJson from '@/examples/forest-3d-rig-showcase.kineta.json';
import physics27dJson from '@/examples/physics-27d-showcase.kineta.json';
import showcaseJson from '@/examples/showcase.kineta.json';
import techExplainerJson from '@/examples/tech-explainer.kineta.json';
import verticalJson from '@/examples/vertical-short.kineta.json';
import { run1080pStressBenchmark, type BenchmarkResult } from '@/packages/kineta-render/src/benchmark';
import { KinetaRenderer, type RenderStats } from '@/packages/kineta-render/src/renderer';
import type { RenderBackend } from '@/packages/kineta-render/src/wgslShaders';
import { KinetaWorkerPool, type WorkerPoolStats } from '@/packages/kineta-render/src/workerPool';
import { getTotalFrameCount } from '@/packages/kineta-schema/src/evaluator';
import type { KinetaProject, ValidationIssue } from '@/packages/kineta-schema/src/types';
import { validateKinetaProject } from '@/packages/kineta-schema/src/validator';
import { ExportModal } from './components/ExportModal';
import { InspectorPane } from './components/InspectorPane';
import { SceneEditorPane } from './components/SceneEditorPane';
import { TimelinePane } from './components/TimelinePane';
import { TopBar, type PresetKey } from './components/TopBar';
import { ViewportPane } from './components/ViewportPane';

type MobileTab = 'timeline' | 'json' | 'inspector';

function buildPreset(key: PresetKey): KinetaProject {
  if (key === 'cinema') {
    return structuredClone(cinemaV1Json) as unknown as KinetaProject;
  }
  if (key === 'forest') {
    return structuredClone(forestShowcaseJson) as unknown as KinetaProject;
  }
  if (key === 'physics27d') {
    return structuredClone(physics27dJson) as unknown as KinetaProject;
  }
  if (key === 'vertical') {
    return structuredClone(verticalJson) as unknown as KinetaProject;
  }
  if (key === 'explainer') {
    return structuredClone(techExplainerJson) as unknown as KinetaProject;
  }
  const base = structuredClone(showcaseJson) as unknown as KinetaProject;
  if (key === 'square') {
    base.meta.title = 'KINETA Square 1:1';
    base.canvas.width = 1080;
    base.canvas.height = 1080;
    base.camera.fov = 52;
  }
  return base;
}

export default function App() {
  const [activePreset, setActivePreset] = useState<PresetKey>('showcase');
  const [project, setProject] = useState<KinetaProject>(() => buildPreset('showcase'));
  const [jsonText, setJsonText] = useState<string>(() =>
    JSON.stringify(buildPreset('showcase'), null, 2)
  );
  const [parseError, setParseError] = useState<string | null>(null);
  const [issues, setIssues] = useState<ValidationIssue[]>([]);

  const [currentFrame, setCurrentFrame] = useState(96);
  const [isPlaying, setIsPlaying] = useState(true);
  const [loop, setLoop] = useState(true);

  const [backend, setBackend] = useState<RenderBackend>('auto');
  const [showSafeFrames, setShowSafeFrames] = useState(false);
  const [showDepthGrid, setShowDepthGrid] = useState(true);
  const [orbitOffset, setOrbitOffset] = useState<[number, number]>([0, 0]);
  const [zoomScale, setZoomScale] = useState(1);

  const [mobileTab, setMobileTab] = useState<MobileTab>('timeline');
  const [exportOpen, setExportOpen] = useState(false);
  const [hudOpen, setHudOpen] = useState(false);
  const [renderStats, setRenderStats] = useState<RenderStats | null>(null);
  const [workerStats, setWorkerStats] = useState<WorkerPoolStats | null>(null);
  const [liveFps, setLiveFps] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<KinetaRenderer | null>(null);
  const workerPoolRef = useRef<KinetaWorkerPool | null>(null);
  const lastRenderAtRef = useRef<number>(0);
  const fpsSmoothRef = useRef<number>(0);

  const totalFrames = useMemo(() => getTotalFrameCount(project), [project]);

  const applyProjectUpdate = useCallback((nextProject: KinetaProject) => {
    setProject(nextProject);
    setJsonText(JSON.stringify(nextProject, null, 2));
    setParseError(null);
    const val = validateKinetaProject(nextProject);
    setIssues(val.issues);
  }, []);

  const handleSelectPreset = (preset: PresetKey) => {
    const next = buildPreset(preset);
    setActivePreset(preset);
    setOrbitOffset([0, 0]);
    setZoomScale(1);
    setCurrentFrame(0);
    applyProjectUpdate(next);
  };

  const handleChangeJson = (nextText: string) => {
    setJsonText(nextText);
    try {
      const parsed = JSON.parse(nextText) as unknown;
      setParseError(null);
      const validation = validateKinetaProject(parsed);
      setIssues(validation.issues);
      if (validation.valid) {
        setProject(parsed as KinetaProject);
      }
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Invalid JSON syntax.');
    }
  };

  const handleFormatJson = () => {
    try {
      const parsed = JSON.parse(jsonText);
      setJsonText(JSON.stringify(parsed, null, 2));
      setParseError(null);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Cannot format invalid JSON.');
    }
  };

  const handleToggleLayerVisibility = (layerId: string) => {
    const next = structuredClone(project);
    for (const scene of next.scenes) {
      const target = scene.layers.find((l) => l.id === layerId);
      if (target) {
        target.visible = target.visible === false ? true : false;
      }
    }
    applyProjectUpdate(next);
  };

  const handleUpdateCameraSettings = (patch: {
    fov?: number;
    aperture?: number;
    shakeAmplitude?: number;
  }) => {
    const next = structuredClone(project);
    if (patch.fov !== undefined) {
      next.camera.fov = patch.fov;
      next.camera.keyframes?.forEach((kf) => {
        if (kf.properties.fov !== undefined) {
          kf.properties.fov = patch.fov;
        }
      });
    }
    if (patch.aperture !== undefined) {
      next.camera.dof = {
        enabled: patch.aperture > 0,
        focalDistance: next.camera.dof?.focalDistance ?? 1100,
        aperture: patch.aperture,
        maxBlur: next.camera.dof?.maxBlur ?? 8,
      };
      next.camera.keyframes?.forEach((kf) => {
        if (kf.properties.aperture !== undefined) {
          kf.properties.aperture = patch.aperture;
        }
      });
    }
    if (patch.shakeAmplitude !== undefined) {
      next.camera.shake = {
        enabled: patch.shakeAmplitude > 0,
        amplitude: patch.shakeAmplitude,
        frequency: next.camera.shake?.frequency ?? 1.8,
        seed: next.camera.shake?.seed ?? 77,
      };
    }
    applyProjectUpdate(next);
  };

  // Initialize deterministic renderer and multi-core worker evaluation pool once
  useEffect(() => {
    if (!canvasRef.current) return;
    const renderer = new KinetaRenderer(canvasRef.current);
    const pool = new KinetaWorkerPool();
    rendererRef.current = renderer;
    workerPoolRef.current = pool;
    setWorkerStats(pool.getStats());
    return () => {
      pool.dispose();
      workerPoolRef.current = null;
      renderer.dispose();
      rendererRef.current = null;
    };
  }, []);

  // Render exact deterministic frame using cached/worker-evaluated state + lookahead prefetch
  useEffect(() => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    const pool = workerPoolRef.current;
    let cancelled = false;

    const recordFps = () => {
      const now = performance.now();
      const prev = lastRenderAtRef.current;
      lastRenderAtRef.current = now;
      if (isPlaying && prev > 0) {
        const dt = now - prev;
        if (dt > 1 && dt < 500) {
          const instFps = 1000 / dt;
          fpsSmoothRef.current = fpsSmoothRef.current > 0 ? fpsSmoothRef.current * 0.8 + instFps * 0.2 : instFps;
          setLiveFps(fpsSmoothRef.current);
        }
      }
    };

    const cached = pool?.getCachedFrame(project, currentFrame) ?? null;
    if (cached || !pool?.isUsingWorkers()) {
      const stats = renderer.renderFrame(project, currentFrame, {
        backend,
        showSafeFrames,
        showDepthGrid,
        cameraOrbitOffset: orbitOffset,
        cameraZoomScale: zoomScale,
        evaluated: cached?.evaluated,
        evalTimeMs: cached?.evalTimeMs,
        workerEvaluated: cached?.fromWorker ?? false,
      });
      setRenderStats(stats);
      if (pool) setWorkerStats(pool.getStats());
      recordFps();
    } else {
      // Offload heavy frame evaluation to worker pool without blocking main UI thread
      void pool.evaluateFrame(project, currentFrame).then((res) => {
        if (cancelled || !rendererRef.current) return;
        const stats = rendererRef.current.renderFrame(project, currentFrame, {
          backend,
          showSafeFrames,
          showDepthGrid,
          cameraOrbitOffset: orbitOffset,
          cameraZoomScale: zoomScale,
          evaluated: res.evaluated,
          evalTimeMs: res.evalTimeMs,
          workerEvaluated: res.fromWorker,
        });
        setRenderStats(stats);
        setWorkerStats(pool.getStats());
        recordFps();
      });
    }

    // Lookahead prefetch upcoming frames across worker cores during active playback
    if (isPlaying && pool?.isUsingWorkers() && totalFrames > 1) {
      const lookahead: number[] = [];
      const count = Math.min(6, totalFrames - 1);
      for (let i = 1; i <= count; i++) {
        lookahead.push((currentFrame + i) % totalFrames);
      }
      void pool.prefetchFrames(project, lookahead);
    }

    return () => {
      cancelled = true;
    };
  }, [
    project,
    currentFrame,
    isPlaying,
    totalFrames,
    backend,
    showSafeFrames,
    showDepthGrid,
    orbitOffset,
    zoomScale,
  ]);

  const handleRunBenchmark = useCallback(
    async (onProgress: (label: string) => void): Promise<BenchmarkResult> => {
      const pool = workerPoolRef.current ?? new KinetaWorkerPool();
      const ownsPool = !workerPoolRef.current;
      try {
        const res = await run1080pStressBenchmark(project, pool, backend, onProgress);
        setWorkerStats(pool.getStats());
        return res;
      } finally {
        if (ownsPool) pool.dispose();
      }
    },
    [project, backend]
  );

  // Real-time preview playback stepper using deterministic frame intervals
  useEffect(() => {
    if (!isPlaying) return;
    const fps = Math.max(1, project.canvas.fps);
    let rafId = 0;
    let lastTick = performance.now();
    let acc = 0;
    const stepMs = 1000 / fps;

    const tick = (now: number) => {
      acc += now - lastTick;
      lastTick = now;
      if (acc >= stepMs) {
        const framesToAdvance = Math.floor(acc / stepMs);
        acc -= framesToAdvance * stepMs;
        setCurrentFrame((prev) => {
          const next = prev + framesToAdvance;
          if (next >= totalFrames) {
            if (loop) return next % totalFrames;
            setIsPlaying(false);
            return totalFrames - 1;
          }
          return next;
        });
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, project.canvas.fps, totalFrames, loop]);

  const stepFrame = (delta: number) => {
    setIsPlaying(false);
    setCurrentFrame((prev) => {
      const next = prev + delta;
      if (next < 0) return loop ? totalFrames - 1 : 0;
      if (next >= totalFrames) return loop ? 0 : totalFrames - 1;
      return next;
    });
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#121214] text-[#F5F5F0] overflow-hidden">
      <TopBar
        activePreset={activePreset}
        onSelectPreset={handleSelectPreset}
        onOpenExport={() => {
          setIsPlaying(false);
          setExportOpen(true);
        }}
      />

      {/* Desktop 3-Pane Workspace + Bottom Timeline */}
      <div className="hidden lg:flex flex-1 min-h-0 flex-col">
        <div className="flex-1 min-h-0 grid grid-cols-[380px_minmax(0,1fr)_280px]">
          <SceneEditorPane
            jsonText={jsonText}
            onChangeJson={handleChangeJson}
            onFormatJson={handleFormatJson}
            onResetPreset={() => handleSelectPreset(activePreset)}
            parseError={parseError}
            issues={issues}
          />

          <ViewportPane
            canvasRef={canvasRef}
            width={project.canvas.width}
            height={project.canvas.height}
            fps={project.canvas.fps}
            totalFrames={totalFrames}
            renderStats={renderStats}
            backend={backend}
            onChangeBackend={setBackend}
            showSafeFrames={showSafeFrames}
            onToggleSafeFrames={() => setShowSafeFrames((v) => !v)}
            showDepthGrid={showDepthGrid}
            onToggleDepthGrid={() => setShowDepthGrid((v) => !v)}
            orbitOffset={orbitOffset}
            onChangeOrbit={setOrbitOffset}
            zoomScale={zoomScale}
            onChangeZoom={setZoomScale}
            hudOpen={hudOpen}
            onToggleHud={() => setHudOpen((v) => !v)}
            liveFps={isPlaying ? liveFps : 0}
            workerStats={workerStats}
            onRunBenchmark={handleRunBenchmark}
          />

          <InspectorPane
            project={project}
            evaluated={renderStats?.evaluated ?? null}
            zoomScale={zoomScale}
            onChangeZoom={setZoomScale}
            onToggleLayerVisibility={handleToggleLayerVisibility}
            onUpdateCameraSettings={handleUpdateCameraSettings}
          />
        </div>

        <TimelinePane
          project={project}
          currentFrame={currentFrame}
          totalFrames={totalFrames}
          isPlaying={isPlaying}
          loop={loop}
          onTogglePlay={() => setIsPlaying((v) => !v)}
          onToggleLoop={() => setLoop((v) => !v)}
          onSeekFrame={(f) => {
            setIsPlaying(false);
            setCurrentFrame(f);
          }}
          onStepFrame={stepFrame}
        />
      </div>

      {/* Mobile / Tablet Touch-First Stacked Layout */}
      <div className="flex lg:hidden flex-1 min-h-0 flex-col">
        <div className="h-[40vh] min-h-[240px] shrink-0 flex flex-col border-b border-[#F5F5F0]/[0.08]">
          <ViewportPane
            canvasRef={canvasRef}
            width={project.canvas.width}
            height={project.canvas.height}
            fps={project.canvas.fps}
            totalFrames={totalFrames}
            renderStats={renderStats}
            backend={backend}
            onChangeBackend={setBackend}
            showSafeFrames={showSafeFrames}
            onToggleSafeFrames={() => setShowSafeFrames((v) => !v)}
            showDepthGrid={showDepthGrid}
            onToggleDepthGrid={() => setShowDepthGrid((v) => !v)}
            orbitOffset={orbitOffset}
            onChangeOrbit={setOrbitOffset}
            zoomScale={zoomScale}
            onChangeZoom={setZoomScale}
            hudOpen={hudOpen}
            onToggleHud={() => setHudOpen((v) => !v)}
            liveFps={isPlaying ? liveFps : 0}
            workerStats={workerStats}
            onRunBenchmark={handleRunBenchmark}
          />
        </div>

        {/* Touch Tab Switcher */}
        <div
          role="tablist"
          aria-label="Studio workspace panels"
          className="h-11 px-3 border-b border-[#F5F5F0]/[0.08] bg-[#181B20] flex items-center gap-2 shrink-0"
        >
          {(
            [
              { id: 'timeline', label: 'Timeline' },
              { id: 'json', label: 'Scene JSON' },
              { id: 'inspector', label: 'Inspector' },
            ] as Array<{ id: MobileTab; label: string }>
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={mobileTab === tab.id}
              onClick={() => setMobileTab(tab.id)}
              className={`flex-1 min-h-[36px] rounded-md text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                mobileTab === tab.id
                  ? 'bg-[#E2E4E9] text-[#121214]'
                  : 'text-[#8E929B] hover:text-[#F5F5F0]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          {mobileTab === 'timeline' && (
            <div className="flex-1 min-h-0 flex flex-col">
              <TimelinePane
                project={project}
                currentFrame={currentFrame}
                totalFrames={totalFrames}
                isPlaying={isPlaying}
                loop={loop}
                onTogglePlay={() => setIsPlaying((v) => !v)}
                onToggleLoop={() => setLoop((v) => !v)}
                onSeekFrame={(f) => {
                  setIsPlaying(false);
                  setCurrentFrame(f);
                }}
                onStepFrame={stepFrame}
              />
            </div>
          )}
          {mobileTab === 'json' && (
            <SceneEditorPane
              jsonText={jsonText}
              onChangeJson={handleChangeJson}
              onFormatJson={handleFormatJson}
              onResetPreset={() => handleSelectPreset(activePreset)}
              parseError={parseError}
              issues={issues}
            />
          )}
          {mobileTab === 'inspector' && (
            <InspectorPane
              project={project}
              evaluated={renderStats?.evaluated ?? null}
              zoomScale={zoomScale}
              onChangeZoom={setZoomScale}
              onToggleLayerVisibility={handleToggleLayerVisibility}
              onUpdateCameraSettings={handleUpdateCameraSettings}
            />
          )}
        </div>
      </div>

      <footer className="h-7 px-4 border-t border-[#F5F5F0]/[0.08] bg-[#121214] flex items-center justify-between gap-3 text-[11px] text-[#8E929B] shrink-0">
        <span className="shrink-0">KINETA · Apache-2.0</span>
        <span className="inline-flex items-center gap-1.5 min-w-0 truncate">
          <img
            src="/assets/aistudio/IMG_20260920_231703_8a7f52f4.png"
            alt="AYUSH MONDAL"
            className="w-4 h-4 rounded-full object-cover object-top border border-[#F5F5F0]/[0.16] shrink-0"
          />
          <span className="truncate">
            Credits · AYUSH MONDAL · YouTube:{' '}
            <a
              href="https://youtube.com/@trbfireops"
              target="_blank"
              rel="noopener noreferrer"
              className="text-[#F5F5F0] hover:underline"
            >
              TRB FIREOPS
            </a>
          </span>
        </span>
      </footer>

      <ExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        project={project}
        currentFrame={currentFrame}
        canvasRef={canvasRef}
        backend={backend}
      />
    </div>
  );
}
