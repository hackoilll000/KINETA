import { Eye, EyeOff } from 'lucide-react';
import type { EvaluatedFrame, KinetaProject } from '@/packages/kineta-schema/src/types';

interface InspectorPaneProps {
  project: KinetaProject;
  evaluated: EvaluatedFrame | null;
  zoomScale: number;
  onChangeZoom: (z: number) => void;
  onToggleLayerVisibility: (layerId: string) => void;
  onUpdateCameraSettings: (patch: {
    fov?: number;
    aperture?: number;
    shakeAmplitude?: number;
  }) => void;
}

export function InspectorPane({
  project,
  evaluated,
  zoomScale,
  onChangeZoom,
  onToggleLayerVisibility,
  onUpdateCameraSettings,
}: InspectorPaneProps) {
  const activeScene = project.scenes[0];
  const layers = activeScene?.layers ?? [];
  const cam = project.camera;
  const aperture = cam.dof?.aperture ?? 0.45;
  const shakeAmp = cam.shake?.amplitude ?? 0;

  return (
    <aside
      aria-label="Scene Inspector"
      className="flex flex-col h-full bg-[#181B20] border-l border-[#F5F5F0]/[0.08] min-h-0 overflow-y-auto"
    >
      <div className="h-10 px-4 border-b border-[#F5F5F0]/[0.08] flex items-center justify-between shrink-0">
        <span className="text-xs font-medium text-[#F5F5F0]">Inspector</span>
        <span className="text-[11px] text-[#8E929B] tabular-nums">
          {layers.length} layers
        </span>
      </div>

      <div className="p-4 space-y-6">
        {/* Camera Rig Controls */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-medium text-[#F5F5F0]">Camera Rig</h2>
            <span className="text-[11px] font-mono text-[#8E929B] tabular-nums">
              {evaluated
                ? `${Math.round(evaluated.camera.position[0])}, ${Math.round(evaluated.camera.position[1])}, ${Math.round(evaluated.camera.position[2])}`
                : '0, 0, 0'}
            </span>
          </div>

          <label className="block space-y-1">
            <div className="flex items-center justify-between text-[11px] text-[#8E929B] tabular-nums">
              <span>Field of View</span>
              <span className="font-mono text-[#F5F5F0]">{cam.fov}°</span>
            </div>
            <input
              type="range"
              min={20}
              max={90}
              step={1}
              value={cam.fov}
              onChange={(e) => onUpdateCameraSettings({ fov: Number(e.target.value) })}
              className="w-full accent-[#E2E4E9] cursor-pointer"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex items-center justify-between text-[11px] text-[#8E929B] tabular-nums">
              <span>Preview Dolly</span>
              <span className="font-mono text-[#F5F5F0]">{zoomScale.toFixed(2)}×</span>
            </div>
            <input
              type="range"
              min={0.55}
              max={1.75}
              step={0.05}
              value={zoomScale}
              onChange={(e) => onChangeZoom(Number(e.target.value))}
              className="w-full accent-[#E2E4E9] cursor-pointer"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex items-center justify-between text-[11px] text-[#8E929B] tabular-nums">
              <span>DOF Aperture</span>
              <span className="font-mono text-[#F5F5F0]">{aperture.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1.4}
              step={0.05}
              value={aperture}
              onChange={(e) => onUpdateCameraSettings({ aperture: Number(e.target.value) })}
              className="w-full accent-[#E2E4E9] cursor-pointer"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex items-center justify-between text-[11px] text-[#8E929B] tabular-nums">
              <span>Camera Shake</span>
              <span className="font-mono text-[#F5F5F0]">{shakeAmp.toFixed(1)} px</span>
            </div>
            <input
              type="range"
              min={0}
              max={8}
              step={0.2}
              value={shakeAmp}
              onChange={(e) => onUpdateCameraSettings({ shakeAmplitude: Number(e.target.value) })}
              className="w-full accent-[#E2E4E9] cursor-pointer"
            />
          </label>
        </div>

        <div className="border-t border-[#F5F5F0]/[0.08]" />

        {/* Unified Layer Stack */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-medium text-[#F5F5F0]">Layer Stack</h2>
            <span className="text-[11px] text-[#8E929B]">Z-Sorted</span>
          </div>

          <div className="divide-y divide-[#F5F5F0]/[0.06] border border-[#F5F5F0]/[0.08] rounded-lg bg-[#121214]/60">
            {layers.map((layer) => {
              const isVisible = layer.visible !== false;
              const activeNow = evaluated?.layers.some((l) => l.id === layer.id) ?? false;
              return (
                <div
                  key={layer.id}
                  className="px-3 py-2.5 flex items-center justify-between gap-2 min-h-[42px]"
                >
                  <div className="min-w-0">
                    <p
                      className={`text-xs font-medium truncate ${
                        isVisible ? 'text-[#F5F5F0]' : 'text-[#8E929B]/60 line-through'
                      }`}
                    >
                      {layer.name}
                    </p>
                    <p className="text-[11px] text-[#8E929B] font-mono tabular-nums truncate">
                      {layer.kind.toUpperCase()} · z {layer.transform.position[2]} ·{' '}
                      {activeNow ? 'active' : `${layer.startSec.toFixed(1)}s`}
                    </p>
                  </div>

                  <button
                    type="button"
                    onClick={() => onToggleLayerVisibility(layer.id)}
                    aria-label={isVisible ? `Hide ${layer.name}` : `Show ${layer.name}`}
                    className="p-1.5 rounded text-[#8E929B] hover:text-[#F5F5F0] hover:bg-[#181B20] transition-colors cursor-pointer shrink-0"
                  >
                    {isVisible ? (
                      <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                    ) : (
                      <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                  </button>
                </div>
              );
            })}
          </div>
        </div>

        <div className="border-t border-[#F5F5F0]/[0.08]" />

        {/* Credits */}
        <div className="space-y-2">
          <h2 className="text-xs font-medium text-[#F5F5F0]">Credits</h2>
          <div className="flex items-center gap-3 p-2.5 rounded-lg bg-[#121214] border border-[#F5F5F0]/[0.08]">
            <img
              src="/assets/aistudio/IMG_20260920_231703_8a7f52f4.png"
              alt="AYUSH MONDAL"
              className="w-10 h-10 rounded-full object-cover object-top border border-[#F5F5F0]/[0.16] shrink-0"
            />
            <div className="min-w-0">
              <p className="text-xs font-medium text-[#F5F5F0] truncate">AYUSH MONDAL</p>
              <p className="text-[11px] text-[#8E929B] truncate">
                Creator ·{' '}
                <a
                  href="https://youtube.com/@trbfireops"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-[#E2E4E9] hover:underline"
                >
                  TRB FIREOPS
                </a>
              </p>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
