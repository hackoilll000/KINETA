import { Download } from 'lucide-react';

export type PresetKey =
  | 'showcase'
  | 'cinema'
  | 'forest'
  | 'physics27d'
  | 'vertical'
  | 'explainer'
  | 'square';

interface TopBarProps {
  activePreset: PresetKey;
  onSelectPreset: (preset: PresetKey) => void;
  onOpenExport: () => void;
}

const PRESETS: Array<{ key: PresetKey; label: string }> = [
  { key: 'showcase', label: 'Showcase 16:9' },
  { key: 'cinema', label: 'Cinema v1.0' },
  { key: 'forest', label: 'Forest 3D Rig' },
  { key: 'physics27d', label: 'Physics + 2.7D' },
  { key: 'vertical', label: 'Vertical 9:16' },
  { key: 'explainer', label: 'Tech Explainer' },
  { key: 'square', label: 'Square 1:1' },
];

export function TopBar({
  activePreset,
  onSelectPreset,
  onOpenExport,
}: TopBarProps) {
  return (
    <header className="h-14 shrink-0 px-4 lg:px-6 border-b border-[#F5F5F0]/[0.08] bg-[#121214] flex items-center justify-between gap-8">
      <div className="flex items-center gap-2.5 shrink-0">
        <img
          src="/logo.jpg"
          alt="KINETA Logo"
          referrerPolicy="no-referrer"
          className="w-7 h-7 rounded-md object-cover border border-[#F5F5F0]/15 shrink-0"
        />
        <span className="font-display text-base font-bold tracking-[0.14em] text-[#F5F5F0] whitespace-nowrap shrink-0">
          KINETA
        </span>
      </div>

      <nav
        aria-label="Scene presets"
        className="hidden sm:flex items-center gap-1 bg-[#181B20] p-1 rounded-lg border border-[#F5F5F0]/[0.08]"
      >
        {PRESETS.map((item) => {
          const active = activePreset === item.key;
          return (
            <button
              key={item.key}
              type="button"
              onClick={() => onSelectPreset(item.key)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#E2E4E9] ${
                active
                  ? 'bg-[#E2E4E9] text-[#121214]'
                  : 'text-[#8E929B] hover:text-[#F5F5F0]'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      <div className="flex items-center shrink-0">
        <button
          type="button"
          onClick={onOpenExport}
          className="inline-flex items-center gap-2 px-4 py-2 min-h-[40px] rounded-lg bg-[#E2E4E9] text-[#121214] text-xs font-semibold hover:bg-[#F5F5F0] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#F5F5F0]"
        >
          <Download className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Export</span>
        </button>
      </div>
    </header>
  );
}
