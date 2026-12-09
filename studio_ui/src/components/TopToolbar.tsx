import React from 'react';
import {
  Download,
  GitCompare,
  Loader2,
  Play,
  SlidersHorizontal,
} from 'lucide-react';
import type { PresetScenario } from '../types';

interface TopToolbarProps {
  presets: PresetScenario[];
  activePresetId: string | null;
  onSelectPreset: (preset: PresetScenario) => void;
  onRunSim: () => void;
  isSimulating: boolean;
  compareMode: boolean;
  onToggleCompare: () => void;
  onOpenAutoPlan: () => void;
  onExportYaml: () => void;
  totalGpus: number;
  hourlyCostUsd: number | null;
  simWallMs: number | null;
}

export const TopToolbar: React.FC<TopToolbarProps> = ({
  presets,
  activePresetId,
  onSelectPreset,
  onRunSim,
  isSimulating,
  compareMode,
  onToggleCompare,
  onOpenAutoPlan,
  onExportYaml,
  totalGpus,
  hourlyCostUsd,
  simWallMs,
}) => {
  return (
    <header className="h-12 shrink-0 border-b border-[#E2E6EC] bg-white px-3.5 flex items-center justify-between gap-3 z-20">
      {/* Brand */}
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-semibold text-[13px] tracking-tight text-[#111827] whitespace-nowrap">
            Rec-Vidur Studio
          </span>
          <span className="text-[10px] font-mono tabular-nums px-1.5 py-0.5 rounded bg-[#F7F8FA] text-[#475569] border border-[#E2E6EC] whitespace-nowrap">
            V100S · &lt;8.4% p99 err
          </span>
        </div>
      </div>

      {/* Presets Segmented Control */}
      <div className="hidden xl:flex items-center gap-0.5 bg-[#F7F8FA] border border-[#E2E6EC] rounded-md p-0.5">
        {presets.map((p) => {
          const active = p.id === activePresetId;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => onSelectPreset(p)}
              title={`${p.title} — ${p.subtitle}`}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors whitespace-nowrap ${
                active
                  ? 'bg-white text-[#111827] border border-[#E2E6EC] shadow-[0_1px_2px_rgba(15,23,42,0.04)]'
                  : 'text-[#64748B] hover:text-[#111827] border border-transparent'
              }`}
            >
              <span className="font-mono text-[10px] text-[#64748B] mr-1">
                {p.paper_ref.split(' ')[0]}
              </span>
              {p.title.split(':')[0].replace('16-GPU ', '').replace('Qwen2.5-', '')}
            </button>
          );
        })}
      </div>

      {/* Compact preset select for narrower screens */}
      <div className="xl:hidden">
        <select
          value={activePresetId ?? ''}
          onChange={(e) => {
            const found = presets.find((p) => p.id === e.target.value);
            if (found) onSelectPreset(found);
          }}
          className="bg-white border border-[#E2E6EC] rounded-md px-2 py-1 text-xs text-[#111827] focus:outline-none focus:border-[#1D4ED8]"
        >
          <option value="" disabled>
            Load Preset...
          </option>
          {presets.map((p) => (
            <option key={p.id} value={p.id}>
              [{p.paper_ref}] {p.title}
            </option>
          ))}
        </select>
      </div>

      {/* Cluster Summary + Actions */}
      <div className="flex items-center gap-1.5 shrink-0">
        <div className="hidden md:flex items-center gap-2 text-[11px] font-mono tabular-nums text-[#64748B] bg-[#F7F8FA] border border-[#E2E6EC] rounded-md px-2.5 py-1">
          <span className="text-[#111827] font-semibold">{totalGpus} GPUs</span>
          {hourlyCostUsd !== null && (
            <span className="border-l border-[#E2E6EC] pl-2">${hourlyCostUsd.toFixed(1)}/hr</span>
          )}
          {simWallMs !== null && (
            <span className="border-l border-[#E2E6EC] pl-2 text-[#475569]">
              {simWallMs.toFixed(0)} ms
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleCompare}
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors ${
            compareMode
              ? 'bg-[#EFF6FF] border-[#1D4ED8] text-[#1D4ED8]'
              : 'bg-white border-[#E2E6EC] text-[#334155] hover:bg-[#F7F8FA] hover:text-[#111827]'
          }`}
          title="Compare current blueprint side-by-side against a baseline configuration"
        >
          <GitCompare className="w-3.5 h-3.5" />
          <span>A/B Compare</span>
        </button>

        <button
          type="button"
          onClick={onOpenAutoPlan}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-white hover:bg-[#F7F8FA] border border-[#E2E6EC] text-[#111827] transition-colors"
          title="Run Vidur-Search multi-core CPU Auto-Planner"
        >
          <SlidersHorizontal className="w-3.5 h-3.5 text-[#475569]" />
          <span>Auto-Planner</span>
        </button>

        <button
          type="button"
          onClick={onExportYaml}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-white hover:bg-[#F7F8FA] border border-[#E2E6EC] text-[#334155] transition-colors"
          title="Export current topology YAML"
        >
          <Download className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">YAML</span>
        </button>

        <button
          type="button"
          onClick={onRunSim}
          disabled={isSimulating}
          className="flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium bg-[#18181B] hover:bg-[#27272A] disabled:bg-[#52525B] text-white transition-colors"
        >
          {isSimulating ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Play className="w-3 h-3 fill-current" />
          )}
          <span>{isSimulating ? 'Running...' : 'Run Simulation'}</span>
        </button>
      </div>
    </header>
  );
};
