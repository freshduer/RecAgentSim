import React from 'react';
import {
  Cpu,
  Download,
  GitCompare,
  Layers,
  Loader2,
  Play,
  Sparkles,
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
    <header className="h-14 shrink-0 border-b border-slate-800 bg-slate-950/95 px-4 flex items-center justify-between gap-3 z-20">
      {/* Brand */}
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-cyan-500/20 to-indigo-500/20 border border-cyan-500/40 flex items-center justify-center shrink-0">
          <Layers className="w-4 h-4 text-cyan-400" />
        </div>
        <div className="leading-tight truncate">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-sm tracking-tight text-slate-100">
              Rec-Vidur Studio
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
              V100S Calibrated &lt;8.4%
            </span>
          </div>
          <p className="text-[11px] text-slate-400 truncate">
            Dual-Mode Agentic RecSys Visual Blueprint Simulator
          </p>
        </div>
      </div>

      {/* Presets Selector */}
      <div className="hidden xl:flex items-center gap-1.5 bg-slate-900/90 border border-slate-800 rounded-lg p-1">
        {presets.map((p) => {
          const active = p.id === activePresetId;
          return (
            <button
              key={p.id}
              onClick={() => onSelectPreset(p)}
              title={`${p.title} — ${p.subtitle}`}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition-all ${
                active
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/80 border border-transparent'
              }`}
            >
              <span className="font-mono text-[10px] opacity-75 mr-1">{p.paper_ref.split(' ')[0]}</span>
              {p.title.split(':')[0].replace('16-GPU ', '').replace('Qwen2.5-', '')}
            </button>
          );
        })}
      </div>

      {/* Compact preset dropdown for narrower viewports */}
      <div className="xl:hidden">
        <select
          value={activePresetId ?? ''}
          onChange={(e) => {
            const found = presets.find((p) => p.id === e.target.value);
            if (found) onSelectPreset(found);
          }}
          className="bg-slate-900 border border-slate-700 rounded-md px-2 py-1.5 text-xs text-slate-200"
        >
          <option value="" disabled>
            Load Paper Preset...
          </option>
          {presets.map((p) => (
            <option key={p.id} value={p.id}>
              [{p.paper_ref}] {p.title}
            </option>
          ))}
        </select>
      </div>

      {/* Action Buttons */}
      <div className="flex items-center gap-2 shrink-0">
        <div className="hidden md:flex items-center gap-2 text-[11px] font-mono text-slate-400 bg-slate-900/80 border border-slate-800 rounded-md px-2.5 py-1.5">
          <Cpu className="w-3.5 h-3.5 text-cyan-400" />
          <span className="text-slate-200 font-semibold">{totalGpus} GPUs</span>
          {hourlyCostUsd !== null && (
            <span className="text-slate-400">${hourlyCostUsd.toFixed(1)}/hr</span>
          )}
          {simWallMs !== null && (
            <span className="text-emerald-400/90 border-l border-slate-700 pl-2">
              {simWallMs.toFixed(0)}ms
            </span>
          )}
        </div>

        <button
          onClick={onToggleCompare}
          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium border transition-colors ${
            compareMode
              ? 'bg-violet-500/20 border-violet-400/50 text-violet-200'
              : 'bg-slate-900 border-slate-700 text-slate-300 hover:bg-slate-800'
          }`}
          title="Compare current blueprint side-by-side against a baseline configuration"
        >
          <GitCompare className="w-3.5 h-3.5" />
          <span>A/B Compare</span>
        </button>

        <button
          onClick={onOpenAutoPlan}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-indigo-500/15 hover:bg-indigo-500/25 border border-indigo-400/40 text-indigo-200 transition-colors"
          title="Run Vidur-Search multi-core CPU Auto-Planner"
        >
          <Sparkles className="w-3.5 h-3.5 text-indigo-300" />
          <span>Auto-Planner</span>
        </button>

        <button
          onClick={onExportYaml}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-300 transition-colors"
          title="Export current topology YAML"
        >
          <Download className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">YAML</span>
        </button>

        <button
          onClick={onRunSim}
          disabled={isSimulating}
          className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-md text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 disabled:bg-cyan-700/60 text-slate-950 shadow-lg shadow-cyan-500/20 transition-colors"
        >
          {isSimulating ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Play className="w-3.5 h-3.5 fill-current" />
          )}
          <span>{isSimulating ? 'Simulating...' : 'Run Simulation'}</span>
        </button>
      </div>
    </header>
  );
};
