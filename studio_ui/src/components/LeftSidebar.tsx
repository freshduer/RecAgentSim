import React from 'react';
import {
  Cpu,
  Database,
  Flame,
  GripVertical,
  Network,
  Power,
  Search,
  Sliders,
  Sparkles,
  Zap,
} from 'lucide-react';
import type { BlueprintConfig, NodeKind, WorkloadConfig } from '../types';

interface LeftSidebarProps {
  blueprint: BlueprintConfig;
  workload: WorkloadConfig;
  selectedNode: NodeKind;
  onSelectNode: (kind: NodeKind) => void;
  onToggleGr: () => void;
  onChangeWorkload: (patch: Partial<WorkloadConfig>) => void;
}

const PALETTE: Array<{
  kind: NodeKind;
  label: string;
  desc: string;
  icon: React.ComponentType<{ className?: string }>;
  optional?: boolean;
}> = [
  { kind: 'control_plane', label: 'Control Plane Gateway', desc: 'gRPC / HTTP+JSON Router', icon: Network },
  { kind: 'small_llm_pool', label: 'Small-LLM Pool (TP=1)', desc: 'Qwen2.5-3B / 7B + KV Policy', icon: Cpu },
  { kind: 'ann_search', label: 'ANN / FAISS-IVF (1M)', desc: 'Required CPU Vector Search', icon: Search },
  { kind: 'dlrm_ranker', label: 'DLRM Ranker Pool', desc: 'Required GPU Precision Ranker', icon: Zap },
  {
    kind: 'gr_onerec',
    label: 'GR-OneRec SID Plugin',
    desc: 'Optional Generative Recall',
    icon: Sparkles,
    optional: true,
  },
  { kind: 'feed_cache', label: 'Feed Candidate Cache', desc: 'Hot Cache + Miss Fallback', icon: Database },
];

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  blueprint,
  workload,
  selectedNode,
  onSelectNode,
  onToggleGr,
  onChangeWorkload,
}) => {
  const grOn = blueprint.gr_enabled && blueprint.num_gr_replicas > 0 && blueprint.routing_policy !== 'ann_only';

  return (
    <aside className="w-72 shrink-0 border-r border-slate-800 bg-slate-950/90 flex flex-col overflow-y-auto">
      {/* Component Palette */}
      <div className="p-3 border-b border-slate-800/80">
        <div className="flex items-center justify-between mb-2">
          <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Component Palette
          </h2>
          <span className="text-[10px] font-mono text-slate-500">Drag / Click</span>
        </div>

        <div className="space-y-1.5">
          {PALETTE.map((item) => {
            const Icon = item.icon;
            const active = selectedNode === item.kind;
            return (
              <div
                key={item.kind}
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData('application/recvidur-node', item.kind);
                  e.dataTransfer.effectAllowed = 'copy';
                }}
                onClick={() => onSelectNode(item.kind)}
                className={`group flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg border cursor-grab active:cursor-grabbing transition-colors ${
                  active
                    ? 'bg-cyan-500/10 border-cyan-500/40 text-slate-100'
                    : 'bg-slate-900/70 border-slate-800/90 hover:border-slate-700 text-slate-300'
                }`}
              >
                <div className="flex items-center gap-2 min-w-0">
                  <GripVertical className="w-3.5 h-3.5 text-slate-600 group-hover:text-slate-400 shrink-0" />
                  <Icon className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                  <div className="min-w-0">
                    <div className="text-xs font-medium truncate">{item.label}</div>
                    <div className="text-[10px] text-slate-500 truncate">{item.desc}</div>
                  </div>
                </div>

                {item.optional && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleGr();
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border flex items-center gap-1 shrink-0 ${
                      grOn
                        ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                        : 'bg-slate-800 border-slate-700 text-slate-400'
                    }`}
                    title="Toggle GR-OneRec plugin ON/OFF"
                  >
                    <Power className="w-2.5 h-2.5" />
                    {grOn ? 'ON' : 'OFF'}
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Workload & SLA Sliders */}
      <div className="p-3 space-y-3.5 flex-1">
        <div className="flex items-center gap-1.5">
          <Sliders className="w-3.5 h-3.5 text-cyan-400" />
          <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Dual-Mode Workload & SLA
          </h2>
        </div>

        {/* LC QPS */}
        <SliderField
          label="LC Chat Arrival Rate"
          valueLabel={`${workload.lc_qps.toFixed(1)} QPS`}
          min={0.5}
          max={40}
          step={0.5}
          value={workload.lc_qps}
          onChange={(v) => onChangeWorkload({ lc_qps: v })}
        />

        {/* Feed QPS */}
        <SliderField
          label="Feed Arrival Rate"
          valueLabel={`${workload.feed_qps.toFixed(0)} QPS`}
          min={0}
          max={600}
          step={10}
          value={workload.feed_qps}
          onChange={(v) => onChangeWorkload({ feed_qps: v })}
        />

        {/* Flash-Sale Burst */}
        <SliderField
          label="Flash-Sale Burst Factor"
          valueLabel={`${workload.burst_multiplier.toFixed(1)}x`}
          min={1.0}
          max={3.5}
          step={0.1}
          value={workload.burst_multiplier}
          accent={workload.burst_multiplier > 1.2 ? 'text-amber-300' : undefined}
          icon={workload.burst_multiplier > 1.2 ? <Flame className="w-3 h-3 text-amber-400" /> : undefined}
          onChange={(v) => onChangeWorkload({ burst_multiplier: v })}
        />

        {/* Drift / Churn Rate */}
        <SliderField
          label="User Churn / Inventory Drift"
          valueLabel={`${workload.drift_churn_rate_per_min.toFixed(0)} /min`}
          min={2}
          max={40}
          step={1}
          value={workload.drift_churn_rate_per_min}
          onChange={(v) => onChangeWorkload({ drift_churn_rate_per_min: v })}
        />

        <div className="border-t border-slate-800/80 pt-3 space-y-3">
          <SliderField
            label="LC E2E p99 SLA"
            valueLabel={`${(workload.sla_lc_e2e_p99_ms / 1000).toFixed(1)} s`}
            min={2000}
            max={15000}
            step={500}
            value={workload.sla_lc_e2e_p99_ms}
            onChange={(v) => onChangeWorkload({ sla_lc_e2e_p99_ms: v })}
          />

          <SliderField
            label="Feed Fallback p99 SLA"
            valueLabel={`${workload.sla_feed_e2e_p99_ms.toFixed(0)} ms`}
            min={20}
            max={300}
            step={10}
            value={workload.sla_feed_e2e_p99_ms}
            onChange={(v) => onChangeWorkload({ sla_feed_e2e_p99_ms: v })}
          />

          {/* Simulation precision toggle */}
          <div className="flex items-center justify-between pt-1">
            <span className="text-[11px] text-slate-400">Sim Horizon</span>
            <div className="flex items-center gap-1 bg-slate-900 border border-slate-800 rounded-md p-0.5 text-[10px] font-mono">
              {[
                { label: 'Fast (20s)', dur: 20, warm: 4 },
                { label: 'Std (30s)', dur: 30, warm: 5 },
                { label: 'Full (60s)', dur: 60, warm: 10 },
              ].map((opt) => (
                <button
                  key={opt.dur}
                  type="button"
                  onClick={() => onChangeWorkload({ duration_seconds: opt.dur, warmup_seconds: opt.warm })}
                  className={`px-1.5 py-0.5 rounded transition-colors ${
                    Math.abs(workload.duration_seconds - opt.dur) <= 5
                      ? 'bg-cyan-500/20 text-cyan-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
};

interface SliderFieldProps {
  label: string;
  valueLabel: string;
  min: number;
  max: number;
  step: number;
  value: number;
  accent?: string;
  icon?: React.ReactNode;
  onChange: (val: number) => void;
}

const SliderField: React.FC<SliderFieldProps> = ({
  label,
  valueLabel,
  min,
  max,
  step,
  value,
  accent,
  icon,
  onChange,
}) => (
  <div>
    <div className="flex items-center justify-between text-[11px] mb-1">
      <span className="text-slate-300 flex items-center gap-1">
        {icon}
        {label}
      </span>
      <span className={`font-mono font-medium ${accent ?? 'text-cyan-300'}`}>{valueLabel}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-cyan-400"
    />
  </div>
);
