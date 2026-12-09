import React from 'react';
import { GripVertical } from 'lucide-react';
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
  optional?: boolean;
}> = [
  { kind: 'control_plane', label: 'Control Plane Gateway', desc: 'gRPC / HTTP+JSON router' },
  { kind: 'small_llm_pool', label: 'Small-LLM Pool (TP=1)', desc: 'Qwen2.5-3B / 7B + KV policy' },
  { kind: 'ann_search', label: 'ANN / FAISS-IVF (1M)', desc: 'Required CPU vector search' },
  { kind: 'dlrm_ranker', label: 'DLRM Ranker Pool', desc: 'Required GPU precision ranker' },
  {
    kind: 'gr_onerec',
    label: 'GR-OneRec SID Plugin',
    desc: 'Optional generative recall',
    optional: true,
  },
  { kind: 'feed_cache', label: 'Feed Candidate Cache', desc: 'Hot cache + miss fallback' },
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
    <aside className="w-64 shrink-0 border-r border-[#E2E6EC] bg-white flex flex-col overflow-y-auto">
      {/* Component Palette */}
      <div className="p-3 border-b border-[#E2E6EC]">
        <div className="flex items-center justify-between mb-2">
          <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
            Components
          </h2>
          <span className="text-[10px] font-mono text-[#94A3B8]">Drag / Click</span>
        </div>

        <div className="space-y-1">
          {PALETTE.map((item) => {
            const active = selectedNode === item.kind;
            return (
              <div
                key={item.kind}
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData('application/recvidur-node', item.kind);
                  e.dataTransfer.effectAllowed = 'copy';
                }}
                onMouseDown={() => onSelectNode(item.kind)}
                onClick={() => onSelectNode(item.kind)}
                className={`group flex items-center justify-between gap-2 px-2 py-1.5 rounded-md border cursor-pointer transition-colors ${
                  active
                    ? 'bg-[#F7F8FA] border-[#1D4ED8] text-[#111827]'
                    : 'bg-white border-[#E2E6EC] hover:bg-[#F7F8FA] text-[#334155]'
                }`}
              >
                <div className="flex items-center gap-1.5 min-w-0">
                  <GripVertical className="w-3 h-3 text-[#94A3B8] group-hover:text-[#64748B] shrink-0" />
                  <div className="min-w-0">
                    <div className="text-[11px] font-medium text-[#111827] truncate leading-tight">
                      {item.label}
                    </div>
                    <div className="text-[10px] text-[#64748B] truncate leading-tight mt-0.5">
                      {item.desc}
                    </div>
                  </div>
                </div>

                {item.optional && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleGr();
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border shrink-0 transition-colors ${
                      grOn
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#D1D5DB] text-[#64748B] hover:text-[#111827]'
                    }`}
                    title="Toggle GR-OneRec plugin ON/OFF"
                  >
                    {grOn ? 'ON' : 'OFF'}
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Workload & SLA Controls */}
      <div className="p-3 space-y-3 flex-1">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
          Workload & SLA
        </h2>

        <SliderField
          label="LC Chat Arrival"
          valueLabel={`${workload.lc_qps.toFixed(1)} QPS`}
          min={0.5}
          max={40}
          step={0.5}
          value={workload.lc_qps}
          onChange={(v) => onChangeWorkload({ lc_qps: v })}
        />

        <SliderField
          label="Feed Arrival"
          valueLabel={`${workload.feed_qps.toFixed(0)} QPS`}
          min={0}
          max={600}
          step={10}
          value={workload.feed_qps}
          onChange={(v) => onChangeWorkload({ feed_qps: v })}
        />

        <SliderField
          label="Flash-Sale Burst"
          valueLabel={`${workload.burst_multiplier.toFixed(1)}x`}
          min={1.0}
          max={3.5}
          step={0.1}
          value={workload.burst_multiplier}
          accent={workload.burst_multiplier > 1.2 ? 'text-[#B45309]' : undefined}
          onChange={(v) => onChangeWorkload({ burst_multiplier: v })}
        />

        <SliderField
          label="Drift / Churn Rate"
          valueLabel={`${workload.drift_churn_rate_per_min.toFixed(0)} /min`}
          min={2}
          max={40}
          step={1}
          value={workload.drift_churn_rate_per_min}
          onChange={(v) => onChangeWorkload({ drift_churn_rate_per_min: v })}
        />

        <div className="border-t border-[#E2E6EC] pt-3 space-y-3">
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
            label="Feed Fallback SLA"
            valueLabel={`${workload.sla_feed_e2e_p99_ms.toFixed(0)} ms`}
            min={20}
            max={300}
            step={10}
            value={workload.sla_feed_e2e_p99_ms}
            onChange={(v) => onChangeWorkload({ sla_feed_e2e_p99_ms: v })}
          />

          <div className="flex items-center justify-between pt-1">
            <span className="text-[11px] text-[#64748B]">Horizon</span>
            <div className="flex items-center gap-0.5 bg-[#F7F8FA] border border-[#E2E6EC] rounded p-0.5 text-[10px] font-mono tabular-nums">
              {[
                { label: '20s', dur: 20, warm: 4 },
                { label: '30s', dur: 30, warm: 5 },
                { label: '60s', dur: 60, warm: 10 },
              ].map((opt) => (
                <button
                  key={opt.dur}
                  type="button"
                  onClick={() => onChangeWorkload({ duration_seconds: opt.dur, warmup_seconds: opt.warm })}
                  className={`px-2 py-0.5 rounded transition-colors ${
                    Math.abs(workload.duration_seconds - opt.dur) <= 5
                      ? 'bg-white text-[#111827] border border-[#E2E6EC] font-medium'
                      : 'text-[#64748B] hover:text-[#111827] border border-transparent'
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
  onChange,
}) => (
  <div>
    <div className="flex items-center justify-between text-[11px] mb-1">
      <span className="text-[#334155]">{label}</span>
      <span className={`font-mono tabular-nums font-medium ${accent ?? 'text-[#111827]'}`}>
        {valueLabel}
      </span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full studio-range"
    />
  </div>
);
