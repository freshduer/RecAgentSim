import React from 'react';
import { GripVertical, Plus } from 'lucide-react';
import type { BlueprintConfig, DAGNodeConfig, NodeKind, WorkloadConfig } from '../types';

interface LeftSidebarProps {
  blueprint: BlueprintConfig;
  dagNodes: DAGNodeConfig[];
  workload: WorkloadConfig;
  selectedNodeId: string;
  onSelectNode: (id: string) => void;
  onToggleGr: () => void;
  onAddComponent: (kind: NodeKind) => void;
  onChangeWorkload: (patch: Partial<WorkloadConfig>) => void;
}

const CORE_NODES: Array<{ kind: NodeKind; id: string; label: string; desc: string }> = [
  { kind: 'control_plane', id: 'control_plane', label: 'Control Plane Gateway', desc: 'gRPC / HTTP+JSON router' },
  { kind: 'small_llm_pool', id: 'small_llm_pool', label: 'Small-LLM Pool (TP=1)', desc: 'Qwen2.5-3B / 7B + KV policy' },
  { kind: 'ann_search', id: 'ann_search', label: 'ANN / FAISS-IVF (1M)', desc: 'Sharded CPU vector search' },
  { kind: 'dlrm_ranker', id: 'dlrm_ranker', label: 'DLRM Ranker Pool', desc: 'R x S sharded GPU ranker' },
  { kind: 'feed_cache', id: 'feed_cache', label: 'Feed Candidate Cache', desc: 'DRAM cache + fallback' },
];

const OPTIONAL_BLOCKS: Array<{ kind: NodeKind; label: string; desc: string; singletonId?: string }> = [
  { kind: 'gr_onerec', label: 'GR-OneRec SID Plugin', desc: '4-layer prefix-trie GPU recall', singletonId: 'gr_onerec' },
  { kind: 'feature_store', label: 'Feature Store', desc: 'CPU batch feature fetch & unpack', singletonId: 'feature_store' },
  { kind: 'coarse_ranker', label: 'Coarse Ranker Funnel', desc: 'Truncate K_in -> K_out (CPU/GPU)', singletonId: 'coarse_ranker' },
  { kind: 'second_stage_reranker', label: '2nd-Stage Reranker', desc: 'Heavy top-50 listwise rerank', singletonId: 'second_stage_reranker' },
  { kind: 'custom_stage', label: 'Custom Stage', desc: 'Guardrail / business rules (addable)' },
];

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  blueprint,
  dagNodes,
  workload,
  selectedNodeId,
  onSelectNode,
  onToggleGr,
  onAddComponent,
  onChangeWorkload,
}) => {
  const grOn =
    blueprint.gr_enabled && blueprint.num_gr_replicas > 0 && blueprint.routing_policy !== 'ann_only';
  const presentIds = new Set(dagNodes.map((n) => n.id));

  return (
    <aside className="w-64 shrink-0 border-r border-[#E2E6EC] bg-white flex flex-col overflow-y-auto">
      {/* Core Anchor Nodes */}
      <div className="p-2.5 border-b border-[#E2E6EC]">
        <div className="flex items-center justify-between mb-1.5">
          <h2 className="text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
            Core Pipeline Nodes
          </h2>
          <span className="text-[10px] font-mono text-[#94A3B8]">Click</span>
        </div>
        <div className="space-y-1">
          {CORE_NODES.map((item) => {
            const active = selectedNodeId === item.id;
            return (
              <div
                key={item.id}
                onMouseDown={() => onSelectNode(item.id)}
                onClick={() => onSelectNode(item.id)}
                className={`px-2 py-1.5 rounded-md border cursor-pointer transition-colors ${
                  active
                    ? 'bg-[#F7F8FA] border-[#1D4ED8] text-[#111827]'
                    : 'bg-white border-[#E2E6EC] hover:bg-[#F7F8FA] text-[#334155]'
                }`}
              >
                <div className="text-[11px] font-medium text-[#111827] truncate leading-tight">
                  {item.label}
                </div>
                <div className="text-[10px] text-[#64748B] truncate leading-tight mt-0.5">
                  {item.desc}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Addable / Pluggable DAG Components */}
      <div className="p-2.5 border-b border-[#E2E6EC]">
        <div className="flex items-center justify-between mb-1.5">
          <h2 className="text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
            Addable DAG Blocks
          </h2>
          <span className="text-[10px] font-mono text-[#94A3B8]">Drag / +Add</span>
        </div>
        <div className="space-y-1">
          {OPTIONAL_BLOCKS.map((item) => {
            const exists = item.singletonId ? presentIds.has(item.singletonId) : false;
            const active = item.singletonId ? selectedNodeId === item.singletonId : false;
            return (
              <div
                key={item.kind}
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData('application/recvidur-node', item.kind);
                  e.dataTransfer.effectAllowed = 'copy';
                }}
                onMouseDown={() => {
                  if (exists && item.singletonId) onSelectNode(item.singletonId);
                }}
                className={`group flex items-center justify-between gap-1.5 px-2 py-1.5 rounded-md border cursor-pointer transition-colors ${
                  active
                    ? 'bg-[#F7F8FA] border-[#1D4ED8]'
                    : 'bg-white border-[#E2E6EC] hover:bg-[#F7F8FA]'
                }`}
              >
                <div className="flex items-center gap-1 min-w-0">
                  <GripVertical className="w-3 h-3 text-[#94A3B8] shrink-0" />
                  <div className="min-w-0">
                    <div className="text-[11px] font-medium text-[#111827] truncate leading-tight">
                      {item.label}
                    </div>
                    <div className="text-[10px] text-[#64748B] truncate leading-tight mt-0.5">
                      {item.desc}
                    </div>
                  </div>
                </div>

                {item.kind === 'gr_onerec' ? (
                  <button
                    type="button"
                    onMouseDown={(e) => e.stopPropagation()}
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleGr();
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border shrink-0 ${
                      grOn
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#D1D5DB] text-[#64748B]'
                    }`}
                  >
                    {grOn ? 'ON' : 'OFF'}
                  </button>
                ) : (
                  <button
                    type="button"
                    onMouseDown={(e) => e.stopPropagation()}
                    onClick={(e) => {
                      e.stopPropagation();
                      if (exists && item.singletonId) {
                        onSelectNode(item.singletonId);
                      } else {
                        onAddComponent(item.kind);
                      }
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border shrink-0 flex items-center gap-0.5 ${
                      exists
                        ? 'bg-[#F7F8FA] border-[#E2E6EC] text-[#15803D]'
                        : 'bg-white border-[#D1D5DB] text-[#111827] hover:bg-[#18181B] hover:text-white hover:border-[#18181B]'
                    }`}
                    title={exists ? 'Already in DAG (click to inspect)' : `Add ${item.label} to DAG`}
                  >
                    {exists ? 'IN' : <><Plus className="w-2.5 h-2.5" />Add</>}
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Workload & SLA Controls */}
      <div className="p-2.5 space-y-2.5 flex-1">
        <h2 className="text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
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
          label="Drift / Churn"
          valueLabel={`${workload.drift_churn_rate_per_min.toFixed(0)} /min`}
          min={2}
          max={40}
          step={1}
          value={workload.drift_churn_rate_per_min}
          onChange={(v) => onChangeWorkload({ drift_churn_rate_per_min: v })}
        />

        <div className="border-t border-[#E2E6EC] pt-2.5 space-y-2.5">
          <SliderField
            label="LC E2E p99 SLA"
            valueLabel={`${(workload.sla_lc_e2e_p99_ms / 1000).toFixed(1)} s`}
            min={2000}
            max={30000}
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

          <div className="flex items-center justify-between pt-0.5">
            <span className="text-[11px] text-[#64748B]">Horizon</span>
            <div className="flex items-center gap-0.5 bg-[#F7F8FA] border border-[#E2E6EC] rounded p-0.5 text-[10px] font-mono tabular-nums">
              {[
                { label: 'Fast 15s', dur: 15, warm: 3, isActive: workload.duration_seconds <= 22 },
                { label: 'Std 30s', dur: 30, warm: 5, isActive: workload.duration_seconds > 22 && workload.duration_seconds <= 45 },
                { label: 'Full 60s', dur: 60, warm: 10, isActive: workload.duration_seconds > 45 },
              ].map((opt) => (
                <button
                  key={opt.dur}
                  type="button"
                  onClick={() => onChangeWorkload({ duration_seconds: opt.dur, warmup_seconds: opt.warm })}
                  className={`px-1.5 py-0.5 rounded transition-colors ${
                    opt.isActive
                      ? 'bg-white text-[#111827] border border-[#E2E6EC] font-medium'
                      : 'text-[#64748B] hover:text-[#111827] border border-transparent'
                  }`}
                  title={`Set simulation window to ${opt.dur}s (${opt.warm}s warmup)`}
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
