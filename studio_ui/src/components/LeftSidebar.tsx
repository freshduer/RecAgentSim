import React, { useRef, useState } from 'react';
import { ChevronDown, ChevronRight, FileText, GripVertical, Plus, Upload, X } from 'lucide-react';
import { NumericBox, NumericSlider } from './NumericInput';
import type {
  BlueprintConfig,
  DAGNodeConfig,
  NodeKind,
  QualityProfileConfig,
  WorkloadConfig,
} from '../types';

interface LeftSidebarProps {
  blueprint: BlueprintConfig;
  dagNodes: DAGNodeConfig[];
  workload: WorkloadConfig;
  selectedNodeId: string;
  onSelectNode: (id: string) => void;
  onAddComponent: (kind: NodeKind) => void;
  onChangeWorkload: (patch: Partial<WorkloadConfig>) => void;
  onLoadSampleTrace: (mode: 'pure_recsys' | 'dual_mode') => void;
  onUploadTrace: (name: string, content: string, fmt: 'csv' | 'jsonl' | 'auto') => void;
  onClearTrace: () => void;
  onChangeQualityProfile: (qp: QualityProfileConfig) => void;
  traceMeta?: {
    format: string;
    total_requests: number;
    effective_qps: number;
    duration_seconds: number;
  } | null;
}

const PALETTE_BLOCKS: Array<{ kind: NodeKind; label: string; desc: string; group: 'gpu' | 'cpu' }> = [
  { kind: 'dlrm_ranker', label: 'Sparse Table Ranker (DLRM)', desc: 'R×S sharded + HBM cache', group: 'gpu' },
  { kind: 'ann_search', label: 'Vector Index (FAISS-IVF)', desc: 'S-shard scatter-gather', group: 'cpu' },
  { kind: 'gr_onerec', label: 'GR-OneRec SID', desc: '4-layer prefix-trie GPU', group: 'gpu' },
  { kind: 'small_llm_pool', label: 'Small-LLM Pool', desc: 'TP=1 Qwen + KV policy', group: 'gpu' },
  { kind: 'feature_store', label: 'Feature Store (KV Lookup)', desc: 'Batch KV feature fetch', group: 'cpu' },
  { kind: 'coarse_ranker', label: 'Coarse Ranker', desc: 'Funnel K_in → K_out', group: 'cpu' },
  { kind: 'second_stage_reranker', label: '2nd-Stage Rerank', desc: 'Heavy top-K listwise', group: 'gpu' },
  { kind: 'feed_cache', label: 'Materialized Feed Cache', desc: 'DRAM cache + fallback', group: 'cpu' },
  { kind: 'custom_stage', label: 'Custom Stage', desc: 'Guardrail / rules stage', group: 'cpu' },
];

const DEFAULT_CUSTOM_QP_JSON = JSON.stringify(
  {
    metric_name: 'Offline-AUC',
    branch_scores: { default: 0.785, gr_only: 0.812, ann_only: 0.772 },
    node_bonuses: { second_stage_reranker: 0.015 },
    timeout_degrade_penalty: 0.03,
  },
  null,
  2,
);

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  blueprint,
  dagNodes,
  workload,
  selectedNodeId,
  onSelectNode,
  onAddComponent,
  onChangeWorkload,
  onLoadSampleTrace,
  onUploadTrace,
  onClearTrace,
  onChangeQualityProfile,
  traceMeta,
}) => {
  const [traceOpen, setTraceOpen] = useState(false);
  const [qpOpen, setQpOpen] = useState(false);
  const [qpDraft, setQpDraft] = useState<string>(DEFAULT_CUSTOM_QP_JSON);
  const [qpErr, setQpErr] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const countByKind = (kind: NodeKind) => dagNodes.filter((n) => n.kind === kind && n.enabled).length;
  const isPureRecSys = countByKind('small_llm_pool') === 0;
  const qp: QualityProfileConfig = blueprint.quality_profile ?? {
    enabled: false,
    mode: 'none',
    metric_name: 'Custom-Utility',
    branch_scores: {},
    node_bonuses: {},
    timeout_degrade_penalty: 0.05,
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const content = String(reader.result ?? '');
      const lower = file.name.toLowerCase();
      const fmt: 'csv' | 'jsonl' | 'auto' = lower.endsWith('.csv')
        ? 'csv'
        : lower.endsWith('.jsonl') || lower.endsWith('.json')
          ? 'jsonl'
          : 'auto';
      onUploadTrace(file.name, content, fmt);
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleApplyCustomQp = () => {
    try {
      const parsed = JSON.parse(qpDraft) as Partial<QualityProfileConfig>;
      setQpErr(null);
      onChangeQualityProfile({
        enabled: true,
        mode: 'custom',
        metric_name: typeof parsed.metric_name === 'string' ? parsed.metric_name : 'Custom-Utility',
        branch_scores:
          parsed.branch_scores && typeof parsed.branch_scores === 'object' ? parsed.branch_scores : {},
        node_bonuses:
          parsed.node_bonuses && typeof parsed.node_bonuses === 'object' ? parsed.node_bonuses : {},
        timeout_degrade_penalty:
          typeof parsed.timeout_degrade_penalty === 'number' ? parsed.timeout_degrade_penalty : 0.05,
      });
    } catch (err) {
      setQpErr(err instanceof Error ? err.message : 'Invalid JSON');
    }
  };

  return (
    <aside className="w-64 shrink-0 border-r border-[#E2E6EC] bg-white flex flex-col overflow-y-auto">
      {/* Multi-Instance Component Palette */}
      <div className="p-2.5 border-b border-[#E2E6EC]">
        <div className="flex items-center justify-between mb-1.5">
          <h2 className="text-[12px] font-semibold uppercase tracking-wider text-[#64748B]">
            Addable Components
          </h2>
          <span className="text-[12px] font-mono text-[#94A3B8]">Multi-Instance</span>
        </div>

        {/* Anchor Gateway */}
        <div
          onMouseDown={() => onSelectNode('control_plane')}
          onClick={() => onSelectNode('control_plane')}
          className={`px-2 py-1.5 mb-1.5 rounded-md border cursor-pointer transition-colors ${
            selectedNodeId === 'control_plane'
              ? 'bg-[#F7F8FA] border-[#1D4ED8]'
              : 'bg-[#F7F8FA]/50 border-[#E2E6EC] hover:bg-[#F7F8FA]'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-medium text-[#111827] truncate">Control Plane Gateway</span>
            <span className="text-[11px] font-mono px-1 rounded bg-white border border-[#E2E6EC] text-[#64748B]">
              ENTRY
            </span>
          </div>
          <div className="text-[12px] text-[#64748B] truncate mt-0.5">
            {isPureRecSys ? 'Pure RecSys Router (0 LLM)' : 'Dual-Mode gRPC/HTTP Router'}
          </div>
        </div>

        <div className="space-y-1">
          {PALETTE_BLOCKS.map((item) => {
            const cnt = countByKind(item.kind);
            const firstOfKind = dagNodes.find((n) => n.kind === item.kind);
            const active = firstOfKind ? selectedNodeId === firstOfKind.id : false;
            return (
              <div
                key={item.kind}
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData('application/recvidur-node', item.kind);
                  e.dataTransfer.effectAllowed = 'copy';
                }}
                onMouseDown={() => {
                  if (firstOfKind) onSelectNode(firstOfKind.id);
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
                    <div className="flex items-center gap-1">
                      <span className="text-[13px] font-medium text-[#111827] truncate leading-tight">
                        {item.label}
                      </span>
                      {cnt > 0 && (
                        <span className="text-[11px] font-mono tabular-nums px-1 rounded bg-[#F1F5F9] text-[#334155]">
                          ×{cnt}
                        </span>
                      )}
                    </div>
                    <div className="text-[12px] text-[#64748B] truncate leading-tight mt-0.5">
                      {item.desc}
                    </div>
                  </div>
                </div>

                <button
                  type="button"
                  onMouseDown={(e) => e.stopPropagation()}
                  onClick={(e) => {
                    e.stopPropagation();
                    onAddComponent(item.kind);
                  }}
                  className="px-1.5 py-0.5 rounded text-[12px] font-mono border shrink-0 flex items-center gap-0.5 bg-white border-[#D1D5DB] text-[#111827] hover:bg-[#18181B] hover:text-white hover:border-[#18181B]"
                  title={`Add another ${item.label} instance to DAG`}
                >
                  <Plus className="w-2.5 h-2.5" />
                  Add
                </button>
              </div>
            );
          })}
        </div>
      </div>

      {/* Workload & SLA Controls */}
      <div className="p-2.5 space-y-2 border-b border-[#E2E6EC]">
        <div className="flex items-center justify-between">
          <h2 className="text-[12px] font-semibold uppercase tracking-wider text-[#64748B]">
            Workload & SLA
          </h2>
          {isPureRecSys && (
            <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-[#EFF6FF] border border-[#BFDBFE] text-[#1D4ED8]">
              0-LLM RecSys
            </span>
          )}
        </div>

        <NumericSlider
          label={isPureRecSys ? 'RecSys Arrival' : 'LC Chat Arrival'}
          min={0}
          sliderMax={isPureRecSys ? 400 : 40}
          inputMax={3000}
          step={isPureRecSys ? 5 : 0.5}
          unit="QPS"
          value={workload.lc_qps}
          onChange={(v) => onChangeWorkload({ lc_qps: v })}
        />

        <NumericSlider
          label="Feed Arrival"
          min={0}
          sliderMax={600}
          inputMax={3000}
          step={10}
          integer
          unit="QPS"
          value={workload.feed_qps}
          onChange={(v) => onChangeWorkload({ feed_qps: v })}
        />

        <NumericSlider
          label="Flash-Sale Burst"
          min={1.0}
          sliderMax={3.5}
          inputMax={5.0}
          step={0.1}
          unit="×"
          value={workload.burst_multiplier}
          accent={workload.burst_multiplier > 1.2 ? 'text-[#B45309]' : undefined}
          onChange={(v) => onChangeWorkload({ burst_multiplier: v })}
        />

        {!isPureRecSys && (
          <NumericSlider
            label="Drift / Churn"
            min={1}
            sliderMax={40}
            inputMax={60}
            step={1}
            integer
            unit="/m"
            value={workload.drift_churn_rate_per_min}
            onChange={(v) => onChangeWorkload({ drift_churn_rate_per_min: v })}
          />
        )}

        <div className="border-t border-[#E2E6EC] pt-2 space-y-2">
          {isPureRecSys && (
            <div className="text-[12px] font-mono text-[#475569] bg-[#F7F8FA] border border-[#E2E6EC] rounded px-2 py-1">
              0-LLM Total Arrival:{' '}
              <span className="font-semibold text-[#111827]">
                {Math.round(workload.lc_qps + workload.feed_qps)} QPS
              </span>{' '}
              (RecSys + Feed)
            </div>
          )}
          <NumericSlider
            label={isPureRecSys ? 'RecSys E2E p99 SLA' : 'LC E2E p99 SLA'}
            min={10}
            sliderMax={isPureRecSys ? 1000 : 30000}
            inputMax={30000}
            step={isPureRecSys ? 10 : 250}
            integer
            unit="ms"
            value={
              isPureRecSys
                ? (workload.sla_lc_e2e_p99_ms > 1000 ? workload.sla_feed_e2e_p99_ms : workload.sla_lc_e2e_p99_ms)
                : workload.sla_lc_e2e_p99_ms
            }
            onChange={(v) =>
              onChangeWorkload(
                isPureRecSys
                  ? { sla_lc_e2e_p99_ms: v, sla_feed_e2e_p99_ms: v }
                  : { sla_lc_e2e_p99_ms: v },
              )
            }
          />

          {!isPureRecSys && (
            <NumericSlider
              label="Feed Fallback SLA"
              min={10}
              sliderMax={300}
              inputMax={2000}
              step={10}
              integer
              unit="ms"
              value={workload.sla_feed_e2e_p99_ms}
              onChange={(v) => onChangeWorkload({ sla_feed_e2e_p99_ms: v })}
            />
          )}

          <div className="flex items-center justify-between gap-1.5 pt-0.5">
            <span className="text-[13px] text-[#64748B]">Horizon</span>
            <div className="flex items-center gap-1">
              <div className="flex items-center gap-0.5 bg-[#F7F8FA] border border-[#E2E6EC] rounded p-0.5 text-[12px] font-mono tabular-nums">
                {[
                  { label: '15s', dur: 15, warm: 3 },
                  { label: '30s', dur: 30, warm: 5 },
                  { label: '60s', dur: 60, warm: 10 },
                ].map((opt) => (
                  <button
                    key={opt.dur}
                    type="button"
                    onClick={() => onChangeWorkload({ duration_seconds: opt.dur, warmup_seconds: opt.warm })}
                    className={`px-1.5 py-0.5 rounded transition-colors ${
                      Math.round(workload.duration_seconds) === opt.dur
                        ? 'bg-white text-[#111827] border border-[#E2E6EC] font-medium'
                        : 'text-[#64748B] hover:text-[#111827] border border-transparent'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <NumericBox
                value={workload.duration_seconds}
                min={5}
                max={120}
                step={5}
                integer
                unit="s"
                className="w-[54px]"
                inputClassName="text-right"
                ariaLabel="Simulation Horizon Seconds"
                onChange={(dur) => onChangeWorkload({ duration_seconds: dur, warmup_seconds: Math.min(30, Math.max(1, Math.round(dur * 0.2))) })}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Collapsible Real Trace Replay */}
      <div className="border-b border-[#E2E6EC]">
        <button
          type="button"
          onClick={() => setTraceOpen((v) => !v)}
          className="w-full px-2.5 py-2 flex items-center justify-between text-[12px] font-semibold uppercase tracking-wider text-[#64748B] hover:bg-[#F7F8FA]"
        >
          <span className="flex items-center gap-1">
            {traceOpen ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
            Real Traffic Trace
          </span>
          {workload.custom_trace_content && (
            <span className="text-[11px] font-mono px-1 rounded bg-[#EFF6FF] text-[#1D4ED8]">ACTIVE</span>
          )}
        </button>

        {traceOpen && (
          <div className="px-2.5 pb-2.5 space-y-1.5 text-[13px]">
            <p className="text-[12px] text-[#64748B] leading-snug">
              Import CSV/JSONL (<span className="font-mono">timestamp_s, req_type, k_candidates</span>) to replay real production traffic.
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,.jsonl,.json,.txt"
              onChange={handleFileChange}
              className="hidden"
            />
            <div className="flex gap-1">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex-1 flex items-center justify-center gap-1 px-2 py-1 rounded border border-[#D1D5DB] bg-white hover:bg-[#F7F8FA] text-[12px] font-medium text-[#111827]"
              >
                <Upload className="w-3 h-3" />
                Upload CSV/JSONL
              </button>
              {workload.custom_trace_content && (
                <button
                  type="button"
                  onClick={onClearTrace}
                  className="px-1.5 py-1 rounded border border-[#FECACA] bg-[#FEF2F2] text-[#B91C1C]"
                  title="Clear custom trace and return to Poisson arrivals"
                >
                  <X className="w-3 h-3" />
                </button>
              )}
            </div>
            <div className="grid grid-cols-2 gap-1">
              <button
                type="button"
                onClick={() => onLoadSampleTrace('pure_recsys')}
                className="px-1.5 py-1 rounded border border-[#E2E6EC] bg-[#F7F8FA] hover:bg-[#EFF6FF] text-[12px] text-[#334155] font-medium"
              >
                Sample RecSys
              </button>
              <button
                type="button"
                onClick={() => onLoadSampleTrace('dual_mode')}
                className="px-1.5 py-1 rounded border border-[#E2E6EC] bg-[#F7F8FA] hover:bg-[#EFF6FF] text-[12px] text-[#334155] font-medium"
              >
                Sample Dual
              </button>
            </div>
            {workload.custom_trace_content && (
              <div className="p-1.5 rounded bg-[#F7F8FA] border border-[#E2E6EC] text-[12px] font-mono text-[#334155]">
                <div className="flex items-center gap-1 truncate font-semibold text-[#111827]">
                  <FileText className="w-3 h-3 shrink-0" />
                  <span className="truncate">{workload.custom_trace_name ?? 'custom_trace'}</span>
                </div>
                {traceMeta && (
                  <div className="text-[#64748B] mt-0.5">
                    {traceMeta.total_requests} reqs · {traceMeta.effective_qps} QPS · {traceMeta.duration_seconds}s
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Collapsible Optional Quality Profile Plugin */}
      <div>
        <button
          type="button"
          onClick={() => setQpOpen((v) => !v)}
          className="w-full px-2.5 py-2 flex items-center justify-between text-[12px] font-semibold uppercase tracking-wider text-[#64748B] hover:bg-[#F7F8FA]"
        >
          <span className="flex items-center gap-1">
            {qpOpen ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
            Quality Profile (Opt.)
          </span>
          <span className="text-[11px] font-mono px-1 rounded bg-[#F7F8FA] border border-[#E2E6EC] text-[#475569]">
            {qp.enabled && qp.mode !== 'none' ? qp.mode : 'OFF'}
          </span>
        </button>

        {qpOpen && (
          <div className="px-2.5 pb-3 space-y-1.5 text-[13px]">
            <p className="text-[12px] text-[#64748B] leading-snug">
              Pure Performance Mode by default. Optionally attach offline-measured branch scores.
            </p>
            <div className="grid grid-cols-3 gap-1">
              {(
                [
                  { id: 'none', label: 'Off' },
                  { id: 'builtin_ml1m', label: 'ML-1M' },
                  { id: 'custom', label: 'Custom' },
                ] as const
              ).map((m) => {
                const active = (!qp.enabled && m.id === 'none') || (qp.enabled && qp.mode === m.id);
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      if (m.id === 'none') {
                        onChangeQualityProfile({ ...qp, enabled: false, mode: 'none' });
                      } else if (m.id === 'builtin_ml1m') {
                        onChangeQualityProfile({
                          enabled: true,
                          mode: 'builtin_ml1m',
                          metric_name: 'Hit@10 (ML-1M)',
                          branch_scores: {},
                          node_bonuses: {},
                          timeout_degrade_penalty: 0.05,
                        });
                      } else {
                        handleApplyCustomQp();
                      }
                    }}
                    className={`py-1 rounded border text-[12px] font-mono ${
                      active
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#E2E6EC] text-[#475569]'
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>

            {qp.enabled && qp.mode === 'custom' && (
              <div className="space-y-1">
                <textarea
                  rows={5}
                  value={qpDraft}
                  onChange={(e) => setQpDraft(e.target.value)}
                  className="w-full p-1.5 rounded border border-[#D1D5DB] bg-white font-mono text-[12px] text-[#111827]"
                />
                {qpErr && <div className="text-[12px] text-[#B91C1C] font-mono">{qpErr}</div>}
                <button
                  type="button"
                  onClick={handleApplyCustomQp}
                  className="w-full py-1 rounded bg-[#18181B] text-white text-[12px] font-medium"
                >
                  Apply JSON Profile
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
