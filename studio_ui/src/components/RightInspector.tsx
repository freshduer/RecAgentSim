import React from 'react';
import { GitCompare } from 'lucide-react';
import type {
  BlueprintConfig,
  CatalogResponse,
  ClusterMode,
  KVPolicy,
  LLMModelId,
  NodeKind,
  ProtocolType,
  RoutingPolicy,
} from '../types';

interface RightInspectorProps {
  selectedNode: NodeKind;
  blueprint: BlueprintConfig;
  catalog: CatalogResponse | null;
  onChangeBlueprint: (patch: Partial<BlueprintConfig>) => void;
  compareMode: boolean;
  baselineBlueprint: BlueprintConfig;
  onChangeBaselinePreset: (variant: 'preset' | 'no_gr' | 'naive_colocate' | 'lru_recompute' | 'http_json') => void;
}

const NODE_TITLES: Record<NodeKind, string> = {
  control_plane: 'Control Plane Gateway',
  small_llm_pool: 'Small-LLM Pool (TP=1)',
  ann_search: 'ANN / FAISS-IVF (1M)',
  gr_onerec: 'GR-OneRec SID Plugin',
  dlrm_ranker: 'DLRM Ranker Pool',
  feed_cache: 'Feed Candidate Cache',
};

export const RightInspector: React.FC<RightInspectorProps> = ({
  selectedNode,
  blueprint,
  catalog,
  onChangeBlueprint,
  compareMode,
  baselineBlueprint,
  onChangeBaselinePreset,
}) => {
  const selectedModel = catalog?.llm_models.find((m) => m.id === blueprint.llm_model);
  const grBeams = catalog?.tools.gr_onerec.beams ?? [];

  return (
    <aside className="w-76 w-[300px] shrink-0 border-l border-[#E2E6EC] bg-white flex flex-col overflow-y-auto">
      <div className="px-3 py-2.5 border-b border-[#E2E6EC] flex items-center justify-between gap-2">
        <div className="min-w-0">
          <h2 className="text-xs font-semibold text-[#111827] truncate">{NODE_TITLES[selectedNode]}</h2>
          <p className="text-[10px] text-[#64748B]">Node Inspector</p>
        </div>
        <span className="text-[10px] font-mono tabular-nums px-1.5 py-0.5 rounded bg-[#F7F8FA] border border-[#E2E6EC] text-[#475569]">
          V100S-32GB
        </span>
      </div>

      <div className="p-3 space-y-3.5 flex-1 text-xs">
        {selectedNode === 'control_plane' && (
          <>
            <Field label="Cluster Scheduling Mode">
              <select
                value={blueprint.cluster_mode}
                onChange={(e) => onChangeBlueprint({ cluster_mode: e.target.value as ClusterMode })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827] focus:outline-none focus:border-[#1D4ED8]"
              >
                {(catalog?.cluster_modes ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </Field>

            <Field label="Transport Protocol">
              <div className="grid grid-cols-2 gap-1.5">
                {(catalog?.protocols ?? []).map((p) => {
                  const active = blueprint.orchestrator_protocol === p.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => onChangeBlueprint({ orchestrator_protocol: p.id as ProtocolType })}
                      className={`p-2 rounded-md border text-left transition-colors ${
                        active
                          ? 'bg-[#F7F8FA] border-[#1D4ED8] text-[#111827]'
                          : 'bg-white border-[#E2E6EC] text-[#64748B] hover:border-[#CBD5E1] hover:text-[#111827]'
                      }`}
                    >
                      <div className="font-semibold text-[11px]">{p.label}</div>
                      <div className="text-[10px] font-mono tabular-nums text-[#64748B] mt-0.5">
                        500QPS: {p.p99_at_500qps_ms ?? '—'} ms
                      </div>
                    </button>
                  );
                })}
              </div>
            </Field>

            <NumberStepper
              label="Orchestrator CPU Nodes"
              value={blueprint.cpu_nodes}
              min={1}
              max={16}
              unit="nodes"
              onChange={(v) => onChangeBlueprint({ cpu_nodes: v })}
            />
          </>
        )}

        {selectedNode === 'small_llm_pool' && (
          <>
            <Field label="Calibrated Model (TP=1, FP16)">
              <select
                value={blueprint.llm_model}
                onChange={(e) => onChangeBlueprint({ llm_model: e.target.value as LLMModelId })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827] focus:outline-none focus:border-[#1D4ED8]"
              >
                {(catalog?.llm_models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} (KV {m.kv_hbm_capacity_gib} GiB)
                  </option>
                ))}
              </select>
              {selectedModel && (
                <div className="mt-1.5 grid grid-cols-3 gap-1 text-[10px] font-mono tabular-nums bg-[#F7F8FA] border border-[#E2E6EC] rounded px-2 py-1 text-[#334155]">
                  <div>KV {selectedModel.kv_hbm_capacity_gib}G</div>
                  <div>PF {selectedModel.prefill_512_ms}ms</div>
                  <div>Dec {selectedModel.decode_bs1_ms}ms</div>
                </div>
              )}
            </Field>

            <NumberStepper
              label="LLM GPU Replicas"
              value={blueprint.num_llm_replicas}
              min={1}
              max={48}
              unit="GPUs"
              onChange={(v) => onChangeBlueprint({ num_llm_replicas: v })}
            />

            <Field label="Tool-Wait KV Retention Policy">
              <select
                value={blueprint.kv_policy}
                onChange={(e) => onChangeBlueprint({ kv_policy: e.target.value as KVPolicy })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827] focus:outline-none focus:border-[#1D4ED8]"
              >
                {(catalog?.kv_policies ?? []).map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.label}
                  </option>
                ))}
              </select>
            </Field>

            <Field label="Explanation-Stripping Early Exit">
              <div className="grid grid-cols-3 gap-1">
                {[
                  { label: 'Off (3T)', val: null as 1 | 2 | null },
                  { label: 'Turn-2', val: 2 as const },
                  { label: 'Turn-1', val: 1 as const },
                ].map((opt) => (
                  <button
                    key={String(opt.val)}
                    type="button"
                    onClick={() => onChangeBlueprint({ early_exit_turn_cap: opt.val })}
                    className={`py-1 rounded-md border text-[11px] font-medium transition-colors ${
                      blueprint.early_exit_turn_cap === opt.val
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#E2E6EC] text-[#475569] hover:bg-[#F7F8FA]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <p className="text-[10px] text-[#64748B] mt-1">
                Turn-2 skips explanation synthesis (~53% fewer tokens, 0% Hit@10 loss).
              </p>
            </Field>

            <NumberStepper
              label="vLLM max_num_seqs"
              value={blueprint.max_num_seqs}
              min={4}
              max={64}
              step={4}
              unit="seqs"
              onChange={(v) => onChangeBlueprint({ max_num_seqs: v })}
            />

            <ToggleRow
              label="Automatic Prefix Caching (APC)"
              checked={blueprint.enable_prefix_caching}
              onChange={(v) => onChangeBlueprint({ enable_prefix_caching: v })}
            />

            <ToggleRow
              label="4K Structured Agentic Context"
              checked={blueprint.min_prompt_tokens >= 2048}
              onChange={(v) =>
                onChangeBlueprint(
                  v
                    ? {
                        min_prompt_tokens: 3072,
                        shared_system_prefix_tokens: 2560,
                        decode_token_scale: 0.25,
                        enable_prefix_caching: true,
                      }
                    : {
                        min_prompt_tokens: 0,
                        shared_system_prefix_tokens: 0,
                        decode_token_scale: 1.0,
                      },
                )
              }
            />
          </>
        )}

        {selectedNode === 'gr_onerec' && (
          <>
            <ToggleRow
              label="Enable GR-OneRec / TIGER SID"
              checked={blueprint.gr_enabled}
              onChange={(v) =>
                onChangeBlueprint({
                  gr_enabled: v,
                  num_gr_replicas: v ? Math.max(1, blueprint.num_gr_replicas) : 0,
                  routing_policy: v
                    ? blueprint.routing_policy === 'ann_only'
                      ? 'adaptive'
                      : blueprint.routing_policy
                    : 'ann_only',
                })
              }
            />

            <NumberStepper
              label="GR-SID GPU Replicas"
              value={blueprint.num_gr_replicas}
              min={0}
              max={24}
              unit="GPUs"
              onChange={(v) =>
                onChangeBlueprint({
                  num_gr_replicas: v,
                  gr_enabled: v > 0,
                  routing_policy: v > 0 && blueprint.routing_policy === 'ann_only' ? 'adaptive' : blueprint.routing_policy,
                })
              }
            />

            <Field label="Recall Routing Policy">
              <select
                value={blueprint.routing_policy}
                disabled={!blueprint.gr_enabled}
                onChange={(e) => onChangeBlueprint({ routing_policy: e.target.value as RoutingPolicy })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827] disabled:bg-[#F7F8FA] disabled:text-[#94A3B8]"
              >
                {(catalog?.routing_policies ?? []).map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.label}
                  </option>
                ))}
              </select>
            </Field>

            <Field label="4-Layer SID Beam Width">
              <div className="grid grid-cols-2 gap-1.5">
                {grBeams.map((b) => {
                  const active = blueprint.gr_beam_width === b.beam_width;
                  return (
                    <button
                      key={b.beam_width}
                      type="button"
                      disabled={!blueprint.gr_enabled}
                      onClick={() => onChangeBlueprint({ gr_beam_width: b.beam_width })}
                      className={`p-2 rounded-md border text-left transition-colors disabled:opacity-45 ${
                        active
                          ? 'bg-[#F7F8FA] border-[#1D4ED8] text-[#111827]'
                          : 'bg-white border-[#E2E6EC] text-[#64748B] hover:border-[#CBD5E1]'
                      }`}
                    >
                      <div className="font-mono tabular-nums font-semibold text-[11px] text-[#111827]">
                        Beam = {b.beam_width}
                      </div>
                      <div className="text-[10px] font-mono tabular-nums text-[#64748B]">
                        {b.p50_ms}ms · {b.est_capacity_qps_per_gpu}/G
                      </div>
                    </button>
                  );
                })}
              </div>
            </Field>

            {blueprint.routing_policy === 'adaptive' && blueprint.gr_enabled && (
              <Field label={`Adaptive GR Share: ${(blueprint.adaptive_gr_fraction * 100).toFixed(0)}%`}>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={blueprint.adaptive_gr_fraction}
                  onChange={(e) => onChangeBlueprint({ adaptive_gr_fraction: parseFloat(e.target.value) })}
                  className="w-full studio-range"
                />
              </Field>
            )}
          </>
        )}

        {selectedNode === 'ann_search' && (
          <>
            <div className="p-2.5 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] text-[11px] text-[#475569] leading-relaxed">
              Calibrated on 1M-item FAISS-IVF index (
              <span className="font-mono tabular-nums text-[#111827]">
                p50 = {catalog?.tools.ann_search.p50_c1_ms ?? 2.22} ms
              </span>{' '}
              at concurrency=1).
            </div>
            <NumberStepper
              label="ANN CPU Shards"
              value={blueprint.num_ann_replicas}
              min={1}
              max={16}
              unit="shards"
              onChange={(v) => onChangeBlueprint({ num_ann_replicas: v })}
            />
          </>
        )}

        {selectedNode === 'dlrm_ranker' && (
          <>
            <div className="p-2.5 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] text-[11px] text-[#475569] leading-relaxed">
              Process-isolated GPU precision ranker (
              <span className="font-mono tabular-nums text-[#111827]">
                p50 = {catalog?.tools.dlrm_ranker.p50_b1_ms ?? 1.01} ms
              </span>{' '}
              at bs=1) avoiding Python GIL contention with GR-SID.
            </div>
            <NumberStepper
              label="DLRM GPU Replicas"
              value={blueprint.num_dlrm_replicas}
              min={1}
              max={16}
              unit="GPUs"
              onChange={(v) => onChangeBlueprint({ num_dlrm_replicas: v })}
            />
            <NumberStepper
              label="Dynamic Max Batch"
              value={blueprint.dlrm_max_batch_size}
              min={1}
              max={64}
              step={1}
              unit="reqs"
              onChange={(v) => onChangeBlueprint({ dlrm_max_batch_size: v })}
            />
          </>
        )}

        {selectedNode === 'feed_cache' && (
          <>
            <Field label={`Initial Warm Cache: ${(blueprint.warm_cache_fraction * 100).toFixed(0)}%`}>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={blueprint.warm_cache_fraction}
                onChange={(e) => onChangeBlueprint({ warm_cache_fraction: parseFloat(e.target.value) })}
                className="w-full studio-range"
              />
            </Field>
            <NumberStepper
              label="Cache Entry TTL"
              value={Math.round(blueprint.feed_ttl_seconds)}
              min={15}
              max={900}
              step={15}
              unit="sec"
              onChange={(v) => onChangeBlueprint({ feed_ttl_seconds: v })}
            />
            <ToggleRow
              label="Staleness-Aware BE Cancellation"
              checked={blueprint.enable_staleness_expiry}
              onChange={(v) => onChangeBlueprint({ enable_staleness_expiry: v })}
            />
          </>
        )}

        {/* A/B Baseline Selector */}
        {compareMode && (
          <div className="pt-3 border-t border-[#E2E6EC] space-y-2">
            <div className="flex items-center gap-1.5 text-[#1D4ED8] font-semibold text-[11px]">
              <GitCompare className="w-3.5 h-3.5" />
              <span>A/B Baseline</span>
            </div>
            <p className="text-[10px] text-[#64748B] font-mono truncate">
              {baselineBlueprint.name}
            </p>
            <div className="grid grid-cols-2 gap-1.5">
              {[
                { id: 'preset', label: 'Preset Base' },
                { id: 'no_gr', label: 'GR Disabled' },
                { id: 'naive_colocate', label: 'Naive-FIFO' },
                { id: 'lru_recompute', label: 'LRU KV' },
                { id: 'http_json', label: 'HTTP+JSON' },
              ].map((v) => (
                <button
                  key={v.id}
                  type="button"
                  onClick={() =>
                    onChangeBaselinePreset(
                      v.id as 'preset' | 'no_gr' | 'naive_colocate' | 'lru_recompute' | 'http_json',
                    )
                  }
                  className="px-2 py-1 rounded-md bg-[#F7F8FA] hover:bg-[#EFF6FF] border border-[#E2E6EC] hover:border-[#BFDBFE] text-[10px] text-[#334155] hover:text-[#1D4ED8] font-medium transition-colors"
                >
                  vs. {v.label}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};

const Field: React.FC<{ label: string; children: React.ReactNode }> = ({ label, children }) => (
  <div>
    <label className="block text-[11px] font-medium text-[#334155] mb-1">{label}</label>
    {children}
  </div>
);

const NumberStepper: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit: string;
  onChange: (v: number) => void;
}> = ({ label, value, min, max, step = 1, unit, onChange }) => (
  <div className="flex items-center justify-between gap-2">
    <span className="text-[11px] text-[#334155]">{label}</span>
    <div className="flex items-center gap-1">
      <button
        type="button"
        onClick={() => onChange(Math.max(min, value - step))}
        className="w-6 h-6 rounded border border-[#D1D5DB] bg-white hover:bg-[#F7F8FA] text-[#111827] font-mono text-xs"
      >
        -
      </button>
      <span className="min-w-[66px] text-center font-mono tabular-nums text-[11px] text-[#111827] font-semibold">
        {value} <span className="text-[10px] font-normal text-[#64748B]">{unit}</span>
      </span>
      <button
        type="button"
        onClick={() => onChange(Math.min(max, value + step))}
        className="w-6 h-6 rounded border border-[#D1D5DB] bg-white hover:bg-[#F7F8FA] text-[#111827] font-mono text-xs"
      >
        +
      </button>
    </div>
  </div>
);

const ToggleRow: React.FC<{ label: string; checked: boolean; onChange: (v: boolean) => void }> = ({
  label,
  checked,
  onChange,
}) => (
  <label className="flex items-center justify-between gap-2 cursor-pointer py-0.5">
    <span className="text-[11px] text-[#334155]">{label}</span>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`w-8 h-[18px] rounded-full transition-colors p-0.5 ${
        checked ? 'bg-[#18181B]' : 'bg-[#CBD5E1]'
      }`}
    >
      <span
        className={`block w-3.5 h-3.5 rounded-full bg-white shadow-sm transition-transform ${
          checked ? 'translate-x-3.5' : 'translate-x-0'
        }`}
      />
    </button>
  </label>
);
