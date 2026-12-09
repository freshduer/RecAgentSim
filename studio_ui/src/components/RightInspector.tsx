import React from 'react';
import { GitCompare, Trash2 } from 'lucide-react';
import type {
  BlueprintConfig,
  CatalogResponse,
  ClusterMode,
  CustomStageConfig,
  DAGNodeConfig,
  DLRMPlacement,
  KVPolicy,
  LLMModelId,
  NodeGroup,
  ProtocolType,
  RoutingPolicy,
} from '../types';

interface RightInspectorProps {
  selectedNodeId: string;
  dagNodes: DAGNodeConfig[];
  blueprint: BlueprintConfig;
  catalog: CatalogResponse | null;
  onChangeBlueprint: (patch: Partial<BlueprintConfig>) => void;
  onChangeNodeGroup: (nodeId: string, group: NodeGroup) => void;
  onRemoveNode: (nodeId: string) => void;
  compareMode: boolean;
  baselineBlueprint: BlueprintConfig;
  onChangeBaselinePreset: (variant: 'preset' | 'no_gr' | 'naive_colocate' | 'lru_recompute' | 'http_json') => void;
}

export const RightInspector: React.FC<RightInspectorProps> = ({
  selectedNodeId,
  dagNodes,
  blueprint,
  catalog,
  onChangeBlueprint,
  onChangeNodeGroup,
  onRemoveNode,
  compareMode,
  baselineBlueprint,
  onChangeBaselinePreset,
}) => {
  const nodeObj = dagNodes.find((n) => n.id === selectedNodeId);
  const kind = nodeObj?.kind ?? (selectedNodeId as DAGNodeConfig['kind']);
  const selectedModel = catalog?.llm_models.find((m) => m.id === blueprint.llm_model);
  const grBeams = catalog?.tools.gr_onerec.beams ?? [];

  const dlrmR = blueprint.dlrm_v2.dp_replicas ?? blueprint.num_dlrm_replicas;
  const dlrmS = blueprint.dlrm_v2.mp_shards;
  const embPerShard = blueprint.dlrm_v2.emb_table_gb / Math.max(1, dlrmS);
  const usableHbm = Math.max(1, blueprint.hardware.gpu_hbm_gb - 2.5);
  const willHbmOom = blueprint.dlrm_v2.emb_placement === 'gpu_hbm' && embPerShard > usableHbm;

  const annR = blueprint.ann_v2.replica_groups ?? blueprint.num_ann_replicas;
  const annS = blueprint.ann_v2.index_shards;

  const customStage = blueprint.custom_stages.find((c) => c.stage_id === selectedNodeId);

  const updateCustom = (patch: Partial<CustomStageConfig>) => {
    onChangeBlueprint({
      custom_stages: blueprint.custom_stages.map((c) =>
        c.stage_id === selectedNodeId ? { ...c, ...patch } : c,
      ),
    });
  };

  return (
    <aside className="w-[310px] shrink-0 border-l border-[#E2E6EC] bg-white flex flex-col overflow-y-auto">
      <div className="px-3 py-2.5 border-b border-[#E2E6EC] flex items-center justify-between gap-2">
        <div className="min-w-0">
          <h2 className="text-xs font-semibold text-[#111827] truncate">
            {nodeObj?.label || selectedNodeId}
          </h2>
          <p className="text-[10px] font-mono text-[#64748B]">{kind}</p>
        </div>
        <span className="text-[10px] font-mono tabular-nums px-1.5 py-0.5 rounded bg-[#F7F8FA] border border-[#E2E6EC] text-[#475569]">
          {nodeObj?.node_group === 'gpu_pool' ? 'GPU-Node' : 'CPU-Node'}
        </span>
      </div>

      <div className="p-3 space-y-3 flex-1 text-xs">
        {kind === 'control_plane' && (
          <>
            <Field label="Cluster Scheduling Mode">
              <select
                value={blueprint.cluster_mode}
                onChange={(e) => onChangeBlueprint({ cluster_mode: e.target.value as ClusterMode })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827]"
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
                          : 'bg-white border-[#E2E6EC] text-[#64748B]'
                      }`}
                    >
                      <div className="font-semibold text-[11px]">{p.label}</div>
                      <div className="text-[10px] font-mono tabular-nums text-[#64748B] mt-0.5">
                        500Q: {p.p99_at_500qps_ms ?? '—'}ms
                      </div>
                    </button>
                  );
                })}
              </div>
            </Field>

            <NumberStepper
              label="Orchestrator CPU Quota"
              value={blueprint.orch_cpu_cores}
              min={2}
              max={64}
              step={2}
              unit="cores"
              onChange={(v) => onChangeBlueprint({ orch_cpu_cores: v })}
            />
          </>
        )}

        {kind === 'small_llm_pool' && (
          <>
            <Field label="Calibrated Model (TP=1, FP16)">
              <select
                value={blueprint.llm_model}
                onChange={(e) => onChangeBlueprint({ llm_model: e.target.value as LLMModelId })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827]"
              >
                {(catalog?.llm_models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} (KV {m.kv_hbm_capacity_gib} GiB)
                  </option>
                ))}
              </select>
              {selectedModel && (
                <div className="mt-1 grid grid-cols-3 gap-1 text-[10px] font-mono tabular-nums bg-[#F7F8FA] border border-[#E2E6EC] rounded px-2 py-1 text-[#334155]">
                  <div>KV {selectedModel.kv_hbm_capacity_gib}G</div>
                  <div>PF {selectedModel.prefill_512_ms}ms</div>
                  <div>Dec {selectedModel.decode_bs1_ms}ms</div>
                </div>
              )}
            </Field>

            <NumberStepper
              label="LLM GPU Replicas (TP=1)"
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
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827]"
              >
                {(catalog?.kv_policies ?? []).map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.label}
                  </option>
                ))}
              </select>
            </Field>

            {blueprint.kv_policy === 'dram_offload' && (
              <NumberStepper
                label="KV Offload Pool / Replica"
                value={Math.round(blueprint.dram_offload_gb)}
                min={4}
                max={256}
                step={8}
                unit="GB"
                onChange={(v) => onChangeBlueprint({ dram_offload_gb: v })}
              />
            )}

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
                    className={`py-1 rounded-md border text-[11px] font-medium ${
                      blueprint.early_exit_turn_cap === opt.val
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#E2E6EC] text-[#475569] hover:bg-[#F7F8FA]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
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

        {kind === 'dlrm_ranker' && (
          <>
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] text-[10px] font-mono tabular-nums space-y-0.5 text-[#334155]">
              <div className="flex justify-between">
                <span>Total DLRM GPUs (R × S)</span>
                <b className="text-[#111827]">{dlrmR * dlrmS} GPUs</b>
              </div>
              <div className="flex justify-between">
                <span>Emb / Shard</span>
                <b className={willHbmOom ? 'text-[#B91C1C]' : 'text-[#15803D]'}>
                  {embPerShard.toFixed(1)} GB {willHbmOom ? '(> HBM -> Spill!)' : '(OK)'}
                </b>
              </div>
            </div>

            <NumberStepper
              label="Data-Parallel Replicas (R)"
              value={dlrmR}
              min={1}
              max={16}
              unit="reps"
              onChange={(v) =>
                onChangeBlueprint({
                  num_dlrm_replicas: v,
                  dlrm_v2: { ...blueprint.dlrm_v2, dp_replicas: v },
                })
              }
            />

            <NumberStepper
              label="Model-Parallel Shards (S)"
              value={dlrmS}
              min={1}
              max={16}
              unit="shards"
              onChange={(v) =>
                onChangeBlueprint({
                  dlrm_v2: { ...blueprint.dlrm_v2, mp_shards: v },
                })
              }
            />

            <Field label="Embedding Placement">
              <select
                value={blueprint.dlrm_v2.emb_placement}
                onChange={(e) =>
                  onChangeBlueprint({
                    dlrm_v2: { ...blueprint.dlrm_v2, emb_placement: e.target.value as DLRMPlacement },
                  })
                }
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs text-[#111827]"
              >
                <option value="gpu_hbm">GPU HBM (Fastest, HBM-Bound)</option>
                <option value="host_dram">Host DRAM (PCIe H2D, ~19x slower)</option>
                <option value="remote_ps">Remote Parameter Server (NIC)</option>
              </select>
            </Field>

            <NumberStepper
              label="Embedding Table Size"
              value={Math.round(blueprint.dlrm_v2.emb_table_gb)}
              min={2}
              max={1024}
              step={16}
              unit="GB"
              onChange={(v) =>
                onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, emb_table_gb: v } })
              }
            />

            <div className="grid grid-cols-2 gap-2">
              <Field label="Emb Dim">
                <select
                  value={blueprint.dlrm_v2.emb_dim}
                  onChange={(e) =>
                    onChangeBlueprint({
                      dlrm_v2: { ...blueprint.dlrm_v2, emb_dim: Number(e.target.value) as 32 | 64 | 128 },
                    })
                  }
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-xs font-mono"
                >
                  <option value={32}>32</option>
                  <option value={64}>64</option>
                  <option value={128}>128</option>
                </select>
              </Field>
              <Field label="Sparse Fields">
                <select
                  value={blueprint.dlrm_v2.num_sparse_fields}
                  onChange={(e) =>
                    onChangeBlueprint({
                      dlrm_v2: { ...blueprint.dlrm_v2, num_sparse_fields: Number(e.target.value) as 26 | 64 | 128 },
                    })
                  }
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-xs font-mono"
                >
                  <option value={26}>26</option>
                  <option value={64}>64</option>
                  <option value={128}>128</option>
                </select>
              </Field>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <Field label="MLP Size">
                <select
                  value={blueprint.dlrm_v2.mlp_size}
                  onChange={(e) =>
                    onChangeBlueprint({
                      dlrm_v2: { ...blueprint.dlrm_v2, mlp_size: e.target.value as 'small' | 'med' | 'large' },
                    })
                  }
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-xs"
                >
                  <option value="small">Small</option>
                  <option value="med">Medium</option>
                  <option value="large">Large</option>
                </select>
              </Field>
              <Field label="Candidates K">
                <select
                  value={blueprint.dlrm_v2.k_candidates}
                  onChange={(e) =>
                    onChangeBlueprint({
                      dlrm_v2: { ...blueprint.dlrm_v2, k_candidates: Number(e.target.value) },
                    })
                  }
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-xs font-mono"
                >
                  {[50, 100, 200, 500].map((k) => (
                    <option key={k} value={k}>
                      {k}
                    </option>
                  ))}
                </select>
              </Field>
            </div>

            <NumberStepper
              label="Dynamic Max Batch"
              value={blueprint.dlrm_max_batch_size}
              min={1}
              max={64}
              unit="reqs"
              onChange={(v) => onChangeBlueprint({ dlrm_max_batch_size: v })}
            />

            <NumberStepper
              label="Host CPU Threads / Rep"
              value={blueprint.dlrm_v2.cpu_cores_per_replica}
              min={1}
              max={32}
              unit="cores"
              onChange={(v) =>
                onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, cpu_cores_per_replica: v } })
              }
            />
          </>
        )}

        {kind === 'ann_search' && (
          <>
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] text-[10px] font-mono tabular-nums space-y-0.5 text-[#334155]">
              <div className="flex justify-between">
                <span>Total ANN CPU Cores</span>
                <b className="text-[#111827]">{annS * annR * blueprint.ann_v2.cpu_cores_per_shard}c</b>
              </div>
              <div className="flex justify-between">
                <span>Total ANN RAM</span>
                <b className="text-[#111827]">{(annR * blueprint.ann_v2.ram_gb_per_replica_group).toFixed(0)} GB</b>
              </div>
            </div>

            <NumberStepper
              label="Index Shards (S, Scatter-Gather)"
              value={annS}
              min={1}
              max={8}
              unit="shards"
              onChange={(v) => onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, index_shards: v } })}
            />

            <NumberStepper
              label="Replica Groups (R, Throughput)"
              value={annR}
              min={1}
              max={16}
              unit="groups"
              onChange={(v) =>
                onChangeBlueprint({
                  num_ann_replicas: v,
                  ann_v2: { ...blueprint.ann_v2, replica_groups: v },
                })
              }
            />

            <NumberStepper
              label="CPU Cores / Shard (16c Knee)"
              value={blueprint.ann_v2.cpu_cores_per_shard}
              min={2}
              max={32}
              step={2}
              unit="cores"
              onChange={(v) =>
                onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, cpu_cores_per_shard: v } })
              }
            />

            <NumberStepper
              label="RAM / Replica Group"
              value={Math.round(blueprint.ann_v2.ram_gb_per_replica_group)}
              min={2}
              max={256}
              step={4}
              unit="GB"
              onChange={(v) =>
                onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, ram_gb_per_replica_group: v } })
              }
            />

            <NumberStepper
              label="Catalog Vectors"
              value={Math.round(blueprint.ann_v2.catalog_million)}
              min={1}
              max={50}
              unit="M"
              onChange={(v) =>
                onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, catalog_million: v } })
              }
            />
          </>
        )}

        {kind === 'gr_onerec' && (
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
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-xs"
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
                {grBeams.map((b) => (
                  <button
                    key={b.beam_width}
                    type="button"
                    disabled={!blueprint.gr_enabled}
                    onClick={() => onChangeBlueprint({ gr_beam_width: b.beam_width })}
                    className={`p-1.5 rounded-md border text-left disabled:opacity-45 ${
                      blueprint.gr_beam_width === b.beam_width
                        ? 'bg-[#F7F8FA] border-[#1D4ED8]'
                        : 'bg-white border-[#E2E6EC]'
                    }`}
                  >
                    <div className="font-mono tabular-nums font-semibold text-[11px] text-[#111827]">
                      Beam = {b.beam_width}
                    </div>
                    <div className="text-[10px] font-mono tabular-nums text-[#64748B]">
                      {b.p50_ms}ms · {b.est_capacity_qps_per_gpu}/G
                    </div>
                  </button>
                ))}
              </div>
            </Field>
          </>
        )}

        {kind === 'feed_cache' && (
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
              label="Feed Cache RAM Quota"
              value={Math.round(blueprint.feed_cache_ram_gb)}
              min={2}
              max={256}
              step={4}
              unit="GB"
              onChange={(v) => onChangeBlueprint({ feed_cache_ram_gb: v })}
            />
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

        {kind === 'feature_store' && (
          <>
            <NumberStepper
              label="CPU Cores"
              value={blueprint.feature_store.cpu_cores}
              min={2}
              max={64}
              step={2}
              unit="cores"
              onChange={(v) => onChangeBlueprint({ feature_store: { ...blueprint.feature_store, cpu_cores: v } })}
            />
            <NumberStepper
              label="Host RAM Footprint"
              value={Math.round(blueprint.feature_store.ram_gb)}
              min={4}
              max={512}
              step={8}
              unit="GB"
              onChange={(v) => onChangeBlueprint({ feature_store: { ...blueprint.feature_store, ram_gb: v } })}
            />
            <NumberStepper
              label="Payload / Item"
              value={blueprint.feature_store.bytes_per_item}
              min={256}
              max={8192}
              step={256}
              unit="B"
              onChange={(v) =>
                onChangeBlueprint({ feature_store: { ...blueprint.feature_store, bytes_per_item: v } })
              }
            />
            <NodeGroupSelect
              value={blueprint.feature_store.node_group}
              onChange={(g) => {
                onChangeBlueprint({ feature_store: { ...blueprint.feature_store, node_group: g } });
                onChangeNodeGroup('feature_store', g);
              }}
            />
            <RemoveButton onClick={() => onRemoveNode('feature_store')} />
          </>
        )}

        {kind === 'coarse_ranker' && (
          <>
            <Field label="Execution Device">
              <div className="grid grid-cols-2 gap-1.5">
                {(['cpu', 'gpu'] as const).map((dev) => (
                  <button
                    key={dev}
                    type="button"
                    onClick={() => {
                      const ng: NodeGroup = dev === 'gpu' ? 'gpu_pool' : 'cpu_pool';
                      onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, device: dev, node_group: ng } });
                      onChangeNodeGroup('coarse_ranker', ng);
                    }}
                    className={`py-1 rounded-md border text-[11px] font-mono uppercase ${
                      blueprint.coarse_ranker.device === dev
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#E2E6EC] text-[#475569]'
                    }`}
                  >
                    {dev}
                  </button>
                ))}
              </div>
            </Field>
            {blueprint.coarse_ranker.device === 'gpu' ? (
              <NumberStepper
                label="Coarse GPU Replicas"
                value={blueprint.coarse_ranker.gpu_replicas}
                min={1}
                max={8}
                unit="GPUs"
                onChange={(v) => onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, gpu_replicas: v } })}
              />
            ) : (
              <NumberStepper
                label="CPU Cores"
                value={blueprint.coarse_ranker.cpu_cores}
                min={2}
                max={64}
                step={2}
                unit="cores"
                onChange={(v) => onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, cpu_cores: v } })}
              />
            )}
            <NumberStepper
              label="Input Candidates (K_in)"
              value={blueprint.coarse_ranker.k_in}
              min={200}
              max={5000}
              step={200}
              unit="items"
              onChange={(v) => onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, k_in: v } })}
            />
            <NumberStepper
              label="Output Funnel (K_out -> DLRM)"
              value={blueprint.coarse_ranker.k_out}
              min={20}
              max={500}
              step={20}
              unit="items"
              onChange={(v) => onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, k_out: v } })}
            />
            <RemoveButton onClick={() => onRemoveNode('coarse_ranker')} />
          </>
        )}

        {kind === 'second_stage_reranker' && (
          <>
            <Field label="Execution Device">
              <div className="grid grid-cols-2 gap-1.5">
                {(['gpu', 'cpu'] as const).map((dev) => (
                  <button
                    key={dev}
                    type="button"
                    onClick={() => {
                      const ng: NodeGroup = dev === 'gpu' ? 'gpu_pool' : 'cpu_pool';
                      onChangeBlueprint({
                        second_stage_reranker: { ...blueprint.second_stage_reranker, device: dev, node_group: ng },
                      });
                      onChangeNodeGroup('second_stage_reranker', ng);
                    }}
                    className={`py-1 rounded-md border text-[11px] font-mono uppercase ${
                      blueprint.second_stage_reranker.device === dev
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#E2E6EC] text-[#475569]'
                    }`}
                  >
                    {dev}
                  </button>
                ))}
              </div>
            </Field>
            {blueprint.second_stage_reranker.device === 'gpu' ? (
              <NumberStepper
                label="Reranker GPUs"
                value={blueprint.second_stage_reranker.gpu_replicas}
                min={1}
                max={8}
                unit="GPUs"
                onChange={(v) =>
                  onChangeBlueprint({
                    second_stage_reranker: { ...blueprint.second_stage_reranker, gpu_replicas: v },
                  })
                }
              />
            ) : (
              <NumberStepper
                label="CPU Cores"
                value={blueprint.second_stage_reranker.cpu_cores}
                min={2}
                max={64}
                step={2}
                unit="cores"
                onChange={(v) =>
                  onChangeBlueprint({
                    second_stage_reranker: { ...blueprint.second_stage_reranker, cpu_cores: v },
                  })
                }
              />
            )}
            <NumberStepper
              label="Top-K Rerank Count"
              value={blueprint.second_stage_reranker.k_in}
              min={10}
              max={200}
              step={10}
              unit="items"
              onChange={(v) =>
                onChangeBlueprint({ second_stage_reranker: { ...blueprint.second_stage_reranker, k_in: v } })
              }
            />
            <RemoveButton onClick={() => onRemoveNode('second_stage_reranker')} />
          </>
        )}

        {kind === 'custom_stage' && customStage && (
          <>
            <Field label="Stage Name">
              <input
                type="text"
                value={customStage.label}
                onChange={(e) => updateCustom({ label: e.target.value })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-xs"
              />
            </Field>
            <NumberStepper
              label="Latency p50"
              value={customStage.p50_ms}
              min={1}
              max={200}
              step={1}
              unit="ms"
              onChange={(v) => updateCustom({ p50_ms: v, p99_ms: Math.max(v * 1.2, customStage.p99_ms) })}
            />
            <NumberStepper
              label="Latency p99"
              value={Math.round(customStage.p99_ms)}
              min={1}
              max={500}
              step={2}
              unit="ms"
              onChange={(v) => updateCustom({ p99_ms: Math.max(customStage.p50_ms, v) })}
            />
            <NumberStepper
              label="CPU Cores"
              value={customStage.cpu_cores}
              min={1}
              max={32}
              unit="cores"
              onChange={(v) => updateCustom({ cpu_cores: v })}
            />
            <NumberStepper
              label="RAM Quota"
              value={Math.round(customStage.ram_gb)}
              min={1}
              max={128}
              unit="GB"
              onChange={(v) => updateCustom({ ram_gb: v })}
            />
            <NodeGroupSelect
              value={customStage.node_group}
              onChange={(g) => {
                updateCustom({ node_group: g });
                onChangeNodeGroup(selectedNodeId, g);
              }}
            />
            <RemoveButton onClick={() => onRemoveNode(selectedNodeId)} />
          </>
        )}

        {/* A/B Baseline Selector */}
        {compareMode && (
          <div className="pt-3 border-t border-[#E2E6EC] space-y-2">
            <div className="flex items-center gap-1.5 text-[#1D4ED8] font-semibold text-[11px]">
              <GitCompare className="w-3.5 h-3.5" />
              <span>A/B Baseline</span>
            </div>
            <p className="text-[10px] text-[#64748B] font-mono truncate">{baselineBlueprint.name}</p>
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
                  className="px-2 py-1 rounded-md bg-[#F7F8FA] hover:bg-[#EFF6FF] border border-[#E2E6EC] text-[10px] text-[#334155] hover:text-[#1D4ED8] font-medium"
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

const NodeGroupSelect: React.FC<{ value: NodeGroup; onChange: (g: NodeGroup) => void }> = ({
  value,
  onChange,
}) => (
  <Field label="Physical Placement (Node Group)">
    <select
      value={value}
      onChange={(e) => onChange(e.target.value as NodeGroup)}
      className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-xs"
    >
      <option value="cpu_pool">Pure-CPU Node Pool (Cross-Node NIC to GPU)</option>
      <option value="gpu_pool">Colocated on GPU Node Host</option>
    </select>
  </Field>
);

const RemoveButton: React.FC<{ onClick: () => void }> = ({ onClick }) => (
  <button
    type="button"
    onClick={onClick}
    className="w-full mt-2 flex items-center justify-center gap-1.5 py-1.5 rounded-md border border-[#FECACA] bg-[#FEF2F2] hover:bg-[#FEE2E2] text-[#B91C1C] text-[11px] font-medium"
  >
    <Trash2 className="w-3.5 h-3.5" />
    Remove Stage from DAG
  </button>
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
