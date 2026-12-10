import React from 'react';
import { AlertCircle, AlertTriangle, GitCompare, Trash2, Wrench } from 'lucide-react';
import { NumericSlider, NumericStepper as NumberStepper } from './NumericInput';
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
  NodeQuickFixPatch,
  NodeTelemetryItem,
  PhysicalNodeReport,
  ProtocolType,
  RoutingPolicy,
  TimeoutAction,
} from '../types';

interface RightInspectorProps {
  selectedNodeId: string;
  dagNodes: DAGNodeConfig[];
  blueprint: BlueprintConfig;
  catalog: CatalogResponse | null;
  physicalNodes?: PhysicalNodeReport[];
  selectedTelemetry?: NodeTelemetryItem | null;
  highlightedField?: string | null;
  onApplyQuickFix?: (patch: NodeQuickFixPatch) => void;
  onChangeBlueprint: (patch: Partial<BlueprintConfig>) => void;
  onUpdateNode: (nodeId: string, patch: Partial<DAGNodeConfig>) => void;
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
  physicalNodes,
  selectedTelemetry,
  highlightedField,
  onApplyQuickFix,
  onChangeBlueprint,
  onUpdateNode,
  onChangeNodeGroup,
  onRemoveNode,
  compareMode,
  baselineBlueprint,
  onChangeBaselinePreset,
}) => {
  const nodeObj = dagNodes.find((n) => n.id === selectedNodeId);
  const kind = nodeObj?.kind ?? (selectedNodeId as DAGNodeConfig['kind']);
  const params = (nodeObj?.params ?? {}) as Record<string, unknown>;
  const isDefaultId =
    selectedNodeId === 'dlrm_ranker' ||
    selectedNodeId === 'ann_search' ||
    selectedNodeId === 'gr_onerec' ||
    selectedNodeId === 'small_llm_pool' ||
    selectedNodeId === 'feature_store' ||
    selectedNodeId === 'coarse_ranker' ||
    selectedNodeId === 'second_stage_reranker' ||
    selectedNodeId === 'feed_cache';

  const setParam = (key: string, val: unknown) => {
    if (!nodeObj) return;
    onUpdateNode(nodeObj.id, { params: { ...(nodeObj.params ?? {}), [key]: val } });
  };

  const isGpuKind =
    kind === 'small_llm_pool' ||
    kind === 'dlrm_ranker' ||
    kind === 'gr_onerec' ||
    (kind === 'coarse_ranker' && ((params.device as string | undefined) ?? blueprint.coarse_ranker.device) === 'gpu') ||
    (kind === 'second_stage_reranker' && ((params.device as string | undefined) ?? blueprint.second_stage_reranker.device) === 'gpu');

  // Build available physical hosts for pinning
  const numGpuHosts =
    blueprint.hardware.num_gpu_nodes !== undefined && blueprint.hardware.num_gpu_nodes !== null
      ? blueprint.hardware.num_gpu_nodes
      : Math.max(1, physicalNodes?.filter((p) => p.node_type === 'gpu').length ?? 4);
  const numCpuHosts = blueprint.hardware.num_cpu_nodes;
  const gpuHostList = Array.from({ length: numGpuHosts }, (_, i) => `gpu_node_${i}`);
  const cpuHostList = Array.from({ length: numCpuHosts }, (_, i) => `cpu_node_${i}`);
  const affinityOptions = isGpuKind ? gpuHostList : [...gpuHostList, ...cpuHostList];

  // Resolve per-instance LLM settings (with full 4D quotas)
  const llmModel = ((params.llm_model as LLMModelId | undefined) ?? blueprint.llm_model) as LLMModelId;
  const llmReplicas = Number(params.num_replicas ?? blueprint.num_llm_replicas);
  const llmCpuPerRep = Number(params.cpu_cores_per_replica ?? 2);
  const llmHostDramPerRep = Number(params.host_dram_gb_per_replica ?? 0);
  const llmKvPolicy = ((params.kv_policy as KVPolicy | undefined) ?? blueprint.kv_policy) as KVPolicy;
  const llmOffloadGb = Number(params.dram_offload_gb ?? blueprint.dram_offload_gb);
  const llmMaxSeqs = Number(params.max_num_seqs ?? blueprint.max_num_seqs);
  const selectedModel = catalog?.llm_models.find((m) => m.id === llmModel);
  const estWeightGb = llmModel.includes('7B') ? 15.2 : 6.4;
  const estActGb = llmModel.includes('7B') ? 3.5 : 1.8;
  const dynKvGib = Math.max(0.5, (blueprint.hardware.gpu_hbm_gb - estWeightGb - estActGb) * 0.9);

  // Resolve per-instance DLRM settings (with full 4D quotas)
  const dlrmR = Number(params.dp_replicas ?? blueprint.dlrm_v2.dp_replicas ?? blueprint.num_dlrm_replicas);
  const dlrmS = Number(params.mp_shards ?? blueprint.dlrm_v2.mp_shards);
  const dlrmEmbGb = Number(params.emb_table_gb ?? blueprint.dlrm_v2.emb_table_gb);
  const dlrmPlacement = ((params.emb_placement as DLRMPlacement | undefined) ?? blueprint.dlrm_v2.emb_placement) as DLRMPlacement;
  const dlrmHbmCacheGb = Number(params.hbm_cache_gb ?? blueprint.dlrm_v2.hbm_cache_gb ?? 0);
  const dlrmHbmCacheHit = Number(params.hbm_cache_hit_rate ?? blueprint.dlrm_v2.hbm_cache_hit_rate ?? 0);
  const dlrmEmbDim = Number(params.emb_dim ?? blueprint.dlrm_v2.emb_dim) as 32 | 64 | 128;
  const dlrmFields = Number(params.num_sparse_fields ?? blueprint.dlrm_v2.num_sparse_fields) as 26 | 64 | 128;
  const dlrmMlp = ((params.mlp_size as 'small' | 'med' | 'large' | undefined) ?? blueprint.dlrm_v2.mlp_size);
  const dlrmK = Number(params.k_candidates ?? blueprint.dlrm_v2.k_candidates);
  const dlrmCpu = Number(params.cpu_cores_per_replica ?? blueprint.dlrm_v2.cpu_cores_per_replica);
  const dlrmHostDram = Number(params.host_dram_gb_per_replica ?? blueprint.dlrm_v2.host_dram_gb_per_replica ?? 0);
  const embPerShard = dlrmEmbGb / Math.max(1, dlrmS);
  const usableHbm = Math.max(1, blueprint.hardware.gpu_hbm_gb - 2.5);
  const willHbmOom = dlrmPlacement === 'gpu_hbm' && embPerShard > usableHbm;
  const crossNodeShard = dlrmS > blueprint.hardware.gpus_per_node;

  // Resolve per-instance ANN settings
  const annS = Number(params.index_shards ?? blueprint.ann_v2.index_shards);
  const annR = Number(params.replica_groups ?? blueprint.ann_v2.replica_groups ?? blueprint.num_ann_replicas);
  const annCpu = Number(params.cpu_cores_per_shard ?? blueprint.ann_v2.cpu_cores_per_shard);
  const annRam = Number(params.ram_gb_per_replica_group ?? blueprint.ann_v2.ram_gb_per_replica_group);
  const annCatM = Number(params.catalog_million ?? blueprint.ann_v2.catalog_million);

  // Resolve per-instance GR settings (with full 4D quotas)
  const grReplicas = Number(params.num_replicas ?? blueprint.num_gr_replicas);
  const grCpuPerRep = Number(params.cpu_cores_per_replica ?? 4);
  const grHostDramPerRep = Number(params.host_dram_gb_per_replica ?? 0);
  const grBeam = Number(params.beam_width ?? blueprint.gr_beam_width) as 4 | 8 | 16 | 32;
  const grBeams = catalog?.tools.gr_onerec.beams ?? [];

  // Custom stage
  const customStage = blueprint.custom_stages.find((c) => c.stage_id === selectedNodeId);
  const updateCustom = (patch: Partial<CustomStageConfig>) => {
    onChangeBlueprint({
      custom_stages: blueprint.custom_stages.map((c) =>
        c.stage_id === selectedNodeId ? { ...c, ...patch } : c,
      ),
    });
    if (nodeObj) {
      onUpdateNode(nodeObj.id, {
        label: patch.label ?? nodeObj.label,
        params: { ...(nodeObj.params ?? {}), ...patch },
      });
    }
  };

  const supportsSoftTimeout =
    kind === 'ann_search' ||
    kind === 'dlrm_ranker' ||
    kind === 'gr_onerec' ||
    kind === 'feature_store' ||
    kind === 'coarse_ranker' ||
    kind === 'second_stage_reranker' ||
    kind === 'custom_stage';

  return (
    <aside className="w-[318px] shrink-0 border-l border-[#E2E6EC] bg-white flex flex-col overflow-y-auto">
      <div className="px-3 py-2.5 border-b border-[#E2E6EC] flex items-center justify-between gap-2">
        <div className="min-w-0">
          <h2 className="text-[13px] font-semibold text-[#111827] truncate">
            {nodeObj?.label || selectedNodeId}
          </h2>
          <p className="text-[12px] font-mono text-[#64748B] truncate">
            {selectedNodeId} · {kind}
          </p>
        </div>
        <span className="text-[12px] font-mono tabular-nums px-1.5 py-0.5 rounded bg-[#F7F8FA] border border-[#E2E6EC] text-[#475569] shrink-0">
          {isGpuKind ? 'GPU+Host' : nodeObj?.node_group === 'gpu_pool' ? 'On GPU-Node' : nodeObj?.node_group === 'auto' ? 'Auto Pool' : 'CPU-Pool'}
        </span>
      </div>

      <div className="p-3 space-y-3 flex-1 text-[13px]">
        {/* Top-Pinned Node Diagnostics & 1-Click Quick-Fix Panel */}
        {selectedTelemetry?.issues && selectedTelemetry.issues.length > 0 && (
          <div className="rounded-md border border-[#E2E6EC] bg-[#F7F8FA] overflow-hidden">
            <div className="px-2.5 py-1.5 border-b border-[#E2E6EC] flex items-center justify-between bg-white">
              <span className="text-[12px] font-semibold uppercase tracking-wider text-[#111827] flex items-center gap-1">
                <Wrench className="w-3 h-3 text-[#B91C1C]" />
                Node Diagnostics ({selectedTelemetry.issues.length})
              </span>
              <span className="text-[11px] font-mono text-[#64748B]">1-Click Fix</span>
            </div>
            <div className="divide-y divide-[#E2E6EC]">
              {selectedTelemetry.issues.map((iss, idx) => (
                <div
                  key={`${iss.dimension}-${idx}`}
                  className={`p-2 space-y-1.5 border-l-[3px] ${
                    iss.severity === 'critical'
                      ? 'border-l-[#B91C1C] bg-[#FEF2F2]/70'
                      : 'border-l-[#B45309] bg-[#FFFBEB]/70'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span
                      className={`text-[13px] font-semibold flex items-center gap-1 ${
                        iss.severity === 'critical' ? 'text-[#991B1B]' : 'text-[#92400E]'
                      }`}
                    >
                      {iss.severity === 'critical' ? (
                        <AlertCircle className="w-3 h-3 shrink-0" />
                      ) : (
                        <AlertTriangle className="w-3 h-3 shrink-0" />
                      )}
                      {iss.short_tag}
                    </span>
                    <span className="text-[11px] font-mono text-[#64748B]">{iss.dimension}</span>
                  </div>
                  <p className="text-[12px] text-[#334155] leading-snug">{iss.reason}</p>
                  <p className="text-[12px] text-[#475569] leading-snug">
                    <b className="text-[#111827]">Fix:</b> {iss.fix_suggestion}
                  </p>
                  {iss.quick_fixes.length > 0 && onApplyQuickFix && (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {iss.quick_fixes.map((qf, qIdx) => (
                        <button
                          key={`${qf.label}-${qIdx}`}
                          type="button"
                          onClick={() => onApplyQuickFix(qf.patch)}
                          className="px-2 py-0.5 rounded border border-[#BFDBFE] bg-white hover:bg-[#1D4ED8] hover:text-white hover:border-[#1D4ED8] text-[#1D4ED8] text-[12px] font-mono font-medium transition-colors"
                        >
                          Apply: {qf.label}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {highlightedField && (
          <div className="px-2 py-1 rounded bg-[#EFF6FF] border border-[#BFDBFE] text-[12px] font-mono text-[#1D4ED8]">
            Applied Quick-Fix to <b>{highlightedField}</b> · re-simulating...
          </div>
        )}

        {nodeObj && kind !== 'control_plane' && (
          <Field label="Instance Label">
            <input
              type="text"
              value={nodeObj.label}
              onChange={(e) => onUpdateNode(nodeObj.id, { label: e.target.value })}
              className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px] text-[#111827]"
            />
          </Field>
        )}

        {kind === 'control_plane' && (
          <>
            <Field label="Cluster Scheduling Mode">
              <select
                value={blueprint.cluster_mode}
                onChange={(e) => onChangeBlueprint({ cluster_mode: e.target.value as ClusterMode })}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[13px] text-[#111827]"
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
                      <div className="font-semibold text-[13px]">{p.label}</div>
                      <div className="text-[12px] font-mono tabular-nums text-[#64748B] mt-0.5">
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
                value={llmModel}
                onChange={(e) => {
                  const val = e.target.value as LLMModelId;
                  setParam('llm_model', val);
                  if (isDefaultId) onChangeBlueprint({ llm_model: val });
                }}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[13px] text-[#111827]"
              >
                {(catalog?.llm_models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
              {selectedModel && (
                <div className="mt-1 space-y-1">
                  <div className="grid grid-cols-3 gap-1 text-[12px] font-mono tabular-nums bg-[#F7F8FA] border border-[#E2E6EC] rounded px-2 py-1 text-[#334155]">
                    <div>KV {dynKvGib.toFixed(1)}G</div>
                    <div>PF {selectedModel.prefill_512_ms}ms</div>
                    <div>Dec {selectedModel.decode_bs1_ms}ms</div>
                  </div>
                  <div className="text-[12px] text-[#64748B] leading-snug">
                    Dynamic HBM ({blueprint.hardware.gpu_hbm_gb}G → ~{dynKvGib.toFixed(1)}G KV). Compute kernels calibrated on V100S-32GB.
                  </div>
                </div>
              )}
            </Field>

            <NumberStepper
              label="LLM GPU Replicas (TP=1)"
              value={llmReplicas}
              min={1}
              max={48}
              unit="GPUs"
              onChange={(v) => {
                setParam('num_replicas', v);
                if (isDefaultId) onChangeBlueprint({ num_llm_replicas: v });
              }}
            />

            {/* 4D Host Resource Quotas for GPU Service */}
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] space-y-2">
              <div className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                4D Host Resource Quotas / Replica
              </div>
              <NumberStepper
                label="Host CPU Cores / Rep"
                value={llmCpuPerRep}
                min={1}
                max={32}
                unit="cores"
                onChange={(v) => setParam('cpu_cores_per_replica', v)}
              />
              <NumberStepper
                label="Base Host DRAM / Rep"
                value={Math.round(llmHostDramPerRep)}
                min={0}
                max={128}
                step={4}
                unit="GB"
                onChange={(v) => setParam('host_dram_gb_per_replica', v)}
              />
            </div>

            <Field label="Tool-Wait KV Retention Policy">
              <select
                value={llmKvPolicy}
                onChange={(e) => {
                  const val = e.target.value as KVPolicy;
                  setParam('kv_policy', val);
                  if (isDefaultId) onChangeBlueprint({ kv_policy: val });
                }}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[13px] text-[#111827]"
              >
                {(catalog?.kv_policies ?? []).map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.label}
                  </option>
                ))}
              </select>
            </Field>

            {llmKvPolicy === 'dram_offload' && (
              <NumberStepper
                label="KV Offload Pool / Rep"
                value={Math.round(llmOffloadGb)}
                min={4}
                max={256}
                step={8}
                unit="GB"
                onChange={(v) => {
                  setParam('dram_offload_gb', v);
                  if (isDefaultId) onChangeBlueprint({ dram_offload_gb: v });
                }}
              />
            )}

            {isDefaultId && (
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
                      className={`py-1 rounded-md border text-[13px] font-medium ${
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
            )}

            <NumberStepper
              label="vLLM max_num_seqs"
              value={llmMaxSeqs}
              min={4}
              max={64}
              step={4}
              unit="seqs"
              onChange={(v) => {
                setParam('max_num_seqs', v);
                if (isDefaultId) onChangeBlueprint({ max_num_seqs: v });
              }}
            />

            {isDefaultId && (
              <>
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
          </>
        )}

        {kind === 'dlrm_ranker' && (
          <>
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] text-[12px] font-mono tabular-nums space-y-0.5 text-[#334155]">
              <div className="flex justify-between">
                <span>Instance GPUs (R × S)</span>
                <b className="text-[#111827]">{dlrmR * dlrmS} GPUs</b>
              </div>
              <div className="flex justify-between">
                <span>Emb / Shard</span>
                <b className={willHbmOom ? 'text-[#B91C1C]' : 'text-[#15803D]'}>
                  {embPerShard.toFixed(1)} GB {willHbmOom ? '(> HBM Spill!)' : '(OK)'}
                </b>
              </div>
              {crossNodeShard && (
                <div className="text-[#B45309]">
                  S={dlrmS} &gt; {blueprint.hardware.gpus_per_node} GPUs/node → Cross-Node NIC All-to-All
                </div>
              )}
              {dlrmPlacement !== 'gpu_hbm' && dlrmHbmCacheGb > 0 && (
                <div className="flex justify-between text-[#1D4ED8]">
                  <span>Hybrid HBM Cache</span>
                  <b>{dlrmHbmCacheGb}G ({(dlrmHbmCacheHit * 100).toFixed(0)}% hit)</b>
                </div>
              )}
            </div>

            <NumberStepper
              label="Data-Parallel Replicas (R)"
              value={dlrmR}
              min={1}
              max={16}
              unit="reps"
              onChange={(v) => {
                setParam('dp_replicas', v);
                if (isDefaultId) {
                  onChangeBlueprint({
                    num_dlrm_replicas: v,
                    dlrm_v2: { ...blueprint.dlrm_v2, dp_replicas: v },
                  });
                }
              }}
            />

            <NumberStepper
              label="Model-Parallel Shards (S)"
              value={dlrmS}
              min={1}
              max={16}
              unit="shards"
              onChange={(v) => {
                setParam('mp_shards', v);
                if (isDefaultId) {
                  onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, mp_shards: v } });
                }
              }}
            />

            <Field label="Embedding Placement">
              <select
                value={dlrmPlacement}
                onChange={(e) => {
                  const val = e.target.value as DLRMPlacement;
                  setParam('emb_placement', val);
                  if (isDefaultId) {
                    onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, emb_placement: val } });
                  }
                }}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[13px] text-[#111827]"
              >
                <option value="gpu_hbm">GPU HBM (Fastest, HBM-Bound)</option>
                <option value="host_dram">Host DRAM (PCIe H2D + Opt. HBM Cache)</option>
                <option value="remote_ps">Remote PS (NIC + Opt. HBM Cache)</option>
              </select>
            </Field>

            <NumberStepper
              label="Embedding Table Size"
              value={Math.round(dlrmEmbGb)}
              min={2}
              max={1024}
              step={16}
              unit="GB"
              onChange={(v) => {
                setParam('emb_table_gb', v);
                if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, emb_table_gb: v } });
              }}
            />

            {dlrmPlacement !== 'gpu_hbm' && (
              <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] space-y-2">
                <div className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                  Hybrid HBM Hot-ID Cache (TorchRec)
                </div>
                <NumberStepper
                  label="HBM Cache / GPU"
                  value={Math.round(dlrmHbmCacheGb)}
                  min={0}
                  max={Math.max(0, Math.floor(blueprint.hardware.gpu_hbm_gb - 4))}
                  step={2}
                  unit="GB"
                  onChange={(v) => {
                    setParam('hbm_cache_gb', v);
                    if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, hbm_cache_gb: v } });
                  }}
                />
                <NumericSlider
                  label="Hot-ID Hit Rate"
                  min={0}
                  sliderMax={98}
                  inputMax={99}
                  step={1}
                  integer
                  unit="%"
                  value={Math.round(dlrmHbmCacheHit * 100)}
                  onChange={(pct) => {
                    const v = Number((pct / 100).toFixed(2));
                    setParam('hbm_cache_hit_rate', v);
                    if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, hbm_cache_hit_rate: v } });
                  }}
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-2">
              <Field label="Emb Dim">
                <select
                  value={dlrmEmbDim}
                  onChange={(e) => {
                    const v = Number(e.target.value) as 32 | 64 | 128;
                    setParam('emb_dim', v);
                    if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, emb_dim: v } });
                  }}
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px] font-mono"
                >
                  <option value={32}>32</option>
                  <option value={64}>64</option>
                  <option value={128}>128</option>
                </select>
              </Field>
              <Field label="Sparse Fields">
                <select
                  value={dlrmFields}
                  onChange={(e) => {
                    const v = Number(e.target.value) as 26 | 64 | 128;
                    setParam('num_sparse_fields', v);
                    if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, num_sparse_fields: v } });
                  }}
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px] font-mono"
                >
                  <option value={26}>26</option>
                  <option value={64}>64</option>
                  <option value={128}>128</option>
                </select>
              </Field>
            </div>

            <Field label="DLRM Architecture Preset">
              <div className="grid grid-cols-2 gap-1">
                {[
                  { label: 'DLRM-Base', patch: { interaction_arch: 'dot', emb_dim: 64, num_sparse_fields: 26, mlp_size: 'med', emb_table_gb: 16 } },
                  { label: 'DCN-v2 Cross', patch: { interaction_arch: 'dcn_v2', emb_dim: 64, num_sparse_fields: 64, mlp_size: 'med', emb_table_gb: 48 } },
                  { label: 'DIN-Seq (256G)', patch: { interaction_arch: 'din_attention', emb_dim: 128, num_sparse_fields: 64, mlp_size: 'large', emb_table_gb: 256, emb_placement: 'host_dram', hbm_cache_gb: 16, hbm_cache_hit_rate: 0.9 } },
                  { label: 'Wukong / DHEN', patch: { interaction_arch: 'wukong', emb_dim: 128, num_sparse_fields: 128, mlp_size: 'large', emb_table_gb: 128 } },
                ].map((pr) => (
                  <button
                    key={pr.label}
                    type="button"
                    onClick={() => {
                      if (nodeObj) onUpdateNode(nodeObj.id, { params: { ...(nodeObj.params ?? {}), ...pr.patch } });
                    }}
                    className="px-1.5 py-1 rounded border border-[#E2E6EC] bg-[#F7F8FA] hover:border-[#1D4ED8] text-[12px] font-medium text-[#111827] text-left truncate"
                  >
                    {pr.label}
                  </button>
                ))}
              </div>
            </Field>

            <Field label="Feature Interaction Arch">
              <select
                value={String(params.interaction_arch ?? 'dot')}
                onChange={(e) => setParam('interaction_arch', e.target.value)}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px]"
              >
                <option value="dot">Dot-Product DLRM (1.00× V100S Calibrated)</option>
                <option value="dcn_v2">DCN-v2 Low-Rank CrossNet (1.28× dense)</option>
                <option value="din_attention">DIN / DIEN Target-Attention (1.55× dense)</option>
                <option value="wukong">Meta Wukong / DHEN Stacked FM (1.85× dense)</option>
              </select>
            </Field>

            <Field label="MLP Size">
              <select
                value={dlrmMlp}
                onChange={(e) => {
                  const v = e.target.value as 'small' | 'med' | 'large';
                  setParam('mlp_size', v);
                  if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, mlp_size: v } });
                }}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px]"
              >
                <option value="small">Small</option>
                <option value="med">Medium</option>
                <option value="large">Large</option>
              </select>
            </Field>

            <NumberStepper
              label="Candidates K"
              value={dlrmK}
              min={10}
              max={2000}
              step={50}
              unit="items"
              onChange={(v) => {
                setParam('k_candidates', v);
                if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, k_candidates: v } });
              }}
            />

            {/* 4D Host Resource Quotas for DLRM */}
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] space-y-2">
              <div className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                4D Host Resource Quotas / Replica
              </div>
              <NumberStepper
                label="Host CPU Threads / Rep"
                value={dlrmCpu}
                min={1}
                max={32}
                unit="cores"
                onChange={(v) => {
                  setParam('cpu_cores_per_replica', v);
                  if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, cpu_cores_per_replica: v } });
                }}
              />
              <NumberStepper
                label="Extra Host DRAM / Rep"
                value={Math.round(dlrmHostDram)}
                min={0}
                max={256}
                step={4}
                unit="GB"
                onChange={(v) => {
                  setParam('host_dram_gb_per_replica', v);
                  if (isDefaultId) onChangeBlueprint({ dlrm_v2: { ...blueprint.dlrm_v2, host_dram_gb_per_replica: v } });
                }}
              />
            </div>
          </>
        )}

        {kind === 'ann_search' && (
          <>
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] text-[12px] font-mono tabular-nums space-y-0.5 text-[#334155]">
              <div className="flex justify-between">
                <span>Instance CPU Cores</span>
                <b className="text-[#111827]">{annS * annR * annCpu}c</b>
              </div>
              <div className="flex justify-between">
                <span>Instance RAM</span>
                <b className="text-[#111827]">{(annR * annRam).toFixed(0)} GB</b>
              </div>
            </div>

            <NumberStepper
              label="Index Shards (S)"
              value={annS}
              min={1}
              max={8}
              unit="shards"
              onChange={(v) => {
                setParam('index_shards', v);
                if (isDefaultId) onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, index_shards: v } });
              }}
            />

            <NumberStepper
              label="Replica Groups (R)"
              value={annR}
              min={1}
              max={16}
              unit="groups"
              onChange={(v) => {
                setParam('replica_groups', v);
                if (isDefaultId) {
                  onChangeBlueprint({
                    num_ann_replicas: v,
                    ann_v2: { ...blueprint.ann_v2, replica_groups: v },
                  });
                }
              }}
            />

            <NumberStepper
              label="CPU Cores / Shard"
              value={annCpu}
              min={2}
              max={32}
              step={2}
              unit="cores"
              onChange={(v) => {
                setParam('cpu_cores_per_shard', v);
                if (isDefaultId) onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, cpu_cores_per_shard: v } });
              }}
            />

            <NumberStepper
              label="RAM / Replica Group"
              value={Math.round(annRam)}
              min={2}
              max={256}
              step={4}
              unit="GB"
              onChange={(v) => {
                setParam('ram_gb_per_replica_group', v);
                if (isDefaultId) onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, ram_gb_per_replica_group: v } });
              }}
            />

            <NumberStepper
              label="Catalog Vectors"
              value={Math.round(annCatM)}
              min={1}
              max={50}
              unit="M"
              onChange={(v) => {
                setParam('catalog_million', v);
                if (isDefaultId) onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, catalog_million: v } });
              }}
            />
          </>
        )}

        {kind === 'gr_onerec' && (
          <>
            <NumberStepper
              label="GR-SID GPU Replicas"
              value={grReplicas}
              min={1}
              max={128}
              unit="GPUs"
              onChange={(v) => {
                if (nodeObj) {
                  onUpdateNode(nodeObj.id, {
                    params: { ...(nodeObj.params ?? {}), num_replicas: v, gpu_mix: {} },
                  });
                }
                if (isDefaultId) {
                  onChangeBlueprint({
                    num_gr_replicas: v,
                    gr_enabled: v > 0,
                    routing_policy: v > 0 && blueprint.routing_policy === 'ann_only' ? 'adaptive' : blueprint.routing_policy,
                  });
                }
              }}
            />

            {/* 4D Host Resource Quotas for GR-SID */}
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] space-y-2">
              <div className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                4D Host Resource Quotas / Replica
              </div>
              <NumberStepper
                label="Trie CPU Workers / Rep"
                value={grCpuPerRep}
                min={1}
                max={32}
                unit="cores"
                onChange={(v) => setParam('cpu_cores_per_replica', v)}
              />
              <NumberStepper
                label="Host DRAM / Rep"
                value={Math.round(grHostDramPerRep)}
                min={0}
                max={128}
                step={4}
                unit="GB"
                onChange={(v) => setParam('host_dram_gb_per_replica', v)}
              />
            </div>

            {isDefaultId && (
              <Field label="Recall Routing Policy">
                <select
                  value={blueprint.routing_policy}
                  onChange={(e) => onChangeBlueprint({ routing_policy: e.target.value as RoutingPolicy })}
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[13px]"
                >
                  {(catalog?.routing_policies ?? []).map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.label}
                    </option>
                  ))}
                </select>
              </Field>
            )}

            {/* GR-OneRec / Generative RecSys Model Architecture Controls */}
            <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] space-y-2">
              <div className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                Generative RecSys Architecture
              </div>
              <div className="grid grid-cols-2 gap-1">
                {[
                  {
                    label: 'TIGER-0.5B (Calib)',
                    patch: { gr_arch: 'tiger_decoder_only', model_params_b: 0.5, sid_depth: 4, user_history_len: 256, trie_mode: 'python_trie', max_batch_size: 1, beam_width: 16 },
                  },
                  {
                    label: 'OneRec-MoE (Fast)',
                    patch: { gr_arch: 'onerec_enc_dec', model_params_b: 0.5, sid_depth: 4, user_history_len: 256, trie_mode: 'cpp_trie', max_batch_size: 4, beam_width: 8 },
                  },
                  {
                    label: 'HSTU-0.3B (Ultra)',
                    patch: { gr_arch: 'hstu_sequential', model_params_b: 0.3, sid_depth: 3, user_history_len: 256, trie_mode: 'none', max_batch_size: 8, beam_width: 8 },
                  },
                  {
                    label: 'OneRec-1.5B (Lrg)',
                    patch: { gr_arch: 'onerec_enc_dec', model_params_b: 1.5, sid_depth: 6, user_history_len: 512, trie_mode: 'cpp_trie', max_batch_size: 4, beam_width: 16 },
                  },
                ].map((pr) => (
                  <button
                    key={pr.label}
                    type="button"
                    onClick={() => {
                      if (nodeObj) onUpdateNode(nodeObj.id, { params: { ...(nodeObj.params ?? {}), ...pr.patch } });
                      if (isDefaultId) onChangeBlueprint({ gr_beam_width: pr.patch.beam_width as 4 | 8 | 16 | 32 });
                    }}
                    className="px-1.5 py-1 rounded border border-[#E2E6EC] bg-white hover:border-[#1D4ED8] text-[12px] font-medium text-[#111827] text-left truncate"
                  >
                    {pr.label}
                  </button>
                ))}
              </div>
              <Field label="Architecture Family">
                <select
                  value={String(params.gr_arch ?? 'tiger_decoder_only')}
                  onChange={(e) => setParam('gr_arch', e.target.value)}
                  className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px]"
                >
                  <option value="tiger_decoder_only">TIGER / Decoder-Only SID (1.00× V100S Calib)</option>
                  <option value="onerec_enc_dec">Kuaishou OneRec Enc-Dec MoE (0.72×)</option>
                  <option value="hstu_sequential">Meta HSTU Sequential Transducer (0.58×)</option>
                </select>
              </Field>
              <div className="grid grid-cols-2 gap-1.5">
                <Field label="Model Size">
                  <select
                    value={Number(params.model_params_b ?? 0.5)}
                    onChange={(e) => setParam('model_params_b', Number(e.target.value))}
                    className="w-full bg-white border border-[#D1D5DB] rounded-md px-1.5 py-1 text-[13px] font-mono"
                  >
                    <option value={0.1}>0.1B</option>
                    <option value={0.3}>0.3B</option>
                    <option value={0.5}>0.5B (Calib)</option>
                    <option value={1.0}>1.0B</option>
                    <option value={1.5}>1.5B</option>
                    <option value={3.0}>3.0B</option>
                  </select>
                </Field>
                <Field label="SID Depth">
                  <select
                    value={Number(params.sid_depth ?? 4)}
                    onChange={(e) => setParam('sid_depth', Number(e.target.value))}
                    className="w-full bg-white border border-[#D1D5DB] rounded-md px-1.5 py-1 text-[13px] font-mono"
                  >
                    <option value={2}>2 layers</option>
                    <option value={3}>3 layers</option>
                    <option value={4}>4 layers (Calib)</option>
                    <option value={6}>6 layers</option>
                    <option value={8}>8 layers</option>
                  </select>
                </Field>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <Field label="History Len">
                  <select
                    value={Number(params.user_history_len ?? 256)}
                    onChange={(e) => setParam('user_history_len', Number(e.target.value))}
                    className="w-full bg-white border border-[#D1D5DB] rounded-md px-1.5 py-1 text-[13px] font-mono"
                  >
                    <option value={64}>64</option>
                    <option value={128}>128</option>
                    <option value={256}>256 (Calib)</option>
                    <option value={512}>512</option>
                    <option value={1024}>1024</option>
                  </select>
                </Field>
                <Field label="Trie Constraint">
                  <select
                    value={String(params.trie_mode ?? 'python_trie')}
                    onChange={(e) => setParam('trie_mode', e.target.value)}
                    className="w-full bg-white border border-[#D1D5DB] rounded-md px-1.5 py-1 text-[13px]"
                  >
                    <option value="python_trie">Python Trie</option>
                    <option value="cpp_trie">C++ Trie</option>
                    <option value="none">None</option>
                  </select>
                </Field>
              </div>
              <Field label="Dynamic GPU Batch Size">
                <div className="grid grid-cols-5 gap-1">
                  {[1, 2, 4, 8, 16].map((bs) => {
                    const active = Number(params.max_batch_size ?? 1) === bs;
                    return (
                      <button
                        key={bs}
                        type="button"
                        onClick={() => setParam('max_batch_size', bs)}
                        className={`py-1 rounded border text-[12px] font-mono font-semibold ${
                          active ? 'bg-[#1D4ED8] border-[#1D4ED8] text-white' : 'bg-white border-[#D1D5DB] text-[#334155]'
                        }`}
                      >
                        B={bs}
                      </button>
                    );
                  })}
                </div>
              </Field>
            </div>

            <Field label="SID Beam Width">
              <div className="grid grid-cols-2 gap-1.5">
                {grBeams.map((b) => (
                  <button
                    key={b.beam_width}
                    type="button"
                    onClick={() => {
                      setParam('beam_width', b.beam_width);
                      if (isDefaultId) onChangeBlueprint({ gr_beam_width: b.beam_width });
                    }}
                    className={`p-1.5 rounded-md border text-left ${
                      grBeam === b.beam_width
                        ? 'bg-[#F7F8FA] border-[#1D4ED8]'
                        : 'bg-white border-[#E2E6EC]'
                    }`}
                  >
                    <div className="font-mono tabular-nums font-semibold text-[13px] text-[#111827]">
                      Beam = {b.beam_width}
                    </div>
                    <div className="text-[12px] font-mono tabular-nums text-[#64748B]">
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
            <NumericSlider
              label="Initial Warm Cache"
              min={0}
              sliderMax={95}
              inputMax={100}
              step={5}
              integer
              unit="%"
              value={Math.round(blueprint.warm_cache_fraction * 100)}
              onChange={(pct) => onChangeBlueprint({ warm_cache_fraction: Number((pct / 100).toFixed(2)) })}
            />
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
              value={Number(params.cpu_cores ?? blueprint.feature_store.cpu_cores)}
              min={2}
              max={64}
              step={2}
              unit="cores"
              onChange={(v) => {
                setParam('cpu_cores', v);
                if (isDefaultId) onChangeBlueprint({ feature_store: { ...blueprint.feature_store, cpu_cores: v } });
              }}
            />
            <NumberStepper
              label="Host RAM Footprint"
              value={Math.round(Number(params.ram_gb ?? blueprint.feature_store.ram_gb))}
              min={4}
              max={512}
              step={8}
              unit="GB"
              onChange={(v) => {
                setParam('ram_gb', v);
                if (isDefaultId) onChangeBlueprint({ feature_store: { ...blueprint.feature_store, ram_gb: v } });
              }}
            />
            <NumberStepper
              label="Payload / Item"
              value={Number(params.bytes_per_item ?? blueprint.feature_store.bytes_per_item)}
              min={256}
              max={8192}
              step={256}
              unit="B"
              onChange={(v) => {
                setParam('bytes_per_item', v);
                if (isDefaultId) onChangeBlueprint({ feature_store: { ...blueprint.feature_store, bytes_per_item: v } });
              }}
            />
          </>
        )}

        {kind === 'coarse_ranker' && (
          <>
            <Field label="Execution Device">
              <div className="grid grid-cols-2 gap-1.5">
                {(['cpu', 'gpu'] as const).map((dev) => {
                  const curDev = (params.device as 'cpu' | 'gpu' | undefined) ?? blueprint.coarse_ranker.device;
                  return (
                    <button
                      key={dev}
                      type="button"
                      onClick={() => {
                        const ng: NodeGroup = dev === 'gpu' ? 'gpu_pool' : 'cpu_pool';
                        setParam('device', dev);
                        if (isDefaultId) {
                          onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, device: dev, node_group: ng } });
                        }
                        onChangeNodeGroup(selectedNodeId, ng);
                      }}
                      className={`py-1 rounded-md border text-[13px] font-mono uppercase ${
                        curDev === dev
                          ? 'bg-[#18181B] border-[#18181B] text-white'
                          : 'bg-white border-[#E2E6EC] text-[#475569]'
                      }`}
                    >
                      {dev}
                    </button>
                  );
                })}
              </div>
            </Field>
            {((params.device as 'cpu' | 'gpu' | undefined) ?? blueprint.coarse_ranker.device) === 'gpu' ? (
              <NumberStepper
                label="Coarse GPU Replicas"
                value={Number(params.gpu_replicas ?? blueprint.coarse_ranker.gpu_replicas)}
                min={1}
                max={8}
                unit="GPUs"
                onChange={(v) => {
                  setParam('gpu_replicas', v);
                  if (isDefaultId) onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, gpu_replicas: v } });
                }}
              />
            ) : (
              <NumberStepper
                label="CPU Cores"
                value={Number(params.cpu_cores ?? blueprint.coarse_ranker.cpu_cores)}
                min={2}
                max={64}
                step={2}
                unit="cores"
                onChange={(v) => {
                  setParam('cpu_cores', v);
                  if (isDefaultId) onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, cpu_cores: v } });
                }}
              />
            )}
            <NumberStepper
              label="Input Candidates (K_in)"
              value={Number(params.k_in ?? blueprint.coarse_ranker.k_in)}
              min={200}
              max={5000}
              step={200}
              unit="items"
              onChange={(v) => {
                setParam('k_in', v);
                if (isDefaultId) onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, k_in: v } });
              }}
            />
            <NumberStepper
              label="Output Funnel (K_out)"
              value={Number(params.k_out ?? blueprint.coarse_ranker.k_out)}
              min={20}
              max={500}
              step={20}
              unit="items"
              onChange={(v) => {
                setParam('k_out', v);
                if (isDefaultId) onChangeBlueprint({ coarse_ranker: { ...blueprint.coarse_ranker, k_out: v } });
              }}
            />
          </>
        )}

        {kind === 'second_stage_reranker' && (
          <>
            <Field label="Execution Device">
              <div className="grid grid-cols-2 gap-1.5">
                {(['gpu', 'cpu'] as const).map((dev) => {
                  const curDev = (params.device as 'gpu' | 'cpu' | undefined) ?? blueprint.second_stage_reranker.device;
                  return (
                    <button
                      key={dev}
                      type="button"
                      onClick={() => {
                        const ng: NodeGroup = dev === 'gpu' ? 'gpu_pool' : 'cpu_pool';
                        setParam('device', dev);
                        if (isDefaultId) {
                          onChangeBlueprint({
                            second_stage_reranker: { ...blueprint.second_stage_reranker, device: dev, node_group: ng },
                          });
                        }
                        onChangeNodeGroup(selectedNodeId, ng);
                      }}
                      className={`py-1 rounded-md border text-[13px] font-mono uppercase ${
                        curDev === dev
                          ? 'bg-[#18181B] border-[#18181B] text-white'
                          : 'bg-white border-[#E2E6EC] text-[#475569]'
                      }`}
                    >
                      {dev}
                    </button>
                  );
                })}
              </div>
            </Field>
            {((params.device as 'gpu' | 'cpu' | undefined) ?? blueprint.second_stage_reranker.device) === 'gpu' ? (
              <NumberStepper
                label="Reranker GPUs"
                value={Number(params.gpu_replicas ?? blueprint.second_stage_reranker.gpu_replicas)}
                min={1}
                max={8}
                unit="GPUs"
                onChange={(v) => {
                  setParam('gpu_replicas', v);
                  if (isDefaultId) {
                    onChangeBlueprint({ second_stage_reranker: { ...blueprint.second_stage_reranker, gpu_replicas: v } });
                  }
                }}
              />
            ) : (
              <NumberStepper
                label="CPU Cores"
                value={Number(params.cpu_cores ?? blueprint.second_stage_reranker.cpu_cores)}
                min={2}
                max={64}
                step={2}
                unit="cores"
                onChange={(v) => {
                  setParam('cpu_cores', v);
                  if (isDefaultId) {
                    onChangeBlueprint({ second_stage_reranker: { ...blueprint.second_stage_reranker, cpu_cores: v } });
                  }
                }}
              />
            )}
            <NumberStepper
              label="Top-K Rerank Count"
              value={Number(params.k_in ?? blueprint.second_stage_reranker.k_in)}
              min={10}
              max={200}
              step={10}
              unit="items"
              onChange={(v) => {
                setParam('k_in', v);
                if (isDefaultId) {
                  onChangeBlueprint({ second_stage_reranker: { ...blueprint.second_stage_reranker, k_in: v } });
                }
              }}
            />
          </>
        )}

        {kind === 'custom_stage' && customStage && (
          <>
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
          </>
        )}

        {/* v3.3 Universal Branch Traffic Routing (Parallel Fan-Out vs Exclusive Weighted Split e.g. 10/40/50%) */}
        {supportsSoftTimeout && nodeObj && (
          <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                Branch Traffic Routing
              </span>
              <span className="text-[11px] font-mono text-[#1D4ED8]">
                {String(params.branch_mode ?? 'parallel_fanout') === 'exclusive_split' ? 'Split' : 'Fan-Out'} · {Math.round(Number(params.traffic_fraction ?? 1.0) * 100)}%
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1">
              {[
                { id: 'parallel_fanout', label: 'Parallel Fan-Out' },
                { id: 'exclusive_split', label: 'Exclusive Split (%)' },
              ].map((m) => {
                const active = String(params.branch_mode ?? 'parallel_fanout') === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setParam('branch_mode', m.id)}
                    className={`py-1 rounded border text-[12px] font-medium ${
                      active ? 'bg-[#18181B] border-[#18181B] text-white' : 'bg-white border-[#E2E6EC] text-[#475569]'
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>
            <NumericSlider
              label={String(params.branch_mode ?? 'parallel_fanout') === 'exclusive_split' ? 'Split Weight' : 'Traffic Sample %'}
              min={0}
              sliderMax={100}
              inputMax={100}
              step={5}
              integer
              unit="%"
              value={Math.round(Number(params.traffic_fraction ?? 1.0) * 100)}
              onChange={(pct) => setParam('traffic_fraction', Number((pct / 100).toFixed(2)))}
            />
            <div className="text-[9.5px] text-[#64748B] leading-snug">
              {String(params.branch_mode ?? 'parallel_fanout') === 'exclusive_split'
                ? 'Exclusive Split routes each request to one sibling branch by normalized weight (e.g., GR 10% / DLRM-A 40% / DLRM-B 50%) before merging downstream.'
                : 'Parallel Fan-Out invokes this operator independently per request at the configured sample rate (e.g., Vector Index 100% || GR 10%).'}
            </div>
          </div>
        )}

        {/* v3.2 Heterogeneous GPU Type / Multi-GPU Mix Assignment (for GPU components) */}
        {nodeObj && (kind === 'small_llm_pool' || kind === 'dlrm_ranker' || kind === 'gr_onerec') && (
          <div className="p-2 rounded-md bg-[#F8FAFC] border border-[#E2E6EC] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-semibold uppercase tracking-wider text-[#1E3A8A]">
                GPU Model / Heterogeneous Mix
              </span>
              <span className="text-[11px] font-mono text-[#64748B]">Multi-GPU-Type</span>
            </div>
            <Field label="Preferred Single GPU Type">
              <select
                value={String(params.gpu_type ?? '')}
                onChange={(e) => setParam('gpu_type', e.target.value || undefined)}
                className="w-full bg-white border border-[#D1D5DB] rounded px-2 py-1 text-[13px] font-mono text-[#111827]"
              >
                <option value="">Auto (Fleet Default / Mix Below)</option>
                <option value="V100S-32GB">V100S-32GB (32G · 1.0× ref)</option>
                <option value="RTX4090-24GB">RTX4090-24GB (24G · ~2.5× DLRM)</option>
                <option value="L40S-48GB">L40S-48GB (48G · ~2.4×)</option>
                <option value="A100-80GB">A100-80GB (80G · ~2.3× + NVLink)</option>
              </select>
            </Field>
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[12px] text-[#475569]">
                <span>Single-Model Mixed GPUs (replicas per type)</span>
                {Object.values((params.gpu_mix as Record<string, number> | undefined) ?? {}).some((v) => v > 0) && (
                  <button
                    type="button"
                    onClick={() => setParam('gpu_mix', {})}
                    className="text-[11px] text-[#1D4ED8] hover:underline"
                  >
                    Clear Mix
                  </button>
                )}
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {(['A100-80GB', 'L40S-48GB', 'RTX4090-24GB', 'V100S-32GB'] as const).map((gt) => {
                  const curMix = (params.gpu_mix as Record<string, number> | undefined) ?? {};
                  const val = Number(curMix[gt] ?? 0);
                  return (
                    <div key={gt} className="flex items-center justify-between gap-1 bg-white border border-[#E2E6EC] rounded px-1.5 py-1">
                      <span className="text-[12px] font-mono text-[#334155] truncate">{gt.split('-')[0]}</span>
                      <input
                        type="number"
                        min={0}
                        max={32}
                        value={val}
                        onChange={(e) => {
                          const nv = Math.max(0, Math.min(32, parseInt(e.target.value || '0', 10) || 0));
                          const nextMix: Record<string, number> = { ...curMix };
                          if (nv > 0) nextMix[gt] = nv;
                          else delete nextMix[gt];
                          setParam('gpu_mix', nextMix);
                          const total = Object.values(nextMix).reduce((a, b) => a + b, 0);
                          if (total > 0) {
                            if (kind === 'dlrm_ranker') setParam('dp_replicas', total);
                            else setParam('num_replicas', total);
                          }
                        }}
                        className="w-11 text-right font-mono text-[13px] border border-[#D1D5DB] rounded px-1 py-0.5"
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* v3.1 Unified Physical Node Scheduling (Colocation + Pinning) & Soft Timeout */}
        {nodeObj && (
          <div className="pt-2.5 border-t border-[#E2E6EC] space-y-2.5">
            {!isGpuKind && (
              <NodeGroupSelect
                value={(nodeObj.node_group as NodeGroup) ?? 'cpu_pool'}
                onChange={(g) => {
                  onChangeNodeGroup(nodeObj.id, g);
                  if (kind === 'custom_stage' && customStage) updateCustom({ node_group: g });
                  if (kind === 'feature_store' && isDefaultId) {
                    onChangeBlueprint({ feature_store: { ...blueprint.feature_store, node_group: g } });
                  }
                  if (kind === 'ann_search' && isDefaultId) {
                    onChangeBlueprint({ ann_v2: { ...blueprint.ann_v2, node_group: g } });
                  }
                }}
              />
            )}

            <Field label="Physical Host Affinity (Pinning)">
              <select
                value={nodeObj.physical_node_id ?? ''}
                onChange={(e) => {
                  const val = e.target.value || null;
                  onUpdateNode(nodeObj.id, { physical_node_id: val });
                }}
                className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px] font-mono text-[#111827]"
              >
                <option value="">Auto Bin-Pack (Least Loaded)</option>
                {affinityOptions.map((hostId) => (
                  <option key={hostId} value={hostId}>
                    Pin to {hostId}
                  </option>
                ))}
              </select>
            </Field>

            {supportsSoftTimeout && (
              <div className="p-2 rounded-md bg-[#F7F8FA] border border-[#E2E6EC] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                    Soft Timeout Truncation
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      if (nodeObj.timeout_ms && nodeObj.timeout_ms > 0) {
                        onUpdateNode(nodeObj.id, { timeout_ms: null });
                      } else {
                        onUpdateNode(nodeObj.id, { timeout_ms: 15, on_timeout: 'partial_degrade' });
                      }
                    }}
                    className={`px-1.5 py-0.5 rounded text-[12px] font-mono border ${
                      nodeObj.timeout_ms && nodeObj.timeout_ms > 0
                        ? 'bg-[#18181B] border-[#18181B] text-white'
                        : 'bg-white border-[#D1D5DB] text-[#64748B]'
                    }`}
                  >
                    {nodeObj.timeout_ms && nodeObj.timeout_ms > 0 ? 'ON' : 'OFF'}
                  </button>
                </div>

                {nodeObj.timeout_ms && nodeObj.timeout_ms > 0 && (
                  <>
                    <NumberStepper
                      label="Budget Timeout"
                      value={Math.round(nodeObj.timeout_ms)}
                      min={2}
                      max={500}
                      step={2}
                      unit="ms"
                      onChange={(v) => onUpdateNode(nodeObj.id, { timeout_ms: v })}
                    />
                    <Field label="On Timeout Action">
                      <select
                        value={nodeObj.on_timeout ?? 'partial_degrade'}
                        onChange={(e) => onUpdateNode(nodeObj.id, { on_timeout: e.target.value as TimeoutAction })}
                        className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px]"
                      >
                        <option value="partial_degrade">Partial Degrade (Proceed w/ Partial)</option>
                        <option value="fail">Hard Fail Branch</option>
                      </select>
                    </Field>
                  </>
                )}
              </div>
            )}

            {kind !== 'control_plane' && <RemoveButton onClick={() => onRemoveNode(nodeObj.id)} />}
          </div>
        )}

        {/* A/B Baseline Selector */}
        {compareMode && (
          <div className="pt-3 border-t border-[#E2E6EC] space-y-2">
            <div className="flex items-center gap-1.5 text-[#1D4ED8] font-semibold text-[13px]">
              <GitCompare className="w-3.5 h-3.5" />
              <span>A/B Baseline</span>
            </div>
            <p className="text-[12px] text-[#64748B] font-mono truncate">{baselineBlueprint.name}</p>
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
                  className="px-2 py-1 rounded-md bg-[#F7F8FA] hover:bg-[#EFF6FF] border border-[#E2E6EC] text-[12px] text-[#334155] hover:text-[#1D4ED8] font-medium"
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
    <label className="block text-[13px] font-medium text-[#334155] mb-1">{label}</label>
    {children}
  </div>
);

const NodeGroupSelect: React.FC<{ value: NodeGroup; onChange: (g: NodeGroup) => void }> = ({
  value,
  onChange,
}) => (
  <Field label="Scheduling Target Pool">
    <select
      value={value}
      onChange={(e) => onChange(e.target.value as NodeGroup)}
      className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px]"
    >
      <option value="cpu_pool">CPU Nodes (Fallback to GPU Nodes if 0 CPU)</option>
      <option value="gpu_pool">Colocate on GPU Nodes (Idle CPU/DRAM)</option>
      <option value="auto">Auto (Prefer Idle GPU-Node CPU/DRAM)</option>
    </select>
  </Field>
);

const RemoveButton: React.FC<{ onClick: () => void }> = ({ onClick }) => (
  <button
    type="button"
    onClick={onClick}
    className="w-full mt-1 flex items-center justify-center gap-1.5 py-1.5 rounded-md border border-[#FECACA] bg-[#FEF2F2] hover:bg-[#FEE2E2] text-[#B91C1C] text-[13px] font-medium"
  >
    <Trash2 className="w-3.5 h-3.5" />
    Remove Instance from DAG
  </button>
);

const ToggleRow: React.FC<{ label: string; checked: boolean; onChange: (v: boolean) => void }> = ({
  label,
  checked,
  onChange,
}) => (
  <label className="flex items-center justify-between gap-2 cursor-pointer py-0.5">
    <span className="text-[13px] text-[#334155]">{label}</span>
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
