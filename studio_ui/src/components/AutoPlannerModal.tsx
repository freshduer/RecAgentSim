import React, { useState } from 'react';
import { ArrowRight, Check, Loader2, X } from 'lucide-react';
import { runAutoPlan, runRightSize } from '../api';
import { NumericBox, OptionalNumericBox } from './NumericInput';
import type {
  AutoPlanCandidate,
  AutoPlanResponse,
  BlueprintConfig,
  DAGEdgeConfig,
  DAGNodeConfig,
  LLMModelId,
  RightSizeResponse,
  WorkloadConfig,
} from '../types';

interface AutoPlannerModalProps {
  open: boolean;
  onClose: () => void;
  currentBlueprint: BlueprintConfig;
  currentDagNodes: DAGNodeConfig[];
  currentDagEdges: DAGEdgeConfig[];
  currentWorkload: WorkloadConfig;
  isPureRecSys: boolean;
  onApplyBlueprint: (bp: BlueprintConfig, targetLcQps: number, targetFeedQps: number, targetSlaMs?: number) => void;
}

export const AutoPlannerModal: React.FC<AutoPlannerModalProps> = ({
  open,
  onClose,
  currentBlueprint,
  currentDagNodes,
  currentDagEdges,
  currentWorkload,
  isPureRecSys,
  onApplyBlueprint,
}) => {
  const [tab, setTab] = useState<'right_size' | 'grid_planner'>('right_size');

  // ── Tab 1: Right-Size Current DAG State ──
  const [rsTargetLc, setRsTargetLc] = useState<number>(
    isPureRecSys ? Math.max(100, currentWorkload.lc_qps || 200) : Math.max(12, currentWorkload.lc_qps * 1.5),
  );
  const [rsTargetFeed, setRsTargetFeed] = useState<number>(isPureRecSys ? 0 : currentWorkload.feed_qps);
  const [rsSlaMs, setRsSlaMs] = useState<number>(
    isPureRecSys ? Math.min(200, currentWorkload.sla_lc_e2e_p99_ms) : currentWorkload.sla_lc_e2e_p99_ms,
  );
  const [rsMaxGpuNodes, setRsMaxGpuNodes] = useState<number>(12);
  const [rsMaxCpuNodes, setRsMaxCpuNodes] = useState<number>(12);
  const [rsMaxHourly, setRsMaxHourly] = useState<number | null>(null);
  const [rsLoading, setRsLoading] = useState<boolean>(false);
  const [rsError, setRsError] = useState<string | null>(null);
  const [rsResult, setRsResult] = useState<RightSizeResponse | null>(null);

  // ── Tab 2: 4D Grid Auto-Planner State ──
  const [mode, setMode] = useState<'agentic' | 'pure_recsys'>(isPureRecSys ? 'pure_recsys' : 'agentic');
  const [budget, setBudget] = useState<number>(
    Math.max(
      4,
      currentBlueprint.num_llm_replicas +
        (currentBlueprint.dlrm_v2.dp_replicas ?? currentBlueprint.num_dlrm_replicas) * currentBlueprint.dlrm_v2.mp_shards +
        (currentBlueprint.gr_enabled ? currentBlueprint.num_gr_replicas : 0),
    ),
  );
  const [maxCpuNodes, setMaxCpuNodes] = useState<number>(Math.max(2, currentBlueprint.hardware.num_cpu_nodes));
  const [embTableGb, setEmbTableGb] = useState<number>(Math.round(currentBlueprint.dlrm_v2.emb_table_gb));
  const [lcQps, setLcQps] = useState<number>(
    isPureRecSys ? Math.max(40, currentWorkload.lc_qps || currentWorkload.feed_qps) : Math.max(4, currentWorkload.lc_qps),
  );
  const [feedQps, setFeedQps] = useState<number>(isPureRecSys ? 0 : currentWorkload.feed_qps);
  const [model, setModel] = useState<LLMModelId>(currentBlueprint.llm_model);
  const [objective, setObjective] = useState<
    'goodput_per_dollar' | 'min_cost' | 'min_p99' | 'utility_weighted_goodput'
  >('goodput_per_dollar');
  const [allowEE, setAllowEE] = useState<boolean>(true);
  const [allowHybridCache, setAllowHybridCache] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AutoPlanResponse | null>(null);

  if (!open) return null;

  const handleRightSize = async () => {
    setRsLoading(true);
    setRsError(null);
    try {
      const bpWithDag: BlueprintConfig = {
        ...currentBlueprint,
        dag_nodes: currentDagNodes,
        dag_edges: currentDagEdges,
      };
      const res = await runRightSize({
        blueprint: bpWithDag,
        workload: currentWorkload,
        target_lc_qps: rsTargetLc,
        target_feed_qps: isPureRecSys ? 0 : rsTargetFeed,
        sla_lc_e2e_p99_ms: rsSlaMs,
        sla_lc_ttft_p99_ms: currentWorkload.sla_lc_ttft_p99_ms,
        sla_feed_e2e_p99_ms: isPureRecSys ? rsSlaMs : currentWorkload.sla_feed_e2e_p99_ms,
        max_gpu_nodes: rsMaxGpuNodes,
        max_cpu_nodes: rsMaxCpuNodes,
        max_hourly_usd: rsMaxHourly,
      });
      setRsResult(res);
    } catch (e) {
      setRsError(e instanceof Error ? e.message : String(e));
    } finally {
      setRsLoading(false);
    }
  };

  const handleGridSearch = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await runAutoPlan({
        mode,
        total_gpu_budget: budget,
        max_cpu_nodes: maxCpuNodes,
        target_lc_qps: lcQps,
        target_feed_qps: mode === 'pure_recsys' ? 0 : feedQps,
        llm_model: model,
        emb_table_gb: embTableGb,
        gpu_hbm_gb: currentBlueprint.hardware.gpu_hbm_gb,
        gpu_node_host_dram_gb: currentBlueprint.hardware.gpu_node_host_dram_gb,
        gpus_per_node: currentBlueprint.hardware.gpus_per_node,
        intra_node_interconnect: currentBlueprint.hardware.intra_node_interconnect,
        nic_gbps: currentBlueprint.hardware.gpu_node_nic_gbps,
        sla_lc_e2e_p99_ms: mode === 'pure_recsys' ? Math.min(200, currentWorkload.sla_lc_e2e_p99_ms) : currentWorkload.sla_lc_e2e_p99_ms,
        sla_lc_ttft_p99_ms: currentWorkload.sla_lc_ttft_p99_ms,
        sla_feed_e2e_p99_ms: currentWorkload.sla_feed_e2e_p99_ms,
        optimize_for: objective,
        allow_early_exit: allowEE,
        allow_hybrid_cache: allowHybridCache,
        duration_seconds: 14.0,
        quality_profile: currentBlueprint.quality_profile ?? null,
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-[#0F172A]/40 flex items-center justify-center p-4">
      <div className="w-full max-w-5xl rounded-lg bg-white border border-[#E2E6EC] shadow-lg overflow-hidden flex flex-col max-h-[90vh]">
        {/* Header with Mode Tabs */}
        <div className="px-4 py-3 border-b border-[#E2E6EC] flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <div>
              <h2 className="text-[15px] font-semibold text-[#111827]">
                Capacity &amp; Resource Sizing Workbench
              </h2>
              <p className="text-[13px] text-[#64748B]">
                Bottleneck-driven Resource BOM for your current custom DAG, or template-based 4D Grid Auto-Planner.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex items-center bg-[#F7F8FA] border border-[#E2E6EC] rounded-md p-0.5 text-[13px]">
              <button
                type="button"
                onClick={() => setTab('right_size')}
                className={`px-2.5 py-1 rounded font-medium ${
                  tab === 'right_size' ? 'bg-[#18181B] text-white' : 'text-[#475569] hover:text-[#111827]'
                }`}
              >
                Right-Size Current DAG
              </button>
              <button
                type="button"
                onClick={() => setTab('grid_planner')}
                className={`px-2.5 py-1 rounded font-medium ${
                  tab === 'grid_planner' ? 'bg-[#18181B] text-white' : 'text-[#475569] hover:text-[#111827]'
                }`}
              >
                4D Grid Auto-Planner
              </button>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="p-1 rounded-md text-[#64748B] hover:text-[#111827] hover:bg-[#F7F8FA]"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* TAB 1: Bottleneck-Driven Right-Size for Current Custom DAG */}
        {tab === 'right_size' && (
          <>
            <div className="p-4 border-b border-[#E2E6EC] bg-[#F7F8FA] grid grid-cols-2 md:grid-cols-7 gap-2.5 text-[13px]">
              <div>
                <label className="block text-[12px] font-medium text-[#64748B] mb-1">
                  {isPureRecSys ? 'Target RecSys QPS' : 'Target LC QPS'}
                </label>
                <NumericBox
                  value={rsTargetLc}
                  min={1}
                  max={3000}
                  step={isPureRecSys ? 20 : 2}
                  unit="QPS"
                  className="w-full"
                  onChange={setRsTargetLc}
                />
              </div>
              {!isPureRecSys && (
                <div>
                  <label className="block text-[12px] font-medium text-[#64748B] mb-1">Target Feed QPS</label>
                  <NumericBox
                    value={rsTargetFeed}
                    min={0}
                    max={3000}
                    step={20}
                    integer
                    unit="QPS"
                    className="w-full"
                    onChange={setRsTargetFeed}
                  />
                </div>
              )}
              <div>
                <label className="block text-[12px] font-medium text-[#64748B] mb-1">p99 SLA Redline</label>
                <NumericBox
                  value={rsSlaMs}
                  min={10}
                  max={30000}
                  step={isPureRecSys ? 10 : 500}
                  integer
                  unit="ms"
                  className="w-full"
                  onChange={setRsSlaMs}
                />
              </div>
              <div>
                <label className="block text-[12px] font-medium text-[#64748B] mb-1">Max GPU Nodes</label>
                <NumericBox
                  value={rsMaxGpuNodes}
                  min={1}
                  max={64}
                  integer
                  className="w-full"
                  onChange={setRsMaxGpuNodes}
                />
              </div>
              <div>
                <label className="block text-[12px] font-medium text-[#64748B] mb-1">Max CPU Nodes</label>
                <NumericBox
                  value={rsMaxCpuNodes}
                  min={0}
                  max={64}
                  integer
                  className="w-full"
                  onChange={setRsMaxCpuNodes}
                />
              </div>
              <div>
                <label className="block text-[12px] font-medium text-[#64748B] mb-1">Budget Cap</label>
                <OptionalNumericBox
                  value={rsMaxHourly}
                  min={1}
                  max={50000}
                  placeholder="Optional"
                  unit="$/h"
                  className="w-full"
                  onChange={setRsMaxHourly}
                />
              </div>
              <div className="flex items-end col-span-2 md:col-span-1">
                <button
                  type="button"
                  onClick={handleRightSize}
                  disabled={rsLoading}
                  className="w-full py-1.5 rounded-md bg-[#18181B] hover:bg-[#27272A] disabled:bg-[#52525B] text-white font-medium flex items-center justify-center gap-1.5"
                >
                  {rsLoading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  {rsLoading ? 'Sizing...' : 'Calculate BOM'}
                </button>
              </div>
            </div>

            <div className="p-4 overflow-y-auto flex-1 bg-white space-y-3">
              {rsError && (
                <div className="p-3 rounded-md bg-[#FEF2F2] border border-[#FECACA] text-[13px] text-[#991B1B]">
                  {rsError}
                </div>
              )}

              {!rsResult && !rsLoading && !rsError && (
                <div className="text-center py-10 text-[#64748B] text-[13px] space-y-1">
                  <div>
                    Enter your target QPS and p99 SLA above, then click{' '}
                    <span className="text-[#111827] font-semibold">Calculate BOM</span>.
                  </div>
                  <div className="text-[13px]">
                    Iteratively simulates your <b className="text-[#111827]">exact current DAG</b> ({currentDagNodes.length} nodes), identifies the #1 bottleneck, scales replicas/shards/nodes per <span className="font-mono">gpus_per_node</span>, and generates a Resource BOM Diff.
                  </div>
                </div>
              )}

              {rsResult && (
                <>
                  {/* Summary Header & Apply CTA */}
                  <div className="p-3 rounded-md border border-[#E2E6EC] bg-[#F7F8FA] flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-4 text-[13px] font-mono tabular-nums">
                      <span
                        className={`px-2 py-0.5 rounded font-semibold text-[13px] ${
                          rsResult.converged
                            ? 'bg-[#DCFCE7] text-[#166534]'
                            : 'bg-[#FEF3C7] text-[#92400E]'
                        }`}
                      >
                        {rsResult.converged ? 'SLA ACHIEVED' : 'PARTIAL (CAP REACHED)'}
                      </span>
                      <span>
                        p99: <span className="text-[#64748B]">{rsResult.before_metrics.p99_ms.toFixed(1)}ms</span>{' '}
                        <ArrowRight className="inline w-3 h-3 text-[#64748B]" />{' '}
                        <b className="text-[#15803D]">{rsResult.after_metrics.p99_ms.toFixed(1)}ms</b>
                      </span>
                      <span>
                        Goodput: <span className="text-[#64748B]">{rsResult.before_metrics.goodput_qps.toFixed(1)}</span>{' '}
                        <ArrowRight className="inline w-3 h-3 text-[#64748B]" />{' '}
                        <b className="text-[#111827]">{rsResult.after_metrics.goodput_qps.toFixed(1)} QPS</b>
                      </span>
                      <span>
                        TCO: <span className="text-[#64748B]">${rsResult.before_metrics.hourly_cost_usd.toFixed(2)}</span>{' '}
                        <ArrowRight className="inline w-3 h-3 text-[#64748B]" />{' '}
                        <b className="text-[#111827]">${rsResult.after_metrics.hourly_cost_usd.toFixed(2)}/hr</b>
                      </span>
                      <span className="text-[12px] text-[#64748B]">({(rsResult.elapsed_ms / 1000).toFixed(1)}s)</span>
                    </div>

                    <button
                      type="button"
                      onClick={() => {
                        onApplyBlueprint(
                          rsResult.recommended_blueprint,
                          rsResult.target_lc_qps,
                          rsResult.target_feed_qps,
                          rsResult.sla_target_ms,
                        );
                        onClose();
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#1D4ED8] hover:bg-[#1E40AF] text-white font-medium text-[13px]"
                    >
                      <Check className="w-3.5 h-3.5" />
                      Apply BOM to Canvas
                    </button>
                  </div>

                  {/* Node-Level BOM Diff */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    <div className="rounded-md border border-[#E2E6EC] overflow-hidden">
                      <div className="px-3 py-1.5 bg-[#F7F8FA] border-b border-[#E2E6EC] text-[13px] font-semibold text-[#111827]">
                        Physical Node Fleet Changes (BOM)
                      </div>
                      <table className="w-full text-left text-[13px] font-mono tabular-nums">
                        <thead className="bg-white text-[12px] text-[#64748B] border-b border-[#E2E6EC]">
                          <tr>
                            <th className="px-2.5 py-1 font-sans">Resource</th>
                            <th className="px-2 py-1">Before → After</th>
                            <th className="px-2 py-1">Delta</th>
                            <th className="px-2.5 py-1 font-sans">Details</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#E2E6EC]">
                          {rsResult.node_diffs.map((nd, idx) => (
                            <tr key={idx}>
                              <td className="px-2.5 py-1.5 font-sans font-medium text-[#111827]">{nd.resource}</td>
                              <td className="px-2 py-1.5">{nd.before} → <b>{nd.after}</b></td>
                              <td className={`px-2 py-1.5 font-semibold ${nd.delta > 0 ? 'text-[#1D4ED8]' : 'text-[#64748B]'}`}>
                                {nd.delta > 0 ? `+${nd.delta}` : nd.delta === 0 ? '—' : nd.delta}
                              </td>
                              <td className="px-2.5 py-1.5 font-sans text-[12px] text-[#475569]">{nd.note}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {/* Component-Level BOM Diff */}
                    <div className="rounded-md border border-[#E2E6EC] overflow-hidden">
                      <div className="px-3 py-1.5 bg-[#F7F8FA] border-b border-[#E2E6EC] text-[13px] font-semibold text-[#111827]">
                        Component Scaling Diff ({rsResult.component_diffs.length} modified)
                      </div>
                      {rsResult.component_diffs.length === 0 ? (
                        <div className="p-3 text-[13px] text-[#64748B]">
                          Current configuration already meets target QPS &amp; SLA with zero component changes!
                        </div>
                      ) : (
                        <div className="divide-y divide-[#E2E6EC] text-[13px]">
                          {rsResult.component_diffs.map((cd) => (
                            <div key={cd.component_id} className="px-3 py-1.5">
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-medium text-[#111827]">{cd.label}</span>
                                <span className="font-mono text-[12px] text-[#1D4ED8]">
                                  {cd.gpu_delta !== 0 ? `${cd.gpu_delta > 0 ? '+' : ''}${cd.gpu_delta} GPU ` : ''}
                                  {cd.cpu_delta !== 0 ? `${cd.cpu_delta > 0 ? '+' : ''}${cd.cpu_delta}c CPU ` : ''}
                                  {cd.ram_gb_delta !== 0 ? `${cd.ram_gb_delta > 0 ? '+' : ''}${cd.ram_gb_delta}G RAM` : ''}
                                </span>
                              </div>
                              <div className="text-[12px] font-mono text-[#475569] mt-0.5">
                                {cd.changes.join(' · ')}
                                {cd.placed_on.length > 0 ? ` @ [${cd.placed_on.join(', ')}]` : ''}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Step-by-Step Sizing Audit Trail */}
                  {rsResult.step_log.length > 0 && (
                    <div className="rounded-md border border-[#E2E6EC] overflow-hidden">
                      <div className="px-3 py-1.5 bg-[#F7F8FA] border-b border-[#E2E6EC] text-[13px] font-semibold text-[#111827]">
                        Bottleneck-Driven Sizing Steps ({rsResult.step_log.length} iterations)
                      </div>
                      <div className="divide-y divide-[#E2E6EC] text-[13px] font-mono">
                        {rsResult.step_log.map((st) => (
                          <div key={st.step} className="px-3 py-1.5 flex flex-wrap items-center justify-between gap-2">
                            <span className="text-[#111827]">
                              <b className="text-[#64748B]">#{st.step}</b>{' '}
                              <span className="text-[#B45309]">{st.bottleneck}</span> →{' '}
                              <span className="font-sans text-[#111827]">{st.action}</span>
                            </span>
                            {st.resulting_p99_ms !== undefined && (
                              <span className="text-[12px] text-[#475569]">
                                p99={st.resulting_p99_ms}ms · ${st.resulting_hourly_usd}/hr{' '}
                                <b className={st.meets_sla ? 'text-[#15803D]' : 'text-[#B91C1C]'}>
                                  {st.meets_sla ? 'PASS' : 'ITER'}
                                </b>
                              </span>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          </>
        )}

        {/* TAB 2: 4D Grid Auto-Planner */}
        {tab === 'grid_planner' && (
          <>
            <div className="p-4 border-b border-[#E2E6EC] bg-[#F7F8FA] space-y-3 text-[13px]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1 bg-white border border-[#E2E6EC] rounded-md p-0.5">
                  <button
                    type="button"
                    onClick={() => setMode('agentic')}
                    className={`px-2.5 py-1 rounded text-[13px] font-medium ${
                      mode === 'agentic' ? 'bg-[#18181B] text-white' : 'text-[#475569] hover:text-[#111827]'
                    }`}
                  >
                    Agentic (LLM + RecSys)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setMode('pure_recsys');
                      setLcQps((q) => Math.max(60, q));
                      setFeedQps(0);
                    }}
                    className={`px-2.5 py-1 rounded text-[13px] font-medium ${
                      mode === 'pure_recsys' ? 'bg-[#18181B] text-white' : 'text-[#475569] hover:text-[#111827]'
                    }`}
                  >
                    Pure RecSys (0-LLM)
                  </button>
                </div>

                <div className="flex items-center gap-4 text-[13px] text-[#334155]">
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={allowHybridCache}
                      onChange={(e) => setAllowHybridCache(e.target.checked)}
                      className="accent-[#18181B]"
                    />
                    Allow Hybrid HBM Cache
                  </label>
                  {mode === 'agentic' && (
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={allowEE}
                        onChange={(e) => setAllowEE(e.target.checked)}
                        className="accent-[#18181B]"
                      />
                      Allow Turn-2 EE
                    </label>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 md:grid-cols-7 gap-2.5">
                <div>
                  <label className="block text-[12px] font-medium text-[#64748B] mb-1">Max GPUs</label>
                  <NumericBox
                    value={budget}
                    min={1}
                    max={64}
                    integer
                    className="w-full"
                    onChange={setBudget}
                  />
                </div>
                <div>
                  <label className="block text-[12px] font-medium text-[#64748B] mb-1">Max CPU Nodes</label>
                  <NumericBox
                    value={maxCpuNodes}
                    min={1}
                    max={32}
                    integer
                    className="w-full"
                    onChange={setMaxCpuNodes}
                  />
                </div>
                <div>
                  <label className="block text-[12px] font-medium text-[#64748B] mb-1">Emb Table</label>
                  <NumericBox
                    value={embTableGb}
                    min={1}
                    max={1024}
                    step={16}
                    integer
                    unit="GB"
                    className="w-full"
                    onChange={setEmbTableGb}
                  />
                </div>
                <div>
                  <label className="block text-[12px] font-medium text-[#64748B] mb-1">
                    {mode === 'pure_recsys' ? 'Target RecSys QPS' : 'Target LC QPS'}
                  </label>
                  <NumericBox
                    value={lcQps}
                    min={1}
                    max={3000}
                    step={mode === 'pure_recsys' ? 10 : 1}
                    unit="QPS"
                    className="w-full"
                    onChange={setLcQps}
                  />
                </div>
                {mode === 'agentic' ? (
                  <div>
                    <label className="block text-[12px] font-medium text-[#64748B] mb-1">Small-LLM Model</label>
                    <select
                      value={model}
                      onChange={(e) => setModel(e.target.value as LLMModelId)}
                      className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[#111827]"
                    >
                      <option value="Qwen2.5-3B-Instruct">Qwen2.5-3B</option>
                      <option value="Qwen2.5-7B-Instruct">Qwen2.5-7B</option>
                    </select>
                  </div>
                ) : (
                  <div>
                    <label className="block text-[12px] font-medium text-[#64748B] mb-1">Target p99 SLA</label>
                    <div className="px-2 py-1.5 rounded-md bg-white border border-[#E2E6EC] font-mono text-[#475569]">
                      {Math.min(200, currentWorkload.sla_lc_e2e_p99_ms)} ms
                    </div>
                  </div>
                )}
                <div>
                  <label className="block text-[12px] font-medium text-[#64748B] mb-1">Objective</label>
                  <select
                    value={objective}
                    onChange={(e) => setObjective(e.target.value as typeof objective)}
                    className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[#111827]"
                  >
                    <option value="goodput_per_dollar">Max GP/$</option>
                    <option value="min_cost">Min $/hr (SLA)</option>
                    <option value="min_p99">Min p99 Latency</option>
                    {mode === 'agentic' && <option value="utility_weighted_goodput">Utility GP/$</option>}
                  </select>
                </div>
                <div className="flex items-end">
                  <button
                    type="button"
                    onClick={handleGridSearch}
                    disabled={loading}
                    className="w-full py-1.5 rounded-md bg-[#18181B] hover:bg-[#27272A] disabled:bg-[#52525B] text-white font-medium flex items-center justify-center gap-1.5"
                  >
                    {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                    {loading ? 'Searching...' : 'Search Grid'}
                  </button>
                </div>
              </div>
            </div>

            <div className="p-4 overflow-y-auto flex-1 bg-white">
              {error && (
                <div className="p-3 rounded-md bg-[#FEF2F2] border border-[#FECACA] text-[13px] text-[#991B1B]">
                  {error}
                </div>
              )}

              {!result && !loading && !error && (
                <div className="text-center py-10 text-[#64748B] text-[13px]">
                  Search across standard template topologies (DLRM R×S, Hybrid Cache, ANN S×R, GPU/CPU node counts) and filter out OOM/NIC-saturated configs.
                </div>
              )}

              {result && (
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[13px] text-[#475569]">
                    <span>
                      Evaluated{' '}
                      <b className="font-mono tabular-nums text-[#111827]">{result.evaluated_candidates}</b>{' '}
                      plans · Feasible:{' '}
                      <b className="font-mono tabular-nums text-[#15803D]">{result.feasible_candidates ?? result.evaluated_candidates}</b>
                      {(result.filtered_infeasible ?? 0) > 0 && (
                        <>
                          {' '}
                          (Filtered <b className="font-mono tabular-nums text-[#B91C1C]">{result.filtered_infeasible}</b> OOM/NIC)
                        </>
                      )}{' '}
                      in <b className="font-mono tabular-nums text-[#111827]">{(result.elapsed_ms / 1000).toFixed(2)}s</b>
                    </span>
                    <span className="text-[13px] font-mono text-[#64748B]">
                      Mode: {result.mode ?? mode} · Obj: {result.optimize_for}
                    </span>
                  </div>

                  <div className="overflow-x-auto rounded-md border border-[#E2E6EC]">
                    <table className="w-full text-left text-[13px]">
                      <thead className="bg-[#F7F8FA] text-[12px] uppercase text-[#64748B] font-mono border-b border-[#E2E6EC]">
                        <tr>
                          <th className="px-3 py-2">Topology</th>
                          <th className="px-2 py-2">Nodes / Split</th>
                          <th className="px-2 py-2">DLRM / ANN</th>
                          <th className="px-2 py-2">SLA</th>
                          <th className="px-2 py-2">Goodput</th>
                          <th className="px-2 py-2">E2E p99</th>
                          <th className="px-2 py-2">TCO ($/hr)</th>
                          <th className="px-2 py-2">$/1k Req</th>
                          <th className="px-2 py-2">{result.quality_enabled ? 'Util GP/$' : 'GP/$'}</th>
                          <th className="px-3 py-2 text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E6EC] font-mono tabular-nums text-[13px]">
                        {result.top_candidates.map((cand: AutoPlanCandidate, i: number) => (
                          <tr key={cand.name + i} className={i === 0 ? 'bg-[#EFF6FF]/60' : 'hover:bg-[#F7F8FA]'}>
                            <td className="px-3 py-2 font-sans font-medium text-[#111827] max-w-[210px] truncate">
                              {i === 0 && (
                                <span className="mr-1.5 px-1.5 py-0.5 text-[11px] font-mono rounded bg-[#18181B] text-white">
                                  BEST
                                </span>
                              )}
                              {cand.name}
                            </td>
                            <td className="px-2 py-2 text-[#1D4ED8] font-medium whitespace-nowrap">
                              {cand.nodes ? `${cand.nodes} (${cand.allocation})` : cand.allocation}
                            </td>
                            <td className="px-2 py-2 text-[#334155] text-[12px] whitespace-nowrap">
                              {cand.dlrm_config ?? '—'} · {cand.ann_config ?? '—'}
                            </td>
                            <td className="px-2 py-2">
                              <span className={`text-[12px] font-semibold ${cand.meets_all_sla ? 'text-[#15803D]' : 'text-[#B91C1C]'}`}>
                                {cand.meets_all_sla ? 'PASS' : 'MISS'}
                              </span>
                            </td>
                            <td className="px-2 py-2 text-[#111827]">{cand.lc_goodput_qps.toFixed(1)}</td>
                            <td className="px-2 py-2 text-[#111827]">{cand.lc_e2e_p99_ms.toFixed(0)}ms</td>
                            <td className="px-2 py-2 text-[#334155]">${(cand.hourly_cost_usd ?? 0).toFixed(2)}</td>
                            <td className="px-2 py-2 text-[#334155]">${cand.cost_per_1k_lc_usd.toFixed(3)}</td>
                            <td className="px-2 py-2 text-[#15803D] font-semibold">
                              {(result.quality_enabled ? cand.utility_weighted_goodput : cand.goodput_per_dollar).toFixed(3)}
                            </td>
                            <td className="px-3 py-2 text-right">
                              <button
                                type="button"
                                onClick={() => {
                                  onApplyBlueprint(cand.blueprint, lcQps, mode === 'pure_recsys' ? 0 : feedQps);
                                  onClose();
                                }}
                                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#1D4ED8] hover:bg-[#1E40AF] text-white font-sans font-medium text-[13px]"
                              >
                                <Check className="w-3 h-3" />
                                Apply
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
