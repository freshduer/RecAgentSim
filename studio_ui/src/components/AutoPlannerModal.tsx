import React, { useState } from 'react';
import { Check, Loader2, X } from 'lucide-react';
import { runAutoPlan } from '../api';
import type {
  AutoPlanCandidate,
  AutoPlanResponse,
  BlueprintConfig,
  LLMModelId,
  WorkloadConfig,
} from '../types';

interface AutoPlannerModalProps {
  open: boolean;
  onClose: () => void;
  currentBlueprint: BlueprintConfig;
  currentWorkload: WorkloadConfig;
  onApplyBlueprint: (bp: BlueprintConfig, targetLcQps: number, targetFeedQps: number) => void;
}

export const AutoPlannerModal: React.FC<AutoPlannerModalProps> = ({
  open,
  onClose,
  currentBlueprint,
  currentWorkload,
  onApplyBlueprint,
}) => {
  const [budget, setBudget] = useState<number>(
    Math.max(
      8,
      currentBlueprint.num_llm_replicas +
        currentBlueprint.num_dlrm_replicas +
        (currentBlueprint.gr_enabled ? currentBlueprint.num_gr_replicas : 0),
    ),
  );
  const [lcQps, setLcQps] = useState<number>(currentWorkload.lc_qps);
  const [feedQps, setFeedQps] = useState<number>(currentWorkload.feed_qps);
  const [model, setModel] = useState<LLMModelId>(currentBlueprint.llm_model);
  const [objective, setObjective] = useState<'utility_weighted_goodput' | 'goodput_per_dollar' | 'min_p99'>(
    'utility_weighted_goodput',
  );
  const [allowEE, setAllowEE] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AutoPlanResponse | null>(null);

  if (!open) return null;

  const handleSearch = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await runAutoPlan({
        total_gpu_budget: budget,
        target_lc_qps: lcQps,
        target_feed_qps: feedQps,
        llm_model: model,
        sla_lc_e2e_p99_ms: currentWorkload.sla_lc_e2e_p99_ms,
        sla_lc_ttft_p99_ms: currentWorkload.sla_lc_ttft_p99_ms,
        sla_feed_e2e_p99_ms: currentWorkload.sla_feed_e2e_p99_ms,
        optimize_for: objective,
        allow_early_exit: allowEE,
        duration_seconds: 18.0,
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
      <div className="w-full max-w-4xl rounded-lg bg-white border border-[#E2E6EC] shadow-lg overflow-hidden flex flex-col max-h-[88vh]">
        {/* Header */}
        <div className="px-4 py-3 border-b border-[#E2E6EC] flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#111827]">
              Rec-Vidur Auto-Planner (Multi-Core CPU Search)
            </h2>
            <p className="text-[11px] text-[#64748B]">
              Searches N_llm : N_gr : N_dlrm allocation, GR-OneRec beam width, routing, and Turn-2 Early Exit via rec_search.py
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-md text-[#64748B] hover:text-[#111827] hover:bg-[#F7F8FA]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Inputs */}
        <div className="p-4 border-b border-[#E2E6EC] bg-[#F7F8FA] grid grid-cols-2 md:grid-cols-6 gap-3 text-xs">
          <div>
            <label className="block text-[10px] font-medium text-[#64748B] mb-1">GPU Budget</label>
            <input
              type="number"
              min={4}
              max={64}
              value={budget}
              onChange={(e) => setBudget(Math.max(4, Math.min(64, parseInt(e.target.value || '16', 10))))}
              className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 font-mono tabular-nums text-[#111827]"
            />
          </div>
          <div>
            <label className="block text-[10px] font-medium text-[#64748B] mb-1">Target LC QPS</label>
            <input
              type="number"
              min={1}
              max={100}
              step={1}
              value={lcQps}
              onChange={(e) => setLcQps(parseFloat(e.target.value || '16'))}
              className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 font-mono tabular-nums text-[#111827]"
            />
          </div>
          <div>
            <label className="block text-[10px] font-medium text-[#64748B] mb-1">Target Feed QPS</label>
            <input
              type="number"
              min={0}
              max={1000}
              step={10}
              value={feedQps}
              onChange={(e) => setFeedQps(parseFloat(e.target.value || '128'))}
              className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 font-mono tabular-nums text-[#111827]"
            />
          </div>
          <div>
            <label className="block text-[10px] font-medium text-[#64748B] mb-1">Small-LLM Model</label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value as LLMModelId)}
              className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[#111827]"
            >
              <option value="Qwen2.5-3B-Instruct">Qwen2.5-3B</option>
              <option value="Qwen2.5-7B-Instruct">Qwen2.5-7B</option>
            </select>
          </div>
          <div>
            <label className="block text-[10px] font-medium text-[#64748B] mb-1">Objective</label>
            <select
              value={objective}
              onChange={(e) => setObjective(e.target.value as typeof objective)}
              className="w-full bg-white border border-[#D1D5DB] rounded-md px-2 py-1.5 text-[#111827]"
            >
              <option value="utility_weighted_goodput">Utility GP/$</option>
              <option value="goodput_per_dollar">Max GP/$</option>
              <option value="min_p99">Min LC p99</option>
            </select>
          </div>
          <div className="flex flex-col justify-between">
            <label className="flex items-center gap-1.5 text-[11px] text-[#334155] cursor-pointer">
              <input
                type="checkbox"
                checked={allowEE}
                onChange={(e) => setAllowEE(e.target.checked)}
                className="accent-[#18181B]"
              />
              Allow Turn-2 EE
            </label>
            <button
              type="button"
              onClick={handleSearch}
              disabled={loading}
              className="w-full py-1.5 rounded-md bg-[#18181B] hover:bg-[#27272A] disabled:bg-[#52525B] text-white font-medium flex items-center justify-center gap-1.5"
            >
              {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              {loading ? 'Searching...' : 'Find Optimal'}
            </button>
          </div>
        </div>

        {/* Results */}
        <div className="p-4 overflow-y-auto flex-1 bg-white">
          {error && (
            <div className="p-3 rounded-md bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#991B1B]">
              {error}
            </div>
          )}

          {!result && !loading && !error && (
            <div className="text-center py-10 text-[#64748B] text-xs">
              Configure your GPU budget and target dual-mode QPS above, then click{' '}
              <span className="text-[#111827] font-semibold">Find Optimal</span> to evaluate candidate topologies via multi-core DES.
            </div>
          )}

          {result && (
            <div className="space-y-2.5">
              <div className="flex items-center justify-between text-xs text-[#475569]">
                <span>
                  Evaluated{' '}
                  <b className="font-mono tabular-nums text-[#111827]">{result.evaluated_candidates}</b>{' '}
                  topologies in{' '}
                  <b className="font-mono tabular-nums text-[#111827]">
                    {(result.elapsed_ms / 1000).toFixed(2)}s
                  </b>
                </span>
                <span className="text-[11px] font-mono text-[#64748B]">
                  Objective: {result.optimize_for}
                </span>
              </div>

              <div className="overflow-x-auto rounded-md border border-[#E2E6EC]">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#F7F8FA] text-[10px] uppercase text-[#64748B] font-mono border-b border-[#E2E6EC]">
                    <tr>
                      <th className="px-3 py-2">Topology</th>
                      <th className="px-2 py-2">Split (L:G:D)</th>
                      <th className="px-2 py-2">SLA</th>
                      <th className="px-2 py-2">Goodput</th>
                      <th className="px-2 py-2">LC p99</th>
                      <th className="px-2 py-2">Hit@10</th>
                      <th className="px-2 py-2">$/1k LC</th>
                      <th className="px-2 py-2">Util GP/$</th>
                      <th className="px-3 py-2 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E6EC] font-mono tabular-nums text-[11px]">
                    {result.top_candidates.map((cand: AutoPlanCandidate, i: number) => (
                      <tr
                        key={cand.name + i}
                        className={i === 0 ? 'bg-[#EFF6FF]/60' : 'hover:bg-[#F7F8FA]'}
                      >
                        <td className="px-3 py-2 font-sans font-medium text-[#111827]">
                          {i === 0 && (
                            <span className="mr-1.5 px-1.5 py-0.5 text-[9px] font-mono rounded bg-[#18181B] text-white">
                              BEST
                            </span>
                          )}
                          {cand.name}
                        </td>
                        <td className="px-2 py-2 text-[#1D4ED8] font-medium">{cand.allocation}</td>
                        <td className="px-2 py-2">
                          <span
                            className={`text-[10px] font-semibold ${
                              cand.meets_all_sla ? 'text-[#15803D]' : 'text-[#B91C1C]'
                            }`}
                          >
                            {cand.meets_all_sla ? 'PASS' : 'MISS'}
                          </span>
                        </td>
                        <td className="px-2 py-2 text-[#111827]">{cand.lc_goodput_qps.toFixed(2)}</td>
                        <td className="px-2 py-2 text-[#111827]">{cand.lc_e2e_p99_ms.toFixed(0)}ms</td>
                        <td className="px-2 py-2 text-[#111827]">{cand.effective_hit_at_10.toFixed(4)}</td>
                        <td className="px-2 py-2 text-[#334155]">${cand.cost_per_1k_lc_usd.toFixed(2)}</td>
                        <td className="px-2 py-2 text-[#15803D] font-semibold">
                          {cand.utility_weighted_goodput.toFixed(4)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          <button
                            type="button"
                            onClick={() => {
                              onApplyBlueprint(cand.blueprint, lcQps, feedQps);
                              onClose();
                            }}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#1D4ED8] hover:bg-[#1E40AF] text-white font-sans font-medium text-[11px]"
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
      </div>
    </div>
  );
};
