import React, { useState } from 'react';
import { Check, Loader2, Sparkles, X } from 'lucide-react';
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
    Math.max(8, currentBlueprint.num_llm_replicas + currentBlueprint.num_dlrm_replicas + (currentBlueprint.gr_enabled ? currentBlueprint.num_gr_replicas : 0)),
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
    <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-4xl rounded-2xl bg-slate-900 border border-slate-700 shadow-2xl overflow-hidden flex flex-col max-h-[88vh]">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-indigo-400" />
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Rec-Vidur Auto-Planner (Multi-Core CPU Search)
              </h2>
              <p className="text-[11px] text-slate-400">
                Jointly searches N_llm : N_gr : N_dlrm, GR-OneRec beam width, routing, and Turn-2 Early Exit via `rec_search.py`
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Inputs */}
        <div className="p-4 border-b border-slate-800 grid grid-cols-2 md:grid-cols-6 gap-3 text-xs">
          <div>
            <label className="block text-[10px] text-slate-400 mb-1">Total GPU Budget</label>
            <input
              type="number"
              min={4}
              max={64}
              value={budget}
              onChange={(e) => setBudget(Math.max(4, Math.min(64, parseInt(e.target.value || '16', 10))))}
              className="w-full bg-slate-950 border border-slate-700 rounded-md px-2.5 py-1.5 font-mono text-slate-100"
            />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400 mb-1">Target LC QPS</label>
            <input
              type="number"
              min={1}
              max={100}
              step={1}
              value={lcQps}
              onChange={(e) => setLcQps(parseFloat(e.target.value || '16'))}
              className="w-full bg-slate-950 border border-slate-700 rounded-md px-2.5 py-1.5 font-mono text-slate-100"
            />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400 mb-1">Target Feed QPS</label>
            <input
              type="number"
              min={0}
              max={1000}
              step={10}
              value={feedQps}
              onChange={(e) => setFeedQps(parseFloat(e.target.value || '128'))}
              className="w-full bg-slate-950 border border-slate-700 rounded-md px-2.5 py-1.5 font-mono text-slate-100"
            />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400 mb-1">Small-LLM Model</label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value as LLMModelId)}
              className="w-full bg-slate-950 border border-slate-700 rounded-md px-2 py-1.5 text-slate-100"
            >
              <option value="Qwen2.5-3B-Instruct">Qwen2.5-3B</option>
              <option value="Qwen2.5-7B-Instruct">Qwen2.5-7B</option>
            </select>
          </div>
          <div>
            <label className="block text-[10px] text-slate-400 mb-1">Objective</label>
            <select
              value={objective}
              onChange={(e) => setObjective(e.target.value as typeof objective)}
              className="w-full bg-slate-950 border border-slate-700 rounded-md px-2 py-1.5 text-slate-100"
            >
              <option value="utility_weighted_goodput">Utility Goodput/$</option>
              <option value="goodput_per_dollar">Max Goodput/$</option>
              <option value="min_p99">Min LC p99</option>
            </select>
          </div>
          <div className="flex flex-col justify-between">
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={allowEE}
                onChange={(e) => setAllowEE(e.target.checked)}
                className="accent-cyan-400"
              />
              Allow Turn-2 EE
            </label>
            <button
              type="button"
              onClick={handleSearch}
              disabled={loading}
              className="w-full py-1.5 rounded-md bg-indigo-500 hover:bg-indigo-400 disabled:bg-indigo-700/60 text-white font-semibold flex items-center justify-center gap-1.5"
            >
              {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              {loading ? 'Searching...' : 'Find Optimal'}
            </button>
          </div>
        </div>

        {/* Results */}
        <div className="p-4 overflow-y-auto flex-1">
          {error && (
            <div className="p-3 rounded-lg bg-rose-500/15 border border-rose-500/40 text-xs text-rose-200">
              {error}
            </div>
          )}

          {!result && !loading && !error && (
            <div className="text-center py-10 text-slate-400 text-xs">
              Configure your GPU budget and target dual-mode QPS above, then click{' '}
              <span className="text-indigo-300 font-semibold">Find Optimal</span> to run parallel CPU simulations across candidate topologies.
            </div>
          )}

          {result && (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">
                  Evaluated <b className="font-mono text-cyan-300">{result.evaluated_candidates}</b> real topologies in{' '}
                  <b className="font-mono text-emerald-300">{(result.elapsed_ms / 1000).toFixed(2)}s</b>
                </span>
                <span className="text-[11px] font-mono text-slate-400">
                  Ranked by: {result.optimize_for}
                </span>
              </div>

              <div className="overflow-x-auto rounded-lg border border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950/90 text-[10px] uppercase text-slate-400 font-mono">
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
                  <tbody className="divide-y divide-slate-800/80 font-mono text-[11px]">
                    {result.top_candidates.map((cand: AutoPlanCandidate, i: number) => (
                      <tr
                        key={cand.name + i}
                        className={i === 0 ? 'bg-indigo-500/10' : 'hover:bg-slate-800/40'}
                      >
                        <td className="px-3 py-2 font-sans font-medium text-slate-100">
                          {i === 0 && (
                            <span className="mr-1.5 px-1.5 py-0.5 text-[9px] font-mono rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                              BEST
                            </span>
                          )}
                          {cand.name}
                        </td>
                        <td className="px-2 py-2 text-cyan-300">{cand.allocation}</td>
                        <td className="px-2 py-2">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] ${
                              cand.meets_all_sla
                                ? 'bg-emerald-500/15 text-emerald-300'
                                : 'bg-rose-500/15 text-rose-300'
                            }`}
                          >
                            {cand.meets_all_sla ? 'PASS' : 'MISS'}
                          </span>
                        </td>
                        <td className="px-2 py-2">{cand.lc_goodput_qps.toFixed(2)}</td>
                        <td className="px-2 py-2">{cand.lc_e2e_p99_ms.toFixed(0)}ms</td>
                        <td className="px-2 py-2 text-indigo-300">{cand.effective_hit_at_10.toFixed(4)}</td>
                        <td className="px-2 py-2">${cand.cost_per_1k_lc_usd.toFixed(2)}</td>
                        <td className="px-2 py-2 text-emerald-300">{cand.utility_weighted_goodput.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right">
                          <button
                            type="button"
                            onClick={() => {
                              onApplyBlueprint(cand.blueprint, lcQps, feedQps);
                              onClose();
                            }}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-sans font-semibold text-[11px]"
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
