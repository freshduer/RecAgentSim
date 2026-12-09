import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts';
import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Info,
} from 'lucide-react';
import type {
  CompareDeltas,
  DiagnosticAlert,
  NodeKind,
  SimulationResponse,
} from '../types';

interface BottomDiagnosticsProps {
  simResult: SimulationResponse | null;
  baselineResult: SimulationResponse | null;
  deltas: CompareDeltas | null;
  compareMode: boolean;
  onFocusNode: (node: NodeKind) => void;
}

const STAGE_SERIES: Array<{ key: keyof SimulationResponse['breakdown_ms']; label: string; color: string }> = [
  { key: 'orchestrator', label: 'Orchestrator', color: '#38bdf8' },
  { key: 'llm_queue', label: 'LLM Queue', color: '#f59e0b' },
  { key: 'llm_prefill', label: 'LLM Prefill', color: '#6366f1' },
  { key: 'llm_decode', label: 'LLM Decode', color: '#22d3ee' },
  { key: 'kv_recompute', label: 'KV Recompute', color: '#f43f5e' },
  { key: 'kv_offload_reload', label: 'KV PCIe Reload', color: '#10b981' },
  { key: 'tool_ann', label: 'ANN (1M)', color: '#a855f7' },
  { key: 'tool_gr', label: 'GR-SID', color: '#ec4899' },
  { key: 'tool_dlrm', label: 'DLRM Rank', color: '#84cc16' },
];

export const BottomDiagnostics: React.FC<BottomDiagnosticsProps> = ({
  simResult,
  baselineResult,
  deltas,
  compareMode,
  onFocusNode,
}) => {
  const chartRef = useRef<HTMLDivElement | null>(null);
  const chartInst = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!chartRef.current) return;
    if (!chartInst.current) {
      chartInst.current = echarts.init(chartRef.current);
    }
    const inst = chartInst.current;
    if (!simResult) return;

    const categories =
      compareMode && baselineResult ? ['Baseline', 'Current Blueprint'] : ['Current Blueprint'];

    const series = STAGE_SERIES.map((st) => ({
      name: st.label,
      type: 'bar',
      stack: 'total',
      barWidth: compareMode && baselineResult ? 22 : 28,
      itemStyle: { color: st.color },
      data:
        compareMode && baselineResult
          ? [baselineResult.breakdown_ms[st.key], simResult.breakdown_ms[st.key]]
          : [simResult.breakdown_ms[st.key]],
    }));

    inst.setOption({
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'JetBrains Mono' },
        formatter: (params: Array<{ seriesName: string; value: number; color: string }>) => {
          const rows = params
            .filter((p) => p.value > 0.01)
            .map(
              (p) =>
                `<div style="display:flex;justify-content:space-between;gap:14px"><span><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${p.color};margin-right:6px"></span>${p.seriesName}</span><b>${p.value.toFixed(1)} ms</b></div>`,
            );
          const total = params.reduce((acc, p) => acc + (p.value || 0), 0);
          return `<div style="font-weight:600;margin-bottom:4px">Mean LC Stage Breakdown (${total.toFixed(1)} ms)</div>${rows.join('')}`;
        },
      },
      legend: {
        top: 0,
        textStyle: { color: '#94a3b8', fontSize: 10 },
        itemWidth: 10,
        itemHeight: 8,
        itemGap: 8,
      },
      grid: { left: 105, right: 18, top: 32, bottom: 22 },
      xAxis: {
        type: 'value',
        name: 'ms',
        nameTextStyle: { color: '#64748b', fontSize: 10 },
        axisLabel: { color: '#94a3b8', fontSize: 10, fontFamily: 'JetBrains Mono' },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'category',
        data: categories,
        axisLabel: { color: '#cbd5e1', fontSize: 11, fontWeight: 500 },
        axisLine: { lineStyle: { color: '#334155' } },
      },
      series,
    });

    const handleResize = () => inst.resize();
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [simResult, baselineResult, compareMode]);

  useEffect(() => {
    return () => {
      chartInst.current?.dispose();
      chartInst.current = null;
    };
  }, []);

  const k = simResult?.kpis;

  return (
    <section className="h-[268px] shrink-0 border-t border-slate-800 bg-slate-950/95 flex flex-col">
      {/* KPI Ribbon */}
      <div className="grid grid-cols-4 lg:grid-cols-8 gap-2 px-3 py-2 border-b border-slate-800/80">
        <KpiCard
          label="LC Goodput"
          value={k ? `${k.lc_goodput_qps.toFixed(2)} QPS` : '—'}
          sub={k ? `SLO ${(k.lc_slo_attainment * 100).toFixed(1)}%` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_goodput_delta_pct, '%', true) : null}
          ok={k ? k.meets_all_sla : undefined}
        />
        <KpiCard
          label="LC E2E p99"
          value={k ? `${k.lc_e2e_p99_ms.toFixed(0)} ms` : '—'}
          sub={k ? `p50 ${k.lc_e2e_p50_ms.toFixed(0)} ms` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_e2e_p99_delta_pct, '%', false) : null}
          ok={k && simResult ? k.lc_e2e_p99_ms <= simResult.workload.sla_lc_e2e_p99_ms : undefined}
        />
        <KpiCard
          label="LC TTFT p99"
          value={k ? `${k.lc_ttft_p99_ms.toFixed(0)} ms` : '—'}
          sub={k ? `p50 ${k.lc_ttft_p50_ms.toFixed(0)} ms` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_ttft_p99_delta_pct, '%', false) : null}
        />
        <KpiCard
          label="Feed p99 / Hit"
          value={k ? `${k.feed_e2e_p99_ms.toFixed(1)} ms` : '—'}
          sub={k ? `Hit ${(k.feed_cache_hit_rate * 100).toFixed(1)}% · FB ${(k.feed_fallback_rate * 100).toFixed(0)}%` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.feed_cache_hit_delta_pp, 'pp', true) : null}
        />
        <KpiCard
          label="Eff. Hit@10"
          value={k ? k.effective_hit_at_10.toFixed(4) : '—'}
          sub={k ? `NDCG@10 ${k.effective_ndcg_at_10.toFixed(4)}` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.effective_hit_at_10_delta_pp, 'pp', true) : null}
        />
        <KpiCard
          label="Wasted BE Ratio"
          value={k ? `${(k.wasted_be_token_ratio * 100).toFixed(1)}%` : '—'}
          sub={k ? `${(k.wasted_be_tokens / 1000).toFixed(1)}k tok · ${k.be_cancelled} cancel` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.wasted_be_ratio_delta_pp, 'pp', false) : null}
        />
        <KpiCard
          label="Cost / 1k LC"
          value={k ? `$${k.cost_per_1k_lc_usd.toFixed(2)}` : '—'}
          sub={k ? `$${k.hourly_cost_usd.toFixed(1)}/hr (${k.total_gpus}G)` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.cost_per_1k_lc_delta_pct, '%', false) : null}
        />
        <KpiCard
          label="Utility Goodput/$"
          value={k ? k.utility_weighted_goodput.toFixed(4) : '—'}
          sub={k ? `GP/$ ${k.goodput_per_dollar.toFixed(3)}` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.utility_goodput_delta_pct, '%', true) : null}
        />
      </div>

      {/* Bottom Split: Stage Breakdown Chart + Actionable Bottleneck Diagnostics */}
      <div className="flex-1 grid grid-cols-12 min-h-0">
        {/* Stacked Breakdown Chart */}
        <div className="col-span-12 lg:col-span-7 border-r border-slate-800/80 px-3 py-1.5 flex flex-col min-h-0">
          <div className="flex items-center justify-between text-[11px] text-slate-400 mb-0.5">
            <span className="font-semibold text-slate-200">
              Stage-by-Stage Mean LC Latency Breakdown (Calibrated DES)
            </span>
            {simResult && (
              <span className="font-mono text-[10px] text-amber-300/90">
                Feed Fallback Mean: {simResult.breakdown_ms.feed_fallback_mean.toFixed(1)} ms
              </span>
            )}
          </div>
          <div ref={chartRef} className="flex-1 w-full min-h-[110px]" />
        </div>

        {/* Real-time Diagnostics */}
        <div className="col-span-12 lg:col-span-5 px-3 py-1.5 flex flex-col min-h-0 overflow-y-auto">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-[11px] font-semibold text-slate-200">
              Bottleneck Diagnostics & Optimization Hints
            </span>
            <span className="text-[10px] font-mono text-slate-500">Click alert to focus node</span>
          </div>

          <div className="space-y-1.5">
            {(simResult?.diagnostics ?? []).map((d, idx) => (
              <DiagnosticItem key={`${d.node}-${idx}`} alert={d} onClick={() => onFocusNode(d.node)} />
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};

interface DeltaDisplay {
  text: string;
  positiveGood: boolean;
}

function formatDelta(val: number, unit: string, higherIsBetter: boolean): DeltaDisplay | null {
  if (Math.abs(val) < 0.05) return null;
  const sign = val > 0 ? '+' : '';
  const arrow = val > 0 ? '▲' : '▼';
  const isGood = higherIsBetter ? val > 0 : val < 0;
  return {
    text: `${arrow} ${sign}${val.toFixed(1)}${unit}`,
    positiveGood: isGood,
  };
}

const KpiCard: React.FC<{
  label: string;
  value: string;
  sub: string;
  delta?: DeltaDisplay | null;
  ok?: boolean;
}> = ({ label, value, sub, delta, ok }) => (
  <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-2.5 py-1.5 min-w-0">
    <div className="flex items-center justify-between gap-1">
      <span className="text-[10px] text-slate-400 truncate">{label}</span>
      {delta && (
        <span
          className={`text-[9px] font-mono font-semibold px-1 rounded ${
            delta.positiveGood ? 'bg-emerald-500/15 text-emerald-300' : 'bg-rose-500/15 text-rose-300'
          }`}
        >
          {delta.text}
        </span>
      )}
    </div>
    <div
      className={`text-sm font-mono font-semibold mt-0.5 truncate ${
        ok === false ? 'text-rose-400' : ok === true ? 'text-emerald-300' : 'text-slate-100'
      }`}
    >
      {value}
    </div>
    <div className="text-[10px] font-mono text-slate-500 truncate">{sub}</div>
  </div>
);

const DiagnosticItem: React.FC<{ alert: DiagnosticAlert; onClick: () => void }> = ({
  alert,
  onClick,
}) => {
  const styles = {
    critical: {
      box: 'bg-rose-500/10 border-rose-500/40 hover:bg-rose-500/15',
      title: 'text-rose-200',
      icon: <AlertOctagon className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />,
    },
    warning: {
      box: 'bg-amber-500/10 border-amber-500/40 hover:bg-amber-500/15',
      title: 'text-amber-200',
      icon: <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />,
    },
    info: {
      box: 'bg-cyan-500/10 border-cyan-500/35 hover:bg-cyan-500/15',
      title: 'text-cyan-200',
      icon: <Info className="w-3.5 h-3.5 text-cyan-400 shrink-0 mt-0.5" />,
    },
    healthy: {
      box: 'bg-emerald-500/10 border-emerald-500/35 hover:bg-emerald-500/15',
      title: 'text-emerald-200',
      icon: <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />,
    },
  }[alert.severity];

  return (
    <button
      type="button"
      onClick={onClick}
      className={`w-full text-left rounded-lg border px-2.5 py-1.5 transition-colors flex gap-2 ${styles.box}`}
    >
      {styles.icon}
      <div className="min-w-0 flex-1">
        <div className={`text-[11px] font-semibold leading-snug ${styles.title}`}>{alert.title}</div>
        <div className="text-[10px] text-slate-300/90 leading-snug mt-0.5">{alert.detail}</div>
        <div className="text-[10px] text-cyan-300/90 mt-0.5">→ {alert.action}</div>
      </div>
    </button>
  );
};
