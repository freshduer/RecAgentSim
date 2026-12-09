import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts';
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

// Academic / Publication-grade light-mode palette (Okabe-Ito / Observable10 / Tableau)
const STAGE_SERIES: Array<{ key: keyof SimulationResponse['breakdown_ms']; label: string; color: string }> = [
  { key: 'orchestrator', label: 'Orchestrator', color: '#94A3B8' },
  { key: 'llm_queue', label: 'LLM Queue', color: '#D97706' },
  { key: 'llm_prefill', label: 'LLM Prefill', color: '#6366F1' },
  { key: 'llm_decode', label: 'LLM Decode', color: '#2563EB' },
  { key: 'kv_recompute', label: 'KV Recompute', color: '#DC2626' },
  { key: 'kv_offload_reload', label: 'KV PCIe Reload', color: '#0D9488' },
  { key: 'tool_ann', label: 'ANN (1M)', color: '#475569' },
  { key: 'tool_gr', label: 'GR-SID', color: '#7C3AED' },
  { key: 'tool_dlrm', label: 'DLRM Rank', color: '#059669' },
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
      compareMode && baselineResult ? ['Baseline', 'Current'] : ['Current'];

    const series = STAGE_SERIES.map((st) => ({
      name: st.label,
      type: 'bar',
      stack: 'total',
      barWidth: compareMode && baselineResult ? 20 : 26,
      itemStyle: { color: st.color },
      data:
        compareMode && baselineResult
          ? [baselineResult.breakdown_ms[st.key], simResult.breakdown_ms[st.key]]
          : [simResult.breakdown_ms[st.key]],
    }));

    inst.setOption({
      backgroundColor: '#FFFFFF',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(15, 23, 42, 0.04)' } },
        backgroundColor: '#FFFFFF',
        borderColor: '#E2E6EC',
        borderWidth: 1,
        textStyle: { color: '#111827', fontSize: 11, fontFamily: 'JetBrains Mono' },
        extraCssText: 'box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);',
        formatter: (params: Array<{ seriesName: string; value: number; color: string }>) => {
          const rows = params
            .filter((p) => p.value > 0.01)
            .map(
              (p) =>
                `<div style="display:flex;justify-content:space-between;gap:16px;line-height:1.5"><span><span style="display:inline-block;width:8px;height:8px;border-radius:1px;background:${p.color};margin-right:6px"></span>${p.seriesName}</span><span style="font-weight:600">${p.value.toFixed(1)} ms</span></div>`,
            );
          const total = params.reduce((acc, p) => acc + (p.value || 0), 0);
          return `<div style="font-weight:600;color:#111827;margin-bottom:4px;border-bottom:1px solid #E2E6EC;padding-bottom:3px">Mean LC Breakdown (${total.toFixed(1)} ms)</div>${rows.join('')}`;
        },
      },
      legend: {
        type: 'scroll',
        top: 0,
        left: 0,
        right: 0,
        textStyle: { color: '#475569', fontSize: 10 },
        itemWidth: 10,
        itemHeight: 8,
        itemGap: 10,
        pageIconSize: 10,
        pageTextStyle: { color: '#64748B', fontSize: 10 },
      },
      grid: { left: 8, right: 34, top: 30, bottom: 8, containLabel: true },
      xAxis: {
        type: 'value',
        name: 'ms',
        nameGap: 8,
        nameTextStyle: { color: '#64748B', fontSize: 10, fontFamily: 'JetBrains Mono' },
        axisLabel: { color: '#64748B', fontSize: 10, fontFamily: 'JetBrains Mono', margin: 6 },
        axisLine: { lineStyle: { color: '#E2E8F0' } },
        splitLine: { lineStyle: { color: '#E2E8F0', type: 'dashed' } },
      },
      yAxis: {
        type: 'category',
        data: categories,
        axisLabel: { color: '#111827', fontSize: 11, fontWeight: 500, margin: 8 },
        axisLine: { lineStyle: { color: '#CBD5E1' } },
        axisTick: { show: false },
      },
      series,
    }, true);

    inst.resize();
    const ro = new ResizeObserver(() => inst.resize());
    ro.observe(chartRef.current);
    const handleResize = () => inst.resize();
    window.addEventListener('resize', handleResize);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', handleResize);
    };
  }, [simResult, baselineResult, compareMode]);

  useEffect(() => {
    return () => {
      chartInst.current?.dispose();
      chartInst.current = null;
    };
  }, []);

  const k = simResult?.kpis;

  return (
    <section className="h-[278px] shrink-0 border-t border-[#E2E6EC] bg-white flex flex-col">
      {/* High-Density KPI Strip */}
      <div className="grid grid-cols-4 lg:grid-cols-8 divide-x divide-[#E2E6EC] border-b border-[#E2E6EC]">
        <KpiCell
          label="LC Goodput"
          value={k ? `${k.lc_goodput_qps.toFixed(2)} QPS` : '—'}
          sub={k ? `SLO ${(k.lc_slo_attainment * 100).toFixed(1)}%` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_goodput_delta_pct, '%', true) : null}
          ok={k ? k.meets_all_sla : undefined}
        />
        <KpiCell
          label="LC E2E p99"
          value={k ? `${k.lc_e2e_p99_ms.toFixed(0)} ms` : '—'}
          sub={k ? `p50 ${k.lc_e2e_p50_ms.toFixed(0)} ms` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_e2e_p99_delta_pct, '%', false) : null}
          ok={k && simResult ? k.lc_e2e_p99_ms <= simResult.workload.sla_lc_e2e_p99_ms : undefined}
        />
        <KpiCell
          label="LC TTFT p99"
          value={k ? `${k.lc_ttft_p99_ms.toFixed(0)} ms` : '—'}
          sub={k ? `p50 ${k.lc_ttft_p50_ms.toFixed(0)} ms` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_ttft_p99_delta_pct, '%', false) : null}
        />
        <KpiCell
          label="Feed p99 / Hit"
          value={k ? `${k.feed_e2e_p99_ms.toFixed(1)} ms` : '—'}
          sub={k ? `Hit ${(k.feed_cache_hit_rate * 100).toFixed(1)}% · FB ${(k.feed_fallback_rate * 100).toFixed(0)}%` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.feed_cache_hit_delta_pp, 'pp', true) : null}
        />
        <KpiCell
          label="Eff. Hit@10"
          value={k ? k.effective_hit_at_10.toFixed(4) : '—'}
          sub={k ? `NDCG ${k.effective_ndcg_at_10.toFixed(4)}` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.effective_hit_at_10_delta_pp, 'pp', true) : null}
        />
        <KpiCell
          label="Wasted BE"
          value={k ? `${(k.wasted_be_token_ratio * 100).toFixed(1)}%` : '—'}
          sub={k ? `${(k.wasted_be_tokens / 1000).toFixed(1)}k tok · ${k.be_cancelled}x` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.wasted_be_ratio_delta_pp, 'pp', false) : null}
        />
        <KpiCell
          label="Cost / 1k LC"
          value={k ? `$${k.cost_per_1k_lc_usd.toFixed(2)}` : '—'}
          sub={k ? `$${k.hourly_cost_usd.toFixed(1)}/hr (${k.total_gpus}G)` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.cost_per_1k_lc_delta_pct, '%', false) : null}
        />
        <KpiCell
          label="Utility GP/$"
          value={k ? k.utility_weighted_goodput.toFixed(4) : '—'}
          sub={k ? `GP/$ ${k.goodput_per_dollar.toFixed(3)}` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.utility_goodput_delta_pct, '%', true) : null}
        />
      </div>

      {/* Bottom Split: Breakdown Chart + Bottleneck Diagnostics */}
      <div className="flex-1 grid grid-cols-12 min-h-0">
        <div className="col-span-12 lg:col-span-7 border-r border-[#E2E6EC] px-3 py-2 flex flex-col min-h-0 overflow-hidden">
          <div className="flex items-center justify-between text-[11px] mb-1 shrink-0">
            <span className="font-semibold text-[#111827]">
              Stage-by-Stage Mean LC Latency Breakdown
            </span>
            {simResult && (
              <span className="font-mono tabular-nums text-[10px] text-[#64748B]">
                Feed Fallback Mean: <b className="text-[#111827]">{simResult.breakdown_ms.feed_fallback_mean.toFixed(1)} ms</b>
              </span>
            )}
          </div>
          <div ref={chartRef} className="flex-1 w-full min-h-[135px]" />
        </div>

        <div className="col-span-12 lg:col-span-5 px-3 py-1.5 flex flex-col min-h-0 overflow-y-auto bg-[#F7F8FA]/60">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-[11px] font-semibold text-[#111827]">
              Bottleneck Diagnostics
            </span>
            <span className="text-[10px] font-mono text-[#94A3B8]">Click to inspect node</span>
          </div>

          <div className="space-y-1.5">
            {(simResult?.diagnostics ?? []).map((d, idx) => (
              <DiagnosticRow key={`${d.node}-${idx}`} alert={d} onClick={() => onFocusNode(d.node)} />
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
  const isGood = higherIsBetter ? val > 0 : val < 0;
  return {
    text: `${sign}${val.toFixed(1)}${unit}`,
    positiveGood: isGood,
  };
}

const KpiCell: React.FC<{
  label: string;
  value: string;
  sub: string;
  delta?: DeltaDisplay | null;
  ok?: boolean;
}> = ({ label, value, sub, delta, ok }) => (
  <div className="px-2.5 py-1.5 min-w-0 bg-white">
    <div className="flex items-center justify-between gap-1">
      <span className="text-[10px] font-medium text-[#64748B] truncate">{label}</span>
      {delta && (
        <span
          className={`text-[10px] font-mono tabular-nums font-semibold ${
            delta.positiveGood ? 'text-[#15803D]' : 'text-[#B91C1C]'
          }`}
        >
          {delta.text}
        </span>
      )}
    </div>
    <div
      className={`text-[13px] font-mono tabular-nums font-semibold mt-0.5 truncate ${
        ok === false ? 'text-[#B91C1C]' : ok === true ? 'text-[#15803D]' : 'text-[#111827]'
      }`}
    >
      {value}
    </div>
    <div className="text-[10px] font-mono tabular-nums text-[#64748B] truncate">{sub}</div>
  </div>
);

const DiagnosticRow: React.FC<{ alert: DiagnosticAlert; onClick: () => void }> = ({
  alert,
  onClick,
}) => {
  const styles = {
    critical: {
      accent: 'border-l-[3px] border-l-[#B91C1C] bg-[#FEF2F2]',
      dot: 'bg-[#B91C1C]',
      title: 'text-[#991B1B]',
    },
    warning: {
      accent: 'border-l-[3px] border-l-[#B45309] bg-[#FFFBEB]',
      dot: 'bg-[#B45309]',
      title: 'text-[#92400E]',
    },
    info: {
      accent: 'border-l-[3px] border-l-[#1D4ED8] bg-white',
      dot: 'bg-[#1D4ED8]',
      title: 'text-[#111827]',
    },
    healthy: {
      accent: 'border-l-[3px] border-l-[#15803D] bg-white',
      dot: 'bg-[#15803D]',
      title: 'text-[#166534]',
    },
  }[alert.severity];

  return (
    <button
      type="button"
      onClick={onClick}
      className={`w-full text-left rounded-md border border-[#E2E6EC] px-2.5 py-1.5 hover:border-[#CBD5E1] transition-colors ${styles.accent}`}
    >
      <div className="flex items-center gap-1.5">
        <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${styles.dot}`} />
        <span className={`text-[11px] font-semibold leading-snug ${styles.title}`}>{alert.title}</span>
      </div>
      <div className="text-[10px] text-[#475569] leading-snug mt-0.5">{alert.detail}</div>
      <div className="text-[10px] text-[#1D4ED8] font-medium mt-0.5">→ {alert.action}</div>
    </button>
  );
};
