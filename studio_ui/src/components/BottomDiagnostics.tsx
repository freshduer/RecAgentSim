import React, { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import type {
  BreakdownMs,
  CompareDeltas,
  DiagnosticAlert,
  SimulationResponse,
} from '../types';

interface BottomDiagnosticsProps {
  simResult: SimulationResponse | null;
  baselineResult: SimulationResponse | null;
  deltas: CompareDeltas | null;
  compareMode: boolean;
  onFocusNode: (nodeId: string) => void;
}

const STAGE_SERIES: Array<{ key: keyof BreakdownMs; label: string; color: string }> = [
  { key: 'orchestrator', label: 'Orchestrator', color: '#94A3B8' },
  { key: 'llm_queue', label: 'LLM Queue', color: '#D97706' },
  { key: 'llm_prefill', label: 'LLM Prefill', color: '#6366F1' },
  { key: 'llm_decode', label: 'LLM Decode', color: '#2563EB' },
  { key: 'kv_recompute', label: 'KV Recompute', color: '#DC2626' },
  { key: 'kv_offload_reload', label: 'KV Reload', color: '#0D9488' },
  { key: 'tool_ann', label: 'ANN', color: '#475569' },
  { key: 'tool_gr', label: 'GR-SID', color: '#7C3AED' },
  { key: 'tool_feature_store', label: 'FeatStore', color: '#0284C7' },
  { key: 'tool_coarse_ranker', label: 'Coarse', color: '#CA8A04' },
  { key: 'tool_dlrm', label: 'DLRM', color: '#059669' },
  { key: 'tool_reranker', label: 'Rerank', color: '#EA580C' },
  { key: 'tool_custom', label: 'Custom', color: '#64748B' },
];

function computePhysicsBreakdown(b: BreakdownMs): Record<string, number> {
  const comm = b.alltoall_comm;
  const tail = b.scatter_gather_tail;
  const nic = b.inter_node_nic;
  const dram = b.emb_dram_lookup;
  const queue = b.llm_queue + b.tool_queueing;
  const kv = b.kv_recompute + b.kv_offload_reload;
  const toolsTotal =
    b.tool_ann + b.tool_gr + b.tool_dlrm + b.tool_feature_store + b.tool_coarse_ranker + b.tool_reranker + b.tool_custom;
  const pureCompute = Math.max(0, b.llm_prefill + b.llm_decode + Math.max(0, toolsTotal - comm - tail - nic - dram - b.tool_queueing));
  return {
    compute: Number(pureCompute.toFixed(2)),
    queueing: Number(queue.toFixed(2)),
    alltoall: Number(comm.toFixed(2)),
    scatter_tail: Number(tail.toFixed(2)),
    nic: Number(nic.toFixed(2)),
    emb_dram: Number(dram.toFixed(2)),
    kv: Number(kv.toFixed(2)),
    orchestrator: Number(b.orchestrator.toFixed(2)),
  };
}

const PHYSICS_SERIES: Array<{ key: string; label: string; color: string }> = [
  { key: 'compute', label: 'Compute', color: '#2563EB' },
  { key: 'queueing', label: 'Queueing', color: '#D97706' },
  { key: 'alltoall', label: 'All-to-All Comm', color: '#7C3AED' },
  { key: 'scatter_tail', label: 'Scatter-Gather Tail', color: '#EA580C' },
  { key: 'nic', label: 'Inter-Node NIC', color: '#0284C7' },
  { key: 'emb_dram', label: 'Emb-DRAM Lookup', color: '#DC2626' },
  { key: 'kv', label: 'KV Offload/Recomp', color: '#0D9488' },
  { key: 'orchestrator', label: 'Orchestrator', color: '#94A3B8' },
];

export const BottomDiagnostics: React.FC<BottomDiagnosticsProps> = ({
  simResult,
  baselineResult,
  deltas,
  compareMode,
  onFocusNode,
}) => {
  const [chartMode, setChartMode] = useState<'stages' | 'physics'>('stages');
  const chartRef = useRef<HTMLDivElement | null>(null);
  const chartInst = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!chartRef.current) return;
    if (!chartInst.current) {
      chartInst.current = echarts.init(chartRef.current);
    }
    const inst = chartInst.current;
    if (!simResult) return;

    const categories = compareMode && baselineResult ? ['Baseline', 'Current'] : ['Current'];

    let series;
    if (chartMode === 'stages') {
      series = STAGE_SERIES.map((st) => ({
        name: st.label,
        type: 'bar',
        stack: 'total',
        barWidth: compareMode && baselineResult ? 18 : 24,
        itemStyle: { color: st.color },
        data:
          compareMode && baselineResult
            ? [baselineResult.breakdown_ms[st.key] ?? 0, simResult.breakdown_ms[st.key] ?? 0]
            : [simResult.breakdown_ms[st.key] ?? 0],
      }));
    } else {
      const curP = computePhysicsBreakdown(simResult.breakdown_ms);
      const baseP = baselineResult ? computePhysicsBreakdown(baselineResult.breakdown_ms) : null;
      series = PHYSICS_SERIES.map((st) => ({
        name: st.label,
        type: 'bar',
        stack: 'total',
        barWidth: compareMode && baseP ? 18 : 24,
        itemStyle: { color: st.color },
        data: compareMode && baseP ? [baseP[st.key], curP[st.key]] : [curP[st.key]],
      }));
    }

    inst.setOption(
      {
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
          itemGap: 9,
          pageIconSize: 10,
          pageTextStyle: { color: '#64748B', fontSize: 10 },
        },
        grid: { left: 8, right: 34, top: 28, bottom: 8, containLabel: true },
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
      },
      true,
    );

    inst.resize();
    const ro = new ResizeObserver(() => inst.resize());
    ro.observe(chartRef.current);
    const handleResize = () => inst.resize();
    window.addEventListener('resize', handleResize);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', handleResize);
    };
  }, [simResult, baselineResult, compareMode, chartMode]);

  useEffect(() => {
    return () => {
      chartInst.current?.dispose();
      chartInst.current = null;
    };
  }, []);

  const k = simResult?.kpis;
  const r4 = simResult?.resources_4d;

  return (
    <section className="h-[296px] shrink-0 border-t border-[#E2E6EC] bg-white flex flex-col">
      {/* Row 1: KPI Strip */}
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

      {/* Row 2: Compact 4D Resource Watermark Bar */}
      {r4 && k && (
        <div className="px-3 py-1 border-b border-[#E2E6EC] bg-[#F7F8FA] grid grid-cols-5 gap-3 text-[10px] font-mono tabular-nums">
          <ResourceGauge
            label="GPU Util"
            pct={k.llm_gpu_utilization * 100}
            detail={`${k.total_gpus}G · PCIe ${r4.pcie_contention_factor.toFixed(2)}x`}
            alert={r4.dlrm_hbm_oom}
          />
          <ResourceGauge
            label="CPU Pool"
            pct={r4.cpu_node_cpu_oversub_ratio * 100}
            detail={`${r4.cpu_node_cpu_allocated}/${r4.cpu_node_cpu_capacity}c`}
            alert={r4.cpu_node_cpu_oversub_ratio > 1.0}
          />
          <ResourceGauge
            label="GPU-Node DRAM"
            pct={k.gpu_host_dram_pct}
            detail={`${r4.gpu_node_dram_used_gb.toFixed(0)}/${r4.gpu_node_dram_capacity_gb.toFixed(0)}G${r4.gpu_host_dram_oom ? ' OOM' : ''}`}
            alert={r4.gpu_host_dram_oom || r4.kv_offload_degraded_to_recompute}
          />
          <ResourceGauge
            label="CPU-Node RAM"
            pct={k.cpu_host_dram_pct}
            detail={`${r4.cpu_node_dram_used_gb.toFixed(0)}/${r4.cpu_node_dram_capacity_gb.toFixed(0)}G${r4.cpu_host_dram_oom ? ' OOM' : ''}`}
            alert={r4.cpu_host_dram_oom || r4.feed_cache_ram_truncated}
          />
          <ResourceGauge
            label="Inter-Node NIC"
            pct={r4.nic_utilization_pct}
            detail={`${r4.nic_utilization_pct.toFixed(1)}% @ ${r4.nic_gbps}G`}
            alert={r4.nic_utilization_pct >= 75}
          />
        </div>
      )}

      {/* Row 3: Breakdown Chart + Bottleneck Diagnostics */}
      <div className="flex-1 grid grid-cols-12 min-h-0">
        <div className="col-span-12 lg:col-span-7 border-r border-[#E2E6EC] px-3 py-1.5 flex flex-col min-h-0 overflow-hidden">
          <div className="flex items-center justify-between text-[11px] mb-1 shrink-0 gap-2">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-[#111827]">Mean LC Latency Breakdown</span>
              <div className="flex items-center bg-[#F7F8FA] border border-[#E2E6EC] rounded p-0.5 text-[10px] font-mono">
                <button
                  type="button"
                  onClick={() => setChartMode('stages')}
                  className={`px-1.5 py-0.5 rounded ${
                    chartMode === 'stages' ? 'bg-white text-[#111827] border border-[#E2E6EC]' : 'text-[#64748B]'
                  }`}
                >
                  By Stage
                </button>
                <button
                  type="button"
                  onClick={() => setChartMode('physics')}
                  className={`px-1.5 py-0.5 rounded ${
                    chartMode === 'physics' ? 'bg-white text-[#111827] border border-[#E2E6EC]' : 'text-[#64748B]'
                  }`}
                >
                  Compute / Comm / Tail
                </button>
              </div>
            </div>
            {simResult && (
              <span className="font-mono tabular-nums text-[10px] text-[#64748B]">
                Fallback: <b className="text-[#111827]">{simResult.breakdown_ms.feed_fallback_mean.toFixed(1)} ms</b>
              </span>
            )}
          </div>
          <div ref={chartRef} className="flex-1 w-full min-h-[125px]" />
        </div>

        <div className="col-span-12 lg:col-span-5 px-3 py-1.5 flex flex-col min-h-0 overflow-y-auto bg-[#F7F8FA]/60">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[11px] font-semibold text-[#111827]">
              4D Resource & Bottleneck Diagnostics
            </span>
            <span className="text-[10px] font-mono text-[#94A3B8]">Click to focus</span>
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

const ResourceGauge: React.FC<{ label: string; pct: number; detail: string; alert?: boolean }> = ({
  label,
  pct,
  detail,
  alert,
}) => {
  const clamped = Math.max(0, Math.min(100, pct));
  const barColor = alert || pct >= 95 ? 'bg-[#B91C1C]' : pct >= 75 ? 'bg-[#B45309]' : 'bg-[#334155]';
  return (
    <div className="space-y-0.5">
      <div className="flex items-center justify-between gap-1">
        <span className="text-[#64748B] truncate">{label}</span>
        <span className={alert ? 'text-[#B91C1C] font-semibold truncate' : 'text-[#111827] truncate'}>
          {detail}
        </span>
      </div>
      <div className="h-1 w-full rounded-sm bg-[#E2E6EC] overflow-hidden">
        <div className={`h-full ${barColor}`} style={{ width: `${clamped}%` }} />
      </div>
    </div>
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
  return { text: `${sign}${val.toFixed(1)}${unit}`, positiveGood: isGood };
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
    critical: { accent: 'border-l-[3px] border-l-[#B91C1C] bg-[#FEF2F2]', dot: 'bg-[#B91C1C]', title: 'text-[#991B1B]' },
    warning: { accent: 'border-l-[3px] border-l-[#B45309] bg-[#FFFBEB]', dot: 'bg-[#B45309]', title: 'text-[#92400E]' },
    info: { accent: 'border-l-[3px] border-l-[#1D4ED8] bg-white', dot: 'bg-[#1D4ED8]', title: 'text-[#111827]' },
    healthy: { accent: 'border-l-[3px] border-l-[#15803D] bg-white', dot: 'bg-[#15803D]', title: 'text-[#166534]' },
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
