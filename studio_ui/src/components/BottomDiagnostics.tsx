import React, { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import type {
  AsyncJobProgress,
  BottleneckRankItem,
  BreakdownMs,
  CapacityProbeResponse,
  CompareDeltas,
  DiagnosticAlert,
  PhysicalNodeReport,
  SimulationResponse,
} from '../types';

interface BottomDiagnosticsProps {
  simResult: SimulationResponse | null;
  baselineResult: SimulationResponse | null;
  deltas: CompareDeltas | null;
  compareMode: boolean;
  capacityProbe: CapacityProbeResponse | null;
  isProbingCapacity: boolean;
  activeJobProgress?: AsyncJobProgress | null;
  onRunCapacityProbe: () => void;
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
  capacityProbe,
  isProbingCapacity,
  activeJobProgress,
  onRunCapacityProbe,
  onFocusNode,
}) => {
  const [panelTab, setPanelTab] = useState<'diagnostics' | 'capacity'>('diagnostics');
  const [chartMode, setChartMode] = useState<'stages' | 'physics'>('stages');
  const chartRef = useRef<HTMLDivElement | null>(null);
  const chartInst = useRef<echarts.ECharts | null>(null);
  const capChartRef = useRef<HTMLDivElement | null>(null);
  const capChartInst = useRef<echarts.ECharts | null>(null);

  // Auto-switch tabs cleanly so Run Simulation & Find Max Capacity ALWAYS surface their fresh results!
  useEffect(() => {
    if (simResult) {
      setPanelTab('diagnostics');
    }
  }, [simResult]);

  useEffect(() => {
    if (isProbingCapacity || capacityProbe) {
      setPanelTab('capacity');
    }
  }, [isProbingCapacity, capacityProbe]);

  // Latency Breakdown Bar Chart
  useEffect(() => {
    if (panelTab !== 'diagnostics' || !chartRef.current || !simResult) {
      if (chartInst.current) {
        chartInst.current.dispose();
        chartInst.current = null;
      }
      return;
    }
    if (chartInst.current && chartInst.current.getDom() !== chartRef.current) {
      chartInst.current.dispose();
      chartInst.current = null;
    }
    if (!chartInst.current) {
      chartInst.current = echarts.init(chartRef.current);
    }
    const inst = chartInst.current;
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

    const reqLabel = simResult.kpis.is_pure_recsys ? 'RecSys' : 'LC';

    inst.setOption(
      {
        backgroundColor: '#FFFFFF',
        tooltip: {
          trigger: 'axis',
          axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(15, 23, 42, 0.04)' } },
          backgroundColor: '#FFFFFF',
          borderColor: '#E2E6EC',
          borderWidth: 1,
          textStyle: { color: '#111827', fontSize: 13, fontFamily: 'JetBrains Mono' },
          formatter: (params: Array<{ seriesName: string; value: number; color: string }>) => {
            const rows = params
              .filter((p) => p.value > 0.01)
              .map(
                (p) =>
                  `<div style="display:flex;justify-content:space-between;gap:16px;line-height:1.5"><span><span style="display:inline-block;width:8px;height:8px;border-radius:1px;background:${p.color};margin-right:6px"></span>${p.seriesName}</span><span style="font-weight:600">${p.value.toFixed(1)} ms</span></div>`,
              );
            const total = params.reduce((acc, p) => acc + (p.value || 0), 0);
            return `<div style="font-weight:600;color:#111827;margin-bottom:4px;border-bottom:1px solid #E2E6EC;padding-bottom:3px">Mean ${reqLabel} Breakdown (${total.toFixed(1)} ms)</div>${rows.join('')}`;
          },
        },
        legend: {
          type: 'scroll',
          top: 0,
          left: 0,
          right: 0,
          textStyle: { color: '#475569', fontSize: 12 },
          itemWidth: 10,
          itemHeight: 8,
          itemGap: 9,
          pageIconSize: 10,
        },
        grid: { left: 8, right: 34, top: 26, bottom: 8, containLabel: true },
        xAxis: {
          type: 'value',
          name: 'ms',
          nameGap: 8,
          nameTextStyle: { color: '#64748B', fontSize: 12, fontFamily: 'JetBrains Mono' },
          axisLabel: { color: '#64748B', fontSize: 12, fontFamily: 'JetBrains Mono', margin: 6 },
          axisLine: { lineStyle: { color: '#E2E8F0' } },
          splitLine: { lineStyle: { color: '#E2E8F0', type: 'dashed' } },
        },
        yAxis: {
          type: 'category',
          data: categories,
          axisLabel: { color: '#111827', fontSize: 13, fontWeight: 500, margin: 8 },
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
    return () => ro.disconnect();
  }, [panelTab, simResult, baselineResult, compareMode, chartMode]);

  // Capacity Probe Load vs p99 Latency & Goodput Inflection Curve
  useEffect(() => {
    if (
      panelTab !== 'capacity' ||
      isProbingCapacity ||
      !capChartRef.current ||
      !capacityProbe ||
      capacityProbe.load_curve.length === 0
    ) {
      if (capChartInst.current) {
        capChartInst.current.dispose();
        capChartInst.current = null;
      }
      return;
    }
    if (capChartInst.current && capChartInst.current.getDom() !== capChartRef.current) {
      capChartInst.current.dispose();
      capChartInst.current = null;
    }
    if (!capChartInst.current) {
      capChartInst.current = echarts.init(capChartRef.current);
    }
    const inst = capChartInst.current;
    const pts = capacityProbe.load_curve;
    const xData = pts.map((p) => p.offered_qps);
    const p99Data = pts.map((p) => p.p99_ms);
    const gpData = pts.map((p) => p.goodput_qps);

    const markLineData: Array<Record<string, unknown>> = [
      {
        yAxis: capacityProbe.sla_target_ms,
        name: 'SLA',
        lineStyle: { color: '#B91C1C', type: 'dashed', width: 1.5 },
        label: { position: 'insideEndTop', formatter: `SLA ${capacityProbe.sla_target_ms.toFixed(0)}ms`, color: '#B91C1C', fontSize: 12, fontFamily: 'JetBrains Mono' },
      },
    ];
    if (capacityProbe.max_sustainable_qps > 0) {
      markLineData.push({
        xAxis: capacityProbe.max_sustainable_qps,
        name: 'Max QPS',
        lineStyle: { color: '#15803D', type: 'dashed', width: 1.5 },
        label: { position: 'insideEndTop', formatter: `Max ${capacityProbe.max_sustainable_qps.toFixed(1)} QPS`, color: '#15803D', fontSize: 12, fontFamily: 'JetBrains Mono' },
      });
    }

    (capacityProbe.curve_events ?? []).forEach((ev, i) => {
      markLineData.push({
        xAxis: ev.qps,
        name: ev.kind,
        lineStyle: { color: '#B45309', type: 'dotted', width: 1.2 },
        label: { position: i % 2 === 0 ? 'insideStartTop' : 'insideStartBottom', formatter: `${ev.label} @${ev.qps.toFixed(0)}`, color: '#B45309', fontSize: 11, fontFamily: 'JetBrains Mono' },
      });
    });

    inst.setOption(
      {
        backgroundColor: '#FFFFFF',
        tooltip: {
          trigger: 'axis',
          backgroundColor: '#FFFFFF',
          borderColor: '#E2E6EC',
          borderWidth: 1,
          textStyle: { color: '#111827', fontSize: 13, fontFamily: 'JetBrains Mono' },
        },
        legend: {
          top: 0,
          right: 0,
          textStyle: { color: '#475569', fontSize: 12 },
          itemWidth: 12,
          itemHeight: 8,
        },
        grid: { left: 10, right: 16, top: 44, bottom: 18, containLabel: true },
        xAxis: {
          type: 'value',
          name: 'Offered QPS',
          nameLocation: 'middle',
          nameGap: 18,
          nameTextStyle: { color: '#64748B', fontSize: 12, fontFamily: 'JetBrains Mono' },
          axisLabel: { color: '#64748B', fontSize: 12, fontFamily: 'JetBrains Mono' },
          splitLine: { lineStyle: { color: '#E2E8F0', type: 'dashed' } },
        },
        yAxis: [
          {
            type: 'value',
            name: 'p99 (ms)',
            nameGap: 12,
            nameTextStyle: { color: '#1D4ED8', fontSize: 12, fontFamily: 'JetBrains Mono' },
            axisLabel: { color: '#64748B', fontSize: 12, fontFamily: 'JetBrains Mono' },
            splitLine: { lineStyle: { color: '#E2E8F0', type: 'dashed' } },
          },
          {
            type: 'value',
            name: 'Goodput',
            nameGap: 12,
            nameTextStyle: { color: '#059669', fontSize: 12, fontFamily: 'JetBrains Mono' },
            axisLabel: { color: '#64748B', fontSize: 12, fontFamily: 'JetBrains Mono' },
            splitLine: { show: false },
          },
        ],
        series: [
          {
            name: 'E2E p99 (ms)',
            type: 'line',
            yAxisIndex: 0,
            smooth: 0.15,
            symbolSize: 6,
            itemStyle: { color: '#1D4ED8' },
            lineStyle: { width: 2, color: '#1D4ED8' },
            data: xData.map((x, idx) => [x, p99Data[idx]]),
            markLine: { silent: true, symbol: ['none', 'none'], data: markLineData },
          },
          {
            name: 'Goodput (QPS)',
            type: 'line',
            yAxisIndex: 1,
            smooth: 0.15,
            symbolSize: 5,
            itemStyle: { color: '#059669' },
            lineStyle: { width: 2, color: '#059669', type: 'solid' },
            data: xData.map((x, idx) => [x, gpData[idx]]),
          },
        ],
      },
      true,
    );

    inst.resize();
    const ro = new ResizeObserver(() => inst.resize());
    ro.observe(capChartRef.current);
    return () => ro.disconnect();
  }, [panelTab, isProbingCapacity, capacityProbe]);

  useEffect(() => {
    return () => {
      chartInst.current?.dispose();
      chartInst.current = null;
      capChartInst.current?.dispose();
      capChartInst.current = null;
    };
  }, []);

  const k = simResult?.kpis;
  const r4 = simResult?.resources_4d;
  const isPureRecSys = Boolean(k?.is_pure_recsys);
  const qualityEnabled = Boolean(k?.quality_enabled);
  const topBottlenecks: BottleneckRankItem[] = capacityProbe?.bottleneck_ranking ?? simResult?.bottleneck_ranking ?? [];
  const hostList: PhysicalNodeReport[] = capacityProbe?.physical_nodes ?? r4?.physical_nodes ?? [];

  return (
    <section className="h-[312px] shrink-0 border-t border-[#E2E6EC] bg-white flex flex-col">
      {/* Row 1: Performance-First KPI Strip */}
      <div className="grid grid-cols-4 lg:grid-cols-8 divide-x divide-[#E2E6EC] border-b border-[#E2E6EC]">
        <KpiCell
          label={isPureRecSys ? 'RecSys Goodput' : 'LC Goodput'}
          value={k ? `${k.lc_goodput_qps.toFixed(1)} QPS` : '—'}
          sub={k ? `SLO ${(k.lc_slo_attainment * 100).toFixed(1)}% · ${k.lc_completed} req` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_goodput_delta_pct, '%', true) : null}
          ok={k ? k.meets_all_sla && (k.schedulable ?? true) : undefined}
        />
        <KpiCell
          label={isPureRecSys ? 'RecSys E2E p99' : 'LC E2E p99'}
          value={k ? `${k.lc_e2e_p99_ms.toFixed(1)} ms` : '—'}
          sub={k ? `p50 ${k.lc_e2e_p50_ms.toFixed(0)} · p90 ${(k.lc_e2e_p90_ms ?? k.lc_e2e_p50_ms).toFixed(0)}` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.lc_e2e_p99_delta_pct, '%', false) : null}
          ok={k && simResult ? k.lc_e2e_p99_ms <= simResult.workload.sla_lc_e2e_p99_ms : undefined}
        />
        {isPureRecSys ? (
          <KpiCell
            label="RecSys E2E p50"
            value={k ? `${k.lc_e2e_p50_ms.toFixed(1)} ms` : '—'}
            sub={k ? `p90 ${(k.lc_e2e_p90_ms ?? 0).toFixed(1)} ms` : ''}
          />
        ) : (
          <KpiCell
            label="LC TTFT p99"
            value={k ? `${k.lc_ttft_p99_ms.toFixed(0)} ms` : '—'}
            sub={k ? `p50 ${k.lc_ttft_p50_ms.toFixed(0)} ms` : ''}
            delta={compareMode && deltas ? formatDelta(deltas.lc_ttft_p99_delta_pct, '%', false) : null}
          />
        )}
        <KpiCell
          label="Feed p99 / Hit"
          value={k && k.feed_completed > 0 ? `${k.feed_e2e_p99_ms.toFixed(1)} ms` : '—'}
          sub={
            k && k.feed_completed > 0
              ? `Hit ${(k.feed_cache_hit_rate * 100).toFixed(1)}% · FB ${(k.feed_fallback_rate * 100).toFixed(0)}%`
              : 'No Feed traffic'
          }
          delta={compareMode && deltas && (k?.feed_completed ?? 0) > 0 ? formatDelta(deltas.feed_cache_hit_delta_pp, 'pp', true) : null}
        />
        <KpiCell
          label="Soft Timeout"
          value={k ? `${((k.timeout_degrade_rate ?? 0) * 100).toFixed(1)}%` : '—'}
          sub={
            k
              ? `Saved ${(k.timeout_saved_mean_ms ?? 0).toFixed(1)}ms · Fail ${((k.timeout_fail_rate ?? 0) * 100).toFixed(1)}%`
              : ''
          }
        />
        <KpiCell
          label="Fleet Packing"
          value={k ? (k.schedulable === false ? 'UNSCHED' : k.is_physically_feasible === false ? 'OOM' : 'OK') : '—'}
          sub={r4 ? `${r4.cluster_footprint.num_gpu_nodes}G + ${r4.cluster_footprint.num_cpu_nodes}C nodes` : ''}
          ok={k ? k.schedulable !== false && k.is_physically_feasible !== false : undefined}
        />
        <KpiCell
          label={isPureRecSys ? 'Cost / 1k Req' : 'Cost / 1k LC'}
          value={k ? `$${k.cost_per_1k_lc_usd.toFixed(3)}` : '—'}
          sub={k ? `$${k.hourly_cost_usd.toFixed(2)}/hr (${k.total_gpus}G)` : ''}
          delta={compareMode && deltas ? formatDelta(deltas.cost_per_1k_lc_delta_pct, '%', false) : null}
        />
        {qualityEnabled ? (
          <KpiCell
            label={k?.quality_mode === 'custom' ? k.quality_metric_name ?? 'Quality' : 'Eff. Hit@10'}
            value={k ? (k.quality_score ?? k.effective_hit_at_10).toFixed(4) : '—'}
            sub={k ? `Util GP/$ ${k.utility_weighted_goodput.toFixed(4)}` : ''}
            delta={compareMode && deltas ? formatDelta(deltas.effective_hit_at_10_delta_pp, 'pp', true) : null}
          />
        ) : (
          <KpiCell
            label="Max Capacity"
            value={capacityProbe ? `${capacityProbe.max_sustainable_qps.toFixed(1)} QPS` : k ? `GP/$ ${k.goodput_per_dollar.toFixed(2)}` : '—'}
            sub={capacityProbe ? `SLA ${capacityProbe.sla_target_ms.toFixed(0)}ms` : 'Click Find Max'}
            ok={capacityProbe ? capacityProbe.max_sustainable_qps > 0 : undefined}
          />
        )}
      </div>

      {/* Row 2: Tab Strip + Compact 4D Watermarks */}
      <div className="px-3 py-1 border-b border-[#E2E6EC] bg-[#F7F8FA] flex items-center justify-between gap-3 text-[13px]">
        <div className="flex items-center gap-1 bg-white border border-[#E2E6EC] rounded p-0.5 shrink-0">
          <button
            type="button"
            onClick={() => setPanelTab('diagnostics')}
            className={`px-2 py-0.5 rounded text-[13px] font-medium ${
              panelTab === 'diagnostics' ? 'bg-[#18181B] text-white' : 'text-[#475569] hover:text-[#111827]'
            }`}
          >
            Latency & 4D Diagnostics
          </button>
          <button
            type="button"
            onClick={() => setPanelTab('capacity')}
            className={`px-2 py-0.5 rounded text-[13px] font-medium flex items-center gap-1.5 ${
              panelTab === 'capacity' ? 'bg-[#1D4ED8] text-white' : 'text-[#475569] hover:text-[#111827]'
            }`}
          >
            <span>Capacity & Bottlenecks</span>
            {capacityProbe && (
              <span className={`text-[11px] font-mono px-1 rounded ${panelTab === 'capacity' ? 'bg-white/20 text-white' : 'bg-[#EFF6FF] text-[#1D4ED8]'}`}>
                {capacityProbe.max_sustainable_qps.toFixed(0)} QPS
              </span>
            )}
          </button>
        </div>

        {r4 && k && (
          <div className="hidden md:grid flex-1 grid-cols-5 gap-3 text-[12px] font-mono tabular-nums">
            <ResourceGauge
              label="GPU"
              pct={k.llm_gpu_utilization * 100}
              detail={`${k.total_gpus}/${r4.cluster_footprint.provisioned_gpus ?? k.total_gpus}G`}
              alert={r4.dlrm_hbm_oom || r4.schedulable === false}
            />
            <ResourceGauge
              label="GPU-Host CPU"
              pct={r4.gpu_node_cpu_oversub_ratio * 100}
              detail={`${r4.gpu_node_cpu_allocated}/${r4.gpu_node_cpu_capacity}c`}
              alert={r4.gpu_node_cpu_oversub_ratio > 1.0}
            />
            <ResourceGauge
              label="CPU-Node Pool"
              pct={r4.cpu_node_cpu_oversub_ratio * 100}
              detail={r4.cpu_node_cpu_capacity > 0 ? `${r4.cpu_node_cpu_allocated}/${r4.cpu_node_cpu_capacity}c` : 'Colocated'}
              alert={r4.cpu_node_cpu_oversub_ratio > 1.0}
            />
            <ResourceGauge
              label="Host DRAM"
              pct={Math.max(k.gpu_host_dram_pct, k.cpu_host_dram_pct)}
              detail={`${(r4.gpu_node_dram_used_gb + r4.cpu_node_dram_used_gb).toFixed(0)}/${r4.cluster_footprint.total_host_dram_gb.toFixed(0)}G`}
              alert={r4.gpu_host_dram_oom || r4.cpu_host_dram_oom}
            />
            <ResourceGauge
              label="NIC"
              pct={r4.nic_utilization_pct}
              detail={`${r4.nic_utilization_pct.toFixed(1)}% @ ${r4.nic_gbps}G`}
              alert={r4.nic_utilization_pct >= 75}
            />
          </div>
        )}
      </div>

      {/* Row 3: Tab Content */}
      {panelTab === 'diagnostics' ? (
        <div className="flex-1 grid grid-cols-12 min-h-0">
          <div className="col-span-12 lg:col-span-7 border-r border-[#E2E6EC] px-3 py-1.5 flex flex-col min-h-0 overflow-hidden">
            <div className="flex items-center justify-between text-[13px] mb-1 shrink-0 gap-2">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-[#111827]">
                  {isPureRecSys ? 'Mean RecSys Latency Breakdown' : 'Mean LC Latency Breakdown'}
                </span>
                <div className="flex items-center bg-[#F7F8FA] border border-[#E2E6EC] rounded p-0.5 text-[12px] font-mono">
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
                <span className="font-mono tabular-nums text-[12px] text-[#64748B]">
                  {isPureRecSys
                    ? `All2All: ${simResult.breakdown_ms.alltoall_comm.toFixed(1)}ms · NIC: ${simResult.breakdown_ms.inter_node_nic.toFixed(1)}ms`
                    : `Fallback: ${simResult.breakdown_ms.feed_fallback_mean.toFixed(1)} ms`}
                </span>
              )}
            </div>
            <div ref={chartRef} className="flex-1 w-full min-h-[125px]" />
          </div>

          <div className="col-span-12 lg:col-span-5 px-3 py-1.5 flex flex-col min-h-0 overflow-y-auto bg-[#F7F8FA]/60">
            <div className="flex items-center justify-between mb-1">
              <span className="text-[13px] font-semibold text-[#111827]">
                4D Resource & Per-Node Diagnostics
              </span>
              <span className="text-[12px] font-mono text-[#94A3B8]">Click to focus</span>
            </div>
            <div className="space-y-1.5">
              {(simResult?.diagnostics ?? []).map((d, idx) => (
                <DiagnosticRow key={`${d.node}-${idx}`} alert={d} onClick={() => onFocusNode(d.node)} />
              ))}
            </div>
          </div>
        </div>
      ) : (
        /* Capacity & Bottlenecks Tab */
        <div className="flex-1 grid grid-cols-12 min-h-0">
          {/* Left: Load vs p99 & Goodput Inflection Curve */}
          <div className="col-span-12 lg:col-span-6 border-r border-[#E2E6EC] px-3 py-1.5 flex flex-col min-h-0 overflow-hidden">
            {isProbingCapacity ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center gap-2 text-[13px] text-[#64748B] px-4">
                <div className="w-full max-w-sm space-y-1.5 text-left p-2.5 rounded-md bg-[#EFF6FF] border border-[#BFDBFE]">
                  <div className="flex justify-between text-[13px] font-mono text-[#1E3A8A]">
                    <span className="font-semibold">
                      {activeJobProgress
                        ? `Probing ${activeJobProgress.completed_steps}/${activeJobProgress.total_steps} (${activeJobProgress.remaining_steps} left)`
                        : 'Starting capacity probe...'}
                    </span>
                    <span>
                      {activeJobProgress
                        ? `ETA ~${Math.max(0.2, activeJobProgress.eta_ms / 1000).toFixed(1)}s`
                        : '...'}
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-[#DBEAFE] overflow-hidden">
                    <div
                      className="h-full bg-[#1D4ED8] transition-all duration-200"
                      style={{
                        width: `${Math.max(8, Math.min(100, activeJobProgress?.progress_pct ?? 10))}%`,
                      }}
                    />
                  </div>
                  <div className="text-[12px] font-mono text-[#1D4ED8] truncate">
                    {activeJobProgress?.phase ?? 'Evaluating load ladder...'}
                  </div>
                </div>
              </div>
            ) : capacityProbe ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[13px] mb-1 shrink-0">
                  <div className="flex items-center gap-2 font-mono tabular-nums">
                    <span className="font-sans font-semibold text-[#111827]">Max Capacity:</span>
                    <span className={`px-1.5 py-0.5 rounded font-semibold ${capacityProbe.max_sustainable_qps > 0 ? 'bg-[#DCFCE7] text-[#166534]' : 'bg-[#FEE2E2] text-[#991B1B]'}`}>
                      {capacityProbe.max_sustainable_qps.toFixed(1)} QPS
                    </span>
                    <span className="text-[12px] text-[#64748B]">
                      ${capacityProbe.hourly_cost_usd.toFixed(2)}/hr · ${capacityProbe.cost_per_1k_at_max_usd.toFixed(3)}/1k
                    </span>
                  </div>
                  <span className="text-[12px] font-mono text-[#64748B]">
                    {capacityProbe.load_curve.length} pts · {(capacityProbe.elapsed_ms / 1000).toFixed(1)}s
                  </span>
                </div>
                {capacityProbe.saturation_diagnosis && (
                  <div className="mb-1 px-2 py-1 rounded bg-[#FFFBEB] border border-[#FDE68A] text-[12px] text-[#92400E] leading-snug shrink-0">
                    {capacityProbe.saturation_diagnosis}
                  </div>
                )}
                <div ref={capChartRef} className="flex-1 w-full min-h-[110px]" />
              </>
            ) : (
              <div className="flex-1 flex flex-col items-center justify-center text-center gap-2 text-[13px] text-[#64748B] px-4">
                <div>Run a multi-point capacity probe to map the Load vs. p99 inflection curve &amp; Max Sustainable QPS.</div>
                <button
                  type="button"
                  disabled={isProbingCapacity}
                  onClick={onRunCapacityProbe}
                  className="px-3 py-1.5 rounded-md bg-[#1D4ED8] hover:bg-[#1E40AF] text-white font-medium text-[13px]"
                >
                  Find Max Capacity Now
                </button>
              </div>
            )}
          </div>

          {/* Right: Top-3 Bottleneck Ranking + Per-Host 4D Bars */}
          <div className="col-span-12 lg:col-span-6 px-3 py-1.5 grid grid-cols-1 md:grid-cols-2 gap-2.5 min-h-0 overflow-y-auto bg-[#F7F8FA]/60">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[13px] font-semibold text-[#111827]">Top-3 Bottlenecks</span>
                <span className="text-[12px] font-mono text-[#94A3B8]">Click to focus</span>
              </div>
              {topBottlenecks.length === 0 ? (
                <div className="text-[13px] text-[#64748B]">Run simulation or capacity probe to rank bottlenecks.</div>
              ) : (
                topBottlenecks.map((bn) => (
                  <button
                    key={`${bn.rank}-${bn.component_id}-${bn.dimension}`}
                    type="button"
                    onClick={() => onFocusNode(bn.component_id)}
                    className={`w-full text-left rounded-md border border-[#E2E6EC] px-2 py-1.5 bg-white hover:border-[#1D4ED8] transition-colors border-l-[3px] ${
                      bn.rank === 1 ? 'border-l-[#B91C1C]' : bn.rank === 2 ? 'border-l-[#B45309]' : 'border-l-[#1D4ED8]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[13px] font-semibold text-[#111827] truncate">
                        #{bn.rank} {bn.component_label}
                      </span>
                      <span className="text-[12px] font-mono tabular-nums font-semibold text-[#B91C1C] shrink-0">
                        {bn.utilization_pct.toFixed(0)}%
                      </span>
                    </div>
                    <div className="text-[12px] font-mono text-[#475569] mt-0.5">
                      {bn.dimension} · @{bn.physical_node_id} · Lat {bn.latency_share_pct.toFixed(0)}%
                    </div>
                    <div className="text-[12px] text-[#1D4ED8] truncate mt-0.5">→ {bn.recommendation}</div>
                  </button>
                ))
              )}
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[13px] font-semibold text-[#111827]">Per-Node 4D Watermarks</span>
                <span className="text-[12px] font-mono text-[#94A3B8]">{hostList.length} hosts</span>
              </div>
              <div className="space-y-1">
                {hostList.map((pn) => {
                  const gPct = pn.gpus_capacity > 0 ? (pn.gpus_used / pn.gpus_capacity) * 100 : 0;
                  const cPct = pn.cpu_oversub_ratio * 100;
                  const rPct = (pn.dram_used_gb / Math.max(1, pn.dram_capacity_gb)) * 100;
                  const nPct = pn.nic_util_pct ?? 0;
                  return (
                    <div
                      key={pn.node_id}
                      className={`p-1.5 rounded border text-[12px] font-mono tabular-nums ${
                        pn.dram_oom || pn.gpus_used > pn.gpus_capacity
                          ? 'bg-[#FEF2F2] border-[#FECACA]'
                          : 'bg-white border-[#E2E6EC]'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className="font-semibold text-[#111827]">{pn.node_id}</span>
                        <span className="text-[11px] font-sans text-[#64748B] truncate max-w-[140px]">
                          {pn.assigned_instances.join(', ') || 'idle'}
                        </span>
                      </div>
                      <div className="grid grid-cols-4 gap-1.5">
                        <HostMicroBar k="G" v={pn.node_type === 'gpu' ? `${pn.gpus_used}/${pn.gpus_capacity}` : '—'} pct={gPct} alert={pn.gpus_used > pn.gpus_capacity} />
                        <HostMicroBar k="C" v={`${pn.cpu_cores_used}c`} pct={cPct} alert={cPct > 100} />
                        <HostMicroBar k="R" v={`${pn.dram_used_gb.toFixed(0)}G`} pct={rPct} alert={pn.dram_oom} />
                        <HostMicroBar k="N" v={`${nPct.toFixed(0)}%`} pct={nPct} alert={nPct >= 75} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};

const HostMicroBar: React.FC<{ k: string; v: string; pct: number; alert?: boolean }> = ({ k, v, pct, alert }) => {
  const clamped = Math.max(0, Math.min(100, pct));
  const color = alert || pct > 100 ? 'bg-[#B91C1C]' : pct >= 80 ? 'bg-[#B45309]' : 'bg-[#334155]';
  return (
    <div>
      <div className="flex justify-between text-[11px]">
        <span className="text-[#64748B]">{k}</span>
        <span className={alert ? 'text-[#B91C1C] font-semibold' : 'text-[#111827]'}>{v}</span>
      </div>
      <div className="h-1 rounded-sm bg-[#E2E6EC] overflow-hidden mt-0.5">
        <div className={`h-full ${color}`} style={{ width: `${clamped}%` }} />
      </div>
    </div>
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
      <span className="text-[12px] font-medium text-[#64748B] truncate">{label}</span>
      {delta && (
        <span
          className={`text-[12px] font-mono tabular-nums font-semibold ${
            delta.positiveGood ? 'text-[#15803D]' : 'text-[#B91C1C]'
          }`}
        >
          {delta.text}
        </span>
      )}
    </div>
    <div
      className={`text-[15px] font-mono tabular-nums font-semibold mt-0.5 truncate ${
        ok === false ? 'text-[#B91C1C]' : ok === true ? 'text-[#15803D]' : 'text-[#111827]'
      }`}
    >
      {value}
    </div>
    <div className="text-[12px] font-mono tabular-nums text-[#64748B] truncate">{sub}</div>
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
        <span className={`text-[13px] font-semibold leading-snug ${styles.title}`}>{alert.title}</span>
      </div>
      <div className="text-[12px] text-[#475569] leading-snug mt-0.5">{alert.detail}</div>
      <div className="text-[12px] text-[#1D4ED8] font-medium mt-0.5">→ {alert.action}</div>
    </button>
  );
};
