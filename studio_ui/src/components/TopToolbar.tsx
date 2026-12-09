import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Download,
  GitCompare,
  Loader2,
  Play,
  Server,
  SlidersHorizontal,
} from 'lucide-react';
import type {
  CatalogResponse,
  ClusterHardwareConfig,
  InterconnectType,
  PresetScenario,
  Resources4DSummary,
} from '../types';

interface TopToolbarProps {
  presets: PresetScenario[];
  activePresetId: string | null;
  onSelectPreset: (preset: PresetScenario) => void;
  onRunSim: () => void;
  isSimulating: boolean;
  compareMode: boolean;
  onToggleCompare: () => void;
  onOpenAutoPlan: () => void;
  onExportYaml: () => void;
  hardware: ClusterHardwareConfig;
  catalog: CatalogResponse | null;
  onChangeHardware: (patch: Partial<ClusterHardwareConfig>) => void;
  totalGpus: number;
  resources4d: Resources4DSummary | null;
  simWallMs: number | null;
}

export const TopToolbar: React.FC<TopToolbarProps> = ({
  presets,
  activePresetId,
  onSelectPreset,
  onRunSim,
  isSimulating,
  compareMode,
  onToggleCompare,
  onOpenAutoPlan,
  onExportYaml,
  hardware,
  catalog,
  onChangeHardware,
  totalGpus,
  resources4d,
  simWallMs,
}) => {
  const [hwDrawerOpen, setHwDrawerOpen] = useState(false);

  const fp = resources4d?.cluster_footprint;
  const nGpuNodes = fp?.num_gpu_nodes ?? Math.max(1, Math.ceil(totalGpus / Math.max(1, hardware.gpus_per_node)));
  const nCpuNodes = fp?.num_cpu_nodes ?? hardware.num_cpu_nodes;
  const totalCpuCores = fp?.total_cpu_cores ?? nGpuNodes * hardware.gpu_node_cpu_cores + nCpuNodes * hardware.cpu_node_cores;
  const totalHostDram = fp?.total_host_dram_gb ?? nGpuNodes * hardware.gpu_node_host_dram_gb + nCpuNodes * hardware.cpu_node_ram_gb;
  const hourlyCost = fp?.total_hourly_usd ?? null;

  const gpuDramOom = resources4d?.gpu_host_dram_oom ?? false;
  const cpuDramOom = resources4d?.cpu_host_dram_oom ?? false;
  const cpuOversub = (resources4d?.cpu_node_cpu_oversub_ratio ?? 0) > 1.0;

  return (
    <header className="shrink-0 border-b border-[#E2E6EC] bg-white z-20 flex flex-col">
      {/* Row 1: Brand + Preset Selector + Primary Actions */}
      <div className="h-11 px-3.5 flex items-center justify-between gap-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-semibold text-[13px] tracking-tight text-[#111827] whitespace-nowrap">
            Rec-Vidur Studio
          </span>
          <span className="text-[10px] font-mono tabular-nums px-1.5 py-0.5 rounded bg-[#F7F8FA] text-[#475569] border border-[#E2E6EC] whitespace-nowrap">
            v2.0 · 4D + DAG
          </span>
        </div>

        {/* Preset dropdown (cleanly holds all 6 v1+v2 presets without crowding) */}
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="hidden lg:inline text-[10px] font-medium uppercase tracking-wider text-[#64748B]">
            Preset
          </span>
          <select
            value={activePresetId ?? ''}
            onChange={(e) => {
              const found = presets.find((p) => p.id === e.target.value);
              if (found) onSelectPreset(found);
            }}
            className="max-w-[340px] bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-xs text-[#111827] focus:outline-none focus:border-[#1D4ED8]"
          >
            <option value="" disabled>
              Custom Topology (Edited DAG)
            </option>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                [{p.paper_ref}] {p.title}
              </option>
            ))}
          </select>
        </div>

        {/* Actions */}
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setHwDrawerOpen((v) => !v)}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors ${
              hwDrawerOpen
                ? 'bg-[#F7F8FA] border-[#1D4ED8] text-[#1D4ED8]'
                : 'bg-white border-[#E2E6EC] text-[#334155] hover:bg-[#F7F8FA]'
            }`}
            title="Configure GPU & CPU node hardware specs (4D resources)"
          >
            <Server className="w-3.5 h-3.5" />
            <span>Cluster HW</span>
            {hwDrawerOpen ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          </button>

          <button
            type="button"
            onClick={onToggleCompare}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors ${
              compareMode
                ? 'bg-[#EFF6FF] border-[#1D4ED8] text-[#1D4ED8]'
                : 'bg-white border-[#E2E6EC] text-[#334155] hover:bg-[#F7F8FA]'
            }`}
          >
            <GitCompare className="w-3.5 h-3.5" />
            <span>A/B Compare</span>
          </button>

          <button
            type="button"
            onClick={onOpenAutoPlan}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-white hover:bg-[#F7F8FA] border border-[#E2E6EC] text-[#111827] transition-colors"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-[#475569]" />
            <span>Auto-Planner</span>
          </button>

          <button
            type="button"
            onClick={onExportYaml}
            className="flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium bg-white hover:bg-[#F7F8FA] border border-[#E2E6EC] text-[#334155]"
            title="Export v2.0 topology YAML"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">YAML</span>
          </button>

          <button
            type="button"
            onClick={onRunSim}
            disabled={isSimulating}
            className="flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium bg-[#18181B] hover:bg-[#27272A] disabled:bg-[#52525B] text-white transition-colors"
          >
            {isSimulating ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3 h-3 fill-current" />
            )}
            <span>{isSimulating ? 'Running...' : 'Run Simulation'}</span>
          </button>
        </div>
      </div>

      {/* Row 2: 4D Heterogeneous Resource Summary Ribbon */}
      <div className="px-3.5 py-1 border-t border-[#E2E6EC] bg-[#F7F8FA] flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] font-mono tabular-nums text-[#475569]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-0.5">
          <span>
            <span className="text-[#64748B]">GPUs </span>
            <b className="text-[#111827]">{totalGpus}</b>
            <span className="text-[#94A3B8]"> (∑R×S)</span>
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">CPU Cores </span>
            <b className={cpuOversub ? 'text-[#B91C1C]' : 'text-[#111827]'}>
              {resources4d ? `${resources4d.cpu_node_cpu_allocated}/${resources4d.cpu_node_cpu_capacity}c` : `${totalCpuCores}c`}
            </b>
            <span className="text-[#94A3B8]"> (total {totalCpuCores}c)</span>
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">Host DRAM </span>
            <b className={gpuDramOom || cpuDramOom ? 'text-[#B91C1C]' : 'text-[#111827]'}>
              {totalHostDram.toFixed(0)} GB
            </b>
            {resources4d && (
              <span className="text-[#64748B]">
                {' '}
                [G:{resources4d.gpu_node_dram_used_gb.toFixed(0)}/{resources4d.gpu_node_dram_capacity_gb.toFixed(0)}G
                {gpuDramOom ? ' OOM' : ''} · C:{resources4d.cpu_node_dram_used_gb.toFixed(0)}/{resources4d.cpu_node_dram_capacity_gb.toFixed(0)}G
                {cpuDramOom ? ' OOM' : ''}]
              </span>
            )}
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">NIC </span>
            <b className={(resources4d?.nic_utilization_pct ?? 0) >= 75 ? 'text-[#B45309]' : 'text-[#111827]'}>
              {hardware.gpu_node_nic_gbps}G
            </b>
            {resources4d && <span className="text-[#64748B]"> ({resources4d.nic_utilization_pct.toFixed(1)}%)</span>}
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">Nodes </span>
            <b className="text-[#111827]">{nGpuNodes}G + {nCpuNodes}C</b>
          </span>
        </div>

        <div className="flex items-center gap-3">
          {hourlyCost !== null && (
            <span>
              <span className="text-[#64748B]">Est. Cost </span>
              <b className="text-[#111827]">${hourlyCost.toFixed(2)}/hr</b>
            </span>
          )}
          {simWallMs !== null && (
            <span className="text-[#64748B] border-l border-[#E2E6EC] pl-3">DES {simWallMs.toFixed(0)} ms</span>
          )}
        </div>
      </div>

      {/* Expandable Cluster Hardware Drawer */}
      {hwDrawerOpen && (
        <div className="px-4 py-3 border-t border-[#E2E6EC] bg-white grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          {/* GPU Node Spec */}
          <div className="space-y-2 border border-[#E2E6EC] rounded-md p-2.5 bg-[#F7F8FA]/50">
            <div className="font-semibold text-[11px] text-[#111827] uppercase tracking-wider">
              GPU Node Specification (Heterogeneous Host)
            </div>
            <div className="grid grid-cols-3 gap-2">
              <HwNum label="GPUs / Node" value={hardware.gpus_per_node} min={1} max={16} onChange={(v) => onChangeHardware({ gpus_per_node: v })} />
              <HwNum label="GPU HBM (GB)" value={hardware.gpu_hbm_gb} min={16} max={192} step={8} onChange={(v) => onChangeHardware({ gpu_hbm_gb: v })} />
              <HwNum label="Host CPUs/Node" value={hardware.gpu_node_cpu_cores} min={8} max={256} step={8} onChange={(v) => onChangeHardware({ gpu_node_cpu_cores: v })} />
              <HwNum label="Host DRAM (GB)" value={hardware.gpu_node_host_dram_gb} min={64} max={2048} step={64} onChange={(v) => onChangeHardware({ gpu_node_host_dram_gb: v })} />
              <HwNum label="PCIe Agg (GB/s)" value={hardware.pcie_agg_bw_gbps} min={12} max={256} step={4} onChange={(v) => onChangeHardware({ pcie_agg_bw_gbps: v })} />
              <div>
                <label className="block text-[10px] text-[#64748B] mb-0.5">Interconnect</label>
                <select
                  value={hardware.intra_node_interconnect}
                  onChange={(e) => onChangeHardware({ intra_node_interconnect: e.target.value as InterconnectType })}
                  className="w-full bg-white border border-[#D1D5DB] rounded px-1.5 py-1 text-[11px] font-mono text-[#111827]"
                >
                  {(catalog?.interconnects ?? [
                    { id: 'pcie_gen3', label: 'PCIe Gen3 (12.2G/s)' },
                    { id: 'pcie_gen4', label: 'PCIe Gen4 (24.4G/s)' },
                    { id: 'nvlink', label: 'NVLink (150G/s)' },
                  ]).map((ic) => (
                    <option key={ic.id} value={ic.id}>
                      {ic.id}
                    </option>
                  ))}
                </select>
              </div>
              <HwNum label="NIC (Gbps)" value={hardware.gpu_node_nic_gbps} min={10} max={400} step={10} onChange={(v) => onChangeHardware({ gpu_node_nic_gbps: v })} />
            </div>
          </div>

          {/* Pure CPU / Large-Memory Node Spec */}
          <div className="space-y-2 border border-[#E2E6EC] rounded-md p-2.5 bg-[#F7F8FA]/50">
            <div className="font-semibold text-[11px] text-[#111827] uppercase tracking-wider">
              Pure-CPU / Large-Memory Node Pool (ANN, FS, Control, Cache)
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
              <HwNum label="CPU Nodes" value={hardware.num_cpu_nodes} min={1} max={32} onChange={(v) => onChangeHardware({ num_cpu_nodes: v })} />
              <HwNum label="Cores / Node" value={hardware.cpu_node_cores} min={8} max={256} step={8} onChange={(v) => onChangeHardware({ cpu_node_cores: v })} />
              <HwNum label="RAM / Node (GB)" value={hardware.cpu_node_ram_gb} min={32} max={2048} step={32} onChange={(v) => onChangeHardware({ cpu_node_ram_gb: v })} />
              <HwNum label="NIC (Gbps)" value={hardware.cpu_node_nic_gbps} min={10} max={400} step={10} onChange={(v) => onChangeHardware({ cpu_node_nic_gbps: v })} />
            </div>
          </div>
        </div>
      )}
    </header>
  );
};

const HwNum: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
}> = ({ label, value, min, max, step = 1, onChange }) => (
  <div>
    <label className="block text-[10px] text-[#64748B] mb-0.5">{label}</label>
    <input
      type="number"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => {
        const parsed = parseFloat(e.target.value);
        if (!Number.isNaN(parsed)) onChange(Math.max(min, Math.min(max, parsed)));
      }}
      className="w-full bg-white border border-[#D1D5DB] rounded px-1.5 py-1 text-[11px] font-mono tabular-nums text-[#111827]"
    />
  </div>
);
