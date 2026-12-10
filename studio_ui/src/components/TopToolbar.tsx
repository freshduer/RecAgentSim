import { LangToggle } from '../i18n';
import React, { useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronUp,
  Download,
  Gauge,
  GitCompare,
  Loader2,
  Play,
  Plus,
  Server,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react';
import { NumericBox } from './NumericInput';
import type {
  AsyncJobProgress,
  CatalogResponse,
  ClusterHardwareConfig,
  FleetMode,
  GPUModelId,
  GPUNodeGroupConfig,
  InterconnectType,
  PresetScenario,
  Resources4DSummary,
} from '../types';

const GPU_GROUP_DEFAULTS: Record<GPUModelId, { hbm: number; ic: InterconnectType; pcie: number; nic: number }> = {
  'V100S-32GB': { hbm: 32, ic: 'pcie_gen3', pcie: 36, nic: 20 },
  'RTX4090-24GB': { hbm: 24, ic: 'pcie_gen4', pcie: 48, nic: 20 },
  'L40S-48GB': { hbm: 48, ic: 'pcie_gen4', pcie: 48, nic: 100 },
  'A100-80GB': { hbm: 80, ic: 'nvlink', pcie: 64, nic: 100 },
};

interface TopToolbarProps {
  presets: PresetScenario[];
  activePresetId: string | null;
  onSelectPreset: (preset: PresetScenario) => void;
  onRunSim: () => void;
  isSimulating: boolean;
  onRunCapacityProbe: () => void;
  isProbingCapacity: boolean;
  activeJobProgress?: AsyncJobProgress | null;
  compareMode: boolean;
  onToggleCompare: () => void;
  onOpenAutoPlan: () => void;
  onOpenGuide: () => void;
  onExportYaml: () => void;
  hardware: ClusterHardwareConfig;
  catalog: CatalogResponse | null;
  onChangeHardware: (patch: Partial<ClusterHardwareConfig>) => void;
  totalGpus: number;
  isPureRecSys: boolean;
  resources4d: Resources4DSummary | null;
  simWallMs: number | null;
}

export const TopToolbar: React.FC<TopToolbarProps> = ({
  presets,
  activePresetId,
  onSelectPreset,
  onRunSim,
  isSimulating,
  onRunCapacityProbe,
  isProbingCapacity,
  activeJobProgress,
  compareMode,
  onToggleCompare,
  onOpenAutoPlan,
  onOpenGuide,
  onExportYaml,
  hardware,
  catalog,
  onChangeHardware,
  totalGpus,
  isPureRecSys,
  resources4d,
  simWallMs,
}) => {
  const [hwDrawerOpen, setHwDrawerOpen] = useState(false);

  const fleetMode: FleetMode = hardware.fleet_mode ?? 'fixed_fleet';
  const fp = resources4d?.cluster_footprint;
  const nGpuNodes =
    fleetMode === 'fixed_fleet' && hardware.num_gpu_nodes !== undefined && hardware.num_gpu_nodes !== null
      ? hardware.num_gpu_nodes
      : fp?.num_gpu_nodes ?? (totalGpus > 0 ? Math.ceil(totalGpus / Math.max(1, hardware.gpus_per_node)) : 0);
  const nCpuNodes = fp?.num_cpu_nodes ?? hardware.num_cpu_nodes;
  const provisionedGpus = fp?.provisioned_gpus ?? nGpuNodes * hardware.gpus_per_node;
  const totalCpuCores = fp?.total_cpu_cores ?? nGpuNodes * hardware.gpu_node_cpu_cores + nCpuNodes * hardware.cpu_node_cores;
  const totalHostDram = fp?.total_host_dram_gb ?? nGpuNodes * hardware.gpu_node_host_dram_gb + nCpuNodes * hardware.cpu_node_ram_gb;
  const hourlyCost = fp?.total_hourly_usd ?? null;

  const gpuDramOom = resources4d?.gpu_host_dram_oom ?? false;
  const cpuDramOom = resources4d?.cpu_host_dram_oom ?? false;
  const localOom = resources4d?.local_node_oom ?? false;
  const schedulable = resources4d?.schedulable ?? true;
  const shortfalls = resources4d?.resource_shortfalls ?? [];
  const cpuOversub =
    (resources4d?.cpu_node_cpu_oversub_ratio ?? 0) > 1.0 || (resources4d?.gpu_node_cpu_oversub_ratio ?? 0) > 1.0;
  const physicalNodes = resources4d?.physical_nodes ?? [];

  return (
    <header className="shrink-0 border-b border-[#E2E6EC] bg-white z-20 flex flex-col">
      {/* Row 1: Brand + Preset Selector + Primary Actions */}
      <div className="h-12 px-3.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-semibold text-[15px] tracking-tight text-[#111827] whitespace-nowrap">
            RecAgentSim Studio
          </span>
          <span className="text-[12px] font-mono tabular-nums px-1.5 py-0.5 rounded bg-[#F7F8FA] text-[#475569] border border-[#E2E6EC] whitespace-nowrap">
            v3.0 · Perf-First
          </span>
          {isPureRecSys && (
            <span className="hidden xl:inline text-[12px] font-mono px-1.5 py-0.5 rounded bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE] whitespace-nowrap">
              0-LLM RecSys
            </span>
          )}
        </div>

        {/* Preset dropdown */}
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="hidden xl:inline text-[12px] font-medium uppercase tracking-wider text-[#64748B]">
            Preset
          </span>
          <select
            value={activePresetId ?? ''}
            onChange={(e) => {
              const found = presets.find((p) => p.id === e.target.value);
              if (found) onSelectPreset(found);
            }}
            className="max-w-[340px] bg-white border border-[#D1D5DB] rounded-md px-2 py-1 text-[13px] text-[#111827] focus:outline-none focus:border-[#1D4ED8]"
          >
            <option value="" disabled>
              Custom Pipeline (Edited DAG)
            </option>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.title}
              </option>
            ))}
          </select>
        </div>

        {/* Actions */}
        <div className="flex items-center gap-1.5 shrink-0">
          <LangToggle />
          <button
            type="button"
            onClick={() => setHwDrawerOpen((v) => !v)}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-[13px] font-medium border transition-colors ${
              hwDrawerOpen
                ? 'bg-[#F7F8FA] border-[#1D4ED8] text-[#1D4ED8]'
                : !schedulable || localOom
                  ? 'bg-[#FEF2F2] border-[#FECACA] text-[#B91C1C]'
                  : 'bg-white border-[#E2E6EC] text-[#334155] hover:bg-[#F7F8FA]'
            }`}
            title="Configure Physical GPU/CPU Fleet & inspect Per-Node 4D Packing"
          >
            <Server className="w-3.5 h-3.5" />
            <span>Fleet & Nodes</span>
            {hwDrawerOpen ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          </button>

          <button
            type="button"
            onClick={onToggleCompare}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-[13px] font-medium border transition-colors ${
              compareMode
                ? 'bg-[#EFF6FF] border-[#1D4ED8] text-[#1D4ED8]'
                : 'bg-white border-[#E2E6EC] text-[#334155] hover:bg-[#F7F8FA]'
            }`}
          >
            <GitCompare className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">A/B</span>
          </button>

          <button
            type="button"
            onClick={onOpenAutoPlan}
            className="flex items-center gap-1 px-2 py-1 rounded-md text-[13px] font-medium bg-white hover:bg-[#F7F8FA] border border-[#E2E6EC] text-[#111827] transition-colors"
            title="Right-Size Current DAG for Target QPS or search 4D Grid Auto-Planner"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-[#475569]" />
            <span>Right-Size</span>
          </button>

          <button
            type="button"
            onClick={onOpenGuide}
            className="flex items-center gap-1 px-2 py-1 rounded-md text-[13px] font-medium bg-white hover:bg-[#F7F8FA] border border-[#E2E6EC] text-[#334155]"
            title="Open Studio UI Guide & Step-by-Step Tutorial"
          >
            <BookOpen className="w-3.5 h-3.5 text-[#475569]" />
            <span className="hidden xl:inline">Guide</span>
          </button>

          <button
            type="button"
            onClick={onExportYaml}
            className="flex items-center gap-1 px-2 py-1 rounded-md text-[13px] font-medium bg-white hover:bg-[#F7F8FA] border border-[#E2E6EC] text-[#334155]"
            title="Export v3.0 topology YAML"
          >
            <Download className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={onRunCapacityProbe}
            disabled={isProbingCapacity || isSimulating}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[13px] font-medium bg-[#EFF6FF] hover:bg-[#DBEAFE] disabled:opacity-60 border border-[#BFDBFE] text-[#1D4ED8] transition-colors"
            title="Gradually raise the offered QPS on the current topology until p99 latency exceeds the SLA. Reports the highest QPS that still meets the SLA (max sustainable throughput), the load-latency curve, and the top bottlenecks."
          >
            {isProbingCapacity ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Gauge className="w-3.5 h-3.5" />
            )}
            <span>{isProbingCapacity ? 'Probing...' : 'Find Max Capacity'}</span>
          </button>

          <button
            type="button"
            onClick={onRunSim}
            disabled={isSimulating || isProbingCapacity}
            className="flex items-center gap-1.5 px-3 py-1 rounded-md text-[13px] font-medium bg-[#18181B] hover:bg-[#27272A] disabled:bg-[#52525B] text-white transition-colors"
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

      {/* Row 2: Physical-Node-First 4D Resource Ribbon */}
      <div className="px-3.5 py-1 border-t border-[#E2E6EC] bg-[#F7F8FA] flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[13px] font-mono tabular-nums text-[#475569]">
        <div className="flex flex-wrap items-center gap-x-3.5 gap-y-0.5">
          <span>
            <span className="text-[#64748B]">Fleet </span>
            <b className={!schedulable ? 'text-[#B91C1C]' : 'text-[#111827]'}>
              {nGpuNodes}G + {nCpuNodes}C
            </b>
            <span className="text-[#94A3B8]">
              {' '}
              ({fleetMode === 'fixed_fleet' ? 'Fixed' : 'Auto'})
            </span>
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">GPUs </span>
            <b className={totalGpus > provisionedGpus ? 'text-[#B91C1C]' : 'text-[#111827]'}>
              {fp?.total_gpus ?? totalGpus}/{provisionedGpus}
            </b>
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">CPUs </span>
            <b className={cpuOversub ? 'text-[#B91C1C]' : 'text-[#111827]'}>
              {resources4d
                ? `${resources4d.gpu_node_cpu_allocated + resources4d.cpu_node_cpu_allocated}/${totalCpuCores}c`
                : `${totalCpuCores}c`}
            </b>
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">Host DRAM </span>
            <b className={gpuDramOom || cpuDramOom || localOom ? 'text-[#B91C1C]' : 'text-[#111827]'}>
              {resources4d
                ? `${(resources4d.gpu_node_dram_used_gb + resources4d.cpu_node_dram_used_gb).toFixed(0)}/${totalHostDram.toFixed(0)}G`
                : `${totalHostDram.toFixed(0)}G`}
            </b>
          </span>
          <span className="border-l border-[#E2E6EC] pl-3">
            <span className="text-[#64748B]">NIC </span>
            <b className={(resources4d?.nic_utilization_pct ?? 0) >= 75 ? 'text-[#B45309]' : 'text-[#111827]'}>
              {hardware.gpu_node_nic_gbps}G
            </b>
            {resources4d && <span className="text-[#64748B]"> ({resources4d.nic_utilization_pct.toFixed(1)}%)</span>}
          </span>
          {!schedulable && (
            <span className="border-l border-[#E2E6EC] pl-3 text-[#B91C1C] font-semibold">
              UNSCHEDULABLE ({shortfalls.length} shortfall{shortfalls.length !== 1 ? 's' : ''})
            </span>
          )}
        </div>

        <div className="flex items-center gap-3">
          {resources4d?.heterogeneous_gpu_pool && (
            <span className="px-1.5 py-0.5 rounded bg-[#EFF6FF] border border-[#BFDBFE] text-[#1D4ED8] text-[12px]">
              Hetero GPU
            </span>
          )}
          {hourlyCost !== null && (
            <span>
              <span className="text-[#64748B]">TCO </span>
              <b className="text-[#111827]">${hourlyCost.toFixed(2)}/hr</b>
            </span>
          )}
          {simWallMs !== null && (
            <span className="text-[#64748B] border-l border-[#E2E6EC] pl-3">DES {simWallMs.toFixed(0)} ms</span>
          )}
        </div>
      </div>

      {/* Live Progress & ETA Ribbon for Simulation / Capacity Probe */}
      {(isSimulating || isProbingCapacity) && (
        <div className="px-3.5 py-1.5 border-t border-[#BFDBFE] bg-[#EFF6FF] flex flex-col gap-1">
          <div className="flex items-center justify-between gap-2 text-[13px] font-mono text-[#1E3A8A]">
            <div className="flex items-center gap-2 min-w-0">
              <Loader2 className="w-3 h-3 animate-spin text-[#1D4ED8] shrink-0" />
              <span className="font-semibold shrink-0">
                {isProbingCapacity ? 'Capacity Probe' : 'Simulation'}
              </span>
              <span className="truncate text-[#1D4ED8]">
                {activeJobProgress?.phase ?? (isProbingCapacity ? 'Probing load curve...' : 'Running discrete-event simulation...')}
              </span>
              {activeJobProgress?.latest_qps != null && (
                <span className="text-[12px] px-1.5 py-0.5 rounded bg-white border border-[#BFDBFE] text-[#1E40AF] shrink-0">
                  Last: {activeJobProgress.latest_qps.toFixed(1)} QPS → {activeJobProgress.latest_p99_ms?.toFixed(0)}ms{' '}
                  {activeJobProgress.latest_meets_sla ? '✓' : '✗'}
                </span>
              )}
            </div>
            <div className="flex items-center gap-3 shrink-0 tabular-nums text-[12px]">
              {activeJobProgress && (
                <>
                  <span>
                    {activeJobProgress.kind === 'capacity_probe'
                      ? `${activeJobProgress.completed_steps}/${activeJobProgress.total_steps} pts (${activeJobProgress.remaining_steps} left)`
                      : `${activeJobProgress.progress_pct.toFixed(0)}%`}
                  </span>
                  <span>elapsed {(activeJobProgress.elapsed_ms / 1000).toFixed(1)}s</span>
                  <span className="font-semibold text-[#1D4ED8]">
                    ETA ~{Math.max(0.2, activeJobProgress.eta_ms / 1000).toFixed(1)}s
                  </span>
                </>
              )}
            </div>
          </div>
          <div className="h-1.5 w-full rounded-full bg-[#DBEAFE] overflow-hidden">
            <div
              className="h-full bg-[#1D4ED8] transition-all duration-200"
              style={{ width: `${Math.max(6, Math.min(100, activeJobProgress?.progress_pct ?? 12))}%` }}
            />
          </div>
        </div>
      )}

      {/* Expandable Physical Fleet Hardware & Per-Node 4D Packing Drawer */}
      {hwDrawerOpen && (
        <div className="px-4 py-3 border-t border-[#E2E6EC] bg-white space-y-3 text-[13px] max-h-[58vh] overflow-y-auto">
          {/* Fleet Mode Banner */}
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#E2E6EC]">
            <div className="flex items-center gap-2">
              <span className="text-[13px] font-semibold text-[#111827]">Fleet Capacity Mode:</span>
              <div className="flex items-center bg-[#F7F8FA] border border-[#E2E6EC] rounded p-0.5 text-[13px]">
                <button
                  type="button"
                  onClick={() => onChangeHardware({ fleet_mode: 'fixed_fleet', num_gpu_nodes: nGpuNodes })}
                  className={`px-2 py-0.5 rounded font-medium ${
                    fleetMode === 'fixed_fleet' ? 'bg-[#18181B] text-white' : 'text-[#475569]'
                  }`}
                >
                  Fixed Fleet (Strict)
                </button>
                <button
                  type="button"
                  onClick={() => onChangeHardware({ fleet_mode: 'auto_provision' })}
                  className={`px-2 py-0.5 rounded font-medium ${
                    fleetMode === 'auto_provision' ? 'bg-[#18181B] text-white' : 'text-[#475569]'
                  }`}
                >
                  Auto-Provision
                </button>
              </div>
            </div>
            <span className="text-[12px] text-[#64748B]">
              {fleetMode === 'fixed_fleet'
                ? 'Strict node capacity: never silently spawns machines; reports exact GPU/CPU/RAM shortfalls.'
                : 'Automatically scales GPU nodes to fit requested replicas.'}
            </span>
          </div>

          {!schedulable && shortfalls.length > 0 && (
            <div className="p-2.5 rounded-md bg-[#FEF2F2] border border-[#FECACA] space-y-1">
              <div className="text-[13px] font-semibold text-[#991B1B]">
                Fixed Fleet Capacity Shortfalls (Schedulable = False)
              </div>
              {shortfalls.map((sf, idx) => (
                <div key={idx} className="text-[13px] font-mono text-[#B91C1C]">
                  • {sf.message}
                </div>
              ))}
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* GPU Node Spec */}
            <div className="space-y-2 border border-[#E2E6EC] rounded-md p-2.5 bg-[#F7F8FA]/50">
              <div className="font-semibold text-[13px] text-[#111827] uppercase tracking-wider">
                Physical GPU Nodes (GPU + Host CPU + Host DRAM)
              </div>
              <div className="grid grid-cols-4 gap-2">
                <HwNum
                  label="GPU Nodes"
                  value={nGpuNodes}
                  min={0}
                  max={64}
                  disabled={fleetMode === 'auto_provision'}
                  onChange={(v) => onChangeHardware({ fleet_mode: 'fixed_fleet', num_gpu_nodes: v })}
                />
                <HwNum label="GPUs / Node" value={hardware.gpus_per_node} min={1} max={16} onChange={(v) => onChangeHardware({ gpus_per_node: v })} />
                <HwNum label="GPU HBM (GB)" value={hardware.gpu_hbm_gb} min={16} max={192} step={8} onChange={(v) => onChangeHardware({ gpu_hbm_gb: v })} />
                <HwNum label="Host CPUs" value={hardware.gpu_node_cpu_cores} min={8} max={256} step={8} onChange={(v) => onChangeHardware({ gpu_node_cpu_cores: v })} />
                <HwNum label="Host DRAM (G)" value={hardware.gpu_node_host_dram_gb} min={64} max={2048} step={64} onChange={(v) => onChangeHardware({ gpu_node_host_dram_gb: v })} />
                <HwNum label="PCIe Agg (G/s)" value={hardware.pcie_agg_bw_gbps} min={12} max={256} step={4} onChange={(v) => onChangeHardware({ pcie_agg_bw_gbps: v })} />
                <div>
                  <label className="block text-[12px] text-[#64748B] mb-0.5">Interconnect</label>
                  <select
                    value={hardware.intra_node_interconnect}
                    onChange={(e) => onChangeHardware({ intra_node_interconnect: e.target.value as InterconnectType })}
                    className="w-full bg-white border border-[#D1D5DB] rounded px-1.5 py-1 text-[13px] font-mono text-[#111827]"
                  >
                    {(catalog?.interconnects ?? [
                      { id: 'pcie_gen3', label: 'PCIe Gen3' },
                      { id: 'pcie_gen4', label: 'PCIe Gen4' },
                      { id: 'nvlink', label: 'NVLink' },
                    ]).map((ic) => (
                      <option key={ic.id} value={ic.id}>
                        {ic.id}
                      </option>
                    ))}
                  </select>
                </div>
                <HwNum label="NIC (Gbps)" value={hardware.gpu_node_nic_gbps} min={10} max={400} step={10} onChange={(v) => onChangeHardware({ gpu_node_nic_gbps: v })} />
              </div>
              <div className="text-[12px] text-[#64748B]">
                GPU nodes can also run colocated CPU services (ANN / Feature Store / Control Plane) using idle host CPUs & Host DRAM.
              </div>
            </div>

            {/* Pure CPU / Large-Memory Node Spec */}
            <div className="space-y-2 border border-[#E2E6EC] rounded-md p-2.5 bg-[#F7F8FA]/50">
              <div className="font-semibold text-[13px] text-[#111827] uppercase tracking-wider">
                Physical Pure-CPU Nodes (0 Allowed → Colocate on GPU Nodes)
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                <HwNum label="CPU Nodes" value={hardware.num_cpu_nodes} min={0} max={32} onChange={(v) => onChangeHardware({ num_cpu_nodes: v })} />
                <HwNum label="Cores / Node" value={hardware.cpu_node_cores} min={8} max={256} step={8} onChange={(v) => onChangeHardware({ cpu_node_cores: v })} />
                <HwNum label="RAM / Node (G)" value={hardware.cpu_node_ram_gb} min={32} max={2048} step={32} onChange={(v) => onChangeHardware({ cpu_node_ram_gb: v })} />
                <HwNum label="NIC (Gbps)" value={hardware.cpu_node_nic_gbps} min={10} max={400} step={10} onChange={(v) => onChangeHardware({ cpu_node_nic_gbps: v })} />
              </div>
              <div className="text-[12px] text-[#64748B]">
                Set CPU Nodes = 0 to run all recall, feature store, and cache services directly on GPU hosts&apos; spare CPU &amp; DRAM.
              </div>
            </div>
          </div>

          {/* Heterogeneous GPU Node Groups Editor */}
          <div className="border border-[#E2E6EC] rounded-md p-2.5 bg-[#F8FAFC] space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="font-semibold text-[13px] text-[#111827] uppercase tracking-wider">
                  Heterogeneous GPU Node Groups (Optional · Mix A100 / L40S / RTX 4090 / V100S)
                </div>
                <div className="text-[12px] text-[#64748B]">
                  Add multiple GPU node groups to model mixed-GPU clusters or deploy ONE model across heterogeneous GPUs.
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  const cur = hardware.gpu_node_groups ?? [];
                  const nextType: GPUModelId =
                    cur.length === 0 ? 'V100S-32GB' : cur.length === 1 ? 'RTX4090-24GB' : cur.length === 2 ? 'A100-80GB' : 'L40S-48GB';
                  const d = GPU_GROUP_DEFAULTS[nextType];
                  const nextGroup: GPUNodeGroupConfig = {
                    group_id: `gpu_group_${cur.length}`,
                    gpu_type: nextType,
                    num_nodes: 1,
                    gpus_per_node: nextType === 'V100S-32GB' ? 4 : 2,
                    gpu_hbm_gb: d.hbm,
                    cpu_cores_per_node: 64,
                    host_dram_gb_per_node: 512,
                    pcie_agg_bw_gbps: d.pcie,
                    intra_node_interconnect: d.ic,
                    nic_gbps: d.nic,
                  };
                  onChangeHardware({ fleet_mode: 'fixed_fleet', gpu_node_groups: [...cur, nextGroup] });
                }}
                className="flex items-center gap-1 px-2 py-1 rounded text-[13px] font-medium bg-white border border-[#D1D5DB] text-[#111827] hover:bg-[#18181B] hover:text-white shrink-0"
              >
                <Plus className="w-3 h-3" />
                Add GPU Group
              </button>
            </div>
            {(hardware.gpu_node_groups ?? []).length > 0 && (
              <div className="space-y-1.5">
                {(hardware.gpu_node_groups ?? []).map((grp, gIdx) => (
                  <div
                    key={`${grp.group_id}-${gIdx}`}
                    className="grid grid-cols-12 gap-1.5 items-center bg-white border border-[#E2E6EC] rounded px-2 py-1.5 text-[13px]"
                  >
                    <select
                      value={grp.gpu_type}
                      onChange={(e) => {
                        const gt = e.target.value as GPUModelId;
                        const d = GPU_GROUP_DEFAULTS[gt];
                        const next = [...(hardware.gpu_node_groups ?? [])];
                        next[gIdx] = { ...grp, gpu_type: gt, gpu_hbm_gb: d.hbm, intra_node_interconnect: d.ic, pcie_agg_bw_gbps: d.pcie, nic_gbps: d.nic };
                        onChangeHardware({ gpu_node_groups: next });
                      }}
                      className="col-span-3 bg-white border border-[#D1D5DB] rounded px-1.5 py-1 font-mono text-[13px]"
                    >
                      <option value="V100S-32GB">V100S-32GB</option>
                      <option value="RTX4090-24GB">RTX4090-24GB</option>
                      <option value="L40S-48GB">L40S-48GB</option>
                      <option value="A100-80GB">A100-80GB</option>
                    </select>
                    <div className="col-span-2 flex items-center gap-1">
                      <span className="text-[12px] text-[#64748B]">Nodes</span>
                      <NumericBox
                        value={grp.num_nodes}
                        min={0}
                        max={32}
                        integer
                        className="w-14"
                        onChange={(v) => {
                          const next = [...(hardware.gpu_node_groups ?? [])];
                          next[gIdx] = { ...grp, num_nodes: v };
                          onChangeHardware({ gpu_node_groups: next });
                        }}
                      />
                    </div>
                    <div className="col-span-2 flex items-center gap-1">
                      <span className="text-[12px] text-[#64748B]">GPUs/n</span>
                      <NumericBox
                        value={grp.gpus_per_node}
                        min={1}
                        max={16}
                        integer
                        className="w-14"
                        onChange={(v) => {
                          const next = [...(hardware.gpu_node_groups ?? [])];
                          next[gIdx] = { ...grp, gpus_per_node: v };
                          onChangeHardware({ gpu_node_groups: next });
                        }}
                      />
                    </div>
                    <div className="col-span-2 flex items-center gap-1">
                      <span className="text-[12px] text-[#64748B]">HBM</span>
                      <NumericBox
                        value={grp.gpu_hbm_gb}
                        min={16}
                        max={192}
                        step={8}
                        integer
                        className="w-14"
                        onChange={(v) => {
                          const next = [...(hardware.gpu_node_groups ?? [])];
                          next[gIdx] = { ...grp, gpu_hbm_gb: v };
                          onChangeHardware({ gpu_node_groups: next });
                        }}
                      />
                    </div>
                    <div className="col-span-2 font-mono text-[12px] text-[#475569] truncate">
                      {grp.num_nodes * grp.gpus_per_node} GPUs · {grp.intra_node_interconnect}
                    </div>
                    <div className="col-span-1 flex justify-end">
                      <button
                        type="button"
                        onClick={() => {
                          const next = (hardware.gpu_node_groups ?? []).filter((_, i) => i !== gIdx);
                          onChangeHardware({ gpu_node_groups: next });
                        }}
                        className="p-1 text-[#94A3B8] hover:text-[#B91C1C]"
                        title="Remove GPU group"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Per-Node Physical 4D Packing Table */}
          {physicalNodes.length > 0 && (
            <div className="border border-[#E2E6EC] rounded-md overflow-hidden">
              <div className="px-2.5 py-1.5 bg-[#F7F8FA] border-b border-[#E2E6EC] flex items-center justify-between">
                <span className="font-semibold text-[13px] text-[#111827] uppercase tracking-wider">
                  Per-Node Physical 4D Resource Packing (GPU / CPU / RAM / NIC)
                </span>
                <span className="text-[12px] font-mono text-[#64748B]">
                  {physicalNodes.length} physical hosts
                </span>
              </div>
              <table className="w-full text-left text-[13px] font-mono tabular-nums">
                <thead className="bg-white text-[12px] text-[#64748B] border-b border-[#E2E6EC]">
                  <tr>
                    <th className="px-2.5 py-1">Host</th>
                    <th className="px-2 py-1 w-[105px]">GPU</th>
                    <th className="px-2 py-1 w-[115px]">CPU Cores</th>
                    <th className="px-2 py-1 w-[125px]">Host RAM</th>
                    <th className="px-2 py-1 w-[90px]">NIC</th>
                    <th className="px-2 py-1">Status</th>
                    <th className="px-2.5 py-1 font-sans">Resident Services</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E6EC]">
                  {physicalNodes.map((pn) => {
                    const gpuPct = pn.gpus_capacity > 0 ? (pn.gpus_used / pn.gpus_capacity) * 100 : 0;
                    const cpuPct = pn.cpu_oversub_ratio * 100;
                    const ramPct = (pn.dram_used_gb / Math.max(1, pn.dram_capacity_gb)) * 100;
                    const nicPct = pn.nic_util_pct ?? 0;
                    const gpuOver = pn.gpus_used > pn.gpus_capacity;
                    return (
                      <tr key={pn.node_id} className={pn.dram_oom || gpuOver ? 'bg-[#FEF2F2]' : 'bg-white'}>
                        <td className="px-2.5 py-1.5 font-semibold text-[#111827]">
                          <div>{pn.node_id}</div>
                          {pn.node_type === 'gpu' && pn.gpu_type && (
                            <div className="text-[11px] font-normal text-[#1D4ED8]">{pn.gpu_type}</div>
                          )}
                        </td>
                        <td className="px-2 py-1.5">
                          {pn.node_type === 'gpu' ? (
                            <MiniBar label={`${pn.gpus_used}/${pn.gpus_capacity}`} pct={gpuPct} alert={gpuOver} />
                          ) : (
                            <span className="text-[#94A3B8]">—</span>
                          )}
                        </td>
                        <td className="px-2 py-1.5">
                          <MiniBar label={`${pn.cpu_cores_used}/${pn.cpu_cores_capacity}c`} pct={cpuPct} alert={cpuPct > 100} />
                        </td>
                        <td className="px-2 py-1.5">
                          <MiniBar label={`${pn.dram_used_gb.toFixed(0)}/${pn.dram_capacity_gb.toFixed(0)}G`} pct={ramPct} alert={pn.dram_oom} />
                        </td>
                        <td className="px-2 py-1.5">
                          <MiniBar label={`${nicPct.toFixed(0)}%`} pct={nicPct} alert={nicPct >= 75} />
                        </td>
                        <td className="px-2 py-1.5">
                          {gpuOver ? (
                            <span className="text-[#B91C1C] font-semibold">GPU OVR</span>
                          ) : pn.dram_oom ? (
                            <span className="text-[#B91C1C] font-semibold">RAM OOM</span>
                          ) : cpuPct > 100 ? (
                            <span className="text-[#B45309] font-semibold">CPU SAT</span>
                          ) : (
                            <span className="text-[#15803D]">OK</span>
                          )}
                        </td>
                        <td className="px-2.5 py-1.5 font-sans text-[12px] text-[#475569] truncate max-w-[260px]">
                          {pn.assigned_instances.length > 0 ? pn.assigned_instances.join(', ') : '(idle)'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </header>
  );
};

const MiniBar: React.FC<{ label: string; pct: number; alert?: boolean }> = ({ label, pct, alert }) => {
  const clamped = Math.max(0, Math.min(100, pct));
  const color = alert || pct > 100 ? 'bg-[#B91C1C]' : pct >= 80 ? 'bg-[#B45309]' : 'bg-[#334155]';
  return (
    <div className="space-y-0.5">
      <div className={`text-[12px] leading-none ${alert ? 'text-[#B91C1C] font-semibold' : 'text-[#334155]'}`}>{label}</div>
      <div className="h-1 w-full rounded-sm bg-[#E2E6EC] overflow-hidden">
        <div className={`h-full ${color}`} style={{ width: `${clamped}%` }} />
      </div>
    </div>
  );
};

const HwNum: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  onChange: (v: number) => void;
}> = ({ label, value, min, max, step = 1, disabled, onChange }) => (
  <div>
    <label className="block text-[12px] text-[#64748B] mb-0.5">{label}</label>
    <NumericBox
      value={value}
      min={min}
      max={max}
      step={step}
      integer
      disabled={disabled}
      ariaLabel={label}
      className="w-full"
      onChange={onChange}
    />
  </div>
);
