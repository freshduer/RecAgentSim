import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchCatalog, fetchPresets, runComparison, runSimulation } from './api';
import { AutoPlannerModal } from './components/AutoPlannerModal';
import { BlueprintCanvas } from './components/BlueprintCanvas';
import { BottomDiagnostics } from './components/BottomDiagnostics';
import { LeftSidebar } from './components/LeftSidebar';
import { RightInspector } from './components/RightInspector';
import { TopToolbar } from './components/TopToolbar';
import type {
  BlueprintConfig,
  CatalogResponse,
  CompareDeltas,
  NodeKind,
  PresetScenario,
  SimulationResponse,
  WorkloadConfig,
} from './types';

const FALLBACK_BLUEPRINT: BlueprintConfig = {
  name: '16-GPU Optimal GR + Turn-2 Early-Exit',
  cluster_mode: 'dual_mode_shared',
  llm_model: 'Qwen2.5-3B-Instruct',
  gpu_type: 'V100S-32GB',
  num_llm_replicas: 10,
  num_ann_replicas: 2,
  num_dlrm_replicas: 2,
  num_gr_replicas: 4,
  cpu_nodes: 2,
  gr_enabled: true,
  routing_policy: 'gr_only',
  adaptive_gr_fraction: 0.5,
  gr_beam_width: 16,
  kv_policy: 'dram_offload',
  dram_offload_gb: 64.0,
  max_num_seqs: 32,
  early_exit_turn_cap: 2,
  orchestrator_protocol: 'grpc',
  enable_prefix_caching: false,
  enable_staleness_expiry: true,
  be_staleness_deadline_ms: 5000.0,
  warm_cache_fraction: 0.82,
  feed_ttl_seconds: 300.0,
  dlrm_max_batch_size: 32,
  context_token_scale: 1.0,
  min_prompt_tokens: 0,
  decode_token_scale: 1.0,
  shared_system_prefix_tokens: 0,
};

const FALLBACK_WORKLOAD: WorkloadConfig = {
  lc_qps: 16.0,
  feed_qps: 128.0,
  burst_multiplier: 1.0,
  drift_churn_rate_per_min: 12.0,
  sla_lc_e2e_p99_ms: 6000.0,
  sla_lc_ttft_p99_ms: 500.0,
  sla_feed_e2e_p99_ms: 100.0,
  duration_seconds: 25.0,
  warmup_seconds: 5.0,
  active_user_pool: 4000,
  seed: 42,
};

export default function App() {
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [presets, setPresets] = useState<PresetScenario[]>([]);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  const [blueprint, setBlueprint] = useState<BlueprintConfig>(FALLBACK_BLUEPRINT);
  const [baselineBlueprint, setBaselineBlueprint] = useState<BlueprintConfig>({
    ...FALLBACK_BLUEPRINT,
    name: '16-GPU ANN-Only Baseline',
    num_llm_replicas: 14,
    num_gr_replicas: 0,
    gr_enabled: false,
    routing_policy: 'ann_only',
    early_exit_turn_cap: null,
  });
  const [workload, setWorkload] = useState<WorkloadConfig>(FALLBACK_WORKLOAD);
  const [selectedNode, setSelectedNode] = useState<NodeKind>('small_llm_pool');

  const [compareMode, setCompareMode] = useState<boolean>(false);
  const [autoPlanOpen, setAutoPlanOpen] = useState<boolean>(false);

  const [simResult, setSimResult] = useState<SimulationResponse | null>(null);
  const [baselineResult, setBaselineResult] = useState<SimulationResponse | null>(null);
  const [deltas, setDeltas] = useState<CompareDeltas | null>(null);
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const activePresetRef = useRef<PresetScenario | null>(null);

  const executeSim = useCallback(
    async (
      bp: BlueprintConfig,
      wl: WorkloadConfig,
      useCompare: boolean,
      baseBp: BlueprintConfig,
    ) => {
      setIsSimulating(true);
      setErrorBanner(null);
      try {
        if (useCompare) {
          const res = await runComparison(baseBp, bp, wl);
          setSimResult(res.candidate);
          setBaselineResult(res.baseline);
          setDeltas(res.deltas);
        } else {
          const res = await runSimulation(bp, wl);
          setSimResult(res);
          setBaselineResult(null);
          setDeltas(null);
        }
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : String(e));
      } finally {
        setIsSimulating(false);
      }
    },
    [],
  );

  // Initial boot: fetch catalog + presets, load first preset and run real simulation
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const [cat, ps] = await Promise.all([fetchCatalog(), fetchPresets()]);
        if (!mounted) return;
        setCatalog(cat);
        setPresets(ps);
        if (ps.length > 0) {
          const p0 = ps[0];
          activePresetRef.current = p0;
          setActivePresetId(p0.id);
          setBlueprint(p0.blueprint);
          setBaselineBlueprint(p0.compare_blueprint);
          setWorkload(p0.workload);
          await executeSim(p0.blueprint, p0.workload, false, p0.compare_blueprint);
        }
      } catch (e) {
        if (mounted) {
          setErrorBanner(e instanceof Error ? e.message : String(e));
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, [executeSim]);

  const handleSelectPreset = useCallback(
    (preset: PresetScenario) => {
      activePresetRef.current = preset;
      setActivePresetId(preset.id);
      setBlueprint(preset.blueprint);
      setBaselineBlueprint(preset.compare_blueprint);
      setWorkload(preset.workload);
      // Automatically turn on A/B compare for Storm & 7B Cliff presets to showcase deltas!
      const autoCompare =
        preset.id === 'preset_flash_sale_storm' || preset.id === 'preset_7b_hbm_cliff'
          ? true
          : compareMode;
      setCompareMode(autoCompare);
      void executeSim(preset.blueprint, preset.workload, autoCompare, preset.compare_blueprint);
    },
    [compareMode, executeSim],
  );

  const handleChangeBlueprint = useCallback((patch: Partial<BlueprintConfig>) => {
    setBlueprint((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleChangeWorkload = useCallback((patch: Partial<WorkloadConfig>) => {
    setWorkload((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleToggleGr = useCallback(() => {
    setBlueprint((prev) => {
      const nextOn = !(prev.gr_enabled && prev.num_gr_replicas > 0 && prev.routing_policy !== 'ann_only');
      return {
        ...prev,
        gr_enabled: nextOn,
        num_gr_replicas: nextOn ? Math.max(2, prev.num_gr_replicas) : 0,
        routing_policy: nextOn
          ? prev.routing_policy === 'ann_only'
            ? 'adaptive'
            : prev.routing_policy
          : 'ann_only',
      };
    });
  }, []);

  const handleDropComponent = useCallback((kind: NodeKind) => {
    setSelectedNode(kind);
    if (kind === 'gr_onerec') {
      setBlueprint((prev) => ({
        ...prev,
        gr_enabled: true,
        num_gr_replicas: Math.max(2, prev.num_gr_replicas),
        routing_policy: prev.routing_policy === 'ann_only' ? 'adaptive' : prev.routing_policy,
      }));
    } else if (kind === 'small_llm_pool') {
      setBlueprint((prev) => ({ ...prev, num_llm_replicas: Math.min(48, prev.num_llm_replicas + 1) }));
    } else if (kind === 'dlrm_ranker') {
      setBlueprint((prev) => ({ ...prev, num_dlrm_replicas: Math.min(16, prev.num_dlrm_replicas + 1) }));
    } else if (kind === 'ann_search') {
      setBlueprint((prev) => ({ ...prev, num_ann_replicas: Math.min(16, prev.num_ann_replicas + 1) }));
    }
  }, []);

  const handleToggleCompare = useCallback(() => {
    setCompareMode((prev) => {
      const next = !prev;
      void executeSim(blueprint, workload, next, baselineBlueprint);
      return next;
    });
  }, [baselineBlueprint, blueprint, executeSim, workload]);

  const handleChangeBaselinePreset = useCallback(
    (variant: 'preset' | 'no_gr' | 'naive_colocate' | 'lru_recompute' | 'http_json') => {
      let nextBase: BlueprintConfig;
      if (variant === 'preset' && activePresetRef.current) {
        nextBase = activePresetRef.current.compare_blueprint;
      } else if (variant === 'no_gr') {
        const freed = blueprint.gr_enabled ? blueprint.num_gr_replicas : 0;
        nextBase = {
          ...blueprint,
          name: 'Baseline: GR Disabled (ANN-Only)',
          gr_enabled: false,
          num_gr_replicas: 0,
          num_llm_replicas: blueprint.num_llm_replicas + freed,
          routing_policy: 'ann_only',
        };
      } else if (variant === 'naive_colocate') {
        nextBase = {
          ...blueprint,
          name: 'Baseline: Naive-Colocate FIFO',
          cluster_mode: 'naive_colocate',
          enable_staleness_expiry: false,
        };
      } else if (variant === 'lru_recompute') {
        nextBase = {
          ...blueprint,
          name: 'Baseline: LRU-Recompute KV',
          kv_policy: 'lru_recompute',
        };
      } else {
        nextBase = {
          ...blueprint,
          name: 'Baseline: HTTP/1.1 + JSON',
          orchestrator_protocol: 'http_json',
        };
      }
      setBaselineBlueprint(nextBase);
      void executeSim(blueprint, workload, true, nextBase);
    },
    [blueprint, executeSim, workload],
  );

  const handleExportYaml = useCallback(() => {
    const content = simResult?.topology_yaml ?? '# Run a simulation first to generate YAML.\n';
    const blob = new Blob([content], { type: 'text/yaml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${blueprint.name.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.yaml`;
    a.click();
    URL.revokeObjectURL(url);
  }, [blueprint.name, simResult]);

  const totalGpus =
    blueprint.num_llm_replicas +
    blueprint.num_dlrm_replicas +
    (blueprint.gr_enabled && blueprint.routing_policy !== 'ann_only' ? blueprint.num_gr_replicas : 0);

  return (
    <div className="h-screen w-screen flex flex-col bg-slate-950 text-slate-100 overflow-hidden">
      <TopToolbar
        presets={presets}
        activePresetId={activePresetId}
        onSelectPreset={handleSelectPreset}
        onRunSim={() => void executeSim(blueprint, workload, compareMode, baselineBlueprint)}
        isSimulating={isSimulating}
        compareMode={compareMode}
        onToggleCompare={handleToggleCompare}
        onOpenAutoPlan={() => setAutoPlanOpen(true)}
        onExportYaml={handleExportYaml}
        totalGpus={totalGpus}
        hourlyCostUsd={simResult?.kpis.hourly_cost_usd ?? null}
        simWallMs={simResult?.kpis.sim_wall_time_ms ?? null}
      />

      {errorBanner && (
        <div className="px-4 py-1.5 bg-rose-500/15 border-b border-rose-500/40 text-xs text-rose-200 flex items-center justify-between">
          <span className="font-mono truncate">{errorBanner}</span>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="text-rose-300 hover:text-white ml-4 text-xs"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main 3-Pane Studio Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <LeftSidebar
          blueprint={blueprint}
          workload={workload}
          selectedNode={selectedNode}
          onSelectNode={setSelectedNode}
          onToggleGr={handleToggleGr}
          onChangeWorkload={handleChangeWorkload}
        />

        <main className="flex-1 min-w-0 relative">
          <BlueprintCanvas
            blueprint={blueprint}
            telemetry={simResult?.node_telemetry ?? null}
            selectedNode={selectedNode}
            onSelectNode={setSelectedNode}
            onToggleGr={handleToggleGr}
            onDropComponent={handleDropComponent}
          />
        </main>

        <RightInspector
          selectedNode={selectedNode}
          blueprint={blueprint}
          catalog={catalog}
          onChangeBlueprint={handleChangeBlueprint}
          compareMode={compareMode}
          baselineBlueprint={baselineBlueprint}
          onChangeBaselinePreset={handleChangeBaselinePreset}
        />
      </div>

      {/* Bottom Diagnostics Dashboard */}
      <BottomDiagnostics
        simResult={simResult}
        baselineResult={baselineResult}
        deltas={deltas}
        compareMode={compareMode}
        onFocusNode={setSelectedNode}
      />

      {/* Auto-Planner Modal */}
      <AutoPlannerModal
        open={autoPlanOpen}
        onClose={() => setAutoPlanOpen(false)}
        currentBlueprint={blueprint}
        currentWorkload={workload}
        onApplyBlueprint={(bp, targetLc, targetFeed) => {
          const nextWl = { ...workload, lc_qps: targetLc, feed_qps: targetFeed };
          setActivePresetId(null);
          setBlueprint(bp);
          setWorkload(nextWl);
          void executeSim(bp, nextWl, compareMode, baselineBlueprint);
        }}
      />
    </div>
  );
}
