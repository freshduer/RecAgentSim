import { useCallback, useEffect, useRef, useState } from 'react';
import {
  fetchCatalog,
  fetchPresets,
  fetchSampleTrace,
  runCapacityProbeWithProgress,
  runComparison,
  runSimulationWithProgress,
  validateDag,
} from './api';
import { AutoPlannerModal } from './components/AutoPlannerModal';
import { BlueprintCanvas } from './components/BlueprintCanvas';
import { BottomDiagnostics } from './components/BottomDiagnostics';
import { LeftSidebar } from './components/LeftSidebar';
import { RightInspector } from './components/RightInspector';
import { TopToolbar } from './components/TopToolbar';
import type {
  AsyncJobProgress,
  BlueprintConfig,
  CapacityProbeResponse,
  CatalogResponse,
  ClusterHardwareConfig,
  CompareDeltas,
  DAGEdgeConfig,
  DAGNodeConfig,
  DAGValidationInfo,
  EdgeKind,
  NodeGroup,
  NodeKind,
  NodeQuickFixPatch,
  PresetScenario,
  QualityProfileConfig,
  SimulationResponse,
  WorkloadConfig,
} from './types';

const DEFAULT_HW: ClusterHardwareConfig = {
  fleet_mode: 'fixed_fleet',
  num_gpu_nodes: 4,
  gpus_per_node: 4,
  gpu_hbm_gb: 32.0,
  gpu_node_cpu_cores: 48,
  gpu_node_host_dram_gb: 512.0,
  pcie_agg_bw_gbps: 36.0,
  intra_node_interconnect: 'pcie_gen3',
  gpu_node_nic_gbps: 20.0,
  num_cpu_nodes: 2,
  cpu_node_cores: 64,
  cpu_node_ram_gb: 256.0,
  cpu_node_nic_gbps: 20.0,
};

const DEFAULT_DAG_NODES: DAGNodeConfig[] = [
  { id: 'control_plane', kind: 'control_plane', label: 'Control Plane Gateway', enabled: true, node_group: 'cpu_pool', x: 24, y: 155 },
  { id: 'small_llm_pool', kind: 'small_llm_pool', label: 'Small-LLM Pool (TP=1)', enabled: true, node_group: 'gpu_pool', x: 300, y: 45 },
  { id: 'feed_cache', kind: 'feed_cache', label: 'Materialized Feed Cache', enabled: true, node_group: 'cpu_pool', x: 300, y: 275 },
  { id: 'gr_onerec', kind: 'gr_onerec', label: 'GR-OneRec SID Plugin', enabled: true, node_group: 'gpu_pool', x: 590, y: 10 },
  { id: 'ann_search', kind: 'ann_search', label: 'Vector Index (FAISS-IVF)', enabled: true, node_group: 'cpu_pool', x: 590, y: 195 },
  { id: 'dlrm_ranker', kind: 'dlrm_ranker', label: 'Sparse Table Ranker (DLRM)', enabled: true, node_group: 'gpu_pool', x: 870, y: 110 },
];

const DEFAULT_DAG_EDGES: DAGEdgeConfig[] = [
  { id: 'e-cp-llm', source: 'control_plane', target: 'small_llm_pool', edge_kind: 'lc_main' },
  { id: 'e-cp-feed', source: 'control_plane', target: 'feed_cache', edge_kind: 'feed_hot' },
  { id: 'e-feed-be', source: 'feed_cache', target: 'small_llm_pool', edge_kind: 'be_refresh' },
  { id: 'e-llm-gr', source: 'small_llm_pool', target: 'gr_onerec', edge_kind: 'lc_main' },
  { id: 'e-llm-ann', source: 'small_llm_pool', target: 'ann_search', edge_kind: 'lc_main' },
  { id: 'e-feed-ann', source: 'feed_cache', target: 'ann_search', edge_kind: 'feed_fallback' },
  { id: 'e-gr-dlrm', source: 'gr_onerec', target: 'dlrm_ranker', edge_kind: 'lc_main' },
  { id: 'e-ann-dlrm', source: 'ann_search', target: 'dlrm_ranker', edge_kind: 'lc_main' },
];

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
  orch_cpu_cores: 8,
  feed_cache_ram_gb: 16.0,
  hardware: DEFAULT_HW,
  dlrm_v2: {
    dp_replicas: 2,
    mp_shards: 1,
    emb_table_gb: 16.0,
    emb_dim: 64,
    num_sparse_fields: 26,
    mlp_size: 'med',
    k_candidates: 100,
    emb_placement: 'gpu_hbm',
    hbm_cache_gb: 0,
    hbm_cache_hit_rate: 0,
    cpu_cores_per_replica: 4,
    node_group: 'gpu_pool',
  },
  ann_v2: {
    index_shards: 1,
    replica_groups: 2,
    cpu_cores_per_shard: 8,
    ram_gb_per_replica_group: 4.0,
    catalog_million: 1.0,
    node_group: 'cpu_pool',
  },
  feature_store: {
    enabled: false,
    cpu_cores: 8,
    ram_gb: 32.0,
    bytes_per_item: 1024,
    k_candidates: 100,
    node_group: 'cpu_pool',
  },
  coarse_ranker: {
    enabled: false,
    device: 'cpu',
    cpu_cores: 8,
    gpu_replicas: 1,
    ram_gb: 8.0,
    k_in: 1000,
    k_out: 100,
    emb_dim: 64,
    node_group: 'cpu_pool',
  },
  second_stage_reranker: {
    enabled: false,
    device: 'gpu',
    gpu_replicas: 1,
    cpu_cores: 8,
    ram_gb: 8.0,
    k_in: 50,
    mlp_size: 'large',
    node_group: 'gpu_pool',
  },
  custom_stages: [],
  dag_nodes: DEFAULT_DAG_NODES,
  dag_edges: DEFAULT_DAG_EDGES,
  quality_profile: {
    enabled: false,
    mode: 'none',
    metric_name: 'Custom-Utility',
    branch_scores: {},
    node_bonuses: {},
    timeout_degrade_penalty: 0.05,
  },
};

const FALLBACK_WORKLOAD: WorkloadConfig = {
  lc_qps: 16.0,
  feed_qps: 128.0,
  burst_multiplier: 1.0,
  drift_churn_rate_per_min: 12.0,
  sla_lc_e2e_p99_ms: 6000.0,
  sla_lc_ttft_p99_ms: 500.0,
  sla_feed_e2e_p99_ms: 100.0,
  duration_seconds: 20.0,
  warmup_seconds: 4.0,
  active_user_pool: 4000,
  seed: 42,
};

function nextInstanceId(nodes: DAGNodeConfig[], baseId: string): string {
  const existing = new Set(nodes.map((n) => n.id));
  if (!existing.has(baseId)) return baseId;
  let idx = 2;
  while (existing.has(`${baseId}_${idx}`)) idx++;
  return `${baseId}_${idx}`;
}

export default function App() {
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [presets, setPresets] = useState<PresetScenario[]>([]);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  const [blueprint, setBlueprint] = useState<BlueprintConfig>(FALLBACK_BLUEPRINT);
  const [dagNodes, setDagNodes] = useState<DAGNodeConfig[]>(DEFAULT_DAG_NODES);
  const [dagEdges, setDagEdges] = useState<DAGEdgeConfig[]>(DEFAULT_DAG_EDGES);
  const [dagValidation, setDagValidation] = useState<DAGValidationInfo | null>(null);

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
  const [selectedNodeId, setSelectedNodeId] = useState<string>('small_llm_pool');

  const [compareMode, setCompareMode] = useState<boolean>(false);
  const [autoPlanOpen, setAutoPlanOpen] = useState<boolean>(false);
  const [guideOpen, setGuideOpen] = useState<boolean>(false);

  const [simResult, setSimResult] = useState<SimulationResponse | null>(null);
  const [baselineResult, setBaselineResult] = useState<SimulationResponse | null>(null);
  const [deltas, setDeltas] = useState<CompareDeltas | null>(null);
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const [capacityProbe, setCapacityProbe] = useState<CapacityProbeResponse | null>(null);
  const [isProbingCapacity, setIsProbingCapacity] = useState<boolean>(false);
  const [activeJobProgress, setActiveJobProgress] = useState<AsyncJobProgress | null>(null);
  const [highlightedField, setHighlightedField] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const activePresetRef = useRef<PresetScenario | null>(null);

  const runLiveDagCheck = useCallback(async (nodes: DAGNodeConfig[], edges: DAGEdgeConfig[]) => {
    try {
      const val = await validateDag(nodes, edges);
      setDagValidation(val);
    } catch {
      // Ignore transient validation fetch errors
    }
  }, []);

  const executeSim = useCallback(
    async (
      bp: BlueprintConfig,
      nodes: DAGNodeConfig[],
      edges: DAGEdgeConfig[],
      wl: WorkloadConfig,
      useCompare: boolean,
      baseBp: BlueprintConfig,
    ) => {
      setIsSimulating(true);
      setActiveJobProgress(null);
      setErrorBanner(null);
      const bpWithDag: BlueprintConfig = { ...bp, dag_nodes: nodes, dag_edges: edges };
      try {
        if (useCompare) {
          const res = await runComparison(baseBp, bpWithDag, wl);
          setSimResult(res.candidate);
          setBaselineResult(res.baseline);
          setDeltas(res.deltas);
          setDagValidation(res.candidate.dag_validation);
        } else {
          const res = await runSimulationWithProgress(bpWithDag, wl, (p) => setActiveJobProgress(p));
          setSimResult(res);
          setBaselineResult(null);
          setDeltas(null);
          setDagValidation(res.dag_validation);
        }
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : String(e));
      } finally {
        setIsSimulating(false);
        setActiveJobProgress(null);
      }
    },
    [],
  );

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
          const initNodes = p0.blueprint.dag_nodes ?? DEFAULT_DAG_NODES;
          const initEdges = p0.blueprint.dag_edges ?? DEFAULT_DAG_EDGES;
          activePresetRef.current = p0;
          setActivePresetId(p0.id);
          setBlueprint(p0.blueprint);
          setDagNodes(initNodes);
          setDagEdges(initEdges);
          setBaselineBlueprint(p0.compare_blueprint);
          setWorkload(p0.workload);
          await executeSim(p0.blueprint, initNodes, initEdges, p0.workload, false, p0.compare_blueprint);
        }
      } catch (e) {
        if (mounted) setErrorBanner(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      mounted = false;
    };
  }, [executeSim]);

  const handleSelectPreset = useCallback(
    (preset: PresetScenario) => {
      activePresetRef.current = preset;
      const n = preset.blueprint.dag_nodes ?? DEFAULT_DAG_NODES;
      const e = preset.blueprint.dag_edges ?? DEFAULT_DAG_EDGES;
      setActivePresetId(preset.id);
      setBlueprint(preset.blueprint);
      setDagNodes(n);
      setDagEdges(e);
      setBaselineBlueprint(preset.compare_blueprint);
      setWorkload(preset.workload);
      if (!n.some((node) => node.id === selectedNodeId)) {
        setSelectedNodeId(n[1]?.id ?? 'control_plane');
      }
      setCapacityProbe(null);
      void executeSim(preset.blueprint, n, e, preset.workload, compareMode, preset.compare_blueprint);
    },
    [compareMode, executeSim, selectedNodeId],
  );

  const handleRunCapacityProbe = useCallback(async () => {
    setIsProbingCapacity(true);
    setActiveJobProgress(null);
    setErrorBanner(null);
    const bpWithDag: BlueprintConfig = { ...blueprint, dag_nodes: dagNodes, dag_edges: dagEdges };
    try {
      const res = await runCapacityProbeWithProgress(bpWithDag, workload, (p) => setActiveJobProgress(p), 6.5);
      setCapacityProbe(res);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    } finally {
      setIsProbingCapacity(false);
      setActiveJobProgress(null);
    }
  }, [blueprint, dagEdges, dagNodes, workload]);

  const handleChangeBlueprint = useCallback((patch: Partial<BlueprintConfig>) => {
    setBlueprint((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleUpdateNode = useCallback((nodeId: string, patch: Partial<DAGNodeConfig>) => {
    setActivePresetId(null);
    setDagNodes((prev) => prev.map((n) => (n.id === nodeId ? { ...n, ...patch } : n)));
  }, []);

  const handleChangeHardware = useCallback((patch: Partial<ClusterHardwareConfig>) => {
    setBlueprint((prev) => ({
      ...prev,
      cpu_nodes: patch.num_cpu_nodes ?? prev.cpu_nodes,
      hardware: { ...prev.hardware, ...patch },
    }));
  }, []);

  const handleChangeWorkload = useCallback((patch: Partial<WorkloadConfig>) => {
    setWorkload((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleChangeQualityProfile = useCallback((qp: QualityProfileConfig) => {
    setBlueprint((prev) => ({ ...prev, quality_profile: qp }));
  }, []);

  const handleLoadSampleTrace = useCallback(async (mode: 'pure_recsys' | 'dual_mode') => {
    try {
      const sample = await fetchSampleTrace(mode);
      setWorkload((prev) => ({
        ...prev,
        custom_trace_name: sample.name,
        custom_trace_format: sample.format,
        custom_trace_content: sample.content,
        duration_seconds: Math.max(10, Math.min(60, Math.ceil(sample.meta.duration_seconds))),
      }));
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const handleUploadTrace = useCallback((name: string, content: string, fmt: 'csv' | 'jsonl' | 'auto') => {
    setWorkload((prev) => ({
      ...prev,
      custom_trace_name: name,
      custom_trace_format: fmt,
      custom_trace_content: content,
    }));
  }, []);

  const handleClearTrace = useCallback(() => {
    setWorkload((prev) => ({
      ...prev,
      custom_trace_name: null,
      custom_trace_content: null,
    }));
  }, []);

  const handleToggleGr = useCallback(() => {
    setBlueprint((prev) => {
      const nextOn = !(prev.gr_enabled && prev.num_gr_replicas > 0 && prev.routing_policy !== 'ann_only');
      setDagNodes((ns) => ns.map((n) => (n.id === 'gr_onerec' ? { ...n, enabled: nextOn } : n)));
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

  // v3.0 Multi-instance typed component addition for ALL component kinds
  const handleAddComponent = useCallback(
    (kind: NodeKind) => {
      setActivePresetId(null);
      const existingSameKind = dagNodes.filter((n) => n.kind === kind);
      const existingCount = existingSameKind.length;
      const nid = nextInstanceId(dagNodes, kind);
      const yOffset = existingCount * 115;

      const llmNodes = dagNodes.filter((n) => n.kind === 'small_llm_pool' && n.enabled);
      const recallNodes = dagNodes.filter((n) => (n.kind === 'ann_search' || n.kind === 'gr_onerec') && n.enabled);
      const dlrmNodes = dagNodes.filter((n) => n.kind === 'dlrm_ranker' && n.enabled);
      const entrySource = llmNodes[llmNodes.length - 1]?.id ?? 'control_plane';

      let newNode: DAGNodeConfig;
      const addedEdges: DAGEdgeConfig[] = [];

      if (kind === 'dlrm_ranker') {
        const ref = dlrmNodes[0];
        newNode = {
          id: nid,
          kind,
          label: existingCount === 0 ? 'Sparse Table Ranker (DLRM)' : `Sparse Table Ranker #${existingCount + 1}`,
          enabled: true,
          node_group: 'gpu_pool',
          x: ref ? ref.x : 870,
          y: ref ? ref.y + yOffset : 110,
          params: {
            dp_replicas: 1,
            mp_shards: 2,
            emb_table_gb: 64.0,
            emb_dim: 64,
            num_sparse_fields: 26,
            mlp_size: 'med',
            k_candidates: 100,
            emb_placement: 'gpu_hbm',
            hbm_cache_gb: 0,
            hbm_cache_hit_rate: 0,
            cpu_cores_per_replica: 4,
          },
        };
        const upstream =
          dagNodes.find((n) => n.kind === 'coarse_ranker' && n.enabled)?.id ??
          dagNodes.find((n) => n.kind === 'feature_store' && n.enabled)?.id ??
          recallNodes[0]?.id ??
          entrySource;
        addedEdges.push({ id: `e-${upstream}-${nid}`, source: upstream, target: nid, edge_kind: 'lc_main' });
        const reranker = dagNodes.find((n) => n.kind === 'second_stage_reranker' && n.enabled);
        if (reranker) {
          addedEdges.push({ id: `e-${nid}-${reranker.id}`, source: nid, target: reranker.id, edge_kind: 'lc_main' });
        }
      } else if (kind === 'ann_search') {
        const ref = recallNodes[0];
        newNode = {
          id: nid,
          kind,
          label: existingCount === 0 ? 'Vector Index (FAISS-IVF)' : `Vector Index #${existingCount + 1}`,
          enabled: true,
          node_group: 'cpu_pool',
          x: ref ? ref.x : 560,
          y: ref ? ref.y + yOffset : 180,
          params: {
            index_shards: 2,
            replica_groups: 2,
            cpu_cores_per_shard: 8,
            ram_gb_per_replica_group: 8.0,
            catalog_million: 2.0,
          },
        };
        addedEdges.push({ id: `e-${entrySource}-${nid}`, source: entrySource, target: nid, edge_kind: 'lc_main' });
        const downstream =
          dagNodes.find((n) => n.kind === 'feature_store' && n.enabled)?.id ??
          dagNodes.find((n) => n.kind === 'coarse_ranker' && n.enabled)?.id ??
          dlrmNodes[0]?.id;
        if (downstream) {
          addedEdges.push({ id: `e-${nid}-${downstream}`, source: nid, target: downstream, edge_kind: 'lc_main' });
        }
      } else if (kind === 'gr_onerec') {
        const ref = recallNodes[0];
        newNode = {
          id: nid,
          kind,
          label: existingCount === 0 ? 'GR-OneRec SID' : `GR-OneRec #${existingCount + 1}`,
          enabled: true,
          node_group: 'gpu_pool',
          x: ref ? ref.x : 560,
          y: ref ? Math.max(10, ref.y - 100 + yOffset) : 20,
          params: { num_replicas: 2, beam_width: 16 },
        };
        addedEdges.push({ id: `e-${entrySource}-${nid}`, source: entrySource, target: nid, edge_kind: 'lc_main' });
        const downstream = dlrmNodes[0]?.id ?? dagNodes.find((n) => n.kind === 'feature_store' && n.enabled)?.id;
        if (downstream) {
          addedEdges.push({ id: `e-${nid}-${downstream}`, source: nid, target: downstream, edge_kind: 'lc_main' });
        }
        setBlueprint((prev) => ({
          ...prev,
          gr_enabled: true,
          num_gr_replicas: Math.max(2, prev.num_gr_replicas),
          routing_policy: prev.routing_policy === 'ann_only' ? 'adaptive' : prev.routing_policy,
        }));
      } else if (kind === 'small_llm_pool') {
        const ref = llmNodes[llmNodes.length - 1];
        newNode = {
          id: nid,
          kind,
          label: existingCount === 0 ? 'Small-LLM Pool (TP=1)' : `Small-LLM Pool #${existingCount + 1}`,
          enabled: true,
          node_group: 'gpu_pool',
          x: ref ? ref.x + 250 : 280,
          y: ref ? ref.y + 40 : 45,
          params: {
            llm_model: blueprint.llm_model,
            num_replicas: Math.max(2, existingCount === 0 ? Math.max(2, blueprint.num_llm_replicas) : 2),
            kv_policy: blueprint.kv_policy,
            dram_offload_gb: blueprint.dram_offload_gb,
            max_num_seqs: blueprint.max_num_seqs,
          },
        };
        const upstream = ref ? ref.id : 'control_plane';
        addedEdges.push({ id: `e-${upstream}-${nid}`, source: upstream, target: nid, edge_kind: 'lc_main' });
        if (existingCount === 0 && recallNodes[0]) {
          addedEdges.push({ id: `e-${nid}-${recallNodes[0].id}`, source: nid, target: recallNodes[0].id, edge_kind: 'lc_main' });
          setBlueprint((prev) => ({ ...prev, num_llm_replicas: Math.max(2, prev.num_llm_replicas) }));
          setWorkload((prev) => ({ ...prev, lc_qps: prev.lc_qps > 0 ? prev.lc_qps : 12.0 }));
        }
      } else if (kind === 'feature_store' || kind === 'coarse_ranker') {
        const label =
          kind === 'feature_store'
            ? existingCount === 0 ? 'Feature Store (KV Lookup)' : `Feature Store #${existingCount + 1}`
            : existingCount === 0 ? 'Coarse Ranker Funnel' : `Coarse Ranker #${existingCount + 1}`;
        newNode = {
          id: nid,
          kind,
          label,
          enabled: true,
          node_group: 'cpu_pool',
          x: 740,
          y: (kind === 'feature_store' ? 70 : 200) + yOffset,
          params:
            kind === 'feature_store'
              ? { cpu_cores: 8, ram_gb: 32.0, bytes_per_item: 1024, k_candidates: 200 }
              : { device: 'cpu', cpu_cores: 8, gpu_replicas: 1, ram_gb: 8.0, k_in: 1000, k_out: 100, emb_dim: 64 },
        };
        const upstream = recallNodes[0]?.id ?? entrySource;
        const downstream = dlrmNodes[0]?.id;
        addedEdges.push({ id: `e-${upstream}-${nid}`, source: upstream, target: nid, edge_kind: 'lc_main' });
        if (downstream) {
          addedEdges.push({ id: `e-${nid}-${downstream}`, source: nid, target: downstream, edge_kind: 'lc_main' });
        }
        setBlueprint((prev) =>
          kind === 'feature_store'
            ? { ...prev, feature_store: { ...prev.feature_store, enabled: true } }
            : { ...prev, coarse_ranker: { ...prev.coarse_ranker, enabled: true } },
        );
      } else if (kind === 'second_stage_reranker') {
        const maxX = Math.max(...dagNodes.map((n) => n.x), 870);
        newNode = {
          id: nid,
          kind,
          label: existingCount === 0 ? '2nd-Stage Reranker' : `Reranker #${existingCount + 1}`,
          enabled: true,
          node_group: 'gpu_pool',
          x: maxX + 250,
          y: 110 + yOffset,
          params: { device: 'gpu', gpu_replicas: 1, cpu_cores: 8, ram_gb: 8.0, k_in: 50, mlp_size: 'large' },
        };
        for (const d of dlrmNodes) {
          addedEdges.push({ id: `e-${d.id}-${nid}`, source: d.id, target: nid, edge_kind: 'lc_main' });
        }
        setBlueprint((prev) => ({
          ...prev,
          second_stage_reranker: { ...prev.second_stage_reranker, enabled: true },
        }));
      } else if (kind === 'feed_cache') {
        newNode = {
          id: nid,
          kind,
          label: existingCount === 0 ? 'Materialized Feed Cache' : `Materialized Feed Cache #${existingCount + 1}`,
          enabled: true,
          node_group: 'cpu_pool',
          x: 290,
          y: 280 + yOffset,
        };
        addedEdges.push({ id: `e-cp-${nid}`, source: 'control_plane', target: nid, edge_kind: 'feed_hot' });
        if (recallNodes[0]) {
          addedEdges.push({ id: `e-${nid}-${recallNodes[0].id}`, source: nid, target: recallNodes[0].id, edge_kind: 'feed_fallback' });
        }
      } else {
        const idx = blueprint.custom_stages.length + 1;
        const label = idx === 1 ? 'Safety Guardrail' : `Business Rules #${idx}`;
        const maxX = Math.max(...dagNodes.map((n) => n.x), 870);
        const tailNode = dagNodes.reduce((a, b) => (b.x > a.x ? b : a), dagNodes[0]);
        newNode = {
          id: nid,
          kind: 'custom_stage',
          label,
          enabled: true,
          node_group: 'cpu_pool',
          x: maxX + 240,
          y: 110 + yOffset,
          params: { p50_ms: 4.0, p99_ms: 10.0, cpu_cores: 4, ram_gb: 4.0, payload_kb: 32.0 },
        };
        addedEdges.push({ id: `e-${tailNode.id}-${nid}`, source: tailNode.id, target: nid, edge_kind: 'lc_main' });
        setBlueprint((prev) => ({
          ...prev,
          custom_stages: [
            ...prev.custom_stages,
            { stage_id: nid, label, p50_ms: 4.0, p99_ms: 10.0, cpu_cores: 4, ram_gb: 4.0, payload_kb: 32.0, node_group: 'cpu_pool' },
          ],
        }));
      }

      const nextNodes = [...dagNodes, newNode];
      const nextEdges = [...dagEdges];
      for (const ae of addedEdges) {
        if (!nextEdges.some((e) => e.source === ae.source && e.target === ae.target && e.edge_kind === ae.edge_kind)) {
          nextEdges.push(ae);
        }
      }
      setDagNodes(nextNodes);
      setDagEdges(nextEdges);
      setSelectedNodeId(nid);
      void runLiveDagCheck(nextNodes, nextEdges);
    },
    [blueprint.custom_stages.length, blueprint.dram_offload_gb, blueprint.kv_policy, blueprint.llm_model, blueprint.max_num_seqs, blueprint.num_llm_replicas, dagEdges, dagNodes, runLiveDagCheck],
  );

  // v3.0 Allow removing ANY node except control_plane (including small_llm_pool for 0-LLM Pure RecSys mode!)
  const handleRemoveNode = useCallback(
    (nodeId: string) => {
      if (nodeId === 'control_plane') return;
      setActivePresetId(null);
      const removedNode = dagNodes.find((n) => n.id === nodeId);
      const inEdges = dagEdges.filter((e) => e.target === nodeId && e.edge_kind === 'lc_main');
      const outEdges = dagEdges.filter((e) => e.source === nodeId && e.edge_kind === 'lc_main');
      const remainingEdges = dagEdges.filter((e) => e.source !== nodeId && e.target !== nodeId);

      // Bridge upstream -> downstream cleanly so removing LLM or a middle stage keeps the DAG connected!
      for (const ie of inEdges) {
        for (const oe of outEdges) {
          if (ie.source !== oe.target && !remainingEdges.some((e) => e.source === ie.source && e.target === oe.target)) {
            remainingEdges.push({
              id: `e-${ie.source}-${oe.target}`,
              source: ie.source,
              target: oe.target,
              edge_kind: 'lc_main',
            });
          }
        }
      }

      const nextNodes = dagNodes.filter((n) => n.id !== nodeId);
      const remainingLlms = nextNodes.filter((n) => n.kind === 'small_llm_pool' && n.enabled);
      const remainingGrs = nextNodes.filter((n) => n.kind === 'gr_onerec' && n.enabled);

      setDagNodes(nextNodes);
      setDagEdges(remainingEdges);
      setBlueprint((prev) => ({
        ...prev,
        num_llm_replicas: remainingLlms.length === 0 ? 0 : prev.num_llm_replicas,
        gr_enabled: remainingGrs.length === 0 ? false : prev.gr_enabled,
        num_gr_replicas: remainingGrs.length === 0 ? 0 : prev.num_gr_replicas,
        feature_store: nodeId === 'feature_store' ? { ...prev.feature_store, enabled: false } : prev.feature_store,
        coarse_ranker: nodeId === 'coarse_ranker' ? { ...prev.coarse_ranker, enabled: false } : prev.coarse_ranker,
        second_stage_reranker:
          nodeId === 'second_stage_reranker'
            ? { ...prev.second_stage_reranker, enabled: false }
            : prev.second_stage_reranker,
        custom_stages: prev.custom_stages.filter((c) => c.stage_id !== nodeId),
      }));

      // If transitioning to 0-LLM Pure RecSys mode, tighten default SLA smoothly if it was multi-second LLM SLA
      if (removedNode?.kind === 'small_llm_pool' && remainingLlms.length === 0) {
        setWorkload((prev) => ({
          ...prev,
          sla_lc_e2e_p99_ms: prev.sla_lc_e2e_p99_ms > 1000 ? 150.0 : prev.sla_lc_e2e_p99_ms,
        }));
      }

      if (selectedNodeId === nodeId) {
        setSelectedNodeId(nextNodes[1]?.id ?? 'control_plane');
      }
      void runLiveDagCheck(nextNodes, remainingEdges);
    },
    [dagEdges, dagNodes, runLiveDagCheck, selectedNodeId],
  );

  const handleConnectEdge = useCallback(
    (source: string, target: string) => {
      setActivePresetId(null);
      const srcNode = dagNodes.find((n) => n.id === source);
      const dstNode = dagNodes.find((n) => n.id === target);
      let edgeKind: EdgeKind = 'lc_main';
      if (srcNode?.kind === 'feed_cache' && dstNode?.kind === 'small_llm_pool') edgeKind = 'be_refresh';
      else if (srcNode?.kind === 'feed_cache') edgeKind = 'feed_fallback';
      else if (srcNode?.kind === 'control_plane' && dstNode?.kind === 'feed_cache') edgeKind = 'feed_hot';

      if (dagEdges.some((e) => e.source === source && e.target === target && e.edge_kind === edgeKind)) return;
      const nextEdges = [
        ...dagEdges,
        { id: `e-${source}-${target}-${Date.now().toString(36)}`, source, target, edge_kind: edgeKind },
      ];
      setDagEdges(nextEdges);
      void runLiveDagCheck(dagNodes, nextEdges);
    },
    [dagEdges, dagNodes, runLiveDagCheck],
  );

  const handleDeleteEdge = useCallback(
    (edgeId: string) => {
      setActivePresetId(null);
      const nextEdges = dagEdges.filter((e) => e.id !== edgeId);
      setDagEdges(nextEdges);
      void runLiveDagCheck(dagNodes, nextEdges);
    },
    [dagEdges, dagNodes, runLiveDagCheck],
  );

  const handleChangeNodeGroup = useCallback((nodeId: string, group: NodeGroup) => {
    setDagNodes((prev) => prev.map((n) => (n.id === nodeId ? { ...n, node_group: group } : n)));
  }, []);

  // v3.1 1-Click Quick-Fix applicator: patches hardware / blueprint / node params and re-runs DES immediately
  const handleApplyQuickFix = useCallback(
    (patch: NodeQuickFixPatch) => {
      setActivePresetId(null);
      let nextBp: BlueprintConfig = {
        ...blueprint,
        hardware: { ...blueprint.hardware },
        dlrm_v2: { ...blueprint.dlrm_v2 },
        ann_v2: { ...blueprint.ann_v2 },
        feature_store: { ...blueprint.feature_store },
        coarse_ranker: { ...blueprint.coarse_ranker },
        second_stage_reranker: { ...blueprint.second_stage_reranker },
        custom_stages: blueprint.custom_stages.map((c) => ({ ...c })),
      };
      let nextNodes: DAGNodeConfig[] = dagNodes.map((n) => ({
        ...n,
        params: n.params ? { ...n.params } : {},
      }));

      if (patch.scope === 'hardware') {
        nextBp = {
          ...nextBp,
          cpu_nodes:
            typeof patch.fields.num_cpu_nodes === 'number'
              ? (patch.fields.num_cpu_nodes as number)
              : nextBp.cpu_nodes,
          hardware: { ...nextBp.hardware, ...(patch.fields as Partial<ClusterHardwareConfig>) },
        };
      } else if (patch.scope === 'blueprint') {
        nextBp = { ...nextBp, ...(patch.fields as Partial<BlueprintConfig>) };
      } else if (patch.scope === 'node') {
        const nid = patch.node_id ?? selectedNodeId;
        nextNodes = nextNodes.map((n) => {
          if (n.id !== nid) return n;
          const updated = { ...n, params: { ...(n.params ?? {}) } };
          for (const [k, v] of Object.entries(patch.fields)) {
            if (k === 'physical_node_id') {
              updated.physical_node_id = (v as string | null) ?? null;
            } else if (k === 'timeout_ms') {
              updated.timeout_ms = (v as number | null) ?? null;
            } else if (k === 'on_timeout') {
              updated.on_timeout = v as DAGNodeConfig['on_timeout'];
            } else if (k === 'node_group') {
              updated.node_group = String(v);
            } else {
              updated.params[k] = v;
            }
          }
          return updated;
        });

        // Keep canonical top-level legacy blueprint fields synced
        const f = patch.fields;
        if (nid === 'small_llm_pool') {
          if (typeof f.num_replicas === 'number') nextBp.num_llm_replicas = f.num_replicas;
          if (typeof f.kv_policy === 'string') nextBp.kv_policy = f.kv_policy as BlueprintConfig['kv_policy'];
          if (typeof f.llm_model === 'string') nextBp.llm_model = f.llm_model as BlueprintConfig['llm_model'];
        } else if (nid === 'dlrm_ranker') {
          if (typeof f.dp_replicas === 'number') {
            nextBp.num_dlrm_replicas = f.dp_replicas;
            nextBp.dlrm_v2.dp_replicas = f.dp_replicas;
          }
          if (typeof f.mp_shards === 'number') nextBp.dlrm_v2.mp_shards = f.mp_shards;
          if (typeof f.emb_placement === 'string') nextBp.dlrm_v2.emb_placement = f.emb_placement as BlueprintConfig['dlrm_v2']['emb_placement'];
          if (typeof f.hbm_cache_gb === 'number') nextBp.dlrm_v2.hbm_cache_gb = f.hbm_cache_gb;
          if (typeof f.hbm_cache_hit_rate === 'number') nextBp.dlrm_v2.hbm_cache_hit_rate = f.hbm_cache_hit_rate;
        } else if (nid === 'ann_search') {
          if (typeof f.replica_groups === 'number') {
            nextBp.num_ann_replicas = f.replica_groups;
            nextBp.ann_v2.replica_groups = f.replica_groups;
          }
          if (typeof f.index_shards === 'number') nextBp.ann_v2.index_shards = f.index_shards;
          if (typeof f.cpu_cores_per_shard === 'number') nextBp.ann_v2.cpu_cores_per_shard = f.cpu_cores_per_shard;
        } else if (nid === 'gr_onerec') {
          if (typeof f.num_replicas === 'number') {
            nextBp.num_gr_replicas = f.num_replicas;
            nextBp.gr_enabled = f.num_replicas > 0;
          }
          if (typeof f.beam_width === 'number') nextBp.gr_beam_width = f.beam_width as BlueprintConfig['gr_beam_width'];
        } else if (nid === 'feature_store' && typeof f.cpu_cores === 'number') {
          nextBp.feature_store.cpu_cores = f.cpu_cores;
        } else if (nid === 'coarse_ranker') {
          if (typeof f.cpu_cores === 'number') nextBp.coarse_ranker.cpu_cores = f.cpu_cores;
          if (typeof f.gpu_replicas === 'number') nextBp.coarse_ranker.gpu_replicas = f.gpu_replicas;
        } else if (nid === 'second_stage_reranker') {
          if (typeof f.cpu_cores === 'number') nextBp.second_stage_reranker.cpu_cores = f.cpu_cores;
          if (typeof f.gpu_replicas === 'number') nextBp.second_stage_reranker.gpu_replicas = f.gpu_replicas;
        } else {
          nextBp.custom_stages = nextBp.custom_stages.map((c) =>
            c.stage_id === nid && typeof f.cpu_cores === 'number' ? { ...c, cpu_cores: f.cpu_cores } : c,
          );
        }
      }

      setBlueprint(nextBp);
      setDagNodes(nextNodes);
      const hf = patch.highlight_field ?? Object.keys(patch.fields)[0] ?? null;
      setHighlightedField(hf);
      window.setTimeout(() => setHighlightedField(null), 4000);
      void executeSim(nextBp, nextNodes, dagEdges, workload, compareMode, baselineBlueprint);
    },
    [baselineBlueprint, blueprint, compareMode, dagEdges, dagNodes, executeSim, selectedNodeId, workload],
  );

  const handleToggleCompare = useCallback(() => {
    setCompareMode((prev) => {
      const next = !prev;
      void executeSim(blueprint, dagNodes, dagEdges, workload, next, baselineBlueprint);
      return next;
    });
  }, [baselineBlueprint, blueprint, dagEdges, dagNodes, executeSim, workload]);

  const handleChangeBaselinePreset = useCallback(
    (variant: 'preset' | 'no_gr' | 'naive_colocate' | 'lru_recompute' | 'http_json') => {
      let nextBase: BlueprintConfig;
      if (variant === 'preset' && activePresetRef.current) {
        nextBase = activePresetRef.current.compare_blueprint;
      } else if (variant === 'no_gr') {
        const freed = blueprint.gr_enabled ? blueprint.num_gr_replicas : 0;
        nextBase = {
          ...blueprint,
          name: 'Baseline: GR Disabled',
          gr_enabled: false,
          num_gr_replicas: 0,
          num_llm_replicas: blueprint.num_llm_replicas + freed,
          routing_policy: 'ann_only',
          dag_nodes: dagNodes.map((n) => (n.kind === 'gr_onerec' ? { ...n, enabled: false } : n)),
          dag_edges: dagEdges,
        };
      } else if (variant === 'naive_colocate') {
        nextBase = {
          ...blueprint,
          name: 'Baseline: Naive-Colocate FIFO',
          cluster_mode: 'naive_colocate',
          enable_staleness_expiry: false,
          dag_nodes: dagNodes,
          dag_edges: dagEdges,
        };
      } else if (variant === 'lru_recompute') {
        nextBase = {
          ...blueprint,
          name: 'Baseline: LRU-Recompute KV',
          kv_policy: 'lru_recompute',
          dag_nodes: dagNodes,
          dag_edges: dagEdges,
        };
      } else {
        nextBase = {
          ...blueprint,
          name: 'Baseline: HTTP/1.1 + JSON',
          orchestrator_protocol: 'http_json',
          dag_nodes: dagNodes,
          dag_edges: dagEdges,
        };
      }
      setBaselineBlueprint(nextBase);
      void executeSim(blueprint, dagNodes, dagEdges, workload, true, nextBase);
    },
    [blueprint, dagEdges, dagNodes, executeSim, workload],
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

  const isPureRecSys = dagNodes.filter((n) => n.kind === 'small_llm_pool' && n.enabled).length === 0;

  // Accurate multi-instance GPU count
  const totalGpus = dagNodes.reduce((acc, n) => {
    if (!n.enabled) return acc;
    const p = (n.params ?? {}) as Record<string, unknown>;
    if (n.kind === 'small_llm_pool') {
      return acc + Number(p.num_replicas ?? blueprint.num_llm_replicas);
    }
    if (n.kind === 'dlrm_ranker') {
      const r = Number(p.dp_replicas ?? blueprint.dlrm_v2.dp_replicas ?? blueprint.num_dlrm_replicas);
      const s = Number(p.mp_shards ?? blueprint.dlrm_v2.mp_shards);
      return acc + r * s;
    }
    if (n.kind === 'gr_onerec') {
      const r = Number(p.num_replicas ?? (blueprint.gr_enabled ? blueprint.num_gr_replicas : 0));
      return acc + r;
    }
    if (n.kind === 'coarse_ranker') {
      const dev = (p.device as string | undefined) ?? blueprint.coarse_ranker.device;
      return acc + (dev === 'gpu' ? Number(p.gpu_replicas ?? blueprint.coarse_ranker.gpu_replicas) : 0);
    }
    if (n.kind === 'second_stage_reranker') {
      const dev = (p.device as string | undefined) ?? blueprint.second_stage_reranker.device;
      return acc + (dev === 'gpu' ? Number(p.gpu_replicas ?? blueprint.second_stage_reranker.gpu_replicas) : 0);
    }
    return acc;
  }, 0);

  return (
    <div className="h-screen w-screen flex flex-col bg-[#F7F8FA] text-[#111827] overflow-hidden">
      <TopToolbar
        presets={presets}
        activePresetId={activePresetId}
        onSelectPreset={handleSelectPreset}
        onRunSim={() => void executeSim(blueprint, dagNodes, dagEdges, workload, compareMode, baselineBlueprint)}
        isSimulating={isSimulating}
        onRunCapacityProbe={() => void handleRunCapacityProbe()}
        isProbingCapacity={isProbingCapacity}
        activeJobProgress={activeJobProgress}
        compareMode={compareMode}
        onToggleCompare={handleToggleCompare}
        onOpenAutoPlan={() => setAutoPlanOpen(true)}
        onOpenGuide={() => setGuideOpen(true)}
        onExportYaml={handleExportYaml}
        hardware={blueprint.hardware}
        catalog={catalog}
        onChangeHardware={handleChangeHardware}
        totalGpus={totalGpus}
        isPureRecSys={isPureRecSys}
        resources4d={simResult?.resources_4d ?? null}
        simWallMs={simResult?.kpis.sim_wall_time_ms ?? null}
      />

      {errorBanner && (
        <div className="px-4 py-1.5 bg-[#FEF2F2] border-b border-[#FECACA] text-[13px] text-[#991B1B] flex items-center justify-between">
          <span className="font-mono truncate">{errorBanner}</span>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="text-[#991B1B] hover:text-[#7F1D1D] ml-4 text-[13px] font-medium"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main 3-Pane Studio Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <LeftSidebar
          blueprint={blueprint}
          dagNodes={dagNodes}
          workload={workload}
          selectedNodeId={selectedNodeId}
          onSelectNode={setSelectedNodeId}
          onAddComponent={handleAddComponent}
          onChangeWorkload={handleChangeWorkload}
          onLoadSampleTrace={(m) => void handleLoadSampleTrace(m)}
          onUploadTrace={handleUploadTrace}
          onClearTrace={handleClearTrace}
          onChangeQualityProfile={handleChangeQualityProfile}
          traceMeta={simResult?.kpis.trace_meta ?? null}
        />

        <main className="flex-1 min-w-0 relative">
          <BlueprintCanvas
            blueprint={blueprint}
            dagNodes={dagNodes}
            dagEdges={dagEdges}
            dagValidation={dagValidation}
            telemetry={simResult?.node_telemetry ?? null}
            selectedNodeId={selectedNodeId}
            fitViewKey={activePresetId ?? 'custom'}
            onSelectNode={setSelectedNodeId}
            onMoveNodes={setDagNodes}
            onConnectEdge={handleConnectEdge}
            onDeleteEdge={handleDeleteEdge}
            onRemoveNode={handleRemoveNode}
            onToggleGr={handleToggleGr}
            onDropComponent={handleAddComponent}
          />
        </main>

        <RightInspector
          selectedNodeId={selectedNodeId}
          dagNodes={dagNodes}
          blueprint={blueprint}
          catalog={catalog}
          physicalNodes={simResult?.resources_4d?.physical_nodes}
          selectedTelemetry={simResult?.node_telemetry?.[selectedNodeId] ?? null}
          highlightedField={highlightedField}
          onApplyQuickFix={handleApplyQuickFix}
          onChangeBlueprint={handleChangeBlueprint}
          onUpdateNode={handleUpdateNode}
          onChangeNodeGroup={handleChangeNodeGroup}
          onRemoveNode={handleRemoveNode}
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
        capacityProbe={capacityProbe}
        isProbingCapacity={isProbingCapacity}
        activeJobProgress={activeJobProgress}
        onRunCapacityProbe={() => void handleRunCapacityProbe()}
        onFocusNode={setSelectedNodeId}
      />

      {/* Built-in Studio Quick Guide Modal */}
      {guideOpen && (
        <div className="fixed inset-0 z-50 bg-[#0F172A]/40 flex items-center justify-center p-4">
          <div className="w-full max-w-3xl max-h-[85vh] rounded-lg bg-white border border-[#E2E6EC] shadow-lg flex flex-col overflow-hidden">
            <div className="px-4 py-3 border-b border-[#E2E6EC] flex items-center justify-between">
              <div>
                <h2 className="text-[15px] font-semibold text-[#111827]">RecAgentSim Studio Quick Guide &amp; Tutorial</h2>
                <p className="text-[13px] text-[#64748B]">Full handbook: docs/STUDIO_GUIDE_AND_TUTORIAL.md</p>
              </div>
              <button
                type="button"
                onClick={() => setGuideOpen(false)}
                className="px-2 py-1 text-[13px] rounded border border-[#D1D5DB] text-[#334155] hover:bg-[#F7F8FA]"
              >
                Close
              </button>
            </div>
            <div className="p-4 overflow-y-auto text-[13px] text-[#334155] space-y-3 leading-relaxed">
              <div>
                <h3 className="font-semibold text-[#111827] mb-1">1. Five Workspace Areas</h3>
                <ul className="list-disc pl-5 space-y-1">
                  <li><b>Top Toolbar &amp; Fleet Drawer</b>: Switch among 5 progressive presets (Small 4-GPU → Medium 12-GPU → Large 16-GPU GR+DLRM Split → XLarge 20-GPU Hetero → Future 24-GPU Agentic), configure physical GPU/CPU nodes or mixed GPU groups (A100 / L40S / RTX 4090 / V100S), inspect per-node 4D packing, toggle A/B compare, open <b>Right-Size</b>, or run <b>Find Max Capacity</b> / <b>Run Simulation</b> with live progress &amp; ETA.</li>
                  <li><b>Left Sidebar</b>: Drag or click <code>+ Add</code> to insert multiple heterogeneous instances of any stage (delete <code>Small-LLM Pool</code> to enter <b>0-LLM Pure RecSys</b> mode). Tune arrival QPS &amp; SLA targets, upload CSV/JSONL real traces, or attach an optional offline <code>QualityProfile</code> JSON.</li>
                  <li><b>Center DAG Canvas</b>: Connect/delete edges to build arbitrary parallel or serial pipelines. Node cards show live utilization, KV HBM watermark, host placement, Soft Timeout badges, and red/amber health alerts.</li>
                  <li><b>Right Inspector</b>: Click any node to view pinned root-cause diagnostics + <b>1-click Quick-Fix</b> buttons, configure replicas/sharding (R×S), Embedding Hybrid HBM Cache, <b>Heterogeneous GPU Mix</b> for a single model, GR Traffic Fraction, physical host pinning, and Soft Timeout truncation.</li>
                  <li><b>Bottom Diagnostics &amp; Capacity</b>: Inspect Performance-First KPIs, switch Latency Breakdown between <b>Stages</b> and <b>Physics Root Cause</b>, and view the <b>Capacity &amp; Bottlenecks</b> load-vs-p99 inflection curve + Top-3 bottlenecks.</li>
                </ul>
              </div>
              <div>
                <h3 className="font-semibold text-[#111827] mb-1">2. Typical 4-Step Capacity Planning Workflow</h3>
                <ol className="list-decimal pl-5 space-y-1">
                  <li>Pick a preset or assemble your DAG (Agentic or 0-LLM) and set your physical machines in <b>Fleet &amp; Nodes</b> (including mixed GPU node groups if applicable).</li>
                  <li>Click <b>Run Simulation</b> to check baseline p50/p99, Goodput, 4D watermarks, and any red OOM / oversubscription alerts.</li>
                  <li>Click <b>Find Max Capacity</b> to automatically bracket your cluster&apos;s true maximum sustainable QPS and identify the Top-3 physical bottlenecks. <i>(Tip: If you add GR-OneRec at beam=16, 1× V100S caps at ~6.1 QPS — lower Traffic Fraction, add GR GPUs, reduce beam, or place on RTX 4090 / A100.)</i></li>
                  <li>Click <b>Right-Size</b> to auto-generate a Resource BOM Diff for your target QPS &amp; SLA, then click <b>Apply to Canvas</b>.</li>
                </ol>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Capacity & Right-Sizing Modal */}
      <AutoPlannerModal
        open={autoPlanOpen}
        onClose={() => setAutoPlanOpen(false)}
        currentBlueprint={blueprint}
        currentDagNodes={dagNodes}
        currentDagEdges={dagEdges}
        currentWorkload={workload}
        isPureRecSys={isPureRecSys}
        onApplyBlueprint={(bp, targetLc, targetFeed, targetSlaMs) => {
          const nextSla =
            targetSlaMs ??
            (bp.num_llm_replicas === 0 ? Math.min(200, workload.sla_lc_e2e_p99_ms) : workload.sla_lc_e2e_p99_ms);
          const nextWl: WorkloadConfig = {
            ...workload,
            lc_qps: targetLc,
            feed_qps: targetFeed,
            sla_lc_e2e_p99_ms: nextSla,
            sla_feed_e2e_p99_ms: bp.num_llm_replicas === 0 ? nextSla : workload.sla_feed_e2e_p99_ms,
          };
          const n = bp.dag_nodes ?? DEFAULT_DAG_NODES;
          const e = bp.dag_edges ?? DEFAULT_DAG_EDGES;
          setActivePresetId(null);
          setBlueprint(bp);
          setDagNodes(n);
          setDagEdges(e);
          setWorkload(nextWl);
          setCapacityProbe(null);
          setSelectedNodeId(n[1]?.id ?? 'control_plane');
          void executeSim(bp, n, e, nextWl, compareMode, baselineBlueprint);
        }}
      />
    </div>
  );
}
