import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchCatalog, fetchPresets, runComparison, runSimulation, validateDag } from './api';
import { AutoPlannerModal } from './components/AutoPlannerModal';
import { BlueprintCanvas } from './components/BlueprintCanvas';
import { BottomDiagnostics } from './components/BottomDiagnostics';
import { LeftSidebar } from './components/LeftSidebar';
import { RightInspector } from './components/RightInspector';
import { TopToolbar } from './components/TopToolbar';
import type {
  BlueprintConfig,
  CatalogResponse,
  ClusterHardwareConfig,
  CompareDeltas,
  DAGEdgeConfig,
  DAGNodeConfig,
  DAGValidationInfo,
  EdgeKind,
  NodeGroup,
  NodeKind,
  PresetScenario,
  SimulationResponse,
  WorkloadConfig,
} from './types';

const DEFAULT_HW: ClusterHardwareConfig = {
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
  { id: 'feed_cache', kind: 'feed_cache', label: 'Feed Candidate Cache', enabled: true, node_group: 'cpu_pool', x: 300, y: 275 },
  { id: 'gr_onerec', kind: 'gr_onerec', label: 'GR-OneRec SID Plugin', enabled: true, node_group: 'gpu_pool', x: 590, y: 10 },
  { id: 'ann_search', kind: 'ann_search', label: 'ANN / FAISS-IVF (1M)', enabled: true, node_group: 'cpu_pool', x: 590, y: 195 },
  { id: 'dlrm_ranker', kind: 'dlrm_ranker', label: 'DLRM Ranker Pool', enabled: true, node_group: 'gpu_pool', x: 870, y: 110 },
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

  const [simResult, setSimResult] = useState<SimulationResponse | null>(null);
  const [baselineResult, setBaselineResult] = useState<SimulationResponse | null>(null);
  const [deltas, setDeltas] = useState<CompareDeltas | null>(null);
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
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
          const res = await runSimulation(bpWithDag, wl);
          setSimResult(res);
          setBaselineResult(null);
          setDeltas(null);
          setDagValidation(res.dag_validation);
        }
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : String(e));
      } finally {
        setIsSimulating(false);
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
      const autoCompare =
        preset.id === 'preset_flash_sale_storm' ||
        preset.id === 'preset_7b_hbm_cliff' ||
        preset.id === 'preset_v2_sharded_dlrm_funnel' ||
        preset.id === 'preset_v2_oom_ann_tail_stress'
          ? true
          : compareMode;
      setCompareMode(autoCompare);
      void executeSim(preset.blueprint, n, e, preset.workload, autoCompare, preset.compare_blueprint);
    },
    [compareMode, executeSim],
  );

  const handleChangeBlueprint = useCallback((patch: Partial<BlueprintConfig>) => {
    setBlueprint((prev) => ({ ...prev, ...patch }));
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

  // Free-form Add Optional Component to DAG & auto-wire cleanly into the pipeline
  const handleAddComponent = useCallback(
    (kind: NodeKind) => {
      if (kind === 'gr_onerec') {
        handleToggleGr();
        setSelectedNodeId('gr_onerec');
        return;
      }

      setActivePresetId(null);
      if (kind === 'feature_store' || kind === 'coarse_ranker') {
        const nid = kind;
        if (dagNodes.some((n) => n.id === nid)) {
          setSelectedNodeId(nid);
          return;
        }
        const label = kind === 'feature_store' ? 'Feature Store' : 'Coarse Ranker Funnel';
        const ng: NodeGroup =
          kind === 'coarse_ranker' && blueprint.coarse_ranker.device === 'gpu' ? 'gpu_pool' : 'cpu_pool';
        const newNode: DAGNodeConfig = {
          id: nid,
          kind,
          label,
          enabled: true,
          node_group: ng,
          x: 780,
          y: kind === 'feature_store' ? 70 : 210,
        };
        // Insert cleanly between recall (ann_search / gr_onerec) and dlrm_ranker
        const nextNodes = [...dagNodes.map((n) => (n.id === 'dlrm_ranker' ? { ...n, x: Math.max(n.x, 1080) } : n)), newNode];
        const nextEdges: DAGEdgeConfig[] = [];
        let rewired = false;
        for (const e of dagEdges) {
          if (e.edge_kind === 'lc_main' && e.target === 'dlrm_ranker') {
            nextEdges.push({ ...e, id: `e-${e.source}-${nid}`, target: nid });
            rewired = true;
          } else {
            nextEdges.push(e);
          }
        }
        if (!rewired) {
          nextEdges.push({ id: `e-ann-${nid}`, source: 'ann_search', target: nid, edge_kind: 'lc_main' });
        }
        nextEdges.push({ id: `e-${nid}-dlrm`, source: nid, target: 'dlrm_ranker', edge_kind: 'lc_main' });

        setDagNodes(nextNodes);
        setDagEdges(nextEdges);
        setBlueprint((prev) =>
          kind === 'feature_store'
            ? { ...prev, feature_store: { ...prev.feature_store, enabled: true } }
            : { ...prev, coarse_ranker: { ...prev.coarse_ranker, enabled: true } },
        );
        setSelectedNodeId(nid);
        void runLiveDagCheck(nextNodes, nextEdges);
        return;
      }

      if (kind === 'second_stage_reranker') {
        const nid = 'second_stage_reranker';
        if (dagNodes.some((n) => n.id === nid)) {
          setSelectedNodeId(nid);
          return;
        }
        const dlrmNode = dagNodes.find((n) => n.id === 'dlrm_ranker');
        const newNode: DAGNodeConfig = {
          id: nid,
          kind,
          label: '2nd-Stage Reranker',
          enabled: true,
          node_group: blueprint.second_stage_reranker.device === 'gpu' ? 'gpu_pool' : 'cpu_pool',
          x: (dlrmNode?.x ?? 880) + 270,
          y: dlrmNode?.y ?? 110,
        };
        const nextNodes = [...dagNodes, newNode];
        const nextEdges = [
          ...dagEdges,
          { id: 'e-dlrm-rerank', source: 'dlrm_ranker', target: nid, edge_kind: 'lc_main' as EdgeKind },
        ];
        setDagNodes(nextNodes);
        setDagEdges(nextEdges);
        setBlueprint((prev) => ({
          ...prev,
          second_stage_reranker: { ...prev.second_stage_reranker, enabled: true },
        }));
        setSelectedNodeId(nid);
        void runLiveDagCheck(nextNodes, nextEdges);
        return;
      }

      if (kind === 'custom_stage') {
        const idx = blueprint.custom_stages.length + 1;
        const cid = `custom_stage_${idx}`;
        const label = idx === 1 ? 'Safety Guardrail' : `Business Rules #${idx}`;
        const maxX = Math.max(...dagNodes.map((n) => n.x), 870);
        const tailNode = dagNodes.reduce((a, b) => (b.x > a.x ? b : a), dagNodes[0]);
        const newNode: DAGNodeConfig = {
          id: cid,
          kind: 'custom_stage',
          label,
          enabled: true,
          node_group: 'cpu_pool',
          x: maxX + 260,
          y: 110,
        };
        const nextNodes = [...dagNodes, newNode];
        const nextEdges = [
          ...dagEdges,
          { id: `e-${tailNode.id}-${cid}`, source: tailNode.id, target: cid, edge_kind: 'lc_main' as EdgeKind },
        ];
        setDagNodes(nextNodes);
        setDagEdges(nextEdges);
        setBlueprint((prev) => ({
          ...prev,
          custom_stages: [
            ...prev.custom_stages,
            { stage_id: cid, label, p50_ms: 4.0, p99_ms: 10.0, cpu_cores: 4, ram_gb: 4.0, payload_kb: 32.0, node_group: 'cpu_pool' },
          ],
        }));
        setSelectedNodeId(cid);
        void runLiveDagCheck(nextNodes, nextEdges);
      }
    },
    [blueprint.coarse_ranker.device, blueprint.custom_stages.length, blueprint.second_stage_reranker.device, dagEdges, dagNodes, handleToggleGr, runLiveDagCheck],
  );

  const handleRemoveNode = useCallback(
    (nodeId: string) => {
      setActivePresetId(null);
      const inEdges = dagEdges.filter((e) => e.target === nodeId && e.edge_kind === 'lc_main');
      const outEdges = dagEdges.filter((e) => e.source === nodeId && e.edge_kind === 'lc_main');
      const remainingEdges = dagEdges.filter((e) => e.source !== nodeId && e.target !== nodeId);
      // Bridge upstream -> downstream cleanly so removing a middle stage keeps the DAG connected!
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
      setDagNodes(nextNodes);
      setDagEdges(remainingEdges);
      setBlueprint((prev) => ({
        ...prev,
        feature_store: nodeId === 'feature_store' ? { ...prev.feature_store, enabled: false } : prev.feature_store,
        coarse_ranker: nodeId === 'coarse_ranker' ? { ...prev.coarse_ranker, enabled: false } : prev.coarse_ranker,
        second_stage_reranker:
          nodeId === 'second_stage_reranker'
            ? { ...prev.second_stage_reranker, enabled: false }
            : prev.second_stage_reranker,
        custom_stages: prev.custom_stages.filter((c) => c.stage_id !== nodeId),
      }));
      if (selectedNodeId === nodeId) setSelectedNodeId('dlrm_ranker');
      void runLiveDagCheck(nextNodes, remainingEdges);
    },
    [dagEdges, dagNodes, runLiveDagCheck, selectedNodeId],
  );

  const handleConnectEdge = useCallback(
    (source: string, target: string) => {
      setActivePresetId(null);
      let edgeKind: EdgeKind = 'lc_main';
      if (source === 'feed_cache' && target === 'small_llm_pool') edgeKind = 'be_refresh';
      else if (source === 'feed_cache') edgeKind = 'feed_fallback';
      else if (source === 'control_plane' && target === 'feed_cache') edgeKind = 'feed_hot';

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
          dag_nodes: dagNodes.map((n) => (n.id === 'gr_onerec' ? { ...n, enabled: false } : n)),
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

  const dlrmR = blueprint.dlrm_v2.dp_replicas ?? blueprint.num_dlrm_replicas;
  const totalGpus =
    blueprint.num_llm_replicas +
    dlrmR * blueprint.dlrm_v2.mp_shards +
    (blueprint.gr_enabled && blueprint.routing_policy !== 'ann_only' ? blueprint.num_gr_replicas : 0) +
    (blueprint.coarse_ranker.enabled && blueprint.coarse_ranker.device === 'gpu' ? blueprint.coarse_ranker.gpu_replicas : 0) +
    (blueprint.second_stage_reranker.enabled && blueprint.second_stage_reranker.device === 'gpu'
      ? blueprint.second_stage_reranker.gpu_replicas
      : 0);

  return (
    <div className="h-screen w-screen flex flex-col bg-[#F7F8FA] text-[#111827] overflow-hidden">
      <TopToolbar
        presets={presets}
        activePresetId={activePresetId}
        onSelectPreset={handleSelectPreset}
        onRunSim={() => void executeSim(blueprint, dagNodes, dagEdges, workload, compareMode, baselineBlueprint)}
        isSimulating={isSimulating}
        compareMode={compareMode}
        onToggleCompare={handleToggleCompare}
        onOpenAutoPlan={() => setAutoPlanOpen(true)}
        onExportYaml={handleExportYaml}
        hardware={blueprint.hardware}
        catalog={catalog}
        onChangeHardware={handleChangeHardware}
        totalGpus={totalGpus}
        resources4d={simResult?.resources_4d ?? null}
        simWallMs={simResult?.kpis.sim_wall_time_ms ?? null}
      />

      {errorBanner && (
        <div className="px-4 py-1.5 bg-[#FEF2F2] border-b border-[#FECACA] text-xs text-[#991B1B] flex items-center justify-between">
          <span className="font-mono truncate">{errorBanner}</span>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="text-[#991B1B] hover:text-[#7F1D1D] ml-4 text-xs font-medium"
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
          onToggleGr={handleToggleGr}
          onAddComponent={handleAddComponent}
          onChangeWorkload={handleChangeWorkload}
        />

        <main className="flex-1 min-w-0 relative">
          <BlueprintCanvas
            blueprint={blueprint}
            dagNodes={dagNodes}
            dagEdges={dagEdges}
            dagValidation={dagValidation}
            telemetry={simResult?.node_telemetry ?? null}
            selectedNodeId={selectedNodeId}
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
          onChangeBlueprint={handleChangeBlueprint}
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
        onFocusNode={setSelectedNodeId}
      />

      {/* Auto-Planner Modal */}
      <AutoPlannerModal
        open={autoPlanOpen}
        onClose={() => setAutoPlanOpen(false)}
        currentBlueprint={blueprint}
        currentWorkload={workload}
        onApplyBlueprint={(bp, targetLc, targetFeed) => {
          const nextWl = { ...workload, lc_qps: targetLc, feed_qps: targetFeed };
          const n = bp.dag_nodes ?? DEFAULT_DAG_NODES;
          const e = bp.dag_edges ?? DEFAULT_DAG_EDGES;
          setActivePresetId(null);
          setBlueprint(bp);
          setDagNodes(n);
          setDagEdges(e);
          setWorkload(nextWl);
          void executeSim(bp, n, e, nextWl, compareMode, baselineBlueprint);
        }}
      />
    </div>
  );
}
