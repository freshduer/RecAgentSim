export type ClusterMode = 'static_split' | 'naive_colocate' | 'sota_prio' | 'dual_mode_shared';
export type LLMModelId = 'Qwen2.5-3B-Instruct' | 'Qwen2.5-7B-Instruct';
export type RoutingPolicy = 'ann_only' | 'gr_only' | 'adaptive';
export type KVPolicy = 'lru_recompute' | 'cdf_lease' | 'semantic_hint' | 'dram_offload';
export type ProtocolType = 'grpc' | 'http_json';
export type InterconnectType = 'pcie_gen3' | 'pcie_gen4' | 'nvlink';
export type DLRMPlacement = 'gpu_hbm' | 'host_dram' | 'remote_ps';
export type EdgeKind = 'lc_main' | 'feed_hot' | 'feed_fallback' | 'be_refresh';
export type NodeGroup = 'gpu_pool' | 'cpu_pool';

export type NodeKind =
  | 'control_plane'
  | 'small_llm_pool'
  | 'ann_search'
  | 'gr_onerec'
  | 'dlrm_ranker'
  | 'feed_cache'
  | 'feature_store'
  | 'coarse_ranker'
  | 'second_stage_reranker'
  | 'custom_stage';

export type HealthStatus = 'healthy' | 'warning' | 'critical' | 'disabled';

export interface ClusterHardwareConfig {
  gpus_per_node: number;
  gpu_hbm_gb: number;
  gpu_node_cpu_cores: number;
  gpu_node_host_dram_gb: number;
  pcie_agg_bw_gbps: number;
  intra_node_interconnect: InterconnectType;
  gpu_node_nic_gbps: number;
  num_cpu_nodes: number;
  cpu_node_cores: number;
  cpu_node_ram_gb: number;
  cpu_node_nic_gbps: number;
}

export interface DLRMV2Config {
  dp_replicas: number | null;
  mp_shards: number;
  emb_table_gb: number;
  emb_dim: 32 | 64 | 128;
  num_sparse_fields: 26 | 64 | 128;
  mlp_size: 'small' | 'med' | 'large';
  k_candidates: number;
  emb_placement: DLRMPlacement;
  cpu_cores_per_replica: number;
  node_group: NodeGroup;
}

export interface ANNV2Config {
  index_shards: number;
  replica_groups: number | null;
  cpu_cores_per_shard: number;
  ram_gb_per_replica_group: number;
  catalog_million: number;
  node_group: NodeGroup;
}

export interface FeatureStoreConfig {
  enabled: boolean;
  cpu_cores: number;
  ram_gb: number;
  bytes_per_item: number;
  k_candidates: number;
  node_group: NodeGroup;
}

export interface CoarseRankerConfig {
  enabled: boolean;
  device: 'cpu' | 'gpu';
  cpu_cores: number;
  gpu_replicas: number;
  ram_gb: number;
  k_in: number;
  k_out: number;
  emb_dim: 32 | 64;
  node_group: NodeGroup;
}

export interface SecondStageRerankerConfig {
  enabled: boolean;
  device: 'gpu' | 'cpu';
  gpu_replicas: number;
  cpu_cores: number;
  ram_gb: number;
  k_in: number;
  mlp_size: 'small' | 'med' | 'large';
  node_group: NodeGroup;
}

export interface CustomStageConfig {
  stage_id: string;
  label: string;
  p50_ms: number;
  p99_ms: number;
  cpu_cores: number;
  ram_gb: number;
  payload_kb: number;
  node_group: NodeGroup;
}

export interface DAGNodeConfig {
  id: string;
  kind: NodeKind;
  label: string;
  enabled: boolean;
  node_group: string;
  x: number;
  y: number;
}

export interface DAGEdgeConfig {
  id: string;
  source: string;
  target: string;
  edge_kind: EdgeKind;
}

export interface BlueprintConfig {
  name: string;
  cluster_mode: ClusterMode;
  llm_model: LLMModelId;
  gpu_type: 'V100S-32GB';
  num_llm_replicas: number;
  num_ann_replicas: number;
  num_dlrm_replicas: number;
  num_gr_replicas: number;
  cpu_nodes: number;
  gr_enabled: boolean;
  routing_policy: RoutingPolicy;
  adaptive_gr_fraction: number;
  gr_beam_width: 4 | 8 | 16 | 32;
  kv_policy: KVPolicy;
  dram_offload_gb: number;
  max_num_seqs: number;
  early_exit_turn_cap: 1 | 2 | null;
  orchestrator_protocol: ProtocolType;
  enable_prefix_caching: boolean;
  enable_staleness_expiry: boolean;
  be_staleness_deadline_ms: number;
  warm_cache_fraction: number;
  feed_ttl_seconds: number;
  dlrm_max_batch_size: number;
  context_token_scale: number;
  min_prompt_tokens: number;
  decode_token_scale: number;
  shared_system_prefix_tokens: number;
  orch_cpu_cores: number;
  feed_cache_ram_gb: number;
  hardware: ClusterHardwareConfig;
  dlrm_v2: DLRMV2Config;
  ann_v2: ANNV2Config;
  feature_store: FeatureStoreConfig;
  coarse_ranker: CoarseRankerConfig;
  second_stage_reranker: SecondStageRerankerConfig;
  custom_stages: CustomStageConfig[];
  dag_nodes?: DAGNodeConfig[] | null;
  dag_edges?: DAGEdgeConfig[] | null;
}

export interface WorkloadConfig {
  lc_qps: number;
  feed_qps: number;
  burst_multiplier: number;
  drift_churn_rate_per_min: number;
  sla_lc_e2e_p99_ms: number;
  sla_lc_ttft_p99_ms: number;
  sla_feed_e2e_p99_ms: number;
  duration_seconds: number;
  warmup_seconds: number;
  active_user_pool: number;
  seed: number;
}

export interface CatalogLLMModel {
  id: LLMModelId;
  label: string;
  gpu_type: string;
  tp_size: number;
  dtype: string;
  kv_hbm_capacity_gib: number;
  kv_hbm_capacity_mb: number;
  prefill_512_ms: number | null;
  decode_bs1_ms: number | null;
  hourly_usd_per_gpu: number;
}

export interface CatalogGRBeam {
  beam_width: 4 | 8 | 16 | 32;
  p50_ms: number;
  p99_ms: number;
  est_capacity_qps_per_gpu: number;
}

export interface CatalogResponse {
  gpu_types: Array<{
    id: string;
    label: string;
    vram_gib: number;
    hourly_usd: number;
    calibration_error_e2e_p50_pct: number;
    calibration_error_e2e_p99_pct: number;
  }>;
  cpu_node_hourly_usd: number;
  detected_cluster_nic_gbps: number;
  interconnects: Array<{ id: InterconnectType; label: string }>;
  nic_tiers_gbps: number[];
  llm_models: CatalogLLMModel[];
  tools: {
    ann_search: { id: string; label: string; required: boolean; catalog_size: number; p50_c1_ms: number; shard_options: number[]; cpu_knee_cores: number };
    dlrm_ranker: {
      id: string;
      label: string;
      required: boolean;
      p50_b1_ms: number;
      emb_dims: number[];
      sparse_fields: number[];
      k_options: number[];
      mlp_sizes: string[];
      placements: Array<{ id: DLRMPlacement; label: string }>;
    };
    gr_onerec: { id: string; label: string; required: boolean; beams: CatalogGRBeam[] };
    feature_store?: { id: string; label: string; required: boolean };
    coarse_ranker?: { id: string; label: string; required: boolean };
    second_stage_reranker?: { id: string; label: string; required: boolean };
    custom_stage?: { id: string; label: string; required: boolean };
  };
  protocols: Array<{
    id: ProtocolType;
    label: string;
    p99_at_100qps_ms: number | null;
    p99_at_500qps_ms: number | null;
  }>;
  cluster_modes: Array<{ id: ClusterMode; label: string }>;
  kv_policies: Array<{ id: KVPolicy; label: string }>;
  routing_policies: Array<{ id: RoutingPolicy; label: string }>;
}

export interface PresetScenario {
  id: string;
  title: string;
  subtitle: string;
  paper_ref: string;
  blueprint: BlueprintConfig;
  compare_blueprint: BlueprintConfig;
  workload: WorkloadConfig;
}

export interface NodeTelemetryItem {
  status: HealthStatus;
  utilization_pct: number;
  hbm_pct?: number;
  peak_hbm_mb?: number;
  hbm_capacity_mb?: number;
  peak_queue_len: number;
  metric_primary: string;
  metric_secondary: string;
  gpus: number;
  cpu_cores?: number;
  dram_gb?: number;
  enabled: boolean;
}

export interface DiagnosticAlert {
  severity: 'critical' | 'warning' | 'info' | 'healthy';
  node: string;
  title: string;
  detail: string;
  action: string;
}

export interface SimulationKPIs {
  lc_goodput_qps: number;
  lc_slo_attainment: number;
  lc_completed: number;
  feed_completed: number;
  lc_e2e_p50_ms: number;
  lc_e2e_p99_ms: number;
  lc_ttft_p50_ms: number;
  lc_ttft_p99_ms: number;
  feed_e2e_p50_ms: number;
  feed_e2e_p99_ms: number;
  feed_cache_hit_rate: number;
  feed_fallback_rate: number;
  effective_hit_at_10: number;
  effective_ndcg_at_10: number;
  lc_hit_at_10: number;
  lc_ndcg_at_10: number;
  wasted_be_token_ratio: number;
  wasted_be_tokens: number;
  total_be_tokens: number;
  be_completed: number;
  be_cancelled: number;
  kv_evictions: number;
  kv_offloads: number;
  peak_hbm_kv_mb_per_replica: number;
  kv_hbm_capacity_mb: number;
  llm_gpu_utilization: number;
  total_gpus: number;
  total_cpu_cores: number;
  total_host_dram_gb: number;
  num_gpu_nodes: number;
  num_cpu_nodes: number;
  total_nodes: number;
  nic_utilization_pct: number;
  gpu_host_dram_pct: number;
  cpu_host_dram_pct: number;
  cpu_node_cpu_oversub_ratio: number;
  pcie_contention_factor: number;
  hourly_cost_usd: number;
  cost_per_1k_lc_usd: number;
  cost_per_1k_total_usd: number;
  goodput_per_dollar: number;
  utility_weighted_goodput: number;
  meets_all_sla: boolean;
  sim_wall_time_ms: number;
}

export interface BreakdownMs {
  orchestrator: number;
  llm_queue: number;
  llm_prefill: number;
  llm_decode: number;
  kv_recompute: number;
  kv_offload_reload: number;
  tool_ann: number;
  tool_gr: number;
  tool_dlrm: number;
  tool_feature_store: number;
  tool_coarse_ranker: number;
  tool_reranker: number;
  tool_custom: number;
  alltoall_comm: number;
  scatter_gather_tail: number;
  inter_node_nic: number;
  emb_dram_lookup: number;
  tool_queueing: number;
  feed_fallback_mean: number;
}

export interface Resources4DSummary {
  cluster_footprint: {
    num_gpu_nodes: number;
    num_cpu_nodes: number;
    total_nodes: number;
    total_gpus: number;
    gpu_node_total_cpus: number;
    cpu_node_total_cpus: number;
    total_cpu_cores: number;
    gpu_node_total_dram_gb: number;
    cpu_node_total_dram_gb: number;
    total_host_dram_gb: number;
    gpu_pool_hourly_usd: number;
    cpu_pool_hourly_usd: number;
    total_hourly_usd: number;
  };
  gpu_allocation: Record<string, number>;
  dlrm_hbm_oom: boolean;
  dlrm_effective_placement: DLRMPlacement;
  gpu_node_dram_used_gb: number;
  gpu_node_dram_capacity_gb: number;
  gpu_host_dram_oom: boolean;
  gpu_node_dram_breakdown_gb: Record<string, number>;
  cpu_node_dram_used_gb: number;
  cpu_node_dram_capacity_gb: number;
  cpu_host_dram_oom: boolean;
  cpu_node_dram_breakdown_gb: Record<string, number>;
  gpu_node_cpu_allocated: number;
  gpu_node_cpu_capacity: number;
  gpu_node_cpu_oversub_ratio: number;
  cpu_node_cpu_allocated: number;
  cpu_node_cpu_capacity: number;
  cpu_node_cpu_oversub_ratio: number;
  nic_utilization_pct: number;
  nic_gbps: number;
  pcie_contention_factor: number;
  effective_kv_offload_gb_per_replica: number;
  kv_offload_degraded_to_recompute: boolean;
  effective_feed_cache_users: number;
  feed_cache_ram_truncated: boolean;
}

export interface DAGValidationInfo {
  valid: boolean;
  errors: string[];
  warnings: string[];
  lc_tool_stages: string[][];
  fallback_stages: string[][];
}

export interface SimulationResponse {
  blueprint: BlueprintConfig;
  workload: WorkloadConfig;
  kpis: SimulationKPIs;
  breakdown_ms: BreakdownMs;
  resources_4d: Resources4DSummary;
  dag_validation: DAGValidationInfo;
  node_telemetry: Record<string, NodeTelemetryItem>;
  diagnostics: DiagnosticAlert[];
  topology_yaml: string;
}

export interface CompareDeltas {
  lc_goodput_delta_pct: number;
  lc_e2e_p99_delta_pct: number;
  lc_ttft_p99_delta_pct: number;
  feed_e2e_p99_delta_pct: number;
  effective_hit_at_10_delta_pp: number;
  effective_ndcg_at_10_delta_pp: number;
  feed_cache_hit_delta_pp: number;
  wasted_be_ratio_delta_pp: number;
  cost_per_1k_lc_delta_pct: number;
  utility_goodput_delta_pct: number;
}

export interface CompareResponse {
  baseline: SimulationResponse;
  candidate: SimulationResponse;
  deltas: CompareDeltas;
}

export interface AutoPlanRequest {
  total_gpu_budget: number;
  target_lc_qps: number;
  target_feed_qps: number;
  llm_model: LLMModelId;
  sla_lc_e2e_p99_ms: number;
  sla_lc_ttft_p99_ms: number;
  sla_feed_e2e_p99_ms: number;
  optimize_for: 'utility_weighted_goodput' | 'goodput_per_dollar' | 'min_p99';
  allow_early_exit: boolean;
  duration_seconds: number;
}

export interface AutoPlanCandidate {
  name: string;
  meets_all_sla: boolean;
  allocation: string;
  gr_enabled: boolean;
  routing_policy: RoutingPolicy;
  gr_beam_width: number;
  early_exit_turn_cap: number | null;
  lc_goodput_qps: number;
  lc_e2e_p99_ms: number;
  feed_e2e_p99_ms: number;
  effective_hit_at_10: number;
  effective_ndcg_at_10: number;
  cost_per_1k_lc_usd: number;
  goodput_per_dollar: number;
  utility_weighted_goodput: number;
  blueprint: BlueprintConfig;
}

export interface AutoPlanResponse {
  evaluated_candidates: number;
  elapsed_ms: number;
  optimize_for: string;
  recommended: AutoPlanCandidate | null;
  top_candidates: AutoPlanCandidate[];
}
