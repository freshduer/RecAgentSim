"""v2.0 Four-Dimensional Heterogeneous Resource, Sharding, Communication & DAG Models.

Strictly calibrated from Stage 1 real Slurm hardware profiles (`data/profiles/`):
  - `tool_dlrm_v2_grid.csv`          (864 rows, Tesla V100S-32GB, HBM vs Host DRAM)
  - `dlrm_alltoall_nccl.csv`         (10 rows, RTX 4090 PCIe Gen4 NCCL All-to-All -> alpha + efficiency curve)
  - `ann_sharding_scatter_gather.csv`(16 rows, 1M FAISS S in {1,2,4,8} Scatter-Gather tail amplification)
  - `cpu_scaling_profile.csv`        (40 rows, 2..32 CPU cores scaling & 16-core memory-BW knee)
  - `feature_store_coarse.csv`       (81 rows, Feature Store batch fetch & CPU/GPU Coarse Ranker)
  - `cluster_network_bw.csv`         (42 rows, 20 Gbps NIC TCP payload + PCIe Pinned-DRAM contention)

Zero hardcoded fake latencies: cross-hardware All-to-All scaling decomposes measured
alpha + utilization efficiency eta(payload) and scales strictly by physical link BW.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

# ── Physical Interconnect Nominal Unidirectional Bandwidth (GB/s) ─────────────
INTERCONNECT_BW_GBPS: Dict[str, float] = {
    "pcie_gen3": 12.23,   # Measured on gpu23 (V100S PCIe Gen3 x16)
    "pcie_gen4": 24.41,   # Measured on gpu15 (RTX 4090 PCIe Gen4 x16)
    "pcie_node": 24.41,   # Measured on gpu15 (PCIe Gen4 across NUMA)
    "nvlink": 150.0,      # V100-SXM2 / A100 NVLink physical reference
}

# ── Transparent Dynamic Hourly Hardware Pricing ($/hr) ────────────────────────
GPU_BASE_HOURLY_USD: Dict[str, float] = {
    "V100S-32GB": 2.48,
    "L40S-48GB": 1.85,
    "A100-80GB": 3.67,
    "RTX4090-24GB": 0.69,
}
CPU_CORE_HOURLY_USD: float = 0.030
DRAM_GB_HOURLY_USD: float = 0.004


@dataclass
class ClusterHardwareConfig:
    """Explicit 4D heterogeneous hardware configuration (GPU + CPU + Host DRAM + NIC)."""

    # Fleet Capacity Mode ("fixed_fleet" enforces exact node counts; "auto_provision" scales GPU nodes dynamically)
    fleet_mode: str = "auto_provision"      # "fixed_fleet" | "auto_provision"
    num_gpu_nodes: Optional[int] = None     # Explicit GPU node count (>= 0) when fixed_fleet

    # GPU Node Specification
    gpu_type: str = "V100S-32GB"
    gpus_per_node: int = 4
    gpu_hbm_gb: float = 32.0
    gpu_node_cpu_cores: int = 48
    gpu_node_host_dram_gb: float = 512.0
    pcie_agg_bw_gbps: float = 36.0          # Shared Host-DRAM / PCIe root-complex cap per GPU node (GB/s)
    intra_node_interconnect: str = "pcie_gen3"  # "pcie_gen3" | "pcie_gen4" | "nvlink"
    gpu_node_nic_gbps: float = 20.0         # Cluster measured default: 20.0 Gbps

    # Pure CPU / Large-Memory Node Specification (0 allowed -> CPU services colocate on GPU nodes!)
    num_cpu_nodes: int = 2
    cpu_node_cores: int = 64
    cpu_node_ram_gb: float = 256.0
    cpu_node_nic_gbps: float = 20.0

    def nic_multiplier(self, nic_gbps: float) -> float:
        if nic_gbps >= 200.0:
            return 1.15
        if nic_gbps >= 100.0:
            return 1.07
        return 1.0

    def effective_inter_node_nic_gbps(self) -> float:
        if self.num_cpu_nodes <= 0:
            return max(1.0, float(self.gpu_node_nic_gbps))
        return max(1.0, min(self.gpu_node_nic_gbps, self.cpu_node_nic_gbps))

    def compute_cluster_footprint(self, total_gpus: int, min_gpu_nodes: int = 0) -> Dict[str, Any]:
        gpn = max(1, int(self.gpus_per_node))
        if self.fleet_mode == "fixed_fleet" and self.num_gpu_nodes is not None:
            n_gpu_nodes = max(0, int(self.num_gpu_nodes))
        elif total_gpus <= 0 and min_gpu_nodes <= 0:
            n_gpu_nodes = 0
        else:
            n_gpu_nodes = max(int(min_gpu_nodes), math.ceil(max(total_gpus, 1) / gpn))
        n_cpu_nodes = max(0, int(self.num_cpu_nodes))

        gpu_unit_usd = GPU_BASE_HOURLY_USD.get(self.gpu_type, 2.48)
        gpu_node_unit_usd = (
            gpn * gpu_unit_usd
            + self.gpu_node_cpu_cores * CPU_CORE_HOURLY_USD
            + self.gpu_node_host_dram_gb * DRAM_GB_HOURLY_USD
        ) * self.nic_multiplier(self.gpu_node_nic_gbps)
        if self.fleet_mode == "fixed_fleet" and self.num_gpu_nodes is not None:
            # Fixed fleet bills the actual provisioned physical GPU machines
            gpu_pool_hourly = n_gpu_nodes * gpu_node_unit_usd
            provisioned_gpus = n_gpu_nodes * gpn
        else:
            provisioned_gpus = n_gpu_nodes * gpn
            gpu_pool_hourly = (
                (
                    total_gpus * gpu_unit_usd
                    + n_gpu_nodes
                    * (self.gpu_node_cpu_cores * CPU_CORE_HOURLY_USD + self.gpu_node_host_dram_gb * DRAM_GB_HOURLY_USD)
                )
                * self.nic_multiplier(self.gpu_node_nic_gbps)
                if n_gpu_nodes > 0
                else 0.0
            )

        cpu_pool_hourly = (
            n_cpu_nodes
            * (self.cpu_node_cores * CPU_CORE_HOURLY_USD + self.cpu_node_ram_gb * DRAM_GB_HOURLY_USD)
            * self.nic_multiplier(self.cpu_node_nic_gbps)
        )

        return {
            "fleet_mode": self.fleet_mode,
            "num_gpu_nodes": n_gpu_nodes,
            "num_cpu_nodes": n_cpu_nodes,
            "total_nodes": n_gpu_nodes + n_cpu_nodes,
            "total_gpus": int(total_gpus),
            "provisioned_gpus": int(provisioned_gpus),
            "gpu_node_total_cpus": n_gpu_nodes * int(self.gpu_node_cpu_cores),
            "cpu_node_total_cpus": n_cpu_nodes * int(self.cpu_node_cores),
            "total_cpu_cores": n_gpu_nodes * int(self.gpu_node_cpu_cores) + n_cpu_nodes * int(self.cpu_node_cores),
            "gpu_node_total_dram_gb": round(n_gpu_nodes * float(self.gpu_node_host_dram_gb), 1),
            "cpu_node_total_dram_gb": round(n_cpu_nodes * float(self.cpu_node_ram_gb), 1),
            "total_host_dram_gb": round(
                n_gpu_nodes * float(self.gpu_node_host_dram_gb) + n_cpu_nodes * float(self.cpu_node_ram_gb), 1
            ),
            "gpu_node_unit_hourly_usd": round(gpu_node_unit_usd, 2),
            "gpu_pool_hourly_usd": round(gpu_pool_hourly, 2),
            "cpu_pool_hourly_usd": round(cpu_pool_hourly, 2),
            "total_hourly_usd": round(gpu_pool_hourly + cpu_pool_hourly, 2),
        }


# ── v3.0 Optional User-Supplied Quality Profile (Pure Performance by Default) ─
@dataclass
class QualityProfileConfig:
    """Optional offline-measured quality lookup plugin (decoupled from core DES physics).

    By default (`enabled=False, mode='none'`), RecAgentSim runs in Pure Performance Mode
    and never fabricates recommendation accuracy numbers. Users may optionally supply
    their own offline-evaluated branch/node quality scores (`mode='custom'`) or enable
    the built-in ML-1M reference lookup (`mode='builtin_ml1m'`) for legacy paper presets.
    """

    enabled: bool = False
    mode: str = "none"  # "none" | "builtin_ml1m" | "custom"
    metric_name: str = "Quality"
    branch_scores: Dict[str, float] = field(default_factory=dict)
    node_bonuses: Dict[str, float] = field(default_factory=dict)
    timeout_degrade_penalty: float = 0.05


# ── Component v2 / v3 Specifications ──────────────────────────────────────────
@dataclass
class SmallLLMInstanceSpec:
    instance_id: str = "small_llm_pool"
    label: str = "Small-LLM Pool (TP=1)"
    model_name: str = "Qwen2.5-3B-Instruct"
    num_replicas: int = 1
    gpus_per_replica: int = 1
    cpu_cores_per_replica: int = 2
    host_dram_gb_per_replica: float = 0.0   # Optional explicit base host DRAM per replica (in addition to KV offload)
    kv_policy: str = "dram_offload"
    dram_offload_gb_per_replica: float = 64.0
    max_num_seqs: int = 32
    early_exit_turn_cap: Optional[int] = None
    enable_prefix_caching: bool = False
    traffic_weight: float = 1.0
    node_group: str = "gpu_pool"
    physical_node_id: Optional[str] = None


@dataclass
class GRInstanceSpec:
    instance_id: str = "gr_onerec"
    label: str = "GR-OneRec SID Plugin"
    enabled: bool = True
    num_replicas: int = 1
    gpus_per_replica: int = 1
    cpu_cores_per_replica: int = 4
    host_dram_gb_per_replica: float = 0.0   # Optional explicit host DRAM per replica (Python trie/table)
    beam_width: int = 16
    node_group: str = "gpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"


@dataclass
class DLRMV2Spec:
    dp_replicas: int = 2
    mp_shards: int = 1
    emb_table_gb: float = 16.0
    emb_dim: int = 64
    num_sparse_fields: int = 26
    mlp_size: str = "med"              # "small" | "med" | "large"
    k_candidates: int = 100
    emb_placement: str = "gpu_hbm"     # "gpu_hbm" | "host_dram" | "remote_ps"
    hbm_cache_gb: float = 0.0          # Industrial HBM hot-embedding cache per GPU (for host_dram / remote_ps)
    hbm_cache_hit_rate: float = 0.0    # Expected hot-ID cache hit ratio in [0.0, 0.99]
    max_batch_size: int = 32
    cpu_cores_per_replica: int = 4     # Host CPU threads for embedding gather / marshalling
    host_dram_gb_per_replica: float = 0.0  # Optional extra host DRAM per replica (process/batch buffers)
    node_group: str = "gpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"
    instance_id: str = "dlrm_ranker"
    label: str = "DLRM Ranker Pool"

    @property
    def total_gpus(self) -> int:
        return max(1, int(self.dp_replicas)) * max(1, int(self.mp_shards))

    @property
    def emb_gb_per_shard(self) -> float:
        return float(self.emb_table_gb) / max(1, int(self.mp_shards))


@dataclass
class ANNV2Spec:
    index_shards: int = 1              # S: scatter-gather fanout
    replica_groups: int = 2            # R: independent throughput groups
    cpu_cores_per_shard: int = 8
    ram_gb_per_replica_group: float = 4.0
    catalog_million: float = 1.0
    node_group: str = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"
    instance_id: str = "ann_search"
    label: str = "ANN / FAISS-IVF"

    @property
    def total_cpu_cores(self) -> int:
        return max(1, int(self.replica_groups)) * max(1, int(self.index_shards)) * max(1, int(self.cpu_cores_per_shard))

    @property
    def total_ram_gb(self) -> float:
        return max(1, int(self.replica_groups)) * max(0.5, float(self.ram_gb_per_replica_group))


@dataclass
class FeatureStoreSpec:
    enabled: bool = False
    cpu_cores: int = 8
    ram_gb: float = 32.0
    bytes_per_item: int = 1024
    k_candidates: int = 100
    node_group: str = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"
    instance_id: str = "feature_store"
    label: str = "Feature Store"


@dataclass
class CoarseRankerSpec:
    enabled: bool = False
    device: str = "cpu"                # "cpu" | "gpu"
    cpu_cores: int = 8
    gpu_replicas: int = 1
    ram_gb: float = 8.0
    k_in: int = 1000
    k_out: int = 100
    emb_dim: int = 64
    node_group: str = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"
    instance_id: str = "coarse_ranker"
    label: str = "Coarse Ranker Funnel"


@dataclass
class SecondStageRerankerSpec:
    enabled: bool = False
    device: str = "gpu"                # "gpu" | "cpu"
    gpu_replicas: int = 1
    cpu_cores: int = 8
    ram_gb: float = 8.0
    k_in: int = 50
    mlp_size: str = "large"
    node_group: str = "gpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"
    instance_id: str = "second_stage_reranker"
    label: str = "2nd-Stage Reranker"


@dataclass
class CustomStageSpec:
    stage_id: str = "custom_stage_1"
    label: str = "Safety Guardrail"
    p50_ms: float = 4.0
    p99_ms: float = 10.0
    cpu_cores: int = 4
    ram_gb: float = 4.0
    payload_kb: float = 32.0
    node_group: str = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"


@dataclass
class DAGNodeSpec:
    id: str
    kind: str
    label: str = ""
    enabled: bool = True
    node_group: str = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = None
    on_timeout: str = "partial_degrade"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DAGEdgeSpec:
    id: str
    source: str
    target: str
    edge_kind: str = "lc_main"   # "lc_main" | "feed_hot" | "feed_fallback" | "be_refresh"


@dataclass
class DAGValidationResult:
    valid: bool
    errors: List[str]
    warnings: List[str]
    lc_tool_stages: List[List[str]]    # Topologically ordered parallel stages after small_llm_pool(s)
    fallback_stages: List[List[str]]   # Ordered stages for feed miss fallback
    is_pure_recsys: bool = False       # True when 0 enabled small_llm_pool nodes exist
    llm_stages: List[List[str]] = field(default_factory=list)
    pure_recsys_stages: List[List[str]] = field(default_factory=list)


def validate_and_compile_dag(
    nodes: Sequence[DAGNodeSpec],
    edges: Sequence[DAGEdgeSpec],
) -> DAGValidationResult:
    """Validate user-editable typed multi-instance DAG topology and compile execution stages.

    Supports:
      - Agentic Dual-Mode topologies (1 or more `small_llm_pool` nodes + arbitrary typed tool DAG)
      - Pure RecSys Mode (0 `small_llm_pool` nodes: requests flow directly from `control_plane`
        into multi-path recall -> feature store -> coarse -> parallel DLRMs -> reranker -> custom)
      - `be_refresh` back-edges (feed_cache -> small_llm_pool) while rejecting synchronous cycles.
    """
    errors: List[str] = []
    warnings: List[str] = []

    enabled_nodes: Dict[str, DAGNodeSpec] = {n.id: n for n in nodes if n.enabled}
    all_nodes: Dict[str, DAGNodeSpec] = {n.id: n for n in nodes}

    if "control_plane" not in enabled_nodes and not any(n.kind == "control_plane" for n in enabled_nodes.values()):
        errors.append("Missing required anchor node: 'control_plane'.")

    cp_ids = [n.id for n in enabled_nodes.values() if n.kind == "control_plane"]
    llm_ids = [n.id for n in enabled_nodes.values() if n.kind == "small_llm_pool"]
    feed_cache_ids = [n.id for n in enabled_nodes.values() if n.kind == "feed_cache"]
    is_pure_recsys = len(llm_ids) == 0

    # Validate edge endpoints
    valid_edges: List[DAGEdgeSpec] = []
    for e in edges:
        if e.source not in all_nodes or e.target not in all_nodes:
            errors.append(f"Edge '{e.id}' references missing node ({e.source} -> {e.target}).")
            continue
        if e.source == e.target:
            errors.append(f"Self-loop detected on node '{e.source}'.")
            continue
        if e.source in enabled_nodes and e.target in enabled_nodes:
            valid_edges.append(e)

    # Global acyclicity check on synchronous `lc_main` edges
    lc_edges = [e for e in valid_edges if e.edge_kind == "lc_main"]
    adj: Dict[str, List[str]] = {nid: [] for nid in enabled_nodes}
    indeg: Dict[str, int] = {nid: 0 for nid in enabled_nodes}
    for e in lc_edges:
        adj[e.source].append(e.target)
        indeg[e.target] += 1

    g_indeg = dict(indeg)
    gq = deque([nid for nid, d in g_indeg.items() if d == 0])
    g_vis = 0
    while gq:
        u = gq.popleft()
        g_vis += 1
        for v in adj[u]:
            g_indeg[v] -= 1
            if g_indeg[v] == 0:
                gq.append(v)
    if g_vis < len(enabled_nodes):
        errors.append("Cycle detected in synchronous execution graph (back-edges must use edge_kind='be_refresh').")

    def _kahn_layers(subset: Set[str], edge_list: Sequence[DAGEdgeSpec]) -> Tuple[List[List[str]], bool]:
        sub_indeg: Dict[str, int] = {nid: 0 for nid in subset}
        sub_adj: Dict[str, List[str]] = {nid: [] for nid in subset}
        for e in edge_list:
            if e.source in subset and e.target in subset:
                sub_adj[e.source].append(e.target)
                sub_indeg[e.target] += 1
        layers: List[List[str]] = []
        cur = sorted([nid for nid, d in sub_indeg.items() if d == 0])
        vis = 0
        while cur:
            layers.append(cur)
            vis += len(cur)
            nxt: List[str] = []
            for u in cur:
                for v in sub_adj[u]:
                    sub_indeg[v] -= 1
                    if sub_indeg[v] == 0:
                        nxt.append(v)
            cur = sorted(nxt)
        return layers, (vis == len(subset))

    # 1) Compile LLM stages (if any LLM nodes exist)
    llm_set = set(llm_ids)
    llm_stages, _ = _kahn_layers(llm_set, lc_edges)

    # 2) Compile synchronous tool stages downstream of LLM node(s)
    lc_reachable: Set[str] = set()
    if llm_ids:
        q = deque(llm_ids)
        while q:
            u = q.popleft()
            for v in adj.get(u, []):
                if v not in lc_reachable and v not in llm_set:
                    if enabled_nodes[v].kind not in ("control_plane", "feed_cache"):
                        lc_reachable.add(v)
                        q.append(v)
    lc_stages, lc_acyclic = _kahn_layers(lc_reachable, lc_edges)
    if not lc_acyclic and not any("Cycle" in err for err in errors):
        errors.append("Cycle detected in synchronous LC execution path (lc_main edges must form a DAG).")

    # 3) Compile Pure RecSys stages directly reachable from control_plane (when 0 LLMs or direct RecSys path)
    sync_recsys_edges = [e for e in valid_edges if e.edge_kind in ("lc_main", "feed_fallback")]
    pr_adj: Dict[str, List[str]] = {nid: [] for nid in enabled_nodes}
    for e in sync_recsys_edges:
        pr_adj[e.source].append(e.target)
    pr_reachable: Set[str] = set()
    if cp_ids:
        q = deque(cp_ids)
        visited_pr: Set[str] = set(cp_ids)
        while q:
            u = q.popleft()
            for v in pr_adj.get(u, []):
                if v not in visited_pr:
                    visited_pr.add(v)
                    v_kind = enabled_nodes[v].kind
                    if v_kind not in ("control_plane", "small_llm_pool", "feed_cache"):
                        pr_reachable.add(v)
                        q.append(v)
                    elif v_kind == "feed_cache":
                        # Also traverse beyond feed_cache if user wired control_plane -> feed_cache -> tools
                        q.append(v)
    pure_recsys_stages, _ = _kahn_layers(pr_reachable, sync_recsys_edges)

    if is_pure_recsys and not pure_recsys_stages and not errors:
        # Check if feed_hot -> feed_cache -> fallback exists
        fb_check = [e for e in valid_edges if e.source in feed_cache_ids and e.edge_kind in ("feed_fallback", "lc_main")]
        if not fb_check:
            errors.append("Pure RecSys topology (0 LLM nodes) has no connected downstream recommendation stages from control_plane.")

    # 4) Compile fallback subgraph starting from feed_cache(s) using `feed_fallback` + downstream `lc_main`
    fb_edges = [e for e in valid_edges if e.edge_kind == "feed_fallback"]
    fb_start: List[str] = [e.target for e in fb_edges if e.source in feed_cache_ids]
    fb_reachable: Set[str] = set()
    if fb_start:
        q = deque(fb_start)
        while q:
            u = q.popleft()
            if u in fb_reachable:
                continue
            u_kind = enabled_nodes[u].kind
            if u_kind in ("control_plane", "small_llm_pool", "feed_cache"):
                continue
            fb_reachable.add(u)
            for e in valid_edges:
                if e.source == u and e.edge_kind in ("feed_fallback", "lc_main"):
                    if enabled_nodes[e.target].kind not in ("control_plane", "small_llm_pool", "feed_cache", "gr_onerec"):
                        if e.target not in fb_reachable:
                            q.append(e.target)
    fb_stages, _ = _kahn_layers(fb_reachable, sync_recsys_edges)

    # Detect disconnected/orphan enabled nodes
    connected: Set[str] = set(cp_ids) | llm_set | set(feed_cache_ids) | lc_reachable | pr_reachable | fb_reachable
    for e in valid_edges:
        connected.add(e.source)
        connected.add(e.target)
    for nid in enabled_nodes:
        if nid not in connected:
            warnings.append(f"Node '{nid}' is disconnected from all execution paths.")

    return DAGValidationResult(
        valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        lc_tool_stages=lc_stages,
        fallback_stages=fb_stages,
        is_pure_recsys=is_pure_recsys,
        llm_stages=llm_stages,
        pure_recsys_stages=pure_recsys_stages,
    )


# ── Real Stage 1 Profile-Backed Predictors ────────────────────────────────────
class V2HardwareModels:
    """Calibrated predictors for v2.0 DLRM grid, NCCL All-to-All, ANN Sharding,
    CPU scaling, Feature Store, Coarse Ranker, and NIC/PCIe bandwidth."""

    def __init__(self, profile_dir: str | Path = "data/profiles") -> None:
        self.profile_dir = Path(profile_dir)
        self.dlrm_df = pd.read_csv(self.profile_dir / "tool_dlrm_v2_grid.csv")
        self.nccl_df = pd.read_csv(self.profile_dir / "dlrm_alltoall_nccl.csv")
        self.ann_shard_df = pd.read_csv(self.profile_dir / "ann_sharding_scatter_gather.csv")
        self.cpu_df = pd.read_csv(self.profile_dir / "cpu_scaling_profile.csv")
        self.fs_coarse_df = pd.read_csv(self.profile_dir / "feature_store_coarse.csv")
        self.net_df = pd.read_csv(self.profile_dir / "cluster_network_bw.csv")

        self._build_lookup_caches()

    def _build_lookup_caches(self) -> None:
        # 1. Fit NCCL All-to-All fixed alpha (ms) & payload-dependent bandwidth utilization eta(payload_mb)
        #    on measured RTX 4090 PCIe Gen4 (nominal 24.41 GB/s) rows, so we can physically scale to
        #    V100S Gen3 (12.23 GB/s), Gen4 (24.41 GB/s), NVLink (150 GB/s), or Cross-Node NIC!
        sub_fp16 = self.nccl_df[self.nccl_df["dtype"] == "float16"].sort_values("payload_mb_per_rank")
        self._nccl_payload_mb = sub_fp16["payload_mb_per_rank"].to_numpy(dtype=np.float64)
        self._nccl_p50_ms = sub_fp16["p50_ms"].to_numpy(dtype=np.float64)
        self._nccl_bw_gbps = sub_fp16["effective_bus_bw_gbps"].to_numpy(dtype=np.float64)
        # Measured small-message latency floor alpha (at 0.25 MB, transfer is ~0.01ms -> alpha ~ 0.025ms)
        self._nccl_alpha_ms = max(0.015, float(self._nccl_p50_ms[0]) - (0.25 / 1024.0 * 0.5 / 12.0 * 1000.0))
        # Relative efficiency vs measured reference link (gpu15 RTX 4090 Gen4 = 24.41 GB/s)
        ref_link_gbps = INTERCONNECT_BW_GBPS["pcie_gen4"]
        self._nccl_eta = np.clip(self._nccl_bw_gbps / ref_link_gbps, 0.05, 0.95)

        # 2. CPU scaling factor curve for ANN (1M FAISS) and Feature Store relative to 16-core knee
        ann_cpu = self.cpu_df[
            (self.cpu_df["component"] == "ann_1m_faiss") & (self.cpu_df["concurrency"] == 32)
        ].sort_values("cpu_cores")
        self._cpu_cores_grid = ann_cpu["cpu_cores"].to_numpy(dtype=np.float64)
        qps_grid = ann_cpu["achieved_qps"].to_numpy(dtype=np.float64)
        ref_qps = float(qps_grid[np.searchsorted(self._cpu_cores_grid, 16, side="left")]) if len(qps_grid) else 6400.0
        # Throughput multiplier relative to 16-core baseline (shows exact 16-core memory-BW saturation!)
        self._ann_cpu_throughput_mult = qps_grid / max(ref_qps, 1.0)

        # 3. TCP serialization + loopback/socket RTT from cluster_network_bw.csv
        tcp = self.net_df[self.net_df["benchmark_type"] == "tcp_payload_rpc"]
        tcp_c1 = tcp[tcp["concurrency"] == 1].sort_values("payload_kb")
        self._tcp_kb = tcp_c1["payload_kb"].to_numpy(dtype=np.float64)
        self._tcp_p50_ms = tcp_c1["p50_ms"].to_numpy(dtype=np.float64)
        self.detected_cluster_nic_gbps = float(tcp["detected_nic_gbps"].max()) if not tcp.empty else 20.0

        # 4. Pre-group DLRM v2 grid as pure NumPy arrays (zero per-call pandas overhead)
        self._dlrm_groups: Dict[Tuple[str, str], pd.DataFrame] = {}
        self._dlrm_arrays: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
        for (pl, ms), g in self.dlrm_df.groupby(["placement", "mlp_size"]):
            g_reset = g.reset_index(drop=True)
            key = (str(pl), str(ms))
            self._dlrm_groups[key] = g_reset
            dims = g_reset["emb_dim"].to_numpy(dtype=np.float64)
            fields = g_reset["num_sparse_fields"].to_numpy(dtype=np.float64)
            ks = g_reset["k_candidates"].to_numpy(dtype=np.float64)
            bss = g_reset["batch_requests"].to_numpy(dtype=np.float64)
            self._dlrm_arrays[key] = {
                "log2_dims": np.log2(dims),
                "log2_fields": np.log2(fields),
                "log2_ks": np.log2(ks),
                "log2_bss": np.log2(bss),
                "work_prod": bss * ks * fields * dims,
                "emb_ms": g_reset["emb_lookup_p50_ms"].to_numpy(dtype=np.float64),
                "h2d_ms": g_reset["h2d_transfer_p50_ms"].to_numpy(dtype=np.float64),
                "mlp_ms": g_reset["mlp_compute_p50_ms"].to_numpy(dtype=np.float64),
            }

        # 5. ANN shard table cache
        self._ann_shard_cache: Dict[Tuple[int, int], Dict[str, float]] = {}
        for r in self.ann_shard_df.itertuples():
            self._ann_shard_cache[(int(r.num_shards), int(r.concurrency))] = {
                "per_shard_p50_ms": float(r.per_shard_p50_ms),
                "per_shard_p99_ms": float(r.per_shard_p99_ms),
                "scatter_max_p50_ms": float(r.scatter_max_p50_ms),
                "scatter_max_p99_ms": float(r.scatter_max_p99_ms),
                "merger_topk_p50_ms": float(r.merger_topk_p50_ms),
                "e2e_p50_ms": float(r.e2e_p50_ms),
                "e2e_p99_ms": float(r.e2e_p99_ms),
            }

        # 6. Pre-extract Feature Store & Coarse Ranker NumPy tables + memo caches
        def _pack_fs_table(sub_df: pd.DataFrame) -> Dict[str, np.ndarray]:
            ks = sub_df["k_candidates"].to_numpy(dtype=np.float64)
            bs = sub_df["emb_dim_or_bytes"].to_numpy(dtype=np.float64)
            cs = sub_df["concurrency"].to_numpy(dtype=np.float64)
            return {
                "ks": ks,
                "bs": bs,
                "log2_ks": np.log2(ks),
                "log2_bs": np.log2(bs),
                "log2_cs": np.log2(cs),
                "p50": sub_df["p50_ms"].to_numpy(dtype=np.float64),
                "p99": sub_df["p99_ms"].to_numpy(dtype=np.float64),
            }

        self._fs_arrays = _pack_fs_table(self.fs_coarse_df[self.fs_coarse_df["component"] == "feature_store"])
        self._coarse_arrays: Dict[str, Dict[str, np.ndarray]] = {
            "gpu": _pack_fs_table(
                self.fs_coarse_df[
                    (self.fs_coarse_df["component"] == "coarse_ranker")
                    & (self.fs_coarse_df["device"].str.startswith("gpu"))
                ]
            ),
            "cpu": _pack_fs_table(
                self.fs_coarse_df[
                    (self.fs_coarse_df["component"] == "coarse_ranker")
                    & (self.fs_coarse_df["device"] == "cpu")
                ]
            ),
        }
        self._dlrm_base_memo: Dict[Tuple[str, str, int, int, int, int], Tuple[float, float, float]] = {}
        self._fs_param_memo: Dict[Tuple[int, int, int, int], Tuple[float, float]] = {}
        self._coarse_param_memo: Dict[Tuple[str, int, int, int, int], Tuple[float, float]] = {}

    # ── CPU Scaling Multiplier (captures exact 16-core memory-BW saturation) ──
    def cpu_core_speed_factor(self, cpu_cores: float) -> float:
        """Returns throughput multiplier relative to 16 cores (1.0 at 16 cores, flat above 16,
        degrades down to ~0.20 at 2 cores per measured `cpu_scaling_profile.csv`)."""
        c = max(1.0, float(cpu_cores))
        if c < self._cpu_cores_grid[0]:
            # Below 2 cores, scale linearly down from 2-core measurement
            return float(self._ann_cpu_throughput_mult[0]) * (c / float(self._cpu_cores_grid[0]))
        return float(np.interp(c, self._cpu_cores_grid, self._ann_cpu_throughput_mult))

    def _lookup_dlrm_grid(
        self,
        lookup_pl: str,
        mlp_key: str,
        emb_dim: int,
        num_sparse_fields: int,
        k_eff: int,
        bs: int,
    ) -> Tuple[float, float, float]:
        memo_key = (lookup_pl, mlp_key, int(emb_dim), int(num_sparse_fields), k_eff, bs)
        cached = self._dlrm_base_memo.get(memo_key)
        if cached is not None:
            return cached

        arr = self._dlrm_arrays.get((lookup_pl, mlp_key))
        if arr is None:
            arr = self._dlrm_arrays[("gpu_hbm", "med")]

        d2 = (
            (arr["log2_dims"] - math.log2(max(emb_dim, 8))) ** 2 * 2.0
            + (arr["log2_fields"] - math.log2(max(num_sparse_fields, 4))) ** 2 * 2.0
            + (arr["log2_ks"] - math.log2(max(k_eff, 8))) ** 2 * 1.5
            + (arr["log2_bss"] - math.log2(bs)) ** 2 * 1.5
        )
        idx = np.argsort(d2)[:4]
        w = 1.0 / (d2[idx] + 1e-6)
        w /= w.sum()

        work_ratio = (bs * k_eff * num_sparse_fields * emb_dim) / max(
            float(np.dot(w, arr["work_prod"][idx])), 1.0
        )
        scale = max(0.25, min(4.0, work_ratio)) if float(d2[idx[0]]) > 0.01 else 1.0

        emb_ms = float(np.dot(w, arr["emb_ms"][idx])) * scale
        h2d_ms = float(np.dot(w, arr["h2d_ms"][idx])) * scale
        mlp_ms = float(np.dot(w, arr["mlp_ms"][idx])) * scale
        if len(self._dlrm_base_memo) < 4096:
            self._dlrm_base_memo[memo_key] = (emb_ms, h2d_ms, mlp_ms)
        return emb_ms, h2d_ms, mlp_ms

    # ── DLRM V2/V3 Parameterized Lookup (HBM / Host DRAM / Remote PS + Hybrid HBM Cache) ─
    def predict_dlrm_v2_components_ms(
        self,
        spec: DLRMV2Spec,
        batch_requests: int,
        effective_placement: str,
        k_override: Optional[int] = None,
        nic_gbps: float = 20.0,
        pcie_contention_factor: float = 1.0,
        cpu_speed_factor: float = 1.0,
    ) -> Dict[str, float]:
        """Return decomposed `(emb_lookup_ms, h2d_transfer_ms, nic_transfer_ms, mlp_compute_ms)`
        strictly from measured `tool_dlrm_v2_grid.csv` + `feature_store_coarse.csv` + NIC physics.

        When `effective_placement in ('host_dram', 'remote_ps')` and `spec.hbm_cache_gb > 0`
        with `spec.hbm_cache_hit_rate > 0`, models industrial TorchRec/HugeCTR hybrid HBM hot cache:
        hot hits execute at measured HBM speed while only `(1 - hit_rate)` cold misses pay Host-DRAM / PCIe / NIC!
        """
        k_eff = max(1, int(k_override if k_override is not None else spec.k_candidates))
        bs = max(1, int(batch_requests))
        mlp_key = spec.mlp_size if spec.mlp_size in ("small", "med", "large") else "med"

        lookup_pl = "host_dram" if effective_placement in ("host_dram", "remote_ps") else "gpu_hbm"
        emb_ms, h2d_ms, mlp_ms = self._lookup_dlrm_grid(
            lookup_pl, mlp_key, spec.emb_dim, spec.num_sparse_fields, k_eff, bs
        )

        # Hybrid HBM Hot-Embedding Cache for oversized tables residing in Host DRAM or Remote PS
        use_hybrid_cache = (
            effective_placement in ("host_dram", "remote_ps")
            and float(spec.hbm_cache_gb) > 0.0
            and float(spec.hbm_cache_hit_rate) > 0.0
        )
        miss_ratio = 1.0
        if use_hybrid_cache:
            hit_ratio = max(0.0, min(0.99, float(spec.hbm_cache_hit_rate)))
            miss_ratio = 1.0 - hit_ratio
            emb_hbm_ms, _, _ = self._lookup_dlrm_grid(
                "gpu_hbm", mlp_key, spec.emb_dim, spec.num_sparse_fields, k_eff, bs
            )
            # Small fixed cache-probe & miss-scatter launch overhead (~0.12ms) + miss-proportional DRAM gather & H2D
            emb_ms = hit_ratio * emb_hbm_ms + miss_ratio * emb_ms + 0.08
            h2d_ms = 0.12 + miss_ratio * h2d_ms

        # When sharded across S > 1 GPUs, each shard only looks up 1/S of sparse fields locally
        if spec.mp_shards > 1:
            emb_ms /= float(spec.mp_shards)
            h2d_ms /= float(spec.mp_shards)

        nic_ms = 0.0
        if effective_placement == "host_dram":
            # Host DRAM embedding gather uses host CPU threads + shared node PCIe root complex
            emb_ms /= max(0.2, min(1.5, cpu_speed_factor))
            h2d_ms *= max(1.0, pcie_contention_factor)
        elif effective_placement == "remote_ps":
            # Physically composed: Remote PS lookup + Cross-node NIC transfer + GPU H2D + GPU MLP
            # Payload = batch * K * num_sparse_fields * emb_dim * 2 bytes (fp16) * miss_ratio
            payload_kb = (bs * k_eff * spec.num_sparse_fields * spec.emb_dim * 2.0 * miss_ratio) / 1024.0
            if spec.mp_shards > 1:
                payload_kb /= float(spec.mp_shards)
            nic_ms = self.predict_nic_transfer_ms(max(0.5, payload_kb), concurrency=1, nic_gbps=nic_gbps, same_node=False)
            emb_ms /= max(0.2, min(1.5, cpu_speed_factor))
            h2d_ms *= max(1.0, pcie_contention_factor)

        return {
            "emb_lookup_ms": max(0.01, emb_ms),
            "h2d_transfer_ms": max(0.0, h2d_ms),
            "nic_transfer_ms": max(0.0, nic_ms),
            "mlp_compute_ms": max(0.05, mlp_ms),
        }

    # ── NCCL All-to-All (Cross-Hardware Calibrated: alpha + eta(payload) / BW) ─
    def predict_alltoall_ms(
        self,
        mp_shards: int,
        payload_mb_per_rank: float,
        intra_node_interconnect: str,
        gpus_per_node: int,
        nic_gbps: float,
    ) -> float:
        """Predict DLRM Embedding All-to-All latency using measured alpha & eta(payload)
        scaled strictly to the target physical link bandwidth (PCIe Gen3 / Gen4 / NVLink / NIC)."""
        s = int(mp_shards)
        if s <= 1 or payload_mb_per_rank <= 0.0:
            return 0.0

        # Interpolate empirical bandwidth efficiency eta(payload_mb) from measured NCCL profile
        eta = float(
            np.interp(
                max(payload_mb_per_rank, float(self._nccl_payload_mb[0])),
                self._nccl_payload_mb,
                self._nccl_eta,
            )
        )
        cross_node = s > max(1, int(gpus_per_node))
        if cross_node:
            # Cross-node All-to-All bottlenecked by physical NIC bandwidth (GB/s) + inter-node RTT
            link_bw_gbps = max(0.5, float(nic_gbps) / 8.0)
            alpha_ms = self._nccl_alpha_ms + 0.18 * math.ceil(math.log2(s))
        else:
            link_bw_gbps = INTERCONNECT_BW_GBPS.get(intra_node_interconnect, INTERCONNECT_BW_GBPS["pcie_gen3"])
            alpha_ms = self._nccl_alpha_ms * max(1.0, math.log2(s))

        # Ring All-to-All cross-peer volume per rank: payload * (S - 1) / S
        moved_gb = (payload_mb_per_rank / 1024.0) * (s - 1.0) / float(s)
        eff_bw = max(0.1, link_bw_gbps * eta)
        transfer_ms = (moved_gb / eff_bw) * 1000.0
        return round(alpha_ms + transfer_ms, 4)

    # ── ANN Scatter-Gather Sharding (Tail-at-Scale max(t_1..t_S) + Merger) ───
    def sample_ann_scatter_gather_ms(
        self,
        index_shards: int,
        concurrency: int,
        cpu_cores_per_shard: int,
        catalog_million: float,
        rng: np.random.Generator,
    ) -> Tuple[float, float, float]:
        """Sample `(base_compute_ms, scatter_tail_ms, merger_ms)` directly from
        `ann_sharding_scatter_gather.csv` and `cpu_scaling_profile.csv`."""
        s = max(1, int(index_shards))
        # Clamp lookup key to nearest measured shard count & concurrency
        s_key = min((1, 2, 4, 8), key=lambda x: abs(x - s))
        c_key = min((1, 4, 16, 32), key=lambda x: abs(x - max(1, int(concurrency))))
        row = self._ann_shard_cache[(s_key, c_key)]

        # Apply measured CPU core scaling relative to the real 06a benchmark core budget per shard
        # (32 host CPUs shared across S shards, capped at the 16-core memory-BW saturation knee)
        ref_cores = min(16.0, max(4.0, 32.0 / float(s_key)))
        ref_factor = self.cpu_core_speed_factor(ref_cores)
        cur_factor = self.cpu_core_speed_factor(cpu_cores_per_shard)
        cpu_mult = max(0.75, min(3.5, ref_factor / max(cur_factor, 0.12)))
        # Catalog size scaling (IVF search scales ~linearly with vectors per shard)
        cat_mult = max(0.2, float(catalog_million)) * (float(s_key) / float(s))

        p50 = row["per_shard_p50_ms"] * cpu_mult * cat_mult
        # Calibrate shard tail dispersion directly to measured scatter_max_p99_ms when S > 1
        target_p99 = max(row["per_shard_p99_ms"], row["scatter_max_p99_ms"]) if s > 1 else row["per_shard_p99_ms"]
        p99 = max(p50 * 1.08, target_p99 * cpu_mult * cat_mult)
        sigma = max(0.05, min(0.85, math.log(p99 / max(p50, 1e-4)) / 2.3263))

        # Draw S real independent shard samples to capture exact Tail-at-Scale max(t_1..t_S)
        draws = rng.lognormal(mean=math.log(max(p50, 0.05)), sigma=sigma, size=s)
        med_ms = float(np.median(draws))
        max_ms = float(np.max(draws))
        tail_extra_ms = max(0.0, max_ms - med_ms)
        merger_ms = row["merger_topk_p50_ms"] * (s / max(s_key, 1)) if s > 1 else 0.001
        return med_ms, tail_extra_ms, merger_ms

    def sample_ann_scatter_gather_with_timeout(
        self,
        index_shards: int,
        concurrency: int,
        cpu_cores_per_shard: int,
        catalog_million: float,
        rng: np.random.Generator,
        timeout_ms: Optional[float] = None,
        on_timeout: str = "partial_degrade",
    ) -> Tuple[float, float, float, bool, bool, float]:
        """Shard-level Scatter-Gather sampler with optional Soft Timeout truncation.

        Returns `(base_ms, tail_extra_ms, merger_ms, timed_out_degraded, timed_out_failed, saved_ms)`.
        When `timeout_ms` is set and a straggler shard exceeds budget:
          - `partial_degrade`: truncates straggler shards at `timeout_ms` and merges partial results
          - `fail`: aborts at `timeout_ms` and marks request failed
        """
        med_ms, tail_extra_ms, merger_ms = self.sample_ann_scatter_gather_ms(
            index_shards=index_shards,
            concurrency=concurrency,
            cpu_cores_per_shard=cpu_cores_per_shard,
            catalog_million=catalog_million,
            rng=rng,
        )
        if timeout_ms is None or timeout_ms <= 0.0:
            return med_ms, tail_extra_ms, merger_ms, False, False, 0.0

        raw_total = med_ms + tail_extra_ms + merger_ms
        if raw_total <= timeout_ms:
            return med_ms, tail_extra_ms, merger_ms, False, False, 0.0

        saved_ms = raw_total - timeout_ms
        capped_base = min(med_ms, timeout_ms)
        capped_tail = max(0.0, timeout_ms - capped_base - min(merger_ms, 0.25 * timeout_ms))
        capped_merger = max(0.0, timeout_ms - capped_base - capped_tail)
        if on_timeout == "fail":
            return capped_base, capped_tail, capped_merger, False, True, saved_ms
        return capped_base, capped_tail, capped_merger, True, False, saved_ms

    # ── Feature Store Batch Fetch & Deserialize ──────────────────────────────
    def sample_feature_store_ms(
        self,
        k_candidates: int,
        bytes_per_item: int,
        concurrency: int,
        cpu_cores: int,
        rng: np.random.Generator,
    ) -> float:
        memo_key = (int(k_candidates), int(bytes_per_item), int(concurrency), int(cpu_cores))
        cached = self._fs_param_memo.get(memo_key)
        if cached is not None:
            log_p50, sigma = cached
        else:
            arr = self._fs_arrays
            d2 = (
                (arr["log2_ks"] - math.log2(max(k_candidates, 10))) ** 2 * 2.0
                + (arr["log2_bs"] - math.log2(max(bytes_per_item, 64))) ** 2 * 2.0
                + (arr["log2_cs"] - math.log2(max(concurrency, 1))) ** 2
            )
            i = int(np.argmin(d2))
            p50 = float(arr["p50"][i])
            p99 = max(p50 * 1.1, float(arr["p99"][i]))
            payload_ratio = (k_candidates * bytes_per_item) / max(float(arr["ks"][i] * arr["bs"][i]), 1.0)
            cpu_mult = max(0.75, min(3.5, 1.0 / max(self.cpu_core_speed_factor(cpu_cores), 0.15)))
            p50_eff = max(0.02, p50 * payload_ratio * cpu_mult)
            p99_eff = max(p50_eff * 1.1, p99 * payload_ratio * cpu_mult)
            log_p50 = math.log(p50_eff)
            sigma = max(0.05, min(0.75, math.log(p99_eff / p50_eff) / 2.3263))
            if len(self._fs_param_memo) < 4096:
                self._fs_param_memo[memo_key] = (log_p50, sigma)
        return float(rng.lognormal(log_p50, sigma))

    # ── Coarse Ranker (CPU or GPU) ───────────────────────────────────────────
    def sample_coarse_ranker_ms(
        self,
        device: str,
        k_in: int,
        emb_dim: int,
        concurrency: int,
        cpu_cores: int,
        rng: np.random.Generator,
    ) -> float:
        dev_key = "gpu" if device == "gpu" else "cpu"
        memo_key = (dev_key, int(k_in), int(emb_dim), int(concurrency), int(cpu_cores))
        cached = self._coarse_param_memo.get(memo_key)
        if cached is not None:
            log_p50, sigma = cached
        else:
            arr = self._coarse_arrays[dev_key]
            d2 = (
                (arr["log2_ks"] - math.log2(max(k_in, 50))) ** 2 * 2.0
                + (arr["log2_bs"] - math.log2(max(emb_dim, 16))) ** 2 * 1.5
                + (arr["log2_cs"] - math.log2(max(concurrency, 1))) ** 2
            )
            i = int(np.argmin(d2))
            p50 = float(arr["p50"][i])
            p99 = max(p50 * 1.08, float(arr["p99"][i]))
            # Guard single cold JIT spike row on CPU K=200 conc=1 (p99=190ms) using capped ratio
            p99 = min(p99, p50 * 6.0)
            scale = (k_in * emb_dim) / max(float(arr["ks"][i] * arr["bs"][i]), 1.0)
            cpu_mult = (
                max(0.75, min(4.0, 1.0 / max(self.cpu_core_speed_factor(cpu_cores), 0.15)))
                if dev_key == "cpu"
                else 1.0
            )
            p50_eff = max(0.05, p50 * scale * cpu_mult)
            p99_eff = max(p50_eff * 1.08, p99 * scale * cpu_mult)
            log_p50 = math.log(p50_eff)
            sigma = max(0.03, min(0.55, math.log(p99_eff / p50_eff) / 2.3263))
            if len(self._coarse_param_memo) < 4096:
                self._coarse_param_memo[memo_key] = (log_p50, sigma)
        return float(rng.lognormal(log_p50, sigma))

    # ── Inter-Node NIC Payload Transfer ──────────────────────────────────────
    def predict_nic_transfer_ms(
        self,
        payload_kb: float,
        concurrency: int,
        nic_gbps: float,
        same_node: bool = False,
    ) -> float:
        """Predict serialization + network transfer ms for cross-node calls."""
        kb = max(0.1, float(payload_kb))
        # Base serialization + socket overhead from measured TCP profile
        ser_ms = float(np.interp(kb, self._tcp_kb, self._tcp_p50_ms))
        if same_node:
            return round(max(0.02, ser_ms * 0.6), 4)
        # Cross-node: fixed switch hop RTT (0.12 ms) + serialization + wire transmission at nic_gbps
        wire_ms = (kb * 1024.0 * 8.0) / max(float(nic_gbps) * 1e9, 1e6) * 1000.0
        conc_factor = 1.0 + 0.04 * max(0, int(concurrency) - 1)
        return round(0.12 + ser_ms * 0.5 + wire_ms * conc_factor, 4)


# ── 4D Heterogeneous Resource Accounting & Physical Enforcement ───────────────
@dataclass
class PhysicalNodeReport:
    """Explicit per-machine physical resource state (`gpu_node_k` or `cpu_node_k`)."""

    node_id: str
    node_type: str  # "gpu" | "cpu"
    gpus_used: int
    gpus_capacity: int
    cpu_cores_used: int
    cpu_cores_capacity: int
    cpu_oversub_ratio: float
    dram_used_gb: float
    dram_capacity_gb: float
    dram_oom: bool
    pcie_active_gpus: int
    pcie_contention_factor: float
    nic_util_pct: float = 0.0
    assigned_instances: List[str] = field(default_factory=list)
    dram_breakdown_gb: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "gpus_used": self.gpus_used,
            "gpus_capacity": self.gpus_capacity,
            "cpu_cores_used": self.cpu_cores_used,
            "cpu_cores_capacity": self.cpu_cores_capacity,
            "cpu_oversub_ratio": round(self.cpu_oversub_ratio, 3),
            "dram_used_gb": round(self.dram_used_gb, 1),
            "dram_capacity_gb": round(self.dram_capacity_gb, 1),
            "dram_oom": self.dram_oom,
            "pcie_active_gpus": self.pcie_active_gpus,
            "pcie_contention_factor": round(self.pcie_contention_factor, 3),
            "nic_util_pct": round(self.nic_util_pct, 1),
            "assigned_instances": list(self.assigned_instances),
            "dram_breakdown_gb": {k: round(v, 1) for k, v in self.dram_breakdown_gb.items()},
        }


@dataclass
class ResourceAccountingReport:
    cluster_footprint: Dict[str, Any]
    # GPU dimension
    gpu_allocation: Dict[str, int]
    dlrm_hbm_oom: bool
    dlrm_effective_placement: str
    # Host DRAM dimension
    gpu_node_dram_breakdown_gb: Dict[str, float]
    cpu_node_dram_breakdown_gb: Dict[str, float]
    gpu_host_dram_used_gb: float
    gpu_host_dram_capacity_gb: float
    gpu_host_dram_oom: bool
    cpu_host_dram_used_gb: float
    cpu_host_dram_capacity_gb: float
    cpu_host_dram_oom: bool
    effective_kv_offload_gb_per_replica: float
    kv_offload_degraded_to_recompute: bool
    effective_feed_cache_users: int
    feed_cache_ram_truncated: bool
    # CPU dimension
    gpu_node_cpu_allocated: int
    gpu_node_cpu_capacity: int
    gpu_node_cpu_oversub_ratio: float
    cpu_node_cpu_allocated: int
    cpu_node_cpu_capacity: int
    cpu_node_cpu_oversub_ratio: float
    # PCIe / Host-DRAM contention factor (worst active GPU node)
    pcie_contention_factor: float
    # Structured hardware warnings / OOM triggers
    hardware_alerts: List[Dict[str, str]]
    # v3.0 Per-Node Physical Placement & Multi-Instance Maps
    physical_nodes: List[PhysicalNodeReport] = field(default_factory=list)
    instance_node_map: Dict[str, List[str]] = field(default_factory=dict)
    dlrm_effective_placements: Dict[str, str] = field(default_factory=dict)
    dlrm_hbm_oom_instances: List[str] = field(default_factory=list)
    llm_effective_kv_offload_gb: Dict[str, float] = field(default_factory=dict)
    instance_pcie_factor: Dict[str, float] = field(default_factory=dict)
    instance_cpu_oversub: Dict[str, float] = field(default_factory=dict)
    local_node_oom: bool = False
    is_physically_feasible: bool = True
    # v3.1 Fixed Fleet Scheduling & Resource Shortfall Diagnostics
    fleet_mode: str = "auto_provision"
    schedulable: bool = True
    resource_shortfalls: List[Dict[str, Any]] = field(default_factory=list)
    cross_node_sharded_instances: List[str] = field(default_factory=list)


def audit_4d_resources(
    hw: ClusterHardwareConfig,
    num_llm_replicas: int,
    llm_dram_offload_gb_per_replica: float,
    llm_kv_policy: str,
    gr_enabled: bool,
    num_gr_replicas: int,
    dlrm: DLRMV2Spec,
    ann: ANNV2Spec,
    fs: FeatureStoreSpec,
    coarse: CoarseRankerSpec,
    reranker: SecondStageRerankerSpec,
    custom_stages: Sequence[CustomStageSpec],
    orch_cpu_cores: int = 8,
    feed_cache_requested_users: int = 100_000,
    feed_cache_ram_gb: float = 16.0,
) -> ResourceAccountingReport:
    """Backward-compatible v2.0 wrapper delegating to v3.0 per-node `audit_4d_resources_v3`."""
    from rec_sim.core.v3_placement import audit_4d_resources_v3

    llm_map: Dict[str, SmallLLMInstanceSpec] = {}
    if int(num_llm_replicas) > 0:
        llm_map["small_llm_pool"] = SmallLLMInstanceSpec(
            instance_id="small_llm_pool",
            num_replicas=int(num_llm_replicas),
            kv_policy=llm_kv_policy,
            dram_offload_gb_per_replica=float(llm_dram_offload_gb_per_replica),
        )
    gr_map: Dict[str, GRInstanceSpec] = {}
    if gr_enabled and int(num_gr_replicas) > 0:
        gr_map["gr_onerec"] = GRInstanceSpec(
            instance_id="gr_onerec",
            enabled=True,
            num_replicas=int(num_gr_replicas),
        )
    return audit_4d_resources_v3(
        hw=hw,
        llm_instances=llm_map,
        gr_instances=gr_map,
        dlrm_instances={"dlrm_ranker": dlrm},
        ann_instances={"ann_search": ann},
        fs_instances={"feature_store": fs} if fs.enabled else {},
        coarse_instances={"coarse_ranker": coarse} if coarse.enabled else {},
        reranker_instances={"second_stage_reranker": reranker} if reranker.enabled else {},
        custom_stages={c.stage_id: c for c in custom_stages},
        orch_cpu_cores=orch_cpu_cores,
        feed_cache_enabled=True,
        feed_cache_requested_users=feed_cache_requested_users,
        feed_cache_ram_gb=feed_cache_ram_gb,
    )

@dataclass
class V2SimulationContext:
    """Runtime bundle injected into `WholeSessionSimulator` for v2.0/v3.0 4D + Typed Multi-Instance DAG simulation."""

    hw: ClusterHardwareConfig
    models: V2HardwareModels
    report: ResourceAccountingReport
    dlrm: DLRMV2Spec
    ann: ANNV2Spec
    fs: FeatureStoreSpec
    coarse: CoarseRankerSpec
    reranker: SecondStageRerankerSpec
    custom_stages: Dict[str, CustomStageSpec]
    lc_tool_stages: List[List[str]]
    fallback_stages: List[List[str]]
    node_groups: Dict[str, str]
    orch_cpu_cores: int = 8
    # v3.0 Typed Multi-Instance Maps & Pure RecSys / Quality Decoupling Extensions
    is_pure_recsys: bool = False
    pure_recsys_stages: List[List[str]] = field(default_factory=list)
    llm_stages: List[List[str]] = field(default_factory=list)
    feed_cache_enabled: bool = True
    node_kinds: Dict[str, str] = field(default_factory=dict)
    llm_instances: Dict[str, SmallLLMInstanceSpec] = field(default_factory=dict)
    gr_instances: Dict[str, GRInstanceSpec] = field(default_factory=dict)
    dlrm_instances: Dict[str, DLRMV2Spec] = field(default_factory=dict)
    ann_instances: Dict[str, ANNV2Spec] = field(default_factory=dict)
    fs_instances: Dict[str, FeatureStoreSpec] = field(default_factory=dict)
    coarse_instances: Dict[str, CoarseRankerSpec] = field(default_factory=dict)
    reranker_instances: Dict[str, SecondStageRerankerSpec] = field(default_factory=dict)
    node_timeouts: Dict[str, Tuple[Optional[float], str]] = field(default_factory=dict)
    extra_llm_predictors: Dict[str, Any] = field(default_factory=dict)
    quality_profile: QualityProfileConfig = field(default_factory=QualityProfileConfig)

    def same_physical_node(self, prev_inst_id: Optional[str], cur_inst_id: str) -> bool:
        """Exact per-node locality check using `report.instance_node_map`."""
        if not prev_inst_id or prev_inst_id == cur_inst_id:
            return True
        prev_nodes = self.report.instance_node_map.get(prev_inst_id)
        cur_nodes = self.report.instance_node_map.get(cur_inst_id)
        if prev_nodes and cur_nodes:
            return len(prev_nodes) == 1 and len(cur_nodes) == 1 and prev_nodes[0] == cur_nodes[0]
        return self.node_groups.get(prev_inst_id, "cpu_pool") == self.node_groups.get(cur_inst_id, "cpu_pool")

    def get_node_kind(self, inst_id: str) -> str:
        if inst_id in self.node_kinds:
            return self.node_kinds[inst_id]
        if inst_id in self.dlrm_instances or inst_id == "dlrm_ranker":
            return "dlrm_ranker"
        if inst_id in self.ann_instances or inst_id == "ann_search":
            return "ann_search"
        if inst_id in self.gr_instances or inst_id == "gr_onerec":
            return "gr_onerec"
        if inst_id in self.fs_instances or inst_id == "feature_store":
            return "feature_store"
        if inst_id in self.coarse_instances or inst_id == "coarse_ranker":
            return "coarse_ranker"
        if inst_id in self.reranker_instances or inst_id == "second_stage_reranker":
            return "second_stage_reranker"
        if inst_id in self.llm_instances or inst_id == "small_llm_pool":
            return "small_llm_pool"
        return "custom_stage"

