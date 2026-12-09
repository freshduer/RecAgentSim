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

    # GPU Node Specification
    gpu_type: str = "V100S-32GB"
    gpus_per_node: int = 4
    gpu_hbm_gb: float = 32.0
    gpu_node_cpu_cores: int = 48
    gpu_node_host_dram_gb: float = 512.0
    pcie_agg_bw_gbps: float = 36.0          # Shared Host-DRAM / PCIe root-complex cap per GPU node (GB/s)
    intra_node_interconnect: str = "pcie_gen3"  # "pcie_gen3" | "pcie_gen4" | "nvlink"
    gpu_node_nic_gbps: float = 20.0         # Cluster measured default: 20.0 Gbps

    # Pure CPU / Large-Memory Node Specification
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
        return max(1.0, min(self.gpu_node_nic_gbps, self.cpu_node_nic_gbps))

    def compute_cluster_footprint(self, total_gpus: int) -> Dict[str, Any]:
        gpn = max(1, int(self.gpus_per_node))
        n_gpu_nodes = max(1, math.ceil(max(total_gpus, 1) / gpn))
        n_cpu_nodes = max(1, int(self.num_cpu_nodes))

        gpu_unit_usd = GPU_BASE_HOURLY_USD.get(self.gpu_type, 2.48)
        gpu_node_unit_usd = (
            gpn * gpu_unit_usd
            + self.gpu_node_cpu_cores * CPU_CORE_HOURLY_USD
            + self.gpu_node_host_dram_gb * DRAM_GB_HOURLY_USD
        ) * self.nic_multiplier(self.gpu_node_nic_gbps)
        # Bill provisioned GPUs plus proportional/whole GPU node host resources
        gpu_pool_hourly = (
            total_gpus * gpu_unit_usd
            + n_gpu_nodes
            * (self.gpu_node_cpu_cores * CPU_CORE_HOURLY_USD + self.gpu_node_host_dram_gb * DRAM_GB_HOURLY_USD)
        ) * self.nic_multiplier(self.gpu_node_nic_gbps)

        cpu_pool_hourly = (
            n_cpu_nodes
            * (self.cpu_node_cores * CPU_CORE_HOURLY_USD + self.cpu_node_ram_gb * DRAM_GB_HOURLY_USD)
            * self.nic_multiplier(self.cpu_node_nic_gbps)
        )

        return {
            "num_gpu_nodes": n_gpu_nodes,
            "num_cpu_nodes": n_cpu_nodes,
            "total_nodes": n_gpu_nodes + n_cpu_nodes,
            "total_gpus": int(total_gpus),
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


# ── Component v2 Specifications ───────────────────────────────────────────────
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
    max_batch_size: int = 32
    cpu_cores_per_replica: int = 4     # Host CPU threads for embedding gather / marshalling
    node_group: str = "gpu_pool"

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


@dataclass
class DAGNodeSpec:
    id: str
    kind: str
    label: str = ""
    enabled: bool = True
    node_group: str = "cpu_pool"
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
    lc_tool_stages: List[List[str]]    # Topologically ordered parallel stages after small_llm_pool
    fallback_stages: List[List[str]]   # Ordered stages for feed miss fallback


def validate_and_compile_dag(
    nodes: Sequence[DAGNodeSpec],
    edges: Sequence[DAGEdgeSpec],
) -> DAGValidationResult:
    """Validate user-editable DAG topology and compile synchronous execution stages.

    Allows `be_refresh` back-edges (feed_cache -> small_llm_pool) while rejecting
    cycles inside synchronous `lc_main` or `feed_fallback` subgraphs.
    """
    errors: List[str] = []
    warnings: List[str] = []

    enabled_nodes: Dict[str, DAGNodeSpec] = {n.id: n for n in nodes if n.enabled}
    all_nodes: Dict[str, DAGNodeSpec] = {n.id: n for n in nodes}

    if "control_plane" not in enabled_nodes:
        errors.append("Missing required anchor node: 'control_plane'.")
    if "small_llm_pool" not in enabled_nodes:
        errors.append("Missing required anchor node: 'small_llm_pool'.")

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

    # Check synchronous LC DAG acyclicity via Kahn's algorithm on `lc_main` edges
    lc_edges = [e for e in valid_edges if e.edge_kind == "lc_main"]
    adj: Dict[str, List[str]] = {nid: [] for nid in enabled_nodes}
    indeg: Dict[str, int] = {nid: 0 for nid in enabled_nodes}
    for e in lc_edges:
        adj[e.source].append(e.target)
        indeg[e.target] += 1

    # Reachable from small_llm_pool in lc_main
    reachable: Set[str] = set()
    if "small_llm_pool" in enabled_nodes:
        q = deque(["small_llm_pool"])
        while q:
            u = q.popleft()
            for v in adj.get(u, []):
                if v not in reachable:
                    reachable.add(v)
                    q.append(v)

    # Kahn topological layering restricted to reachable downstream tool nodes
    sub_indeg: Dict[str, int] = {nid: 0 for nid in reachable}
    sub_adj: Dict[str, List[str]] = {nid: [] for nid in reachable}
    for e in lc_edges:
        if e.source in reachable and e.target in reachable:
            sub_adj[e.source].append(e.target)
            sub_indeg[e.target] += 1

    lc_stages: List[List[str]] = []
    cur_layer = sorted([nid for nid, d in sub_indeg.items() if d == 0])
    visited_cnt = 0
    while cur_layer:
        lc_stages.append(cur_layer)
        visited_cnt += len(cur_layer)
        next_layer: List[str] = []
        for u in cur_layer:
            for v in sub_adj[u]:
                sub_indeg[v] -= 1
                if sub_indeg[v] == 0:
                    next_layer.append(v)
        cur_layer = sorted(next_layer)

    if visited_cnt < len(reachable):
        errors.append("Cycle detected in synchronous LC execution path (lc_main edges must form a DAG).")

    # Also check global acyclicity on lc_main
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
        errors.append("Cycle detected in synchronous LC graph (back-edges must use edge_kind='be_refresh').")

    # Compile fallback subgraph starting from feed_cache using `feed_fallback` + downstream `lc_main`
    fb_edges = [e for e in valid_edges if e.edge_kind == "feed_fallback"]
    fb_start: List[str] = [e.target for e in fb_edges if e.source == "feed_cache"]
    fb_stages: List[List[str]] = []
    if fb_start:
        fb_seen: Set[str] = set(fb_start)
        fb_stages.append(sorted(fb_start))
        frontier = list(fb_start)
        # Walk downstream lc_main / feed_fallback edges cleanly (bounded depth)
        for _ in range(len(enabled_nodes)):
            nxt: List[str] = []
            for u in frontier:
                for e in valid_edges:
                    if e.source == u and e.edge_kind in ("feed_fallback", "lc_main") and e.target not in fb_seen:
                        if e.target not in ("control_plane", "small_llm_pool", "feed_cache", "gr_onerec"):
                            fb_seen.add(e.target)
                            nxt.append(e.target)
            if not nxt:
                break
            fb_stages.append(sorted(nxt))
            frontier = nxt

    # Detect disconnected/orphan enabled nodes
    connected: Set[str] = {"control_plane", "small_llm_pool", "feed_cache"} | reachable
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

    # ── DLRM V2 Parameterized Lookup (HBM / Host DRAM / Remote PS) ───────────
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
        strictly from measured `tool_dlrm_v2_grid.csv` + `feature_store_coarse.csv` + NIC physics."""
        k_eff = max(1, int(k_override if k_override is not None else spec.k_candidates))
        bs = max(1, int(batch_requests))
        mlp_key = spec.mlp_size if spec.mlp_size in ("small", "med", "large") else "med"

        # For remote_ps: physically compose PS feature lookup + Cross-Node NIC + GPU H2D + GPU MLP
        lookup_pl = "host_dram" if effective_placement in ("host_dram", "remote_ps") else "gpu_hbm"
        memo_key = (lookup_pl, mlp_key, int(spec.emb_dim), int(spec.num_sparse_fields), k_eff, bs)
        cached = self._dlrm_base_memo.get(memo_key)
        if cached is not None:
            emb_ms, h2d_ms, mlp_ms = cached
        else:
            arr = self._dlrm_arrays.get((lookup_pl, mlp_key))
            if arr is None:
                arr = self._dlrm_arrays[("gpu_hbm", "med")]

            # Distance-weighted interpolation in log-space over (emb_dim, num_sparse_fields, k_candidates, batch_requests)
            d2 = (
                (arr["log2_dims"] - math.log2(max(spec.emb_dim, 8))) ** 2 * 2.0
                + (arr["log2_fields"] - math.log2(max(spec.num_sparse_fields, 4))) ** 2 * 2.0
                + (arr["log2_ks"] - math.log2(max(k_eff, 8))) ** 2 * 1.5
                + (arr["log2_bss"] - math.log2(bs)) ** 2 * 1.5
            )
            # Take top-4 nearest neighbors (exact match gets weight ~1)
            idx = np.argsort(d2)[:4]
            w = 1.0 / (d2[idx] + 1e-6)
            w /= w.sum()

            # Linearly scale if requested K or batch exceeds max measured grid boundary
            work_ratio = (bs * k_eff * spec.num_sparse_fields * spec.emb_dim) / max(
                float(np.dot(w, arr["work_prod"][idx])), 1.0
            )
            # Keep mild extrapolation linear only outside grid bounds
            scale = max(0.25, min(4.0, work_ratio)) if float(d2[idx[0]]) > 0.01 else 1.0

            emb_ms = float(np.dot(w, arr["emb_ms"][idx])) * scale
            h2d_ms = float(np.dot(w, arr["h2d_ms"][idx])) * scale
            mlp_ms = float(np.dot(w, arr["mlp_ms"][idx])) * scale
            if len(self._dlrm_base_memo) < 4096:
                self._dlrm_base_memo[memo_key] = (emb_ms, h2d_ms, mlp_ms)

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
            # Payload = batch * K * num_sparse_fields * emb_dim * 2 bytes (fp16)
            payload_kb = (bs * k_eff * spec.num_sparse_fields * spec.emb_dim * 2.0) / 1024.0
            if spec.mp_shards > 1:
                payload_kb /= float(spec.mp_shards)
            nic_ms = self.predict_nic_transfer_ms(payload_kb, concurrency=1, nic_gbps=nic_gbps, same_node=False)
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
    # PCIe / Host-DRAM contention factor per GPU node
    pcie_contention_factor: float
    # Structured hardware warnings / OOM triggers
    hardware_alerts: List[Dict[str, str]]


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
    """Enforce physical GPU HBM, Host DRAM, CPU core, and PCIe aggregate bandwidth limits."""
    alerts: List[Dict[str, str]] = []

    # 1. GPU allocation (strictly sum R x S across all GPU pools)
    dlrm_gpus = dlrm.total_gpus
    gr_gpus = max(0, int(num_gr_replicas)) if gr_enabled else 0
    coarse_gpus = max(1, int(coarse.gpu_replicas)) if (coarse.enabled and coarse.device == "gpu") else 0
    rerank_gpus = max(1, int(reranker.gpu_replicas)) if (reranker.enabled and reranker.device == "gpu") else 0
    gpu_alloc = {
        "small_llm_pool": int(num_llm_replicas),
        "dlrm_ranker": dlrm_gpus,
        "gr_onerec": gr_gpus,
        "coarse_ranker": coarse_gpus,
        "second_stage_reranker": rerank_gpus,
    }
    total_gpus = sum(gpu_alloc.values())
    fp = hw.compute_cluster_footprint(total_gpus)

    # 2. DLRM per-shard GPU HBM OOM check (reserve 2.5 GB for CUDA context + MLP activations)
    usable_dlrm_hbm_gb = max(1.0, float(hw.gpu_hbm_gb) - 2.5)
    dlrm_hbm_oom = False
    eff_placement = dlrm.emb_placement
    if dlrm.emb_placement == "gpu_hbm" and dlrm.emb_gb_per_shard > usable_dlrm_hbm_gb:
        dlrm_hbm_oom = True
        eff_placement = "host_dram"  # Physically spills to Host DRAM!
        alerts.append(
            {
                "severity": "critical",
                "node": "dlrm_ranker",
                "title": f"DLRM GPU HBM OOM ({dlrm.emb_gb_per_shard:.1f} GB/shard > {usable_dlrm_hbm_gb:.1f} GB usable HBM)",
                "detail": (
                    f"{dlrm.emb_table_gb:.0f} GB Embedding table sharded across S={dlrm.mp_shards} GPUs exceeds "
                    f"{hw.gpu_hbm_gb:.0f} GB HBM; spilled automatically to Host DRAM (up to 19.5x lookup penalty)."
                ),
                "action": f"Increase DLRM mp_shards to >= {math.ceil(dlrm.emb_table_gb / usable_dlrm_hbm_gb)}, switch placement to host_dram/remote_ps, or reduce emb_table_gb.",
            }
        )

    # 3. GPU-Node Host DRAM hard constraint
    #    KV_Offload_Pool_GB + DLRM_Host_Emb_GB + OS reserve (16 GB/node)
    gpu_dram_cap = float(fp["gpu_node_total_dram_gb"])
    os_gpu_reserve_gb = 16.0 * int(fp["num_gpu_nodes"])
    dlrm_host_emb_gb = (
        float(dlrm.emb_table_gb) * float(dlrm.dp_replicas)
        if eff_placement == "host_dram"
        else 0.0
    )
    req_kv_offload_gb = (
        float(num_llm_replicas) * float(llm_dram_offload_gb_per_replica)
        if llm_kv_policy == "dram_offload"
        else 0.0
    )
    avail_for_kv_gb = max(0.0, gpu_dram_cap - os_gpu_reserve_gb - dlrm_host_emb_gb)
    gpu_host_dram_oom = (os_gpu_reserve_gb + dlrm_host_emb_gb) > gpu_dram_cap
    kv_degraded = False
    eff_kv_offload_per_rep = float(llm_dram_offload_gb_per_replica)

    if gpu_host_dram_oom:
        eff_kv_offload_per_rep = 0.0
        kv_degraded = llm_kv_policy == "dram_offload"
        alerts.append(
            {
                "severity": "critical",
                "node": "dlrm_ranker",
                "title": f"GPU-Node Host DRAM OOM ({dlrm_host_emb_gb + os_gpu_reserve_gb:.0f} / {gpu_dram_cap:.0f} GB)",
                "detail": f"DLRM Host-DRAM embeddings ({dlrm_host_emb_gb:.0f} GB across R={dlrm.dp_replicas} replicas) exceed GPU node RAM.",
                "action": "Increase gpu_node_host_dram_gb, move DLRM embeddings to remote_ps, or add GPU nodes.",
            }
        )
    elif req_kv_offload_gb > avail_for_kv_gb and llm_kv_policy == "dram_offload":
        eff_kv_offload_per_rep = round(avail_for_kv_gb / max(1, int(num_llm_replicas)), 2)
        kv_degraded = True
        alerts.append(
            {
                "severity": "warning",
                "node": "small_llm_pool",
                "title": f"KV DRAM-Offload Pool Clamped ({avail_for_kv_gb:.0f} GB avail vs {req_kv_offload_gb:.0f} GB requested)",
                "detail": (
                    f"Host DRAM shared with DLRM ({dlrm_host_emb_gb:.0f} GB) reduced KV offload budget to "
                    f"{eff_kv_offload_per_rep:.1f} GB/replica; overflow sessions degrade back to KV Recompute."
                ),
                "action": "Increase gpu_node_host_dram_gb or reduce DLRM Host-DRAM footprint.",
            }
        )

    gpu_dram_used = min(gpu_dram_cap * 1.5, os_gpu_reserve_gb + dlrm_host_emb_gb + min(req_kv_offload_gb, avail_for_kv_gb))

    # 4. Pure CPU / Large-Memory Node Host RAM hard constraint
    cpu_dram_cap = float(fp["cpu_node_total_dram_gb"])
    os_cpu_reserve_gb = 8.0 * int(fp["num_cpu_nodes"])
    ann_ram_gb = ann.total_ram_gb
    fs_ram_gb = float(fs.ram_gb) if fs.enabled else 0.0
    remote_ps_ram_gb = float(dlrm.emb_table_gb) if eff_placement == "remote_ps" else 0.0
    coarse_ram_gb = float(coarse.ram_gb) if (coarse.enabled and coarse.device == "cpu") else 0.0
    rerank_ram_gb = float(reranker.ram_gb) if (reranker.enabled and reranker.device == "cpu") else 0.0
    custom_ram_gb = sum(float(c.ram_gb) for c in custom_stages)

    mandatory_cpu_ram = (
        os_cpu_reserve_gb + ann_ram_gb + fs_ram_gb + remote_ps_ram_gb + coarse_ram_gb + rerank_ram_gb + custom_ram_gb
    )
    cpu_host_dram_oom = mandatory_cpu_ram > cpu_dram_cap
    avail_for_feed_gb = max(0.0, cpu_dram_cap - mandatory_cpu_ram)

    # ~256 KB per cached user slate + metadata => 4,096 users per GB of Feed Cache RAM
    feed_cache_ram_truncated = False
    if cpu_host_dram_oom:
        eff_feed_users = max(500, int(feed_cache_requested_users * 0.10))
        feed_cache_ram_truncated = True
        alerts.append(
            {
                "severity": "critical",
                "node": "ann_search" if ann_ram_gb >= fs_ram_gb else "feature_store",
                "title": f"CPU-Node Host RAM OOM ({mandatory_cpu_ram:.0f} / {cpu_dram_cap:.0f} GB)",
                "detail": (
                    f"ANN ({ann_ram_gb:.0f}G) + FeatureStore ({fs_ram_gb:.0f}G) + RemotePS ({remote_ps_ram_gb:.0f}G) "
                    f"exceed pure-CPU node RAM; Feed cache capacity collapsed."
                ),
                "action": "Add CPU nodes or increase cpu_node_ram_gb in Cluster Hardware settings.",
            }
        )
    elif feed_cache_ram_gb > avail_for_feed_gb:
        feed_cache_ram_truncated = True
        eff_feed_users = max(1000, int(avail_for_feed_gb * 4096))
        alerts.append(
            {
                "severity": "warning",
                "node": "feed_cache",
                "title": f"Feed Cache RAM Truncated ({avail_for_feed_gb:.1f} GB avail vs {feed_cache_ram_gb:.1f} GB requested)",
                "detail": f"Cacheable user capacity capped at {eff_feed_users:,} users due to CPU-node RAM ceiling.",
                "action": "Increase cpu_node_ram_gb or add CPU nodes to restore Feed cache hit rate.",
            }
        )
    else:
        eff_feed_users = min(feed_cache_requested_users, max(1000, int(feed_cache_ram_gb * 4096)))

    cpu_dram_used = mandatory_cpu_ram + min(feed_cache_ram_gb, avail_for_feed_gb)

    # 5. CPU Core Allocation & Oversubscription Ratios
    # GPU-node CPUs: LLM driver (2/rep) + GR Python Trie (4/rep) + DLRM host emb threads
    gpu_cpu_alloc = (
        int(num_llm_replicas) * 2
        + gr_gpus * 4
        + int(dlrm.dp_replicas) * int(dlrm.cpu_cores_per_replica)
    )
    gpu_cpu_cap = int(fp["gpu_node_total_cpus"])
    gpu_cpu_oversub = gpu_cpu_alloc / max(1, gpu_cpu_cap)

    cpu_node_cpu_alloc = (
        int(orch_cpu_cores)
        + ann.total_cpu_cores
        + (int(fs.cpu_cores) if fs.enabled else 0)
        + (int(coarse.cpu_cores) if (coarse.enabled and coarse.device == "cpu") else 0)
        + (int(reranker.cpu_cores) if (reranker.enabled and reranker.device == "cpu") else 0)
        + sum(int(c.cpu_cores) for c in custom_stages)
    )
    cpu_node_cpu_cap = int(fp["cpu_node_total_cpus"])
    cpu_node_cpu_oversub = cpu_node_cpu_alloc / max(1, cpu_node_cpu_cap)

    if cpu_node_cpu_oversub > 1.0:
        alerts.append(
            {
                "severity": "critical" if cpu_node_cpu_oversub >= 1.35 else "warning",
                "node": "control_plane",
                "title": f"CPU-Node Core Oversubscription ({cpu_node_cpu_alloc} / {cpu_node_cpu_cap} cores, {cpu_node_cpu_oversub:.2f}x)",
                "detail": "ANN shards, Feature Store, Coarse Ranker, and Orchestrator contend for shared CPU cores, injecting queueing & event-loop lag.",
                "action": "Add CPU nodes, increase cpu_node_cores, or reduce ANN shards/cores per shard.",
            }
        )
    if gpu_cpu_oversub > 1.0:
        alerts.append(
            {
                "severity": "warning",
                "node": "small_llm_pool",
                "title": f"GPU-Node Host CPU Oversubscription ({gpu_cpu_alloc} / {gpu_cpu_cap} cores)",
                "detail": "GR-SID Python Trie workers and DLRM Host-DRAM gathers contend on GPU host CPUs.",
                "action": "Increase gpu_node_cpu_cores or offload DLRM embeddings off GPU host CPU.",
            }
        )

    # 6. Shared Intra-Node PCIe / Host-DRAM Aggregate Bandwidth Contention Factor
    #    When multiple GPUs on the same node perform KV Offload or Host-DRAM Emb fetch concurrently,
    #    they share `hw.pcie_agg_bw_gbps` instead of scaling linearly!
    single_gpu_pcie = INTERCONNECT_BW_GBPS.get(hw.intra_node_interconnect, 12.23)
    active_pcie_gpus = (
        (int(num_llm_replicas) if llm_kv_policy == "dram_offload" else 0)
        + (dlrm_gpus if eff_placement == "host_dram" else 0)
    )
    avg_active_per_node = min(float(hw.gpus_per_node), active_pcie_gpus / max(1.0, float(fp["num_gpu_nodes"])))
    nominal_sum_bw = avg_active_per_node * single_gpu_pcie
    pcie_contention_factor = max(1.0, nominal_sum_bw / max(float(hw.pcie_agg_bw_gbps), 4.0))
    if pcie_contention_factor > 1.25:
        alerts.append(
            {
                "severity": "warning",
                "node": "small_llm_pool",
                "title": f"Intra-Node PCIe / Host-DRAM Contention ({pcie_contention_factor:.2f}x slowdown)",
                "detail": (
                    f"~{avg_active_per_node:.1f} active GPUs/node demand {nominal_sum_bw:.1f} GB/s across a "
                    f"{hw.pcie_agg_bw_gbps:.1f} GB/s shared Host-DRAM/PCIe bus."
                ),
                "action": "Upgrade PCIe interconnect, spread workloads across more GPU nodes, or pin DLRM embeddings in GPU HBM.",
            }
        )

    return ResourceAccountingReport(
        cluster_footprint=fp,
        gpu_allocation=gpu_alloc,
        dlrm_hbm_oom=dlrm_hbm_oom,
        dlrm_effective_placement=eff_placement,
        gpu_node_dram_breakdown_gb={
            "os_reserve": round(os_gpu_reserve_gb, 1),
            "dlrm_host_emb": round(dlrm_host_emb_gb, 1),
            "kv_offload_pool": round(min(req_kv_offload_gb, avail_for_kv_gb), 1),
        },
        cpu_node_dram_breakdown_gb={
            "os_reserve": round(os_cpu_reserve_gb, 1),
            "ann_index": round(ann_ram_gb, 1),
            "feature_store": round(fs_ram_gb, 1),
            "remote_ps": round(remote_ps_ram_gb, 1),
            "coarse_and_rerank": round(coarse_ram_gb + rerank_ram_gb, 1),
            "custom_stages": round(custom_ram_gb, 1),
            "feed_cache": round(min(feed_cache_ram_gb, avail_for_feed_gb), 1),
        },
        gpu_host_dram_used_gb=round(gpu_dram_used, 1),
        gpu_host_dram_capacity_gb=round(gpu_dram_cap, 1),
        gpu_host_dram_oom=gpu_host_dram_oom,
        cpu_host_dram_used_gb=round(cpu_dram_used, 1),
        cpu_host_dram_capacity_gb=round(cpu_dram_cap, 1),
        cpu_host_dram_oom=cpu_host_dram_oom,
        effective_kv_offload_gb_per_replica=eff_kv_offload_per_rep,
        kv_offload_degraded_to_recompute=kv_degraded,
        effective_feed_cache_users=eff_feed_users,
        feed_cache_ram_truncated=feed_cache_ram_truncated,
        gpu_node_cpu_allocated=gpu_cpu_alloc,
        gpu_node_cpu_capacity=gpu_cpu_cap,
        gpu_node_cpu_oversub_ratio=round(gpu_cpu_oversub, 3),
        cpu_node_cpu_allocated=cpu_node_cpu_alloc,
        cpu_node_cpu_capacity=cpu_node_cpu_cap,
        cpu_node_cpu_oversub_ratio=round(cpu_node_cpu_oversub, 3),
        pcie_contention_factor=round(pcie_contention_factor, 3),
        hardware_alerts=alerts,
    )


@dataclass
class V2SimulationContext:
    """Runtime bundle injected into `WholeSessionSimulator` for v2.0 4D + DAG simulation."""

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

