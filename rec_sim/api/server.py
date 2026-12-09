"""Rec-Vidur Visual Blueprint Studio — v2.0 Real Simulation FastAPI Backend.

100% backed by the Phase 2/3 calibrated `WholeSessionSimulator` & `RecAutoPlanner`
plus v2.0 Stage 1 real hardware profiles (`V2HardwareModels`):
  - Four-Dimensional Heterogeneous Resource Model (GPU + CPU + Host DRAM + NIC)
  - Parameterized DLRM (`dp_replicas` x `mp_shards`, Emb size/dim/fields, HBM/Host-DRAM/Remote-PS, All-to-All)
  - Distributed ANN Sharding (`index_shards` x `replica_groups`, Scatter-Gather Tail-at-Scale)
  - Generalized User-Editable DAG Execution (Feature Store, Coarse Ranker, 2nd-Stage Reranker, Custom Stages)

Single-port deployment (automatically serves `studio_ui/dist`):
    .venv/bin/python -m uvicorn rec_sim.api.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field
import yaml

from rec_sim.core.session_engine import WholeSessionSimulator
from rec_sim.core.v2_resources import (
    ANNV2Spec,
    ClusterHardwareConfig,
    CoarseRankerSpec,
    CustomStageSpec,
    DAGEdgeSpec,
    DAGNodeSpec,
    DLRMV2Spec,
    FeatureStoreSpec,
    SecondStageRerankerSpec,
    V2HardwareModels,
    V2SimulationContext,
    audit_4d_resources,
    validate_and_compile_dag,
)
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import TrajectoryLookupTable, generate_open_loop_trace
from rec_sim.planner.rec_search import (
    CPU_NODE_HOURLY_USD,
    GPU_HOURLY_USD,
    CandidateConfig,
    RecAutoPlanner,
    SLAConstraints,
    _scale_event_prompts,
)

# ── Repository Paths ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = REPO_ROOT / "data" / "profiles"
TRACE_PARQUET = REPO_ROOT / "data" / "traces" / "offline_trajectories.parquet"
STUDIO_DIST_DIR = REPO_ROOT / "studio_ui" / "dist"


# ── Process-Wide Calibration Cache ────────────────────────────────────────────
class _EngineRegistry:
    def __init__(self) -> None:
        self._trace_table: Optional[TrajectoryLookupTable] = None
        self._bundles: Dict[Tuple[str, str], HardwareCalibrationBundle] = {}
        self._v2_models: Optional[V2HardwareModels] = None
        self._catalog_cache: Optional[Dict[str, Any]] = None

    def get_trace_table(self) -> TrajectoryLookupTable:
        if self._trace_table is None:
            self._trace_table = TrajectoryLookupTable(TRACE_PARQUET)
        return self._trace_table

    def get_bundle(self, llm_model: str, protocol: str) -> HardwareCalibrationBundle:
        key = (llm_model, protocol)
        bundle = self._bundles.get(key)
        if bundle is None:
            bundle = HardwareCalibrationBundle(
                model_name=llm_model,
                profile_dir=PROFILE_DIR,
                ann_backend="faiss_ivf",
                ann_catalog_size=1000000,
                gr_beam_width=16,
                orchestrator_transport=protocol,
                fast_init=True,
            )
            self._bundles[key] = bundle
        return bundle

    def get_v2_models(self) -> V2HardwareModels:
        if self._v2_models is None:
            self._v2_models = V2HardwareModels(PROFILE_DIR)
        return self._v2_models

    def get_catalog(self) -> Dict[str, Any]:
        if self._catalog_cache is not None:
            return self._catalog_cache

        gr_df = pd.read_csv(PROFILE_DIR / "tool_gr_onerec_sid.csv")
        ann_df = pd.read_csv(PROFILE_DIR / "tool_ann_search.csv")
        dlrm_df = pd.read_csv(PROFILE_DIR / "tool_dlrm_ranker.csv")
        orch_df = pd.read_csv(PROFILE_DIR / "orchestrator_overhead.csv")
        v2m = self.get_v2_models()

        model_files = [
            ("Qwen2.5-3B-Instruct", PROFILE_DIR / "llm_prefill_decode_qwen_qwen2.5-3b-instruct.csv"),
            ("Qwen2.5-7B-Instruct", PROFILE_DIR / "llm_prefill_decode_qwen_qwen2.5-7b-instruct.csv"),
        ]
        models = []
        for model_name, csv_path in model_files:
            if not csv_path.exists():
                continue
            sub = pd.read_csv(csv_path)
            b = self.get_bundle(model_name, "grpc")
            pf_512 = sub[(sub["phase"] == "prefill") & (sub["prompt_len"] == 512) & (sub["batch_size"] == 1)]
            dec_1 = sub[(sub["phase"] == "decode") & (sub["batch_size"] == 1)]
            models.append(
                {
                    "id": model_name,
                    "label": model_name,
                    "gpu_type": "V100S-32GB",
                    "tp_size": 1,
                    "dtype": "float16",
                    "kv_hbm_capacity_gib": round(b.llm.usable_kv_mb / 1024.0, 2),
                    "kv_hbm_capacity_mb": round(b.llm.usable_kv_mb, 1),
                    "prefill_512_ms": round(float(pf_512["p50_ms"].mean()), 2) if not pf_512.empty else None,
                    "decode_bs1_ms": round(float(dec_1["per_token_p50_ms"].mean()), 2) if not dec_1.empty else None,
                    "hourly_usd_per_gpu": GPU_HOURLY_USD["V100S-32GB"],
                }
            )

        gr_beams = []
        for bw in [4, 8, 16, 32]:
            sub = gr_df[(gr_df["beam_width"] == bw) & (gr_df["concurrency"] == 1)]
            if sub.empty:
                continue
            p50 = float(sub["p50_ms"].iloc[0])
            p99 = float(sub["p99_ms"].iloc[0])
            gr_beams.append(
                {
                    "beam_width": bw,
                    "p50_ms": round(p50, 2),
                    "p99_ms": round(p99, 2),
                    "est_capacity_qps_per_gpu": round(1000.0 / max(p50, 1.0), 2),
                }
            )

        ann_1m = ann_df[(ann_df["backend"] == "faiss_ivf") & (ann_df["catalog_size"] == 1000000)]
        ann_c1 = ann_1m[ann_1m["concurrency"] == 1]
        dlrm_b1 = dlrm_df[dlrm_df["batch_requests"] == 1]

        protocols = []
        for proto in ["grpc", "http_json"]:
            sub = orch_df[orch_df["transport"] == proto]
            p_low = sub[sub["target_qps"] == 100]
            p_high = sub[sub["target_qps"] == 500]
            protocols.append(
                {
                    "id": proto,
                    "label": "gRPC + Protobuf" if proto == "grpc" else "HTTP/1.1 + JSON",
                    "p99_at_100qps_ms": round(float(p_low["total_control_p99_ms"].iloc[0]), 2) if not p_low.empty else None,
                    "p99_at_500qps_ms": round(float(p_high["total_control_p99_ms"].iloc[0]), 2) if not p_high.empty else None,
                }
            )

        self._catalog_cache = {
            "gpu_types": [
                {
                    "id": "V100S-32GB",
                    "label": "NVIDIA Tesla V100S-PCIE-32GB (Calibrated)",
                    "vram_gib": 32.0,
                    "hourly_usd": GPU_HOURLY_USD["V100S-32GB"],
                    "calibration_error_e2e_p50_pct": 6.96,
                    "calibration_error_e2e_p99_pct": 8.40,
                }
            ],
            "cpu_node_hourly_usd": CPU_NODE_HOURLY_USD,
            "detected_cluster_nic_gbps": v2m.detected_cluster_nic_gbps,
            "interconnects": [
                {"id": "pcie_gen3", "label": "PCIe Gen3 x16 (12.2 GB/s, V100S)"},
                {"id": "pcie_gen4", "label": "PCIe Gen4 x16 (24.4 GB/s, 4090/L40S)"},
                {"id": "nvlink", "label": "NVLink (150 GB/s, SXM)"},
            ],
            "nic_tiers_gbps": [20, 25, 100, 200, 400],
            "llm_models": models,
            "tools": {
                "ann_search": {
                    "id": "ann_search",
                    "label": "ANN / FAISS-IVF (1M Sharded CPU)",
                    "required": True,
                    "catalog_size": 1000000,
                    "p50_c1_ms": round(float(ann_c1["p50_ms"].iloc[0]), 2) if not ann_c1.empty else 2.22,
                    "shard_options": [1, 2, 4, 8],
                    "cpu_knee_cores": 16,
                },
                "dlrm_ranker": {
                    "id": "dlrm_ranker",
                    "label": "DLRM Ranker (Parameterized Sharded GPU)",
                    "required": True,
                    "p50_b1_ms": round(float(dlrm_b1["p50_ms"].iloc[0]), 2) if not dlrm_b1.empty else 1.01,
                    "emb_dims": [32, 64, 128],
                    "sparse_fields": [26, 64, 128],
                    "k_options": [50, 100, 200, 500],
                    "mlp_sizes": ["small", "med", "large"],
                    "placements": [
                        {"id": "gpu_hbm", "label": "GPU HBM (Fastest, HBM-Bound)"},
                        {"id": "host_dram", "label": "Host DRAM (PCIe H2D, ~19x Slower)"},
                        {"id": "remote_ps", "label": "Remote Parameter Server (Cross-Node NIC)"},
                    ],
                },
                "gr_onerec": {
                    "id": "gr_onerec",
                    "label": "GR-OneRec / TIGER SID (Optional GPU Plugin)",
                    "required": False,
                    "beams": gr_beams,
                },
                "feature_store": {
                    "id": "feature_store",
                    "label": "Feature Store (CPU In-Memory Fetch)",
                    "required": False,
                },
                "coarse_ranker": {
                    "id": "coarse_ranker",
                    "label": "Coarse Ranker Funnel (K_in -> K_out)",
                    "required": False,
                },
                "second_stage_reranker": {
                    "id": "second_stage_reranker",
                    "label": "Second-Stage Reranker (Top-50 Heavy)",
                    "required": False,
                },
                "custom_stage": {
                    "id": "custom_stage",
                    "label": "Custom Stage (Guardrail / Business Rules)",
                    "required": False,
                },
            },
            "protocols": protocols,
            "cluster_modes": [
                {"id": "dual_mode_shared", "label": "DualMode-Coordinated (Lease + Preempt + Backpressure + Cancel)"},
                {"id": "sota_prio", "label": "SOTA-Prio (Static LC-First Priority)"},
                {"id": "naive_colocate", "label": "Naive-Colocate (Unprotected FIFO Shared)"},
                {"id": "static_split", "label": "Static-Split (50/50 Isolated LC / BE Pools)"},
            ],
            "kv_policies": [
                {"id": "dram_offload", "label": "Async DRAM-Offload (High-Watermark PCIe 11-15x)"},
                {"id": "cdf_lease", "label": "CDF-Lease (Continuum BE/Tail Eviction)"},
                {"id": "semantic_hint", "label": "Semantic-Hint (Sutradhara Prefix Retain)"},
                {"id": "lru_recompute", "label": "LRU-Recompute (Baseline Full Recomputation)"},
            ],
            "routing_policies": [
                {"id": "adaptive", "label": "Adaptive Hybrid (ANN + GR Split)"},
                {"id": "gr_only", "label": "GR-Only (Max Ranking Quality)"},
                {"id": "ann_only", "label": "ANN-Only (No GR Plugin)"},
            ],
        }
        return self._catalog_cache


REGISTRY = _EngineRegistry()


# ── Pydantic API Schemas (v1.0 backward-compatible + v2.0 4D & DAG) ───────────
class ClusterHardwareModel(BaseModel):
    gpus_per_node: int = Field(default=4, ge=1, le=16)
    gpu_hbm_gb: float = Field(default=32.0, ge=8.0, le=192.0)
    gpu_node_cpu_cores: int = Field(default=48, ge=4, le=256)
    gpu_node_host_dram_gb: float = Field(default=512.0, ge=32.0, le=4096.0)
    pcie_agg_bw_gbps: float = Field(default=36.0, ge=8.0, le=512.0)
    intra_node_interconnect: Literal["pcie_gen3", "pcie_gen4", "nvlink"] = "pcie_gen3"
    gpu_node_nic_gbps: float = Field(default=20.0, ge=1.0, le=800.0)
    num_cpu_nodes: int = Field(default=2, ge=1, le=64)
    cpu_node_cores: int = Field(default=64, ge=4, le=256)
    cpu_node_ram_gb: float = Field(default=256.0, ge=16.0, le=4096.0)
    cpu_node_nic_gbps: float = Field(default=20.0, ge=1.0, le=800.0)


class DLRMV2Model(BaseModel):
    dp_replicas: Optional[int] = Field(default=None, ge=1, le=32)
    mp_shards: int = Field(default=1, ge=1, le=16)
    emb_table_gb: float = Field(default=16.0, ge=0.5, le=2048.0)
    emb_dim: Literal[32, 64, 128] = 64
    num_sparse_fields: Literal[26, 64, 128] = 26
    mlp_size: Literal["small", "med", "large"] = "med"
    k_candidates: int = Field(default=100, ge=10, le=2000)
    emb_placement: Literal["gpu_hbm", "host_dram", "remote_ps"] = "gpu_hbm"
    cpu_cores_per_replica: int = Field(default=4, ge=1, le=64)
    node_group: Literal["gpu_pool", "cpu_pool"] = "gpu_pool"


class ANNV2Model(BaseModel):
    index_shards: int = Field(default=1, ge=1, le=16)
    replica_groups: Optional[int] = Field(default=None, ge=1, le=32)
    cpu_cores_per_shard: int = Field(default=8, ge=1, le=64)
    ram_gb_per_replica_group: float = Field(default=4.0, ge=0.5, le=512.0)
    catalog_million: float = Field(default=1.0, ge=0.1, le=100.0)
    node_group: Literal["cpu_pool", "gpu_pool"] = "cpu_pool"


class FeatureStoreModel(BaseModel):
    enabled: bool = False
    cpu_cores: int = Field(default=8, ge=1, le=128)
    ram_gb: float = Field(default=32.0, ge=1.0, le=2048.0)
    bytes_per_item: int = Field(default=1024, ge=64, le=16384)
    k_candidates: int = Field(default=100, ge=10, le=5000)
    node_group: Literal["cpu_pool", "gpu_pool"] = "cpu_pool"


class CoarseRankerModel(BaseModel):
    enabled: bool = False
    device: Literal["cpu", "gpu"] = "cpu"
    cpu_cores: int = Field(default=8, ge=1, le=128)
    gpu_replicas: int = Field(default=1, ge=1, le=16)
    ram_gb: float = Field(default=8.0, ge=1.0, le=512.0)
    k_in: int = Field(default=1000, ge=50, le=10000)
    k_out: int = Field(default=100, ge=10, le=2000)
    emb_dim: Literal[32, 64] = 64
    node_group: Literal["cpu_pool", "gpu_pool"] = "cpu_pool"


class SecondStageRerankerModel(BaseModel):
    enabled: bool = False
    device: Literal["gpu", "cpu"] = "gpu"
    gpu_replicas: int = Field(default=1, ge=1, le=16)
    cpu_cores: int = Field(default=8, ge=1, le=128)
    ram_gb: float = Field(default=8.0, ge=1.0, le=512.0)
    k_in: int = Field(default=50, ge=5, le=500)
    mlp_size: Literal["small", "med", "large"] = "large"
    node_group: Literal["gpu_pool", "cpu_pool"] = "gpu_pool"


class CustomStageModel(BaseModel):
    stage_id: str = "custom_guardrail"
    label: str = "Safety Guardrail"
    p50_ms: float = Field(default=4.0, ge=0.1, le=2000.0)
    p99_ms: float = Field(default=10.0, ge=0.1, le=5000.0)
    cpu_cores: int = Field(default=4, ge=1, le=64)
    ram_gb: float = Field(default=4.0, ge=0.5, le=256.0)
    payload_kb: float = Field(default=32.0, ge=1.0, le=8192.0)
    node_group: Literal["cpu_pool", "gpu_pool"] = "cpu_pool"


class DAGNodeModel(BaseModel):
    id: str
    kind: str
    label: str = ""
    enabled: bool = True
    node_group: str = "cpu_pool"
    x: float = 0.0
    y: float = 0.0


class DAGEdgeModel(BaseModel):
    id: str
    source: str
    target: str
    edge_kind: Literal["lc_main", "feed_hot", "feed_fallback", "be_refresh"] = "lc_main"


class BlueprintConfig(BaseModel):
    name: str = "Custom Rec-Vidur Topology"
    cluster_mode: Literal["static_split", "naive_colocate", "sota_prio", "dual_mode_shared"] = "dual_mode_shared"
    llm_model: Literal["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"] = "Qwen2.5-3B-Instruct"
    gpu_type: Literal["V100S-32GB"] = "V100S-32GB"
    num_llm_replicas: int = Field(default=10, ge=1, le=64)
    num_ann_replicas: int = Field(default=2, ge=1, le=32)
    num_dlrm_replicas: int = Field(default=2, ge=1, le=32)
    num_gr_replicas: int = Field(default=4, ge=0, le=32)
    cpu_nodes: int = Field(default=2, ge=1, le=32)
    gr_enabled: bool = True
    routing_policy: Literal["ann_only", "gr_only", "adaptive"] = "gr_only"
    adaptive_gr_fraction: float = Field(default=0.50, ge=0.0, le=1.0)
    gr_beam_width: Literal[4, 8, 16, 32] = 16
    kv_policy: Literal["lru_recompute", "cdf_lease", "semantic_hint", "dram_offload"] = "dram_offload"
    dram_offload_gb: float = Field(default=64.0, ge=4.0, le=512.0)
    max_num_seqs: int = Field(default=32, ge=1, le=128)
    early_exit_turn_cap: Optional[Literal[1, 2]] = 2
    orchestrator_protocol: Literal["grpc", "http_json"] = "grpc"
    enable_prefix_caching: bool = False
    enable_staleness_expiry: bool = True
    be_staleness_deadline_ms: float = Field(default=5000.0, ge=500.0, le=60000.0)
    warm_cache_fraction: float = Field(default=0.80, ge=0.0, le=1.0)
    feed_ttl_seconds: float = Field(default=300.0, ge=5.0, le=3600.0)
    dlrm_max_batch_size: int = Field(default=32, ge=1, le=128)
    context_token_scale: float = Field(default=1.0, ge=0.25, le=4.0)
    min_prompt_tokens: int = Field(default=0, ge=0, le=3584)
    decode_token_scale: float = Field(default=1.0, ge=0.1, le=2.0)
    shared_system_prefix_tokens: int = Field(default=0, ge=0, le=3072)

    # ── v2.0 4D Heterogeneous Resources & Free-Form DAG Extensions ──
    orch_cpu_cores: int = Field(default=8, ge=1, le=128)
    feed_cache_ram_gb: float = Field(default=16.0, ge=0.5, le=1024.0)
    hardware: ClusterHardwareModel = Field(default_factory=ClusterHardwareModel)
    dlrm_v2: DLRMV2Model = Field(default_factory=DLRMV2Model)
    ann_v2: ANNV2Model = Field(default_factory=ANNV2Model)
    feature_store: FeatureStoreModel = Field(default_factory=FeatureStoreModel)
    coarse_ranker: CoarseRankerModel = Field(default_factory=CoarseRankerModel)
    second_stage_reranker: SecondStageRerankerModel = Field(default_factory=SecondStageRerankerModel)
    custom_stages: List[CustomStageModel] = Field(default_factory=list)
    dag_nodes: Optional[List[DAGNodeModel]] = None
    dag_edges: Optional[List[DAGEdgeModel]] = None

    def to_candidate(self, candidate_id: str = "studio_blueprint") -> CandidateConfig:
        eff_gr_enabled = bool(self.gr_enabled and self.num_gr_replicas > 0 and self.routing_policy != "ann_only")
        eff_routing = self.routing_policy if eff_gr_enabled else "ann_only"
        eff_dlrm_r = self.dlrm_v2.dp_replicas if self.dlrm_v2.dp_replicas is not None else self.num_dlrm_replicas
        eff_ann_r = self.ann_v2.replica_groups if self.ann_v2.replica_groups is not None else self.num_ann_replicas
        return CandidateConfig(
            candidate_id=candidate_id,
            cluster_mode=self.cluster_mode,
            llm_model=self.llm_model,
            gpu_type=self.gpu_type,
            num_llm_replicas=self.num_llm_replicas,
            num_dlrm_replicas=eff_dlrm_r,
            num_gr_replicas=self.num_gr_replicas if eff_gr_enabled else 0,
            num_ann_replicas=eff_ann_r,
            cpu_nodes=self.hardware.num_cpu_nodes,
            gr_enabled=eff_gr_enabled,
            routing_policy=eff_routing,
            adaptive_gr_fraction=self.adaptive_gr_fraction,
            gr_beam_width=self.gr_beam_width,
            kv_policy=self.kv_policy,
            dram_offload_gb=self.dram_offload_gb,
            max_num_seqs=self.max_num_seqs,
            early_exit_turn_cap=self.early_exit_turn_cap,
            orchestrator_protocol=self.orchestrator_protocol,
            be_staleness_deadline_ms=self.be_staleness_deadline_ms,
            enable_staleness_expiry=self.enable_staleness_expiry,
            enable_prefix_caching=self.enable_prefix_caching,
            dlrm_max_batch_size=self.dlrm_max_batch_size,
            context_token_scale=self.context_token_scale,
            min_prompt_tokens=self.min_prompt_tokens,
            decode_token_scale=self.decode_token_scale,
            shared_system_prefix_tokens=self.shared_system_prefix_tokens,
            warm_cache_fraction=self.warm_cache_fraction,
            feed_ttl_seconds=self.feed_ttl_seconds,
        )


class WorkloadConfig(BaseModel):
    lc_qps: float = Field(default=16.0, ge=0.2, le=200.0)
    feed_qps: float = Field(default=128.0, ge=0.0, le=2000.0)
    burst_multiplier: float = Field(default=1.0, ge=1.0, le=5.0)
    drift_churn_rate_per_min: float = Field(default=12.0, ge=1.0, le=60.0)
    sla_lc_e2e_p99_ms: float = Field(default=6000.0, ge=500.0, le=30000.0)
    sla_lc_ttft_p99_ms: float = Field(default=500.0, ge=50.0, le=5000.0)
    sla_feed_e2e_p99_ms: float = Field(default=100.0, ge=10.0, le=2000.0)
    duration_seconds: float = Field(default=20.0, ge=10.0, le=120.0)
    warmup_seconds: float = Field(default=4.0, ge=0.0, le=30.0)
    active_user_pool: int = Field(default=4000, ge=200, le=50000)
    seed: int = 42


class SimulateRequest(BaseModel):
    blueprint: BlueprintConfig
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)


class CompareRequest(BaseModel):
    baseline: BlueprintConfig
    candidate: BlueprintConfig
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)


class ValidateDAGRequest(BaseModel):
    nodes: List[DAGNodeModel]
    edges: List[DAGEdgeModel]


class AutoPlanRequest(BaseModel):
    total_gpu_budget: int = Field(default=16, ge=4, le=64)
    target_lc_qps: float = Field(default=16.0, ge=1.0, le=150.0)
    target_feed_qps: float = Field(default=128.0, ge=0.0, le=1500.0)
    llm_model: Literal["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"] = "Qwen2.5-3B-Instruct"
    sla_lc_e2e_p99_ms: float = Field(default=6000.0, ge=500.0, le=30000.0)
    sla_lc_ttft_p99_ms: float = Field(default=500.0, ge=50.0, le=5000.0)
    sla_feed_e2e_p99_ms: float = Field(default=100.0, ge=10.0, le=2000.0)
    optimize_for: Literal["utility_weighted_goodput", "goodput_per_dollar", "min_p99"] = "utility_weighted_goodput"
    allow_early_exit: bool = True
    duration_seconds: float = Field(default=20.0, ge=12.0, le=60.0)


# ── Default DAG Builder from BlueprintConfig ──────────────────────────────────
def build_default_dag_for_blueprint(bp: BlueprintConfig) -> Tuple[List[DAGNodeModel], List[DAGEdgeModel]]:
    """Construct canonical DAG nodes & edges matching the enabled components in `bp`."""
    gr_on = bool(bp.gr_enabled and bp.num_gr_replicas > 0 and bp.routing_policy != "ann_only")
    nodes: List[DAGNodeModel] = [
        DAGNodeModel(id="control_plane", kind="control_plane", label="Control Plane Gateway", enabled=True, node_group="cpu_pool", x=24, y=155),
        DAGNodeModel(id="small_llm_pool", kind="small_llm_pool", label="Small-LLM Pool (TP=1)", enabled=True, node_group="gpu_pool", x=300, y=45),
        DAGNodeModel(id="feed_cache", kind="feed_cache", label="Feed Candidate Cache", enabled=True, node_group="cpu_pool", x=300, y=275),
        DAGNodeModel(id="gr_onerec", kind="gr_onerec", label="GR-OneRec SID Plugin", enabled=gr_on, node_group="gpu_pool", x=590, y=10),
        DAGNodeModel(id="ann_search", kind="ann_search", label="ANN / FAISS-IVF (1M)", enabled=True, node_group=bp.ann_v2.node_group, x=590, y=195),
    ]
    x_cursor = 870.0
    prev_recall_nodes = ["ann_search"] + (["gr_onerec"] if gr_on else [])

    edges: List[DAGEdgeModel] = [
        DAGEdgeModel(id="e-cp-llm", source="control_plane", target="small_llm_pool", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cp-feed", source="control_plane", target="feed_cache", edge_kind="feed_hot"),
        DAGEdgeModel(id="e-feed-be", source="feed_cache", target="small_llm_pool", edge_kind="be_refresh"),
        DAGEdgeModel(id="e-llm-ann", source="small_llm_pool", target="ann_search", edge_kind="lc_main"),
        DAGEdgeModel(id="e-feed-ann", source="feed_cache", target="ann_search", edge_kind="feed_fallback"),
    ]
    if gr_on:
        edges.append(DAGEdgeModel(id="e-llm-gr", source="small_llm_pool", target="gr_onerec", edge_kind="lc_main"))

    upstream = list(prev_recall_nodes)

    if bp.feature_store.enabled:
        nodes.append(
            DAGNodeModel(id="feature_store", kind="feature_store", label="Feature Store", enabled=True, node_group=bp.feature_store.node_group, x=x_cursor, y=110)
        )
        for u in upstream:
            edges.append(DAGEdgeModel(id=f"e-{u}-fs", source=u, target="feature_store", edge_kind="lc_main"))
        upstream = ["feature_store"]
        x_cursor += 270.0

    if bp.coarse_ranker.enabled:
        nodes.append(
            DAGNodeModel(id="coarse_ranker", kind="coarse_ranker", label="Coarse Ranker", enabled=True, node_group=bp.coarse_ranker.node_group, x=x_cursor, y=110)
        )
        for u in upstream:
            edges.append(DAGEdgeModel(id=f"e-{u}-coarse", source=u, target="coarse_ranker", edge_kind="lc_main"))
        upstream = ["coarse_ranker"]
        x_cursor += 270.0

    nodes.append(
        DAGNodeModel(id="dlrm_ranker", kind="dlrm_ranker", label="DLRM Ranker Pool", enabled=True, node_group=bp.dlrm_v2.node_group, x=x_cursor, y=110)
    )
    for u in upstream:
        edges.append(DAGEdgeModel(id=f"e-{u}-dlrm", source=u, target="dlrm_ranker", edge_kind="lc_main"))
    upstream = ["dlrm_ranker"]
    x_cursor += 270.0

    if bp.second_stage_reranker.enabled:
        nodes.append(
            DAGNodeModel(id="second_stage_reranker", kind="second_stage_reranker", label="2nd-Stage Reranker", enabled=True, node_group=bp.second_stage_reranker.node_group, x=x_cursor, y=110)
        )
        for u in upstream:
            edges.append(DAGEdgeModel(id=f"e-{u}-rerank", source=u, target="second_stage_reranker", edge_kind="lc_main"))
        upstream = ["second_stage_reranker"]
        x_cursor += 270.0

    for idx, cs in enumerate(bp.custom_stages):
        nodes.append(
            DAGNodeModel(id=cs.stage_id, kind="custom_stage", label=cs.label, enabled=True, node_group=cs.node_group, x=x_cursor, y=110 + idx * 140)
        )
        for u in upstream:
            edges.append(DAGEdgeModel(id=f"e-{u}-{cs.stage_id}", source=u, target=cs.stage_id, edge_kind="lc_main"))
        upstream = [cs.stage_id]
        x_cursor += 270.0

    return nodes, edges


# ── Built-in Paper & v2.0 Industrial Presets (6 Presets) ──────────────────────
def _build_presets() -> List[Dict[str, Any]]:
    def _pack(pid: str, title: str, subtitle: str, paper_ref: str, bp: BlueprintConfig, cmp_bp: BlueprintConfig, wl: WorkloadConfig) -> Dict[str, Any]:
        n1, e1 = build_default_dag_for_blueprint(bp)
        bp = bp.model_copy(update={"dag_nodes": n1, "dag_edges": e1})
        n2, e2 = build_default_dag_for_blueprint(cmp_bp)
        cmp_bp = cmp_bp.model_copy(update={"dag_nodes": n2, "dag_edges": e2})
        return {
            "id": pid,
            "title": title,
            "subtitle": subtitle,
            "paper_ref": paper_ref,
            "blueprint": bp.model_dump(),
            "compare_blueprint": cmp_bp.model_dump(),
            "workload": wl.model_dump(),
        }

    return [
        # 1. Exp 2 Sweet Spot
        _pack(
            "preset_hybrid_gr_ee",
            "16-GPU Optimal GR + Turn-2 Early-Exit",
            "Exp 2 3D Pareto Sweet Spot (+70% Hit@10, -52% p99)",
            "Exp 2 (Fig. 2)",
            BlueprintConfig(
                name="16-GPU Optimal GR + Turn-2 Early-Exit",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=10,
                num_ann_replicas=2,
                num_dlrm_replicas=2,
                num_gr_replicas=4,
                gr_enabled=True,
                routing_policy="gr_only",
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.82,
            ),
            BlueprintConfig(
                name="16-GPU ANN-Only Baseline (No GR)",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=14,
                num_ann_replicas=2,
                num_dlrm_replicas=2,
                num_gr_replicas=0,
                gr_enabled=False,
                routing_policy="ann_only",
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=None,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.82,
            ),
            WorkloadConfig(lc_qps=16.0, feed_qps=128.0, burst_multiplier=1.0, drift_churn_rate_per_min=12.0, sla_lc_e2e_p99_ms=6000.0, sla_lc_ttft_p99_ms=500.0, sla_feed_e2e_p99_ms=100.0, duration_seconds=20.0, warmup_seconds=4.0),
        ),
        # 2. Exp 1 Flash-Sale Storm
        _pack(
            "preset_flash_sale_storm",
            "16-GPU Flash-Sale Storm: DualMode vs Naive",
            "Exp 1 Fallback Cascade & Staleness Cancellation",
            "Exp 1 (Fig. 1)",
            BlueprintConfig(
                name="16-GPU DualMode-Coordinated (Flash-Sale)",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=12,
                num_ann_replicas=2,
                num_dlrm_replicas=2,
                num_gr_replicas=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.65,
            ),
            BlueprintConfig(
                name="16-GPU Naive-Colocate (Unprotected FIFO)",
                cluster_mode="naive_colocate",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=12,
                num_ann_replicas=2,
                num_dlrm_replicas=2,
                num_gr_replicas=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=16,
                kv_policy="lru_recompute",
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=False,
                warm_cache_fraction=0.65,
            ),
            WorkloadConfig(lc_qps=14.0, feed_qps=112.0, burst_multiplier=2.2, drift_churn_rate_per_min=15.0, sla_lc_e2e_p99_ms=6000.0, sla_lc_ttft_p99_ms=500.0, sla_feed_e2e_p99_ms=100.0, duration_seconds=22.0, warmup_seconds=4.0),
        ),
        # 3. Exp 3 7B HBM Cliff
        _pack(
            "preset_7b_hbm_cliff",
            "Qwen2.5-7B HBM Cliff: DRAM-Offload vs LRU",
            "Exp 3 9.69 GiB KV Cliff (6.2x Goodput Rescue, 0 Evictions)",
            "Exp 3 (Fig. 3)",
            BlueprintConfig(
                name="4x Qwen2.5-7B Async DRAM-Offload",
                cluster_mode="sota_prio",
                llm_model="Qwen2.5-7B-Instruct",
                num_llm_replicas=4,
                num_ann_replicas=2,
                num_dlrm_replicas=1,
                num_gr_replicas=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=32,
                kv_policy="dram_offload",
                max_num_seqs=48,
                early_exit_turn_cap=None,
                orchestrator_protocol="grpc",
                enable_prefix_caching=True,
                enable_staleness_expiry=False,
                warm_cache_fraction=0.65,
                min_prompt_tokens=3072,
                shared_system_prefix_tokens=2560,
                decode_token_scale=0.25,
            ),
            BlueprintConfig(
                name="4x Qwen2.5-7B LRU-Recompute (HBM Cliff)",
                cluster_mode="sota_prio",
                llm_model="Qwen2.5-7B-Instruct",
                num_llm_replicas=4,
                num_ann_replicas=2,
                num_dlrm_replicas=1,
                num_gr_replicas=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=32,
                kv_policy="lru_recompute",
                max_num_seqs=48,
                early_exit_turn_cap=None,
                orchestrator_protocol="grpc",
                enable_prefix_caching=True,
                enable_staleness_expiry=False,
                warm_cache_fraction=0.65,
                min_prompt_tokens=3072,
                shared_system_prefix_tokens=2560,
                decode_token_scale=0.25,
            ),
            WorkloadConfig(lc_qps=8.5, feed_qps=51.0, burst_multiplier=1.0, drift_churn_rate_per_min=10.0, sla_lc_e2e_p99_ms=25000.0, sla_lc_ttft_p99_ms=1500.0, sla_feed_e2e_p99_ms=150.0, duration_seconds=18.0, warmup_seconds=4.0),
        ),
        # 4. Phase 2 Calibrated V100S Mini-Cluster
        _pack(
            "preset_2gpu_calibrated",
            "Calibrated V100S Mini-Cluster (Phase 2 GT)",
            "Hardware-Validated Topology (<8.4% E2E p99 Error)",
            "Phase 2 Cal",
            BlueprintConfig(
                name="Calibrated V100S Mini-Cluster (GR Enabled)",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=1,
                num_ann_replicas=1,
                num_dlrm_replicas=1,
                num_gr_replicas=1,
                cpu_nodes=1,
                gr_enabled=True,
                routing_policy="gr_only",
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=None,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.80,
                dlrm_max_batch_size=1,
                hardware=ClusterHardwareModel(num_cpu_nodes=1, cpu_node_cores=32, cpu_node_ram_gb=128.0),
            ),
            BlueprintConfig(
                name="Calibrated V100S Mini-Cluster (GR Disabled)",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=1,
                num_ann_replicas=1,
                num_dlrm_replicas=1,
                num_gr_replicas=0,
                cpu_nodes=1,
                gr_enabled=False,
                routing_policy="ann_only",
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=None,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.80,
                dlrm_max_batch_size=1,
                hardware=ClusterHardwareModel(num_cpu_nodes=1, cpu_node_cores=32, cpu_node_ram_gb=128.0),
            ),
            WorkloadConfig(lc_qps=1.2, feed_qps=12.0, burst_multiplier=1.0, drift_churn_rate_per_min=10.0, sla_lc_e2e_p99_ms=6000.0, sla_lc_ttft_p99_ms=500.0, sla_feed_e2e_p99_ms=100.0, duration_seconds=30.0, warmup_seconds=5.0),
        ),
        # 5. v2.0 Industrial Sharded DLRM (200GB Emb) + Coarse Ranker Funnel + Reranker + Guardrail
        _pack(
            "preset_v2_sharded_dlrm_funnel",
            "v2: 32-GPU Sharded DLRM (200GB Emb) + Funnel",
            "R=2 x S=8 All-to-All + FeatureStore + Coarse (1000->100) + Guardrail",
            "v2 Sharded",
            BlueprintConfig(
                name="32-GPU Sharded DLRM (S=8 HBM) + Coarse Funnel",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=11,
                num_ann_replicas=2,
                num_dlrm_replicas=2,
                num_gr_replicas=4,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.80,
                hardware=ClusterHardwareModel(
                    gpus_per_node=8,
                    gpu_hbm_gb=32.0,
                    gpu_node_cpu_cores=64,
                    gpu_node_host_dram_gb=512.0,
                    pcie_agg_bw_gbps=64.0,
                    intra_node_interconnect="nvlink",
                    gpu_node_nic_gbps=100.0,
                    num_cpu_nodes=3,
                    cpu_node_cores=64,
                    cpu_node_ram_gb=256.0,
                    cpu_node_nic_gbps=100.0,
                ),
                dlrm_v2=DLRMV2Model(
                    dp_replicas=2,
                    mp_shards=8,
                    emb_table_gb=200.0,
                    emb_dim=64,
                    num_sparse_fields=128,
                    mlp_size="med",
                    k_candidates=100,
                    emb_placement="gpu_hbm",
                ),
                ann_v2=ANNV2Model(index_shards=2, replica_groups=2, cpu_cores_per_shard=8, ram_gb_per_replica_group=8.0),
                feature_store=FeatureStoreModel(enabled=True, cpu_cores=16, ram_gb=64.0, bytes_per_item=1024, k_candidates=1000),
                coarse_ranker=CoarseRankerModel(enabled=True, device="cpu", cpu_cores=16, k_in=1000, k_out=100, emb_dim=64),
                second_stage_reranker=SecondStageRerankerModel(enabled=True, device="gpu", gpu_replicas=1, k_in=50, mlp_size="large"),
                custom_stages=[CustomStageModel(stage_id="custom_guardrail", label="Safety Guardrail", p50_ms=3.5, p99_ms=9.0, cpu_cores=8, ram_gb=4.0)],
            ),
            BlueprintConfig(
                name="Baseline: Unsharded S=1 DLRM (HBM OOM -> Host DRAM Spill)",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=11,
                num_ann_replicas=2,
                num_dlrm_replicas=2,
                num_gr_replicas=4,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.80,
                hardware=ClusterHardwareModel(
                    gpus_per_node=8,
                    gpu_hbm_gb=32.0,
                    gpu_node_cpu_cores=64,
                    gpu_node_host_dram_gb=512.0,
                    pcie_agg_bw_gbps=36.0,
                    intra_node_interconnect="pcie_gen3",
                    gpu_node_nic_gbps=100.0,
                    num_cpu_nodes=3,
                    cpu_node_cores=64,
                    cpu_node_ram_gb=256.0,
                    cpu_node_nic_gbps=100.0,
                ),
                dlrm_v2=DLRMV2Model(
                    dp_replicas=2,
                    mp_shards=1,
                    emb_table_gb=200.0,
                    emb_dim=64,
                    num_sparse_fields=128,
                    mlp_size="med",
                    k_candidates=500,
                    emb_placement="gpu_hbm",  # Exceeds 32GB -> auto spills to Host DRAM (19x slower!)
                ),
                ann_v2=ANNV2Model(index_shards=2, replica_groups=2, cpu_cores_per_shard=8, ram_gb_per_replica_group=8.0),
                feature_store=FeatureStoreModel(enabled=True, cpu_cores=16, ram_gb=64.0, bytes_per_item=1024, k_candidates=500),
                coarse_ranker=CoarseRankerModel(enabled=False),
                second_stage_reranker=SecondStageRerankerModel(enabled=True, device="gpu", gpu_replicas=1, k_in=50, mlp_size="large"),
                custom_stages=[CustomStageModel(stage_id="custom_guardrail", label="Safety Guardrail", p50_ms=3.5, p99_ms=9.0, cpu_cores=8, ram_gb=4.0)],
            ),
            WorkloadConfig(lc_qps=16.0, feed_qps=160.0, burst_multiplier=1.0, drift_churn_rate_per_min=12.0, sla_lc_e2e_p99_ms=6000.0, sla_lc_ttft_p99_ms=500.0, sla_feed_e2e_p99_ms=100.0, duration_seconds=15.0, warmup_seconds=3.0),
        ),
        # 6. v2.0 Host-DRAM OOM & 8-Shard ANN Tail-at-Scale Stress Test
        _pack(
            "preset_v2_oom_ann_tail_stress",
            "v2: Host-DRAM OOM & 8-Shard ANN Tail Stress",
            "8-Shard ANN (4.5x Tail) + 128G DRAM OOM + CPU Oversubscription",
            "v2 4D Stress",
            BlueprintConfig(
                name="Stressed: 8-Shard ANN + Constrained 128G RAM (OOM)",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=8,
                num_ann_replicas=1,
                num_dlrm_replicas=2,
                num_gr_replicas=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.40,
                gr_beam_width=16,
                kv_policy="dram_offload",
                dram_offload_gb=48.0,
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.75,
                feed_cache_ram_gb=32.0,
                hardware=ClusterHardwareModel(
                    gpus_per_node=4,
                    gpu_hbm_gb=32.0,
                    gpu_node_cpu_cores=32,
                    gpu_node_host_dram_gb=128.0,
                    pcie_agg_bw_gbps=24.0,
                    intra_node_interconnect="pcie_gen3",
                    gpu_node_nic_gbps=20.0,
                    num_cpu_nodes=1,
                    cpu_node_cores=32,
                    cpu_node_ram_gb=128.0,
                    cpu_node_nic_gbps=20.0,
                ),
                dlrm_v2=DLRMV2Model(
                    dp_replicas=2,
                    mp_shards=1,
                    emb_table_gb=128.0,
                    emb_dim=128,
                    num_sparse_fields=128,
                    mlp_size="med",
                    k_candidates=200,
                    emb_placement="host_dram",
                ),
                ann_v2=ANNV2Model(index_shards=8, replica_groups=1, cpu_cores_per_shard=4, ram_gb_per_replica_group=64.0, catalog_million=2.0),
                feature_store=FeatureStoreModel(enabled=True, cpu_cores=16, ram_gb=80.0, bytes_per_item=2048, k_candidates=200),
            ),
            BlueprintConfig(
                name="Balanced: 2-Shard x 4-Rep ANN + 512G RAM + Sharded DLRM",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=8,
                num_ann_replicas=4,
                num_dlrm_replicas=2,
                num_gr_replicas=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.40,
                gr_beam_width=16,
                kv_policy="dram_offload",
                dram_offload_gb=48.0,
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.75,
                feed_cache_ram_gb=32.0,
                hardware=ClusterHardwareModel(
                    gpus_per_node=4,
                    gpu_hbm_gb=32.0,
                    gpu_node_cpu_cores=48,
                    gpu_node_host_dram_gb=512.0,
                    pcie_agg_bw_gbps=48.0,
                    intra_node_interconnect="pcie_gen4",
                    gpu_node_nic_gbps=100.0,
                    num_cpu_nodes=3,
                    cpu_node_cores=64,
                    cpu_node_ram_gb=256.0,
                    cpu_node_nic_gbps=100.0,
                ),
                dlrm_v2=DLRMV2Model(
                    dp_replicas=2,
                    mp_shards=4,
                    emb_table_gb=110.0,
                    emb_dim=128,
                    num_sparse_fields=128,
                    mlp_size="med",
                    k_candidates=200,
                    emb_placement="gpu_hbm",
                ),
                ann_v2=ANNV2Model(index_shards=2, replica_groups=4, cpu_cores_per_shard=8, ram_gb_per_replica_group=16.0, catalog_million=2.0),
                feature_store=FeatureStoreModel(enabled=True, cpu_cores=16, ram_gb=80.0, bytes_per_item=2048, k_candidates=200),
            ),
            WorkloadConfig(lc_qps=12.0, feed_qps=180.0, burst_multiplier=1.0, drift_churn_rate_per_min=12.0, sla_lc_e2e_p99_ms=6000.0, sla_lc_ttft_p99_ms=500.0, sla_feed_e2e_p99_ms=100.0, duration_seconds=15.0, warmup_seconds=3.0),
        ),
    ]


# ── Core Simulation + 4D Telemetry + Bottleneck Diagnostics ───────────────────
def _status_from_ratio(val: float, warn: float, crit: float) -> str:
    if val >= crit:
        return "critical"
    if val >= warn:
        return "warning"
    return "healthy"


def _build_v2_context(bp: BlueprintConfig) -> Tuple[V2SimulationContext, Dict[str, Any]]:
    """Build v2.0 4D hardware specs, validate/compile DAG, and enforce physical resource limits."""
    hw_m = bp.hardware
    # Sync legacy top-level cpu_nodes if hardware.num_cpu_nodes was untouched
    eff_cpu_nodes = hw_m.num_cpu_nodes
    hw = ClusterHardwareConfig(
        gpu_type=bp.gpu_type,
        gpus_per_node=hw_m.gpus_per_node,
        gpu_hbm_gb=hw_m.gpu_hbm_gb,
        gpu_node_cpu_cores=hw_m.gpu_node_cpu_cores,
        gpu_node_host_dram_gb=hw_m.gpu_node_host_dram_gb,
        pcie_agg_bw_gbps=hw_m.pcie_agg_bw_gbps,
        intra_node_interconnect=hw_m.intra_node_interconnect,
        gpu_node_nic_gbps=hw_m.gpu_node_nic_gbps,
        num_cpu_nodes=eff_cpu_nodes,
        cpu_node_cores=hw_m.cpu_node_cores,
        cpu_node_ram_gb=hw_m.cpu_node_ram_gb,
        cpu_node_nic_gbps=hw_m.cpu_node_nic_gbps,
    )

    dlrm_r = bp.dlrm_v2.dp_replicas if bp.dlrm_v2.dp_replicas is not None else bp.num_dlrm_replicas
    dlrm = DLRMV2Spec(
        dp_replicas=dlrm_r,
        mp_shards=bp.dlrm_v2.mp_shards,
        emb_table_gb=bp.dlrm_v2.emb_table_gb,
        emb_dim=bp.dlrm_v2.emb_dim,
        num_sparse_fields=bp.dlrm_v2.num_sparse_fields,
        mlp_size=bp.dlrm_v2.mlp_size,
        k_candidates=bp.dlrm_v2.k_candidates,
        emb_placement=bp.dlrm_v2.emb_placement,
        max_batch_size=bp.dlrm_max_batch_size,
        cpu_cores_per_replica=bp.dlrm_v2.cpu_cores_per_replica,
        node_group=bp.dlrm_v2.node_group,
    )

    ann_r = bp.ann_v2.replica_groups if bp.ann_v2.replica_groups is not None else bp.num_ann_replicas
    ann = ANNV2Spec(
        index_shards=bp.ann_v2.index_shards,
        replica_groups=ann_r,
        cpu_cores_per_shard=bp.ann_v2.cpu_cores_per_shard,
        ram_gb_per_replica_group=bp.ann_v2.ram_gb_per_replica_group,
        catalog_million=bp.ann_v2.catalog_million,
        node_group=bp.ann_v2.node_group,
    )

    fs = FeatureStoreSpec(
        enabled=bp.feature_store.enabled,
        cpu_cores=bp.feature_store.cpu_cores,
        ram_gb=bp.feature_store.ram_gb,
        bytes_per_item=bp.feature_store.bytes_per_item,
        k_candidates=bp.feature_store.k_candidates,
        node_group=bp.feature_store.node_group,
    )
    coarse = CoarseRankerSpec(
        enabled=bp.coarse_ranker.enabled,
        device=bp.coarse_ranker.device,
        cpu_cores=bp.coarse_ranker.cpu_cores,
        gpu_replicas=bp.coarse_ranker.gpu_replicas,
        ram_gb=bp.coarse_ranker.ram_gb,
        k_in=bp.coarse_ranker.k_in,
        k_out=bp.coarse_ranker.k_out,
        emb_dim=bp.coarse_ranker.emb_dim,
        node_group=bp.coarse_ranker.node_group if bp.coarse_ranker.device == "cpu" else "gpu_pool",
    )
    reranker = SecondStageRerankerSpec(
        enabled=bp.second_stage_reranker.enabled,
        device=bp.second_stage_reranker.device,
        gpu_replicas=bp.second_stage_reranker.gpu_replicas,
        cpu_cores=bp.second_stage_reranker.cpu_cores,
        ram_gb=bp.second_stage_reranker.ram_gb,
        k_in=bp.second_stage_reranker.k_in,
        mlp_size=bp.second_stage_reranker.mlp_size,
        node_group=bp.second_stage_reranker.node_group if bp.second_stage_reranker.device == "gpu" else "cpu_pool",
    )
    custom_map = {
        c.stage_id: CustomStageSpec(
            stage_id=c.stage_id,
            label=c.label,
            p50_ms=c.p50_ms,
            p99_ms=c.p99_ms,
            cpu_cores=c.cpu_cores,
            ram_gb=c.ram_gb,
            payload_kb=c.payload_kb,
            node_group=c.node_group,
        )
        for c in bp.custom_stages
    }

    # Build or use user-supplied DAG nodes & edges
    if bp.dag_nodes and bp.dag_edges:
        d_nodes = [DAGNodeSpec(id=n.id, kind=n.kind, label=n.label, enabled=n.enabled, node_group=n.node_group) for n in bp.dag_nodes]
        d_edges = [DAGEdgeSpec(id=e.id, source=e.source, target=e.target, edge_kind=e.edge_kind) for e in bp.dag_edges]
    else:
        dn_m, de_m = build_default_dag_for_blueprint(bp)
        d_nodes = [DAGNodeSpec(id=n.id, kind=n.kind, label=n.label, enabled=n.enabled, node_group=n.node_group) for n in dn_m]
        d_edges = [DAGEdgeSpec(id=e.id, source=e.source, target=e.target, edge_kind=e.edge_kind) for e in de_m]

    # Sync component enablement with DAG nodes if user added/removed nodes on the canvas
    enabled_ids = {n.id for n in d_nodes if n.enabled}
    if "feature_store" in enabled_ids:
        fs.enabled = True
    elif bp.dag_nodes is not None:
        fs.enabled = False
    if "coarse_ranker" in enabled_ids:
        coarse.enabled = True
    elif bp.dag_nodes is not None:
        coarse.enabled = False
    if "second_stage_reranker" in enabled_ids:
        reranker.enabled = True
    elif bp.dag_nodes is not None:
        reranker.enabled = False
    for n in d_nodes:
        if n.enabled and n.kind == "custom_stage" and n.id not in custom_map:
            custom_map[n.id] = CustomStageSpec(stage_id=n.id, label=n.label or n.id, node_group=n.node_group)

    dag_val = validate_and_compile_dag(d_nodes, d_edges)
    if not dag_val.valid:
        raise HTTPException(status_code=400, detail={"message": "Invalid DAG topology", "errors": dag_val.errors})

    gr_on = bool(bp.gr_enabled and bp.num_gr_replicas > 0 and bp.routing_policy != "ann_only" and "gr_onerec" in enabled_ids)
    report = audit_4d_resources(
        hw=hw,
        num_llm_replicas=bp.num_llm_replicas,
        llm_dram_offload_gb_per_replica=bp.dram_offload_gb,
        llm_kv_policy=bp.kv_policy,
        gr_enabled=gr_on,
        num_gr_replicas=bp.num_gr_replicas,
        dlrm=dlrm,
        ann=ann,
        fs=fs,
        coarse=coarse,
        reranker=reranker,
        custom_stages=list(custom_map.values()),
        orch_cpu_cores=bp.orch_cpu_cores,
        feed_cache_ram_gb=bp.feed_cache_ram_gb,
    )

    node_groups = {n.id: n.node_group for n in d_nodes}
    ctx = V2SimulationContext(
        hw=hw,
        models=REGISTRY.get_v2_models(),
        report=report,
        dlrm=dlrm,
        ann=ann,
        fs=fs,
        coarse=coarse,
        reranker=reranker,
        custom_stages=custom_map,
        lc_tool_stages=dag_val.lc_tool_stages,
        fallback_stages=dag_val.fallback_stages,
        node_groups=node_groups,
        orch_cpu_cores=bp.orch_cpu_cores,
    )
    dag_info = {
        "valid": dag_val.valid,
        "errors": dag_val.errors,
        "warnings": dag_val.warnings,
        "lc_tool_stages": dag_val.lc_tool_stages,
        "fallback_stages": dag_val.fallback_stages,
    }
    return ctx, dag_info


def _run_blueprint_simulation(
    bp: BlueprintConfig,
    wl: WorkloadConfig,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    eff_bp = bp.model_copy(deep=True)
    if eff_bp.enable_staleness_expiry:
        eff_bp.be_staleness_deadline_ms = round(60000.0 / max(wl.drift_churn_rate_per_min, 1.0), 1)

    v2_ctx, dag_info = _build_v2_context(eff_bp)
    cand = eff_bp.to_candidate("studio_sim")
    trace_table = REGISTRY.get_trace_table()
    bundle = REGISTRY.get_bundle(cand.llm_model, cand.orchestrator_protocol)

    bursts: Optional[List[Dict[str, Any]]] = None
    if wl.burst_multiplier > 1.01:
        span = max(wl.duration_seconds - wl.warmup_seconds, 6.0)
        b_start = wl.warmup_seconds + 0.20 * span
        b_end = wl.warmup_seconds + 0.72 * span
        bursts = [
            {
                "start_second": round(b_start, 2),
                "end_second": round(b_end, 2),
                "lc_multiplier": float(wl.burst_multiplier),
                "feed_multiplier": float(wl.burst_multiplier),
            }
        ]

    events = generate_open_loop_trace(
        lc_qps=wl.lc_qps,
        feed_qps=wl.feed_qps,
        duration_seconds=wl.duration_seconds,
        gr_enabled=cand.gr_enabled,
        trace_table=trace_table,
        routing_policy=cand.routing_policy,
        adaptive_gr_fraction=cand.adaptive_gr_fraction,
        active_user_pool=wl.active_user_pool,
        bursts=bursts,
        seed=wl.seed,
    )
    if cand.context_token_scale != 1.0 or cand.min_prompt_tokens > 0 or cand.decode_token_scale != 1.0:
        events = _scale_event_prompts(
            events,
            cand.context_token_scale,
            min_prompt_tokens=cand.min_prompt_tokens,
            decode_scale=cand.decode_token_scale,
        )

    sim = WholeSessionSimulator(
        topology=cand.to_topology(),
        calibration=bundle,
        trace_table=trace_table,
        early_exit_turn_cap=cand.early_exit_turn_cap,
        be_staleness_deadline_ms=cand.be_staleness_deadline_ms,
        sla_lc_e2e_p99_ms=wl.sla_lc_e2e_p99_ms,
        sla_lc_ttft_p99_ms=wl.sla_lc_ttft_p99_ms,
        sla_feed_fallback_ms=wl.sla_feed_e2e_p99_ms,
        warm_cache_fraction=cand.warm_cache_fraction,
        enable_prefix_caching=cand.enable_prefix_caching,
        enable_staleness_expiry=cand.enable_staleness_expiry,
        shared_system_prefix_tokens=cand.shared_system_prefix_tokens,
        dlrm_max_batch_size=cand.dlrm_max_batch_size,
        v2_context=v2_ctx,
        seed=wl.seed,
    )
    res = sim.run(events, warmup_ms=wl.warmup_seconds * 1000.0)
    s = res.summary
    st = s.get("stage_mean_ms", {})
    t_stats = s.get("tool_pool_stats", {})
    rep4d = v2_ctx.report
    fp = rep4d.cluster_footprint

    lc_completed = int(s.get("lc_completed", 0))
    feed_completed = int(s.get("feed_completed", 0))
    lc_e2e_p50 = float(s.get("lc_e2e_p50_ms", 0.0))
    lc_e2e_p99 = float(s.get("lc_e2e_p99_ms", 0.0))
    lc_ttft_p50 = float(s.get("lc_ttft_p50_ms", 0.0))
    lc_ttft_p99 = float(s.get("lc_ttft_p99_ms", 0.0))
    feed_e2e_p50 = float(s.get("feed_e2e_p50_ms", 0.0))
    feed_e2e_p99 = float(s.get("feed_e2e_p99_ms", 0.0))
    feed_hit_rate = float(s.get("feed_cache_hit_rate", 0.0))
    feed_fallback_rate = float(s.get("feed_fallback_rate", max(0.0, 1.0 - feed_hit_rate)))
    feed_fallback_mean = float(s.get("feed_fallback_mean_ms", 0.0))
    lc_goodput = float(s.get("lc_goodput_qps", 0.0))
    lc_slo = float(s.get("lc_slo_attainment", 0.0))

    lc_ndcg = float(s.get("lc_ndcg_at_10", 0.0))
    lc_hit = float(s.get("lc_hit_at_10", 0.0))
    feed_ndcg = float(s.get("feed_effective_ndcg_at_10", lc_ndcg))
    feed_hit = float(s.get("feed_effective_hit_at_10", lc_hit))
    n_lc = max(lc_completed, 1)
    eff_ndcg = (lc_ndcg * n_lc + feed_ndcg * feed_completed) / (n_lc + feed_completed) if feed_completed > 0 else lc_ndcg
    eff_hit = (lc_hit * n_lc + feed_hit * feed_completed) / (n_lc + feed_completed) if feed_completed > 0 else lc_hit

    hr_cost = float(fp["total_hourly_usd"])
    eff_span_s = max(wl.duration_seconds - wl.warmup_seconds, 1.0)
    feed_achieved_qps = feed_completed / eff_span_s
    gp_per_dollar = lc_goodput / max(hr_cost, 1e-6)
    util_gp = eff_hit * gp_per_dollar
    cost_per_1k_lc = (hr_cost / 3600.0) / max(lc_goodput, 1e-4) * 1000.0
    cost_per_1k_total = (hr_cost / 3600.0) / max(lc_goodput + feed_achieved_qps, 1e-4) * 1000.0

    meets_all_sla = bool(
        lc_completed > 0
        and lc_e2e_p99 <= wl.sla_lc_e2e_p99_ms
        and lc_ttft_p99 <= wl.sla_lc_ttft_p99_ms
        and (feed_completed == 0 or feed_e2e_p99 <= wl.sla_feed_e2e_p99_ms)
        and lc_slo >= 0.90
        and not rep4d.gpu_host_dram_oom
        and not rep4d.cpu_host_dram_oom
    )

    llm_util = float(s.get("llm_gpu_utilization", 0.0))
    peak_hbm_mb = float(s.get("peak_hbm_kv_mb_per_replica", 0.0))
    hbm_cap_mb = float(s.get("kv_hbm_capacity_mb", max(bundle.llm.usable_kv_mb, 1.0)))
    hbm_pct = min(100.0, peak_hbm_mb / max(hbm_cap_mb, 1.0) * 100.0)
    kv_evictions = int(s.get("kv_evictions", 0))
    kv_offloads = int(s.get("kv_offloads", 0))
    wasted_be_ratio = float(s.get("wasted_be_token_ratio", 0.0))
    nic_util = float(s.get("nic_utilization", 0.0))

    total_arrival_qps = wl.lc_qps + wl.feed_qps
    ann_stat = t_stats.get("ann_search", {"utilization": 0.0, "peak_queue_len": 0, "total_calls": 0})
    dlrm_stat = t_stats.get("dlrm_ranker", {"utilization": 0.0, "peak_queue_len": 0, "total_calls": 0})
    gr_stat = t_stats.get("gr_onerec", {"utilization": 0.0, "peak_queue_len": 0, "total_calls": 0})

    gpu_dram_pct = round(min(150.0, rep4d.gpu_host_dram_used_gb / max(rep4d.gpu_host_dram_capacity_gb, 1.0) * 100.0), 1)
    cpu_dram_pct = round(min(150.0, rep4d.cpu_host_dram_used_gb / max(rep4d.cpu_host_dram_capacity_gb, 1.0) * 100.0), 1)
    cpu_oversub_pct = round(min(200.0, rep4d.cpu_node_cpu_oversub_ratio * 100.0), 1)

    # ── Per-Node 4D Telemetry for React Flow Canvas ──
    orch_status = (
        "critical"
        if (cand.orchestrator_protocol == "http_json" and total_arrival_qps * wl.burst_multiplier >= 400.0)
        or rep4d.cpu_node_cpu_oversub_ratio >= 1.35
        or nic_util >= 0.85
        else (
            "warning"
            if (cand.orchestrator_protocol == "http_json" and total_arrival_qps * wl.burst_multiplier >= 320.0)
            or rep4d.cpu_node_cpu_oversub_ratio > 1.0
            or nic_util >= 0.65
            else "healthy"
        )
    )
    llm_status = (
        "critical"
        if (hbm_pct >= 95.0 and kv_evictions > 0) or lc_e2e_p99 > wl.sla_lc_e2e_p99_ms * 1.15 or llm_util >= 0.96 or rep4d.gpu_host_dram_oom
        else (
            "warning"
            if hbm_pct >= 80.0 or lc_e2e_p99 > wl.sla_lc_e2e_p99_ms or llm_util >= 0.85 or rep4d.kv_offload_degraded_to_recompute
            else "healthy"
        )
    )
    gr_util = float(gr_stat["utilization"])
    gr_ms = float(st.get("tool_gr", 0.0))
    gr_status = (
        "disabled"
        if not cand.gr_enabled
        else (
            "critical"
            if gr_util >= 0.90 or gr_ms >= 500.0 or int(gr_stat["peak_queue_len"]) >= 12
            else ("warning" if gr_util >= 0.72 or gr_ms >= 260.0 or int(gr_stat["peak_queue_len"]) >= 5 else "healthy")
        )
    )
    ann_tail_ms = float(st.get("scatter_gather_tail", 0.0))
    ann_status = (
        "critical"
        if rep4d.cpu_host_dram_oom or float(ann_stat["utilization"]) >= 0.92 or ann_tail_ms >= 25.0
        else ("warning" if float(ann_stat["utilization"]) >= 0.75 or ann_tail_ms >= 10.0 else "healthy")
    )
    dlrm_status = (
        "critical"
        if rep4d.dlrm_hbm_oom or rep4d.gpu_host_dram_oom or float(dlrm_stat["utilization"]) >= 0.92
        else ("warning" if float(dlrm_stat["utilization"]) >= 0.75 or float(st.get("emb_dram_lookup", 0.0)) >= 10.0 else "healthy")
    )
    cache_status = (
        "critical"
        if (feed_completed > 0 and (feed_hit_rate < 0.35 or feed_e2e_p99 > wl.sla_feed_e2e_p99_ms)) or rep4d.cpu_host_dram_oom
        else ("warning" if (feed_completed > 0 and feed_hit_rate < 0.55) or rep4d.feed_cache_ram_truncated else "healthy")
    )

    node_telemetry: Dict[str, Any] = {
        "control_plane": {
            "status": orch_status,
            "utilization_pct": round(min(100.0, max(cpu_oversub_pct, nic_util * 100.0)), 1),
            "peak_queue_len": 0,
            "metric_primary": f"{cand.orchestrator_protocol.upper()} · {round(total_arrival_qps * wl.burst_multiplier, 0):.0f} QPS · NIC {nic_util * 100:.0f}%",
            "metric_secondary": f"Orch {float(st.get('orchestrator', 0.0)):.2f}ms · {v2_ctx.orch_cpu_cores}c CPU",
            "gpus": 0,
            "cpu_cores": v2_ctx.orch_cpu_cores,
            "dram_gb": 0.0,
            "enabled": True,
        },
        "small_llm_pool": {
            "status": llm_status,
            "utilization_pct": round(llm_util * 100.0, 1),
            "hbm_pct": round(hbm_pct, 1),
            "peak_hbm_mb": round(peak_hbm_mb, 0),
            "hbm_capacity_mb": round(hbm_cap_mb, 0),
            "peak_queue_len": int(s.get("llm_peak_lc_queue_len", 0)),
            "metric_primary": f"GPU {llm_util * 100:.1f}% · HBM {peak_hbm_mb / 1024:.1f}/{hbm_cap_mb / 1024:.1f}G",
            "metric_secondary": f"Q={int(s.get('llm_peak_lc_queue_len', 0))} · Evict={kv_evictions} · Offload={kv_offloads}",
            "gpus": cand.num_llm_replicas,
            "cpu_cores": cand.num_llm_replicas * 2,
            "dram_gb": round(rep4d.gpu_node_dram_breakdown_gb["kv_offload_pool"], 1),
            "enabled": True,
        },
        "ann_search": {
            "status": ann_status,
            "utilization_pct": round(float(ann_stat["utilization"]) * 100.0, 1),
            "peak_queue_len": int(ann_stat["peak_queue_len"]),
            "metric_primary": f"S={v2_ctx.ann.index_shards} x R={v2_ctx.ann.replica_groups} · {float(st.get('tool_ann', 0.0)):.1f}ms (Tail {ann_tail_ms:.1f}ms)",
            "metric_secondary": f"{v2_ctx.ann.total_cpu_cores}c CPU · {v2_ctx.ann.total_ram_gb:.0f}G RAM",
            "gpus": 0,
            "cpu_cores": v2_ctx.ann.total_cpu_cores,
            "dram_gb": v2_ctx.ann.total_ram_gb,
            "enabled": True,
        },
        "gr_onerec": {
            "status": gr_status,
            "utilization_pct": round(gr_util * 100.0, 1) if cand.gr_enabled else 0.0,
            "peak_queue_len": int(gr_stat["peak_queue_len"]) if cand.gr_enabled else 0,
            "metric_primary": (
                f"Util {gr_util * 100:.1f}% · B={cand.gr_beam_width} · {gr_ms:.0f}ms"
                if cand.gr_enabled
                else "DISABLED (ANN-Only)"
            ),
            "metric_secondary": (
                f"Q={int(gr_stat['peak_queue_len'])} · {cand.num_gr_replicas} GPU · {cand.num_gr_replicas * 4}c Trie"
                if cand.gr_enabled
                else "Toggle ON to boost Hit@10"
            ),
            "gpus": cand.num_gr_replicas if cand.gr_enabled else 0,
            "cpu_cores": cand.num_gr_replicas * 4 if cand.gr_enabled else 0,
            "dram_gb": 0.0,
            "enabled": cand.gr_enabled,
        },
        "dlrm_ranker": {
            "status": dlrm_status,
            "utilization_pct": round(float(dlrm_stat["utilization"]) * 100.0, 1),
            "peak_queue_len": int(dlrm_stat["peak_queue_len"]),
            "metric_primary": f"R={v2_ctx.dlrm.dp_replicas}xS={v2_ctx.dlrm.mp_shards} · {float(st.get('tool_dlrm', 0.0)):.1f}ms · {rep4d.dlrm_effective_placement}",
            "metric_secondary": f"Emb {v2_ctx.dlrm.emb_table_gb:.0f}G · A2A {float(st.get('alltoall_comm', 0.0)):.2f}ms",
            "gpus": v2_ctx.dlrm.total_gpus,
            "cpu_cores": v2_ctx.dlrm.dp_replicas * v2_ctx.dlrm.cpu_cores_per_replica,
            "dram_gb": round(rep4d.gpu_node_dram_breakdown_gb["dlrm_host_emb"], 1),
            "enabled": True,
        },
        "feed_cache": {
            "status": cache_status,
            "utilization_pct": round(feed_fallback_rate * 100.0, 1),
            "peak_queue_len": 0,
            "metric_primary": f"Hit {feed_hit_rate * 100:.1f}% · FB {feed_fallback_rate * 100:.1f}% · {feed_e2e_p99:.1f}ms",
            "metric_secondary": f"{rep4d.effective_feed_cache_users // 1000}k users · {rep4d.cpu_node_dram_breakdown_gb['feed_cache']:.1f}G RAM",
            "gpus": 0,
            "cpu_cores": 0,
            "dram_gb": rep4d.cpu_node_dram_breakdown_gb["feed_cache"],
            "enabled": True,
        },
    }

    # Optional v2.0 DAG node telemetry
    if v2_ctx.fs.enabled:
        fs_st = t_stats.get("feature_store", {"utilization": 0.0, "peak_queue_len": 0})
        node_telemetry["feature_store"] = {
            "status": "critical" if rep4d.cpu_host_dram_oom else _status_from_ratio(float(fs_st["utilization"]), 0.75, 0.92),
            "utilization_pct": round(float(fs_st["utilization"]) * 100.0, 1),
            "peak_queue_len": int(fs_st["peak_queue_len"]),
            "metric_primary": f"Util {float(fs_st['utilization']) * 100:.1f}% · {float(st.get('tool_feature_store', 0.0)):.2f}ms",
            "metric_secondary": f"{v2_ctx.fs.cpu_cores}c CPU · {v2_ctx.fs.ram_gb:.0f}G RAM",
            "gpus": 0,
            "cpu_cores": v2_ctx.fs.cpu_cores,
            "dram_gb": v2_ctx.fs.ram_gb,
            "enabled": True,
        }
    if v2_ctx.coarse.enabled:
        cr_st = t_stats.get("coarse_ranker", {"utilization": 0.0, "peak_queue_len": 0})
        node_telemetry["coarse_ranker"] = {
            "status": _status_from_ratio(float(cr_st["utilization"]), 0.75, 0.92),
            "utilization_pct": round(float(cr_st["utilization"]) * 100.0, 1),
            "peak_queue_len": int(cr_st["peak_queue_len"]),
            "metric_primary": f"K {v2_ctx.coarse.k_in}->{v2_ctx.coarse.k_out} · {float(st.get('tool_coarse_ranker', 0.0)):.2f}ms",
            "metric_secondary": (
                f"{v2_ctx.coarse.gpu_replicas} GPU" if v2_ctx.coarse.device == "gpu" else f"{v2_ctx.coarse.cpu_cores}c CPU · {v2_ctx.coarse.ram_gb:.0f}G"
            ),
            "gpus": v2_ctx.coarse.gpu_replicas if v2_ctx.coarse.device == "gpu" else 0,
            "cpu_cores": 0 if v2_ctx.coarse.device == "gpu" else v2_ctx.coarse.cpu_cores,
            "dram_gb": v2_ctx.coarse.ram_gb,
            "enabled": True,
        }
    if v2_ctx.reranker.enabled:
        rr_st = t_stats.get("second_stage_reranker", {"utilization": 0.0, "peak_queue_len": 0})
        node_telemetry["second_stage_reranker"] = {
            "status": _status_from_ratio(float(rr_st["utilization"]), 0.75, 0.92),
            "utilization_pct": round(float(rr_st["utilization"]) * 100.0, 1),
            "peak_queue_len": int(rr_st["peak_queue_len"]),
            "metric_primary": f"Top-{v2_ctx.reranker.k_in} · {float(st.get('tool_reranker', 0.0)):.2f}ms",
            "metric_secondary": (
                f"{v2_ctx.reranker.gpu_replicas} GPU" if v2_ctx.reranker.device == "gpu" else f"{v2_ctx.reranker.cpu_cores}c CPU"
            ),
            "gpus": v2_ctx.reranker.gpu_replicas if v2_ctx.reranker.device == "gpu" else 0,
            "cpu_cores": 0 if v2_ctx.reranker.device == "gpu" else v2_ctx.reranker.cpu_cores,
            "dram_gb": v2_ctx.reranker.ram_gb,
            "enabled": True,
        }
    for cid, cspec in v2_ctx.custom_stages.items():
        cs_st = t_stats.get(cid, {"utilization": 0.0, "peak_queue_len": 0})
        node_telemetry[cid] = {
            "status": _status_from_ratio(float(cs_st["utilization"]), 0.75, 0.92),
            "utilization_pct": round(float(cs_st["utilization"]) * 100.0, 1),
            "peak_queue_len": int(cs_st["peak_queue_len"]),
            "metric_primary": f"p50={cspec.p50_ms:.1f}ms · Util {float(cs_st['utilization']) * 100:.1f}%",
            "metric_secondary": f"{cspec.cpu_cores}c CPU · {cspec.ram_gb:.0f}G RAM",
            "gpus": 0,
            "cpu_cores": cspec.cpu_cores,
            "dram_gb": cspec.ram_gb,
            "enabled": True,
        }

    # ── Combine Hardware 4D Alerts + Runtime Simulation Bottleneck Diagnostics ──
    diagnostics: List[Dict[str, str]] = list(rep4d.hardware_alerts)

    if cand.cluster_mode == "naive_colocate" and lc_e2e_p99 > wl.sla_lc_e2e_p99_ms:
        diagnostics.append(
            {
                "severity": "critical",
                "node": "small_llm_pool",
                "title": "Head-of-Line Blocking in Naive-Colocate",
                "detail": f"BE refresh jobs share an unprotected FIFO queue with LC chat, pushing LC p99 to {lc_e2e_p99:.0f} ms (SLA {wl.sla_lc_e2e_p99_ms:.0f} ms).",
                "action": "Switch cluster mode to DualMode-Coordinated for step-level LC preemption & BE staleness cancellation.",
            }
        )
    if hbm_pct >= 92.0 and kv_evictions > 0:
        diagnostics.append(
            {
                "severity": "critical",
                "node": "small_llm_pool",
                "title": f"{cand.llm_model} KV HBM Cliff Triggered ({peak_hbm_mb / 1024:.2f}/{hbm_cap_mb / 1024:.2f} GiB)",
                "detail": f"{kv_evictions} KV evictions caused {float(st.get('kv_recompute', 0.0)):.1f} ms/session recompute overhead under '{cand.kv_policy}'.",
                "action": "Enable Async DRAM-Offload (ensure sufficient GPU-node Host DRAM) to eliminate evictions.",
            }
        )
    if ann_tail_ms >= 8.0 and v2_ctx.ann.index_shards >= 4:
        diagnostics.append(
            {
                "severity": "warning" if ann_tail_ms < 20.0 else "critical",
                "node": "ann_search",
                "title": f"ANN Scatter-Gather Tail-at-Scale ({v2_ctx.ann.index_shards} Shards, +{ann_tail_ms:.1f} ms tail)",
                "detail": f"Fanning out every query across S={v2_ctx.ann.index_shards} shards amplifies max(t_i) tail latency.",
                "action": "Reduce index_shards (S) and add replica_groups (R) to expand throughput without tail amplification.",
            }
        )
    if nic_util >= 0.70 or float(st.get("inter_node_nic", 0.0)) >= 12.0:
        diagnostics.append(
            {
                "severity": "critical" if nic_util >= 0.85 else "warning",
                "node": "control_plane",
                "title": f"Inter-Node NIC Congestion ({nic_util * 100:.1f}% util, {float(st.get('inter_node_nic', 0.0)):.1f} ms/sess)",
                "detail": f"Cross-node candidate & embedding transfers are saturating the {v2_ctx.hw.effective_inter_node_nic_gbps():.0f} Gbps NIC link.",
                "action": "Upgrade cluster NIC to 100/200 Gbps, insert a Coarse Ranker funnel, or colocate heavy stages.",
            }
        )
    if cand.gr_enabled and (gr_ms >= 300.0 or int(gr_stat["peak_queue_len"]) >= 6 or gr_util >= 0.80):
        diagnostics.append(
            {
                "severity": "critical" if gr_ms >= 500.0 else "warning",
                "node": "gr_onerec",
                "title": f"GR-OneRec SID Pool Saturated (Util {gr_util * 100:.0f}%, Mean {gr_ms:.0f} ms)",
                "detail": f"At Beam={cand.gr_beam_width}, GR queue peaked at {int(gr_stat['peak_queue_len'])}.",
                "action": "Add GR-SID GPU replicas, switch to Adaptive Hybrid routing, or lower beam width.",
            }
        )
    if cand.orchestrator_protocol == "http_json" and total_arrival_qps * wl.burst_multiplier >= 320.0:
        diagnostics.append(
            {
                "severity": "critical" if feed_e2e_p99 >= 20.0 else "warning",
                "node": "control_plane",
                "title": "HTTP/1.1 + JSON Control-Plane Serialization Inflection",
                "detail": f"Cluster arrival ({total_arrival_qps * wl.burst_multiplier:.0f} QPS) crosses the 324 QPS JSON knee; Feed p99={feed_e2e_p99:.1f} ms.",
                "action": "Switch Control Plane protocol from HTTP/1.1+JSON to gRPC+Protobuf.",
            }
        )
    if cand.early_exit_turn_cap is None and lc_e2e_p99 > wl.sla_lc_e2e_p99_ms and float(st.get("llm_decode", 0.0)) > 1500.0:
        diagnostics.append(
            {
                "severity": "warning",
                "node": "small_llm_pool",
                "title": "Turn-3 Explanation Synthesis Violating LC SLA",
                "detail": f"LLM decode consumes {float(st.get('llm_decode', 0.0)):.0f} ms/session; Turn 3 adds ~53% tokens with 0% Hit@10 gain.",
                "action": "Enable Turn-2 Early Exit to halve decode latency with zero ranking loss.",
            }
        )
    if feed_completed > 0 and feed_hit_rate < 0.40:
        diagnostics.append(
            {
                "severity": "warning",
                "node": "feed_cache",
                "title": f"Feed Cache Depletion / Fallback Storm ({feed_hit_rate * 100:.1f}% Hit)",
                "detail": f"{feed_fallback_rate * 100:.1f}% of Feed traffic fell back to traditional pipeline (mean {feed_fallback_mean:.1f} ms).",
                "action": "Increase CPU-node RAM / Feed cache budget or enable DualMode staleness cancellation.",
            }
        )
    if not diagnostics:
        diagnostics.append(
            {
                "severity": "healthy",
                "node": "control_plane",
                "title": "All 4D Resources & Dual-Mode SLAs Healthy",
                "detail": (
                    f"LC p99={lc_e2e_p99:.0f}ms, Feed p99={feed_e2e_p99:.1f}ms, "
                    f"GPU DRAM {gpu_dram_pct:.0f}%, CPU RAM {cpu_dram_pct:.0f}%, NIC {nic_util * 100:.1f}%."
                ),
                "action": "Cluster is balanced across GPU, CPU, Host DRAM, and NIC dimensions.",
            }
        )

    topology_yaml = yaml.safe_dump(
        {
            "version": "2.0",
            "cluster_mode": cand.cluster_mode,
            "hardware": eff_bp.hardware.model_dump(),
            "orchestrator": {"cpu_cores": eff_bp.orch_cpu_cores, "serialization": cand.orchestrator_protocol},
            "small_llm_pool": {
                "model_name": cand.llm_model,
                "tp_size": 1,
                "num_replicas": cand.num_llm_replicas,
                "kv_retention_policy": cand.kv_policy,
                "dram_offload_gb_per_replica": rep4d.effective_kv_offload_gb_per_replica,
                "early_exit_turn_cap": cand.early_exit_turn_cap,
            },
            "dlrm_v2": {
                "dp_replicas": v2_ctx.dlrm.dp_replicas,
                "mp_shards": v2_ctx.dlrm.mp_shards,
                "emb_table_gb": v2_ctx.dlrm.emb_table_gb,
                "emb_dim": v2_ctx.dlrm.emb_dim,
                "num_sparse_fields": v2_ctx.dlrm.num_sparse_fields,
                "k_candidates": v2_ctx.dlrm.k_candidates,
                "emb_placement": rep4d.dlrm_effective_placement,
            },
            "ann_v2": {
                "index_shards": v2_ctx.ann.index_shards,
                "replica_groups": v2_ctx.ann.replica_groups,
                "cpu_cores_per_shard": v2_ctx.ann.cpu_cores_per_shard,
            },
            "dag_stages": dag_info["lc_tool_stages"],
        },
        sort_keys=False,
    )

    sim_wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "blueprint": eff_bp.model_dump(),
        "workload": wl.model_dump(),
        "kpis": {
            "lc_goodput_qps": round(lc_goodput, 3),
            "lc_slo_attainment": round(lc_slo, 4),
            "lc_completed": lc_completed,
            "feed_completed": feed_completed,
            "lc_e2e_p50_ms": round(lc_e2e_p50, 1),
            "lc_e2e_p99_ms": round(lc_e2e_p99, 1),
            "lc_ttft_p50_ms": round(lc_ttft_p50, 1),
            "lc_ttft_p99_ms": round(lc_ttft_p99, 1),
            "feed_e2e_p50_ms": round(feed_e2e_p50, 2),
            "feed_e2e_p99_ms": round(feed_e2e_p99, 2),
            "feed_cache_hit_rate": round(feed_hit_rate, 4),
            "feed_fallback_rate": round(feed_fallback_rate, 4),
            "effective_hit_at_10": round(eff_hit, 4),
            "effective_ndcg_at_10": round(eff_ndcg, 4),
            "lc_hit_at_10": round(lc_hit, 4),
            "lc_ndcg_at_10": round(lc_ndcg, 4),
            "wasted_be_token_ratio": round(wasted_be_ratio, 4),
            "wasted_be_tokens": int(s.get("wasted_be_tokens", 0)),
            "total_be_tokens": int(s.get("total_be_tokens", 0)),
            "be_completed": int(s.get("be_completed", 0)),
            "be_cancelled": int(s.get("be_cancelled", 0)),
            "kv_evictions": kv_evictions,
            "kv_offloads": kv_offloads,
            "peak_hbm_kv_mb_per_replica": round(peak_hbm_mb, 1),
            "kv_hbm_capacity_mb": round(hbm_cap_mb, 1),
            "llm_gpu_utilization": round(llm_util, 4),
            "total_gpus": int(fp["total_gpus"]),
            "total_cpu_cores": int(fp["total_cpu_cores"]),
            "total_host_dram_gb": float(fp["total_host_dram_gb"]),
            "num_gpu_nodes": int(fp["num_gpu_nodes"]),
            "num_cpu_nodes": int(fp["num_cpu_nodes"]),
            "total_nodes": int(fp["total_nodes"]),
            "nic_utilization_pct": round(nic_util * 100.0, 1),
            "gpu_host_dram_pct": gpu_dram_pct,
            "cpu_host_dram_pct": cpu_dram_pct,
            "cpu_node_cpu_oversub_ratio": rep4d.cpu_node_cpu_oversub_ratio,
            "pcie_contention_factor": rep4d.pcie_contention_factor,
            "hourly_cost_usd": round(hr_cost, 2),
            "cost_per_1k_lc_usd": round(cost_per_1k_lc, 3),
            "cost_per_1k_total_usd": round(cost_per_1k_total, 4),
            "goodput_per_dollar": round(gp_per_dollar, 4),
            "utility_weighted_goodput": round(util_gp, 4),
            "meets_all_sla": meets_all_sla,
            "sim_wall_time_ms": sim_wall_ms,
        },
        "breakdown_ms": {
            "orchestrator": round(float(st.get("orchestrator", 0.0)), 2),
            "llm_queue": round(float(st.get("llm_queue", 0.0)), 2),
            "llm_prefill": round(float(st.get("llm_prefill", 0.0)), 2),
            "llm_decode": round(float(st.get("llm_decode", 0.0)), 2),
            "kv_recompute": round(float(st.get("kv_recompute", 0.0)), 2),
            "kv_offload_reload": round(float(st.get("kv_offload_reload", 0.0)), 2),
            "tool_ann": round(float(st.get("tool_ann", 0.0)), 2),
            "tool_gr": round(float(st.get("tool_gr", 0.0)), 2),
            "tool_dlrm": round(float(st.get("tool_dlrm", 0.0)), 2),
            "tool_feature_store": round(float(st.get("tool_feature_store", 0.0)), 2),
            "tool_coarse_ranker": round(float(st.get("tool_coarse_ranker", 0.0)), 2),
            "tool_reranker": round(float(st.get("tool_reranker", 0.0)), 2),
            "tool_custom": round(float(st.get("tool_custom", 0.0)), 2),
            "alltoall_comm": round(float(st.get("alltoall_comm", 0.0)), 2),
            "scatter_gather_tail": round(float(st.get("scatter_gather_tail", 0.0)), 2),
            "inter_node_nic": round(float(st.get("inter_node_nic", 0.0)), 2),
            "emb_dram_lookup": round(float(st.get("emb_dram_lookup", 0.0)), 2),
            "tool_queueing": round(float(st.get("tool_queueing", 0.0)), 2),
            "feed_fallback_mean": round(feed_fallback_mean, 2),
        },
        "resources_4d": {
            "cluster_footprint": fp,
            "gpu_allocation": rep4d.gpu_allocation,
            "dlrm_hbm_oom": rep4d.dlrm_hbm_oom,
            "dlrm_effective_placement": rep4d.dlrm_effective_placement,
            "gpu_node_dram_used_gb": rep4d.gpu_host_dram_used_gb,
            "gpu_node_dram_capacity_gb": rep4d.gpu_host_dram_capacity_gb,
            "gpu_host_dram_oom": rep4d.gpu_host_dram_oom,
            "gpu_node_dram_breakdown_gb": rep4d.gpu_node_dram_breakdown_gb,
            "cpu_node_dram_used_gb": rep4d.cpu_host_dram_used_gb,
            "cpu_node_dram_capacity_gb": rep4d.cpu_host_dram_capacity_gb,
            "cpu_host_dram_oom": rep4d.cpu_host_dram_oom,
            "cpu_node_dram_breakdown_gb": rep4d.cpu_node_dram_breakdown_gb,
            "gpu_node_cpu_allocated": rep4d.gpu_node_cpu_allocated,
            "gpu_node_cpu_capacity": rep4d.gpu_node_cpu_capacity,
            "gpu_node_cpu_oversub_ratio": rep4d.gpu_node_cpu_oversub_ratio,
            "cpu_node_cpu_allocated": rep4d.cpu_node_cpu_allocated,
            "cpu_node_cpu_capacity": rep4d.cpu_node_cpu_capacity,
            "cpu_node_cpu_oversub_ratio": rep4d.cpu_node_cpu_oversub_ratio,
            "nic_utilization_pct": round(nic_util * 100.0, 1),
            "nic_gbps": v2_ctx.hw.effective_inter_node_nic_gbps(),
            "pcie_contention_factor": rep4d.pcie_contention_factor,
            "effective_kv_offload_gb_per_replica": rep4d.effective_kv_offload_gb_per_replica,
            "kv_offload_degraded_to_recompute": rep4d.kv_offload_degraded_to_recompute,
            "effective_feed_cache_users": rep4d.effective_feed_cache_users,
            "feed_cache_ram_truncated": rep4d.feed_cache_ram_truncated,
        },
        "dag_validation": dag_info,
        "node_telemetry": node_telemetry,
        "diagnostics": diagnostics,
        "topology_yaml": topology_yaml,
    }


def _pct_delta(new_val: float, base_val: float) -> float:
    if abs(base_val) < 1e-6:
        return 0.0 if abs(new_val) < 1e-6 else 100.0
    return round((new_val - base_val) / abs(base_val) * 100.0, 2)


# ── FastAPI App Setup ─────────────────────────────────────────────────────────
app = FastAPI(
    title="Rec-Vidur Visual Blueprint Studio API (v2.0)",
    version="2.0.0",
    description="4D Heterogeneous Resource & Free-Form DAG Simulation API for Agentic RecSys.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "2.0.0",
        "profiles_present": PROFILE_DIR.exists(),
        "traces_present": TRACE_PARQUET.exists(),
        "studio_dist_present": (STUDIO_DIST_DIR / "index.html").exists(),
    }


@app.get("/api/catalog")
def get_catalog() -> Dict[str, Any]:
    return REGISTRY.get_catalog()


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {"presets": _build_presets()}


@app.post("/api/validate_dag")
def validate_dag_endpoint(req: ValidateDAGRequest) -> Dict[str, Any]:
    d_nodes = [DAGNodeSpec(id=n.id, kind=n.kind, label=n.label, enabled=n.enabled, node_group=n.node_group) for n in req.nodes]
    d_edges = [DAGEdgeSpec(id=e.id, source=e.source, target=e.target, edge_kind=e.edge_kind) for e in req.edges]
    val = validate_and_compile_dag(d_nodes, d_edges)
    return {
        "valid": val.valid,
        "errors": val.errors,
        "warnings": val.warnings,
        "lc_tool_stages": val.lc_tool_stages,
        "fallback_stages": val.fallback_stages,
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> Dict[str, Any]:
    try:
        return _run_blueprint_simulation(req.blueprint, req.workload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {exc}") from exc


@app.post("/api/compare")
def compare(req: CompareRequest) -> Dict[str, Any]:
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_base = pool.submit(_run_blueprint_simulation, req.baseline, req.workload)
            f_cand = pool.submit(_run_blueprint_simulation, req.candidate, req.workload)
            base_res = f_base.result()
            cand_res = f_cand.result()

        bk = base_res["kpis"]
        ck = cand_res["kpis"]
        deltas = {
            "lc_goodput_delta_pct": _pct_delta(ck["lc_goodput_qps"], bk["lc_goodput_qps"]),
            "lc_e2e_p99_delta_pct": _pct_delta(ck["lc_e2e_p99_ms"], bk["lc_e2e_p99_ms"]),
            "lc_ttft_p99_delta_pct": _pct_delta(ck["lc_ttft_p99_ms"], bk["lc_ttft_p99_ms"]),
            "feed_e2e_p99_delta_pct": _pct_delta(ck["feed_e2e_p99_ms"], bk["feed_e2e_p99_ms"]),
            "effective_hit_at_10_delta_pp": round((ck["effective_hit_at_10"] - bk["effective_hit_at_10"]) * 100.0, 2),
            "effective_ndcg_at_10_delta_pp": round((ck["effective_ndcg_at_10"] - bk["effective_ndcg_at_10"]) * 100.0, 2),
            "feed_cache_hit_delta_pp": round((ck["feed_cache_hit_rate"] - bk["feed_cache_hit_rate"]) * 100.0, 2),
            "wasted_be_ratio_delta_pp": round((ck["wasted_be_token_ratio"] - bk["wasted_be_token_ratio"]) * 100.0, 2),
            "cost_per_1k_lc_delta_pct": _pct_delta(ck["cost_per_1k_lc_usd"], bk["cost_per_1k_lc_usd"]),
            "utility_goodput_delta_pct": _pct_delta(ck["utility_weighted_goodput"], bk["utility_weighted_goodput"]),
        }
        return {
            "baseline": base_res,
            "candidate": cand_res,
            "deltas": deltas,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}") from exc


@app.post("/api/auto_plan")
def auto_plan(req: AutoPlanRequest) -> Dict[str, Any]:
    """Run real `RecAutoPlanner` search over GPU allocations, GR knobs, Early Exit, & KV policies."""
    t0 = time.perf_counter()
    budget = req.total_gpu_budget
    n_dlrm = 1 if budget <= 8 else (2 if budget <= 24 else 4)
    rem = budget - n_dlrm
    if rem < 2:
        raise HTTPException(status_code=400, detail="total_gpu_budget must be at least 4 GPUs.")

    ee_options: List[Optional[int]] = [2, None] if req.allow_early_exit else [None]
    candidates: List[Tuple[CandidateConfig, BlueprintConfig]] = []

    for ee in ee_options:
        bp = BlueprintConfig(
            name=f"{budget}G ANN-Only ({rem}L+0G+{n_dlrm}D){' +EE2' if ee == 2 else ''}",
            cluster_mode="dual_mode_shared",
            llm_model=req.llm_model,
            num_llm_replicas=rem,
            num_dlrm_replicas=n_dlrm,
            num_gr_replicas=0,
            num_ann_replicas=max(2, budget // 8),
            gr_enabled=False,
            routing_policy="ann_only",
            gr_beam_width=16,
            kv_policy="dram_offload",
            early_exit_turn_cap=ee,
            orchestrator_protocol="grpc",
            enable_staleness_expiry=True,
        )
        dn, de = build_default_dag_for_blueprint(bp)
        bp = bp.model_copy(update={"dag_nodes": dn, "dag_edges": de})
        candidates.append((bp.to_candidate(f"plan_ann_ee{ee or 3}"), bp))

    gr_shares = sorted({max(1, round(rem * f)) for f in (0.15, 0.25, 0.35) if rem - max(1, round(rem * f)) >= 1})
    for n_gr in gr_shares:
        n_llm = rem - n_gr
        for routing in ("adaptive", "gr_only"):
            for bw in (8, 16):
                for ee in ee_options:
                    bp = BlueprintConfig(
                        name=f"{budget}G {'GR' if routing == 'gr_only' else 'Hybrid'} B{bw} ({n_llm}L+{n_gr}G+{n_dlrm}D){' +EE2' if ee == 2 else ''}",
                        cluster_mode="dual_mode_shared",
                        llm_model=req.llm_model,
                        num_llm_replicas=n_llm,
                        num_dlrm_replicas=n_dlrm,
                        num_gr_replicas=n_gr,
                        num_ann_replicas=max(2, budget // 8),
                        gr_enabled=True,
                        routing_policy=routing,
                        adaptive_gr_fraction=0.50,
                        gr_beam_width=bw,
                        kv_policy="dram_offload",
                        early_exit_turn_cap=ee,
                        orchestrator_protocol="grpc",
                        enable_staleness_expiry=True,
                    )
                    dn, de = build_default_dag_for_blueprint(bp)
                    bp = bp.model_copy(update={"dag_nodes": dn, "dag_edges": de})
                    candidates.append((bp.to_candidate(f"plan_{routing}_g{n_gr}_b{bw}_ee{ee or 3}"), bp))

    sla = SLAConstraints(
        lc_e2e_p99_ms=req.sla_lc_e2e_p99_ms,
        lc_ttft_p99_ms=req.sla_lc_ttft_p99_ms,
        feed_e2e_p99_ms=req.sla_feed_e2e_p99_ms,
        min_lc_slo_attainment=0.90,
    )
    tasks = [
        {
            "candidate": cand,
            "lc_qps": req.target_lc_qps,
            "feed_qps": req.target_feed_qps,
            "duration_seconds": req.duration_seconds,
            "warmup_seconds": min(5.0, req.duration_seconds * 0.25),
            "sla": sla,
            "seed": 42,
            "extra_meta": {"blueprint_idx": idx},
        }
        for idx, (cand, _) in enumerate(candidates)
    ]

    workers = min(8, max(1, os.cpu_count() or 4), len(tasks))
    planner = RecAutoPlanner(profile_dir=PROFILE_DIR, trace_parquet=TRACE_PARQUET, num_workers=workers)
    df = planner.evaluate_fixed_grid(tasks)

    if req.optimize_for == "goodput_per_dollar":
        df = df.sort_values(["meets_all_sla", "goodput_per_dollar", "lc_e2e_p99_ms"], ascending=[False, False, True])
    elif req.optimize_for == "min_p99":
        df = df.sort_values(["meets_all_sla", "lc_e2e_p99_ms", "effective_hit_at_10"], ascending=[False, True, False])
    else:
        df = df.sort_values(
            ["meets_all_sla", "utility_weighted_goodput", "lc_e2e_p99_ms"],
            ascending=[False, False, True],
        )

    ranked = []
    for _, row in df.head(6).iterrows():
        bp_idx = int(row["blueprint_idx"])
        bp_obj = candidates[bp_idx][1]
        ranked.append(
            {
                "name": bp_obj.name,
                "meets_all_sla": bool(row["meets_all_sla"]),
                "allocation": f"{int(row['num_llm_replicas'])}L : {int(row['num_gr_replicas'])}G : {int(row['num_dlrm_replicas'])}D",
                "gr_enabled": bool(row["gr_enabled"]),
                "routing_policy": str(row["routing_policy"]),
                "gr_beam_width": int(row["gr_beam_width"]),
                "early_exit_turn_cap": None if pd.isna(row["early_exit_turn_cap"]) else int(row["early_exit_turn_cap"]),
                "lc_goodput_qps": round(float(row["lc_goodput_qps"]), 3),
                "lc_e2e_p99_ms": round(float(row["lc_e2e_p99_ms"]), 1),
                "feed_e2e_p99_ms": round(float(row["feed_e2e_p99_ms"]), 2),
                "effective_hit_at_10": round(float(row["effective_hit_at_10"]), 4),
                "effective_ndcg_at_10": round(float(row["effective_ndcg_at_10"]), 4),
                "cost_per_1k_lc_usd": round(float(row["cost_per_1k_lc_usd"]), 3),
                "goodput_per_dollar": round(float(row["goodput_per_dollar"]), 4),
                "utility_weighted_goodput": round(float(row["utility_weighted_goodput"]), 4),
                "blueprint": bp_obj.model_dump(),
            }
        )

    return {
        "evaluated_candidates": len(candidates),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "optimize_for": req.optimize_for,
        "recommended": ranked[0] if ranked else None,
        "top_candidates": ranked,
    }


# ── Single-Port Static SPA Mounting ───────────────────────────────────────────
if (STUDIO_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(STUDIO_DIST_DIR / "assets")), name="studio-assets")


@app.get("/", include_in_schema=False)
def serve_studio_index() -> Any:
    index_html = STUDIO_DIST_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html), headers={"Cache-Control": "no-cache"})
    return {
        "service": "Rec-Vidur Visual Blueprint Studio API (v2.0)",
        "message": "Frontend not built yet. Run `cd studio_ui && npm ci && npm run build`, then reload.",
        "docs": "/docs",
    }


@app.get("/{full_path:path}", include_in_schema=False)
def serve_studio_spa(full_path: str) -> Any:
    if full_path.startswith("api/") or full_path in ("docs", "redoc", "openapi.json"):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = (STUDIO_DIST_DIR / full_path).resolve()
    try:
        candidate.relative_to(STUDIO_DIST_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Forbidden") from exc
    if candidate.is_file():
        return FileResponse(str(candidate))
    index_html = STUDIO_DIST_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html), headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="Not found")
