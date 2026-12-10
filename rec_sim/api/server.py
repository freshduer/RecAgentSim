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
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Tuple
import uuid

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
    GPU_BASE_HOURLY_USD,
    GPU_DEFAULT_HBM_GB,
    GPUNodeGroupSpec,
    GRInstanceSpec,
    QualityProfileConfig,
    SecondStageRerankerSpec,
    SmallLLMInstanceSpec,
    V2HardwareModels,
    V2SimulationContext,
    audit_4d_resources,
    validate_and_compile_dag,
)
from rec_sim.core.capacity_planner import analyze_bottlenecks, run_capacity_probe, run_right_size
from rec_sim.core.node_diagnostics import attach_node_issues
from rec_sim.core.v3_placement import audit_4d_resources_v3
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import (
    TrajectoryLookupTable,
    generate_open_loop_trace,
    generate_sample_production_trace_jsonl,
    parse_custom_trace_content,
)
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
                    "label": "NVIDIA Tesla V100S-PCIE-32GB (E2E Calibrated)",
                    "vram_gib": 32.0,
                    "hourly_usd": GPU_BASE_HOURLY_USD["V100S-32GB"],
                    "calibrated": True,
                    "dlrm_speedup": v2m.gpu_speed_factor("V100S-32GB", "dlrm_hbm"),
                    "llm_prefill_speedup": v2m.gpu_speed_factor("V100S-32GB", "llm_prefill"),
                    "llm_decode_speedup": v2m.gpu_speed_factor("V100S-32GB", "llm_decode"),
                    "calibration_error_e2e_p50_pct": 6.96,
                    "calibration_error_e2e_p99_pct": 8.40,
                },
                {
                    "id": "RTX4090-24GB",
                    "label": "NVIDIA GeForce RTX 4090-24GB (Hardware Calibrated)",
                    "vram_gib": 24.0,
                    "hourly_usd": GPU_BASE_HOURLY_USD["RTX4090-24GB"],
                    "calibrated": "RTX4090-24GB" in v2m._calibrated_gpu_types,
                    "dlrm_speedup": v2m.gpu_speed_factor("RTX4090-24GB", "dlrm_hbm"),
                    "llm_prefill_speedup": v2m.gpu_speed_factor("RTX4090-24GB", "llm_prefill"),
                    "llm_decode_speedup": v2m.gpu_speed_factor("RTX4090-24GB", "llm_decode"),
                    "calibration_error_e2e_p50_pct": 6.96,
                    "calibration_error_e2e_p99_pct": 8.40,
                },
                {
                    "id": "L40S-48GB",
                    "label": "NVIDIA L40S-48GB (Analytical Speedup)",
                    "vram_gib": 48.0,
                    "hourly_usd": GPU_BASE_HOURLY_USD["L40S-48GB"],
                    "calibrated": "L40S-48GB" in v2m._calibrated_gpu_types,
                    "dlrm_speedup": v2m.gpu_speed_factor("L40S-48GB", "dlrm_hbm"),
                    "llm_prefill_speedup": v2m.gpu_speed_factor("L40S-48GB", "llm_prefill"),
                    "llm_decode_speedup": v2m.gpu_speed_factor("L40S-48GB", "llm_decode"),
                    "calibration_error_e2e_p50_pct": 8.0,
                    "calibration_error_e2e_p99_pct": 10.0,
                },
                {
                    "id": "A100-80GB",
                    "label": "NVIDIA A100-SXM-80GB (Analytical Speedup)",
                    "vram_gib": 80.0,
                    "hourly_usd": GPU_BASE_HOURLY_USD["A100-80GB"],
                    "calibrated": "A100-80GB" in v2m._calibrated_gpu_types,
                    "dlrm_speedup": v2m.gpu_speed_factor("A100-80GB", "dlrm_hbm"),
                    "llm_prefill_speedup": v2m.gpu_speed_factor("A100-80GB", "llm_prefill"),
                    "llm_decode_speedup": v2m.gpu_speed_factor("A100-80GB", "llm_decode"),
                    "calibration_error_e2e_p50_pct": 8.0,
                    "calibration_error_e2e_p99_pct": 10.0,
                },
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
                    "label": "Vector Index (FAISS-IVF · 1M Sharded)",
                    "required": True,
                    "catalog_size": 1000000,
                    "p50_c1_ms": round(float(ann_c1["p50_ms"].iloc[0]), 2) if not ann_c1.empty else 2.22,
                    "shard_options": [1, 2, 4, 8],
                    "cpu_knee_cores": 16,
                },
                "dlrm_ranker": {
                    "id": "dlrm_ranker",
                    "label": "Sparse Table Ranker (DLRM · Sharded GPU)",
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
                    "label": "Feature Store (KV Lookup · In-Memory)",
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
class GPUNodeGroupModel(BaseModel):
    group_id: str = "gpu_group_0"
    gpu_type: Literal["V100S-32GB", "RTX4090-24GB", "L40S-48GB", "A100-80GB"] = "V100S-32GB"
    num_nodes: int = Field(default=1, ge=0, le=256)
    gpus_per_node: int = Field(default=4, ge=1, le=16)
    gpu_hbm_gb: float = Field(default=32.0, ge=8.0, le=192.0)
    cpu_cores_per_node: int = Field(default=48, ge=4, le=256)
    host_dram_gb_per_node: float = Field(default=512.0, ge=32.0, le=4096.0)
    pcie_agg_bw_gbps: float = Field(default=36.0, ge=8.0, le=512.0)
    intra_node_interconnect: Literal["pcie_gen3", "pcie_gen4", "nvlink"] = "pcie_gen3"
    nic_gbps: float = Field(default=20.0, ge=1.0, le=800.0)


class ClusterHardwareModel(BaseModel):
    fleet_mode: Literal["fixed_fleet", "auto_provision"] = "auto_provision"
    num_gpu_nodes: Optional[int] = Field(default=None, ge=0, le=256)
    gpu_type: Optional[str] = None
    gpus_per_node: int = Field(default=4, ge=1, le=16)
    gpu_hbm_gb: float = Field(default=32.0, ge=8.0, le=192.0)
    gpu_node_cpu_cores: int = Field(default=48, ge=4, le=256)
    gpu_node_host_dram_gb: float = Field(default=512.0, ge=32.0, le=4096.0)
    pcie_agg_bw_gbps: float = Field(default=36.0, ge=8.0, le=512.0)
    intra_node_interconnect: Literal["pcie_gen3", "pcie_gen4", "nvlink"] = "pcie_gen3"
    gpu_node_nic_gbps: float = Field(default=20.0, ge=1.0, le=800.0)
    gpu_node_groups: List[GPUNodeGroupModel] = Field(default_factory=list)
    num_cpu_nodes: int = Field(default=2, ge=0, le=256)
    cpu_node_cores: int = Field(default=64, ge=4, le=256)
    cpu_node_ram_gb: float = Field(default=256.0, ge=16.0, le=4096.0)
    cpu_node_nic_gbps: float = Field(default=20.0, ge=1.0, le=800.0)


class QualityProfileModel(BaseModel):
    enabled: bool = False
    mode: Literal["none", "builtin_ml1m", "custom"] = "none"
    metric_name: str = "Quality"
    branch_scores: Dict[str, float] = Field(default_factory=dict)
    node_bonuses: Dict[str, float] = Field(default_factory=dict)
    timeout_degrade_penalty: float = Field(default=0.05, ge=0.0, le=1.0)


class DLRMV2Model(BaseModel):
    dp_replicas: Optional[int] = Field(default=None, ge=1, le=256)
    mp_shards: int = Field(default=1, ge=1, le=16)
    emb_table_gb: float = Field(default=16.0, ge=0.5, le=2048.0)
    emb_dim: Literal[32, 64, 128] = 64
    num_sparse_fields: Literal[26, 64, 128] = 26
    mlp_size: Literal["small", "med", "large"] = "med"
    k_candidates: int = Field(default=100, ge=10, le=2000)
    emb_placement: Literal["gpu_hbm", "host_dram", "remote_ps"] = "gpu_hbm"
    hbm_cache_gb: float = Field(default=0.0, ge=0.0, le=192.0)
    hbm_cache_hit_rate: float = Field(default=0.0, ge=0.0, le=0.99)
    cpu_cores_per_replica: int = Field(default=4, ge=1, le=64)
    host_dram_gb_per_replica: float = Field(default=0.0, ge=0.0, le=1024.0)
    node_group: Literal["gpu_pool", "cpu_pool", "auto"] = "gpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = Field(default=None, ge=0.0, le=30000.0)
    on_timeout: Literal["partial_degrade", "fail"] = "partial_degrade"


class ANNV2Model(BaseModel):
    index_shards: int = Field(default=1, ge=1, le=16)
    replica_groups: Optional[int] = Field(default=None, ge=1, le=256)
    cpu_cores_per_shard: int = Field(default=8, ge=1, le=64)
    ram_gb_per_replica_group: float = Field(default=4.0, ge=0.5, le=512.0)
    catalog_million: float = Field(default=1.0, ge=0.1, le=100.0)
    node_group: Literal["cpu_pool", "gpu_pool", "auto"] = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = Field(default=None, ge=0.0, le=30000.0)
    on_timeout: Literal["partial_degrade", "fail"] = "partial_degrade"


class FeatureStoreModel(BaseModel):
    enabled: bool = False
    cpu_cores: int = Field(default=8, ge=1, le=128)
    ram_gb: float = Field(default=32.0, ge=1.0, le=2048.0)
    bytes_per_item: int = Field(default=1024, ge=64, le=16384)
    k_candidates: int = Field(default=100, ge=10, le=5000)
    node_group: Literal["cpu_pool", "gpu_pool", "auto"] = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = Field(default=None, ge=0.0, le=30000.0)
    on_timeout: Literal["partial_degrade", "fail"] = "partial_degrade"


class CoarseRankerModel(BaseModel):
    enabled: bool = False
    device: Literal["cpu", "gpu"] = "cpu"
    cpu_cores: int = Field(default=8, ge=1, le=128)
    gpu_replicas: int = Field(default=1, ge=1, le=128)
    ram_gb: float = Field(default=8.0, ge=1.0, le=512.0)
    k_in: int = Field(default=1000, ge=50, le=10000)
    k_out: int = Field(default=100, ge=10, le=2000)
    emb_dim: Literal[32, 64] = 64
    node_group: Literal["cpu_pool", "gpu_pool", "auto"] = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = Field(default=None, ge=0.0, le=30000.0)
    on_timeout: Literal["partial_degrade", "fail"] = "partial_degrade"


class SecondStageRerankerModel(BaseModel):
    enabled: bool = False
    device: Literal["gpu", "cpu"] = "gpu"
    gpu_replicas: int = Field(default=1, ge=1, le=128)
    cpu_cores: int = Field(default=8, ge=1, le=128)
    ram_gb: float = Field(default=8.0, ge=1.0, le=512.0)
    k_in: int = Field(default=50, ge=5, le=500)
    mlp_size: Literal["small", "med", "large"] = "large"
    node_group: Literal["gpu_pool", "cpu_pool"] = "gpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = Field(default=None, ge=0.0, le=30000.0)
    on_timeout: Literal["partial_degrade", "fail"] = "partial_degrade"


class CustomStageModel(BaseModel):
    stage_id: str = "custom_guardrail"
    label: str = "Safety Guardrail"
    p50_ms: float = Field(default=4.0, ge=0.1, le=2000.0)
    p99_ms: float = Field(default=10.0, ge=0.1, le=5000.0)
    cpu_cores: int = Field(default=4, ge=1, le=64)
    ram_gb: float = Field(default=4.0, ge=0.5, le=256.0)
    payload_kb: float = Field(default=32.0, ge=1.0, le=8192.0)
    node_group: Literal["cpu_pool", "gpu_pool"] = "cpu_pool"
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = Field(default=None, ge=0.0, le=30000.0)
    on_timeout: Literal["partial_degrade", "fail"] = "partial_degrade"


class DAGNodeModel(BaseModel):
    id: str
    kind: str
    label: str = ""
    enabled: bool = True
    node_group: str = "cpu_pool"
    x: float = 0.0
    y: float = 0.0
    physical_node_id: Optional[str] = None
    timeout_ms: Optional[float] = Field(default=None, ge=0.0, le=30000.0)
    on_timeout: Literal["partial_degrade", "fail"] = "partial_degrade"
    params: Dict[str, Any] = Field(default_factory=dict)


class DAGEdgeModel(BaseModel):
    id: str
    source: str
    target: str
    edge_kind: Literal["lc_main", "feed_hot", "feed_fallback", "be_refresh"] = "lc_main"


class BlueprintConfig(BaseModel):
    name: str = "Custom RecAgentSim Topology"
    cluster_mode: Literal["static_split", "naive_colocate", "sota_prio", "dual_mode_shared"] = "dual_mode_shared"
    llm_model: Literal["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"] = "Qwen2.5-3B-Instruct"
    gpu_type: Literal["V100S-32GB", "RTX4090-24GB", "L40S-48GB", "A100-80GB"] = "V100S-32GB"
    num_llm_replicas: int = Field(default=10, ge=0, le=256)
    num_ann_replicas: int = Field(default=2, ge=1, le=256)
    num_dlrm_replicas: int = Field(default=2, ge=1, le=256)
    num_gr_replicas: int = Field(default=4, ge=0, le=256)
    cpu_nodes: int = Field(default=2, ge=0, le=256)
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

    # ── v2.0 / v3.0 4D Heterogeneous Resources, Typed Multi-Instance DAG & Optional QualityProfile ──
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
    quality_profile: QualityProfileModel = Field(default_factory=QualityProfileModel)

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
    lc_qps: float = Field(default=16.0, ge=0.0, le=20000.0)
    feed_qps: float = Field(default=128.0, ge=0.0, le=20000.0)
    burst_multiplier: float = Field(default=1.0, ge=1.0, le=5.0)
    drift_churn_rate_per_min: float = Field(default=12.0, ge=1.0, le=60.0)
    sla_lc_e2e_p99_ms: float = Field(default=6000.0, ge=10.0, le=30000.0)
    sla_lc_ttft_p99_ms: float = Field(default=500.0, ge=5.0, le=5000.0)
    sla_feed_e2e_p99_ms: float = Field(default=100.0, ge=10.0, le=2000.0)
    duration_seconds: float = Field(default=20.0, ge=5.0, le=120.0)
    warmup_seconds: float = Field(default=4.0, ge=0.0, le=30.0)
    active_user_pool: int = Field(default=4000, ge=200, le=50000)
    seed: int = 42
    # v3.0 Optional Real Production Trace Replay (CSV or JSONL)
    custom_trace_content: Optional[str] = None
    custom_trace_format: Literal["auto", "csv", "jsonl"] = "auto"
    custom_trace_name: Optional[str] = None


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


class CapacityProbeRequest(BaseModel):
    blueprint: BlueprintConfig
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    probe_duration_s: float = Field(default=6.5, ge=5.0, le=15.0)
    max_scale_multiplier: float = Field(default=64.0, ge=1.5, le=128.0)


class RightSizeRequest(BaseModel):
    blueprint: BlueprintConfig
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    target_lc_qps: float = Field(default=16.0, ge=0.0, le=500.0)
    target_feed_qps: float = Field(default=128.0, ge=0.0, le=3000.0)
    sla_lc_e2e_p99_ms: float = Field(default=6000.0, ge=10.0, le=30000.0)
    sla_lc_ttft_p99_ms: float = Field(default=500.0, ge=5.0, le=5000.0)
    sla_feed_e2e_p99_ms: float = Field(default=100.0, ge=10.0, le=2000.0)
    max_gpu_nodes: int = Field(default=16, ge=1, le=64)
    max_cpu_nodes: int = Field(default=16, ge=0, le=64)
    max_hourly_usd: Optional[float] = Field(default=None, ge=1.0, le=50000.0)
    max_steps: int = Field(default=8, ge=1, le=16)


class AutoPlanRequest(BaseModel):
    mode: Literal["agentic", "pure_recsys"] = "agentic"
    total_gpu_budget: int = Field(default=16, ge=1, le=64)
    max_cpu_nodes: int = Field(default=4, ge=1, le=32)
    target_lc_qps: float = Field(default=16.0, ge=0.0, le=500.0)
    target_feed_qps: float = Field(default=128.0, ge=0.0, le=3000.0)
    llm_model: Literal["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"] = "Qwen2.5-3B-Instruct"
    emb_table_gb: float = Field(default=64.0, ge=1.0, le=1024.0)
    gpu_hbm_gb: float = Field(default=32.0, ge=16.0, le=192.0)
    gpu_node_host_dram_gb: float = Field(default=512.0, ge=64.0, le=4096.0)
    gpus_per_node: int = Field(default=4, ge=1, le=16)
    intra_node_interconnect: Literal["pcie_gen3", "pcie_gen4", "nvlink"] = "pcie_gen3"
    nic_gbps: float = Field(default=100.0, ge=10.0, le=400.0)
    sla_lc_e2e_p99_ms: float = Field(default=6000.0, ge=10.0, le=30000.0)
    sla_lc_ttft_p99_ms: float = Field(default=500.0, ge=5.0, le=5000.0)
    sla_feed_e2e_p99_ms: float = Field(default=100.0, ge=10.0, le=2000.0)
    optimize_for: Literal["utility_weighted_goodput", "goodput_per_dollar", "min_p99", "min_cost"] = "goodput_per_dollar"
    allow_early_exit: bool = True
    allow_hybrid_cache: bool = True
    duration_seconds: float = Field(default=16.0, ge=10.0, le=60.0)
    quality_profile: Optional[QualityProfileModel] = None


# ── Default DAG Builder from BlueprintConfig ──────────────────────────────────
def build_default_dag_for_blueprint(bp: BlueprintConfig) -> Tuple[List[DAGNodeModel], List[DAGEdgeModel]]:
    """Construct canonical DAG nodes & edges matching the enabled components in `bp`."""
    is_pure_recsys = bp.num_llm_replicas <= 0
    gr_on = bool((not is_pure_recsys) and bp.gr_enabled and bp.num_gr_replicas > 0 and bp.routing_policy != "ann_only")
    nodes: List[DAGNodeModel] = [
        DAGNodeModel(id="control_plane", kind="control_plane", label="Control Plane Gateway", enabled=True, node_group="cpu_pool", x=24, y=155),
    ]
    edges: List[DAGEdgeModel] = []

    if not is_pure_recsys:
        nodes.extend([
            DAGNodeModel(id="small_llm_pool", kind="small_llm_pool", label="Small-LLM Pool (TP=1)", enabled=True, node_group="gpu_pool", x=300, y=45),
            DAGNodeModel(id="feed_cache", kind="feed_cache", label="Materialized Feed Cache", enabled=True, node_group="cpu_pool", x=300, y=275),
            DAGNodeModel(id="gr_onerec", kind="gr_onerec", label="GR-OneRec SID Plugin", enabled=gr_on, node_group="gpu_pool", x=590, y=10),
            DAGNodeModel(id="ann_search", kind="ann_search", label="Vector Index (FAISS-IVF)", enabled=True, node_group=bp.ann_v2.node_group, x=590, y=195),
        ])
        edges.extend([
            DAGEdgeModel(id="e-cp-llm", source="control_plane", target="small_llm_pool", edge_kind="lc_main"),
            DAGEdgeModel(id="e-cp-feed", source="control_plane", target="feed_cache", edge_kind="feed_hot"),
            DAGEdgeModel(id="e-feed-be", source="feed_cache", target="small_llm_pool", edge_kind="be_refresh"),
            DAGEdgeModel(id="e-llm-ann", source="small_llm_pool", target="ann_search", edge_kind="lc_main"),
            DAGEdgeModel(id="e-feed-ann", source="feed_cache", target="ann_search", edge_kind="feed_fallback"),
        ])
        if gr_on:
            edges.append(DAGEdgeModel(id="e-llm-gr", source="small_llm_pool", target="gr_onerec", edge_kind="lc_main"))
        x_cursor = 870.0
        prev_recall_nodes = ["ann_search"] + (["gr_onerec"] if gr_on else [])
    else:
        nodes.append(
            DAGNodeModel(id="ann_search", kind="ann_search", label="Vector Index (FAISS-IVF)", enabled=True, node_group=bp.ann_v2.node_group, x=300, y=155),
        )
        edges.append(DAGEdgeModel(id="e-cp-ann", source="control_plane", target="ann_search", edge_kind="lc_main"))
        x_cursor = 590.0
        prev_recall_nodes = ["ann_search"]

    upstream = list(prev_recall_nodes)

    if bp.feature_store.enabled:
        nodes.append(
            DAGNodeModel(id="feature_store", kind="feature_store", label="Feature Store (KV Lookup)", enabled=True, node_group=bp.feature_store.node_group, x=x_cursor, y=110)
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
        DAGNodeModel(id="dlrm_ranker", kind="dlrm_ranker", label="Sparse Table Ranker (DLRM)", enabled=True, node_group=bp.dlrm_v2.node_group, x=x_cursor, y=110)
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


# ── Built-in Paper, v2.0 Industrial & v3.0 Pure RecSys Presets (7 Presets) ───
def _build_presets() -> List[Dict[str, Any]]:
    ml1m_qp = QualityProfileModel(enabled=True, mode="builtin_ml1m", metric_name="Hit@10")

    def _infer_fixed_fleet(b: BlueprintConfig) -> BlueprintConfig:
        if b.hardware.num_gpu_nodes is not None:
            return b
        # Compute required GPUs from DAG nodes or legacy fields
        dlrm_r = b.dlrm_v2.dp_replicas if b.dlrm_v2.dp_replicas is not None else b.num_dlrm_replicas
        req_gpus = (
            b.num_llm_replicas
            + dlrm_r * b.dlrm_v2.mp_shards
            + (b.num_gr_replicas if (b.gr_enabled and b.routing_policy != "ann_only") else 0)
            + (b.coarse_ranker.gpu_replicas if (b.coarse_ranker.enabled and b.coarse_ranker.device == "gpu") else 0)
            + (b.second_stage_reranker.gpu_replicas if (b.second_stage_reranker.enabled and b.second_stage_reranker.device == "gpu") else 0)
        )
        gpn = max(1, int(b.hardware.gpus_per_node))
        n_gn = (req_gpus + gpn - 1) // gpn if req_gpus > 0 else 0
        hw_fixed = b.hardware.model_copy(update={"fleet_mode": "fixed_fleet", "num_gpu_nodes": n_gn})
        return b.model_copy(update={"hardware": hw_fixed})

    def _pack(
        pid: str,
        title: str,
        subtitle: str,
        paper_ref: str,
        bp: BlueprintConfig,
        cmp_bp: BlueprintConfig,
        wl: WorkloadConfig,
        use_ml1m_quality: bool = False,
    ) -> Dict[str, Any]:
        bp = _infer_fixed_fleet(bp)
        cmp_bp = _infer_fixed_fleet(cmp_bp)
        if use_ml1m_quality:
            bp = bp.model_copy(update={"quality_profile": ml1m_qp})
            cmp_bp = cmp_bp.model_copy(update={"quality_profile": ml1m_qp})
        if bp.dag_nodes is None or bp.dag_edges is None:
            n1, e1 = build_default_dag_for_blueprint(bp)
            bp = bp.model_copy(update={"dag_nodes": n1, "dag_edges": e1})
        if cmp_bp.dag_nodes is None or cmp_bp.dag_edges is None:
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

    # ═══════════════════════════════════════════════════════════════════════════
    # 5 Curated Progressive Realistic Presets (Small -> Large, Present -> Future)
    # ═══════════════════════════════════════════════════════════════════════════

    # ── T1 · Small (4 GPU · Present · 0-LLM): Classic Single-Node 6-Stage Funnel ─
    t1_hw = ClusterHardwareModel(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=1,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=32,
        gpu_node_host_dram_gb=256.0,
        pcie_agg_bw_gbps=48.0,
        intra_node_interconnect="pcie_gen4",
        gpu_node_nic_gbps=100.0,
        num_cpu_nodes=1,
        cpu_node_cores=64,
        cpu_node_ram_gb=128.0,
        cpu_node_nic_gbps=100.0,
    )
    t1_nodes = [
        DAGNodeModel(id="control_plane", kind="control_plane", label="RecSys Gateway (0-LLM)", enabled=True, node_group="cpu_pool", x=10, y=140),
        DAGNodeModel(
            id="ann_vector", kind="ann_search", label="Vector Index (FAISS-IVF)", enabled=True, node_group="cpu_pool", x=255, y=140,
            timeout_ms=15.0, on_timeout="partial_degrade",
            params={"index_shards": 2, "replica_groups": 2, "cpu_cores_per_shard": 4, "ram_gb_per_replica_group": 16.0, "catalog_million": 1.0},
        ),
        DAGNodeModel(
            id="feature_store", kind="feature_store", label="Feature Store (KV Lookup)", enabled=True, node_group="cpu_pool", x=505, y=140,
            params={"cpu_cores": 12, "ram_gb": 32.0, "bytes_per_item": 1024, "k_candidates": 500},
        ),
        DAGNodeModel(
            id="coarse_ranker", kind="coarse_ranker", label="Coarse Funnel (500→100)", enabled=True, node_group="cpu_pool", x=755, y=140,
            params={"device": "cpu", "cpu_cores": 12, "ram_gb": 12.0, "k_in": 500, "k_out": 100, "emb_dim": 64},
        ),
        DAGNodeModel(
            id="dlrm_dcnv2", kind="dlrm_ranker", label="Sparse Table Ranker (DLRM)", enabled=True, node_group="gpu_pool", x=1005, y=140,
            params={
                "dp_replicas": 3, "mp_shards": 1, "emb_table_gb": 24.0, "emb_dim": 64,
                "num_sparse_fields": 64, "mlp_size": "med", "interaction_arch": "dcn_v2",
                "k_candidates": 100, "emb_placement": "gpu_hbm", "max_batch_size": 32, "cpu_cores_per_replica": 4,
            },
        ),
        DAGNodeModel(
            id="second_stage_reranker", kind="second_stage_reranker", label="2nd-Stage Reranker (Top-30)", enabled=True, node_group="gpu_pool", x=1260, y=140,
            params={"device": "gpu", "gpu_replicas": 1, "cpu_cores": 4, "ram_gb": 8.0, "k_in": 30, "mlp_size": "med"},
        ),
        DAGNodeModel(
            id="biz_rules", kind="custom_stage", label="Diversity & Biz Rules", enabled=True, node_group="cpu_pool", x=1515, y=140,
            params={"label": "Diversity & Biz Rules", "p50_ms": 2.2, "p99_ms": 5.5, "cpu_cores": 4, "ram_gb": 4.0},
        ),
    ]
    t1_edges = [
        DAGEdgeModel(id="e-cp-ann", source="control_plane", target="ann_vector", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann-fs", source="ann_vector", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fs-cr", source="feature_store", target="coarse_ranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-dlrm", source="coarse_ranker", target="dlrm_dcnv2", edge_kind="lc_main"),
        DAGEdgeModel(id="e-dlrm-rr", source="dlrm_dcnv2", target="second_stage_reranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-rr-biz", source="second_stage_reranker", target="biz_rules", edge_kind="lc_main"),
    ]
    t1_base_nodes = [
        n.model_copy(
            update={
                "params": {**n.params, "emb_table_gb": 64.0, "emb_dim": 128, "num_sparse_fields": 128, "emb_placement": "host_dram", "k_candidates": 500}
                if n.id == "dlrm_dcnv2"
                else dict(n.params),
            }
        )
        for n in t1_nodes
        if n.id != "coarse_ranker"
    ]
    t1_base_edges = [
        DAGEdgeModel(id="e-cp-ann", source="control_plane", target="ann_vector", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann-fs", source="ann_vector", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fs-dlrm", source="feature_store", target="dlrm_dcnv2", edge_kind="lc_main"),
        DAGEdgeModel(id="e-dlrm-rr", source="dlrm_dcnv2", target="second_stage_reranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-rr-biz", source="second_stage_reranker", target="biz_rules", edge_kind="lc_main"),
    ]

    # ── T2 · Medium (12 GPU · Present · 0-LLM): Mainstream Multi-Task 7-Stage Funnel
    t2_hw = ClusterHardwareModel(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=3,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=64,
        gpu_node_host_dram_gb=768.0,
        pcie_agg_bw_gbps=64.0,
        intra_node_interconnect="pcie_gen4",
        gpu_node_nic_gbps=100.0,
        num_cpu_nodes=3,
        cpu_node_cores=64,
        cpu_node_ram_gb=256.0,
        cpu_node_nic_gbps=100.0,
    )
    t2_nodes = [
        DAGNodeModel(id="control_plane", kind="control_plane", label="RecSys Gateway (0-LLM)", enabled=True, node_group="cpu_pool", x=10, y=185),
        DAGNodeModel(
            id="ann_vector", kind="ann_search", label="Vector Index (FAISS-IVF)", enabled=True, node_group="cpu_pool", x=255, y=20,
            timeout_ms=15.0, on_timeout="partial_degrade",
            params={"index_shards": 4, "replica_groups": 2, "cpu_cores_per_shard": 6, "ram_gb_per_replica_group": 16.0, "catalog_million": 2.0},
        ),
        DAGNodeModel(
            id="ann_item_cf", kind="ann_search", label="Item-CF Vector Index", enabled=True, node_group="cpu_pool", x=255, y=185,
            timeout_ms=15.0, on_timeout="partial_degrade",
            params={"index_shards": 2, "replica_groups": 2, "cpu_cores_per_shard": 6, "ram_gb_per_replica_group": 12.0, "catalog_million": 1.0},
        ),
        DAGNodeModel(
            id="hot_rule_recall", kind="custom_stage", label="Hot & Rule Recall", enabled=True, node_group="cpu_pool", x=255, y=350,
            params={"label": "Hot & Rule Recall", "p50_ms": 1.8, "p99_ms": 4.5, "cpu_cores": 8, "ram_gb": 8.0},
        ),
        DAGNodeModel(
            id="feature_store", kind="feature_store", label="Feature Store (KV Lookup)", enabled=True, node_group="cpu_pool", x=510, y=185,
            params={"cpu_cores": 16, "ram_gb": 64.0, "bytes_per_item": 1024, "k_candidates": 1000},
        ),
        DAGNodeModel(
            id="coarse_ranker", kind="coarse_ranker", label="Coarse Funnel (1000→300)", enabled=True, node_group="gpu_pool", x=760, y=185,
            params={"device": "gpu", "gpu_replicas": 2, "cpu_cores": 8, "ram_gb": 16.0, "k_in": 1000, "k_out": 300, "emb_dim": 64},
        ),
        DAGNodeModel(
            id="dlrm_ctr", kind="dlrm_ranker", label="Sparse Table Ranker (CTR)", enabled=True, node_group="gpu_pool", x=1015, y=80,
            params={
                "dp_replicas": 2, "mp_shards": 2, "emb_table_gb": 48.0, "emb_dim": 64,
                "num_sparse_fields": 64, "mlp_size": "med", "interaction_arch": "dcn_v2",
                "k_candidates": 300, "emb_placement": "gpu_hbm", "max_batch_size": 32, "cpu_cores_per_replica": 4,
            },
        ),
        DAGNodeModel(
            id="dlrm_cvr", kind="dlrm_ranker", label="Sparse Table Ranker (CVR)", enabled=True, node_group="gpu_pool", x=1015, y=290,
            params={
                "dp_replicas": 2, "mp_shards": 1, "emb_table_gb": 256.0, "emb_dim": 128,
                "num_sparse_fields": 128, "mlp_size": "large", "interaction_arch": "din_attention",
                "k_candidates": 300, "emb_placement": "host_dram", "hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90,
                "max_batch_size": 32, "cpu_cores_per_replica": 8,
            },
        ),
        DAGNodeModel(
            id="dlrm_fusion", kind="dlrm_ranker", label="Multi-Task Fusion (Wukong)", enabled=True, node_group="gpu_pool", x=1275, y=185,
            params={
                "dp_replicas": 2, "mp_shards": 1, "emb_table_gb": 16.0, "emb_dim": 64,
                "num_sparse_fields": 26, "mlp_size": "med", "interaction_arch": "wukong",
                "k_candidates": 100, "emb_placement": "gpu_hbm", "max_batch_size": 32, "cpu_cores_per_replica": 4,
            },
        ),
        DAGNodeModel(
            id="second_stage_reranker", kind="second_stage_reranker", label="2nd-Stage Reranker (Top-50)", enabled=True, node_group="gpu_pool", x=1530, y=185,
            params={"device": "gpu", "gpu_replicas": 2, "cpu_cores": 8, "ram_gb": 8.0, "k_in": 50, "mlp_size": "large"},
        ),
        DAGNodeModel(
            id="biz_guardrail", kind="custom_stage", label="Ad Mix & Diversity Guardrail", enabled=True, node_group="cpu_pool", x=1785, y=185,
            params={"label": "Ad Mix & Diversity Guardrail", "p50_ms": 2.5, "p99_ms": 6.0, "cpu_cores": 8, "ram_gb": 8.0},
        ),
    ]
    t2_edges = [
        DAGEdgeModel(id="e-cp-ann1", source="control_plane", target="ann_vector", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cp-ann2", source="control_plane", target="ann_item_cf", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cp-hot", source="control_plane", target="hot_rule_recall", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann1-fs", source="ann_vector", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann2-fs", source="ann_item_cf", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-hot-fs", source="hot_rule_recall", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fs-cr", source="feature_store", target="coarse_ranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-ctr", source="coarse_ranker", target="dlrm_ctr", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-cvr", source="coarse_ranker", target="dlrm_cvr", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ctr-fus", source="dlrm_ctr", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cvr-fus", source="dlrm_cvr", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fus-rr", source="dlrm_fusion", target="second_stage_reranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-rr-biz", source="second_stage_reranker", target="biz_guardrail", edge_kind="lc_main"),
    ]
    t2_base_nodes = [
        n.model_copy(
            update={
                "timeout_ms": None,
                "params": {**n.params, "hbm_cache_gb": 0.0, "hbm_cache_hit_rate": 0.0}
                if n.id == "dlrm_cvr"
                else dict(n.params),
            }
        )
        for n in t2_nodes
    ]

    # ── T3 · Large (16 GPU · Present→Next · 0-LLM): GR Recall + 10/40/50% Split → Fusion
    t3_hw = ClusterHardwareModel(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=4,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=64,
        gpu_node_host_dram_gb=768.0,
        pcie_agg_bw_gbps=48.0,
        intra_node_interconnect="pcie_gen4",
        gpu_node_nic_gbps=100.0,
        num_cpu_nodes=3,
        cpu_node_cores=64,
        cpu_node_ram_gb=256.0,
        cpu_node_nic_gbps=100.0,
    )
    t3_nodes = [
        DAGNodeModel(id="control_plane", kind="control_plane", label="RecSys Gateway (0-LLM)", enabled=True, node_group="cpu_pool", x=10, y=185),
        DAGNodeModel(
            id="ann_vector", kind="ann_search", label="Vector Index (FAISS-IVF)", enabled=True, node_group="cpu_pool", x=240, y=20,
            timeout_ms=25.0, on_timeout="partial_degrade",
            params={"index_shards": 4, "replica_groups": 2, "cpu_cores_per_shard": 6, "ram_gb_per_replica_group": 16.0, "catalog_million": 2.0, "traffic_fraction": 1.0, "branch_mode": "parallel_fanout"},
        ),
        DAGNodeModel(
            id="ann_item_cf", kind="ann_search", label="Item-CF Vector Index", enabled=True, node_group="cpu_pool", x=240, y=185,
            timeout_ms=20.0, on_timeout="partial_degrade",
            params={"index_shards": 2, "replica_groups": 2, "cpu_cores_per_shard": 6, "ram_gb_per_replica_group": 12.0, "catalog_million": 1.0, "traffic_fraction": 1.0, "branch_mode": "parallel_fanout"},
        ),
        DAGNodeModel(
            id="gr_recall", kind="gr_onerec", label="GR-OneRec Recall (10% · OneRec-MoE)", enabled=True, node_group="gpu_pool", x=240, y=350,
            timeout_ms=140.0, on_timeout="partial_degrade",
            params={
                "num_replicas": 2, "beam_width": 8, "gr_arch": "onerec_enc_dec",
                "model_params_b": 0.5, "sid_depth": 4, "user_history_len": 256,
                "trie_mode": "cpp_trie", "max_batch_size": 4,
                "traffic_fraction": 0.10, "branch_mode": "parallel_fanout",
            },
        ),
        DAGNodeModel(
            id="feature_store", kind="feature_store", label="Feature Store (KV Lookup)", enabled=True, node_group="cpu_pool", x=485, y=185,
            params={"cpu_cores": 16, "ram_gb": 64.0, "bytes_per_item": 1024, "k_candidates": 1000},
        ),
        DAGNodeModel(
            id="coarse_ranker", kind="coarse_ranker", label="Coarse Funnel (1000→200)", enabled=True, node_group="cpu_pool", x=720, y=185,
            params={"device": "cpu", "cpu_cores": 16, "ram_gb": 16.0, "k_in": 1000, "k_out": 200, "emb_dim": 64},
        ),
        DAGNodeModel(
            id="gr_ranker", kind="gr_onerec", label="GR-HSTU Scorer (10% Split)", enabled=True, node_group="gpu_pool", x=960, y=20,
            params={
                "num_replicas": 2, "beam_width": 8, "gr_arch": "hstu_sequential",
                "model_params_b": 0.3, "sid_depth": 3, "user_history_len": 256,
                "trie_mode": "none", "max_batch_size": 4,
                "traffic_fraction": 0.10, "branch_mode": "exclusive_split",
            },
        ),
        DAGNodeModel(
            id="dlrm_dcnv2", kind="dlrm_ranker", label="DLRM-DCNv2 (40% Split · HBM)", enabled=True, node_group="gpu_pool", x=960, y=185,
            params={
                "dp_replicas": 2, "mp_shards": 2, "emb_table_gb": 48.0, "emb_dim": 64,
                "num_sparse_fields": 64, "mlp_size": "med", "interaction_arch": "dcn_v2",
                "k_candidates": 200, "emb_placement": "gpu_hbm", "max_batch_size": 32,
                "traffic_fraction": 0.40, "branch_mode": "exclusive_split",
            },
        ),
        DAGNodeModel(
            id="dlrm_din", kind="dlrm_ranker", label="DLRM-DIN (50% Split · Hybrid 256G)", enabled=True, node_group="gpu_pool", x=960, y=350,
            params={
                "dp_replicas": 2, "mp_shards": 1, "emb_table_gb": 256.0, "emb_dim": 64,
                "num_sparse_fields": 128, "mlp_size": "large", "interaction_arch": "din_attention",
                "k_candidates": 200, "emb_placement": "host_dram", "hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90,
                "max_batch_size": 32, "traffic_fraction": 0.50, "branch_mode": "exclusive_split",
            },
        ),
        DAGNodeModel(
            id="dlrm_fusion", kind="dlrm_ranker", label="DLRM Final Fusion (Merged 100%)", enabled=True, node_group="gpu_pool", x=1220, y=185,
            params={
                "dp_replicas": 2, "mp_shards": 1, "emb_table_gb": 16.0, "emb_dim": 64,
                "num_sparse_fields": 26, "mlp_size": "med", "interaction_arch": "wukong",
                "k_candidates": 100, "emb_placement": "gpu_hbm", "max_batch_size": 32,
                "traffic_fraction": 1.0, "branch_mode": "parallel_fanout",
            },
        ),
        DAGNodeModel(
            id="second_stage_reranker", kind="second_stage_reranker", label="2nd-Stage Reranker (Top-50)", enabled=True, node_group="gpu_pool", x=1470, y=185,
            params={"device": "gpu", "gpu_replicas": 2, "k_in": 50, "mlp_size": "large"},
        ),
        DAGNodeModel(
            id="biz_guardrail", kind="custom_stage", label="Ad Mix & Safety Guardrail", enabled=True, node_group="cpu_pool", x=1720, y=185,
            params={"label": "Ad Mix & Safety Guardrail", "p50_ms": 2.5, "p99_ms": 6.5, "cpu_cores": 8, "ram_gb": 8.0},
        ),
    ]
    t3_edges = [
        DAGEdgeModel(id="e-cp-ann1", source="control_plane", target="ann_vector", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cp-ann2", source="control_plane", target="ann_item_cf", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cp-grr", source="control_plane", target="gr_recall", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann1-fs", source="ann_vector", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann2-fs", source="ann_item_cf", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-grr-fs", source="gr_recall", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fs-cr", source="feature_store", target="coarse_ranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-grk", source="coarse_ranker", target="gr_ranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-dcn", source="coarse_ranker", target="dlrm_dcnv2", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-din", source="coarse_ranker", target="dlrm_din", edge_kind="lc_main"),
        DAGEdgeModel(id="e-grk-fus", source="gr_ranker", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-dcn-fus", source="dlrm_dcnv2", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-din-fus", source="dlrm_din", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fus-rr", source="dlrm_fusion", target="second_stage_reranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-rr-biz", source="second_stage_reranker", target="biz_guardrail", edge_kind="lc_main"),
    ]
    t3_base_nodes = [
        n.model_copy(
            update={
                "timeout_ms": None,
                "params": (
                    {**n.params, "gr_arch": "tiger_decoder_only", "beam_width": 16, "trie_mode": "python_trie", "max_batch_size": 1, "traffic_fraction": 0.30}
                    if n.id in ("gr_recall", "gr_ranker")
                    else ({**n.params, "traffic_fraction": 0.35} if n.id in ("dlrm_dcnv2", "dlrm_din") else dict(n.params))
                ),
            }
        )
        for n in t3_nodes
    ]

    # ── T4 · XLarge (20 GPU · Future Hetero · 0-LLM): A100+4090+V100S High-GR Cluster
    t4_hw = ClusterHardwareModel(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=5,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_groups=[
            GPUNodeGroupModel(
                group_id="a100_pool", gpu_type="A100-80GB", num_nodes=1, gpus_per_node=4,
                gpu_hbm_gb=80.0, cpu_cores_per_node=64, host_dram_gb_per_node=512.0,
                pcie_agg_bw_gbps=64.0, intra_node_interconnect="nvlink", nic_gbps=100.0,
            ),
            GPUNodeGroupModel(
                group_id="rtx4090_pool", gpu_type="RTX4090-24GB", num_nodes=2, gpus_per_node=4,
                gpu_hbm_gb=24.0, cpu_cores_per_node=64, host_dram_gb_per_node=512.0,
                pcie_agg_bw_gbps=48.0, intra_node_interconnect="pcie_gen4", nic_gbps=100.0,
            ),
            GPUNodeGroupModel(
                group_id="v100s_pool", gpu_type="V100S-32GB", num_nodes=2, gpus_per_node=4,
                gpu_hbm_gb=32.0, cpu_cores_per_node=48, host_dram_gb_per_node=768.0,
                pcie_agg_bw_gbps=36.0, intra_node_interconnect="pcie_gen3", nic_gbps=100.0,
            ),
        ],
        num_cpu_nodes=4,
        cpu_node_cores=64,
        cpu_node_ram_gb=256.0,
        cpu_node_nic_gbps=100.0,
    )
    t4_homo_hw = ClusterHardwareModel(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=5,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=64,
        gpu_node_host_dram_gb=768.0,
        pcie_agg_bw_gbps=48.0,
        intra_node_interconnect="pcie_gen4",
        gpu_node_nic_gbps=100.0,
        num_cpu_nodes=4,
        cpu_node_cores=64,
        cpu_node_ram_gb=256.0,
        cpu_node_nic_gbps=100.0,
    )
    t4_nodes = [
        DAGNodeModel(id="control_plane", kind="control_plane", label="RecSys Gateway (0-LLM)", enabled=True, node_group="cpu_pool", x=10, y=185),
        DAGNodeModel(
            id="ann_vector", kind="ann_search", label="Vector Index (FAISS-IVF)", enabled=True, node_group="cpu_pool", x=245, y=75,
            timeout_ms=25.0, on_timeout="partial_degrade",
            params={"index_shards": 4, "replica_groups": 3, "cpu_cores_per_shard": 6, "ram_gb_per_replica_group": 16.0, "catalog_million": 4.0, "traffic_fraction": 1.0, "branch_mode": "parallel_fanout"},
        ),
        DAGNodeModel(
            id="gr_recall", kind="gr_onerec", label="OneRec-1.0B Recall (22% · 4×A100)", enabled=True, node_group="gpu_pool", x=245, y=295,
            timeout_ms=160.0, on_timeout="partial_degrade",
            params={
                "num_replicas": 4, "gpu_type": "A100-80GB", "beam_width": 8, "gr_arch": "onerec_enc_dec",
                "model_params_b": 1.0, "sid_depth": 4, "user_history_len": 512,
                "trie_mode": "cpp_trie", "max_batch_size": 8,
                "traffic_fraction": 0.22, "branch_mode": "parallel_fanout",
            },
        ),
        DAGNodeModel(
            id="feature_store", kind="feature_store", label="Feature Store (KV Lookup)", enabled=True, node_group="cpu_pool", x=495, y=185,
            params={"cpu_cores": 24, "ram_gb": 96.0, "bytes_per_item": 1024, "k_candidates": 2000},
        ),
        DAGNodeModel(
            id="coarse_ranker", kind="coarse_ranker", label="GPU Coarse Funnel (2000→300)", enabled=True, node_group="gpu_pool", x=740, y=185,
            params={"device": "gpu", "gpu_replicas": 2, "gpu_type": "RTX4090-24GB", "cpu_cores": 8, "ram_gb": 16.0, "k_in": 2000, "k_out": 300, "emb_dim": 64},
        ),
        DAGNodeModel(
            id="gr_ranker", kind="gr_onerec", label="GR-HSTU Scorer (25% · 4×4090)", enabled=True, node_group="gpu_pool", x=995, y=20,
            params={
                "num_replicas": 4, "gpu_type": "RTX4090-24GB", "beam_width": 8, "gr_arch": "hstu_sequential",
                "model_params_b": 0.5, "sid_depth": 3, "user_history_len": 512,
                "trie_mode": "none", "max_batch_size": 4,
                "traffic_fraction": 0.25, "branch_mode": "exclusive_split",
            },
        ),
        DAGNodeModel(
            id="dlrm_dcnv2", kind="dlrm_ranker", label="DLRM-DCNv2 (35% · 2×4090+2×V100S)", enabled=True, node_group="gpu_pool", x=995, y=185,
            params={
                "dp_replicas": 4, "mp_shards": 1, "gpu_mix": {"RTX4090-24GB": 2, "V100S-32GB": 2},
                "emb_table_gb": 16.0, "emb_dim": 64, "num_sparse_fields": 64, "mlp_size": "med",
                "interaction_arch": "dcn_v2", "k_candidates": 300, "emb_placement": "gpu_hbm",
                "max_batch_size": 32, "traffic_fraction": 0.35, "branch_mode": "exclusive_split",
            },
        ),
        DAGNodeModel(
            id="dlrm_din", kind="dlrm_ranker", label="DLRM-DIN (40% · 2×V100S 256G)", enabled=True, node_group="gpu_pool", x=995, y=350,
            params={
                "dp_replicas": 2, "mp_shards": 1, "gpu_type": "V100S-32GB", "emb_table_gb": 256.0,
                "emb_dim": 64, "num_sparse_fields": 128, "mlp_size": "large", "interaction_arch": "din_attention",
                "k_candidates": 300, "emb_placement": "host_dram", "hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90,
                "max_batch_size": 32, "traffic_fraction": 0.40, "branch_mode": "exclusive_split",
            },
        ),
        DAGNodeModel(
            id="dlrm_fusion", kind="dlrm_ranker", label="DLRM-Wukong Fusion (2×V100S)", enabled=True, node_group="gpu_pool", x=1260, y=185,
            params={
                "dp_replicas": 2, "mp_shards": 1, "gpu_type": "V100S-32GB", "emb_table_gb": 16.0,
                "emb_dim": 64, "num_sparse_fields": 26, "mlp_size": "med", "interaction_arch": "wukong",
                "k_candidates": 100, "emb_placement": "gpu_hbm", "max_batch_size": 32,
            },
        ),
        DAGNodeModel(
            id="second_stage_reranker", kind="second_stage_reranker", label="2nd-Stage Reranker (2×V100S)", enabled=True, node_group="gpu_pool", x=1515, y=185,
            params={"device": "gpu", "gpu_replicas": 2, "gpu_type": "V100S-32GB", "k_in": 50, "mlp_size": "large"},
        ),
        DAGNodeModel(
            id="biz_guardrail", kind="custom_stage", label="Ad Mix & Safety Guardrail", enabled=True, node_group="cpu_pool", x=1770, y=185,
            params={"label": "Ad Mix & Safety Guardrail", "p50_ms": 2.5, "p99_ms": 6.0, "cpu_cores": 8, "ram_gb": 8.0},
        ),
    ]
    t4_edges = [
        DAGEdgeModel(id="e-cp-ann", source="control_plane", target="ann_vector", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cp-grr", source="control_plane", target="gr_recall", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann-fs", source="ann_vector", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-grr-fs", source="gr_recall", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fs-cr", source="feature_store", target="coarse_ranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-grk", source="coarse_ranker", target="gr_ranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-dcn", source="coarse_ranker", target="dlrm_dcnv2", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-din", source="coarse_ranker", target="dlrm_din", edge_kind="lc_main"),
        DAGEdgeModel(id="e-grk-fus", source="gr_ranker", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-dcn-fus", source="dlrm_dcnv2", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-din-fus", source="dlrm_din", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fus-rr", source="dlrm_fusion", target="second_stage_reranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-rr-biz", source="second_stage_reranker", target="biz_guardrail", edge_kind="lc_main"),
    ]
    t4_homo_nodes = [
        n.model_copy(
            update={
                "params": {
                    k: ("V100S-32GB" if k == "gpu_type" else v)
                    for k, v in n.params.items()
                    if k != "gpu_mix"
                }
            }
        )
        for n in t4_nodes
    ]

    # ── T5 · Future (24 GPU · Agentic Dual-Mode): Full-Stack Conversational + Feed
    t5_hw = ClusterHardwareModel(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=6,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_groups=[
            GPUNodeGroupModel(
                group_id="a100_pool", gpu_type="A100-80GB", num_nodes=1, gpus_per_node=4,
                gpu_hbm_gb=80.0, cpu_cores_per_node=64, host_dram_gb_per_node=512.0,
                pcie_agg_bw_gbps=128.0, intra_node_interconnect="nvlink", nic_gbps=100.0,
            ),
            GPUNodeGroupModel(
                group_id="rtx4090_pool", gpu_type="RTX4090-24GB", num_nodes=2, gpus_per_node=4,
                gpu_hbm_gb=24.0, cpu_cores_per_node=64, host_dram_gb_per_node=512.0,
                pcie_agg_bw_gbps=128.0, intra_node_interconnect="pcie_gen4", nic_gbps=100.0,
            ),
            GPUNodeGroupModel(
                group_id="v100s_pool", gpu_type="V100S-32GB", num_nodes=3, gpus_per_node=4,
                gpu_hbm_gb=32.0, cpu_cores_per_node=48, host_dram_gb_per_node=768.0,
                pcie_agg_bw_gbps=64.0, intra_node_interconnect="pcie_gen4", nic_gbps=100.0,
            ),
        ],
        num_cpu_nodes=4,
        cpu_node_cores=64,
        cpu_node_ram_gb=256.0,
        cpu_node_nic_gbps=100.0,
    )
    t5_homo_hw = ClusterHardwareModel(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=6,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=64,
        gpu_node_host_dram_gb=768.0,
        pcie_agg_bw_gbps=48.0,
        intra_node_interconnect="pcie_gen4",
        gpu_node_nic_gbps=100.0,
        num_cpu_nodes=4,
        cpu_node_cores=64,
        cpu_node_ram_gb=256.0,
        cpu_node_nic_gbps=100.0,
    )
    t5_nodes = [
        DAGNodeModel(id="control_plane", kind="control_plane", label="Dual-Mode Gateway", enabled=True, node_group="cpu_pool", x=10, y=185),
        DAGNodeModel(
            id="small_llm_pool", kind="small_llm_pool", label="Small-LLM (4×A100 + 4×4090)", enabled=True, node_group="gpu_pool", x=255, y=60,
            params={
                "llm_model": "Qwen2.5-3B-Instruct", "num_replicas": 8,
                "gpu_mix": {"A100-80GB": 4, "RTX4090-24GB": 4},
                "kv_policy": "dram_offload", "dram_offload_gb": 64.0, "max_num_seqs": 32, "early_exit_turn_cap": 2,
            },
        ),
        DAGNodeModel(id="feed_cache", kind="feed_cache", label="Materialized Feed Cache (82%)", enabled=True, node_group="cpu_pool", x=255, y=310),
        DAGNodeModel(
            id="gr_onerec", kind="gr_onerec", label="GR-OneRec (4×4090 · 40%)", enabled=True, node_group="gpu_pool", x=520, y=60,
            params={
                "num_replicas": 4, "gpu_type": "RTX4090-24GB", "beam_width": 8,
                "gr_arch": "onerec_enc_dec", "model_params_b": 0.5, "sid_depth": 4,
                "trie_mode": "cpp_trie", "max_batch_size": 4, "traffic_fraction": 0.40,
            },
        ),
        DAGNodeModel(
            id="ann_search", kind="ann_search", label="Vector Index (FAISS-IVF · 2M)", enabled=True, node_group="cpu_pool", x=520, y=260,
            params={"index_shards": 2, "replica_groups": 4, "cpu_cores_per_shard": 6, "ram_gb_per_replica_group": 16.0, "catalog_million": 2.0},
        ),
        DAGNodeModel(
            id="feature_store", kind="feature_store", label="Feature Store (KV Lookup)", enabled=True, node_group="cpu_pool", x=775, y=185,
            params={"cpu_cores": 16, "ram_gb": 64.0, "bytes_per_item": 1024, "k_candidates": 1000},
        ),
        DAGNodeModel(
            id="coarse_ranker", kind="coarse_ranker", label="Coarse Funnel (1000→200)", enabled=True, node_group="cpu_pool", x=1025, y=185,
            params={"device": "cpu", "cpu_cores": 16, "ram_gb": 16.0, "k_in": 1000, "k_out": 200, "emb_dim": 64},
        ),
        DAGNodeModel(
            id="dlrm_ctr", kind="dlrm_ranker", label="Sparse Ranker (CTR · 4×V100S)", enabled=True, node_group="gpu_pool", x=1280, y=75,
            params={
                "dp_replicas": 2, "mp_shards": 2, "gpu_type": "V100S-32GB", "emb_table_gb": 48.0,
                "emb_dim": 64, "num_sparse_fields": 64, "mlp_size": "med", "interaction_arch": "dcn_v2",
                "k_candidates": 200, "emb_placement": "gpu_hbm", "max_batch_size": 32,
            },
        ),
        DAGNodeModel(
            id="dlrm_cvr", kind="dlrm_ranker", label="Sparse Ranker (CVR · 256G Hybrid)", enabled=True, node_group="gpu_pool", x=1280, y=295,
            params={
                "dp_replicas": 2, "mp_shards": 1, "gpu_type": "V100S-32GB", "emb_table_gb": 256.0,
                "emb_dim": 64, "num_sparse_fields": 128, "mlp_size": "large", "interaction_arch": "din_attention",
                "k_candidates": 200, "emb_placement": "host_dram", "hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90,
                "max_batch_size": 32,
            },
        ),
        DAGNodeModel(
            id="dlrm_fusion", kind="dlrm_ranker", label="DLRM Fusion (4×V100S · Wukong)", enabled=True, node_group="gpu_pool", x=1545, y=185,
            params={
                "dp_replicas": 4, "mp_shards": 1, "gpu_type": "V100S-32GB", "emb_table_gb": 16.0,
                "emb_dim": 64, "num_sparse_fields": 26, "mlp_size": "med", "interaction_arch": "wukong",
                "k_candidates": 100, "emb_placement": "gpu_hbm", "max_batch_size": 32,
            },
        ),
        DAGNodeModel(
            id="second_stage_reranker", kind="second_stage_reranker", label="2nd-Stage Reranker (2×V100S)", enabled=True, node_group="gpu_pool", x=1800, y=185,
            params={"device": "gpu", "gpu_replicas": 2, "gpu_type": "V100S-32GB", "k_in": 50, "mlp_size": "large"},
        ),
        DAGNodeModel(
            id="safety_guardrail", kind="custom_stage", label="LLM & Ad Safety Guardrail", enabled=True, node_group="cpu_pool", x=2055, y=185,
            params={"label": "LLM & Ad Safety Guardrail", "p50_ms": 3.5, "p99_ms": 9.0, "cpu_cores": 8, "ram_gb": 8.0},
        ),
    ]
    t5_edges = [
        DAGEdgeModel(id="e-cp-llm", source="control_plane", target="small_llm_pool", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cp-feed", source="control_plane", target="feed_cache", edge_kind="feed_hot"),
        DAGEdgeModel(id="e-feed-be", source="feed_cache", target="small_llm_pool", edge_kind="be_refresh"),
        DAGEdgeModel(id="e-llm-gr", source="small_llm_pool", target="gr_onerec", edge_kind="lc_main"),
        DAGEdgeModel(id="e-llm-ann", source="small_llm_pool", target="ann_search", edge_kind="lc_main"),
        DAGEdgeModel(id="e-feed-ann", source="feed_cache", target="ann_search", edge_kind="feed_fallback"),
        DAGEdgeModel(id="e-gr-fs", source="gr_onerec", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ann-fs", source="ann_search", target="feature_store", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fs-cr", source="feature_store", target="coarse_ranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-ctr", source="coarse_ranker", target="dlrm_ctr", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cr-cvr", source="coarse_ranker", target="dlrm_cvr", edge_kind="lc_main"),
        DAGEdgeModel(id="e-ctr-fus", source="dlrm_ctr", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-cvr-fus", source="dlrm_cvr", target="dlrm_fusion", edge_kind="lc_main"),
        DAGEdgeModel(id="e-fus-rr", source="dlrm_fusion", target="second_stage_reranker", edge_kind="lc_main"),
        DAGEdgeModel(id="e-rr-safe", source="second_stage_reranker", target="safety_guardrail", edge_kind="lc_main"),
    ]
    t5_base_nodes = [
        n.model_copy(
            update={
                "params": (
                    {**{k: v for k, v in n.params.items() if k != "gpu_mix"}, "gpu_type": "V100S-32GB", "kv_policy": "lru_recompute", "early_exit_turn_cap": None}
                    if n.id == "small_llm_pool"
                    else (
                        {**n.params, "gpu_type": "V100S-32GB", "hbm_cache_gb": 0.0, "hbm_cache_hit_rate": 0.0}
                        if n.id == "dlrm_cvr"
                        else {k: ("V100S-32GB" if k == "gpu_type" else v) for k, v in n.params.items() if k != "gpu_mix"}
                    )
                )
            }
        )
        for n in t5_nodes
    ]

    return [
        # ── 1. Small (4 GPU · Present · 0-LLM) ─────────────────────────────────
        _pack(
            "preset_t1_small_recsys",
            "1 · Single-Node Data/Rec Pipeline (4 GPU · 0-LLM)",
            "1×4 V100S + 1 CPU · Vector Index → Feature Store → Coarse → DLRM-DCNv2 → Rerank → Rules (6 stages, 200 QPS)",
            "4 GPU · 0-LLM",
            BlueprintConfig(
                name="T1 Small (4 GPU): Classic 6-Stage RecSys Funnel",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=0,
                num_dlrm_replicas=3,
                num_ann_replicas=2,
                gr_enabled=False,
                routing_policy="ann_only",
                orchestrator_protocol="grpc",
                orch_cpu_cores=12,
                hardware=t1_hw,
                dag_nodes=t1_nodes,
                dag_edges=t1_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            BlueprintConfig(
                name="Baseline: No Coarse Funnel + 48G Host-DRAM DLRM (No Cache)",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=0,
                num_dlrm_replicas=3,
                num_ann_replicas=2,
                gr_enabled=False,
                routing_policy="ann_only",
                orchestrator_protocol="grpc",
                orch_cpu_cores=12,
                hardware=t1_hw,
                dag_nodes=t1_base_nodes,
                dag_edges=t1_base_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            WorkloadConfig(lc_qps=0.0, feed_qps=200.0, burst_multiplier=1.0, drift_churn_rate_per_min=10.0, sla_lc_e2e_p99_ms=50.0, sla_lc_ttft_p99_ms=50.0, sla_feed_e2e_p99_ms=50.0, duration_seconds=15.0, warmup_seconds=3.0),
        ),
        # ── 2. Medium (12 GPU · Present · 0-LLM) ───────────────────────────────
        _pack(
            "preset_t2_medium_multitask_funnel",
            "2 · Pure Data/Rec Pipeline (12 GPU · 0-LLM Multi-Table)",
            "3×4 V100S + 3 CPU · 3-Way Recall → Feature Store → GPU Coarse → CTR||CVR (256G Hybrid Cache) → Fusion → Rerank (380 QPS)",
            "12 GPU · 0-LLM",
            BlueprintConfig(
                name="T2 Medium (12 GPU): Industrial Multi-Task 7-Stage Funnel",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=0,
                num_dlrm_replicas=8,
                num_ann_replicas=4,
                gr_enabled=False,
                routing_policy="ann_only",
                orchestrator_protocol="grpc",
                orch_cpu_cores=16,
                hardware=t2_hw,
                dag_nodes=t2_nodes,
                dag_edges=t2_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            BlueprintConfig(
                name="Baseline: Same 12-GPU Funnel (No Hybrid HBM Cache, No Soft Timeout)",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=0,
                num_dlrm_replicas=8,
                num_ann_replicas=4,
                gr_enabled=False,
                routing_policy="ann_only",
                orchestrator_protocol="grpc",
                orch_cpu_cores=16,
                hardware=t2_hw,
                dag_nodes=t2_base_nodes,
                dag_edges=t2_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            WorkloadConfig(lc_qps=0.0, feed_qps=380.0, burst_multiplier=1.0, drift_churn_rate_per_min=12.0, sla_lc_e2e_p99_ms=60.0, sla_lc_ttft_p99_ms=60.0, sla_feed_e2e_p99_ms=60.0, duration_seconds=15.0, warmup_seconds=3.0),
        ),
        # ── 3. Large (16 GPU · Present→Next · 0-LLM) ───────────────────────────
        _pack(
            "preset_t3_industrial_gr_dlrm_split",
            "3 · Generative Split-Merge Pipeline (16 GPU · GR + DLRM)",
            "4×4 V100S + 3 CPU · Multi-Recall w/ 10% OneRec-MoE → Coarse → Split [GR 10% / DCNv2 40% / DIN 50%] → Fusion → Rerank (200 QPS)",
            "16 GPU · GR Split",
            BlueprintConfig(
                name="T3 Large (16 GPU): GR-Recall (10%) + 10/40/50% Split → DLRM Fusion",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=4,
                num_dlrm_replicas=6,
                num_ann_replicas=4,
                gr_enabled=True,
                routing_policy="adaptive",
                orchestrator_protocol="grpc",
                orch_cpu_cores=16,
                hardware=t3_hw,
                dag_nodes=t3_nodes,
                dag_edges=t3_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            BlueprintConfig(
                name="Baseline: Unbatched TIGER-0.5B @ 30% Traffic (GR Saturation)",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=4,
                num_dlrm_replicas=6,
                num_ann_replicas=4,
                gr_enabled=True,
                routing_policy="adaptive",
                orchestrator_protocol="grpc",
                orch_cpu_cores=16,
                hardware=t3_hw,
                dag_nodes=t3_base_nodes,
                dag_edges=t3_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            WorkloadConfig(lc_qps=0.0, feed_qps=200.0, burst_multiplier=1.0, drift_churn_rate_per_min=12.0, sla_lc_e2e_p99_ms=150.0, sla_lc_ttft_p99_ms=150.0, sla_feed_e2e_p99_ms=150.0, duration_seconds=15.0, warmup_seconds=3.0),
        ),
        # ── 4. XLarge (20 GPU · Future Hetero · 0-LLM) ─────────────────────────
        _pack(
            "preset_t4_hetero_nextgen_gr_cluster",
            "4 · Heterogeneous Fleet Pipeline (20 GPU · A100 + 4090 + V100S)",
            "5 Hetero GPU Nodes + 4 CPU · 22% OneRec-1.0B (A100) + GPU Coarse + Multi-GPU Mix DCNv2 (4090+V100S) + Wukong Fusion (280 QPS)",
            "20 GPU · Hetero",
            BlueprintConfig(
                name="T4 XLarge (20 GPU Hetero): A100+4090+V100S High-GR Funnel",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=8,
                num_dlrm_replicas=8,
                num_ann_replicas=3,
                gr_enabled=True,
                routing_policy="adaptive",
                orchestrator_protocol="grpc",
                orch_cpu_cores=16,
                hardware=t4_hw,
                dag_nodes=t4_nodes,
                dag_edges=t4_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            BlueprintConfig(
                name="Baseline: Homogeneous 20× V100S Fleet (Same DAG)",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=0,
                num_gr_replicas=8,
                num_dlrm_replicas=8,
                num_ann_replicas=3,
                gr_enabled=True,
                routing_policy="adaptive",
                orchestrator_protocol="grpc",
                orch_cpu_cores=16,
                hardware=t4_homo_hw,
                dag_nodes=t4_homo_nodes,
                dag_edges=t4_edges,
                quality_profile=QualityProfileModel(enabled=False, mode="none"),
            ),
            WorkloadConfig(lc_qps=0.0, feed_qps=280.0, burst_multiplier=1.0, drift_churn_rate_per_min=12.0, sla_lc_e2e_p99_ms=180.0, sla_lc_ttft_p99_ms=180.0, sla_feed_e2e_p99_ms=180.0, duration_seconds=15.0, warmup_seconds=3.0),
        ),
        # ── 5. Future (24 GPU · Agentic Full-Stack Dual-Mode) ──────────────────
        _pack(
            "preset_t5_future_agentic_fullstack",
            "5 · Agentic Data Pipeline (24 GPU · Dual-Mode)",
            "4×A100 + 8×4090 + 12×V100S · Small-LLM (A100+4090 Mix, Turn-2 EE) + Materialized Feed Cache + OneRec + Multi-Stage Ranker + Guardrail",
            "24 GPU · Agentic",
            BlueprintConfig(
                name="T5 Future (24 GPU Hetero): Agentic Dual-Mode + Full RecSys Funnel",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=8,
                num_gr_replicas=4,
                num_dlrm_replicas=10,
                num_ann_replicas=4,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.40,
                gr_beam_width=8,
                kv_policy="dram_offload",
                dram_offload_gb=64.0,
                early_exit_turn_cap=2,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=True,
                warm_cache_fraction=0.82,
                orch_cpu_cores=16,
                hardware=t5_hw,
                dag_nodes=t5_nodes,
                dag_edges=t5_edges,
            ),
            BlueprintConfig(
                name="Baseline: Homogeneous 24× V100S + Naive-Colocate + LRU (No EE/Cache)",
                cluster_mode="naive_colocate",
                llm_model="Qwen2.5-3B-Instruct",
                num_llm_replicas=8,
                num_gr_replicas=4,
                num_dlrm_replicas=10,
                num_ann_replicas=4,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.40,
                gr_beam_width=8,
                kv_policy="lru_recompute",
                early_exit_turn_cap=None,
                orchestrator_protocol="grpc",
                enable_staleness_expiry=False,
                warm_cache_fraction=0.82,
                orch_cpu_cores=16,
                hardware=t5_homo_hw,
                dag_nodes=t5_base_nodes,
                dag_edges=t5_edges,
            ),
            WorkloadConfig(lc_qps=18.0, feed_qps=180.0, burst_multiplier=1.0, drift_churn_rate_per_min=12.0, sla_lc_e2e_p99_ms=5000.0, sla_lc_ttft_p99_ms=500.0, sla_feed_e2e_p99_ms=100.0, duration_seconds=18.0, warmup_seconds=4.0),
            use_ml1m_quality=True,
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
    """Build v3.0 4D hardware specs, typed multi-instance DAG maps, per-node placement, and physical enforcement."""
    hw_m = bp.hardware
    hw = ClusterHardwareConfig(
        fleet_mode=hw_m.fleet_mode,
        num_gpu_nodes=hw_m.num_gpu_nodes,
        gpu_type=hw_m.gpu_type or bp.gpu_type,
        gpus_per_node=hw_m.gpus_per_node,
        gpu_hbm_gb=hw_m.gpu_hbm_gb,
        gpu_node_cpu_cores=hw_m.gpu_node_cpu_cores,
        gpu_node_host_dram_gb=hw_m.gpu_node_host_dram_gb,
        pcie_agg_bw_gbps=hw_m.pcie_agg_bw_gbps,
        intra_node_interconnect=hw_m.intra_node_interconnect,
        gpu_node_nic_gbps=hw_m.gpu_node_nic_gbps,
        gpu_node_groups=[
            GPUNodeGroupSpec(
                group_id=g.group_id,
                gpu_type=g.gpu_type,
                num_nodes=g.num_nodes,
                gpus_per_node=g.gpus_per_node,
                gpu_hbm_gb=g.gpu_hbm_gb,
                cpu_cores_per_node=g.cpu_cores_per_node,
                host_dram_gb_per_node=g.host_dram_gb_per_node,
                pcie_agg_bw_gbps=g.pcie_agg_bw_gbps,
                intra_node_interconnect=g.intra_node_interconnect,
                nic_gbps=g.nic_gbps,
            )
            for g in (hw_m.gpu_node_groups or [])
        ],
        num_cpu_nodes=hw_m.num_cpu_nodes,
        cpu_node_cores=hw_m.cpu_node_cores,
        cpu_node_ram_gb=hw_m.cpu_node_ram_gb,
        cpu_node_nic_gbps=hw_m.cpu_node_nic_gbps,
    )

    # Build or use user-supplied DAG nodes & edges
    if bp.dag_nodes and bp.dag_edges is not None:
        d_nodes = [
            DAGNodeSpec(
                id=n.id,
                kind=n.kind,
                label=n.label,
                enabled=n.enabled,
                node_group=n.node_group,
                physical_node_id=n.physical_node_id,
                timeout_ms=n.timeout_ms,
                on_timeout=n.on_timeout,
                params=dict(n.params or {}),
            )
            for n in bp.dag_nodes
        ]
        d_edges = [DAGEdgeSpec(id=e.id, source=e.source, target=e.target, edge_kind=e.edge_kind) for e in bp.dag_edges]
    else:
        dn_m, de_m = build_default_dag_for_blueprint(bp)
        d_nodes = [
            DAGNodeSpec(
                id=n.id,
                kind=n.kind,
                label=n.label,
                enabled=n.enabled,
                node_group=n.node_group,
                physical_node_id=n.physical_node_id,
                timeout_ms=n.timeout_ms,
                on_timeout=n.on_timeout,
                params=dict(n.params or {}),
            )
            for n in dn_m
        ]
        d_edges = [DAGEdgeSpec(id=e.id, source=e.source, target=e.target, edge_kind=e.edge_kind) for e in de_m]

    dag_val = validate_and_compile_dag(d_nodes, d_edges)
    if not dag_val.valid:
        raise HTTPException(status_code=400, detail={"message": "Invalid DAG topology", "errors": dag_val.errors})

    # Construct typed multi-instance maps from enabled DAG nodes (falling back cleanly to legacy singleton fields)
    llm_instances: Dict[str, SmallLLMInstanceSpec] = {}
    gr_instances: Dict[str, GRInstanceSpec] = {}
    dlrm_instances: Dict[str, DLRMV2Spec] = {}
    ann_instances: Dict[str, ANNV2Spec] = {}
    fs_instances: Dict[str, FeatureStoreSpec] = {}
    coarse_instances: Dict[str, CoarseRankerSpec] = {}
    reranker_instances: Dict[str, SecondStageRerankerSpec] = {}
    custom_map: Dict[str, CustomStageSpec] = {}
    node_timeouts: Dict[str, Tuple[Optional[float], str]] = {}
    node_routing: Dict[str, Tuple[float, str]] = {}
    extra_llm_predictors: Dict[str, Any] = {}

    legacy_custom_by_id = {c.stage_id: c for c in bp.custom_stages}
    orch_pin: Optional[str] = None
    orch_ng: str = "cpu_pool"
    feed_cache_pin: Optional[str] = None
    feed_cache_ng: str = "cpu_pool"
    feed_cache_enabled = False

    dlrm_r_default = bp.dlrm_v2.dp_replicas if bp.dlrm_v2.dp_replicas is not None else bp.num_dlrm_replicas
    ann_r_default = bp.ann_v2.replica_groups if bp.ann_v2.replica_groups is not None else bp.num_ann_replicas

    for n in d_nodes:
        if not n.enabled:
            continue
        p = n.params or {}
        if n.timeout_ms is not None and n.timeout_ms > 0:
            node_timeouts[n.id] = (float(n.timeout_ms), str(n.on_timeout))
        if "traffic_fraction" in p or "branch_mode" in p:
            tf_v = max(0.0, min(1.0, float(p.get("traffic_fraction", 1.0))))
            bm_v = str(p.get("branch_mode", "parallel_fanout"))
            if bm_v not in ("parallel_fanout", "exclusive_split"):
                bm_v = "parallel_fanout"
            node_routing[n.id] = (tf_v, bm_v)

        if n.kind == "control_plane":
            orch_pin = n.physical_node_id
            orch_ng = str(p.get("node_group", n.node_group or "cpu_pool"))
        elif n.kind == "feed_cache":
            feed_cache_enabled = True
            feed_cache_pin = n.physical_node_id
            feed_cache_ng = str(p.get("node_group", n.node_group or "cpu_pool"))
        elif n.kind == "small_llm_pool":
            model_name = str(p.get("model_name", p.get("llm_model", bp.llm_model)))
            raw_mix = p.get("gpu_mix") or {}
            clean_mix = {str(k): int(v) for k, v in raw_mix.items() if int(v) > 0} if isinstance(raw_mix, dict) else {}
            n_reps = sum(clean_mix.values()) if clean_mix else int(p.get("num_replicas", bp.num_llm_replicas if n.id == "small_llm_pool" else 2))
            if n_reps > 0:
                llm_instances[n.id] = SmallLLMInstanceSpec(
                    instance_id=n.id,
                    label=n.label or n.id,
                    model_name=model_name,
                    num_replicas=n_reps,
                    gpus_per_replica=int(p.get("gpus_per_replica", 1)),
                    cpu_cores_per_replica=int(p.get("cpu_cores_per_replica", 2)),
                    host_dram_gb_per_replica=float(p.get("host_dram_gb_per_replica", 0.0)),
                    kv_policy=str(p.get("kv_policy", bp.kv_policy)),
                    dram_offload_gb_per_replica=float(p.get("dram_offload_gb", bp.dram_offload_gb)),
                    max_num_seqs=int(p.get("max_num_seqs", bp.max_num_seqs)),
                    early_exit_turn_cap=p.get("early_exit_turn_cap", bp.early_exit_turn_cap),
                    enable_prefix_caching=bool(p.get("enable_prefix_caching", bp.enable_prefix_caching)),
                    traffic_weight=float(p.get("traffic_weight", 1.0)),
                    node_group=n.node_group,
                    physical_node_id=n.physical_node_id,
                    gpu_type=str(p["gpu_type"]) if p.get("gpu_type") else None,
                    gpu_mix=clean_mix,
                )
                if model_name not in extra_llm_predictors:
                    extra_llm_predictors[model_name] = REGISTRY.get_bundle(model_name, bp.orchestrator_protocol).llm
        elif n.kind == "gr_onerec":
            use_legacy = n.id == "gr_onerec" and not p
            raw_mix = p.get("gpu_mix") or {}
            clean_mix = {str(k): int(v) for k, v in raw_mix.items() if int(v) > 0} if isinstance(raw_mix, dict) else {}
            gr_reps = sum(clean_mix.values()) if clean_mix else int(p.get("num_replicas", bp.num_gr_replicas if n.id == "gr_onerec" else 2))
            gr_on_inst = (
                bool(bp.gr_enabled and bp.num_gr_replicas > 0 and bp.routing_policy != "ann_only")
                if use_legacy
                else bool(p.get("enabled", True) and gr_reps > 0)
            )
            if gr_on_inst:
                gr_instances[n.id] = GRInstanceSpec(
                    instance_id=n.id,
                    label=n.label or n.id,
                    enabled=True,
                    num_replicas=gr_reps,
                    gpus_per_replica=int(p.get("gpus_per_replica", 1)),
                    cpu_cores_per_replica=int(p.get("cpu_cores_per_replica", 4)),
                    host_dram_gb_per_replica=float(p.get("host_dram_gb_per_replica", 0.0)),
                    beam_width=int(p.get("beam_width", bp.gr_beam_width)),
                    gr_arch=str(p.get("gr_arch", "tiger_decoder_only")),
                    model_params_b=max(0.05, min(7.0, float(p.get("model_params_b", 0.5)))),
                    sid_depth=max(1, min(16, int(p.get("sid_depth", 4)))),
                    user_history_len=max(32, min(2048, int(p.get("user_history_len", 256)))),
                    trie_mode=str(p.get("trie_mode", "python_trie")),
                    max_batch_size=max(1, min(32, int(p.get("max_batch_size", 1)))),
                    traffic_fraction=max(0.0, min(1.0, float(p.get("traffic_fraction", 1.0)))),
                    branch_mode=str(p.get("branch_mode", "parallel_fanout")),
                    node_group=n.node_group,
                    physical_node_id=n.physical_node_id,
                    gpu_type=str(p["gpu_type"]) if p.get("gpu_type") else None,
                    gpu_mix=clean_mix,
                    timeout_ms=n.timeout_ms,
                    on_timeout=n.on_timeout,
                )
        elif n.kind == "dlrm_ranker":
            use_legacy = n.id == "dlrm_ranker" and not p
            t_ms = n.timeout_ms if n.timeout_ms is not None else (bp.dlrm_v2.timeout_ms if use_legacy else p.get("timeout_ms"))
            on_to = str(n.on_timeout if n.timeout_ms is not None else (bp.dlrm_v2.on_timeout if use_legacy else p.get("on_timeout", "partial_degrade")))
            if t_ms is not None and float(t_ms) > 0:
                node_timeouts[n.id] = (float(t_ms), on_to)
            raw_mix = p.get("gpu_mix") or {}
            clean_mix = {str(k): int(v) for k, v in raw_mix.items() if int(v) > 0} if isinstance(raw_mix, dict) else {}
            dp_r = sum(clean_mix.values()) if clean_mix else int(p.get("dp_replicas", dlrm_r_default if n.id == "dlrm_ranker" else 2))
            dlrm_instances[n.id] = DLRMV2Spec(
                instance_id=n.id,
                label=n.label or n.id,
                dp_replicas=dp_r,
                mp_shards=int(p.get("mp_shards", bp.dlrm_v2.mp_shards if n.id == "dlrm_ranker" else 1)),
                emb_table_gb=float(p.get("emb_table_gb", bp.dlrm_v2.emb_table_gb if n.id == "dlrm_ranker" else 32.0)),
                emb_dim=int(p.get("emb_dim", bp.dlrm_v2.emb_dim)),
                num_sparse_fields=int(p.get("num_sparse_fields", bp.dlrm_v2.num_sparse_fields)),
                mlp_size=str(p.get("mlp_size", bp.dlrm_v2.mlp_size)),
                interaction_arch=str(p.get("interaction_arch", "dot")),
                k_candidates=int(p.get("k_candidates", bp.dlrm_v2.k_candidates)),
                emb_placement=str(p.get("emb_placement", bp.dlrm_v2.emb_placement if n.id == "dlrm_ranker" else "gpu_hbm")),
                hbm_cache_gb=float(p.get("hbm_cache_gb", bp.dlrm_v2.hbm_cache_gb if n.id == "dlrm_ranker" else 0.0)),
                hbm_cache_hit_rate=float(p.get("hbm_cache_hit_rate", bp.dlrm_v2.hbm_cache_hit_rate if n.id == "dlrm_ranker" else 0.0)),
                max_batch_size=int(p.get("max_batch_size", bp.dlrm_max_batch_size)),
                traffic_fraction=max(0.0, min(1.0, float(p.get("traffic_fraction", 1.0)))),
                branch_mode=str(p.get("branch_mode", "parallel_fanout")),
                cpu_cores_per_replica=int(p.get("cpu_cores_per_replica", bp.dlrm_v2.cpu_cores_per_replica)),
                host_dram_gb_per_replica=float(p.get("host_dram_gb_per_replica", bp.dlrm_v2.host_dram_gb_per_replica if n.id == "dlrm_ranker" else 0.0)),
                node_group=str(p.get("node_group", n.node_group or "gpu_pool")),
                physical_node_id=n.physical_node_id or (bp.dlrm_v2.physical_node_id if use_legacy else None),
                gpu_type=str(p["gpu_type"]) if p.get("gpu_type") else None,
                gpu_mix=clean_mix,
                timeout_ms=float(t_ms) if t_ms else None,
                on_timeout=on_to,
            )
        elif n.kind == "ann_search":
            use_legacy = n.id == "ann_search" and not p
            t_ms = n.timeout_ms if n.timeout_ms is not None else (bp.ann_v2.timeout_ms if use_legacy else p.get("timeout_ms"))
            on_to = str(n.on_timeout if n.timeout_ms is not None else (bp.ann_v2.on_timeout if use_legacy else p.get("on_timeout", "partial_degrade")))
            if t_ms is not None and float(t_ms) > 0:
                node_timeouts[n.id] = (float(t_ms), on_to)
            ann_instances[n.id] = ANNV2Spec(
                instance_id=n.id,
                label=n.label or n.id,
                index_shards=int(p.get("index_shards", bp.ann_v2.index_shards if n.id == "ann_search" else 2)),
                replica_groups=int(p.get("replica_groups", ann_r_default if n.id == "ann_search" else 2)),
                cpu_cores_per_shard=int(p.get("cpu_cores_per_shard", bp.ann_v2.cpu_cores_per_shard)),
                ram_gb_per_replica_group=float(p.get("ram_gb_per_replica_group", bp.ann_v2.ram_gb_per_replica_group)),
                catalog_million=float(p.get("catalog_million", bp.ann_v2.catalog_million)),
                node_group=str(p.get("node_group", n.node_group or "cpu_pool")),
                physical_node_id=n.physical_node_id or (bp.ann_v2.physical_node_id if use_legacy else None),
                timeout_ms=float(t_ms) if t_ms else None,
                on_timeout=on_to,
            )
        elif n.kind == "feature_store":
            use_legacy = n.id == "feature_store" and not p
            t_ms = n.timeout_ms if n.timeout_ms is not None else (bp.feature_store.timeout_ms if use_legacy else p.get("timeout_ms"))
            on_to = str(n.on_timeout if n.timeout_ms is not None else (bp.feature_store.on_timeout if use_legacy else p.get("on_timeout", "partial_degrade")))
            if t_ms is not None and float(t_ms) > 0:
                node_timeouts[n.id] = (float(t_ms), on_to)
            fs_instances[n.id] = FeatureStoreSpec(
                instance_id=n.id,
                label=n.label or n.id,
                enabled=True,
                cpu_cores=int(p.get("cpu_cores", bp.feature_store.cpu_cores)),
                ram_gb=float(p.get("ram_gb", bp.feature_store.ram_gb)),
                bytes_per_item=int(p.get("bytes_per_item", bp.feature_store.bytes_per_item)),
                k_candidates=int(p.get("k_candidates", bp.feature_store.k_candidates)),
                node_group=str(p.get("node_group", n.node_group or "cpu_pool")),
                physical_node_id=n.physical_node_id or (bp.feature_store.physical_node_id if use_legacy else None),
                timeout_ms=float(t_ms) if t_ms else None,
                on_timeout=on_to,
            )
        elif n.kind == "coarse_ranker":
            use_legacy = n.id == "coarse_ranker" and not p
            dev = str(p.get("device", bp.coarse_ranker.device))
            t_ms = n.timeout_ms if n.timeout_ms is not None else (bp.coarse_ranker.timeout_ms if use_legacy else p.get("timeout_ms"))
            on_to = str(n.on_timeout if n.timeout_ms is not None else (bp.coarse_ranker.on_timeout if use_legacy else p.get("on_timeout", "partial_degrade")))
            if t_ms is not None and float(t_ms) > 0:
                node_timeouts[n.id] = (float(t_ms), on_to)
            coarse_instances[n.id] = CoarseRankerSpec(
                instance_id=n.id,
                label=n.label or n.id,
                enabled=True,
                device=dev,
                cpu_cores=int(p.get("cpu_cores", bp.coarse_ranker.cpu_cores)),
                gpu_replicas=int(p.get("gpu_replicas", bp.coarse_ranker.gpu_replicas)),
                ram_gb=float(p.get("ram_gb", bp.coarse_ranker.ram_gb)),
                k_in=int(p.get("k_in", bp.coarse_ranker.k_in)),
                k_out=int(p.get("k_out", bp.coarse_ranker.k_out)),
                emb_dim=int(p.get("emb_dim", bp.coarse_ranker.emb_dim)),
                node_group="gpu_pool" if dev == "gpu" else str(p.get("node_group", n.node_group or "cpu_pool")),
                physical_node_id=n.physical_node_id or (bp.coarse_ranker.physical_node_id if use_legacy else None),
                timeout_ms=float(t_ms) if t_ms else None,
                on_timeout=on_to,
            )
        elif n.kind == "second_stage_reranker":
            use_legacy = n.id == "second_stage_reranker" and not p
            dev = str(p.get("device", bp.second_stage_reranker.device))
            t_ms = n.timeout_ms if n.timeout_ms is not None else (bp.second_stage_reranker.timeout_ms if use_legacy else p.get("timeout_ms"))
            on_to = str(n.on_timeout if n.timeout_ms is not None else (bp.second_stage_reranker.on_timeout if use_legacy else p.get("on_timeout", "partial_degrade")))
            if t_ms is not None and float(t_ms) > 0:
                node_timeouts[n.id] = (float(t_ms), on_to)
            reranker_instances[n.id] = SecondStageRerankerSpec(
                instance_id=n.id,
                label=n.label or n.id,
                enabled=True,
                device=dev,
                gpu_replicas=int(p.get("gpu_replicas", bp.second_stage_reranker.gpu_replicas)),
                cpu_cores=int(p.get("cpu_cores", bp.second_stage_reranker.cpu_cores)),
                ram_gb=float(p.get("ram_gb", bp.second_stage_reranker.ram_gb)),
                k_in=int(p.get("k_in", bp.second_stage_reranker.k_in)),
                mlp_size=str(p.get("mlp_size", bp.second_stage_reranker.mlp_size)),
                node_group="gpu_pool" if dev == "gpu" else str(p.get("node_group", n.node_group or "cpu_pool")),
                physical_node_id=n.physical_node_id or (bp.second_stage_reranker.physical_node_id if use_legacy else None),
                timeout_ms=float(t_ms) if t_ms else None,
                on_timeout=on_to,
            )
        elif n.kind == "custom_stage":
            lc = legacy_custom_by_id.get(n.id)
            t_ms = n.timeout_ms if n.timeout_ms is not None else (lc.timeout_ms if lc else p.get("timeout_ms"))
            on_to = str(n.on_timeout if n.timeout_ms is not None else (lc.on_timeout if lc else p.get("on_timeout", "partial_degrade")))
            if t_ms is not None and float(t_ms) > 0:
                node_timeouts[n.id] = (float(t_ms), on_to)
            custom_map[n.id] = CustomStageSpec(
                stage_id=n.id,
                label=str(p.get("label", lc.label if lc else (n.label or n.id))),
                p50_ms=float(p.get("p50_ms", lc.p50_ms if lc else 4.0)),
                p99_ms=float(p.get("p99_ms", lc.p99_ms if lc else 10.0)),
                cpu_cores=int(p.get("cpu_cores", lc.cpu_cores if lc else 4)),
                ram_gb=float(p.get("ram_gb", lc.ram_gb if lc else 4.0)),
                payload_kb=float(p.get("payload_kb", lc.payload_kb if lc else 32.0)),
                node_group=str(p.get("node_group", lc.node_group if lc else (n.node_group or "cpu_pool"))),
                physical_node_id=n.physical_node_id or (lc.physical_node_id if lc else None),
                timeout_ms=float(t_ms) if t_ms else None,
                on_timeout=on_to,
            )

    is_pure_recsys = dag_val.is_pure_recsys or (len(llm_instances) == 0)

    report = audit_4d_resources_v3(
        hw=hw,
        llm_instances=llm_instances,
        gr_instances=gr_instances,
        dlrm_instances=dlrm_instances,
        ann_instances=ann_instances,
        fs_instances=fs_instances,
        coarse_instances=coarse_instances,
        reranker_instances=reranker_instances,
        custom_stages=custom_map,
        orch_cpu_cores=bp.orch_cpu_cores,
        orch_physical_node_id=orch_pin,
        orch_node_group=orch_ng,
        feed_cache_enabled=feed_cache_enabled,
        feed_cache_ram_gb=bp.feed_cache_ram_gb,
        feed_cache_physical_node_id=feed_cache_pin,
        feed_cache_node_group=feed_cache_ng,
    )

    primary_dlrm = next(iter(dlrm_instances.values()), DLRMV2Spec(dp_replicas=dlrm_r_default, mp_shards=bp.dlrm_v2.mp_shards))
    primary_ann = next(iter(ann_instances.values()), ANNV2Spec(index_shards=bp.ann_v2.index_shards, replica_groups=ann_r_default))
    primary_fs = next(iter(fs_instances.values()), FeatureStoreSpec(enabled=False))
    primary_coarse = next(iter(coarse_instances.values()), CoarseRankerSpec(enabled=False))
    primary_rerank = next(iter(reranker_instances.values()), SecondStageRerankerSpec(enabled=False))

    qp = QualityProfileConfig(
        enabled=bool(bp.quality_profile.enabled and bp.quality_profile.mode != "none"),
        mode=str(bp.quality_profile.mode),
        metric_name=str(bp.quality_profile.metric_name),
        branch_scores=dict(bp.quality_profile.branch_scores),
        node_bonuses=dict(bp.quality_profile.node_bonuses),
        timeout_degrade_penalty=float(bp.quality_profile.timeout_degrade_penalty),
    )

    node_groups = {n.id: n.node_group for n in d_nodes}
    node_kinds = {n.id: n.kind for n in d_nodes}
    ctx = V2SimulationContext(
        hw=hw,
        models=REGISTRY.get_v2_models(),
        report=report,
        dlrm=primary_dlrm,
        ann=primary_ann,
        fs=primary_fs,
        coarse=primary_coarse,
        reranker=primary_rerank,
        custom_stages=custom_map,
        lc_tool_stages=dag_val.lc_tool_stages,
        fallback_stages=dag_val.fallback_stages,
        node_groups=node_groups,
        orch_cpu_cores=bp.orch_cpu_cores,
        is_pure_recsys=is_pure_recsys,
        pure_recsys_stages=dag_val.pure_recsys_stages,
        llm_stages=dag_val.llm_stages,
        feed_cache_enabled=feed_cache_enabled,
        node_kinds=node_kinds,
        llm_instances=llm_instances,
        gr_instances=gr_instances,
        dlrm_instances=dlrm_instances,
        ann_instances=ann_instances,
        fs_instances=fs_instances,
        coarse_instances=coarse_instances,
        reranker_instances=reranker_instances,
        node_timeouts=node_timeouts,
        node_routing=node_routing,
        extra_llm_predictors=extra_llm_predictors,
        quality_profile=qp,
    )
    dag_info = {
        "valid": dag_val.valid,
        "errors": dag_val.errors,
        "warnings": dag_val.warnings,
        "lc_tool_stages": dag_val.lc_tool_stages,
        "fallback_stages": dag_val.fallback_stages,
        "is_pure_recsys": is_pure_recsys,
        "pure_recsys_stages": dag_val.pure_recsys_stages,
        "llm_stages": dag_val.llm_stages,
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

    trace_meta: Optional[Dict[str, Any]] = None
    if wl.custom_trace_content and wl.custom_trace_content.strip():
        try:
            events, trace_meta = parse_custom_trace_content(
                content=wl.custom_trace_content,
                fmt=wl.custom_trace_format,
                trace_table=trace_table,
                gr_enabled=bool(v2_ctx.gr_instances),
                routing_policy=cand.routing_policy,
                adaptive_gr_fraction=cand.adaptive_gr_fraction,
                seed=wl.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid custom trace: {exc}") from exc
        eff_duration_s = float(trace_meta["duration_seconds"])
        eff_warmup_s = min(wl.warmup_seconds, eff_duration_s * 0.15)
    else:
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

        gen_lc_qps = 0.0 if v2_ctx.is_pure_recsys else wl.lc_qps
        gen_feed_qps = max(1.0, wl.feed_qps + wl.lc_qps) if v2_ctx.is_pure_recsys else wl.feed_qps
        events = generate_open_loop_trace(
            lc_qps=gen_lc_qps,
            feed_qps=gen_feed_qps,
            duration_seconds=wl.duration_seconds,
            gr_enabled=bool(v2_ctx.gr_instances),
            trace_table=trace_table,
            routing_policy=cand.routing_policy if v2_ctx.gr_instances else "ann_only",
            adaptive_gr_fraction=cand.adaptive_gr_fraction,
            active_user_pool=wl.active_user_pool,
            bursts=bursts,
            seed=wl.seed,
        )
        eff_duration_s = wl.duration_seconds
        eff_warmup_s = wl.warmup_seconds

    if not v2_ctx.is_pure_recsys and (
        cand.context_token_scale != 1.0 or cand.min_prompt_tokens > 0 or cand.decode_token_scale != 1.0
    ):
        events = _scale_event_prompts(
            events,
            cand.context_token_scale,
            min_prompt_tokens=cand.min_prompt_tokens,
            decode_scale=cand.decode_token_scale,
        )

    eff_pure_sla_ms = (
        wl.sla_feed_e2e_p99_ms
        if (v2_ctx.is_pure_recsys and wl.sla_lc_e2e_p99_ms > 1000.0)
        else wl.sla_lc_e2e_p99_ms
    )

    sim = WholeSessionSimulator(
        topology=cand.to_topology(),
        calibration=bundle,
        trace_table=trace_table,
        early_exit_turn_cap=cand.early_exit_turn_cap,
        be_staleness_deadline_ms=cand.be_staleness_deadline_ms,
        sla_lc_e2e_p99_ms=wl.sla_lc_e2e_p99_ms,
        sla_lc_ttft_p99_ms=wl.sla_lc_ttft_p99_ms,
        sla_feed_fallback_ms=eff_pure_sla_ms if v2_ctx.is_pure_recsys else wl.sla_feed_e2e_p99_ms,
        warm_cache_fraction=cand.warm_cache_fraction,
        enable_prefix_caching=cand.enable_prefix_caching,
        enable_staleness_expiry=cand.enable_staleness_expiry,
        shared_system_prefix_tokens=cand.shared_system_prefix_tokens,
        dlrm_max_batch_size=cand.dlrm_max_batch_size,
        v2_context=v2_ctx,
        seed=wl.seed,
    )
    res = sim.run(events, warmup_ms=eff_warmup_s * 1000.0)
    s = res.summary
    st = s.get("stage_mean_ms", {})
    t_stats = s.get("tool_pool_stats", {})
    llm_stats_map = s.get("llm_pool_stats", {})
    rep4d = v2_ctx.report
    fp = rep4d.cluster_footprint

    is_pure_recsys = bool(s.get("is_pure_recsys", False))
    quality_enabled = bool(s.get("quality_enabled", False))
    quality_mode = str(s.get("quality_mode", "none"))
    quality_metric_name = v2_ctx.quality_profile.metric_name if quality_enabled else "Disabled"

    lc_completed = int(s.get("lc_completed", 0))
    feed_completed = int(s.get("feed_completed", 0))
    lc_e2e_p50 = float(s.get("lc_e2e_p50_ms", 0.0))
    lc_e2e_p90 = float(s.get("lc_e2e_p90_ms", 0.0))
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
    timeout_degrade_rate = float(s.get("timeout_degrade_rate", 0.0))
    timeout_fail_rate = float(s.get("timeout_fail_rate", 0.0))
    timeout_degraded_count = int(s.get("timeout_degraded_count", 0))
    timeout_saved_mean_ms = float(s.get("timeout_saved_mean_ms", 0.0))

    lc_ndcg = float(s.get("lc_ndcg_at_10", 0.0)) if quality_enabled else 0.0
    lc_hit = float(s.get("lc_hit_at_10", 0.0)) if quality_enabled else 0.0
    feed_ndcg = float(s.get("feed_effective_ndcg_at_10", lc_ndcg)) if quality_enabled else 0.0
    feed_hit = float(s.get("feed_effective_hit_at_10", lc_hit)) if quality_enabled else 0.0
    n_lc = max(lc_completed, 1)
    if quality_enabled:
        eff_ndcg = (lc_ndcg * n_lc + feed_ndcg * feed_completed) / (n_lc + feed_completed) if feed_completed > 0 else lc_ndcg
        eff_hit = (lc_hit * n_lc + feed_hit * feed_completed) / (n_lc + feed_completed) if feed_completed > 0 else lc_hit
        quality_score: Optional[float] = round(eff_hit, 4)
    else:
        eff_ndcg = 0.0
        eff_hit = 0.0
        quality_score = None

    hr_cost = float(fp["total_hourly_usd"])
    eff_span_s = max(eff_duration_s - eff_warmup_s, 1.0)
    feed_achieved_qps = feed_completed / eff_span_s
    gp_per_dollar = lc_goodput / max(hr_cost, 1e-6)
    util_gp = (eff_hit * gp_per_dollar) if quality_enabled else gp_per_dollar
    cost_per_1k_lc = (hr_cost / 3600.0) / max(lc_goodput, 1e-4) * 1000.0
    cost_per_1k_total = (hr_cost / 3600.0) / max(lc_goodput + feed_achieved_qps, 1e-4) * 1000.0

    if is_pure_recsys:
        meets_all_sla = bool(
            lc_completed > 0
            and lc_e2e_p99 <= eff_pure_sla_ms
            and lc_slo >= 0.90
            and rep4d.is_physically_feasible
            and rep4d.schedulable
        )
    else:
        meets_all_sla = bool(
            lc_completed > 0
            and lc_e2e_p99 <= wl.sla_lc_e2e_p99_ms
            and lc_ttft_p99 <= wl.sla_lc_ttft_p99_ms
            and (feed_completed == 0 or feed_e2e_p99 <= wl.sla_feed_e2e_p99_ms)
            and lc_slo >= 0.90
            and rep4d.schedulable
            and not rep4d.gpu_host_dram_oom
            and not rep4d.cpu_host_dram_oom
        )

    llm_util = float(s.get("llm_gpu_utilization", 0.0))
    peak_hbm_mb = float(s.get("peak_hbm_kv_mb_per_replica", 0.0))
    hbm_cap_mb = float(s.get("kv_hbm_capacity_mb", max(bundle.llm.usable_kv_mb_for_hbm(v2_ctx.hw.gpu_hbm_gb), 1.0)))
    hbm_pct = min(100.0, peak_hbm_mb / max(hbm_cap_mb, 1.0) * 100.0) if not is_pure_recsys else 0.0
    kv_evictions = int(s.get("kv_evictions", 0))
    kv_offloads = int(s.get("kv_offloads", 0))
    wasted_be_ratio = float(s.get("wasted_be_token_ratio", 0.0))
    nic_util = float(s.get("nic_utilization", 0.0))

    total_arrival_qps = (trace_meta["effective_qps"] if trace_meta else (wl.lc_qps + wl.feed_qps))
    gpu_dram_pct = (
        round(min(150.0, rep4d.gpu_host_dram_used_gb / max(rep4d.gpu_host_dram_capacity_gb, 1.0) * 100.0), 1)
        if rep4d.gpu_host_dram_capacity_gb > 0
        else 0.0
    )
    cpu_dram_pct = round(min(150.0, rep4d.cpu_host_dram_used_gb / max(rep4d.cpu_host_dram_capacity_gb, 1.0) * 100.0), 1)
    cpu_oversub_pct = round(min(200.0, rep4d.cpu_node_cpu_oversub_ratio * 100.0), 1)

    # ── Per-Node 4D Telemetry for ALL Typed Multi-Instance Canvas Nodes ──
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
            "physical_nodes": rep4d.instance_node_map.get("control_plane", ["cpu_node_0"]),
        }
    }

    # LLM pools (0, 1, or many!)
    for lid, lspec in v2_ctx.llm_instances.items():
        lst = llm_stats_map.get(lid, {})
        l_util = float(lst.get("utilization", llm_util))
        l_peak_hbm = float(lst.get("peak_hbm_kv_mb", peak_hbm_mb))
        l_cap_hbm = float(lst.get("kv_hbm_capacity_mb", hbm_cap_mb))
        l_hbm_pct = min(100.0, l_peak_hbm / max(l_cap_hbm, 1.0) * 100.0)
        l_evict = int(lst.get("kv_evictions", kv_evictions))
        l_off = int(lst.get("kv_offloads", kv_offloads))
        l_q = int(lst.get("peak_lc_queue_len", s.get("llm_peak_lc_queue_len", 0)))
        l_status = (
            "critical"
            if (l_hbm_pct >= 95.0 and l_evict > 0) or lc_e2e_p99 > wl.sla_lc_e2e_p99_ms * 1.15 or l_util >= 0.96 or rep4d.gpu_host_dram_oom
            else (
                "warning"
                if l_hbm_pct >= 80.0 or lc_e2e_p99 > wl.sla_lc_e2e_p99_ms or l_util >= 0.85 or rep4d.kv_offload_degraded_to_recompute
                else "healthy"
            )
        )
        node_telemetry[lid] = {
            "status": l_status,
            "utilization_pct": round(l_util * 100.0, 1),
            "hbm_pct": round(l_hbm_pct, 1),
            "peak_hbm_mb": round(l_peak_hbm, 0),
            "hbm_capacity_mb": round(l_cap_hbm, 0),
            "peak_queue_len": l_q,
            "metric_primary": f"GPU {l_util * 100:.1f}% · HBM {l_peak_hbm / 1024:.1f}/{l_cap_hbm / 1024:.1f}G",
            "metric_secondary": f"Q={l_q} · Evict={l_evict} · Offload={l_off}",
            "gpus": lspec.num_replicas,
            "cpu_cores": lspec.num_replicas * 2,
            "dram_gb": round(rep4d.llm_effective_kv_offload_gb.get(lid, lspec.dram_offload_gb_per_replica) * lspec.num_replicas, 1),
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get(lid, []),
        }

    # Feed Cache (only if present/enabled in DAG)
    if v2_ctx.feed_cache_enabled:
        cache_status = (
            "critical"
            if (feed_completed > 0 and (feed_hit_rate < 0.35 or feed_e2e_p99 > wl.sla_feed_e2e_p99_ms)) or rep4d.cpu_host_dram_oom
            else ("warning" if (feed_completed > 0 and feed_hit_rate < 0.55) or rep4d.feed_cache_ram_truncated else "healthy")
        )
        node_telemetry["feed_cache"] = {
            "status": cache_status,
            "utilization_pct": round(feed_fallback_rate * 100.0, 1),
            "peak_queue_len": 0,
            "metric_primary": f"Hit {feed_hit_rate * 100:.1f}% · FB {feed_fallback_rate * 100:.1f}% · {feed_e2e_p99:.1f}ms",
            "metric_secondary": f"{rep4d.effective_feed_cache_users // 1000}k users · {rep4d.cpu_node_dram_breakdown_gb['feed_cache']:.1f}G RAM",
            "gpus": 0,
            "cpu_cores": 0,
            "dram_gb": rep4d.cpu_node_dram_breakdown_gb["feed_cache"],
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get("feed_cache", []),
        }

    # All ANN instances
    ann_tail_ms = float(st.get("scatter_gather_tail", 0.0))
    for aid, aspec in v2_ctx.ann_instances.items():
        ast = t_stats.get(aid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0, "timeout_count": 0})
        a_util = float(ast["utilization"])
        a_to_pct = round(float(ast.get("timeout_rate", 0.0)) * 100.0, 1)
        a_status = (
            "critical"
            if rep4d.cpu_host_dram_oom or a_util >= 0.92 or ann_tail_ms >= 25.0
            else ("warning" if a_util >= 0.75 or ann_tail_ms >= 10.0 or a_to_pct >= 5.0 else "healthy")
        )
        node_telemetry[aid] = {
            "status": a_status,
            "utilization_pct": round(a_util * 100.0, 1),
            "peak_queue_len": int(ast["peak_queue_len"]),
            "metric_primary": f"S={aspec.index_shards}×R={aspec.replica_groups} · Util {a_util * 100:.1f}%" + (f" · TO {a_to_pct}%" if a_to_pct > 0 else ""),
            "metric_secondary": f"{aspec.total_cpu_cores}c CPU · {aspec.total_ram_gb:.0f}G RAM",
            "gpus": 0,
            "cpu_cores": aspec.total_cpu_cores,
            "dram_gb": aspec.total_ram_gb,
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get(aid, []),
            "timeout_rate_pct": a_to_pct,
        }

    # All GR instances (plus disabled `gr_onerec` placeholder if present on canvas)
    gr_ms = float(st.get("tool_gr", 0.0))
    for gid, gspec in v2_ctx.gr_instances.items():
        gst = t_stats.get(gid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        g_util = float(gst["utilization"])
        g_status = (
            "critical"
            if g_util >= 0.90 or gr_ms >= 500.0 or int(gst["peak_queue_len"]) >= 12
            else ("warning" if g_util >= 0.72 or gr_ms >= 260.0 or int(gst["peak_queue_len"]) >= 5 else "healthy")
        )
        node_telemetry[gid] = {
            "status": g_status,
            "utilization_pct": round(g_util * 100.0, 1),
            "peak_queue_len": int(gst["peak_queue_len"]),
            "metric_primary": f"Util {g_util * 100:.1f}% · B={gspec.beam_width} · {gr_ms:.0f}ms",
            "metric_secondary": f"Q={int(gst['peak_queue_len'])} · {gspec.num_replicas} GPU · {gspec.num_replicas * 4}c Trie",
            "gpus": gspec.num_replicas,
            "cpu_cores": gspec.num_replicas * 4,
            "dram_gb": 0.0,
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get(gid, []),
            "timeout_rate_pct": round(float(gst.get("timeout_rate", 0.0)) * 100.0, 1),
        }
    if "gr_onerec" in v2_ctx.node_kinds and "gr_onerec" not in node_telemetry:
        node_telemetry["gr_onerec"] = {
            "status": "disabled",
            "utilization_pct": 0.0,
            "peak_queue_len": 0,
            "metric_primary": "DISABLED (ANN-Only)",
            "metric_secondary": "Toggle ON to enable GR-SID",
            "gpus": 0,
            "cpu_cores": 0,
            "dram_gb": 0.0,
            "enabled": False,
            "physical_nodes": [],
        }

    # All DLRM instances (supports parallel CTR + CVR heterogeneous DLRMs!)
    for did, dspec in v2_ctx.dlrm_instances.items():
        dst = t_stats.get(did, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        d_util = float(dst["utilization"])
        eff_pl = rep4d.dlrm_effective_placements.get(did, dspec.emb_placement)
        d_oom = did in rep4d.dlrm_hbm_oom_instances
        d_status = (
            "critical"
            if d_oom or rep4d.gpu_host_dram_oom or d_util >= 0.92
            else ("warning" if d_util >= 0.75 or (eff_pl != "gpu_hbm" and dspec.hbm_cache_gb <= 0) else "healthy")
        )
        cache_tag = f"+{dspec.hbm_cache_gb:.0f}G@{int(dspec.hbm_cache_hit_rate * 100)}%" if (eff_pl != "gpu_hbm" and dspec.hbm_cache_gb > 0) else ""
        node_telemetry[did] = {
            "status": d_status,
            "utilization_pct": round(d_util * 100.0, 1),
            "peak_queue_len": int(dst["peak_queue_len"]),
            "metric_primary": f"R={dspec.dp_replicas}×S={dspec.mp_shards} · {eff_pl}{cache_tag} · {d_util * 100:.1f}%",
            "metric_secondary": f"Emb {dspec.emb_table_gb:.0f}G · A2A {float(st.get('alltoall_comm', 0.0)):.2f}ms",
            "gpus": dspec.total_gpus,
            "cpu_cores": dspec.dp_replicas * dspec.cpu_cores_per_replica,
            "dram_gb": round(dspec.emb_table_gb * dspec.dp_replicas if eff_pl == "host_dram" else 0.0, 1),
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get(did, []),
            "timeout_rate_pct": round(float(dst.get("timeout_rate", 0.0)) * 100.0, 1),
        }

    # Feature Store, Coarse Ranker, 2nd-Stage Reranker, Custom Stages (all multi-instance!)
    for fid, fspec in v2_ctx.fs_instances.items():
        fst = t_stats.get(fid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        node_telemetry[fid] = {
            "status": "critical" if rep4d.cpu_host_dram_oom else _status_from_ratio(float(fst["utilization"]), 0.75, 0.92),
            "utilization_pct": round(float(fst["utilization"]) * 100.0, 1),
            "peak_queue_len": int(fst["peak_queue_len"]),
            "metric_primary": f"Util {float(fst['utilization']) * 100:.1f}% · {float(st.get('tool_feature_store', 0.0)):.2f}ms",
            "metric_secondary": f"{fspec.cpu_cores}c CPU · {fspec.ram_gb:.0f}G RAM",
            "gpus": 0,
            "cpu_cores": fspec.cpu_cores,
            "dram_gb": fspec.ram_gb,
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get(fid, []),
            "timeout_rate_pct": round(float(fst.get("timeout_rate", 0.0)) * 100.0, 1),
        }
    for cid, cspec in v2_ctx.coarse_instances.items():
        cst = t_stats.get(cid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        node_telemetry[cid] = {
            "status": _status_from_ratio(float(cst["utilization"]), 0.75, 0.92),
            "utilization_pct": round(float(cst["utilization"]) * 100.0, 1),
            "peak_queue_len": int(cst["peak_queue_len"]),
            "metric_primary": f"K {cspec.k_in}->{cspec.k_out} · {float(st.get('tool_coarse_ranker', 0.0)):.2f}ms",
            "metric_secondary": f"{cspec.gpu_replicas} GPU" if cspec.device == "gpu" else f"{cspec.cpu_cores}c CPU · {cspec.ram_gb:.0f}G",
            "gpus": cspec.gpu_replicas if cspec.device == "gpu" else 0,
            "cpu_cores": 0 if cspec.device == "gpu" else cspec.cpu_cores,
            "dram_gb": cspec.ram_gb,
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get(cid, []),
            "timeout_rate_pct": round(float(cst.get("timeout_rate", 0.0)) * 100.0, 1),
        }
    for rid, rspec in v2_ctx.reranker_instances.items():
        rst = t_stats.get(rid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        node_telemetry[rid] = {
            "status": _status_from_ratio(float(rst["utilization"]), 0.75, 0.92),
            "utilization_pct": round(float(rst["utilization"]) * 100.0, 1),
            "peak_queue_len": int(rst["peak_queue_len"]),
            "metric_primary": f"Top-{rspec.k_in} · {float(st.get('tool_reranker', 0.0)):.2f}ms",
            "metric_secondary": f"{rspec.gpu_replicas} GPU" if rspec.device == "gpu" else f"{rspec.cpu_cores}c CPU",
            "gpus": rspec.gpu_replicas if rspec.device == "gpu" else 0,
            "cpu_cores": 0 if rspec.device == "gpu" else rspec.cpu_cores,
            "dram_gb": rspec.ram_gb,
            "enabled": True,
            "physical_nodes": rep4d.instance_node_map.get(rid, []),
            "timeout_rate_pct": round(float(rst.get("timeout_rate", 0.0)) * 100.0, 1),
        }
    for cid, cspec in v2_ctx.custom_stages.items():
        cs_st = t_stats.get(cid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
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
            "physical_nodes": rep4d.instance_node_map.get(cid, []),
            "timeout_rate_pct": round(float(cs_st.get("timeout_rate", 0.0)) * 100.0, 1),
        }

    # Attach structured per-node root-cause diagnostics & 1-click Quick-Fixes
    attach_node_issues(
        node_telemetry=node_telemetry,
        v2_ctx=v2_ctx,
        bp=eff_bp,
        wl=wl,
        sim_summary=s,
        breakdown_ms={
            "orchestrator": float(st.get("orchestrator", 0.0)),
            "llm_queue": float(st.get("llm_queue", 0.0)),
            "kv_recompute": float(st.get("kv_recompute", 0.0)),
            "scatter_gather_tail": float(st.get("scatter_gather_tail", 0.0)),
            "inter_node_nic": float(st.get("inter_node_nic", 0.0)),
            "emb_dram_lookup": float(st.get("emb_dram_lookup", 0.0)),
        },
        total_arrival_qps=total_arrival_qps,
        lc_e2e_p99=lc_e2e_p99,
        feed_e2e_p99=feed_e2e_p99,
        nic_util=nic_util,
    )

    # ── Combine Hardware 4D Alerts + Runtime Simulation Bottleneck Diagnostics ──
    diagnostics: List[Dict[str, str]] = list(rep4d.hardware_alerts)

    if timeout_degrade_rate >= 0.05:
        diagnostics.append(
            {
                "severity": "info" if timeout_fail_rate < 0.01 else "warning",
                "node": "control_plane",
                "title": f"Soft Timeout Truncation Active ({timeout_degrade_rate * 100:.1f}% degraded, saved {timeout_saved_mean_ms:.1f} ms/req)",
                "detail": f"{timeout_degraded_count} requests truncated straggler branches/shards to protect p99 SLA.",
                "action": "Tune node timeout_ms or add replica groups if degradation rate exceeds business budget.",
            }
        )
    if (not is_pure_recsys) and cand.cluster_mode == "naive_colocate" and lc_e2e_p99 > wl.sla_lc_e2e_p99_ms:
        diagnostics.append(
            {
                "severity": "critical",
                "node": "small_llm_pool",
                "title": "Head-of-Line Blocking in Naive-Colocate",
                "detail": f"BE refresh jobs share an unprotected FIFO queue with LC chat, pushing LC p99 to {lc_e2e_p99:.0f} ms (SLA {wl.sla_lc_e2e_p99_ms:.0f} ms).",
                "action": "Switch cluster mode to DualMode-Coordinated for step-level LC preemption & BE staleness cancellation.",
            }
        )
    if (not is_pure_recsys) and hbm_pct >= 92.0 and kv_evictions > 0:
        diagnostics.append(
            {
                "severity": "critical",
                "node": "small_llm_pool",
                "title": f"{cand.llm_model} KV HBM Cliff Triggered ({peak_hbm_mb / 1024:.2f}/{hbm_cap_mb / 1024:.2f} GiB)",
                "detail": f"{kv_evictions} KV evictions caused {float(st.get('kv_recompute', 0.0)):.1f} ms/session recompute overhead under '{cand.kv_policy}'.",
                "action": "Enable Async DRAM-Offload (ensure sufficient GPU-node Host DRAM) to eliminate evictions.",
            }
        )
    if ann_tail_ms >= 8.0 and any(a.index_shards >= 4 for a in v2_ctx.ann_instances.values()):
        diagnostics.append(
            {
                "severity": "warning" if ann_tail_ms < 20.0 else "critical",
                "node": next(iter(v2_ctx.ann_instances.keys()), "ann_search"),
                "title": f"ANN Scatter-Gather Tail-at-Scale (+{ann_tail_ms:.1f} ms tail)",
                "detail": "Fanning out queries across S>=4 shards amplifies max(t_i) tail latency.",
                "action": "Enable Soft Timeout (timeout_ms) on ANN or shift shards (S) into replica groups (R).",
            }
        )
    if nic_util >= 0.70 or float(st.get("inter_node_nic", 0.0)) >= 12.0:
        diagnostics.append(
            {
                "severity": "critical" if nic_util >= 0.85 else "warning",
                "node": "control_plane",
                "title": f"Inter-Node NIC Congestion ({nic_util * 100:.1f}% util, {float(st.get('inter_node_nic', 0.0)):.1f} ms/req)",
                "detail": f"Cross-node transfers are saturating the {v2_ctx.hw.effective_inter_node_nic_gbps():.0f} Gbps NIC link.",
                "action": "Upgrade NIC to 100/200 Gbps, insert a Coarse Ranker funnel, or pin communicating nodes onto the same physical machine.",
            }
        )
    if (not is_pure_recsys) and cand.orchestrator_protocol == "http_json" and total_arrival_qps * wl.burst_multiplier >= 320.0:
        diagnostics.append(
            {
                "severity": "critical" if feed_e2e_p99 >= 20.0 else "warning",
                "node": "control_plane",
                "title": "HTTP/1.1 + JSON Control-Plane Serialization Inflection",
                "detail": f"Cluster arrival ({total_arrival_qps * wl.burst_multiplier:.0f} QPS) crosses the 324 QPS JSON knee; Feed p99={feed_e2e_p99:.1f} ms.",
                "action": "Switch Control Plane protocol from HTTP/1.1+JSON to gRPC+Protobuf.",
            }
        )
    if is_pure_recsys and v2_ctx.gr_instances:
        gr_beam_ms_ref = {4: 106.0, 8: 101.0, 16: 163.0, 32: 295.0}
        for gid, gspec in v2_ctx.gr_instances.items():
            gts = list(rep4d.instance_gpu_types.get(gid) or [])
            avg_sp = (
                sum(v2_ctx.models.gpu_speed_factor(gt, "gr_sid") for gt in gts) / len(gts)
                if gts
                else v2_ctx.models.gpu_speed_factor(gspec.gpu_type, "gr_sid")
            )
            single_req_ms = (
                gr_beam_ms_ref.get(int(gspec.beam_width), 163.0)
                * v2_ctx.models.predict_gr_arch_multiplier(gspec, batch_requests=1)
                / max(avg_sp, 0.25)
            )
            bs_max = max(1, int(getattr(gspec, "max_batch_size", 1)))
            batch_ms = (
                gr_beam_ms_ref.get(int(gspec.beam_width), 163.0)
                * v2_ctx.models.predict_gr_arch_multiplier(gspec, batch_requests=bs_max)
                / max(avg_sp, 0.25)
            )
            est_cap_qps = (gspec.num_replicas * bs_max * 1000.0 / max(batch_ms, 1.0)) / max(gspec.traffic_fraction, 0.05)
            if single_req_ms > eff_pure_sla_ms and gspec.traffic_fraction >= 0.99:
                diagnostics.append(
                    {
                        "severity": "critical",
                        "node": gid,
                        "title": f"GR-OneRec Single-Request Floor ({single_req_ms:.0f} ms) > SLA ({eff_pure_sla_ms:.0f} ms) → Goodput = 0",
                        "detail": (
                            f"Even with unlimited GPUs & zero queue, 1× GR-SID (beam={gspec.beam_width}) takes ~{single_req_ms:.0f} ms "
                            f"which exceeds the {eff_pure_sla_ms:.0f} ms RecSys SLA, causing 0% SLO attainment (Goodput=0)."
                        ),
                        "action": (
                            f"Raise RecSys E2E p99 SLA >= {int(single_req_ms * 1.35)} ms, switch GR to RTX 4090 / A100, "
                            f"lower beam to 8/4, set GR Traffic Fraction < 100%, or add Soft Timeout."
                        ),
                    }
                )
            elif total_arrival_qps > est_cap_qps * 0.95:
                needed_gpus = int(math.ceil(total_arrival_qps * gspec.traffic_fraction * single_req_ms / 1000.0))
                diagnostics.append(
                    {
                        "severity": "critical",
                        "node": gid,
                        "title": f"GR-OneRec Throughput Deficit ({est_cap_qps:.1f} QPS cap vs {total_arrival_qps:.0f} QPS arrival)",
                        "detail": (
                            f"With {gspec.num_replicas} GPU(s) @ beam={gspec.beam_width} ({1000.0 / single_req_ms:.1f} QPS/GPU) and "
                            f"{int(gspec.traffic_fraction * 100)}% traffic, GR saturates at {est_cap_qps:.1f} QPS (needs ~{needed_gpus} GPUs at 100% traffic)."
                        ),
                        "action": (
                            f"Lower GR Traffic Fraction (e.g. 10%-20%), add GPU nodes + scale GR to >={needed_gpus} GPUs, "
                            f"or move GR onto faster RTX 4090 / A100 GPUs."
                        ),
                    }
                )
    if not diagnostics:
        diagnostics.append(
            {
                "severity": "healthy",
                "node": "control_plane",
                "title": "All 4D Physical Nodes & Performance SLAs Healthy",
                "detail": (
                    f"{'Pure RecSys' if is_pure_recsys else 'Dual-Mode'} p99={lc_e2e_p99:.1f}ms, "
                    f"Nodes={fp['num_gpu_nodes']}G+{fp['num_cpu_nodes']}C, NIC={nic_util * 100:.1f}%."
                ),
                "action": "All physical nodes are free of local OOM and within SLA thresholds.",
            }
        )

    topology_yaml = yaml.safe_dump(
        {
            "version": "3.0",
            "mode": "pure_recsys" if is_pure_recsys else "agentic_dual_mode",
            "cluster_mode": cand.cluster_mode,
            "hardware": eff_bp.hardware.model_dump(),
            "orchestrator": {"cpu_cores": eff_bp.orch_cpu_cores, "serialization": cand.orchestrator_protocol},
            "small_llm_pool": {
                lid: {
                    "model_name": ls.model_name,
                    "num_replicas": ls.num_replicas,
                    "kv_policy": ls.kv_policy,
                    "physical_nodes": rep4d.instance_node_map.get(lid, []),
                }
                for lid, ls in v2_ctx.llm_instances.items()
            },
            "dlrm_instances": {
                did: {
                    "dp_replicas": ds.dp_replicas,
                    "mp_shards": ds.mp_shards,
                    "emb_table_gb": ds.emb_table_gb,
                    "emb_placement": rep4d.dlrm_effective_placements.get(did, ds.emb_placement),
                    "hbm_cache_gb": ds.hbm_cache_gb,
                    "hbm_cache_hit_rate": ds.hbm_cache_hit_rate,
                    "physical_nodes": rep4d.instance_node_map.get(did, []),
                }
                for did, ds in v2_ctx.dlrm_instances.items()
            },
            "ann_instances": {
                aid: {
                    "index_shards": a.index_shards,
                    "replica_groups": a.replica_groups,
                    "timeout_ms": a.timeout_ms,
                    "physical_nodes": rep4d.instance_node_map.get(aid, []),
                }
                for aid, a in v2_ctx.ann_instances.items()
            },
            "dag_stages": dag_info["pure_recsys_stages"] if is_pure_recsys else dag_info["lc_tool_stages"],
        },
        sort_keys=False,
    )

    sim_wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    resp = {
        "blueprint": eff_bp.model_dump(),
        "workload": wl.model_dump(),
        "kpis": {
            "is_pure_recsys": is_pure_recsys,
            "quality_enabled": quality_enabled,
            "quality_mode": quality_mode,
            "quality_metric_name": quality_metric_name,
            "quality_score": quality_score,
            "lc_goodput_qps": round(lc_goodput, 3),
            "lc_slo_attainment": round(lc_slo, 4),
            "lc_completed": lc_completed,
            "feed_completed": feed_completed,
            "lc_e2e_p50_ms": round(lc_e2e_p50, 1),
            "lc_e2e_p90_ms": round(lc_e2e_p90, 1),
            "lc_e2e_p99_ms": round(lc_e2e_p99, 1),
            "lc_ttft_p50_ms": round(lc_ttft_p50, 1),
            "lc_ttft_p99_ms": round(lc_ttft_p99, 1),
            "feed_e2e_p50_ms": round(feed_e2e_p50, 2),
            "feed_e2e_p99_ms": round(feed_e2e_p99, 2),
            "feed_cache_hit_rate": round(feed_hit_rate, 4),
            "feed_fallback_rate": round(feed_fallback_rate, 4),
            "timeout_degrade_rate": round(timeout_degrade_rate, 4),
            "timeout_fail_rate": round(timeout_fail_rate, 4),
            "timeout_degraded_count": timeout_degraded_count,
            "timeout_saved_mean_ms": round(timeout_saved_mean_ms, 2),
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
            "is_physically_feasible": rep4d.is_physically_feasible,
            "schedulable": rep4d.schedulable,
            "sim_wall_time_ms": sim_wall_ms,
            "trace_meta": trace_meta,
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
            "dlrm_effective_placements": rep4d.dlrm_effective_placements,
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
            "physical_nodes": [
                {**p.to_dict(), "nic_util_pct": round(nic_util * 100.0 if p.assigned_instances else 0.0, 1)}
                for p in rep4d.physical_nodes
            ],
            "instance_node_map": rep4d.instance_node_map,
            "instance_gpu_types": rep4d.instance_gpu_types,
            "heterogeneous_gpu_pool": rep4d.heterogeneous_gpu_pool,
            "local_node_oom": rep4d.local_node_oom,
            "is_physically_feasible": rep4d.is_physically_feasible,
            "fleet_mode": rep4d.fleet_mode,
            "schedulable": rep4d.schedulable,
            "resource_shortfalls": rep4d.resource_shortfalls,
            "cross_node_sharded_instances": rep4d.cross_node_sharded_instances,
        },
        "dag_validation": dag_info,
        "node_telemetry": node_telemetry,
        "diagnostics": diagnostics,
        "topology_yaml": topology_yaml,
    }
    resp["bottleneck_ranking"] = analyze_bottlenecks(resp, top_k=3)
    return resp


def _pct_delta(new_val: float, base_val: float) -> float:
    if abs(base_val) < 1e-6:
        return 0.0 if abs(new_val) < 1e-6 else 100.0
    return round((new_val - base_val) / abs(base_val) * 100.0, 2)


# ── FastAPI App Setup ─────────────────────────────────────────────────────────
app = FastAPI(
    title="RecAgentSim Visual Blueprint Studio API (v3.0)",
    version="3.0.0",
    description="Performance-First 4D Heterogeneous, Per-Node Placement & Typed Multi-Instance DAG Simulator.",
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
        "version": "3.0.0",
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


@app.get("/api/sample_trace")
def get_sample_trace(mode: Literal["pure_recsys", "dual_mode"] = "pure_recsys") -> Dict[str, Any]:
    """Return a built-in realistic production traffic trace (JSONL) for one-click replay."""
    content = generate_sample_production_trace_jsonl(mode=mode, duration_seconds=15.0, seed=2026)
    _, meta = parse_custom_trace_content(content, fmt="jsonl", trace_table=REGISTRY.get_trace_table())
    return {
        "name": f"sample_{mode}_15s.jsonl",
        "format": "jsonl",
        "content": content,
        "meta": meta,
    }


@app.post("/api/validate_dag")
def validate_dag_endpoint(req: ValidateDAGRequest) -> Dict[str, Any]:
    d_nodes = [
        DAGNodeSpec(
            id=n.id,
            kind=n.kind,
            label=n.label,
            enabled=n.enabled,
            node_group=n.node_group,
            physical_node_id=n.physical_node_id,
            timeout_ms=n.timeout_ms,
            on_timeout=n.on_timeout,
            params=dict(n.params or {}),
        )
        for n in req.nodes
    ]
    d_edges = [DAGEdgeSpec(id=e.id, source=e.source, target=e.target, edge_kind=e.edge_kind) for e in req.edges]
    val = validate_and_compile_dag(d_nodes, d_edges)
    return {
        "valid": val.valid,
        "errors": val.errors,
        "warnings": val.warnings,
        "lc_tool_stages": val.lc_tool_stages,
        "fallback_stages": val.fallback_stages,
        "is_pure_recsys": val.is_pure_recsys,
        "pure_recsys_stages": val.pure_recsys_stages,
        "llm_stages": val.llm_stages,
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
    """v3.0 4D Native Multi-Core Auto-Planner (supports both Agentic & 0-LLM Pure RecSys modes).

    Jointly searches GPU/CPU node counts, DLRM R x S / emb_placement / Hybrid HBM Cache,
    ANN S x R, and (in Agentic mode) N_llm : N_gr splits, routing, beam width & Early Exit,
    strictly filtering out physically infeasible (single-node HBM/DRAM/CPU OOM or NIC saturated) topologies.
    """
    t0 = time.perf_counter()
    import math

    is_pure_recsys = req.mode == "pure_recsys" or req.target_lc_qps <= 0.0
    budget = req.total_gpu_budget
    usable_hbm = max(4.0, float(req.gpu_hbm_gb) - 2.5)
    min_hbm_shards = max(1, math.ceil(req.emb_table_gb / usable_hbm))

    # Resolve optional QualityProfile (defaults to builtin_ml1m ONLY when user explicitly optimizes utility_weighted_goodput)
    if req.quality_profile is not None:
        qp_model = req.quality_profile
    elif (not is_pure_recsys) and req.optimize_for == "utility_weighted_goodput":
        qp_model = QualityProfileModel(enabled=True, mode="builtin_ml1m", metric_name="Hit@10")
    else:
        qp_model = QualityProfileModel(enabled=False, mode="none")

    candidates: List[Tuple[Dict[str, Any], BlueprintConfig]] = []

    def _hw_dict(n_cpu_nodes: int) -> Dict[str, Any]:
        return {
            "gpu_type": "V100S-32GB",
            "gpus_per_node": req.gpus_per_node,
            "gpu_hbm_gb": req.gpu_hbm_gb,
            "gpu_node_cpu_cores": 64,
            "gpu_node_host_dram_gb": req.gpu_node_host_dram_gb,
            "pcie_agg_bw_gbps": 64.0 if req.intra_node_interconnect != "pcie_gen3" else 36.0,
            "intra_node_interconnect": req.intra_node_interconnect,
            "gpu_node_nic_gbps": req.nic_gbps,
            "num_cpu_nodes": n_cpu_nodes,
            "cpu_node_cores": 64,
            "cpu_node_ram_gb": 256.0,
            "cpu_node_nic_gbps": req.nic_gbps,
        }

    if is_pure_recsys:
        # Pure RecSys 4D Search: DLRM (R x S, placement, HBM cache) x ANN (S x R) x CPU nodes
        dlrm_opts: List[Tuple[int, int, str, float, float, str]] = []
        # 1) Sharded GPU HBM options (within GPU budget)
        for s_sh in sorted({min_hbm_shards, min(16, min_hbm_shards * 2)}):
            for r_rep in (1, 2, 4):
                if r_rep * s_sh <= budget:
                    dlrm_opts.append((r_rep, s_sh, "gpu_hbm", 0.0, 0.0, f"HBM R{r_rep}xS{s_sh}"))
        # 2) Host DRAM (with & without Hybrid HBM Cache)
        for r_rep in (1, 2, 4):
            if r_rep <= budget:
                dlrm_opts.append((r_rep, 1, "host_dram", 0.0, 0.0, f"DRAM R{r_rep}"))
                if req.allow_hybrid_cache and usable_hbm >= 8.0:
                    c_gb = min(16.0, round(usable_hbm * 0.55, 1))
                    dlrm_opts.append((r_rep, 1, "host_dram", c_gb, 0.90, f"Hybrid({c_gb:.0f}G@90%) R{r_rep}"))
        # 3) Remote PS + Hybrid HBM Cache
        for r_rep in (1, 2):
            if r_rep <= budget:
                c_gb = min(16.0, round(usable_hbm * 0.55, 1)) if req.allow_hybrid_cache else 0.0
                c_hr = 0.90 if c_gb > 0 else 0.0
                dlrm_opts.append((r_rep, 1, "remote_ps", c_gb, c_hr, f"RemotePS{'+Cache' if c_gb > 0 else ''} R{r_rep}"))

        ann_opts = [(1, 2), (2, 2), (1, 4)]
        cpu_node_opts = sorted({1, min(req.max_cpu_nodes, 2), min(req.max_cpu_nodes, 3)})

        for (d_r, d_s, pl, c_gb, c_hr, pl_tag) in dlrm_opts[:8]:
            for (a_s, a_r) in ann_opts[:2]:
                n_cpu = min(req.max_cpu_nodes, max(1, math.ceil((a_s * a_r * 8 + 16) / 64.0)))
                if pl == "remote_ps":
                    n_cpu = min(req.max_cpu_nodes, max(n_cpu, math.ceil((req.emb_table_gb + 64.0) / 240.0)))
                hw_d = _hw_dict(n_cpu)
                dlrm_d = {
                    "dp_replicas": d_r,
                    "mp_shards": d_s,
                    "emb_table_gb": req.emb_table_gb,
                    "emb_dim": 64,
                    "num_sparse_fields": 64,
                    "mlp_size": "med",
                    "k_candidates": 100,
                    "emb_placement": pl,
                    "hbm_cache_gb": c_gb,
                    "hbm_cache_hit_rate": c_hr,
                    "max_batch_size": 32,
                    "cpu_cores_per_replica": 4,
                    "node_group": "gpu_pool",
                }
                ann_d = {
                    "index_shards": a_s,
                    "replica_groups": a_r,
                    "cpu_cores_per_shard": 8,
                    "ram_gb_per_replica_group": 8.0,
                    "catalog_million": 1.0,
                    "node_group": "cpu_pool",
                }
                bp = BlueprintConfig(
                    name=f"PureRec {pl_tag} · ANN S{a_s}xR{a_r} · {n_cpu}C",
                    cluster_mode="dual_mode_shared",
                    num_llm_replicas=0,
                    num_dlrm_replicas=d_r,
                    num_gr_replicas=0,
                    num_ann_replicas=a_r,
                    cpu_nodes=n_cpu,
                    gr_enabled=False,
                    routing_policy="ann_only",
                    orchestrator_protocol="grpc",
                    hardware=ClusterHardwareModel(**{k: v for k, v in hw_d.items() if k != "gpu_type"}),
                    dlrm_v2=DLRMV2Model(**{k: v for k, v in dlrm_d.items() if k != "max_batch_size"}),
                    ann_v2=ANNV2Model(**ann_d),
                    quality_profile=qp_model,
                )
                dn, de = build_default_dag_for_blueprint(bp)
                bp = bp.model_copy(update={"dag_nodes": dn, "dag_edges": de})
                v3_spec = {
                    "is_pure_recsys": True,
                    "hardware": hw_d,
                    "dlrm": dlrm_d,
                    "ann": ann_d,
                    "num_llm_replicas": 0,
                    "num_gr_replicas": 0,
                    "gr_enabled": False,
                    "orchestrator_protocol": "grpc",
                    "quality_profile": qp_model.model_dump(),
                }
                candidates.append((v3_spec, bp))
    else:
        # Agentic 4D Search: joint N_llm : N_gr : (DLRM R x S + placement/cache) + CPU nodes
        if budget < 4:
            raise HTTPException(status_code=400, detail="total_gpu_budget must be at least 4 GPUs in agentic mode.")

        # Choose physically sensible DLRM options given emb_table_gb & budget
        dlrm_configs: List[Tuple[int, int, str, float, float, str]] = []
        if min_hbm_shards <= max(1, budget // 4):
            d_r = 1 if (budget <= 8 or min_hbm_shards >= 2) else 2
            if d_r * min_hbm_shards <= budget - 2:
                dlrm_configs.append((d_r, min_hbm_shards, "gpu_hbm", 0.0, 0.0, f"HBM S{min_hbm_shards}"))
        if not dlrm_configs or req.emb_table_gb > usable_hbm:
            d_r = 1 if budget <= 8 else 2
            if req.allow_hybrid_cache and usable_hbm >= 8.0:
                c_gb = min(16.0, round(usable_hbm * 0.50, 1))
                dlrm_configs.append((d_r, 1, "host_dram", c_gb, 0.90, f"Hybrid {c_gb:.0f}G"))
            else:
                dlrm_configs.append((d_r, 1, "host_dram", 0.0, 0.0, "DRAM"))

        ee_options: List[Optional[int]] = [2, None] if req.allow_early_exit else [None]
        n_cpu = min(req.max_cpu_nodes, max(2, budget // 8))
        hw_d = _hw_dict(n_cpu)
        ann_d = {
            "index_shards": 1,
            "replica_groups": max(2, budget // 8),
            "cpu_cores_per_shard": 8,
            "ram_gb_per_replica_group": 4.0,
            "catalog_million": 1.0,
            "node_group": "cpu_pool",
        }

        for (d_r, d_s, pl, c_gb, c_hr, pl_tag) in dlrm_configs[:2]:
            dlrm_gpus = d_r * d_s
            rem = budget - dlrm_gpus
            if rem < 2:
                continue
            dlrm_d = {
                "dp_replicas": d_r,
                "mp_shards": d_s,
                "emb_table_gb": req.emb_table_gb,
                "emb_dim": 64,
                "num_sparse_fields": 26,
                "mlp_size": "med",
                "k_candidates": 100,
                "emb_placement": pl,
                "hbm_cache_gb": c_gb,
                "hbm_cache_hit_rate": c_hr,
                "max_batch_size": 32,
                "cpu_cores_per_replica": 4,
                "node_group": "gpu_pool",
            }
            for ee in ee_options:
                bp = BlueprintConfig(
                    name=f"{budget}G ANN-Only ({rem}L+0G+{dlrm_gpus}D {pl_tag}){' +EE2' if ee == 2 else ''}",
                    cluster_mode="dual_mode_shared",
                    llm_model=req.llm_model,
                    num_llm_replicas=rem,
                    num_dlrm_replicas=d_r,
                    num_gr_replicas=0,
                    num_ann_replicas=ann_d["replica_groups"],
                    cpu_nodes=n_cpu,
                    gr_enabled=False,
                    routing_policy="ann_only",
                    gr_beam_width=16,
                    kv_policy="dram_offload",
                    early_exit_turn_cap=ee,
                    orchestrator_protocol="grpc",
                    enable_staleness_expiry=True,
                    hardware=ClusterHardwareModel(**{k: v for k, v in hw_d.items() if k != "gpu_type"}),
                    dlrm_v2=DLRMV2Model(**{k: v for k, v in dlrm_d.items() if k != "max_batch_size"}),
                    ann_v2=ANNV2Model(**ann_d),
                    quality_profile=qp_model,
                )
                dn, de = build_default_dag_for_blueprint(bp)
                bp = bp.model_copy(update={"dag_nodes": dn, "dag_edges": de})
                candidates.append(
                    (
                        {
                            "is_pure_recsys": False,
                            "llm_model": req.llm_model,
                            "hardware": hw_d,
                            "dlrm": dlrm_d,
                            "ann": ann_d,
                            "num_llm_replicas": rem,
                            "num_gr_replicas": 0,
                            "gr_enabled": False,
                            "routing_policy": "ann_only",
                            "gr_beam_width": 16,
                            "kv_policy": "dram_offload",
                            "early_exit_turn_cap": ee,
                            "orchestrator_protocol": "grpc",
                            "quality_profile": qp_model.model_dump(),
                        },
                        bp,
                    )
                )

            gr_shares = sorted({max(1, round(rem * f)) for f in (0.15, 0.25, 0.35) if rem - max(1, round(rem * f)) >= 1})
            for n_gr in gr_shares:
                n_llm = rem - n_gr
                for routing in ("adaptive", "gr_only"):
                    for bw in (8, 16):
                        for ee in ee_options:
                            bp = BlueprintConfig(
                                name=f"{budget}G {'GR' if routing == 'gr_only' else 'Hybrid'} B{bw} ({n_llm}L+{n_gr}G+{dlrm_gpus}D {pl_tag}){' +EE2' if ee == 2 else ''}",
                                cluster_mode="dual_mode_shared",
                                llm_model=req.llm_model,
                                num_llm_replicas=n_llm,
                                num_dlrm_replicas=d_r,
                                num_gr_replicas=n_gr,
                                num_ann_replicas=ann_d["replica_groups"],
                                cpu_nodes=n_cpu,
                                gr_enabled=True,
                                routing_policy=routing,
                                adaptive_gr_fraction=0.50,
                                gr_beam_width=bw,
                                kv_policy="dram_offload",
                                early_exit_turn_cap=ee,
                                orchestrator_protocol="grpc",
                                enable_staleness_expiry=True,
                                hardware=ClusterHardwareModel(**{k: v for k, v in hw_d.items() if k != "gpu_type"}),
                                dlrm_v2=DLRMV2Model(**{k: v for k, v in dlrm_d.items() if k != "max_batch_size"}),
                                ann_v2=ANNV2Model(**ann_d),
                                quality_profile=qp_model,
                            )
                            dn, de = build_default_dag_for_blueprint(bp)
                            bp = bp.model_copy(update={"dag_nodes": dn, "dag_edges": de})
                            candidates.append(
                                (
                                    {
                                        "is_pure_recsys": False,
                                        "llm_model": req.llm_model,
                                        "hardware": hw_d,
                                        "dlrm": dlrm_d,
                                        "ann": ann_d,
                                        "num_llm_replicas": n_llm,
                                        "num_gr_replicas": n_gr,
                                        "gr_enabled": True,
                                        "routing_policy": routing,
                                        "adaptive_gr_fraction": 0.50,
                                        "gr_beam_width": bw,
                                        "kv_policy": "dram_offload",
                                        "early_exit_turn_cap": ee,
                                        "orchestrator_protocol": "grpc",
                                        "quality_profile": qp_model.model_dump(),
                                    },
                                    bp,
                                )
                            )

    if not candidates:
        raise HTTPException(status_code=400, detail="No candidate topologies fit within the specified GPU budget.")

    sla = SLAConstraints(
        lc_e2e_p99_ms=req.sla_lc_e2e_p99_ms,
        lc_ttft_p99_ms=req.sla_lc_ttft_p99_ms,
        feed_e2e_p99_ms=req.sla_feed_e2e_p99_ms,
        min_lc_slo_attainment=0.90,
    )
    tasks = [
        {
            "v3_spec": v3_spec,
            "lc_qps": 0.0 if is_pure_recsys else req.target_lc_qps,
            "feed_qps": req.target_feed_qps,
            "duration_seconds": req.duration_seconds,
            "warmup_seconds": min(4.0, req.duration_seconds * 0.25),
            "sla": sla,
            "seed": 42,
            "extra_meta": {"blueprint_idx": idx},
        }
        for idx, (v3_spec, _) in enumerate(candidates)
    ]

    workers = min(8, max(1, os.cpu_count() or 4), len(tasks))
    planner = RecAutoPlanner(profile_dir=PROFILE_DIR, trace_parquet=TRACE_PARQUET, num_workers=workers)
    df = planner.evaluate_v3_4d_grid(tasks)

    feasible_count = int(df["is_physically_feasible"].sum()) if "is_physically_feasible" in df.columns else len(df)
    infeasible_count = len(df) - feasible_count

    # Strict 4D feasibility filter before ranking (fallback to all only if zero feasible)
    rank_df = df[df["is_physically_feasible"]].copy() if feasible_count > 0 else df.copy()

    if req.optimize_for == "min_cost":
        rank_df = rank_df.sort_values(
            ["meets_all_sla", "cost_per_1k_lc_usd", "hourly_cost_usd", "lc_e2e_p99_ms"],
            ascending=[False, True, True, True],
        )
    elif req.optimize_for == "min_p99":
        rank_df = rank_df.sort_values(
            ["meets_all_sla", "lc_e2e_p99_ms", "hourly_cost_usd"],
            ascending=[False, True, True],
        )
    elif req.optimize_for == "utility_weighted_goodput" and qp_model.enabled:
        rank_df = rank_df.sort_values(
            ["meets_all_sla", "utility_weighted_goodput", "lc_e2e_p99_ms"],
            ascending=[False, False, True],
        )
    else:
        rank_df = rank_df.sort_values(
            ["meets_all_sla", "goodput_per_dollar", "lc_e2e_p99_ms"],
            ascending=[False, False, True],
        )

    ranked = []
    for _, row in rank_df.head(8).iterrows():
        bp_idx = int(row["blueprint_idx"])
        bp_obj = candidates[bp_idx][1]
        alloc_str = (
            f"0L : 0G : {int(row['num_dlrm_gpus'])}D ({int(row['dlrm_r'])}x{int(row['dlrm_s'])})"
            if is_pure_recsys
            else f"{int(row['num_llm_replicas'])}L : {int(row['num_gr_replicas'])}G : {int(row['num_dlrm_gpus'])}D"
        )
        ranked.append(
            {
                "name": bp_obj.name,
                "is_pure_recsys": is_pure_recsys,
                "is_physically_feasible": bool(row["is_physically_feasible"]),
                "meets_all_sla": bool(row["meets_all_sla"]),
                "allocation": alloc_str,
                "nodes": f"{int(row['num_gpu_nodes'])}G + {int(row['num_cpu_nodes'])}C",
                "dlrm_config": f"R{int(row['dlrm_r'])}×S{int(row['dlrm_s'])} {row['dlrm_placement']}" + (f"+{row['dlrm_hbm_cache_gb']:.0f}G" if float(row["dlrm_hbm_cache_gb"]) > 0 else ""),
                "ann_config": f"S{int(row['ann_s'])}×R{int(row['ann_r'])}",
                "gr_enabled": bool(row["gr_enabled"]),
                "routing_policy": str(row["routing_policy"]),
                "gr_beam_width": int(row["gr_beam_width"]),
                "early_exit_turn_cap": None if pd.isna(row["early_exit_turn_cap"]) else int(row["early_exit_turn_cap"]),
                "hourly_cost_usd": round(float(row["hourly_cost_usd"]), 2),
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
        "mode": "pure_recsys" if is_pure_recsys else "agentic",
        "evaluated_candidates": len(candidates),
        "feasible_candidates": feasible_count,
        "filtered_infeasible": infeasible_count,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "optimize_for": req.optimize_for,
        "quality_enabled": qp_model.enabled,
        "recommended": ranked[0] if ranked else None,
        "top_candidates": ranked,
    }


def _run_sim_from_dicts(bp_dict: Dict[str, Any], wl_dict: Dict[str, Any]) -> Dict[str, Any]:
    bp_obj = BlueprintConfig.model_validate(bp_dict)
    wl_obj = WorkloadConfig.model_validate(wl_dict)
    return _run_blueprint_simulation(bp_obj, wl_obj)


# ── Async Job Manager for Live Progress, Remaining Steps & ETA ────────────────
_ASYNC_JOBS_LOCK = threading.Lock()
_ASYNC_JOBS: Dict[str, Dict[str, Any]] = {}
_ASYNC_EXEC = ThreadPoolExecutor(max_workers=4)


def _prune_old_jobs() -> None:
    if len(_ASYNC_JOBS) <= 40:
        return
    ordered = sorted(_ASYNC_JOBS.items(), key=lambda kv: kv[1].get("created_at", 0.0))
    for jid, _ in ordered[:-25]:
        _ASYNC_JOBS.pop(jid, None)


def _estimate_sim_ms(bp: BlueprintConfig, wl: WorkloadConfig) -> float:
    has_llm = any(n.kind == "small_llm_pool" and n.enabled for n in (bp.dag_nodes or [])) or (
        not bp.dag_nodes and bp.num_llm_replicas > 0
    )
    est_events = max(50.0, (wl.lc_qps + wl.feed_qps) * wl.duration_seconds)
    # Empirical pure-CPU DES wall-time rate (~1.2ms/LC-session with LLM, ~0.25ms/req in 0-LLM)
    per_ev = 1.4 if has_llm else 0.25
    return round(max(450.0, min(60000.0, 280.0 + est_events * per_ev)), 0)


@app.post("/api/simulate_async")
def simulate_async(req: SimulateRequest) -> Dict[str, Any]:
    job_id = f"sim_{uuid.uuid4().hex[:10]}"
    est_ms = _estimate_sim_ms(req.blueprint, req.workload)
    t_start = time.perf_counter()
    with _ASYNC_JOBS_LOCK:
        _prune_old_jobs()
        _ASYNC_JOBS[job_id] = {
            "job_id": job_id,
            "kind": "simulate",
            "status": "running",
            "phase": "Running Discrete-Event Simulation...",
            "completed_steps": 0,
            "total_steps": 3,
            "remaining_steps": 3,
            "progress_pct": 8.0,
            "created_at": t_start,
            "elapsed_ms": 0.0,
            "eta_ms": est_ms,
            "estimated_total_ms": est_ms,
            "result": None,
            "error": None,
        }

    def _worker() -> None:
        try:
            with _ASYNC_JOBS_LOCK:
                _ASYNC_JOBS[job_id]["phase"] = "Compiling 4D fleet & generating arrival trace"
                _ASYNC_JOBS[job_id]["completed_steps"] = 1
                _ASYNC_JOBS[job_id]["remaining_steps"] = 2
                _ASYNC_JOBS[job_id]["progress_pct"] = 22.0
            res = _run_blueprint_simulation(req.blueprint, req.workload)
            elapsed = (time.perf_counter() - t_start) * 1000.0
            with _ASYNC_JOBS_LOCK:
                _ASYNC_JOBS[job_id].update(
                    {
                        "status": "done",
                        "phase": "Completed",
                        "completed_steps": 3,
                        "remaining_steps": 0,
                        "progress_pct": 100.0,
                        "elapsed_ms": round(elapsed, 0),
                        "eta_ms": 0.0,
                        "result": res,
                    }
                )
        except Exception as exc:
            with _ASYNC_JOBS_LOCK:
                _ASYNC_JOBS[job_id].update({"status": "error", "error": str(exc), "eta_ms": 0.0})

    _ASYNC_EXEC.submit(_worker)
    return {"job_id": job_id, "estimated_total_ms": est_ms}


@app.post("/api/capacity_probe_async")
def capacity_probe_async(req: CapacityProbeRequest) -> Dict[str, Any]:
    job_id = f"probe_{uuid.uuid4().hex[:10]}"
    t_start = time.perf_counter()
    bp_dict = req.blueprint.model_dump()
    wl_dict = req.workload.model_dump()
    with _ASYNC_JOBS_LOCK:
        _prune_old_jobs()
        _ASYNC_JOBS[job_id] = {
            "job_id": job_id,
            "kind": "capacity_probe",
            "status": "running",
            "phase": "Initializing parallel capacity probe...",
            "completed_steps": 0,
            "total_steps": 8,
            "remaining_steps": 8,
            "progress_pct": 4.0,
            "created_at": t_start,
            "elapsed_ms": 0.0,
            "eta_ms": 5000.0,
            "latest_qps": None,
            "latest_p99_ms": None,
            "result": None,
            "error": None,
        }

    def _on_progress(info: Dict[str, Any]) -> None:
        with _ASYNC_JOBS_LOCK:
            if job_id in _ASYNC_JOBS and _ASYNC_JOBS[job_id]["status"] == "running":
                _ASYNC_JOBS[job_id].update(info)

    def _worker() -> None:
        try:
            res = run_capacity_probe(
                blueprint_dict=bp_dict,
                workload_dict=wl_dict,
                run_sim_fn=_run_sim_from_dicts,
                probe_duration_s=req.probe_duration_s,
                max_scale_multiplier=req.max_scale_multiplier,
                progress_cb=_on_progress,
            )
            elapsed = (time.perf_counter() - t_start) * 1000.0
            with _ASYNC_JOBS_LOCK:
                _ASYNC_JOBS[job_id].update(
                    {
                        "status": "done",
                        "phase": "Completed",
                        "remaining_steps": 0,
                        "progress_pct": 100.0,
                        "elapsed_ms": round(elapsed, 0),
                        "eta_ms": 0.0,
                        "result": res,
                    }
                )
        except Exception as exc:
            with _ASYNC_JOBS_LOCK:
                _ASYNC_JOBS[job_id].update({"status": "error", "error": str(exc), "eta_ms": 0.0})

    _ASYNC_EXEC.submit(_worker)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    with _ASYNC_JOBS_LOCK:
        job = _ASYNC_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        snap = dict(job)
    # Smooth elapsed & ETA interpolation for single-run simulate jobs while in flight
    if snap["status"] == "running":
        elapsed_ms = (time.perf_counter() - float(snap.get("created_at", time.perf_counter()))) * 1000.0
        snap["elapsed_ms"] = round(elapsed_ms, 0)
        if snap["kind"] == "simulate":
            est_tot = max(500.0, float(snap.get("estimated_total_ms", 2000.0)))
            ratio = min(0.94, elapsed_ms / est_tot)
            snap["progress_pct"] = round(max(float(snap["progress_pct"]), ratio * 100.0), 1)
            snap["eta_ms"] = round(max(150.0, est_tot - elapsed_ms), 0)
    snap.pop("created_at", None)
    return snap


@app.post("/api/capacity_probe")
def capacity_probe(req: CapacityProbeRequest) -> Dict[str, Any]:
    """Find Max Sustainable QPS, load-latency inflection curve, and Top-3 bottlenecks for any DAG."""
    return run_capacity_probe(
        blueprint_dict=req.blueprint.model_dump(),
        workload_dict=req.workload.model_dump(),
        run_sim_fn=_run_sim_from_dicts,
        probe_duration_s=req.probe_duration_s,
        max_scale_multiplier=req.max_scale_multiplier,
    )


@app.post("/api/right_size")
def right_size(req: RightSizeRequest) -> Dict[str, Any]:
    """Bottleneck-driven iterative right-sizing for the user's current arbitrary DAG -> Resource BOM Diff."""
    return run_right_size(
        blueprint_dict=req.blueprint.model_dump(),
        workload_dict=req.workload.model_dump(),
        run_sim_fn=_run_sim_from_dicts,
        target_lc_qps=req.target_lc_qps,
        target_feed_qps=req.target_feed_qps,
        sla_lc_e2e_p99_ms=req.sla_lc_e2e_p99_ms,
        sla_lc_ttft_p99_ms=req.sla_lc_ttft_p99_ms,
        sla_feed_e2e_p99_ms=req.sla_feed_e2e_p99_ms,
        max_gpu_nodes=req.max_gpu_nodes,
        max_cpu_nodes=req.max_cpu_nodes,
        max_hourly_usd=req.max_hourly_usd,
        max_steps=req.max_steps,
    )


# ── Single-Port Static SPA Mounting ───────────────────────────────────────────
if (STUDIO_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(STUDIO_DIST_DIR / "assets")), name="studio-assets")


@app.get("/", include_in_schema=False)
def serve_studio_index() -> Any:
    index_html = STUDIO_DIST_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html), headers={"Cache-Control": "no-cache"})
    return {
        "service": "RecAgentSim Visual Blueprint Studio API (v3.0)",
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
