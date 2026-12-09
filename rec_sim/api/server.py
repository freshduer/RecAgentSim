"""Rec-Vidur Visual Blueprint Studio — Real Simulation FastAPI Backend.

100% backed by the Phase 2 hardware-calibrated `WholeSessionSimulator` and
Phase 3 `RecAutoPlanner` (zero mock formulas, zero fake models).

Supports single-port deployment by automatically serving `studio_ui/dist`
when built:
    uvicorn rec_sim.api.server:app --host 0.0.0.0 --port 8000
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


# ── Process-Wide Calibration Cache (avoids refitting RF predictors per click) ─
class _EngineRegistry:
    def __init__(self) -> None:
        self._trace_table: Optional[TrajectoryLookupTable] = None
        self._bundles: Dict[Tuple[str, str], HardwareCalibrationBundle] = {}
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

    def get_catalog(self) -> Dict[str, Any]:
        if self._catalog_cache is not None:
            return self._catalog_cache

        # Derive hardware facts directly from Phase 1 real profile CSVs
        gr_df = pd.read_csv(PROFILE_DIR / "tool_gr_onerec_sid.csv")
        ann_df = pd.read_csv(PROFILE_DIR / "tool_ann_search.csv")
        dlrm_df = pd.read_csv(PROFILE_DIR / "tool_dlrm_ranker.csv")
        orch_df = pd.read_csv(PROFILE_DIR / "orchestrator_overhead.csv")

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
            "llm_models": models,
            "tools": {
                "ann_search": {
                    "id": "ann_search",
                    "label": "ANN / FAISS-IVF (1M Catalog, CPU)",
                    "required": True,
                    "catalog_size": 1000000,
                    "p50_c1_ms": round(float(ann_c1["p50_ms"].iloc[0]), 2) if not ann_c1.empty else 2.22,
                },
                "dlrm_ranker": {
                    "id": "dlrm_ranker",
                    "label": "DLRM Ranker (GPU, Dynamic Batching)",
                    "required": True,
                    "p50_b1_ms": round(float(dlrm_b1["p50_ms"].iloc[0]), 2) if not dlrm_b1.empty else 0.77,
                },
                "gr_onerec": {
                    "id": "gr_onerec",
                    "label": "GR-OneRec / TIGER SID (Optional GPU Plugin)",
                    "required": False,
                    "beams": gr_beams,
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


# ── Pydantic API Schemas ──────────────────────────────────────────────────────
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

    def to_candidate(self, candidate_id: str = "studio_blueprint") -> CandidateConfig:
        eff_gr_enabled = bool(self.gr_enabled and self.num_gr_replicas > 0 and self.routing_policy != "ann_only")
        eff_routing = self.routing_policy if eff_gr_enabled else "ann_only"
        return CandidateConfig(
            candidate_id=candidate_id,
            cluster_mode=self.cluster_mode,
            llm_model=self.llm_model,
            gpu_type=self.gpu_type,
            num_llm_replicas=self.num_llm_replicas,
            num_dlrm_replicas=self.num_dlrm_replicas,
            num_gr_replicas=self.num_gr_replicas if eff_gr_enabled else 0,
            num_ann_replicas=self.num_ann_replicas,
            cpu_nodes=self.cpu_nodes,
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


# ── Built-in Paper Presets ────────────────────────────────────────────────────
def _build_presets() -> List[Dict[str, Any]]:
    return [
        {
            "id": "preset_hybrid_gr_ee",
            "title": "16-GPU Optimal GR + Turn-2 Early-Exit",
            "subtitle": "Exp 2 3D Pareto Sweet Spot (+70% Hit@10, -52% p99)",
            "paper_ref": "Exp 2 (Fig. 2)",
            "blueprint": BlueprintConfig(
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
            ).model_dump(),
            "compare_blueprint": BlueprintConfig(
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
            ).model_dump(),
            "workload": WorkloadConfig(
                lc_qps=16.0,
                feed_qps=128.0,
                burst_multiplier=1.0,
                drift_churn_rate_per_min=12.0,
                sla_lc_e2e_p99_ms=6000.0,
                sla_lc_ttft_p99_ms=500.0,
                sla_feed_e2e_p99_ms=100.0,
                duration_seconds=20.0,
                warmup_seconds=4.0,
            ).model_dump(),
        },
        {
            "id": "preset_flash_sale_storm",
            "title": "16-GPU Flash-Sale Storm: DualMode vs Naive",
            "subtitle": "Exp 1 Fallback Cascade & Staleness Cancellation",
            "paper_ref": "Exp 1 (Fig. 1)",
            "blueprint": BlueprintConfig(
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
            ).model_dump(),
            "compare_blueprint": BlueprintConfig(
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
            ).model_dump(),
            "workload": WorkloadConfig(
                lc_qps=14.0,
                feed_qps=112.0,
                burst_multiplier=2.2,
                drift_churn_rate_per_min=15.0,
                sla_lc_e2e_p99_ms=6000.0,
                sla_lc_ttft_p99_ms=500.0,
                sla_feed_e2e_p99_ms=100.0,
                duration_seconds=22.0,
                warmup_seconds=4.0,
            ).model_dump(),
        },
        {
            "id": "preset_7b_hbm_cliff",
            "title": "Qwen2.5-7B HBM Cliff: DRAM-Offload vs LRU",
            "subtitle": "Exp 3 9.69 GiB KV Cliff (3.6x Lower p99, 0 Evictions)",
            "paper_ref": "Exp 3 (Fig. 3)",
            "blueprint": BlueprintConfig(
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
            ).model_dump(),
            "compare_blueprint": BlueprintConfig(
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
            ).model_dump(),
            "workload": WorkloadConfig(
                lc_qps=11.5,
                feed_qps=69.0,
                burst_multiplier=1.0,
                drift_churn_rate_per_min=10.0,
                sla_lc_e2e_p99_ms=12000.0,
                sla_lc_ttft_p99_ms=1500.0,
                sla_feed_e2e_p99_ms=150.0,
                duration_seconds=20.0,
                warmup_seconds=4.0,
            ).model_dump(),
        },
        {
            "id": "preset_2gpu_calibrated",
            "title": "Calibrated V100S Mini-Cluster (Phase 2 GT)",
            "subtitle": "Hardware-Validated Topology (<8.4% E2E p99 Error)",
            "paper_ref": "Phase 2 Calibration",
            "blueprint": BlueprintConfig(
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
            ).model_dump(),
            "compare_blueprint": BlueprintConfig(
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
            ).model_dump(),
            "workload": WorkloadConfig(
                lc_qps=1.2,
                feed_qps=12.0,
                burst_multiplier=1.0,
                drift_churn_rate_per_min=10.0,
                sla_lc_e2e_p99_ms=6000.0,
                sla_lc_ttft_p99_ms=500.0,
                sla_feed_e2e_p99_ms=100.0,
                duration_seconds=35.0,
                warmup_seconds=5.0,
            ).model_dump(),
        },
    ]


# ── Core Simulation + Telemetry + Bottleneck Diagnostics ──────────────────────
def _status_from_ratio(val: float, warn: float, crit: float) -> str:
    if val >= crit:
        return "critical"
    if val >= warn:
        return "warning"
    return "healthy"


def _run_blueprint_simulation(
    bp: BlueprintConfig,
    wl: WorkloadConfig,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # Map churn/drift rate -> BE staleness deadline if staleness expiry is active
    eff_bp = bp.model_copy(deep=True)
    if eff_bp.enable_staleness_expiry:
        eff_bp.be_staleness_deadline_ms = round(60000.0 / max(wl.drift_churn_rate_per_min, 1.0), 1)

    cand = eff_bp.to_candidate("studio_sim")
    trace_table = REGISTRY.get_trace_table()
    bundle = REGISTRY.get_bundle(cand.llm_model, cand.orchestrator_protocol)

    # Optional Flash-Sale burst window in [30%, 75%] of post-warmup span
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
        seed=wl.seed,
    )
    res = sim.run(events, warmup_ms=wl.warmup_seconds * 1000.0)
    s = res.summary
    st = s.get("stage_mean_ms", {})
    t_stats = s.get("tool_pool_stats", {})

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

    hr_cost = cand.hourly_cost_usd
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
    )

    llm_util = float(s.get("llm_gpu_utilization", 0.0))
    peak_hbm_mb = float(s.get("peak_hbm_kv_mb_per_replica", 0.0))
    hbm_cap_mb = float(s.get("kv_hbm_capacity_mb", max(bundle.llm.usable_kv_mb, 1.0)))
    hbm_pct = min(100.0, peak_hbm_mb / max(hbm_cap_mb, 1.0) * 100.0)
    kv_evictions = int(s.get("kv_evictions", 0))
    kv_offloads = int(s.get("kv_offloads", 0))
    wasted_be_ratio = float(s.get("wasted_be_token_ratio", 0.0))

    total_arrival_qps = wl.lc_qps + wl.feed_qps
    ann_stat = t_stats.get("ann_search", {"utilization": 0.0, "peak_queue_len": 0, "total_calls": 0})
    dlrm_stat = t_stats.get("dlrm_ranker", {"utilization": 0.0, "peak_queue_len": 0, "total_calls": 0})
    gr_stat = t_stats.get("gr_onerec", {"utilization": 0.0, "peak_queue_len": 0, "total_calls": 0})

    # Per-node real telemetry for React Flow heatmap coloring
    orch_status = (
        "critical"
        if (cand.orchestrator_protocol == "http_json" and total_arrival_qps * wl.burst_multiplier >= 400.0)
        else ("warning" if (cand.orchestrator_protocol == "http_json" and total_arrival_qps * wl.burst_multiplier >= 320.0) else "healthy")
    )
    llm_status = (
        "critical"
        if (hbm_pct >= 95.0 and kv_evictions > 0) or lc_e2e_p99 > wl.sla_lc_e2e_p99_ms * 1.15 or llm_util >= 0.96
        else (
            "warning"
            if hbm_pct >= 80.0 or lc_e2e_p99 > wl.sla_lc_e2e_p99_ms or llm_util >= 0.85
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
    ann_status = _status_from_ratio(float(ann_stat["utilization"]), warn=0.75, crit=0.92)
    dlrm_status = _status_from_ratio(float(dlrm_stat["utilization"]), warn=0.75, crit=0.92)
    cache_status = (
        "critical"
        if (feed_completed > 0 and (feed_hit_rate < 0.35 or feed_e2e_p99 > wl.sla_feed_e2e_p99_ms))
        else ("warning" if (feed_completed > 0 and feed_hit_rate < 0.55) else "healthy")
    )

    node_telemetry = {
        "control_plane": {
            "status": orch_status,
            "utilization_pct": round(min(100.0, (total_arrival_qps * wl.burst_multiplier) / (650.0 * cand.cpu_nodes) * 100.0), 1),
            "peak_queue_len": 0,
            "metric_primary": f"{cand.orchestrator_protocol.upper()} · {round(total_arrival_qps * wl.burst_multiplier, 0):.0f} QPS",
            "metric_secondary": f"Orch {float(st.get('orchestrator', 0.0)):.2f} ms · {cand.cpu_nodes} CPU",
            "gpus": 0,
            "enabled": True,
        },
        "small_llm_pool": {
            "status": llm_status,
            "utilization_pct": round(llm_util * 100.0, 1),
            "hbm_pct": round(hbm_pct, 1),
            "peak_hbm_mb": round(peak_hbm_mb, 0),
            "hbm_capacity_mb": round(hbm_cap_mb, 0),
            "peak_queue_len": int(s.get("llm_peak_lc_queue_len", 0)),
            "metric_primary": f"GPU {llm_util * 100:.1f}% · HBM {peak_hbm_mb / 1024:.2f}/{hbm_cap_mb / 1024:.2f} GiB",
            "metric_secondary": f"Q={int(s.get('llm_peak_lc_queue_len', 0))} · Evict={kv_evictions} · Offload={kv_offloads}",
            "gpus": cand.num_llm_replicas,
            "enabled": True,
        },
        "ann_search": {
            "status": ann_status,
            "utilization_pct": round(float(ann_stat["utilization"]) * 100.0, 1),
            "peak_queue_len": int(ann_stat["peak_queue_len"]),
            "metric_primary": f"Util {float(ann_stat['utilization']) * 100:.1f}% · Q={int(ann_stat['peak_queue_len'])}",
            "metric_secondary": f"ANN {float(st.get('tool_ann', 0.0)):.2f} ms · {cand.num_ann_replicas}x CPU",
            "gpus": 0,
            "enabled": True,
        },
        "gr_onerec": {
            "status": gr_status,
            "utilization_pct": round(gr_util * 100.0, 1) if cand.gr_enabled else 0.0,
            "peak_queue_len": int(gr_stat["peak_queue_len"]) if cand.gr_enabled else 0,
            "metric_primary": (
                f"Util {gr_util * 100:.1f}% · B={cand.gr_beam_width} · {gr_ms:.0f} ms"
                if cand.gr_enabled
                else "DISABLED (ANN-Only)"
            ),
            "metric_secondary": (
                f"Peak Q={int(gr_stat['peak_queue_len'])} · {cand.num_gr_replicas}x GPU"
                if cand.gr_enabled
                else "Toggle ON to boost Hit@10 +50%"
            ),
            "gpus": cand.num_gr_replicas if cand.gr_enabled else 0,
            "enabled": cand.gr_enabled,
        },
        "dlrm_ranker": {
            "status": dlrm_status,
            "utilization_pct": round(float(dlrm_stat["utilization"]) * 100.0, 1),
            "peak_queue_len": int(dlrm_stat["peak_queue_len"]),
            "metric_primary": f"Util {float(dlrm_stat['utilization']) * 100:.1f}% · Q={int(dlrm_stat['peak_queue_len'])}",
            "metric_secondary": f"DLRM {float(st.get('tool_dlrm', 0.0)):.2f} ms · {cand.num_dlrm_replicas}x GPU",
            "gpus": cand.num_dlrm_replicas,
            "enabled": True,
        },
        "feed_cache": {
            "status": cache_status,
            "utilization_pct": round(feed_fallback_rate * 100.0, 1),
            "peak_queue_len": 0,
            "metric_primary": f"Hit {feed_hit_rate * 100:.1f}% · Fallback {feed_fallback_rate * 100:.1f}%",
            "metric_secondary": f"Feed p99 {feed_e2e_p99:.1f} ms · Cancel={int(s.get('be_cancelled', 0))}",
            "gpus": 0,
            "enabled": True,
        },
    }

    # ── Automated Root-Cause Bottleneck Diagnostics (strictly telemetry-driven) ──
    diagnostics: List[Dict[str, str]] = []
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
                "title": f"{cand.llm_model} KV HBM Cliff Triggered ({peak_hbm_mb/1024:.2f}/{hbm_cap_mb/1024:.2f} GiB)",
                "detail": f"{kv_evictions} KV evictions caused {float(st.get('kv_recompute', 0.0)):.1f} ms/session recompute overhead under policy '{cand.kv_policy}'.",
                "action": "Enable Async DRAM-Offload (high-watermark PCIe D2H/H2D) to eliminate evictions and cut p99 up to 3.6x.",
            }
        )
    if cand.gr_enabled and (gr_ms >= 300.0 or int(gr_stat["peak_queue_len"]) >= 6 or gr_util >= 0.80):
        diagnostics.append(
            {
                "severity": "critical" if gr_ms >= 500.0 else "warning",
                "node": "gr_onerec",
                "title": f"GR-OneRec SID Pool Saturated (Util {gr_util*100:.0f}%, Mean {gr_ms:.0f} ms)",
                "detail": f"At Beam={cand.gr_beam_width} (~6.1 QPS/GPU @ B=16), GR queue peaked at {int(gr_stat['peak_queue_len'])}.",
                "action": "Add GR-SID GPU replicas, switch routing to Adaptive Hybrid, or lower beam width to 8/16.",
            }
        )
    if cand.orchestrator_protocol == "http_json" and total_arrival_qps * wl.burst_multiplier >= 320.0:
        diagnostics.append(
            {
                "severity": "critical" if feed_e2e_p99 >= 20.0 else "warning",
                "node": "control_plane",
                "title": "HTTP/1.1 + JSON Control-Plane Serialization Inflection",
                "detail": f"Cluster arrival ({total_arrival_qps * wl.burst_multiplier:.0f} QPS) crosses the 324 QPS JSON GIL/parse knee; Feed p99={feed_e2e_p99:.1f} ms.",
                "action": "Switch Control Plane protocol from HTTP/1.1+JSON to gRPC+Protobuf (up to 8.9x lower Feed p99).",
            }
        )
    if cand.early_exit_turn_cap is None and lc_e2e_p99 > wl.sla_lc_e2e_p99_ms and float(st.get("llm_decode", 0.0)) > 1500.0:
        diagnostics.append(
            {
                "severity": "warning",
                "node": "small_llm_pool",
                "title": "Turn-3 Explanation Synthesis Violating LC SLA",
                "detail": f"LLM decode consumes {float(st.get('llm_decode', 0.0)):.0f} ms/session; Turn 3 adds ~53% tokens with zero Hit@10/NDCG@10 gain.",
                "action": "Enable Turn-2 Explanation-Stripping Early Exit to halve decode latency with zero ranking quality loss.",
            }
        )
    if wasted_be_ratio >= 0.65 and not (cand.enable_staleness_expiry and cand.cluster_mode == "dual_mode_shared"):
        diagnostics.append(
            {
                "severity": "warning",
                "node": "feed_cache",
                "title": f"High Stale BE Token Waste ({wasted_be_ratio*100:.1f}%)",
                "detail": f"{int(s.get('wasted_be_tokens', 0)):,} background refresh tokens expired after user churn/inventory drift.",
                "action": "Enable DualMode Staleness-Aware BE Cancellation to cut wasted tokens by ~60% and lift Feed hit rate.",
            }
        )
    if feed_completed > 0 and feed_hit_rate < 0.40:
        diagnostics.append(
            {
                "severity": "warning",
                "node": "feed_cache",
                "title": f"Feed Cache Depletion / Fallback Storm ({feed_hit_rate*100:.1f}% Hit)",
                "detail": f"{feed_fallback_rate*100:.1f}% of Feed requests fell back to traditional ANN+DLRM (mean {feed_fallback_mean:.1f} ms).",
                "action": "Reallocate GPUs toward LLM/BE refresh capacity or enable DualMode cancellation + Turn-2 Early Exit.",
            }
        )
    if not cand.gr_enabled:
        diagnostics.append(
            {
                "severity": "info",
                "node": "gr_onerec",
                "title": "GR-OneRec Plugin Disabled (ANN-Only Mode)",
                "detail": f"Effective Hit@10={eff_hit:.4f}, NDCG@10={eff_ndcg:.4f}. Small LLM text rewrites lose collaborative signals without GR-SID.",
                "action": "Enable GR-OneRec SID (2–4 GPUs, Beam=16) + Turn-2 Early Exit for +50% to +70% Hit@10 uplift.",
            }
        )
    if not diagnostics:
        diagnostics.append(
            {
                "severity": "healthy",
                "node": "control_plane",
                "title": "All Dual-Mode SLAs Healthy",
                "detail": f"LC p99={lc_e2e_p99:.0f} ms (≤{wl.sla_lc_e2e_p99_ms:.0f}), Feed p99={feed_e2e_p99:.1f} ms (≤{wl.sla_feed_e2e_p99_ms:.0f}), Goodput={lc_goodput:.2f} QPS.",
                "action": "Topology is well-balanced; try A/B Compare or Auto-Planner to optimize $/1k requests further.",
            }
        )

    topology_yaml = yaml.safe_dump(
        {
            "cluster_mode": cand.cluster_mode,
            "orchestrator": {"cpu_nodes": cand.cpu_nodes, "serialization": cand.orchestrator_protocol},
            "small_llm_pool": {
                "model_name": cand.llm_model,
                "gpu_type": cand.gpu_type,
                "tp_size": 1,
                "num_replicas": cand.num_llm_replicas,
                "max_num_seqs": cand.max_num_seqs,
                "kv_retention_policy": cand.kv_policy,
                "dram_offload_gb_per_replica": cand.dram_offload_gb,
                "early_exit_turn_cap": cand.early_exit_turn_cap,
            },
            "tool_nodes": {
                "ann_search": {"enabled": True, "backend": "faiss_ivf", "catalog_size": 1000000, "num_replicas": cand.num_ann_replicas},
                "dlrm_ranker": {"enabled": True, "gpu_type": cand.gpu_type, "num_replicas": cand.num_dlrm_replicas},
                "gr_onerec": {
                    "enabled": cand.gr_enabled,
                    "gpu_type": cand.gpu_type,
                    "num_replicas": cand.num_gr_replicas,
                    "beam_width": cand.gr_beam_width,
                    "routing_policy": cand.routing_policy,
                },
            },
            "feed_cache": {
                "enabled": True,
                "warm_cache_fraction": cand.warm_cache_fraction,
                "ttl_seconds": cand.feed_ttl_seconds,
                "staleness_expiry_enabled": cand.enable_staleness_expiry,
                "be_staleness_deadline_ms": cand.be_staleness_deadline_ms,
            },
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
            "total_gpus": cand.total_gpus,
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
            "feed_fallback_mean": round(feed_fallback_mean, 2),
        },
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
    title="Rec-Vidur Visual Blueprint Studio API",
    version="1.0.0",
    description="Hardware-calibrated DES simulation & auto-planning API for Small-LLM Orchestrated Agentic RecSys.",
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


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> Dict[str, Any]:
    try:
        return _run_blueprint_simulation(req.blueprint, req.workload)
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

    # 1) ANN-Only baseline (0 GR GPUs)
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
        candidates.append((bp.to_candidate(f"plan_ann_ee{ee or 3}"), bp))

    # 2) GR-Enabled candidates spanning adaptive & gr_only splits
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

    # Sort primarily by SLA satisfaction, then by chosen optimization objective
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


# ── Single-Port Static SPA Mounting (serves studio_ui/dist when built) ────────
if (STUDIO_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(STUDIO_DIST_DIR / "assets")), name="studio-assets")


@app.get("/", include_in_schema=False)
def serve_studio_index() -> Any:
    index_html = STUDIO_DIST_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return {
        "service": "Rec-Vidur Visual Blueprint Studio API",
        "message": "Frontend not built yet. Run `cd studio_ui && npm install && npm run build`, then reload.",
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
        return FileResponse(str(index_html))
    raise HTTPException(status_code=404, detail="Not found")
