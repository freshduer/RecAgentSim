"""Vidur-Search Inspired Multi-Core CPU Auto-Planner for Dual-Mode Agentic RecSys.

Performs parallel `ProcessPoolExecutor` capacity & topology optimization across:
  - Total GPU budget & allocation ratio (`N_llm : N_gr : N_dlrm`)
  - Cluster scheduling mode (`static_split`, `naive_colocate`, `sota_prio`, `dual_mode_shared`)
  - Pluggable GR-SID knob (`gr_enabled`, `routing_policy`, `adaptive_gr_fraction`, `beam_width`)
  - Whole-session KV retention policy (`lru_recompute`, `cdf_lease`, `semantic_hint`, `dram_offload`)
  - Explanation-Stripping Turn-2 Early Exit (`early_exit_turn_cap` / adaptive queue threshold)
  - Control-plane transport (`grpc` vs `http_json`) & BE staleness cancellation deadline

Maximizes both:
  1. `goodput_per_dollar`          = LC SLA-compliant QPS / ($/hr)
  2. `utility_weighted_goodput`    = Effective Hit@10 * LC SLA-compliant QPS / ($/hr)
and extracts the exact 3D Pareto frontier over `(Effective Hit@10, LC E2E p99, $/1k reqs)`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rec_sim.config import SmallLLMPoolConfig, ToolNodeConfig, TopologyConfig
from rec_sim.core.session_engine import WholeSessionSimulator
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import TrajectoryLookupTable, generate_open_loop_trace

# Transparent cloud-equivalent hourly hardware pricing ($/hr) for $/1k-req & Goodput/$ metrics
GPU_HOURLY_USD: Dict[str, float] = {
    "V100S-32GB": 2.48,
    "L40S-48GB": 1.85,
    "A100-80GB": 3.67,
    "RTX4090-24GB": 0.69,
}
CPU_NODE_HOURLY_USD: float = 0.35


@dataclass(frozen=True)
class SLAConstraints:
    """Dual-mode Service-Level Agreement thresholds for binary-search capacity discovery."""

    lc_e2e_p99_ms: float = 6000.0
    lc_ttft_p99_ms: float = 500.0
    feed_e2e_p99_ms: float = 100.0
    min_lc_slo_attainment: float = 0.90


@dataclass(frozen=True)
class CandidateConfig:
    """Single searchable hardware + policy topology point."""

    candidate_id: str
    cluster_mode: str = "dual_mode_shared"
    llm_model: str = "Qwen2.5-3B-Instruct"
    gpu_type: str = "V100S-32GB"
    num_llm_replicas: int = 12
    num_dlrm_replicas: int = 2
    num_gr_replicas: int = 2
    num_ann_replicas: int = 2
    cpu_nodes: int = 2
    gr_enabled: bool = True
    routing_policy: str = "adaptive"  # "ann_only" | "gr_only" | "adaptive"
    adaptive_gr_fraction: float = 0.50
    gr_beam_width: int = 16
    kv_policy: str = "dram_offload"
    dram_offload_gb: float = 64.0
    max_num_seqs: int = 32
    early_exit_turn_cap: Optional[int] = None
    adaptive_early_exit_queue_threshold: Optional[int] = None
    orchestrator_protocol: str = "grpc"
    be_staleness_deadline_ms: float = 5000.0
    enable_staleness_expiry: bool = False
    enable_prefix_caching: bool = False
    enable_chunked_prefill: bool = False
    dlrm_max_batch_size: int = 32
    context_token_scale: float = 1.0
    min_prompt_tokens: int = 0
    decode_token_scale: float = 1.0
    shared_system_prefix_tokens: int = 0
    warm_cache_fraction: float = 0.85
    feed_ttl_seconds: float = 300.0

    @property
    def total_gpus(self) -> int:
        return int(self.num_llm_replicas + self.num_dlrm_replicas + (self.num_gr_replicas if self.gr_enabled else 0))

    @property
    def hourly_cost_usd(self) -> float:
        gpu_price = GPU_HOURLY_USD.get(self.gpu_type, 2.48)
        return self.total_gpus * gpu_price + self.cpu_nodes * CPU_NODE_HOURLY_USD

    def to_topology(self) -> TopologyConfig:
        return TopologyConfig(
            cluster_mode=self.cluster_mode,
            orchestrator={"cpu_nodes": self.cpu_nodes, "serialization": self.orchestrator_protocol},
            small_llm_pool=SmallLLMPoolConfig(
                model_name=self.llm_model,
                gpu_type=self.gpu_type,
                tp_size=1,
                num_replicas=self.num_llm_replicas,
                chunked_prefill_size=512,
                max_num_seqs=self.max_num_seqs,
                kv_retention_policy=self.kv_policy,
                dram_offload_gb_per_replica=self.dram_offload_gb,
            ),
            tool_nodes={
                "ann_search": ToolNodeConfig(
                    name="ann_search",
                    enabled=True,
                    num_replicas=self.num_ann_replicas,
                    extra={"backend": "faiss_ivf"},
                ),
                "dlrm_ranker": ToolNodeConfig(
                    name="dlrm_ranker",
                    enabled=True,
                    num_replicas=self.num_dlrm_replicas,
                    gpu_type=self.gpu_type,
                ),
                "gr_onerec": ToolNodeConfig(
                    name="gr_onerec",
                    enabled=self.gr_enabled,
                    num_replicas=max(1, self.num_gr_replicas),
                    gpu_type=self.gpu_type,
                    extra={"beam_width": self.gr_beam_width},
                ),
            },
            feed_cache={
                "enabled": True,
                "capacity_users": 100000,
                "low_watermark_screens": 2,
                "ttl_seconds": self.feed_ttl_seconds,
                "forced_fallback_on_miss": True,
            },
        )


@dataclass
class SearchResult:
    """Output metrics for a single evaluated or binary-searched candidate topology."""

    candidate_id: str
    cluster_mode: str
    llm_model: str
    total_gpus: int
    num_llm_replicas: int
    num_gr_replicas: int
    num_dlrm_replicas: int
    gr_enabled: bool
    routing_policy: str
    gr_beam_width: int
    kv_policy: str
    early_exit_turn_cap: Optional[int]
    orchestrator_protocol: str
    be_staleness_deadline_ms: float
    hourly_cost_usd: float
    target_lc_qps: float
    target_feed_qps: float
    lc_completed: int
    feed_completed: int
    lc_e2e_p50_ms: float
    lc_e2e_p99_ms: float
    lc_ttft_p50_ms: float
    lc_ttft_p99_ms: float
    feed_e2e_p50_ms: float
    feed_e2e_p99_ms: float
    feed_cache_hit_rate: float
    lc_goodput_qps: float
    lc_slo_attainment: float
    effective_ndcg_at_10: float
    effective_hit_at_10: float
    lc_ndcg_at_10: float
    lc_hit_at_10: float
    feed_effective_ndcg_at_10: float
    goodput_per_dollar: float
    utility_weighted_goodput: float
    ndcg_weighted_goodput: float
    cost_per_1k_lc_usd: float
    cost_per_1k_total_usd: float
    llm_gpu_utilization: float
    kv_evictions: int
    kv_recomputes: int
    kv_offloads: int
    kv_reloads: int
    peak_hbm_kv_mb_per_replica: float
    be_completed: int
    be_cancelled: int
    wasted_be_tokens: int
    total_be_tokens: int
    wasted_be_token_ratio: float
    meets_all_sla: bool
    stage_orchestrator_ms: float
    stage_llm_queue_ms: float
    stage_llm_prefill_ms: float
    stage_llm_decode_ms: float
    stage_kv_recompute_ms: float
    stage_kv_offload_reload_ms: float
    stage_tool_ann_ms: float
    stage_tool_gr_ms: float
    stage_tool_dlrm_ms: float
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_flat_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        extra = d.pop("extra", {})
        d.update(extra)
        return d


# ── Worker-Local Caches (avoid re-fitting predictors across ProcessPoolExecutor tasks) ──
_WORKER_TRACE_TABLE: Optional[TrajectoryLookupTable] = None
_WORKER_BUNDLES: Dict[Tuple[str, str], HardwareCalibrationBundle] = {}
_WORKER_V2_MODELS: Optional[Any] = None


def _worker_init(profile_dir: str, trace_parquet: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    global _WORKER_TRACE_TABLE, _WORKER_BUNDLES
    _WORKER_TRACE_TABLE = TrajectoryLookupTable(trace_parquet)
    _WORKER_BUNDLES = {}


def _get_worker_resources(
    profile_dir: str,
    trace_parquet: str,
    llm_model: str,
    transport: str,
    beam_width: int,
) -> Tuple[TrajectoryLookupTable, HardwareCalibrationBundle]:
    global _WORKER_TRACE_TABLE, _WORKER_BUNDLES
    if _WORKER_TRACE_TABLE is None:
        _WORKER_TRACE_TABLE = TrajectoryLookupTable(trace_parquet)
    key = (llm_model, transport)
    bundle = _WORKER_BUNDLES.get(key)
    if bundle is None:
        bundle = HardwareCalibrationBundle(
            model_name=llm_model,
            profile_dir=profile_dir,
            ann_backend="faiss_ivf",
            ann_catalog_size=1000000,
            gr_beam_width=16,
            orchestrator_transport=transport,
            fast_init=True,
        )
        _WORKER_BUNDLES[key] = bundle
    return _WORKER_TRACE_TABLE, bundle


def _scale_event_prompts(
    events: Sequence[Any],
    scale: float,
    max_model_len: int = 4096,
    min_prompt_tokens: int = 0,
    decode_scale: float = 1.0,
) -> List[Any]:
    if abs(scale - 1.0) < 1e-6 and min_prompt_tokens <= 0 and abs(decode_scale - 1.0) < 1e-6:
        return list(events)
    scaled = []
    for ev in events:
        new_p = []
        prev_p = 0
        for idx, p in enumerate(ev.turn_prompt_tokens):
            val = int(round(p * scale))
            if min_prompt_tokens > 0:
                val = max(val, min_prompt_tokens + idx * 512)
            val = min(max_model_len, max(64, max(val, prev_p + 64 if idx > 0 else 64)))
            new_p.append(val)
            prev_p = val
        new_d = [max(8, int(round(d * decode_scale))) for d in ev.turn_decode_tokens]
        # Reconstruct lightweight shallow copy with scaled context/decode tokens (for long-context 7B KV stress)
        ev_copy = type(ev)(
            req_id=ev.req_id,
            arrival_time_ms=ev.arrival_time_ms,
            request_type=ev.request_type,
            user_id=ev.user_id,
            session_id=ev.session_id,
            branch_path=ev.branch_path,
            turn_prompt_tokens=new_p,
            turn_decode_tokens=new_d,
            tool_sequence=ev.tool_sequence,
            ndcg_at_10=ev.ndcg_at_10,
            hit_at_10=ev.hit_at_10,
            early_exit_turn1_ndcg_at_10=ev.early_exit_turn1_ndcg_at_10,
            early_exit_turn1_hit_at_10=ev.early_exit_turn1_hit_at_10,
            fallback_ndcg_at_10=ev.fallback_ndcg_at_10,
            fallback_hit_at_10=ev.fallback_hit_at_10,
        )
        scaled.append(ev_copy)
    return scaled


def _run_single_evaluation_worker(task: Dict[str, Any]) -> SearchResult:
    cand: CandidateConfig = task["candidate"]
    lc_qps: float = float(task["lc_qps"])
    feed_qps: float = float(task["feed_qps"])
    duration_seconds: float = float(task["duration_seconds"])
    warmup_seconds: float = float(task["warmup_seconds"])
    sla: SLAConstraints = task["sla"]
    bursts: Optional[List[Dict[str, Any]]] = task.get("bursts")
    active_user_pool: int = int(task.get("active_user_pool", 4000))
    seed: int = int(task.get("seed", 42))
    profile_dir: str = str(task["profile_dir"])
    trace_parquet: str = str(task["trace_parquet"])
    extra_meta: Dict[str, Any] = dict(task.get("extra_meta", {}))

    trace_table, bundle = _get_worker_resources(
        profile_dir=profile_dir,
        trace_parquet=trace_parquet,
        llm_model=cand.llm_model,
        transport=cand.orchestrator_protocol,
        beam_width=cand.gr_beam_width,
    )
    events = generate_open_loop_trace(
        lc_qps=lc_qps,
        feed_qps=feed_qps,
        duration_seconds=duration_seconds,
        gr_enabled=cand.gr_enabled,
        trace_table=trace_table,
        routing_policy=cand.routing_policy if cand.gr_enabled else "ann_only",
        adaptive_gr_fraction=cand.adaptive_gr_fraction,
        active_user_pool=active_user_pool,
        bursts=bursts,
        seed=seed,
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
        adaptive_early_exit_queue_threshold=cand.adaptive_early_exit_queue_threshold,
        be_staleness_deadline_ms=cand.be_staleness_deadline_ms,
        sla_lc_e2e_p99_ms=sla.lc_e2e_p99_ms,
        sla_lc_ttft_p99_ms=sla.lc_ttft_p99_ms,
        sla_feed_fallback_ms=sla.feed_e2e_p99_ms,
        warm_cache_fraction=cand.warm_cache_fraction,
        enable_prefix_caching=cand.enable_prefix_caching,
        enable_chunked_prefill=cand.enable_chunked_prefill,
        enable_staleness_expiry=cand.enable_staleness_expiry,
        shared_system_prefix_tokens=cand.shared_system_prefix_tokens,
        dlrm_max_batch_size=cand.dlrm_max_batch_size,
        seed=seed,
    )
    res = sim.run(events, warmup_ms=warmup_seconds * 1000.0)
    s = res.summary
    st = s.get("stage_mean_ms", {})

    lc_e2e_p99 = float(s.get("lc_e2e_p99_ms", 0.0))
    lc_ttft_p99 = float(s.get("lc_ttft_p99_ms", 0.0))
    feed_p99 = float(s.get("feed_e2e_p99_ms", 0.0))
    lc_slo = float(s.get("lc_slo_attainment", 0.0))
    lc_gp = float(s.get("lc_goodput_qps", 0.0))

    meets_all = bool(
        s.get("lc_completed", 0) > 0
        and lc_e2e_p99 <= sla.lc_e2e_p99_ms
        and lc_ttft_p99 <= sla.lc_ttft_p99_ms
        and feed_p99 <= sla.feed_e2e_p99_ms
        and lc_slo >= sla.min_lc_slo_attainment
    )

    lc_ndcg = float(s.get("lc_ndcg_at_10", 0.0))
    lc_hit = float(s.get("lc_hit_at_10", 0.0))
    feed_ndcg = float(s.get("feed_effective_ndcg_at_10", 0.0))
    feed_hit = (
        float(res.feed_df["hit_at_10"].mean())
        if not res.feed_df.empty and "hit_at_10" in res.feed_df.columns
        else lc_hit
    )

    # Effective system-wide ranking quality weighted by completed LC + Feed traffic (or LC-focused)
    n_lc = max(int(s.get("lc_completed", 0)), 1)
    n_feed = int(s.get("feed_completed", 0))
    eff_ndcg = (lc_ndcg * n_lc + feed_ndcg * n_feed) / (n_lc + n_feed) if n_feed > 0 else lc_ndcg
    eff_hit = (lc_hit * n_lc + feed_hit * n_feed) / (n_lc + n_feed) if n_feed > 0 else lc_hit

    hr_cost = cand.hourly_cost_usd
    gp_per_dollar = lc_gp / max(hr_cost, 1e-6)
    util_gp = eff_hit * gp_per_dollar
    ndcg_gp = eff_ndcg * gp_per_dollar

    # Cost per 1,000 SLA-compliant LC sessions and per 1,000 total (LC goodput + Feed) requests
    eff_span_s = max(duration_seconds - warmup_seconds, 1.0)
    feed_achieved_qps = n_feed / eff_span_s
    cost_per_1k_lc = (hr_cost / 3600.0) / max(lc_gp, 1e-4) * 1000.0
    cost_per_1k_total = (hr_cost / 3600.0) / max(lc_gp + feed_achieved_qps, 1e-4) * 1000.0

    return SearchResult(
        candidate_id=cand.candidate_id,
        cluster_mode=cand.cluster_mode,
        llm_model=cand.llm_model,
        total_gpus=cand.total_gpus,
        num_llm_replicas=cand.num_llm_replicas,
        num_gr_replicas=cand.num_gr_replicas if cand.gr_enabled else 0,
        num_dlrm_replicas=cand.num_dlrm_replicas,
        gr_enabled=cand.gr_enabled,
        routing_policy=cand.routing_policy if cand.gr_enabled else "ann_only",
        gr_beam_width=cand.gr_beam_width if cand.gr_enabled else 0,
        kv_policy=cand.kv_policy,
        early_exit_turn_cap=cand.early_exit_turn_cap,
        orchestrator_protocol=cand.orchestrator_protocol,
        be_staleness_deadline_ms=cand.be_staleness_deadline_ms,
        hourly_cost_usd=round(hr_cost, 3),
        target_lc_qps=round(lc_qps, 4),
        target_feed_qps=round(feed_qps, 4),
        lc_completed=int(s.get("lc_completed", 0)),
        feed_completed=n_feed,
        lc_e2e_p50_ms=round(float(s.get("lc_e2e_p50_ms", 0.0)), 2),
        lc_e2e_p99_ms=round(lc_e2e_p99, 2),
        lc_ttft_p50_ms=round(float(s.get("lc_ttft_p50_ms", 0.0)), 2),
        lc_ttft_p99_ms=round(lc_ttft_p99, 2),
        feed_e2e_p50_ms=round(float(s.get("feed_e2e_p50_ms", 0.0)), 3),
        feed_e2e_p99_ms=round(feed_p99, 2),
        feed_cache_hit_rate=round(float(s.get("feed_cache_hit_rate", 0.0)), 4),
        lc_goodput_qps=round(lc_gp, 4),
        lc_slo_attainment=round(lc_slo, 4),
        effective_ndcg_at_10=round(eff_ndcg, 5),
        effective_hit_at_10=round(eff_hit, 5),
        lc_ndcg_at_10=round(lc_ndcg, 5),
        lc_hit_at_10=round(lc_hit, 5),
        feed_effective_ndcg_at_10=round(feed_ndcg, 5),
        goodput_per_dollar=round(gp_per_dollar, 5),
        utility_weighted_goodput=round(util_gp, 5),
        ndcg_weighted_goodput=round(ndcg_gp, 5),
        cost_per_1k_lc_usd=round(cost_per_1k_lc, 4),
        cost_per_1k_total_usd=round(cost_per_1k_total, 4),
        llm_gpu_utilization=round(float(s.get("llm_gpu_utilization", 0.0)), 4),
        kv_evictions=int(s.get("kv_evictions", 0)),
        kv_recomputes=int(s.get("kv_recomputes", 0)),
        kv_offloads=int(s.get("kv_offloads", 0)),
        kv_reloads=int(s.get("kv_reloads", 0)),
        peak_hbm_kv_mb_per_replica=round(float(s.get("peak_hbm_kv_mb_per_replica", 0.0)), 2),
        be_completed=int(s.get("be_completed", 0)),
        be_cancelled=int(s.get("be_cancelled", 0)),
        wasted_be_tokens=int(s.get("wasted_be_tokens", 0)),
        total_be_tokens=int(s.get("total_be_tokens", 0)),
        wasted_be_token_ratio=round(float(s.get("wasted_be_token_ratio", 0.0)), 4),
        meets_all_sla=meets_all,
        stage_orchestrator_ms=round(float(st.get("orchestrator", 0.0)), 3),
        stage_llm_queue_ms=round(float(st.get("llm_queue", 0.0)), 2),
        stage_llm_prefill_ms=round(float(st.get("llm_prefill", 0.0)), 2),
        stage_llm_decode_ms=round(float(st.get("llm_decode", 0.0)), 2),
        stage_kv_recompute_ms=round(float(st.get("kv_recompute", 0.0)), 2),
        stage_kv_offload_reload_ms=round(float(st.get("kv_offload_reload", 0.0)), 2),
        stage_tool_ann_ms=round(float(st.get("tool_ann", 0.0)), 2),
        stage_tool_gr_ms=round(float(st.get("tool_gr", 0.0)), 2),
        stage_tool_dlrm_ms=round(float(st.get("tool_dlrm", 0.0)), 2),
        extra=extra_meta,
    )


def _binary_search_candidate_worker(task: Dict[str, Any]) -> SearchResult:
    """Vidur-Search style binary search over arrival QPS for a single topology candidate."""
    qps_lo = float(task["qps_min"])
    qps_hi = float(task["qps_max"])
    feed_ratio = float(task["feed_to_lc_ratio"])
    max_iters = int(task.get("max_iters", 7))

    best_passing: Optional[SearchResult] = None
    last_res: Optional[SearchResult] = None

    for it in range(max_iters):
        mid = 0.5 * (qps_lo + qps_hi)
        sub = dict(task)
        sub["lc_qps"] = mid
        sub["feed_qps"] = mid * feed_ratio
        res = _run_single_evaluation_worker(sub)
        last_res = res
        if res.meets_all_sla:
            best_passing = res
            qps_lo = mid
        else:
            qps_hi = mid

    chosen = best_passing if best_passing is not None else last_res
    assert chosen is not None
    chosen.extra["binary_search_iters"] = max_iters
    chosen.extra["binary_search_converged_sla"] = best_passing is not None
    return chosen


def compute_pareto_frontier_3d(
    df: pd.DataFrame,
    quality_col: str = "effective_hit_at_10",
    latency_col: str = "lc_e2e_p99_ms",
    cost_col: str = "cost_per_1k_lc_usd",
) -> pd.DataFrame:
    """Compute the exact 3D non-dominated Pareto frontier:
      - Maximize `quality_col` (higher Hit@10 / NDCG@10 is better)
      - Minimize `latency_col` (lower p99 latency is better)
      - Minimize `cost_col`    (lower $/1k requests is better)

    Returns a copy of `df` with a boolean `is_pareto_optimal` column added.
    """
    out = df.copy()
    if out.empty:
        out["is_pareto_optimal"] = pd.Series(dtype=bool)
        return out

    q = out[quality_col].to_numpy(dtype=np.float64)
    lat = out[latency_col].to_numpy(dtype=np.float64)
    cost = out[cost_col].to_numpy(dtype=np.float64)
    n = len(out)
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_pareto[i]:
            continue
        # Point j dominates point i if j is >= quality, <= latency, <= cost, and strictly better in >=1 dim
        dom = (
            (q >= q[i] - 1e-12)
            & (lat <= lat[i] + 1e-12)
            & (cost <= cost[i] + 1e-12)
            & ((q > q[i] + 1e-12) | (lat < lat[i] - 1e-12) | (cost < cost[i] - 1e-12))
        )
        dom[i] = False
        if np.any(dom):
            is_pareto[i] = False

    out["is_pareto_optimal"] = is_pareto
    return out


class RecAutoPlanner:
    """Parallel CPU Auto-Planner wrapping `WholeSessionSimulator` via `ProcessPoolExecutor`."""

    def __init__(
        self,
        profile_dir: str | Path = "data/profiles",
        trace_parquet: str | Path = "data/traces/offline_trajectories.parquet",
        num_workers: int = 8,
    ) -> None:
        self.profile_dir = str(profile_dir)
        self.trace_parquet = str(trace_parquet)
        self.num_workers = max(1, int(num_workers))

    def evaluate_fixed_grid(
        self,
        tasks: Sequence[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Evaluate a list of fixed-load simulation tasks in parallel across CPU cores."""
        enriched = []
        for idx, t in enumerate(tasks):
            item = dict(t)
            item["profile_dir"] = self.profile_dir
            item["trace_parquet"] = self.trace_parquet
            item.setdefault("extra_meta", {})
            item["extra_meta"] = {**item["extra_meta"], "_task_order": idx}
            enriched.append(item)

        results: List[SearchResult] = []
        if self.num_workers == 1 or len(enriched) <= 1:
            for item in enriched:
                results.append(_run_single_evaluation_worker(item))
        else:
            with ProcessPoolExecutor(
                max_workers=min(self.num_workers, len(enriched)),
                initializer=_worker_init,
                initargs=(self.profile_dir, self.trace_parquet),
            ) as pool:
                futs = [pool.submit(_run_single_evaluation_worker, item) for item in enriched]
                for fut in as_completed(futs):
                    results.append(fut.result())

        rows = [r.to_flat_dict() for r in results]
        df = pd.DataFrame(rows)
        if "_task_order" in df.columns:
            df = df.sort_values("_task_order").drop(columns=["_task_order"]).reset_index(drop=True)
        return df

    def binary_search_capacity(
        self,
        candidates: Sequence[CandidateConfig],
        qps_min: float,
        qps_max: float,
        feed_to_lc_ratio: float = 8.0,
        duration_seconds: float = 60.0,
        warmup_seconds: float = 10.0,
        sla: SLAConstraints = SLAConstraints(),
        max_iters: int = 7,
        active_user_pool: int = 4000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Vidur-Search parallel binary search over arrival QPS for all topology candidates."""
        tasks = [
            {
                "candidate": cand,
                "qps_min": qps_min,
                "qps_max": qps_max,
                "feed_to_lc_ratio": feed_to_lc_ratio,
                "duration_seconds": duration_seconds,
                "warmup_seconds": warmup_seconds,
                "sla": sla,
                "max_iters": max_iters,
                "active_user_pool": active_user_pool,
                "seed": seed + idx,
                "profile_dir": self.profile_dir,
                "trace_parquet": self.trace_parquet,
                "extra_meta": {"_task_order": idx},
            }
            for idx, cand in enumerate(candidates)
        ]

        results: List[SearchResult] = []
        if self.num_workers == 1 or len(tasks) <= 1:
            for item in tasks:
                results.append(_binary_search_candidate_worker(item))
        else:
            with ProcessPoolExecutor(
                max_workers=min(self.num_workers, len(tasks)),
                initializer=_worker_init,
                initargs=(self.profile_dir, self.trace_parquet),
            ) as pool:
                futs = [pool.submit(_binary_search_candidate_worker, item) for item in tasks]
                for fut in as_completed(futs):
                    results.append(fut.result())

        rows = [r.to_flat_dict() for r in results]
        df = pd.DataFrame(rows)
        if "_task_order" in df.columns:
            df = df.sort_values("_task_order").drop(columns=["_task_order"]).reset_index(drop=True)
        return compute_pareto_frontier_3d(df)

    def evaluate_v3_4d_grid(self, tasks: Sequence[Dict[str, Any]]) -> pd.DataFrame:
        """v3.0 4D Native Multi-Core Evaluator (per-node placement, DLRM R x S + HBM Cache, ANN S x R, 0-LLM or Agentic)."""
        enriched = []
        for idx, t in enumerate(tasks):
            item = dict(t)
            item.setdefault("profile_dir", self.profile_dir)
            item.setdefault("trace_parquet", self.trace_parquet)
            item.setdefault("extra_meta", {})
            item["extra_meta"] = {**item["extra_meta"], "_task_order": idx}
            enriched.append(item)

        rows: List[Dict[str, Any]] = []
        if self.num_workers == 1 or len(enriched) <= 1:
            for item in enriched:
                rows.append(_run_v3_4d_evaluation_worker(item))
        else:
            with ProcessPoolExecutor(
                max_workers=min(self.num_workers, len(enriched)),
                initializer=_worker_init,
                initargs=(self.profile_dir, self.trace_parquet),
            ) as pool:
                futs = [pool.submit(_run_v3_4d_evaluation_worker, item) for item in enriched]
                for fut in as_completed(futs):
                    rows.append(fut.result())

        df = pd.DataFrame(rows)
        if "_task_order" in df.columns:
            df = df.sort_values("_task_order").drop(columns=["_task_order"]).reset_index(drop=True)
        return df


def _run_v3_4d_evaluation_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker evaluating one full v3.0 4D heterogeneous topology (Agentic or Pure RecSys)."""
    from rec_sim.core.v2_resources import (
        ANNV2Spec,
        ClusterHardwareConfig,
        CoarseRankerSpec,
        DAGEdgeSpec,
        DAGNodeSpec,
        DLRMV2Spec,
        FeatureStoreSpec,
        GRInstanceSpec,
        QualityProfileConfig,
        SecondStageRerankerSpec,
        SmallLLMInstanceSpec,
        V2HardwareModels,
        V2SimulationContext,
        validate_and_compile_dag,
    )
    from rec_sim.core.v3_placement import audit_4d_resources_v3

    global _WORKER_V2_MODELS
    profile_dir = str(task["profile_dir"])
    trace_parquet = str(task["trace_parquet"])
    spec: Dict[str, Any] = task["v3_spec"]
    is_pure_recsys = bool(spec.get("is_pure_recsys", False))
    llm_model = str(spec.get("llm_model", "Qwen2.5-3B-Instruct"))
    protocol = str(spec.get("orchestrator_protocol", "grpc"))
    gr_beam = int(spec.get("gr_beam_width", 16))
    seed = int(task.get("seed", 42))

    trace_table, bundle = _get_worker_resources(
        profile_dir=profile_dir,
        trace_parquet=trace_parquet,
        llm_model=llm_model,
        transport=protocol,
        beam_width=gr_beam,
    )
    if _WORKER_V2_MODELS is None:
        _WORKER_V2_MODELS = V2HardwareModels(profile_dir)

    hw_d = spec["hardware"]
    hw = ClusterHardwareConfig(**hw_d)
    dlrm = DLRMV2Spec(**spec["dlrm"])
    ann = ANNV2Spec(**spec["ann"])
    fs = FeatureStoreSpec(**spec.get("feature_store", {"enabled": False}))
    coarse = CoarseRankerSpec(**spec.get("coarse_ranker", {"enabled": False}))
    rerank = SecondStageRerankerSpec(**spec.get("second_stage_reranker", {"enabled": False}))

    llm_instances: Dict[str, SmallLLMInstanceSpec] = {}
    gr_instances: Dict[str, GRInstanceSpec] = {}
    n_llm = 0 if is_pure_recsys else int(spec.get("num_llm_replicas", 0))
    n_gr = 0 if is_pure_recsys else int(spec.get("num_gr_replicas", 0))
    gr_enabled = bool(not is_pure_recsys and spec.get("gr_enabled", False) and n_gr > 0)

    if n_llm > 0:
        llm_instances["small_llm_pool"] = SmallLLMInstanceSpec(
            instance_id="small_llm_pool",
            model_name=llm_model,
            num_replicas=n_llm,
            kv_policy=str(spec.get("kv_policy", "dram_offload")),
            dram_offload_gb_per_replica=float(spec.get("dram_offload_gb", 64.0)),
            max_num_seqs=int(spec.get("max_num_seqs", 32)),
            early_exit_turn_cap=spec.get("early_exit_turn_cap"),
        )
    if gr_enabled:
        gr_instances["gr_onerec"] = GRInstanceSpec(
            instance_id="gr_onerec",
            enabled=True,
            num_replicas=n_gr,
            beam_width=gr_beam,
        )

    # Build clean DAG matching spec
    d_nodes = [DAGNodeSpec(id="control_plane", kind="control_plane", node_group="cpu_pool")]
    d_edges: List[DAGEdgeSpec] = []
    if not is_pure_recsys:
        d_nodes.append(DAGNodeSpec(id="small_llm_pool", kind="small_llm_pool", node_group="gpu_pool"))
        d_nodes.append(DAGNodeSpec(id="feed_cache", kind="feed_cache", node_group="cpu_pool"))
        d_edges.extend([
            DAGEdgeSpec(id="e1", source="control_plane", target="small_llm_pool", edge_kind="lc_main"),
            DAGEdgeSpec(id="e2", source="control_plane", target="feed_cache", edge_kind="feed_hot"),
            DAGEdgeSpec(id="e3", source="feed_cache", target="small_llm_pool", edge_kind="be_refresh"),
            DAGEdgeSpec(id="e4", source="small_llm_pool", target="ann_search", edge_kind="lc_main"),
            DAGEdgeSpec(id="e5", source="feed_cache", target="ann_search", edge_kind="feed_fallback"),
        ])
        if gr_enabled:
            d_nodes.append(DAGNodeSpec(id="gr_onerec", kind="gr_onerec", node_group="gpu_pool"))
            d_edges.append(DAGEdgeSpec(id="e6", source="small_llm_pool", target="gr_onerec", edge_kind="lc_main"))
    else:
        d_edges.append(DAGEdgeSpec(id="e_cp_ann", source="control_plane", target="ann_search", edge_kind="lc_main"))

    d_nodes.append(DAGNodeSpec(id="ann_search", kind="ann_search", node_group=ann.node_group))
    upstream = ["ann_search"] + (["gr_onerec"] if gr_enabled else [])
    if fs.enabled:
        d_nodes.append(DAGNodeSpec(id="feature_store", kind="feature_store", node_group=fs.node_group))
        for u in upstream:
            d_edges.append(DAGEdgeSpec(id=f"e_{u}_fs", source=u, target="feature_store", edge_kind="lc_main"))
        upstream = ["feature_store"]
    if coarse.enabled:
        d_nodes.append(DAGNodeSpec(id="coarse_ranker", kind="coarse_ranker", node_group=coarse.node_group))
        for u in upstream:
            d_edges.append(DAGEdgeSpec(id=f"e_{u}_cr", source=u, target="coarse_ranker", edge_kind="lc_main"))
        upstream = ["coarse_ranker"]
    d_nodes.append(DAGNodeSpec(id="dlrm_ranker", kind="dlrm_ranker", node_group=dlrm.node_group))
    for u in upstream:
        d_edges.append(DAGEdgeSpec(id=f"e_{u}_dlrm", source=u, target="dlrm_ranker", edge_kind="lc_main"))
    upstream = ["dlrm_ranker"]
    if rerank.enabled:
        d_nodes.append(DAGNodeSpec(id="second_stage_reranker", kind="second_stage_reranker", node_group=rerank.node_group))
        for u in upstream:
            d_edges.append(DAGEdgeSpec(id=f"e_{u}_rr", source=u, target="second_stage_reranker", edge_kind="lc_main"))

    dag_val = validate_and_compile_dag(d_nodes, d_edges)
    report = audit_4d_resources_v3(
        hw=hw,
        llm_instances=llm_instances,
        gr_instances=gr_instances,
        dlrm_instances={"dlrm_ranker": dlrm},
        ann_instances={"ann_search": ann},
        fs_instances={"feature_store": fs} if fs.enabled else {},
        coarse_instances={"coarse_ranker": coarse} if coarse.enabled else {},
        reranker_instances={"second_stage_reranker": rerank} if rerank.enabled else {},
        custom_stages={},
        orch_cpu_cores=int(spec.get("orch_cpu_cores", 8)),
        feed_cache_enabled=(not is_pure_recsys),
        feed_cache_ram_gb=float(spec.get("feed_cache_ram_gb", 16.0)),
    )

    qp_d = spec.get("quality_profile") or {"enabled": False, "mode": "none"}
    qp = QualityProfileConfig(
        enabled=bool(qp_d.get("enabled", False)),
        mode=str(qp_d.get("mode", "none")),
        metric_name=str(qp_d.get("metric_name", "Quality")),
        branch_scores=dict(qp_d.get("branch_scores", {})),
        node_bonuses=dict(qp_d.get("node_bonuses", {})),
        timeout_degrade_penalty=float(qp_d.get("timeout_degrade_penalty", 0.05)),
    )

    v2_ctx = V2SimulationContext(
        hw=hw,
        models=_WORKER_V2_MODELS,
        report=report,
        dlrm=dlrm,
        ann=ann,
        fs=fs,
        coarse=coarse,
        reranker=rerank,
        custom_stages={},
        lc_tool_stages=dag_val.lc_tool_stages,
        fallback_stages=dag_val.fallback_stages,
        node_groups={n.id: n.node_group for n in d_nodes},
        orch_cpu_cores=int(spec.get("orch_cpu_cores", 8)),
        is_pure_recsys=is_pure_recsys,
        pure_recsys_stages=dag_val.pure_recsys_stages,
        llm_stages=dag_val.llm_stages,
        feed_cache_enabled=(not is_pure_recsys),
        node_kinds={n.id: n.kind for n in d_nodes},
        llm_instances=llm_instances,
        gr_instances=gr_instances,
        dlrm_instances={"dlrm_ranker": dlrm},
        ann_instances={"ann_search": ann},
        fs_instances={"feature_store": fs} if fs.enabled else {},
        coarse_instances={"coarse_ranker": coarse} if coarse.enabled else {},
        reranker_instances={"second_stage_reranker": rerank} if rerank.enabled else {},
        quality_profile=qp,
    )

    lc_qps = float(task["lc_qps"])
    feed_qps = float(task["feed_qps"])
    duration_s = float(task["duration_seconds"])
    warmup_s = float(task["warmup_seconds"])
    sla: SLAConstraints = task["sla"]
    routing = str(spec.get("routing_policy", "ann_only")) if gr_enabled else "ann_only"

    if is_pure_recsys:
        # In pure RecSys mode, drive total target QPS as `feed` events (which route straight into pure_recsys_stages)
        target_qps = max(1.0, feed_qps + lc_qps)
        events = generate_open_loop_trace(
            lc_qps=0.0,
            feed_qps=target_qps,
            duration_seconds=duration_s,
            gr_enabled=False,
            trace_table=trace_table,
            routing_policy="ann_only",
            active_user_pool=int(task.get("active_user_pool", 4000)),
            seed=seed,
        )
    else:
        events = generate_open_loop_trace(
            lc_qps=lc_qps,
            feed_qps=feed_qps,
            duration_seconds=duration_s,
            gr_enabled=gr_enabled,
            trace_table=trace_table,
            routing_policy=routing,
            adaptive_gr_fraction=float(spec.get("adaptive_gr_fraction", 0.50)),
            active_user_pool=int(task.get("active_user_pool", 4000)),
            seed=seed,
        )

    topo = TopologyConfig(
        cluster_mode=str(spec.get("cluster_mode", "dual_mode_shared")),
        orchestrator={"cpu_nodes": hw.num_cpu_nodes, "serialization": protocol},
        small_llm_pool=SmallLLMPoolConfig(
            model_name=llm_model,
            gpu_type=hw.gpu_type,
            tp_size=1,
            num_replicas=max(1, n_llm),
            max_num_seqs=int(spec.get("max_num_seqs", 32)),
            kv_retention_policy=str(spec.get("kv_policy", "dram_offload")),
            dram_offload_gb_per_replica=float(spec.get("dram_offload_gb", 64.0)),
        ),
        tool_nodes={
            "ann_search": ToolNodeConfig(name="ann_search", enabled=True, num_replicas=ann.replica_groups),
            "dlrm_ranker": ToolNodeConfig(name="dlrm_ranker", enabled=True, num_replicas=dlrm.dp_replicas, gpu_type=hw.gpu_type),
            "gr_onerec": ToolNodeConfig(name="gr_onerec", enabled=gr_enabled, num_replicas=max(1, n_gr), gpu_type=hw.gpu_type, extra={"beam_width": gr_beam}),
        },
        feed_cache={"enabled": (not is_pure_recsys), "capacity_users": 100000, "low_watermark_screens": 2, "ttl_seconds": 300, "forced_fallback_on_miss": True},
    )

    sim = WholeSessionSimulator(
        topology=topo,
        calibration=bundle,
        trace_table=trace_table,
        early_exit_turn_cap=spec.get("early_exit_turn_cap"),
        sla_lc_e2e_p99_ms=sla.lc_e2e_p99_ms,
        sla_lc_ttft_p99_ms=sla.lc_ttft_p99_ms,
        sla_feed_fallback_ms=sla.feed_e2e_p99_ms,
        warm_cache_fraction=0.80,
        enable_staleness_expiry=True,
        dlrm_max_batch_size=dlrm.max_batch_size,
        v2_context=v2_ctx,
        seed=seed,
    )
    res = sim.run(events, warmup_ms=warmup_s * 1000.0)
    s = res.summary
    fp = report.cluster_footprint
    hr_cost = float(fp["total_hourly_usd"])

    lc_comp = int(s.get("lc_completed", 0))
    feed_comp = int(s.get("feed_completed", 0))
    e2e_p99 = float(s.get("lc_e2e_p99_ms", 0.0))
    ttft_p99 = float(s.get("lc_ttft_p99_ms", 0.0))
    feed_p99 = float(s.get("feed_e2e_p99_ms", 0.0))
    goodput = float(s.get("lc_goodput_qps", 0.0))
    slo_att = float(s.get("lc_slo_attainment", 0.0))
    nic_util = float(s.get("nic_utilization", 0.0))

    lc_hit = float(s.get("lc_hit_at_10", 0.0))
    lc_ndcg = float(s.get("lc_ndcg_at_10", 0.0))
    feed_hit = float(s.get("feed_effective_hit_at_10", lc_hit))
    feed_ndcg = float(s.get("feed_effective_ndcg_at_10", lc_ndcg))
    eff_hit = (lc_hit * max(lc_comp, 1) + feed_hit * feed_comp) / (max(lc_comp, 1) + feed_comp) if (qp.enabled and feed_comp > 0) else (lc_hit if qp.enabled else 0.0)
    eff_ndcg = (lc_ndcg * max(lc_comp, 1) + feed_ndcg * feed_comp) / (max(lc_comp, 1) + feed_comp) if (qp.enabled and feed_comp > 0) else (lc_ndcg if qp.enabled else 0.0)

    physically_feasible = bool(report.is_physically_feasible and nic_util < 0.95)
    if is_pure_recsys:
        meets_sla = bool(
            physically_feasible
            and lc_comp > 0
            and e2e_p99 <= sla.feed_e2e_p99_ms
            and slo_att >= sla.min_lc_slo_attainment
        )
    else:
        meets_sla = bool(
            physically_feasible
            and lc_comp > 0
            and e2e_p99 <= sla.lc_e2e_p99_ms
            and ttft_p99 <= sla.lc_ttft_p99_ms
            and (feed_comp == 0 or feed_p99 <= sla.feed_e2e_p99_ms)
            and slo_att >= sla.min_lc_slo_attainment
        )

    gp_per_dollar = goodput / max(hr_cost, 1e-6)
    util_gp = eff_hit * gp_per_dollar if qp.enabled else gp_per_dollar
    cost_per_1k = (hr_cost / 3600.0) / max(goodput, 1e-4) * 1000.0

    out = {
        "is_pure_recsys": is_pure_recsys,
        "is_physically_feasible": physically_feasible,
        "meets_all_sla": meets_sla,
        "num_llm_replicas": n_llm,
        "num_gr_replicas": n_gr if gr_enabled else 0,
        "num_dlrm_gpus": dlrm.total_gpus,
        "dlrm_r": dlrm.dp_replicas,
        "dlrm_s": dlrm.mp_shards,
        "dlrm_placement": report.dlrm_effective_placement,
        "dlrm_hbm_cache_gb": dlrm.hbm_cache_gb,
        "ann_s": ann.index_shards,
        "ann_r": ann.replica_groups,
        "total_gpus": int(fp["total_gpus"]),
        "num_gpu_nodes": int(fp["num_gpu_nodes"]),
        "num_cpu_nodes": int(fp["num_cpu_nodes"]),
        "gr_enabled": gr_enabled,
        "routing_policy": routing,
        "gr_beam_width": gr_beam,
        "early_exit_turn_cap": spec.get("early_exit_turn_cap"),
        "hourly_cost_usd": round(hr_cost, 2),
        "lc_goodput_qps": round(goodput, 3),
        "lc_e2e_p99_ms": round(e2e_p99, 2),
        "feed_e2e_p99_ms": round(feed_p99, 2),
        "nic_utilization": round(nic_util, 4),
        "effective_hit_at_10": round(eff_hit, 4),
        "effective_ndcg_at_10": round(eff_ndcg, 4),
        "cost_per_1k_lc_usd": round(cost_per_1k, 4),
        "goodput_per_dollar": round(gp_per_dollar, 4),
        "utility_weighted_goodput": round(util_gp, 4),
        "oom_flags": {
            "dlrm_hbm_oom": report.dlrm_hbm_oom,
            "gpu_host_dram_oom": report.gpu_host_dram_oom,
            "cpu_host_dram_oom": report.cpu_host_dram_oom,
            "local_node_oom": report.local_node_oom,
        },
    }
    out.update(task.get("extra_meta", {}))
    return out
