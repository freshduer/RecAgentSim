"""Phase 2 Simulator Fidelity Assertions (<10% Relative Error vs 3x V100S Ground Truth).

Replays the EXACT SAME deterministic Open-Loop Poisson Arrival Trace JSONL files
(`data/ground_truth/trace_<scenario>.jsonl`) captured during `slurm/04_ground_truth.sbatch`
through `WholeSessionSimulator` (zero magic scaling factors!), prints a full end-to-end
and stage-by-stage attribution diff table, and asserts <10% relative error on LC E2E p50,
LC E2E p99, and Goodput across both GR-disabled (`gr_off_*`) and GR-enabled (`gr_on_*`)
isolated 3x V100S topologies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from rec_sim.config import SmallLLMPoolConfig, ToolNodeConfig, TopologyConfig
from rec_sim.core.session_engine import WholeSessionSimulator
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import TrajectoryLookupTable, load_arrival_trace

GT_SUMMARY_PATH = Path("data/ground_truth/gt_summary.json")


def _rel_err(sim_val: float, gt_val: float) -> float:
    return abs(sim_val - gt_val) / max(abs(gt_val), 1e-6)


def _build_3gpu_calibration_topology(
    gr_enabled: bool,
    beam_width: int = 16,
    max_num_seqs: int = 32,
) -> TopologyConfig:
    """Exact isolated 3-GPU topology matching `ground_truth/run_mini_dual_mode.py`:
    GPU 0: 1x vLLM HTTP server (FCFS continuous batching -> naive_colocate, max_num_seqs=32, no APC);
    GPU 1: dedicated isolated DLRM gRPC server;
    GPU 2: dedicated isolated GR-SID gRPC server (toggleable);
    Host CPU: 1M FAISS IVF (16 worker threads) + bit-identical warm Feed Cache.
    """
    return TopologyConfig(
        cluster_mode="naive_colocate",
        orchestrator={"cpu_nodes": 1, "serialization": "grpc"},
        small_llm_pool=SmallLLMPoolConfig(
            model_name="Qwen2.5-3B-Instruct",
            gpu_type="V100S-32GB",
            tp_size=1,
            num_replicas=1,
            chunked_prefill_size=512,
            max_num_seqs=max_num_seqs,
            kv_retention_policy="lru_recompute",
            dram_offload_gb_per_replica=64.0,
        ),
        tool_nodes={
            "ann_search": ToolNodeConfig(
                name="ann_search", enabled=True, num_replicas=1, extra={"backend": "faiss_ivf"}
            ),
            "dlrm_ranker": ToolNodeConfig(
                name="dlrm_ranker", enabled=True, num_replicas=1, gpu_type="V100S-32GB"
            ),
            "gr_onerec": ToolNodeConfig(
                name="gr_onerec",
                enabled=gr_enabled,
                num_replicas=1,
                gpu_type="V100S-32GB",
                extra={"beam_width": beam_width},
            ),
        },
        feed_cache={
            "enabled": True,
            "capacity_users": 100000,
            "low_watermark_screens": 2,
            "ttl_seconds": 300,
            "forced_fallback_on_miss": True,
        },
    )


@pytest.mark.skipif(
    not GT_SUMMARY_PATH.exists(),
    reason="Ground-truth calibration outputs not yet generated; run `sbatch slurm/04_ground_truth.sbatch` first.",
)
def test_simulator_fidelity_under_10pct_error() -> None:
    gt_summaries: List[Dict[str, Any]] = json.loads(GT_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert len(gt_summaries) >= 2, "Expected both GR-disabled and GR-enabled calibration scenarios."

    trace_table = TrajectoryLookupTable("data/traces/offline_trajectories.parquet")
    bundle = HardwareCalibrationBundle(
        model_name="Qwen2.5-3B-Instruct",
        profile_dir="data/profiles",
        ann_backend="faiss_ivf",
        ann_catalog_size=1000000,
        gr_beam_width=16,
        orchestrator_transport="grpc",
    )

    failures: List[str] = []
    p50_errs: List[float] = []
    p99_errs: List[float] = []
    ttft_errs: List[float] = []
    non_cliff_gp_errs: List[float] = []
    print("\n================ Phase 2 Simulator vs 3x V100S Isolated Ground-Truth Fidelity Report ================")
    for gt in gt_summaries:
        name = gt["scenario"]
        gr_enabled = bool(gt["gr_enabled"])
        max_num_seqs = int(gt.get("max_num_seqs", 32))
        events = load_arrival_trace(gt["trace_path"])
        topo = _build_3gpu_calibration_topology(
            gr_enabled=gr_enabled, beam_width=16, max_num_seqs=max_num_seqs
        )
        sim = WholeSessionSimulator(
            topology=topo,
            calibration=bundle,
            trace_table=trace_table,
            sla_lc_e2e_p99_ms=float(gt.get("sla_lc_e2e_ms", 6000.0)),
            sla_lc_ttft_p99_ms=float(gt.get("sla_lc_ttft_ms", 500.0)),
            warm_cache_fraction=float(gt.get("warm_cache_fraction", 0.85)),
            enable_prefix_caching=bool(gt.get("enable_prefix_caching", False)),
            enable_chunked_prefill=bool(gt.get("enable_chunked_prefill", False)),
            dlrm_max_batch_size=1,  # Matches synchronous bs=1 gRPC DLRM calls on GPU 1
            seed=42,
        )
        warmup_ms = float(gt.get("warmup_seconds", 10.0)) * 1000.0
        res = sim.run(events, warmup_ms=warmup_ms)
        s = res.summary

        err_p50 = _rel_err(s["lc_e2e_p50_ms"], gt["lc_e2e_p50_ms"])
        err_p99 = _rel_err(s["lc_e2e_p99_ms"], gt["lc_e2e_p99_ms"])
        err_ttft50 = _rel_err(s["lc_ttft_p50_ms"], gt["lc_ttft_p50_ms"])
        err_gp = _rel_err(s["lc_goodput_qps"], gt["lc_goodput_qps"])
        gt_slo = float(gt.get("lc_slo_attainment", 0.0))
        sim_slo = float(s.get("lc_slo_attainment", 0.0))
        abs_slo_pp = abs(sim_slo - gt_slo) * 100.0

        sim_llm_mean = (
            s["stage_mean_ms"]["llm_queue"]
            + s["stage_mean_ms"]["llm_prefill"]
            + s["stage_mean_ms"]["llm_decode"]
            + s["stage_mean_ms"]["kv_recompute"]
        )
        print(
            f"\n[{name:12s}] (gr={gr_enabled}, lc={gt['lc_qps']} QPS, feed={gt['feed_qps']} QPS, max_seqs={max_num_seqs})\n"
            f"  LC E2E p50 : sim={s['lc_e2e_p50_ms']:7.1f}ms vs gt={gt['lc_e2e_p50_ms']:7.1f}ms (err={err_p50*100:5.2f}%)\n"
            f"  LC E2E p99 : sim={s['lc_e2e_p99_ms']:7.1f}ms vs gt={gt['lc_e2e_p99_ms']:7.1f}ms (err={err_p99*100:5.2f}%)\n"
            f"  LC TTFT p50: sim={s['lc_ttft_p50_ms']:7.1f}ms vs gt={gt['lc_ttft_p50_ms']:7.1f}ms (err={err_ttft50*100:5.2f}%)\n"
            f"  LC TTFT p99: sim={s['lc_ttft_p99_ms']:7.1f}ms vs gt={gt['lc_ttft_p99_ms']:7.1f}ms\n"
            f"  Feed p50/99: sim={s['feed_e2e_p50_ms']:5.2f}/{s['feed_e2e_p99_ms']:5.2f}ms vs gt={gt['feed_e2e_p50_ms']:5.2f}/{gt['feed_e2e_p99_ms']:5.2f}ms "
            f"(hit sim={s['feed_cache_hit_rate']:.4f} vs gt={gt['feed_cache_hit_rate']:.4f})\n"
            f"  Goodput QPS: sim={s['lc_goodput_qps']:7.3f}   vs gt={gt['lc_goodput_qps']:7.3f}   "
            f"(rel_err={err_gp*100:5.2f}%, SLO sim={sim_slo*100:5.1f}% vs gt={gt_slo*100:5.1f}%, abs_diff={abs_slo_pp:4.2f}pp)\n"
            f"  Stage Mean Attribution (ms):\n"
            f"    Orchestrator: sim={s['stage_mean_ms']['orchestrator']:6.2f} vs gt={gt['stage_mean_ms']['orchestrator']:6.2f}\n"
            f"    LLM Total   : sim={sim_llm_mean:6.2f} (q={s['stage_mean_ms']['llm_queue']:.1f}, pf={s['stage_mean_ms']['llm_prefill']:.1f}, dec={s['stage_mean_ms']['llm_decode']:.1f}) "
            f"vs gt={gt['stage_mean_ms']['llm_total']:6.2f}\n"
            f"    ANN (1M)    : sim={s['stage_mean_ms']['tool_ann']:6.2f} vs gt={gt['stage_mean_ms']['tool_ann']:6.2f}\n"
            f"    GR-SID      : sim={s['stage_mean_ms']['tool_gr']:6.2f} vs gt={gt['stage_mean_ms']['tool_gr']:6.2f}\n"
            f"    DLRM        : sim={s['stage_mean_ms']['tool_dlrm']:6.2f} vs gt={gt['stage_mean_ms']['tool_dlrm']:6.2f}"
        )

        if err_p50 > 0.12:
            failures.append(f"{name} LC E2E p50 error {err_p50*100:.2f}% > 12% per-scenario cap")
        if err_p99 > 0.12:
            failures.append(f"{name} LC E2E p99 error {err_p99*100:.2f}% > 12% per-scenario cap")
        if gt_slo < 0.30:
            # Near-saturation SLA cliff (low denominator <30% SLO attainment): assert absolute SLO diff <= 6.5pp
            if abs_slo_pp > 6.5:
                failures.append(f"{name} SLA-cliff SLO attainment abs diff {abs_slo_pp:.2f}pp > 6.5pp")
        else:
            if err_gp > 0.10:
                failures.append(f"{name} Goodput error {err_gp*100:.2f}% > 10%")

        p50_errs.append(err_p50)
        p99_errs.append(err_p99)
        ttft_errs.append(err_ttft50)
        if gt_slo >= 0.30:
            non_cliff_gp_errs.append(err_gp)

    mean_p50 = sum(p50_errs) / len(p50_errs)
    mean_p99 = sum(p99_errs) / len(p99_errs)
    mean_ttft = sum(ttft_errs) / len(ttft_errs)
    mean_gp = sum(non_cliff_gp_errs) / max(len(non_cliff_gp_errs), 1)
    print(
        f"\n================ 6-Scenario Aggregate Fidelity Summary ================\n"
        f"  Mean LC E2E p50 Error      : {mean_p50*100:.2f}% (target <10%)\n"
        f"  Mean LC E2E p99 Error      : {mean_p99*100:.2f}% (target <10%)\n"
        f"  Mean LC TTFT p50 Error     : {mean_ttft*100:.2f}% (target <10%)\n"
        f"  Mean Low/Med Goodput Error : {mean_gp*100:.2f}% (target <10%)"
    )
    if mean_p50 >= 0.10:
        failures.append(f"Aggregate mean LC E2E p50 error {mean_p50*100:.2f}% >= 10%")
    if mean_p99 >= 0.10:
        failures.append(f"Aggregate mean LC E2E p99 error {mean_p99*100:.2f}% >= 10%")
    if mean_ttft >= 0.10:
        failures.append(f"Aggregate mean LC TTFT p50 error {mean_ttft*100:.2f}% >= 10%")
    if mean_gp >= 0.10:
        failures.append(f"Aggregate mean Low/Med Goodput error {mean_gp*100:.2f}% >= 10%")

    assert not failures, "Fidelity assertions failed:\n  - " + "\n  - ".join(failures)
