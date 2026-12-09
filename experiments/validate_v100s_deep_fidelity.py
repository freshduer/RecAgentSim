#!/usr/bin/env python3
"""Proof 3 (0-GPU): Deep Distribution, Time-Series & Physics Ablation Validation
against Real 3x V100S Ground Truth (Slurm Job 231636).

Computes:
  1. Full ECDF / Quantile Fidelity (p10, p25, p50, p75, p90, p95, p99)
  2. Two-sample KS statistic & Normalized Wasserstein-1 distance (W1 / GT mean)
  3. Exact per-request paired correlation (same `req_id` trace replay!) & 15s sliding-window time-series correlation
  4. Physics Ablation Study comparing:
       - Full RecAgentSim DES (continuous batching + queueing + calibrated tools, 0 magic scaling)
       - Ablation 1: No-Queueing / Isolated BS=1 Additive Model (ignores batching slowdown & queueing)
       - Ablation 2: No-Batching-Slowdown Queue (queues only at max_num_seqs=32, uses BS=1 decode latency)
  5. Outputs JSON/CSV artifacts to `data/validation_v3/` and publication-grade figure to
     `figures/fig5_v100s_deep_fidelity_cdf_ts_ablation.{png,pdf}`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rec_sim.config import SmallLLMPoolConfig, ToolNodeConfig, TopologyConfig
from rec_sim.core.session_engine import WholeSessionSimulator
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import TrajectoryLookupTable, load_arrival_trace

GT_DIR = REPO_ROOT / "data" / "ground_truth"
OUT_DIR = REPO_ROOT / "data" / "validation_v3"
FIG_DIR = REPO_ROOT / "figures"


def _rel_err_pct(sim_v: float, gt_v: float) -> float:
    return abs(sim_v - gt_v) / max(abs(gt_v), 1e-6) * 100.0


def _build_topo(gr_enabled: bool, max_num_seqs: int = 32) -> TopologyConfig:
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
                extra={"beam_width": 16},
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


def _run_ablation_no_queue_bs1(
    events: List[Any],
    bundle: HardwareCalibrationBundle,
    gr_enabled: bool,
    warmup_ms: float,
) -> pd.DataFrame:
    """Ablation 1: Pure additive isolated BS=1 model (no queueing, no batching contention)."""
    rng = np.random.default_rng(42)
    rows = []
    for ev in events:
        if ev.request_type not in ("lc", "lc_chat") or ev.arrival_time_ms < warmup_ms:
            continue
        tot_ms = 0.0
        for p_tok, d_tok in zip(ev.turn_prompt_tokens, ev.turn_decode_tokens):
            pf_ms = bundle.llm.predict_prefill_ms(batch_size=1, prompt_len=int(p_tok))
            dec_step = bundle.llm.predict_decode_step_ms(batch_size=1, avg_context_len=int(p_tok) + int(d_tok) // 2)
            tot_ms += pf_ms + max(1, int(d_tok)) * dec_step
        for tool in ev.tool_sequence:
            if tool == "ann_search":
                tot_ms += bundle.tools.sample_ann_ms(1, rng)
            elif tool == "dlrm_ranker":
                tot_ms += bundle.tools.sample_dlrm_ms(1, rng)
            elif tool == "gr_onerec" and gr_enabled:
                tot_ms += bundle.tools.sample_gr_service_ms(rng)
        tot_ms += 0.25
        rows.append({"req_id": ev.req_id, "arrival_ms": ev.arrival_time_ms, "e2e_ms": tot_ms})
    return pd.DataFrame(rows)


def _run_ablation_no_batching_slowdown(
    events: List[Any],
    bundle: HardwareCalibrationBundle,
    trace_table: TrajectoryLookupTable,
    gt: Dict[str, Any],
) -> pd.DataFrame:
    """Ablation 2: Full DES queueing & KV logic, but ignores continuous-batching decode slowdown
    (freezes decode_step_ms at BS=1 regardless of active batch size)."""
    gr_enabled = bool(gt["gr_enabled"])
    max_num_seqs = int(gt.get("max_num_seqs", 32))
    topo = _build_topo(gr_enabled=gr_enabled, max_num_seqs=max_num_seqs)

    # Temporarily patch predict_decode_step_ms on a shallow wrapper
    orig_fn = bundle.llm.predict_decode_step_ms

    def _const_decode(batch_size: int, avg_context_len: int = 512) -> float:
        return float(orig_fn(batch_size=1, avg_context_len=avg_context_len))

    bundle.llm.predict_decode_step_ms = _const_decode  # type: ignore[method-assign]
    try:
        sim = WholeSessionSimulator(
            topology=topo,
            calibration=bundle,
            trace_table=trace_table,
            sla_lc_e2e_p99_ms=float(gt.get("sla_lc_e2e_ms", 6000.0)),
            sla_lc_ttft_p99_ms=float(gt.get("sla_lc_ttft_ms", 500.0)),
            warm_cache_fraction=float(gt.get("warm_cache_fraction", 0.85)),
            enable_prefix_caching=bool(gt.get("enable_prefix_caching", False)),
            enable_chunked_prefill=bool(gt.get("enable_chunked_prefill", False)),
            dlrm_max_batch_size=1,
            seed=42,
        )
        res = sim.run(events, warmup_ms=float(gt.get("warmup_seconds", 10.0)) * 1000.0)
        return res.lc_df.copy()
    finally:
        bundle.llm.predict_decode_step_ms = orig_fn  # type: ignore[method-assign]


def _sliding_window_series(
    df: pd.DataFrame,
    t_min_s: float,
    t_max_s: float,
    bin_s: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    edges = np.arange(t_min_s, t_max_s + bin_s, bin_s)
    centers = []
    vals = []
    t_s = df["arrival_ms"].to_numpy(dtype=np.float64) / 1000.0
    lat = df["e2e_ms"].to_numpy(dtype=np.float64)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (t_s >= lo) & (t_s < hi)
        if mask.sum() >= 2:
            centers.append(0.5 * (lo + hi))
            vals.append(float(np.mean(lat[mask])))
    return np.asarray(centers), np.asarray(vals)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    gt_summaries: List[Dict[str, Any]] = json.loads((GT_DIR / "gt_summary.json").read_text(encoding="utf-8"))
    trace_table = TrajectoryLookupTable(str(REPO_ROOT / "data" / "traces" / "offline_trajectories.parquet"))
    bundle = HardwareCalibrationBundle(
        model_name="Qwen2.5-3B-Instruct",
        profile_dir=str(REPO_ROOT / "data" / "profiles"),
        ann_backend="faiss_ivf",
        ann_catalog_size=1000000,
        gr_beam_width=16,
        orchestrator_transport="grpc",
    )

    quantiles = [10, 25, 50, 75, 90, 95, 99]
    scenario_reports: List[Dict[str, Any]] = []
    cached_dfs: Dict[str, Dict[str, pd.DataFrame]] = {}

    print("=== Proof 3: V100S Deep Distribution, Time-Series & Physics Ablation ===")
    for gt in gt_summaries:
        name = gt["scenario"]
        gr_enabled = bool(gt["gr_enabled"])
        max_num_seqs = int(gt.get("max_num_seqs", 32))
        warmup_ms = float(gt.get("warmup_seconds", 10.0)) * 1000.0
        events = load_arrival_trace(str(REPO_ROOT / gt["trace_path"]))

        gt_df = pd.read_parquet(GT_DIR / f"gt_{name}_lc.parquet").sort_values("arrival_ms").reset_index(drop=True)

        # Full RecAgentSim DES
        topo = _build_topo(gr_enabled=gr_enabled, max_num_seqs=max_num_seqs)
        sim = WholeSessionSimulator(
            topology=topo,
            calibration=bundle,
            trace_table=trace_table,
            sla_lc_e2e_p99_ms=float(gt.get("sla_lc_e2e_ms", 6000.0)),
            sla_lc_ttft_p99_ms=float(gt.get("sla_lc_ttft_ms", 500.0)),
            warm_cache_fraction=float(gt.get("warm_cache_fraction", 0.85)),
            enable_prefix_caching=bool(gt.get("enable_prefix_caching", False)),
            enable_chunked_prefill=bool(gt.get("enable_chunked_prefill", False)),
            dlrm_max_batch_size=1,
            seed=42,
        )
        res = sim.run(events, warmup_ms=warmup_ms)
        sim_df = res.lc_df.sort_values("arrival_ms").reset_index(drop=True)

        # Ablation 1 & 2
        abl_nq_df = _run_ablation_no_queue_bs1(events, bundle, gr_enabled, warmup_ms)
        abl_nb_df = _run_ablation_no_batching_slowdown(events, bundle, trace_table, gt)

        cached_dfs[name] = {
            "gt": gt_df,
            "sim": sim_df,
            "abl_no_queue": abl_nq_df,
            "abl_no_batch_slowdown": abl_nb_df,
        }

        gt_e2e = gt_df["e2e_ms"].to_numpy(dtype=np.float64)
        sim_e2e = sim_df["e2e_ms"].to_numpy(dtype=np.float64)
        nq_e2e = abl_nq_df["e2e_ms"].to_numpy(dtype=np.float64)
        nb_e2e = abl_nb_df["e2e_ms"].to_numpy(dtype=np.float64)

        # Distribution tests
        ks_full = stats.ks_2samp(gt_e2e, sim_e2e)
        ks_nq = stats.ks_2samp(gt_e2e, nq_e2e)
        ks_nb = stats.ks_2samp(gt_e2e, nb_e2e)

        w1_full = float(stats.wasserstein_distance(gt_e2e, sim_e2e))
        w1_nq = float(stats.wasserstein_distance(gt_e2e, nq_e2e))
        w1_nb = float(stats.wasserstein_distance(gt_e2e, nb_e2e))
        gt_mean = float(np.mean(gt_e2e))

        q_table = {}
        for q in quantiles:
            gv = float(np.percentile(gt_e2e, q))
            sv = float(np.percentile(sim_e2e, q))
            q_table[f"p{q}"] = {
                "gt_ms": round(gv, 1),
                "sim_ms": round(sv, 1),
                "rel_err_pct": round(_rel_err_pct(sv, gv), 2),
            }

        # Exact per-request paired correlation (matching req_id!)
        merged = pd.merge(
            gt_df[["req_id", "arrival_ms", "e2e_ms", "ttft_ms"]],
            sim_df[["req_id", "e2e_ms", "ttft_ms"]],
            on="req_id",
            suffixes=("_gt", "_sim"),
        )
        req_pearson = float(stats.pearsonr(merged["e2e_ms_gt"], merged["e2e_ms_sim"])[0])
        req_spearman = float(stats.spearmanr(merged["e2e_ms_gt"], merged["e2e_ms_sim"])[0])

        # Sliding-window time-series correlation (10s bins)
        t_min_s = float(gt_df["arrival_ms"].min()) / 1000.0
        t_max_s = float(gt_df["arrival_ms"].max()) / 1000.0
        t_gt, y_gt = _sliding_window_series(gt_df, t_min_s, t_max_s, bin_s=10.0)
        t_sim, y_sim = _sliding_window_series(sim_df, t_min_s, t_max_s, bin_s=10.0)
        common_len = min(len(y_gt), len(y_sim))
        ts_pearson = float(stats.pearsonr(y_gt[:common_len], y_sim[:common_len])[0]) if common_len >= 3 else 0.0

        rep = {
            "scenario": name,
            "n_matched_requests": int(len(merged)),
            "gt_mean_ms": round(gt_mean, 1),
            "sim_mean_ms": round(float(np.mean(sim_e2e)), 1),
            "full_des": {
                "p50_err_pct": round(_rel_err_pct(float(np.percentile(sim_e2e, 50)), float(np.percentile(gt_e2e, 50))), 2),
                "p99_err_pct": round(_rel_err_pct(float(np.percentile(sim_e2e, 99)), float(np.percentile(gt_e2e, 99))), 2),
                "mean_quantile_err_pct": round(float(np.mean([q_table[f"p{q}"]["rel_err_pct"] for q in quantiles])), 2),
                "ks_stat": round(float(ks_full.statistic), 4),
                "ks_pvalue": round(float(ks_full.pvalue), 4),
                "w1_ms": round(w1_full, 1),
                "norm_w1_pct": round(w1_full / gt_mean * 100.0, 2),
                "paired_req_pearson_r": round(req_pearson, 4),
                "paired_req_spearman_rho": round(req_spearman, 4),
                "timeseries_10s_pearson_r": round(ts_pearson, 4),
            },
            "ablation_no_queue_bs1": {
                "p50_ms": round(float(np.percentile(nq_e2e, 50)), 1),
                "p99_ms": round(float(np.percentile(nq_e2e, 99)), 1),
                "p50_err_pct": round(_rel_err_pct(float(np.percentile(nq_e2e, 50)), float(np.percentile(gt_e2e, 50))), 2),
                "p99_err_pct": round(_rel_err_pct(float(np.percentile(nq_e2e, 99)), float(np.percentile(gt_e2e, 99))), 2),
                "ks_stat": round(float(ks_nq.statistic), 4),
                "norm_w1_pct": round(w1_nq / gt_mean * 100.0, 2),
            },
            "ablation_no_batch_slowdown": {
                "p50_ms": round(float(np.percentile(nb_e2e, 50)), 1),
                "p99_ms": round(float(np.percentile(nb_e2e, 99)), 1),
                "p50_err_pct": round(_rel_err_pct(float(np.percentile(nb_e2e, 50)), float(np.percentile(gt_e2e, 50))), 2),
                "p99_err_pct": round(_rel_err_pct(float(np.percentile(nb_e2e, 99)), float(np.percentile(gt_e2e, 99))), 2),
                "ks_stat": round(float(ks_nb.statistic), 4),
                "norm_w1_pct": round(w1_nb / gt_mean * 100.0, 2),
            },
            "quantiles": q_table,
        }
        scenario_reports.append(rep)
        print(
            f"  [{name:11s}] Full DES: p50_err={rep['full_des']['p50_err_pct']:5.2f}% "
            f"p99_err={rep['full_des']['p99_err_pct']:5.2f}% W1/mean={rep['full_des']['norm_w1_pct']:5.2f}% "
            f"KS={rep['full_des']['ks_stat']:.3f} req_r={req_pearson:.3f} ts_r={ts_pearson:.3f} | "
            f"NoQueue p99_err={rep['ablation_no_queue_bs1']['p99_err_pct']:5.1f}% | "
            f"NoBatchSlow p99_err={rep['ablation_no_batch_slowdown']['p99_err_pct']:5.1f}%"
        )

    # Cross-scenario rank correlation (across the 6 scenarios)
    gt_p99s = [r["quantiles"]["p99"]["gt_ms"] for r in scenario_reports]
    sim_p99s = [r["quantiles"]["p99"]["sim_ms"] for r in scenario_reports]
    gt_p50s = [r["quantiles"]["p50"]["gt_ms"] for r in scenario_reports]
    sim_p50s = [r["quantiles"]["p50"]["sim_ms"] for r in scenario_reports]

    agg = {
        "full_des_mean_p50_err_pct": round(float(np.mean([r["full_des"]["p50_err_pct"] for r in scenario_reports])), 2),
        "full_des_mean_p99_err_pct": round(float(np.mean([r["full_des"]["p99_err_pct"] for r in scenario_reports])), 2),
        "full_des_mean_all_quantiles_err_pct": round(
            float(np.mean([r["full_des"]["mean_quantile_err_pct"] for r in scenario_reports])), 2
        ),
        "full_des_mean_norm_w1_pct": round(float(np.mean([r["full_des"]["norm_w1_pct"] for r in scenario_reports])), 2),
        "full_des_mean_ks_stat": round(float(np.mean([r["full_des"]["ks_stat"] for r in scenario_reports])), 4),
        "full_des_mean_paired_req_pearson_r": round(
            float(np.mean([r["full_des"]["paired_req_pearson_r"] for r in scenario_reports])), 4
        ),
        "full_des_mean_timeseries_pearson_r": round(
            float(np.mean([r["full_des"]["timeseries_10s_pearson_r"] for r in scenario_reports])), 4
        ),
        "cross_scenario_p99_spearman_rho": round(float(stats.spearmanr(gt_p99s, sim_p99s)[0]), 4),
        "cross_scenario_p50_spearman_rho": round(float(stats.spearmanr(gt_p50s, sim_p50s)[0]), 4),
        "ablation_no_queue_mean_p50_err_pct": round(
            float(np.mean([r["ablation_no_queue_bs1"]["p50_err_pct"] for r in scenario_reports])), 2
        ),
        "ablation_no_queue_mean_p99_err_pct": round(
            float(np.mean([r["ablation_no_queue_bs1"]["p99_err_pct"] for r in scenario_reports])), 2
        ),
        "ablation_no_queue_mean_norm_w1_pct": round(
            float(np.mean([r["ablation_no_queue_bs1"]["norm_w1_pct"] for r in scenario_reports])), 2
        ),
        "ablation_no_batch_slowdown_mean_p50_err_pct": round(
            float(np.mean([r["ablation_no_batch_slowdown"]["p50_err_pct"] for r in scenario_reports])), 2
        ),
        "ablation_no_batch_slowdown_mean_p99_err_pct": round(
            float(np.mean([r["ablation_no_batch_slowdown"]["p99_err_pct"] for r in scenario_reports])), 2
        ),
        "ablation_no_batch_slowdown_mean_norm_w1_pct": round(
            float(np.mean([r["ablation_no_batch_slowdown"]["norm_w1_pct"] for r in scenario_reports])), 2
        ),
    }

    out_payload = {"aggregate": agg, "scenarios": scenario_reports}
    (OUT_DIR / "v100s_deep_fidelity_report.json").write_text(
        json.dumps(out_payload, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "scenario": r["scenario"],
                "full_p50_err_pct": r["full_des"]["p50_err_pct"],
                "full_p99_err_pct": r["full_des"]["p99_err_pct"],
                "full_norm_w1_pct": r["full_des"]["norm_w1_pct"],
                "full_ks_stat": r["full_des"]["ks_stat"],
                "paired_req_r": r["full_des"]["paired_req_pearson_r"],
                "ts_10s_r": r["full_des"]["timeseries_10s_pearson_r"],
                "no_queue_p99_err_pct": r["ablation_no_queue_bs1"]["p99_err_pct"],
                "no_batch_slow_p99_err_pct": r["ablation_no_batch_slowdown"]["p99_err_pct"],
            }
            for r in scenario_reports
        ]
    ).to_csv(OUT_DIR / "v100s_deep_fidelity_summary.csv", index=False)

    print("\n=== Aggregate Summary ===")
    for k, v in agg.items():
        print(f"  {k}: {v}")

    # ── Publication-Grade 3-Panel Figure ─────────────────────────────────────
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    # Panel A: Full ECDF Overlay for GR-ON Low / Med / High
    ax = axes[0]
    palette = [("gr_on_low", "#15803D", "Low (0.85 QPS)"), ("gr_on_med", "#1D4ED8", "Med (1.30 QPS)"), ("gr_on_high", "#B91C1C", "High (1.70 QPS)")]
    for sc, col, lbl in palette:
        g = np.sort(cached_dfs[sc]["gt"]["e2e_ms"].to_numpy() / 1000.0)
        s = np.sort(cached_dfs[sc]["sim"]["e2e_ms"].to_numpy() / 1000.0)
        y_g = np.linspace(0, 1, len(g))
        y_s = np.linspace(0, 1, len(s))
        ax.plot(g, y_g, color=col, lw=2.0, label=f"Real {lbl}")
        ax.plot(s, y_s, color=col, lw=1.7, ls="--", alpha=0.88, label=f"Sim  {lbl}")
    ax.set_title("(a) Full ECDF Alignment (GR-Enabled, 3x V100S)", fontweight="bold", pad=8)
    ax.set_xlabel("LC End-to-End Session Latency (s)")
    ax.set_ylabel("Cumulative Probability (CDF)")
    ax.grid(True)
    ax.legend(fontsize=7.5, ncol=1, loc="lower right", frameon=True, facecolor="white")

    # Panel B: Sliding-Window Dynamic Time-Series (gr_on_med & gr_on_high)
    ax = axes[1]
    for sc, col, lbl in [("gr_on_med", "#1D4ED8", "GR-ON Med"), ("gr_on_high", "#B91C1C", "GR-ON High")]:
        gt_d = cached_dfs[sc]["gt"]
        sim_d = cached_dfs[sc]["sim"]
        t0 = float(gt_d["arrival_ms"].min()) / 1000.0
        t1 = float(gt_d["arrival_ms"].max()) / 1000.0
        tg, yg = _sliding_window_series(gt_d, t0, t1, bin_s=10.0)
        ts, ys = _sliding_window_series(sim_d, t0, t1, bin_s=10.0)
        ax.plot(tg - t0, yg / 1000.0, color=col, lw=2.0, marker="o", ms=3.5, label=f"Real {lbl}")
        ax.plot(ts - t0, ys / 1000.0, color=col, lw=1.7, ls="--", marker="s", ms=3.0, alpha=0.85, label=f"Sim  {lbl}")
    ax.set_title(
        f"(b) Dynamic Queueing Time-Series (Mean r = {agg['full_des_mean_timeseries_pearson_r']:.3f})",
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("Elapsed Steady-State Window (s)")
    ax.set_ylabel("10s-Window Mean LC Latency (s)")
    ax.grid(True)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="white")

    # Panel C: Physics Ablation Error Comparison (Mean across all 6 scenarios)
    ax = axes[2]
    labels = ["p50 Rel Err", "p99 Rel Err", "Norm W1 (Dist)"]
    x = np.arange(len(labels))
    w = 0.25
    v_full = [
        agg["full_des_mean_p50_err_pct"],
        agg["full_des_mean_p99_err_pct"],
        agg["full_des_mean_norm_w1_pct"],
    ]
    v_nb = [
        agg["ablation_no_batch_slowdown_mean_p50_err_pct"],
        agg["ablation_no_batch_slowdown_mean_p99_err_pct"],
        agg["ablation_no_batch_slowdown_mean_norm_w1_pct"],
    ]
    v_nq = [
        agg["ablation_no_queue_mean_p50_err_pct"],
        agg["ablation_no_queue_mean_p99_err_pct"],
        agg["ablation_no_queue_mean_norm_w1_pct"],
    ]
    b1 = ax.bar(x - w, v_full, width=w, color="#1D4ED8", label="Full RecAgentSim DES")
    b2 = ax.bar(x, v_nb, width=w, color="#D97706", label="Ablation: No Batch Slowdown")
    b3 = ax.bar(x + w, v_nq, width=w, color="#DC2626", label="Ablation: No Queueing (BS=1)")
    ax.axhline(10.0, color="#15803D", ls=":", lw=1.3, label="10% Target Bar")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(v_nq) * 1.18)
    ax.set_title("(c) Physics Ablation (6-Scenario Mean Error)", fontweight="bold", pad=8)
    ax.set_ylabel("Error vs Real 3x V100S (%)")
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.4, loc="upper left", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_v100s_deep_fidelity_cdf_ts_ablation.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_v100s_deep_fidelity_cdf_ts_ablation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_DIR / 'fig5_v100s_deep_fidelity_cdf_ts_ablation.png'}")


if __name__ == "__main__":
    main()
