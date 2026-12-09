#!/usr/bin/env python3
"""Phase 3 Large-Scale Pure-CPU Auto-Planner & 4 Paper Experiments (0 GPU).

Produces all quantitative CSV artifacts in `data/results_phase3/` for MLSys/EuroSys figures:
  - Exp 1: Four Cluster Architectures & Flash-Sale Fallback Storm Cascade (16 & 32 GPUs)
  - Exp 2: Pluggable GR-SID 3D Pareto Frontier (Vidur-Search Binary Search) & Crossover QPS
  - Exp 3: High-Concurrency Waiting-Session KV Policy Showdown on Qwen2.5-7B (9.74 GiB HBM Cliff)
  - Exp 4: (a) Control-Plane Protocol Sensitivity (`http_json` vs `grpc` at 100-600 QPS)
           (b) User Churn / Inventory Drift Staleness-Aware BE Cancellation Sweep

Supports `--dry-run` for fast ~10s unit-test verification and `--workers N` for multi-core Slurm CPU runs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rec_sim.core.session_engine import WholeSessionSimulator
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import TrajectoryLookupTable, generate_open_loop_trace
from rec_sim.planner.rec_search import (
    CandidateConfig,
    RecAutoPlanner,
    SLAConstraints,
    compute_pareto_frontier_3d,
)


def run_exp1_cluster_modes_and_storm(
    planner: RecAutoPlanner,
    out_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Exp 1: 4 Cluster Architectures under Steady + Flash-Sale Fallback Storm (16 & 32 V100S)."""
    print("\n[Exp 1] Running 4 Cluster Modes & Flash-Sale Fallback Storm Cascade...", flush=True)
    sla = SLAConstraints(lc_e2e_p99_ms=6000.0, lc_ttft_p99_ms=500.0, feed_e2e_p99_ms=100.0, min_lc_slo_attainment=0.90)
    dur_s = 25.0 if dry_run else 75.0
    warmup_s = 5.0 if dry_run else 10.0

    def _mode_candidate(cid: str, mode: str, n_llm: int, n_gr: int, n_dlrm: int, warm: float) -> CandidateConfig:
        is_coord = mode == "dual_mode_shared"
        return CandidateConfig(
            candidate_id=cid,
            cluster_mode=mode,
            llm_model="Qwen2.5-3B-Instruct",
            gpu_type="V100S-32GB",
            num_llm_replicas=n_llm,
            num_gr_replicas=n_gr,
            num_dlrm_replicas=n_dlrm,
            num_ann_replicas=max(2, n_dlrm),
            cpu_nodes=max(2, n_dlrm),
            gr_enabled=True,
            routing_policy="adaptive",
            adaptive_gr_fraction=0.50,
            gr_beam_width=16,
            kv_policy="dram_offload" if is_coord else "lru_recompute",
            max_num_seqs=32,
            adaptive_early_exit_queue_threshold=10 if is_coord else None,
            be_staleness_deadline_ms=4000.0,
            enable_staleness_expiry=True,
            warm_cache_fraction=warm,
            dlrm_max_batch_size=32,
        )

    modes = [
        ("static_split", "Static-Split"),
        ("naive_colocate", "Naive-Colocate"),
        ("sota_prio", "SOTA-Prio"),
        ("dual_mode_shared", "DualMode-Coord"),
    ]

    tasks: List[Dict[str, Any]] = []
    # 1A: 16-GPU steady load sweep
    qps_grid_16 = [12.0, 20.0] if dry_run else [10.0, 14.0, 18.0, 22.0, 26.0]
    for q in qps_grid_16:
        for mode_key, label in modes:
            tasks.append(
                {
                    "candidate": _mode_candidate(f"exp1_16g_{mode_key}_q{int(q)}", mode_key, 12, 2, 2, warm=0.78),
                    "lc_qps": q,
                    "feed_qps": q * 10.0,
                    "duration_seconds": dur_s,
                    "warmup_seconds": warmup_s,
                    "sla": sla,
                    "active_user_pool": 4000,
                    "seed": 1100 + int(q),
                    "extra_meta": {"regime": "steady_16gpu", "arch_label": label},
                }
            )

    # 1B: 16-GPU & 32-GPU Flash-Sale Fallback Storm (3.0x LC + 3.5x Feed surge in middle window)
    storm_specs = (
        [(16, 12, 2, 2, 14.0, 150.0, "flash_sale_16gpu")]
        if dry_run
        else [
            (16, 12, 2, 2, 14.0, 150.0, "flash_sale_16gpu"),
            (32, 24, 4, 4, 28.0, 300.0, "flash_sale_32gpu"),
        ]
    )
    storm_burst = (
        [{"start_second": 10.0, "end_second": 18.0, "lc_multiplier": 2.8, "feed_multiplier": 3.2}]
        if dry_run
        else [{"start_second": 25.0, "end_second": 45.0, "lc_multiplier": 3.0, "feed_multiplier": 3.5}]
    )
    for ng, n_llm, n_gr, n_dlrm, base_lc, base_feed, reg_name in storm_specs:
        for mode_key, label in modes:
            tasks.append(
                {
                    "candidate": _mode_candidate(f"exp1_{ng}g_storm_{mode_key}", mode_key, n_llm, n_gr, n_dlrm, warm=0.55),
                    "lc_qps": base_lc,
                    "feed_qps": base_feed,
                    "duration_seconds": dur_s,
                    "warmup_seconds": warmup_s,
                    "sla": sla,
                    "bursts": storm_burst,
                    "active_user_pool": 5000 if ng == 16 else 9000,
                    "seed": 1200 + ng,
                    "extra_meta": {"regime": reg_name, "arch_label": label},
                }
            )

    df = planner.evaluate_fixed_grid(tasks)
    out_csv = out_dir / "exp1_cluster_modes_fallback_storm.csv"
    df.to_csv(out_csv, index=False)

    # 1C: 1-second resolution Flash-Sale time-series trace (16 GPUs) for direct visual storm plot
    trace_table = TrajectoryLookupTable(planner.trace_parquet)
    bundle = HardwareCalibrationBundle(
        model_name="Qwen2.5-3B-Instruct",
        profile_dir=planner.profile_dir,
        ann_backend="faiss_ivf",
        ann_catalog_size=1000000,
        gr_beam_width=16,
        orchestrator_transport="grpc",
        fast_init=True,
    )
    ts_dur = 25.0 if dry_run else 75.0
    ts_events = generate_open_loop_trace(
        lc_qps=14.0,
        feed_qps=150.0,
        duration_seconds=ts_dur,
        gr_enabled=True,
        trace_table=trace_table,
        routing_policy="adaptive",
        adaptive_gr_fraction=0.50,
        active_user_pool=5000,
        bursts=storm_burst,
        seed=1216,
    )
    ts_rows: List[Dict[str, Any]] = []
    bin_s = 2.0
    n_bins = int(ts_dur // bin_s)
    for mode_key, label in modes:
        cand = _mode_candidate(f"ts_{mode_key}", mode_key, 12, 2, 2, warm=0.55)
        sim = WholeSessionSimulator(
            topology=cand.to_topology(),
            calibration=bundle,
            trace_table=trace_table,
            adaptive_early_exit_queue_threshold=cand.adaptive_early_exit_queue_threshold,
            be_staleness_deadline_ms=cand.be_staleness_deadline_ms,
            sla_lc_e2e_p99_ms=sla.lc_e2e_p99_ms,
            sla_lc_ttft_p99_ms=sla.lc_ttft_p99_ms,
            sla_feed_fallback_ms=sla.feed_e2e_p99_ms,
            warm_cache_fraction=cand.warm_cache_fraction,
            enable_staleness_expiry=True,
            dlrm_max_batch_size=32,
            seed=1216,
        )
        res = sim.run(ts_events, warmup_ms=0.0)
        for b in range(n_bins):
            t0_ms = b * bin_s * 1000.0
            t1_ms = (b + 1) * bin_s * 1000.0
            lc_sub = res.lc_df[(res.lc_df["arrival_ms"] >= t0_ms) & (res.lc_df["arrival_ms"] < t1_ms)]
            fd_sub = res.feed_df[(res.feed_df["arrival_ms"] >= t0_ms) & (res.feed_df["arrival_ms"] < t1_ms)]
            ts_rows.append(
                {
                    "cluster_mode": mode_key,
                    "arch_label": label,
                    "time_sec": b * bin_s + 0.5 * bin_s,
                    "lc_count": int(len(lc_sub)),
                    "lc_e2e_p50_ms": round(float(np.percentile(lc_sub["e2e_ms"], 50)), 2) if not lc_sub.empty else 0.0,
                    "lc_e2e_p99_ms": round(float(np.percentile(lc_sub["e2e_ms"], 99)), 2) if not lc_sub.empty else 0.0,
                    "lc_slo_attainment": round(float(lc_sub["meets_slo"].mean()), 4) if not lc_sub.empty else 0.0,
                    "feed_cache_hit_rate": round(float(fd_sub["cache_hit"].mean()), 4) if not fd_sub.empty else 0.0,
                    "feed_fallback_rate": round(float(fd_sub["is_fallback"].mean()), 4) if not fd_sub.empty else 0.0,
                    "feed_e2e_p99_ms": round(float(np.percentile(fd_sub["e2e_ms"], 99)), 2) if not fd_sub.empty else 0.0,
                }
            )
    ts_csv = out_dir / "exp1_fallback_storm_timeseries.csv"
    pd.DataFrame(ts_rows).to_csv(ts_csv, index=False)
    print(f"[Exp 1] Saved {len(df)} summary rows -> {out_csv} & {len(ts_rows)} timeseries bins -> {ts_csv}", flush=True)
    return {"exp1_rows": len(df), "exp1_ts_rows": len(ts_rows)}


def run_exp2_gr_pareto_and_crossover(
    planner: RecAutoPlanner,
    out_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Exp 2: Vidur-Search 3D Pareto Frontier over GR-SID Ratio / Beam / Turn-2 Early Exit + Crossover QPS."""
    print("\n[Exp 2] Running Vidur-Search 3D Pareto Optimization & GR-SID Crossover Sweep...", flush=True)
    sla = SLAConstraints(lc_e2e_p99_ms=6000.0, lc_ttft_p99_ms=500.0, feed_e2e_p99_ms=100.0, min_lc_slo_attainment=0.90)
    dur_s = 25.0 if dry_run else 60.0
    warmup_s = 5.0 if dry_run else 10.0
    max_iters = 3 if dry_run else 7

    # 2A: Global 16-GPU & 32-GPU candidate topology space for Vidur-Search binary search
    candidates_16: List[CandidateConfig] = []
    # (i) GR-Disabled baselines (all budget to Small-LLM + DLRM)
    for n_llm, n_dlrm in ([(14, 2)] if dry_run else [(14, 2), (15, 1)]):
        for ee in (None, 2):
            ee_tag = "ee2" if ee == 2 else "full"
            candidates_16.append(
                CandidateConfig(
                    candidate_id=f"g16_ann_l{n_llm}_d{n_dlrm}_{ee_tag}",
                    cluster_mode="dual_mode_shared",
                    num_llm_replicas=n_llm,
                    num_gr_replicas=0,
                    num_dlrm_replicas=n_dlrm,
                    num_ann_replicas=2,
                    cpu_nodes=2,
                    gr_enabled=False,
                    routing_policy="ann_only",
                    kv_policy="dram_offload",
                    early_exit_turn_cap=ee,
                    warm_cache_fraction=0.85,
                )
            )
    # (ii) GR-Enabled ratios, routing policies, beam widths, and Turn-2 early exit
    ratios_16 = [(12, 2, 2), (10, 4, 2)] if dry_run else [(12, 2, 2), (10, 4, 2), (8, 6, 2)]
    beams = [8, 16] if dry_run else [4, 8, 16, 32]
    routings = [("adaptive", 0.50), ("gr_only", 1.0)]
    for n_llm, n_gr, n_dlrm in ratios_16:
        for rpol, frac in routings:
            for bw in beams:
                for ee in ([None, 2] if (not dry_run or bw == 16) else [None]):
                    ee_tag = "ee2" if ee == 2 else "full"
                    candidates_16.append(
                        CandidateConfig(
                            candidate_id=f"g16_{rpol}_l{n_llm}_g{n_gr}_d{n_dlrm}_b{bw}_{ee_tag}",
                            cluster_mode="dual_mode_shared",
                            num_llm_replicas=n_llm,
                            num_gr_replicas=n_gr,
                            num_dlrm_replicas=n_dlrm,
                            num_ann_replicas=2,
                            cpu_nodes=2,
                            gr_enabled=True,
                            routing_policy=rpol,
                            adaptive_gr_fraction=frac,
                            gr_beam_width=bw,
                            kv_policy="dram_offload",
                            early_exit_turn_cap=ee,
                            warm_cache_fraction=0.85,
                        )
                    )

    df_16 = planner.binary_search_capacity(
        candidates=candidates_16,
        qps_min=4.0,
        qps_max=42.0,
        feed_to_lc_ratio=8.0,
        duration_seconds=dur_s,
        warmup_seconds=warmup_s,
        sla=sla,
        max_iters=max_iters,
        active_user_pool=4000,
        seed=2100,
    )
    df_16["budget_gpus"] = 16

    # Also run 32-GPU budget sweep (key ratios) in full mode
    dfs = [df_16]
    if not dry_run:
        candidates_32: List[CandidateConfig] = []
        for ee in (None, 2):
            ee_tag = "ee2" if ee == 2 else "full"
            candidates_32.append(
                CandidateConfig(
                    candidate_id=f"g32_ann_l28_d4_{ee_tag}",
                    cluster_mode="dual_mode_shared",
                    num_llm_replicas=28,
                    num_gr_replicas=0,
                    num_dlrm_replicas=4,
                    num_ann_replicas=4,
                    cpu_nodes=4,
                    gr_enabled=False,
                    routing_policy="ann_only",
                    kv_policy="dram_offload",
                    early_exit_turn_cap=ee,
                    warm_cache_fraction=0.85,
                )
            )
        for n_llm, n_gr, n_dlrm in [(24, 4, 4), (20, 8, 4), (16, 12, 4)]:
            for rpol, frac in [("adaptive", 0.50), ("gr_only", 1.0)]:
                for bw in (8, 16, 32):
                    for ee in (None, 2):
                        ee_tag = "ee2" if ee == 2 else "full"
                        candidates_32.append(
                            CandidateConfig(
                                candidate_id=f"g32_{rpol}_l{n_llm}_g{n_gr}_d{n_dlrm}_b{bw}_{ee_tag}",
                                cluster_mode="dual_mode_shared",
                                num_llm_replicas=n_llm,
                                num_gr_replicas=n_gr,
                                num_dlrm_replicas=n_dlrm,
                                num_ann_replicas=4,
                                cpu_nodes=4,
                                gr_enabled=True,
                                routing_policy=rpol,
                                adaptive_gr_fraction=frac,
                                gr_beam_width=bw,
                                kv_policy="dram_offload",
                                early_exit_turn_cap=ee,
                                warm_cache_fraction=0.85,
                            )
                        )
        df_32 = planner.binary_search_capacity(
            candidates=candidates_32,
            qps_min=8.0,
            qps_max=84.0,
            feed_to_lc_ratio=8.0,
            duration_seconds=dur_s,
            warmup_seconds=warmup_s,
            sla=sla,
            max_iters=max_iters,
            active_user_pool=8000,
            seed=2200,
        )
        df_32["budget_gpus"] = 32
        dfs.append(df_32)

    df_pareto = pd.concat(dfs, ignore_index=True)
    # Recompute global Pareto flag per GPU budget
    out_parts = []
    for b_gpus, sub in df_pareto.groupby("budget_gpus", sort=True):
        out_parts.append(compute_pareto_frontier_3d(sub))
    df_pareto = pd.concat(out_parts, ignore_index=True)
    pareto_csv = out_dir / "exp2_gr_pareto_3d.csv"
    df_pareto.to_csv(pareto_csv, index=False)

    # 2B: Fixed 16-GPU QPS crossover sweep ("when is GR-SID worth it vs scaling LLM/Early-Exit?")
    crossover_cands = [
        (
            "ANN-Only (14L+0G+2D)",
            CandidateConfig(
                candidate_id="xover_ann_14_0_2",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=14, num_gr_replicas=0, num_dlrm_replicas=2, num_ann_replicas=2, cpu_nodes=2,
                gr_enabled=False, routing_policy="ann_only", kv_policy="dram_offload", early_exit_turn_cap=None,
            ),
        ),
        (
            "GR-Only B16 (10L+4G+2D)",
            CandidateConfig(
                candidate_id="xover_gr_only_10_4_2",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=10, num_gr_replicas=4, num_dlrm_replicas=2, num_ann_replicas=2, cpu_nodes=2,
                gr_enabled=True, routing_policy="gr_only", adaptive_gr_fraction=1.0, gr_beam_width=16,
                kv_policy="dram_offload", early_exit_turn_cap=None,
            ),
        ),
        (
            "Hybrid GR B16 (12L+2G+2D)",
            CandidateConfig(
                candidate_id="xover_hybrid_12_2_2",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=12, num_gr_replicas=2, num_dlrm_replicas=2, num_ann_replicas=2, cpu_nodes=2,
                gr_enabled=True, routing_policy="adaptive", adaptive_gr_fraction=0.50, gr_beam_width=16,
                kv_policy="dram_offload", early_exit_turn_cap=None,
            ),
        ),
        (
            "GR-Only B16 + Turn-2 EE (10L+4G+2D)",
            CandidateConfig(
                candidate_id="xover_gr_ee2_10_4_2",
                cluster_mode="dual_mode_shared",
                num_llm_replicas=10, num_gr_replicas=4, num_dlrm_replicas=2, num_ann_replicas=2, cpu_nodes=2,
                gr_enabled=True, routing_policy="gr_only", adaptive_gr_fraction=1.0, gr_beam_width=16,
                kv_policy="dram_offload", early_exit_turn_cap=2,
            ),
        ),
    ]
    xover_qps = [8.0, 16.0, 24.0] if dry_run else [6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 28.0, 32.0]
    xover_tasks = [
        {
            "candidate": cand,
            "lc_qps": q,
            "feed_qps": q * 8.0,
            "duration_seconds": dur_s,
            "warmup_seconds": warmup_s,
            "sla": sla,
            "active_user_pool": 4000,
            "seed": 2300 + int(q),
            "extra_meta": {"config_label": label},
        }
        for q in xover_qps
        for label, cand in crossover_cands
    ]
    df_xover = planner.evaluate_fixed_grid(xover_tasks)
    xover_csv = out_dir / "exp2_gr_crossover_qps.csv"
    df_xover.to_csv(xover_csv, index=False)
    print(
        f"[Exp 2] Saved {len(df_pareto)} Pareto candidates ({int(df_pareto['is_pareto_optimal'].sum())} optimal) -> {pareto_csv} "
        f"& {len(df_xover)} crossover rows -> {xover_csv}",
        flush=True,
    )
    return {"exp2_pareto_rows": len(df_pareto), "exp2_xover_rows": len(df_xover)}


def run_exp3_kv_policies_7b_cliff(
    planner: RecAutoPlanner,
    out_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Exp 3: Qwen2.5-7B High-Concurrency Waiting-Session KV Policy Showdown (9.74 GiB HBM Cliff)."""
    print("\n[Exp 3] Running Qwen2.5-7B High-Concurrency KV Policy Showdown (9.74 GiB HBM Cliff)...", flush=True)
    # 7B on V100S-32GB has 9.69 GiB (9,923 MB) usable KV HBM (56 KB/tok).
    # Realistic 4K-context structured JSON agentic RecSys (`min_prompt_tokens=3072` -> [3072, 3584, 4096],
    # ~196-224 MB KV/session, shared APC system/catalog prefix=2560, concise JSON outputs `decode_scale=0.25`)
    # with adaptive fast ANN (3ms) + slow heavy-tail GR-SID (beam=32) mix:
    # - 4-7.5 QPS: strong positive Goodput (4-7+ QPS) approaching & crossing the 9.69 GiB cliff;
    # - 9-12.5 QPS: severe HBM cliff (400-1,100+ LRU evictions, 811ms recompute vs 16ms PCIe reload, 4x p99 gap).
    sla = SLAConstraints(lc_e2e_p99_ms=12000.0, lc_ttft_p99_ms=2500.0, feed_e2e_p99_ms=100.0, min_lc_slo_attainment=0.90)
    dur_s = 30.0 if dry_run else 60.0
    warmup_s = 5.0 if dry_run else 10.0

    policies = [
        ("lru_recompute", "LRU-Recompute"),
        ("cdf_lease", "CDF-Lease (Continuum)"),
        ("semantic_hint", "Semantic-Hint (Sutradhara)"),
        ("dram_offload", "DRAM-Offload (PCIe 11-15x)"),
    ]
    qps_grid = [4.0, 10.0] if dry_run else [4.0, 6.0, 7.5, 9.0, 10.5, 12.5]

    tasks: List[Dict[str, Any]] = []
    for q in qps_grid:
        for pol_key, pol_label in policies:
            cand = CandidateConfig(
                candidate_id=f"exp3_7b_{pol_key}_q{q:.1f}",
                cluster_mode="sota_prio",
                llm_model="Qwen2.5-7B-Instruct",
                gpu_type="V100S-32GB",
                num_llm_replicas=4,
                num_gr_replicas=2,
                num_dlrm_replicas=1,
                num_ann_replicas=2,
                cpu_nodes=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=32,
                kv_policy=pol_key,
                dram_offload_gb=64.0,
                max_num_seqs=48,
                early_exit_turn_cap=None,
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                context_token_scale=4.0,
                min_prompt_tokens=3072,
                decode_token_scale=0.25,
                shared_system_prefix_tokens=2560,
                warm_cache_fraction=0.60,
                be_staleness_deadline_ms=20000.0,
            )
            tasks.append(
                {
                    "candidate": cand,
                    "lc_qps": q,
                    "feed_qps": q * 6.0,
                    "duration_seconds": dur_s,
                    "warmup_seconds": warmup_s,
                    "sla": sla,
                    "active_user_pool": 2500,
                    "seed": 3100 + int(q * 10),
                    "extra_meta": {"policy_label": pol_label, "context_token_scale": 4.0},
                }
            )

    df = planner.evaluate_fixed_grid(tasks)
    out_csv = out_dir / "exp3_kv_policies_7b.csv"
    df.to_csv(out_csv, index=False)
    print(f"[Exp 3] Saved {len(df)} Qwen2.5-7B KV policy rows -> {out_csv}", flush=True)
    return {"exp3_rows": len(df)}


def run_exp4_protocol_and_staleness(
    planner: RecAutoPlanner,
    out_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Exp 4: (a) Control-Plane Protocol (`http_json` vs `grpc`) at High QPS;
    (b) User Churn / Inventory Drift & Staleness-Aware BE Cancellation."""
    print("\n[Exp 4] Running Control-Plane Protocol Sensitivity & Staleness Cancellation Sweep...", flush=True)
    sla = SLAConstraints(lc_e2e_p99_ms=6000.0, lc_ttft_p99_ms=500.0, feed_e2e_p99_ms=100.0, min_lc_slo_attainment=0.90)
    dur_s = 20.0 if dry_run else 50.0
    warmup_s = 4.0 if dry_run else 10.0

    # 4A: Control-plane transport sensitivity across 100 - 600 total QPS (32-GPU high-throughput cluster)
    feed_qps_grid = [150.0, 500.0] if dry_run else [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    tasks_4a: List[Dict[str, Any]] = []
    for fq in feed_qps_grid:
        lq = max(8.0, fq * 0.08)
        for proto in ("http_json", "grpc"):
            cand = CandidateConfig(
                candidate_id=f"exp4a_{proto}_fq{int(fq)}",
                cluster_mode="dual_mode_shared",
                llm_model="Qwen2.5-3B-Instruct",
                gpu_type="V100S-32GB",
                num_llm_replicas=26,
                num_gr_replicas=2,
                num_dlrm_replicas=4,
                num_ann_replicas=4,
                cpu_nodes=1,  # Single Python async orchestrator exposing event-loop + transport ceiling
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=16,
                kv_policy="dram_offload",
                early_exit_turn_cap=2,
                orchestrator_protocol=proto,
                warm_cache_fraction=0.70,
                dlrm_max_batch_size=32,
            )
            tasks_4a.append(
                {
                    "candidate": cand,
                    "lc_qps": lq,
                    "feed_qps": fq,
                    "duration_seconds": dur_s,
                    "warmup_seconds": warmup_s,
                    "sla": sla,
                    "active_user_pool": 8000,
                    "seed": 4100 + int(fq),
                    "extra_meta": {"total_arrival_qps": round(lq + fq, 1)},
                }
            )
    df_4a = planner.evaluate_fixed_grid(tasks_4a)
    csv_4a = out_dir / "exp4a_control_plane_protocol.csv"
    df_4a.to_csv(csv_4a, index=False)

    # 4B: User Churn / Inventory Drift Staleness Sweep (Staleness-Aware BE Cancellation vs No Cancel)
    deadlines_ms = [2500.0, 6000.0] if dry_run else [2000.0, 3000.0, 4500.0, 6500.0, 10000.0]
    burst_4b = (
        [{"start_second": 8.0, "end_second": 20.0, "lc_multiplier": 1.5, "feed_multiplier": 1.8}]
        if dry_run
        else [{"start_second": 15.0, "end_second": 45.0, "lc_multiplier": 1.5, "feed_multiplier": 1.8}]
    )
    tasks_4b: List[Dict[str, Any]] = []
    for dl in deadlines_ms:
        # Express drift/churn intensity as expected staleness rate (1 / deadline_sec)
        churn_rate_per_min = round(60000.0 / dl, 2)
        for mode_key, label in [
            ("sota_prio", "No-Cancel (SOTA-Prio)"),
            ("dual_mode_shared", "Staleness-Aware Cancel (DualMode)"),
        ]:
            cand = CandidateConfig(
                candidate_id=f"exp4b_{mode_key}_dl{int(dl)}",
                cluster_mode=mode_key,
                llm_model="Qwen2.5-3B-Instruct",
                gpu_type="V100S-32GB",
                num_llm_replicas=12,
                num_gr_replicas=4,
                num_dlrm_replicas=2,
                num_ann_replicas=2,
                cpu_nodes=2,
                gr_enabled=True,
                routing_policy="adaptive",
                adaptive_gr_fraction=0.50,
                gr_beam_width=16,
                kv_policy="dram_offload" if mode_key == "dual_mode_shared" else "lru_recompute",
                be_staleness_deadline_ms=dl,
                enable_staleness_expiry=True,
                warm_cache_fraction=0.65,
                dlrm_max_batch_size=32,
            )
            tasks_4b.append(
                {
                    "candidate": cand,
                    "lc_qps": 14.0,
                    "feed_qps": 100.0,
                    "duration_seconds": 30.0 if dry_run else 65.0,
                    "warmup_seconds": 5.0 if dry_run else 10.0,
                    "sla": sla,
                    "bursts": burst_4b,
                    "active_user_pool": 1200,
                    "seed": 4200 + int(dl),
                    "extra_meta": {"policy_label": label, "drift_churn_rate_per_min": churn_rate_per_min},
                }
            )
    df_4b = planner.evaluate_fixed_grid(tasks_4b)
    csv_4b = out_dir / "exp4b_staleness_churn_cancellation.csv"
    df_4b.to_csv(csv_4b, index=False)
    print(f"[Exp 4] Saved {len(df_4a)} protocol rows -> {csv_4a} & {len(df_4b)} staleness rows -> {csv_4b}", flush=True)
    return {"exp4a_rows": len(df_4a), "exp4b_rows": len(df_4b)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Phase 3 Pure-CPU Auto-Planner & 4 Paper Experiments.")
    p.add_argument("--profile-dir", type=str, default="data/profiles")
    p.add_argument("--trace-parquet", type=str, default="data/traces/offline_trajectories.parquet")
    p.add_argument("--output-dir", type=str, default="data/results_phase3")
    p.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 4))))
    p.add_argument("--dry-run", action="store_true", help="Fast smoke run for unit testing")
    return p.parse_args()


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    planner = RecAutoPlanner(
        profile_dir=args.profile_dir,
        trace_parquet=args.trace_parquet,
        num_workers=args.workers,
    )
    print(
        f"====== Phase 3 Pure-CPU Experiment Suite (workers={planner.num_workers}, dry_run={args.dry_run}) ======",
        flush=True,
    )

    manifest: Dict[str, Any] = {"workers": planner.num_workers, "dry_run": args.dry_run}
    manifest.update(run_exp1_cluster_modes_and_storm(planner, out_dir, dry_run=args.dry_run))
    manifest.update(run_exp2_gr_pareto_and_crossover(planner, out_dir, dry_run=args.dry_run))
    manifest.update(run_exp3_kv_policies_7b_cliff(planner, out_dir, dry_run=args.dry_run))
    manifest.update(run_exp4_protocol_and_staleness(planner, out_dir, dry_run=args.dry_run))
    manifest["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    manifest_path = out_dir / "phase3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Phase 3 completed in {manifest['elapsed_seconds']}s -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
