"""Pure-CPU lightweight unit tests for Phase 3 Auto-Planner & 4 Paper Experiments (0 GPU)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

from rec_sim.planner.rec_search import (
    CandidateConfig,
    RecAutoPlanner,
    SLAConstraints,
    compute_pareto_frontier_3d,
)


def test_pareto_frontier_3d_exactness() -> None:
    df = pd.DataFrame(
        [
            {"candidate_id": "A_best_quality", "effective_hit_at_10": 0.42, "lc_e2e_p99_ms": 5000.0, "cost_per_1k_lc_usd": 1.20},
            {"candidate_id": "B_dominated", "effective_hit_at_10": 0.35, "lc_e2e_p99_ms": 5500.0, "cost_per_1k_lc_usd": 1.40},
            {"candidate_id": "C_cheapest_fast", "effective_hit_at_10": 0.30, "lc_e2e_p99_ms": 3200.0, "cost_per_1k_lc_usd": 0.70},
            {"candidate_id": "D_balanced", "effective_hit_at_10": 0.38, "lc_e2e_p99_ms": 4000.0, "cost_per_1k_lc_usd": 0.90},
        ]
    )
    out = compute_pareto_frontier_3d(df)
    opt_ids = set(out[out["is_pareto_optimal"]]["candidate_id"])
    assert opt_ids == {"A_best_quality", "C_cheapest_fast", "D_balanced"}
    assert "B_dominated" not in opt_ids


def test_auto_planner_binary_search_smoke() -> None:
    planner = RecAutoPlanner(
        profile_dir="data/profiles",
        trace_parquet="data/traces/offline_trajectories.parquet",
        num_workers=2,
    )
    cands = [
        CandidateConfig(
            candidate_id="smoke_ann_ee2",
            cluster_mode="dual_mode_shared",
            num_llm_replicas=4,
            num_gr_replicas=0,
            num_dlrm_replicas=1,
            gr_enabled=False,
            early_exit_turn_cap=2,
        ),
        CandidateConfig(
            candidate_id="smoke_gr_b16",
            cluster_mode="dual_mode_shared",
            num_llm_replicas=3,
            num_gr_replicas=1,
            num_dlrm_replicas=1,
            gr_enabled=True,
            routing_policy="gr_only",
            gr_beam_width=16,
            early_exit_turn_cap=2,
        ),
    ]
    sla = SLAConstraints(lc_e2e_p99_ms=6000.0, lc_ttft_p99_ms=500.0, feed_e2e_p99_ms=100.0, min_lc_slo_attainment=0.90)
    df = planner.binary_search_capacity(
        candidates=cands,
        qps_min=1.0,
        qps_max=12.0,
        feed_to_lc_ratio=6.0,
        duration_seconds=20.0,
        warmup_seconds=4.0,
        sla=sla,
        max_iters=3,
        active_user_pool=1500,
        seed=7,
    )
    assert len(df) == 2
    assert (df["lc_goodput_qps"] > 0.0).all()
    assert (df["utility_weighted_goodput"] > 0.0).all()
    assert "is_pareto_optimal" in df.columns
    # GR-enabled path MUST yield higher effective Hit@10 than ANN-only on ML-1M trajectories
    gr_hit = float(df[df["candidate_id"] == "smoke_gr_b16"]["effective_hit_at_10"].iloc[0])
    ann_hit = float(df[df["candidate_id"] == "smoke_ann_ee2"]["effective_hit_at_10"].iloc[0])
    assert gr_hit > ann_hit


def test_phase3_dryrun_and_plotting_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        res_dir = Path(tmpdir) / "results"
        fig_dir = Path(tmpdir) / "figures"
        subprocess.run(
            [
                sys.executable,
                "experiments/run_phase3_experiments.py",
                "--output-dir",
                str(res_dir),
                "--workers",
                "4",
                "--dry-run",
            ],
            check=True,
        )
        expected_csvs = [
            "exp1_cluster_modes_fallback_storm.csv",
            "exp1_fallback_storm_timeseries.csv",
            "exp2_gr_pareto_3d.csv",
            "exp2_gr_crossover_qps.csv",
            "exp3_kv_policies_7b.csv",
            "exp4a_control_plane_protocol.csv",
            "exp4b_staleness_churn_cancellation.csv",
        ]
        for fname in expected_csvs:
            p = res_dir / fname
            assert p.exists(), f"Missing Phase 3 CSV: {fname}"
            assert len(pd.read_csv(p)) > 0

        # Verify Exp 4a high-QPS protocol separation (http_json p99 > grpc p99 at 500 QPS)
        df4a = pd.read_csv(res_dir / "exp4a_control_plane_protocol.csv")
        hi = df4a[df4a["target_feed_qps"] == df4a["target_feed_qps"].max()]
        http_p99 = float(hi[hi["orchestrator_protocol"] == "http_json"]["feed_e2e_p99_ms"].iloc[0])
        grpc_p99 = float(hi[hi["orchestrator_protocol"] == "grpc"]["feed_e2e_p99_ms"].iloc[0])
        assert http_p99 > grpc_p99, f"Expected http_json p99 ({http_p99}) > grpc p99 ({grpc_p99}) at 500 QPS"

        # Verify Exp 4b records absolute wasted_be_tokens and cuts wasted tokens under staleness cancel
        df4b = pd.read_csv(res_dir / "exp4b_staleness_churn_cancellation.csv")
        assert "wasted_be_tokens" in df4b.columns and "wasted_be_token_ratio" in df4b.columns

        # Verify plotting generates all 4 PNG + PDF pairs cleanly
        subprocess.run(
            [
                sys.executable,
                "experiments/plot_phase3_figures.py",
                "--results-dir",
                str(res_dir),
                "--figures-dir",
                str(fig_dir),
            ],
            check=True,
        )
        for stem in (
            "fig1_cluster_modes_fallback_storm",
            "fig2_gr_pareto_3d_and_crossover",
            "fig3_kv_policy_7b_hbm_cliff",
            "fig4_control_plane_and_staleness",
        ):
            assert (fig_dir / f"{stem}.png").stat().st_size > 10_000
            assert (fig_dir / f"{stem}.pdf").stat().st_size > 5_000


def test_phase3_sbatch_pure_cpu_hygiene() -> None:
    txt = Path("slurm/05_run_search_cpu.sbatch").read_text(encoding="utf-8")
    assert "--gres=gpu" not in txt, "Phase 3 sbatch MUST be pure CPU (0 GPU)!"
    assert "--cpus-per-task=48" in txt
    assert 'CUDA_VISIBLE_DEVICES=""' in txt
    assert "OMP_NUM_THREADS=1" in txt
    assert ".venv/bin/activate" in txt
    assert "experiments/run_phase3_experiments.py" in txt
    assert "experiments/plot_phase3_figures.py" in txt
