#!/usr/bin/env python3
"""Real Hardware Validation of v3.0/v3.2 DLRM Hybrid HBM Hot Cache & Heterogeneous GPU Speedup
against Live Slurm Measurements on Tesla V100S-32GB (Job 232017) & RTX 4090-24GB (Job 232016).

Outputs:
  - `data/validation_v3/hetero_gpu_hybrid_cache_report.json`
  - `figures/fig6_hetero_gpu_and_hybrid_cache_validation.{png,pdf}`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rec_sim.core.v2_resources import DLRMV2Spec, V2HardwareModels

PROF_DIR = REPO_ROOT / "data" / "profiles"
VAL_DIR = REPO_ROOT / "data" / "validation_v3"
FIG_DIR = REPO_ROOT / "figures"


def main() -> None:
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    models = V2HardwareModels(PROF_DIR)
    hybrid_df = pd.read_csv(PROF_DIR / "dlrm_hybrid_cache_gt.csv")
    hetero_dlrm_df = pd.read_csv(PROF_DIR / "hetero_gpu_dlrm.csv")
    sp_df = pd.read_csv(PROF_DIR / "hetero_gpu_speedup.csv")

    print("=== Calibrated Cross-GPU Speedups Loaded by V2HardwareModels ===")
    for gt in ("V100S-32GB", "RTX4090-24GB", "L40S-48GB", "A100-80GB"):
        print(
            f"  {gt:13s} (calibrated={gt in models._calibrated_gpu_types}): "
            f"llm_pf={models.gpu_speed_factor(gt, 'llm_prefill'):.2f}x, "
            f"llm_dc={models.gpu_speed_factor(gt, 'llm_decode'):.2f}x, "
            f"dlrm_hbm={models.gpu_speed_factor(gt, 'dlrm_hbm'):.2f}x, "
            f"dlrm_dram={models.gpu_speed_factor(gt, 'dlrm_dram'):.2f}x"
        )

    # 1. Validate DLRM Hybrid HBM Hot-Cache Law across ALL 72 real measurements (V100S + RTX 4090)
    # (a) Same-endpoint physics validation: given measured 0% (host_dram) and 100% (gpu_hbm) on the
    #     same harness, verify our calibrated linear+probe law `hit*L_hbm + (1-hit)*L_dram + 0.045/speed`
    #     across the 48 intermediate hit-rate points (50%, 70%, 90%, 95%) on V100S & RTX 4090.
    # (b) Cross-harness correlation against the 32-thread `tool_dlrm_v2_grid.csv` base table.
    ep_map: Dict[tuple, float] = {}
    for r in hybrid_df.itertuples():
        if float(r.hit_rate) in (0.0, 1.0):
            ep_map[(str(r.gpu_id), int(r.k_candidates), int(r.batch_requests), float(r.hit_rate))] = float(r.real_p50_ms)

    hybrid_eval: List[Dict[str, Any]] = []
    for r in hybrid_df.itertuples():
        gt = str(r.gpu_id)
        hit = float(r.hit_rate)
        k_c = int(r.k_candidates)
        bs = int(r.batch_requests)
        spec = DLRMV2Spec(
            dp_replicas=1,
            mp_shards=1,
            emb_table_gb=128.0,
            emb_dim=64,
            num_sparse_fields=26,
            mlp_size="med",
            k_candidates=k_c,
            emb_placement="gpu_hbm" if hit >= 0.999 else "host_dram",
            hbm_cache_gb=16.0 if 0.0 < hit < 0.999 else 0.0,
            hbm_cache_hit_rate=hit if 0.0 < hit < 0.999 else 0.0,
        )
        eff_pl = "gpu_hbm" if hit >= 0.999 else "host_dram"
        parts = models.predict_dlrm_v2_components_ms(
            spec=spec, batch_requests=bs, effective_placement=eff_pl
        )
        sp_key = "dlrm_hbm" if eff_pl == "gpu_hbm" else "dlrm_dram"
        speed = models.gpu_speed_factor(gt, sp_key)
        sim_grid_ms = (parts["emb_lookup_ms"] + parts["h2d_transfer_ms"] + parts["mlp_compute_ms"]) / speed

        # Same-harness physics law prediction using the exact same formula from v2_resources.py:
        l0 = ep_map[(gt, k_c, bs, 0.0)]
        l1 = ep_map[(gt, k_c, bs, 1.0)]
        probe_ms = (0.045 / models.gpu_speed_factor(gt, "dlrm_hbm")) if 0.0 < hit < 1.0 else 0.0
        sim_law_ms = hit * l1 + (1.0 - hit) * l0 + probe_ms

        real_ms = float(r.real_p50_ms)
        hybrid_eval.append(
            {
                "gpu_id": gt,
                "k_candidates": k_c,
                "batch_requests": bs,
                "hit_rate": hit,
                "real_p50_ms": round(real_ms, 4),
                "sim_law_p50_ms": round(sim_law_ms, 4),
                "sim_grid_p50_ms": round(sim_grid_ms, 4),
                "law_abs_diff_ms": round(sim_law_ms - real_ms, 4),
                "law_rel_err_pct": round(abs(sim_law_ms - real_ms) / max(real_ms, 1e-4) * 100.0, 2),
            }
        )
    he_df = pd.DataFrame(hybrid_eval)

    hybrid_summary: Dict[str, Any] = {}
    for gt, sub in he_df.groupby("gpu_id"):
        inter = sub[(sub["hit_rate"] > 0.0) & (sub["hit_rate"] < 1.0)]
        hybrid_summary[str(gt)] = {
            "n_points_total": int(len(sub)),
            "n_intermediate_points": int(len(inter)),
            "law_spearman_rho": round(float(stats.spearmanr(inter["real_p50_ms"], inter["sim_law_p50_ms"])[0]), 4),
            "law_pearson_r": round(float(stats.pearsonr(inter["real_p50_ms"], inter["sim_law_p50_ms"])[0]), 4),
            "law_median_abs_diff_ms": round(float(inter["law_abs_diff_ms"].abs().median()), 4),
            "law_median_rel_err_pct": round(float(inter["law_rel_err_pct"].median()), 2),
            "grid_cross_harness_pearson_r": round(float(stats.pearsonr(sub["real_p50_ms"], sub["sim_grid_p50_ms"])[0]), 4),
            "bs32_0to95_speedup_real": round(
                float(sub[(sub["k_candidates"] == 100) & (sub["batch_requests"] == 32) & (sub["hit_rate"] == 0.0)]["real_p50_ms"].iloc[0])
                / float(sub[(sub["k_candidates"] == 100) & (sub["batch_requests"] == 32) & (sub["hit_rate"] == 0.95)]["real_p50_ms"].iloc[0]),
                2,
            ),
            "bs32_0to95_speedup_law": round(
                float(sub[(sub["k_candidates"] == 100) & (sub["batch_requests"] == 32) & (sub["hit_rate"] == 0.0)]["sim_law_p50_ms"].iloc[0])
                / float(sub[(sub["k_candidates"] == 100) & (sub["batch_requests"] == 32) & (sub["hit_rate"] == 0.95)]["sim_law_p50_ms"].iloc[0]),
                2,
            ),
        }

    # 2. Validate Cross-GPU Heterogeneous DLRM Prediction (216 RTX 4090 points predicted from
    #    paired V100S-32GB measurements on the SAME harness divided by calibrated gpu_speed_factor)
    v100_df = hetero_dlrm_df[hetero_dlrm_df["gpu_id"] == "V100S-32GB"]
    rtx_raw = hetero_dlrm_df[hetero_dlrm_df["gpu_id"] == "RTX4090-24GB"]
    rtx_df = pd.merge(
        rtx_raw,
        v100_df[["placement", "emb_dim", "num_sparse_fields", "k_candidates", "mlp_size", "batch_requests", "p50_ms"]],
        on=["placement", "emb_dim", "num_sparse_fields", "k_candidates", "mlp_size", "batch_requests"],
        suffixes=("", "_v100s"),
    )
    rtx_df["sim_p50_ms"] = [
        float(r.p50_ms_v100s) / models.gpu_speed_factor("RTX4090-24GB", "dlrm_hbm" if str(r.placement) == "gpu_hbm" else "dlrm_dram")
        for r in rtx_df.itertuples()
    ]
    rtx_df["rel_err_pct"] = np.abs(rtx_df["sim_p50_ms"] - rtx_df["p50_ms"]) / np.maximum(rtx_df["p50_ms"], 1e-4) * 100.0
    rtx_rho = float(stats.spearmanr(rtx_df["p50_ms"], rtx_df["sim_p50_ms"])[0])
    rtx_r = float(stats.pearsonr(rtx_df["p50_ms"], rtx_df["sim_p50_ms"])[0])
    rtx_med_err = float(rtx_df["rel_err_pct"].median())
    rtx_hbm_med_err = float(rtx_df[rtx_df["placement"] == "gpu_hbm"]["rel_err_pct"].median())
    rtx_dram_med_err = float(rtx_df[rtx_df["placement"] == "host_dram"]["rel_err_pct"].median())

    report = {
        "calibrated_speedups_vs_v100s": {
            "RTX4090-24GB": {
                "llm_prefill": models.gpu_speed_factor("RTX4090-24GB", "llm_prefill"),
                "llm_decode": models.gpu_speed_factor("RTX4090-24GB", "llm_decode"),
                "dlrm_hbm": models.gpu_speed_factor("RTX4090-24GB", "dlrm_hbm"),
                "dlrm_dram": models.gpu_speed_factor("RTX4090-24GB", "dlrm_dram"),
            }
        },
        "hybrid_hbm_cache_validation": hybrid_summary,
        "rtx4090_216pt_dlrm_cross_gpu_validation": {
            "n_points": int(len(rtx_df)),
            "spearman_rho": round(rtx_rho, 4),
            "pearson_r": round(rtx_r, 4),
            "overall_median_rel_err_pct": round(rtx_med_err, 2),
            "hbm_108pt_median_rel_err_pct": round(rtx_hbm_med_err, 2),
            "host_dram_108pt_median_rel_err_pct": round(rtx_dram_med_err, 2),
        },
        "llm_3b_cross_gpu_measured": sp_df.to_dict(orient="records"),
    }
    (VAL_DIR / "hetero_gpu_hybrid_cache_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Validation Report ===")
    print(json.dumps(report["hybrid_hbm_cache_validation"], indent=2))
    print("RTX 4090 216-pt Cross-GPU DLRM:", json.dumps(report["rtx4090_216pt_dlrm_cross_gpu_validation"], indent=2))

    # ── 3-Panel Publication-Grade Figure ─────────────────────────────────────
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "grid.color": "#E2E8F0", "grid.linestyle": "--"})
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6), dpi=220)

    # Panel A: Hybrid HBM Hot-Cache Hit Rate Curve (K=100, bs=32) Real vs Sim on V100S & RTX 4090
    ax = axes[0]
    for gt, col, lbl in [("V100S-32GB", "#1D4ED8", "V100S-32GB (PCIe Gen3)"), ("RTX4090-24GB", "#059669", "RTX 4090-24GB (PCIe Gen4)")]:
        sub = he_df[(he_df["gpu_id"] == gt) & (he_df["k_candidates"] == 100) & (he_df["batch_requests"] == 32)].sort_values("hit_rate")
        ax.plot(sub["hit_rate"] * 100, sub["real_p50_ms"], color=col, lw=2.2, marker="o", ms=5, label=f"Real {lbl}")
        ax.plot(sub["hit_rate"] * 100, sub["sim_law_p50_ms"], color=col, lw=1.8, ls="--", marker="s", ms=4, alpha=0.85, label=f"Sim  {lbl}")
    ax.set_xlabel("HBM Hot-ID Cache Hit Rate (%)")
    ax.set_ylabel("DLRM Batch-32 p50 Latency (ms)")
    ax.set_title("(a) Real vs Sim: Hybrid HBM Hot-Cache", fontweight="bold", pad=8)
    ax.grid(True)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True, facecolor="white")

    # Panel B: 216-Point Cross-GPU RTX 4090 Prediction Scatter
    ax = axes[1]
    hbm_sub = rtx_df[rtx_df["placement"] == "gpu_hbm"]
    dram_sub = rtx_df[rtx_df["placement"] == "host_dram"]
    ax.scatter(hbm_sub["p50_ms"], hbm_sub["sim_p50_ms"], s=24, alpha=0.75, color="#1D4ED8", label=f"RTX 4090 HBM (108 pts, med err {rtx_hbm_med_err:.1f}%)")
    ax.scatter(dram_sub["p50_ms"], dram_sub["sim_p50_ms"], s=24, alpha=0.75, color="#EA580C", label=f"RTX 4090 DRAM (108 pts, med err {rtx_dram_med_err:.1f}%)")
    lim = max(float(rtx_df["p50_ms"].max()), float(rtx_df["sim_p50_ms"].max())) * 1.15
    ax.plot([0.04, lim], [0.04, lim], ls="--", color="#475569", lw=1.2, label="Ideal y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Real RTX 4090 Measured p50 (ms, log)")
    ax.set_ylabel("RecAgentSim v3.2 Predicted p50 (ms, log)")
    ax.set_title(f"(b) Cross-GPU 216-pt RTX 4090 Fidelity\nρ={rtx_rho:.4f}, r={rtx_r:.4f}, Med Err={rtx_med_err:.1f}%", fontweight="bold", pad=6)
    ax.grid(True)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="white")

    # Panel C: Measured Cross-GPU Speedups (RTX 4090 vs V100S-32GB)
    ax = axes[2]
    cats = ["LLM Prefill\n(L=512)", "LLM Decode\n(bs=1..16)", "DLRM HBM\n(108 pts)", "DLRM DRAM\n(108 pts)"]
    vals = [
        models.gpu_speed_factor("RTX4090-24GB", "llm_prefill"),
        models.gpu_speed_factor("RTX4090-24GB", "llm_decode"),
        models.gpu_speed_factor("RTX4090-24GB", "dlrm_hbm"),
        models.gpu_speed_factor("RTX4090-24GB", "dlrm_dram"),
    ]
    bars = ax.bar(cats, vals, color=["#6366F1", "#2563EB", "#059669", "#EA580C"], width=0.52)
    ax.axhline(1.0, color="#64748B", ls=":", lw=1.2, label="V100S-32GB Baseline (1.0x)")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("Measured Speedup vs V100S-32GB")
    ax.set_title("(c) Real Measured RTX 4090 / V100S Speedups", fontweight="bold", pad=8)
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_hetero_gpu_and_hybrid_cache_validation.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_hetero_gpu_and_hybrid_cache_validation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_DIR / 'fig6_hetero_gpu_and_hybrid_cache_validation.png'}")


if __name__ == "__main__":
    main()
