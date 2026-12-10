#!/usr/bin/env python3
"""Generate publication-grade PVLDB Demo figures.

Outputs (into `figures/vldb/`, leaving existing `figures/fig1..6` untouched):
  - `figures/vldb/fig2_fidelity_singlecol.{pdf,png}` (single-column 1x2 real-vs-sim fidelity)
  - `figures/vldb/fig3_scaleout_5panel.{pdf,png}`    (double-column 1x5 cross-GPU & 16-256 GPU scale-out)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = REPO_ROOT / "data" / "validation_v3"
RES_DIR = REPO_ROOT / "data" / "results_phase3"
SCALE_DIR = REPO_ROOT / "data" / "results_scaleout"
OUT_DIR = REPO_ROOT / "figures" / "vldb"


def _apply_paper_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 9.6,
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#334155",
            "grid.color": "#94A3B8",
            "grid.linewidth": 0.65,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    """Clean VLDB style: horizontal y-axis gray dashed gridlines ONLY (no x-grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.6, width=0.7, pad=2.0, colors="#1E293B")
    ax.grid(False, axis="x")
    ax.grid(True, axis="y", color="#94A3B8", linestyle="--", linewidth=0.65, alpha=0.70, zorder=0)
    ax.set_axisbelow(True)


# Unified Paper Color Palette (Original Crisp Royal Blue · Original Red #DC2626 · Neutral Slate)
PAL_BLUE = "#1D4ED8"
PAL_BLUE_BAR = "#2563EB"
PAL_RED = "#DC2626"
PAL_RED_BAR = "#DC2626"
PAL_DARK = "#334155"
PAL_SLATE = "#64748B"


def plot_fig2_fidelity_singlecol(out_dir: Path) -> None:
    """Single-column 1x2 PVLDB Fidelity figure (5.4 x 2.55 in -> scales cleanly to columnwidth 3.35 in):
      (a) E2E Dynamic Queueing Time-Series (Real Cluster vs. RecAgentSim, Med & High Load, r=0.998)
      (b) Multi-Tier Real-Hardware Calibration Error (4090 DLRM, Hybrid Cache, 9-Node ANN, Cluster E2E)
    """
    _apply_paper_rc()
    plt.rcParams.update(
        {
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.4,
        }
    )

    v100s_rep = json.loads((VAL_DIR / "v100s_deep_fidelity_report.json").read_text(encoding="utf-8"))
    hetero_rep = json.loads((VAL_DIR / "hetero_gpu_hybrid_cache_report.json").read_text(encoding="utf-8"))
    ann9_df = pd.read_csv(VAL_DIR / "multinode_8shard_ann_validation.csv")
    e2e_ts_df = pd.read_csv(VAL_DIR / "e2e_timeseries_gt_vs_sim.csv")

    ann_row = ann9_df[(ann9_df["regime"] == "soft_timeout_8node_8m") & (ann9_df["soft_timeout_ms"] == 0.0)].iloc[0]
    ann9_err = abs(float(ann_row["sim_e2e_p99_ms"]) - float(ann_row["e2e_p99_ms"])) / float(ann_row["e2e_p99_ms"]) * 100.0

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.4, 2.55), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # (a) E2E Dynamic Queueing Time-Series (Real vs. Sim) — Original Blue & Red
    _style_ax(ax_a)
    for scen, col, lbl in [("gr_on_med", PAL_BLUE, "Med Load"), ("gr_on_high", PAL_RED, "High Load")]:
        sub = e2e_ts_df[e2e_ts_df["scenario"] == scen].sort_values("time_s")
        ax_a.plot(
            sub["time_s"].values,
            sub["real_ms"].values / 1000.0,
            color=col,
            linestyle="-",
            marker="o",
            markersize=3.6,
            linewidth=1.7,
            label=f"Real ({lbl})",
            zorder=4,
        )
        ax_a.plot(
            sub["time_s"].values,
            sub["sim_ms"].values / 1000.0,
            color=col,
            linestyle="--",
            marker="s",
            markersize=3.2,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linewidth=1.45,
            label=f"Sim ({lbl})",
            zorder=3,
        )
    ax_a.set_xlim(-2, 124)
    ax_a.set_xticks([0, 30, 60, 90, 120])
    ax_a.set_ylim(2, 27.5)
    ax_a.set_yticks([5, 10, 15, 20, 25])
    ax_a.set_xlabel("Elapsed Time (s)", labelpad=2.4)
    ax_a.set_ylabel("Mean E2E Latency (s)", labelpad=2.2)
    ax_a.set_title("(a) E2E Real vs. Sim", fontweight="bold", pad=5.5)
    ax_a.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=1.05,
        handletextpad=0.28,
        borderpad=0.18,
        labelspacing=0.14,
        fontsize=7.8,
    )

    # (b) Multi-Tier Real-Hardware Calibration Error — Cohesive Blue Bars + Original Red Target Line
    _style_ax(ax_b)
    val_labels = ["4090\nDLRM", "Hybrid\nCache", "9-Node\nANN", "Cluster\nE2E"]
    val_errs = [
        float(hetero_rep["rtx4090_216pt_dlrm_cross_gpu_validation"]["overall_median_rel_err_pct"]),
        float(hetero_rep["hybrid_hbm_cache_validation"]["V100S-32GB"]["law_median_rel_err_pct"]),
        ann9_err,
        float(v100s_rep["aggregate"]["full_des_mean_p99_err_pct"]),
    ]
    x_b = np.arange(len(val_labels))
    ax_b.bar(x_b, val_errs, width=0.52, color=PAL_BLUE_BAR, edgecolor="#0F172A", linewidth=0.45, zorder=3)
    ax_b.axhline(10.0, color=PAL_RED, linestyle="--", linewidth=1.35, label="10% Error Target", zorder=4)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(val_labels, fontsize=8.4, linespacing=0.95)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(0, 13.8)
    ax_b.set_yticks([0, 4, 8, 12])
    ax_b.set_xlabel("Hardware Validation Tier", labelpad=2.4)
    ax_b.set_ylabel("Sim Error (%)", labelpad=2.2)
    ax_b.set_title("(b) Calibration Error", fontweight="bold", pad=5.5)
    ax_b.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=1.15,
        handletextpad=0.32,
        borderpad=0.24,
        fontsize=8.3,
    )

    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.245, top=0.865, wspace=0.35)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig2_fidelity_singlecol.pdf")
    fig.savefig(out_dir / "fig2_fidelity_singlecol.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'fig2_fidelity_singlecol.pdf'} & .png")


def plot_fig3_scaleout_5panel(out_dir: Path) -> None:
    """Double-column 1x5 PVLDB Scale-Out & Cross-Hardware figure (10.8 x 2.55 in, Unified Blue-Orange-Slate):
      (a) Cross-GPU Hybrid HBM Cache (Real vs. Sim on V100S Gen3 & RTX 4090 Gen4)
      (b) 16 -> 256 GPU (6-96 Hosts) Flash-Sale Goodput Scale-Out (4 schedulers)
      (c) 16 -> 256 GPU (6-96 Hosts) Heterogeneous Fleet Serving Cost ($/1k LC req)
      (d) 64-GPU (24-Host) Qwen2.5-7B 9.69 GiB KV HBM Cliff (4 KV policies)
      (e) 16 -> 256 GPU (6-96 Hosts) Single-Core DES Runtime Scaling
    """
    from rec_sim.core.v2_resources import V2HardwareModels

    _apply_paper_rc()

    prof_dir = REPO_ROOT / "data" / "profiles"
    hybrid_df = pd.read_csv(prof_dir / "dlrm_hybrid_cache_gt.csv")
    v2_models = V2HardwareModels(prof_dir)
    s1a_df = pd.read_csv(SCALE_DIR / "exp_s1a_flash_sale_scaleout_16_to_256.csv")
    s1b_df = pd.read_csv(SCALE_DIR / "exp_s1b_hetero_fleet_scaleout_16_to_256.csv")
    s3_df = pd.read_csv(SCALE_DIR / "exp_s3_exact_64gpu_7b_kv.csv")

    ep_map = {
        (str(r.gpu_id), int(r.k_candidates), int(r.batch_requests), float(r.hit_rate)): float(r.real_p50_ms)
        for r in hybrid_df.itertuples()
        if float(r.hit_rate) in (0.0, 1.0)
    }

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(11.2, 2.75),
        gridspec_kw={"width_ratios": [1.08, 1.04, 1.20, 1.04, 1.12]},
    )
    fig.patch.set_facecolor("#FFFFFF")
    ax_a, ax_b, ax_c, ax_d, ax_e = axes
    scales = [16, 32, 64, 128, 256]

    # ------------------------------------------------------------------
    # (a) Cross-GPU Hybrid HBM Cache (Real vs. Sim, V100S=Blue & 4090=Red)
    # ------------------------------------------------------------------
    _style_ax(ax_a)
    for gt, col, short_gt in [("V100S-32GB", PAL_BLUE, "V100S"), ("RTX4090-24GB", PAL_RED, "RTX 4090")]:
        sub = hybrid_df[(hybrid_df["gpu_id"] == gt) & (hybrid_df["k_candidates"] == 100) & (hybrid_df["batch_requests"] == 32)].sort_values("hit_rate")
        hrs = sub["hit_rate"].values * 100.0
        reals = sub["real_p50_ms"].values
        l0 = ep_map[(gt, 100, 32, 0.0)]
        l1 = ep_map[(gt, 100, 32, 1.0)]
        probe = 0.045 / v2_models.gpu_speed_factor(gt, "dlrm_hbm")
        sims = np.array([
            float(h) * l1 + (1.0 - float(h)) * l0 + (probe if 0.0 < float(h) < 1.0 else 0.0)
            for h in sub["hit_rate"].values
        ])
        ax_a.plot(hrs, reals, color=col, linestyle="-", marker="o", markersize=3.4, linewidth=1.6, label=f"Real {short_gt}", zorder=4)
        ax_a.plot(hrs, sims, color=col, linestyle="--", marker="s", markersize=2.9, markerfacecolor="white", markeredgewidth=0.9, linewidth=1.35, label=f"Sim {short_gt}", zorder=3)
    ax_a.set_xlim(-4, 104)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_ylim(0, 11.4)
    ax_a.set_yticks([0, 2.5, 5.0, 7.5, 10.0])
    ax_a.set_xlabel("HBM Cache Hit Rate (%)", labelpad=2.4)
    ax_a.set_ylabel("DLRM Batch-32 p50 (ms)", labelpad=2.0)
    ax_a.set_title("(a) Hybrid Cache Real vs. Sim", fontweight="bold", pad=5.5)
    ax_a.legend(
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=1.05,
        handletextpad=0.28,
        borderpad=0.20,
        labelspacing=0.14,
        fontsize=7.8,
    )

    # ------------------------------------------------------------------
    # (b) 16 -> 256 GPU Flash-Sale Goodput Scale-Out
    # ------------------------------------------------------------------
    _style_ax(ax_b)
    x_b = np.arange(len(scales))
    sched_styles = [
        ("DualMode-Coord", PAL_BLUE, "-", "o", "DualMode-Coord"),
        ("SOTA-Prio", PAL_RED, "--", "s", "SOTA-Prio"),
        ("Naive-Colocate", PAL_DARK, "-.", "^", "Naive-Colocate"),
        ("Static-Split", PAL_SLATE, ":", "v", "Static-Split"),
    ]
    for raw_lbl, col, ls, mk, short_lbl in sched_styles:
        sub = s1a_df[s1a_df["arch_label"] == raw_lbl].sort_values("total_gpus")
        ax_b.plot(
            x_b,
            sub["lc_goodput_qps"].values,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=3.4,
            linewidth=1.6 if raw_lbl == "DualMode-Coord" else 1.25,
            label=short_lbl,
            zorder=4 if raw_lbl == "DualMode-Coord" else 3,
        )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(["16", "32", "64", "128", "256"])
    ax_b.set_xlim(-0.25, 4.25)
    ax_b.set_ylim(0, 315)
    ax_b.set_yticks([0, 100, 200, 300])
    ax_b.set_xlabel("Cluster GPUs (6–96 Hosts)", labelpad=2.4)
    ax_b.set_ylabel("LC Goodput (QPS)", labelpad=2.0)
    ax_b.set_title("(b) Flash-Sale Scale-Out", fontweight="bold", pad=5.5)
    ax_b.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=1.05,
        handletextpad=0.28,
        borderpad=0.22,
        labelspacing=0.15,
        fontsize=7.9,
    )

    # ------------------------------------------------------------------
    # (c) 16 -> 256 GPU Heterogeneous Fleet Serving Cost (Slate / Blue / Red)
    # ------------------------------------------------------------------
    _style_ax(ax_c)
    x_c = np.arange(len(scales))
    w_c = 0.26
    fleet_specs = [
        ("homo_v100s", "Homo V100S-32GB", PAL_SLATE, -w_c),
        ("hetero_4090_v100s_a100", "Hetero (4090+V100S+A100)", PAL_BLUE_BAR, 0.0),
        ("homo_rtx4090", "Homo RTX 4090-24GB", PAL_RED_BAR, +w_c),
    ]
    for fkey, flbl, col, dx in fleet_specs:
        sub = s1b_df[s1b_df["fleet_kind"] == fkey].sort_values("total_gpus")
        ax_c.bar(
            x_c + dx,
            sub["cost_per_1k_lc_usd"].values,
            width=w_c,
            color=col,
            edgecolor="#0F172A",
            linewidth=0.42,
            label=flbl,
            zorder=3,
        )
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["16", "32", "64", "128", "256"])
    ax_c.set_xlim(-0.55, 4.55)
    ax_c.set_ylim(0, 0.72)
    ax_c.set_yticks([0.0, 0.15, 0.30, 0.45, 0.60])
    ax_c.set_xlabel("Cluster GPUs (6–96 Hosts)", labelpad=2.4)
    ax_c.set_ylabel("Cost ($ / 1k LC Req)", labelpad=2.0)
    ax_c.set_title("(c) Hetero Fleet Cost", fontweight="bold", pad=5.5)
    ax_c.legend(
        loc="upper left",
        ncol=1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=0.85,
        handletextpad=0.26,
        borderpad=0.18,
        labelspacing=0.14,
        fontsize=7.4,
    )

    # ------------------------------------------------------------------
    # (d) 64-GPU (24-Host) Qwen2.5-7B 9.69 GiB KV HBM Cliff (Unified Palette)
    # ------------------------------------------------------------------
    _style_ax(ax_d)
    kv_styles = [
        ("lru_recompute", PAL_RED, "-", "o", "LRU-Recompute"),
        ("cdf_lease", PAL_DARK, "--", "s", "CDF-Lease"),
        ("semantic_hint", PAL_SLATE, "-.", "^", "Semantic-Hint"),
        ("dram_offload", PAL_BLUE, "-", "D", "DRAM-Offload"),
    ]
    for pkey, col, ls, mk, short_lbl in kv_styles:
        sub = s3_df[s3_df["kv_policy"] == pkey].sort_values("target_lc_qps")
        ax_d.plot(
            sub["target_lc_qps"].values,
            sub["lc_e2e_p99_ms"].values / 1000.0,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.8 if pkey == "lru_recompute" else 3.1,
            markerfacecolor="white" if pkey == "lru_recompute" else col,
            markeredgewidth=0.9,
            linewidth=2.1 if pkey == "lru_recompute" else 1.45,
            label=short_lbl,
            zorder=2 if pkey == "lru_recompute" else (4 if pkey == "dram_offload" else 3),
        )
    ax_d.set_xlim(30, 118)
    ax_d.set_xticks([36, 54, 72, 95, 113])
    ax_d.set_ylim(0, 238)
    ax_d.set_yticks([0, 50, 100, 150, 200])
    ax_d.set_xlabel("Offered LC QPS (64G 7B)", labelpad=2.4)
    ax_d.set_ylabel("LC E2E p99 (s)", labelpad=2.0)
    ax_d.set_title("(d) 64-GPU 7B KV Cliff", fontweight="bold", pad=5.5)
    ax_d.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=1.05,
        handletextpad=0.28,
        borderpad=0.22,
        labelspacing=0.15,
        fontsize=7.9,
    )

    # ------------------------------------------------------------------
    # (e) 16 -> 256 GPU Single-Core DES Runtime Scaling (Blue & Crimson Red)
    # ------------------------------------------------------------------
    _style_ax(ax_e)
    x_e = np.arange(len(scales))
    w_e = 0.34
    dm_wall = s1a_df[s1a_df["arch_label"] == "DualMode-Coord"].sort_values("total_gpus")["sim_wall_s"].values
    het_wall = s1b_df[s1b_df["fleet_kind"] == "hetero_4090_v100s_a100"].sort_values("total_gpus")["sim_wall_s"].values
    ax_e.bar(
        x_e - w_e / 2,
        dm_wall,
        width=w_e,
        color=PAL_BLUE_BAR,
        edgecolor="#0F172A",
        linewidth=0.45,
        label="Agentic Storm (248K req)",
        zorder=3,
    )
    ax_e.bar(
        x_e + w_e / 2,
        het_wall,
        width=w_e,
        color=PAL_RED_BAR,
        edgecolor="#0F172A",
        linewidth=0.45,
        label="Hetero 4D Fleet (30s)",
        zorder=3,
    )
    ax_e.set_xticks(x_e)
    ax_e.set_xticklabels(["16", "32", "64", "128", "256"])
    ax_e.set_xlim(-0.55, 4.55)
    ax_e.set_ylim(0, 41.0)
    ax_e.set_yticks([0, 10, 20, 30, 40])
    ax_e.set_xlabel("Cluster GPUs (6–96 Hosts)", labelpad=2.4)
    ax_e.set_ylabel("Single-Core DES Time (s)", labelpad=2.0)
    ax_e.set_title("(e) DES Runtime Scaling", fontweight="bold", pad=5.5)
    ax_e.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=0.90,
        handletextpad=0.28,
        borderpad=0.20,
        labelspacing=0.16,
        fontsize=7.7,
    )

    fig.subplots_adjust(left=0.052, right=0.976, bottom=0.205, top=0.870, wspace=0.41)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig3_scaleout_5panel.pdf")
    fig.savefig(out_dir / "fig3_scaleout_5panel.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'fig3_scaleout_5panel.pdf'} & .png")



def main() -> None:
    plot_fig2_fidelity_singlecol(OUT_DIR)
    plot_fig3_scaleout_5panel(OUT_DIR)


if __name__ == "__main__":
    main()
