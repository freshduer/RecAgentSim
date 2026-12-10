#!/usr/bin/env python3
"""Generate publication-grade 7.0-inch double-column PVLDB Demo figures.

Outputs (into `figures/vldb/`, leaving existing `figures/fig1..6` untouched):
  - `figures/vldb/fig1_architecture.{pdf,png}`  (7.0 x 2.05 in, 5-layer architecture)
  - `figures/vldb/fig2_highlights.{pdf,png}`    (7.0 x 1.95 in, 1x4 real-data highlights)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = REPO_ROOT / "data" / "validation_v3"
RES_DIR = REPO_ROOT / "data" / "results_phase3"
OUT_DIR = REPO_ROOT / "figures" / "vldb"


def _apply_paper_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 5.9,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#475569",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.5,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.4, width=0.6, pad=1.8)
    ax.grid(True, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def plot_fig2_highlights(out_dir: Path) -> None:
    """1x4 compact PVLDB highlights figure strictly from real repo data."""
    _apply_paper_rc()

    v100s_rep = json.loads((VAL_DIR / "v100s_deep_fidelity_report.json").read_text(encoding="utf-8"))
    agg = v100s_rep["aggregate"]
    ts_df = pd.read_csv(RES_DIR / "exp1_fallback_storm_timeseries.csv")
    xover_df = pd.read_csv(RES_DIR / "exp2_gr_crossover_qps.csv")
    kv_df = pd.read_csv(RES_DIR / "exp3_kv_policies_7b.csv")

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(7.0, 1.95),
        gridspec_kw={"width_ratios": [0.92, 1.05, 1.07, 1.06]},
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ------------------------------------------------------------------
    # (a) 3x V100S E2E p99 Error Ablation
    # ------------------------------------------------------------------
    ax = axes[0]
    _style_ax(ax)
    ax.grid(True, axis="y", alpha=0.85, zorder=0)
    ax.grid(False, axis="x")

    ablation_labels = ["Full\nDES", "No-\nBatch", "No-\nQueue"]
    ablation_vals = [
        float(agg["full_des_mean_p99_err_pct"]),
        float(agg["ablation_no_batch_slowdown_mean_p99_err_pct"]),
        float(agg["ablation_no_queue_mean_p99_err_pct"]),
    ]
    bar_colors = ["#1D4ED8", "#D97706", "#DC2626"]
    x_pos = np.arange(len(ablation_labels))
    bars = ax.bar(x_pos, ablation_vals, width=0.52, color=bar_colors, edgecolor="#0F172A", linewidth=0.45, zorder=3)
    ax.axhline(10.0, color="#059669", linestyle=":", linewidth=1.0, label="10% target", zorder=4)
    for b, val in zip(bars, ablation_vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            val + 2.3,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ablation_labels, fontsize=6.6)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(0, 88)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Mean p99 Err (%)", labelpad=2.0)
    ax.set_title("(a) 3×V100S Ablation", fontweight="bold", pad=4.0)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E6EC",
        framealpha=0.95,
        handlelength=1.1,
        handletextpad=0.3,
        borderpad=0.22,
    )

    # ------------------------------------------------------------------
    # (b) 16-GPU Flash-Sale Cascade Storm LC p99 Time-Series
    # ------------------------------------------------------------------
    ax = axes[1]
    _style_ax(ax)

    ax.axvspan(25.0, 45.0, color="#FEE2E2", alpha=0.65, zorder=1)
    ax.text(35.0, 214.0, "Burst", fontsize=6.2, color="#B91C1C", ha="center", va="top", fontweight="bold")

    mode_styles = [
        ("Naive-Colocate", "#DC2626", "-", "Naive"),
        ("Static-Split", "#64748B", "--", "Static"),
        ("SOTA-Prio", "#EA580C", "-.", "SOTA-Prio"),
        ("DualMode-Coord", "#1D4ED8", "-", "DualMode"),
    ]
    for raw_lbl, col, ls, short_lbl in mode_styles:
        sub = ts_df[ts_df["arch_label"] == raw_lbl].sort_values("time_sec")
        ax.plot(
            sub["time_sec"],
            sub["lc_e2e_p99_ms"] / 1000.0,
            color=col,
            linestyle=ls,
            linewidth=1.35 if raw_lbl == "DualMode-Coord" else 1.15,
            label=short_lbl,
            zorder=4 if raw_lbl == "DualMode-Coord" else 3,
        )
    ax.axhline(6.0, color="#0F172A", linestyle=":", linewidth=0.9, label="6s SLA", zorder=2)

    ax.set_xlim(0, 74)
    ax.set_xticks([0, 25, 45, 70])
    ax.set_ylim(0, 224)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Time (s)", labelpad=2.0)
    ax.set_ylabel("LC E2E p99 (s)", labelpad=2.0)
    ax.set_title("(b) Flash-Sale Storm", fontweight="bold", pad=4.0)
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.50),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E6EC",
        framealpha=0.95,
        handlelength=1.0,
        handletextpad=0.28,
        borderpad=0.2,
        labelspacing=0.13,
    )

    # ------------------------------------------------------------------
    # (c) 16-GPU GR-SID vs LLM-Scale Traffic Crossover
    # ------------------------------------------------------------------
    ax = axes[2]
    _style_ax(ax)

    # Highlight two exact traffic crossover thresholds: 18 QPS and 28-32 QPS
    ax.axvline(18.0, color="#475569", linestyle="--", linewidth=0.8, zorder=2)
    ax.axvspan(28.0, 32.0, color="#DBEAFE", alpha=0.60, zorder=1)
    ax.text(18.6, 0.207, "18", fontsize=6.1, color="#334155", ha="left", va="top", fontweight="bold")
    ax.text(30.0, 0.207, "28–32", fontsize=5.9, color="#1D4ED8", ha="center", va="top", fontweight="bold")

    xover_styles = [
        ("ANN-Only (14L+0G+2D)", "#64748B", "o", "ANN-Only"),
        ("GR-Only B16 (10L+4G+2D)", "#DC2626", "s", "GR-Only"),
        ("Hybrid GR B16 (12L+2G+2D)", "#1D4ED8", "^", "Hybrid GR"),
        ("GR-Only B16 + Turn-2 EE (10L+4G+2D)", "#059669", "D", "GR+T2-EE"),
    ]
    for raw_lbl, col, mk, short_lbl in xover_styles:
        sub = xover_df[xover_df["config_label"] == raw_lbl].sort_values("target_lc_qps")
        ax.plot(
            sub["target_lc_qps"],
            sub["utility_weighted_goodput"],
            color=col,
            marker=mk,
            markersize=2.4,
            linewidth=1.18,
            label=short_lbl,
            zorder=4 if "Turn-2" in raw_lbl or "Hybrid" in raw_lbl else 3,
        )

    ax.set_xlim(4.8, 33.4)
    ax.set_xticks([6, 12, 18, 24, 32])
    ax.set_ylim(0, 0.215)
    ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("Offered LC QPS", labelpad=2.0)
    ax.set_ylabel("Util. Goodput", labelpad=2.0)
    ax.set_title("(c) GR-SID Crossover", fontweight="bold", pad=4.0)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E6EC",
        framealpha=0.95,
        handlelength=1.05,
        handletextpad=0.3,
        borderpad=0.2,
        labelspacing=0.13,
    )

    # ------------------------------------------------------------------
    # (d) Qwen2.5-7B 9.69 GiB HBM Cliff (4 KV Policies)
    # ------------------------------------------------------------------
    ax = axes[3]
    _style_ax(ax)

    cscale = sorted(kv_df["context_token_scale"].unique())[0]
    kv_sub = kv_df[kv_df["context_token_scale"] == cscale]
    kv_styles = [
        ("LRU-Recompute", "#DC2626", "-", "o", "LRU-Recomp"),
        ("CDF-Lease (Continuum)", "#EA580C", "--", "s", "CDF-Lease"),
        ("Semantic-Hint (Sutradhara)", "#7C3AED", "-.", "^", "Sem-Hint"),
        ("DRAM-Offload (PCIe 11-15x)", "#059669", "-", "D", "DRAM-Offload"),
    ]
    for raw_lbl, col, ls, mk, short_lbl in kv_styles:
        sub = kv_sub[kv_sub["policy_label"] == raw_lbl].sort_values("target_lc_qps")
        ax.plot(
            sub["target_lc_qps"],
            sub["lc_e2e_p99_ms"] / 1000.0,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=2.4,
            linewidth=1.22,
            label=short_lbl,
            zorder=4 if "DRAM" in raw_lbl else 3,
        )

    # Annotate 3.58x p99 reduction cleanly to the right of the vertical arrow (zero curve overlap)
    ax.annotate(
        "",
        xy=(12.5, 65.0),
        xytext=(12.5, 206.0),
        arrowprops=dict(arrowstyle="<->", color="#059669", lw=0.9, shrinkA=0, shrinkB=0),
        zorder=5,
    )
    ax.text(12.75, 136.0, "3.58×", fontsize=6.4, color="#059669", ha="left", va="center", fontweight="bold")

    ax.set_xlim(3.5, 14.95)
    ax.set_xticks([4, 6, 8, 10, 12])
    ax.set_ylim(0, 234)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Offered LC QPS (4×7B)", labelpad=2.0)
    ax.set_ylabel("LC E2E p99 (s)", labelpad=2.0)
    ax.set_title("(d) 7B 9.69 GiB Cliff", fontweight="bold", pad=4.0)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E6EC",
        framealpha=0.95,
        handlelength=1.05,
        handletextpad=0.3,
        borderpad=0.2,
        labelspacing=0.13,
    )

    fig.subplots_adjust(left=0.062, right=0.988, bottom=0.215, top=0.875, wspace=0.36)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig2_highlights.pdf")
    fig.savefig(out_dir / "fig2_highlights.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'fig2_highlights.pdf'} & .png")


def plot_fig1_architecture(out_dir: Path) -> None:
    """Minimalist light-mode 5-layer RecAgentSim v3.0 architecture diagram (7.0 x 2.05 in)."""
    _apply_paper_rc()

    fig, ax = plt.subplots(figsize=(7.0, 2.05))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0.0, 7.0)
    ax.set_ylim(0.0, 2.05)
    ax.axis("off")

    C_BORDER = "#CBD5E1"
    C_LIGHT_BORDER = "#E2E6EC"
    C_PANEL_BG = "#F8FAFC"
    C_PRIMARY = "#1D4ED8"
    C_PRIMARY_SOFT = "#EFF6FF"
    C_TEXT = "#0F172A"
    C_MUTED = "#475569"

    # 5 horizontal columns: widths sum = 1.22+1.22+1.36+1.28+1.22 = 6.30; 4 gaps * 0.155 = 0.62; margins 0.04 each -> 7.00
    cols = [
        {
            "x": 0.04,
            "w": 1.22,
            "num": "1",
            "title": "Microbench",
            "sub": "profiler/ CSVs",
            "cards": [
                ("vLLM 3B/7B KV", "PCIe D2H / H2D"),
                ("864-pt DLRM", "HBM vs DRAM"),
                ("ANN·GR·NCCL", "20G NIC · gRPC"),
            ],
        },
        {
            "x": 1.415,
            "w": 1.22,
            "num": "2",
            "title": "Predictors",
            "sub": "Calibration",
            "cards": [
                ("Physics-Ridge", "<3% CV MAPE"),
                ("DLRM Hybrid", "HBM Hot Cache"),
                ("All-to-All & ANN", "Scatter-Gather"),
            ],
        },
        {
            "x": 2.79,
            "w": 1.36,
            "num": "3",
            "title": "4D Pack & DES",
            "sub": "Core Engine",
            "cards": [
                ("Per-Node 4D Pack", "GPU/CPU/RAM/NIC"),
                ("Typed Free DAG", "Dual-Mode / 0-LLM"),
                ("KV & Soft Timeout", "Trace / Qual. Plug"),
            ],
            "highlight": True,
        },
        {
            "x": 4.305,
            "w": 1.28,
            "num": "4",
            "title": "Plan & Diag",
            "sub": "Decision Layer",
            "cards": [
                ("Capacity Probe", "SLA Knee & Top-3"),
                ("Right-Size BOM", "Node / Comp Diff"),
                ("11-Dim Diagnosis", "1-Click Quick-Fix"),
            ],
        },
        {
            "x": 5.74,
            "w": 1.22,
            "num": "5",
            "title": "Visual Studio",
            "sub": "FastAPI + React",
            "cards": [
                ("React Flow DAG", "Live Health LEDs"),
                ("4D Fleet Drawer", "Fixed/Auto · 0-CPU"),
                ("ECharts Views", "18-Stage & Curves"),
            ],
        },
    ]

    y_bot = 0.34
    y_top = 2.00
    panel_h = y_top - y_bot
    hdr_h = 0.34

    for col in cols:
        x, w = col["x"], col["w"]
        is_hi = col.get("highlight", False)

        outer = FancyBboxPatch(
            (x, y_bot),
            w,
            panel_h,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=C_PRIMARY_SOFT if is_hi else C_PANEL_BG,
            edgecolor=C_PRIMARY if is_hi else C_LIGHT_BORDER,
            linewidth=1.0 if is_hi else 0.85,
            zorder=1,
        )
        ax.add_patch(outer)

        hdr_bg = FancyBboxPatch(
            (x + 0.028, y_top - hdr_h - 0.025),
            w - 0.056,
            hdr_h,
            boxstyle="round,pad=0.0,rounding_size=0.038",
            facecolor=C_PRIMARY if is_hi else "#FFFFFF",
            edgecolor=C_PRIMARY if is_hi else C_LIGHT_BORDER,
            linewidth=0.7,
            zorder=2,
        )
        ax.add_patch(hdr_bg)

        ax.text(
            x + w / 2.0,
            y_top - 0.135,
            f"{col['num']}. {col['title']}",
            fontsize=8.2,
            fontweight="bold",
            color="#FFFFFF" if is_hi else C_PRIMARY,
            ha="center",
            va="center",
            zorder=3,
        )
        ax.text(
            x + w / 2.0,
            y_top - 0.285,
            col["sub"],
            fontsize=8.0,
            color="#DBEAFE" if is_hi else C_MUTED,
            ha="center",
            va="center",
            zorder=3,
        )

        card_top_start = y_top - hdr_h - 0.068
        card_h = 0.37
        card_gap = 0.045
        for idx, (line1, line2) in enumerate(col["cards"]):
            cy = card_top_start - (idx + 1) * card_h - idx * card_gap
            card = FancyBboxPatch(
                (x + 0.032, cy),
                w - 0.064,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.032",
                facecolor="#FFFFFF",
                edgecolor=C_BORDER if is_hi else C_LIGHT_BORDER,
                linewidth=0.7,
                zorder=2,
            )
            ax.add_patch(card)
            ax.text(
                x + w / 2.0,
                cy + card_h * 0.67,
                line1,
                fontsize=8.0,
                fontweight="bold",
                color=C_TEXT,
                ha="center",
                va="center",
                zorder=3,
            )
            ax.text(
                x + w / 2.0,
                cy + card_h * 0.28,
                line2,
                fontsize=8.0,
                color=C_MUTED,
                ha="center",
                va="center",
                zorder=3,
            )

    # Crisp forward arrows with visible shaft between columns
    arrow_y = y_bot + (panel_h - hdr_h) / 2.0 - 0.02
    for i in range(len(cols) - 1):
        x0 = cols[i]["x"] + cols[i]["w"] + 0.012
        x1 = cols[i + 1]["x"] - 0.012
        arr = FancyArrowPatch(
            (x0, arrow_y),
            (x1, arrow_y),
            arrowstyle="-|>,head_length=3.4,head_width=2.1",
            color=C_PRIMARY,
            linewidth=1.15,
            zorder=4,
        )
        ax.add_patch(arr)

    # Clean closed-loop interactive feedback rail at bottom (zero overlap with text)
    x_src = cols[4]["x"] + cols[4]["w"] * 0.50
    x_mid = cols[3]["x"] + cols[3]["w"] * 0.50
    x_dst = cols[2]["x"] + cols[2]["w"] * 0.50
    y_loop = 0.13

    ax.plot([x_src, x_src, x_dst], [y_bot - 0.01, y_loop, y_loop], color=C_PRIMARY, linewidth=0.95, linestyle="--", zorder=2)
    ax.plot([x_mid, x_mid], [y_bot - 0.01, y_loop], color=C_PRIMARY, linewidth=0.95, linestyle="--", zorder=2)
    arr_up = FancyArrowPatch(
        (x_dst, y_loop),
        (x_dst, y_bot - 0.005),
        arrowstyle="-|>,head_length=3.6,head_width=2.2",
        color=C_PRIMARY,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(arr_up)

    # Place feedback label cleanly centered on the rail with opaque white pill, safely between x_dst and x_src
    ax.text(
        (x_dst + x_src) / 2.0 + 0.02,
        y_loop,
        "What-If · 1-Click Quick-Fix · BOM Apply",
        fontsize=8.0,
        color=C_PRIMARY,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none"),
        zorder=5,
    )

    # Left bottom provenance badge (aligned with y_loop, strictly under Cols 1-2)
    ax.text(
        cols[0]["x"] + 0.02,
        y_loop,
        "14+ Real CSVs (V100S / 4090 / Xeon)",
        fontsize=8.0,
        color=C_MUTED,
        ha="left",
        va="center",
    )

    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_architecture.pdf")
    fig.savefig(out_dir / "fig1_architecture.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'fig1_architecture.pdf'} & .png")


def main() -> None:
    plot_fig1_architecture(OUT_DIR)
    plot_fig2_highlights(OUT_DIR)


if __name__ == "__main__":
    main()
