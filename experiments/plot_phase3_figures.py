#!/usr/bin/env python3
"""Generate publication-quality MLSys/EuroSys figures from Phase 3 CSV results (`data/results_phase3/`).

Outputs high-resolution `.png` (300 DPI) and vector `.pdf` charts to `figures/`:
  - `fig1_cluster_modes_fallback_storm.{png,pdf}`
  - `fig2_gr_pareto_3d_and_crossover.{png,pdf}`
  - `fig3_kv_policy_7b_hbm_cliff.{png,pdf}`
  - `fig4_control_plane_and_staleness.{png,pdf}`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.dpi": 300,
    }
)

COLORS = {
    "Static-Split": "#7f7f7f",
    "Naive-Colocate": "#d62728",
    "SOTA-Prio": "#ff7f0e",
    "DualMode-Coord": "#1f77b4",
    "LRU-Recompute": "#d62728",
    "CDF-Lease (Continuum)": "#ff7f0e",
    "Semantic-Hint (Sutradhara)": "#9467bd",
    "DRAM-Offload (PCIe 11-15x)": "#2ca02c",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_dir / (stem + '.png')} & .pdf", flush=True)


def plot_exp1(res_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(res_dir / "exp1_cluster_modes_fallback_storm.csv")
    ts = pd.read_csv(res_dir / "exp1_fallback_storm_timeseries.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # Panel A: Steady 16-GPU LC Goodput vs QPS
    ax = axes[0]
    steady = df[df["regime"] == "steady_16gpu"]
    for label, sub in steady.groupby("arch_label", sort=False):
        sub = sub.sort_values("target_lc_qps")
        ax.plot(
            sub["target_lc_qps"],
            sub["lc_goodput_qps"],
            marker="o",
            linewidth=2.0,
            color=COLORS.get(label),
            label=label,
        )
    ax.set_title("(a) 16x V100S Steady LC Goodput")
    ax.set_xlabel("Offered LC Arrival Rate (QPS)")
    ax.set_ylabel("SLA-Compliant LC Goodput (QPS)")
    ax.legend(frameon=True)

    # Panel B: Flash-Sale Fallback Storm Time-Series (LC E2E p99)
    ax = axes[1]
    t_max = ts["time_sec"].max()
    burst_lo, burst_hi = (10.0, 18.0) if t_max <= 30.0 else (25.0, 45.0)
    ax.axvspan(burst_lo, burst_hi, color="#ffcccc", alpha=0.35, label="Flash-Sale Burst")
    for label, sub in ts.groupby("arch_label", sort=False):
        sub = sub.sort_values("time_sec")
        ax.plot(
            sub["time_sec"],
            sub["lc_e2e_p99_ms"] / 1000.0,
            linewidth=2.0,
            color=COLORS.get(label),
            label=label,
        )
    ax.axhline(6.0, color="black", linestyle="--", linewidth=1.2, label="LC E2E SLA (6s)")
    ax.set_title("(b) Flash-Sale Fallback Storm Cascade")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("LC E2E p99 Latency (s)")
    ax.legend(frameon=True, loc="upper left")

    # Panel C: Flash-Sale Storm Summary (Goodput & Feed Hit Rate)
    ax = axes[2]
    storm = df[df["regime"] == "flash_sale_16gpu"].copy()
    order = ["Static-Split", "Naive-Colocate", "SOTA-Prio", "DualMode-Coord"]
    storm["order"] = storm["arch_label"].map({k: i for i, k in enumerate(order)})
    storm = storm.sort_values("order")
    x = np.arange(len(storm))
    bars = ax.bar(
        x - 0.18,
        storm["lc_goodput_qps"],
        width=0.36,
        color=[COLORS.get(lbl, "#333333") for lbl in storm["arch_label"]],
        label="LC Goodput (QPS)",
    )
    ax2 = ax.twinx()
    ax2.bar(
        x + 0.18,
        storm["feed_cache_hit_rate"] * 100.0,
        width=0.36,
        color="#aec7e8",
        edgecolor="#1f77b4",
        hatch="//",
        label="Feed Cache Hit (%)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(storm["arch_label"], rotation=15, ha="right")
    ax.set_ylabel("LC Goodput (QPS)")
    ax2.set_ylabel("Feed Cache Hit Rate (%)")
    ax2.set_ylim(0, 105)
    ax.set_title("(c) Storm Goodput & Cache Hit (16 GPUs)")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig1_cluster_modes_fallback_storm")


def plot_exp2(res_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(res_dir / "exp2_gr_pareto_3d.csv")
    xover = pd.read_csv(res_dir / "exp2_gr_crossover_qps.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # Panel A: 16-GPU 3D Pareto Projection (Cost $/1k LC vs Effective Hit@10, color = LC p99)
    ax = axes[0]
    sub16 = df[df["budget_gpus"] == 16].copy()
    sub16_ok = sub16[sub16["lc_goodput_qps"] > 0.1]
    sc = ax.scatter(
        sub16_ok["cost_per_1k_lc_usd"],
        sub16_ok["effective_hit_at_10"],
        c=sub16_ok["lc_e2e_p99_ms"] / 1000.0,
        cmap="viridis_r",
        s=55,
        alpha=0.80,
        edgecolors="k",
        linewidths=0.4,
    )
    pf = sub16_ok[sub16_ok["is_pareto_optimal"]].sort_values("cost_per_1k_lc_usd")
    ax.plot(pf["cost_per_1k_lc_usd"], pf["effective_hit_at_10"], "r--", linewidth=1.8, label="3D Pareto Frontier")
    ax.scatter(
        pf["cost_per_1k_lc_usd"],
        pf["effective_hit_at_10"],
        s=110,
        facecolors="none",
        edgecolors="red",
        linewidths=2.0,
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("LC E2E p99 (s)")
    ax.set_title("(a) 16-GPU 3D Pareto: Quality vs Cost vs p99")
    ax.set_xlabel("Cost per 1k SLA-Compliant LC Sessions ($)")
    ax.set_ylabel("Effective Hit@10")
    ax.legend(frameon=True, loc="lower right")

    # Panel B: Utility-Weighted Goodput (Hit@10 * QPS / $) across Top Configurations & Turn-2 EE
    ax = axes[1]
    top = sub16_ok.sort_values("utility_weighted_goodput", ascending=False).head(8)
    y = np.arange(len(top))
    colors = ["#2ca02c" if e == 2 else "#1f77b4" for e in top["early_exit_turn_cap"].fillna(0)]
    ax.barh(y, top["utility_weighted_goodput"], color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(top["candidate_id"].str.replace("g16_", ""), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Utility-Weighted Goodput (Hit@10 × QPS / $)")
    ax.set_title("(b) Top-8 16-GPU Topologies (Green = Turn-2 EE)")

    # Panel C: Traffic Crossover QPS ("When does GR-SID pay off vs Scaling LLM / Early Exit?")
    ax = axes[2]
    palette = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c"]
    for idx, (label, sub) in enumerate(xover.groupby("config_label", sort=False)):
        sub = sub.sort_values("target_lc_qps")
        ax.plot(
            sub["target_lc_qps"],
            sub["utility_weighted_goodput"],
            marker="o",
            linewidth=2.0,
            color=palette[idx % len(palette)],
            label=label,
        )
    ax.set_title("(c) 16-GPU GR-SID vs LLM-Scale Crossover")
    ax.set_xlabel("Offered LC Arrival Rate (QPS)")
    ax.set_ylabel("Utility-Weighted Goodput (Hit@10 × QPS / $)")
    ax.legend(frameon=True, fontsize=7.8)
    _save_fig(fig, fig_dir, "fig2_gr_pareto_3d_and_crossover")


def plot_exp3(res_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(res_dir / "exp3_kv_policies_7b.csv")
    # Pick primary long-context scale (lowest scale present, e.g., 4.5)
    cscale = sorted(df["context_token_scale"].unique())[0]
    sub = df[df["context_token_scale"] == cscale].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    for label, grp in sub.groupby("policy_label", sort=False):
        grp = grp.sort_values("target_lc_qps")
        col = COLORS.get(label)
        axes[0].plot(grp["target_lc_qps"], grp["lc_e2e_p99_ms"] / 1000.0, marker="o", linewidth=2.0, color=col, label=label)
        axes[1].plot(
            grp["target_lc_qps"],
            grp["stage_kv_recompute_ms"] + grp["stage_kv_offload_reload_ms"],
            marker="s",
            linewidth=2.0,
            color=col,
            label=label,
        )
        axes[2].plot(grp["target_lc_qps"], grp["lc_goodput_qps"], marker="^", linewidth=2.0, color=col, label=label)

    axes[0].set_title(f"(a) Qwen2.5-7B LC E2E p99 (9.74 GiB HBM Cliff)")
    axes[0].set_xlabel("Offered LC Arrival Rate (QPS, 4x 7B GPUs)")
    axes[0].set_ylabel("LC E2E p99 Latency (s)")
    axes[0].legend(frameon=True)

    axes[1].set_title("(b) KV Restore Penalty (Recompute vs PCIe Reload)")
    axes[1].set_xlabel("Offered LC Arrival Rate (QPS)")
    axes[1].set_ylabel("Mean KV Restore Overhead (ms/session)")
    axes[1].legend(frameon=True)

    axes[2].set_title("(c) SLA-Compliant LC Goodput under KV Pressure")
    axes[2].set_xlabel("Offered LC Arrival Rate (QPS)")
    axes[2].set_ylabel("LC Goodput (QPS)")
    axes[2].legend(frameon=True)
    _save_fig(fig, fig_dir, "fig3_kv_policy_7b_hbm_cliff")


def plot_exp4(res_dir: Path, fig_dir: Path) -> None:
    df4a = pd.read_csv(res_dir / "exp4a_control_plane_protocol.csv")
    df4b = pd.read_csv(res_dir / "exp4b_staleness_churn_cancellation.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # Panel A: HTTP/JSON vs gRPC Feed p99 at High QPS
    ax = axes[0]
    for proto, col, lbl in [("http_json", "#d62728", "HTTP/1.1 + JSON"), ("grpc", "#1f77b4", "gRPC + Protobuf")]:
        sub = df4a[df4a["orchestrator_protocol"] == proto].sort_values("total_arrival_qps")
        ax.plot(sub["total_arrival_qps"], sub["feed_e2e_p99_ms"], marker="o", linewidth=2.2, color=col, label=lbl)
    ax.set_title("(a) Control-Plane Protocol: Feed p99 vs QPS")
    ax.set_xlabel("Total Cluster Arrival Rate (QPS)")
    ax.set_ylabel("Feed Fallback p99 Latency (ms)")
    ax.legend(frameon=True)

    # Panel B: Wasted BE Token Ratio (%) & Absolute Wasted BE Tokens (k) vs Drift Rate
    ax = axes[1]
    for label, col in [
        ("No-Cancel (SOTA-Prio)", "#d62728"),
        ("Staleness-Aware Cancel (DualMode)", "#2ca02c"),
    ]:
        sub = df4b[df4b["policy_label"] == label].sort_values("drift_churn_rate_per_min")
        ax.plot(
            sub["drift_churn_rate_per_min"],
            sub["wasted_be_token_ratio"] * 100.0,
            marker="s",
            linewidth=2.2,
            color=col,
            label=label,
        )
        if "wasted_be_tokens" in sub.columns:
            for r in sub.itertuples():
                ax.annotate(
                    f"{r.wasted_be_tokens/1000:.0f}k",
                    (r.drift_churn_rate_per_min, r.wasted_be_token_ratio * 100.0),
                    textcoords="offset points",
                    xytext=(0, 6 if "No-Cancel" in label else -12),
                    ha="center",
                    fontsize=7.5,
                    color=col,
                )
    ax.set_title("(b) Wasted BE Token Ratio & Tokens vs Drift")
    ax.set_xlabel("User Churn / Inventory Drift Rate (events/min)")
    ax.set_ylabel("Wasted BE Token Ratio (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, loc="lower right")

    # Panel C: Effective Cache Hit Rate & LC Goodput Gain under Drift
    ax = axes[2]
    for label, col in [
        ("No-Cancel (SOTA-Prio)", "#d62728"),
        ("Staleness-Aware Cancel (DualMode)", "#2ca02c"),
    ]:
        sub = df4b[df4b["policy_label"] == label].sort_values("drift_churn_rate_per_min")
        ax.plot(
            sub["drift_churn_rate_per_min"],
            sub["feed_cache_hit_rate"] * 100.0,
            marker="^",
            linewidth=2.2,
            color=col,
            label=f"{label} (Hit%)",
        )
    ax.set_title("(c) Effective Feed Cache Hit Rate under Drift")
    ax.set_xlabel("User Churn / Inventory Drift Rate (events/min)")
    ax.set_ylabel("Effective Feed Cache Hit Rate (%)")
    ax.legend(frameon=True)
    _save_fig(fig, fig_dir, "fig4_control_plane_and_staleness")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Phase 3 MLSys/EuroSys Figures.")
    p.add_argument("--results-dir", type=str, default="data/results_phase3")
    p.add_argument("--figures-dir", type=str, default="figures")
    args = p.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_exp1(res_dir, fig_dir)
    plot_exp2(res_dir, fig_dir)
    plot_exp3(res_dir, fig_dir)
    plot_exp4(res_dir, fig_dir)
    print(f"[DONE] All 4 publication figures generated in {fig_dir}/", flush=True)


if __name__ == "__main__":
    main()
