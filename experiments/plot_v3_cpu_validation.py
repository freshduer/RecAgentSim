#!/usr/bin/env python3
"""Plot publication-grade validation figures from 3-Node 0-GPU Distributed RecSys Real-Cluster Validation.

Reads:
  - `data/validation_v3/v3_cpu_3node_validation_report.json`
  - `data/validation_v3/real_a4_bursty_ood.parquet`
  - `data/validation_v3/trace_a4_bursty_ood.jsonl`

Outputs:
  - `figures/fig6_v3_3node_e2e_ranking_rightsize.{png,pdf}`
  - `data/validation_v3/v3_cpu_3node_summary.csv`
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

VAL_DIR = REPO_ROOT / "data" / "validation_v3"
FIG_DIR = REPO_ROOT / "figures"


def _run_sim_bursty_per_request(report: Dict[str, Any]) -> pd.DataFrame:
    """Re-run the Bursty OOD trace through WholeSessionSimulator directly to get per-request timestamps for 1s sliding window."""
    from ground_truth.run_distributed_cpu_recsys_gt import ScenarioConfig, build_exact_v3_blueprint
    from rec_sim.api.server import BlueprintConfig, WorkloadConfig, _build_v2_and_topology
    from rec_sim.core.session_engine import WholeSessionSimulator
    from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
    from rec_sim.core.workload_generator import load_custom_trace_content

    a4 = next(x for x in report["suite_a_e2e_gap"] if x["config"]["name"] == "a4_bursty_ood_spike")
    cfg = ScenarioConfig(**a4["config"])
    jsonl = (VAL_DIR / "trace_a4_bursty_ood.jsonl").read_text(encoding="utf-8")
    bp_obj = BlueprintConfig.model_validate(build_exact_v3_blueprint(cfg, cpu_node_cores=report["metadata"]["cpu_node_cores"]))
    topo, v2_ctx, _ = _build_v2_and_topology(bp_obj)
    bundle = HardwareCalibrationBundle(
        model_name="Qwen2.5-3B-Instruct",
        profile_dir=str(REPO_ROOT / "data" / "profiles"),
        orchestrator_transport=cfg.protocol,
        fast_init=True,
    )
    events, _ = load_custom_trace_content(jsonl, fmt="jsonl", seed=cfg.seed)
    sim = WholeSessionSimulator(
        topology=topo,
        calibration=bundle,
        trace_table=None,
        sla_lc_e2e_p99_ms=cfg.sla_p99_ms,
        sla_lc_ttft_p99_ms=cfg.sla_p99_ms,
        seed=cfg.seed,
        v2_context=v2_ctx,
    )
    res = sim.run(events, warmup_ms=cfg.warmup_s * 1000.0)
    return res.lc_df.sort_values("arrival_ms").reset_index(drop=True)


def main() -> None:
    rep_path = VAL_DIR / "v3_cpu_3node_validation_report.json"
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    suite_a = report["suite_a_e2e_gap"]
    suite_b = report["suite_b_ranking_fidelity"]
    suite_c = report["suite_c_closed_loop_right_size"]

    # Export flat CSV summary
    rows = []
    for item in suite_a:
        rows.append(
            {
                "suite": "A",
                "name": item["config"]["name"],
                "real_p50_ms": item["real"]["p50_ms"],
                "sim_p50_ms": item["simulator"]["p50_ms"],
                "real_p99_ms": item["real"]["p99_ms"],
                "sim_p99_ms": item["simulator"]["p99_ms"],
                "real_to_pct": round(item["real"]["timeout_degrade_rate"] * 100, 1),
                "sim_to_pct": round(item["simulator"]["timeout_degrade_rate"] * 100, 1),
                "p50_err_pct": item["errors"]["p50_rel_err_pct"],
                "p99_err_pct": item["errors"]["p99_rel_err_pct"],
            }
        )
    for item in suite_b["configs"]:
        rows.append(
            {
                "suite": "B",
                "name": item["name"],
                "real_p50_ms": item["real"]["p50_ms"],
                "sim_p50_ms": item["simulator"]["p50_ms"],
                "real_p99_ms": item["real"]["p99_ms"],
                "sim_p99_ms": item["simulator"]["p99_ms"],
                "real_to_pct": round(item["real"]["timeout_degrade_rate"] * 100, 1),
                "sim_to_pct": round(item["simulator"]["timeout_degrade_rate"] * 100, 1),
                "p50_err_pct": item["errors"]["p50_rel_err_pct"],
                "p99_err_pct": item["errors"]["p99_rel_err_pct"],
            }
        )
    pd.DataFrame(rows).to_csv(VAL_DIR / "v3_cpu_3node_summary.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=220)

    # Panel A: Suite A (3-Node E2E + Soft Timeout A/B) Real vs Sim p50 & p99
    ax = axes[0]
    short_names = [
        "Low\n60q",
        "Med\n140q",
        "High\n240q",
        "Bursty\nOOD",
        "8-Shard\nNo TO",
        "8-Shard\nTO=4ms",
    ]
    x = np.arange(len(suite_a))
    w = 0.34
    r_p99 = [i["real"]["p99_ms"] for i in suite_a]
    s_p99 = [i["simulator"]["p99_ms"] for i in suite_a]
    ax.bar(x - w / 2, r_p99, width=w, color="#0F172A", label="Real 3-Node Cluster (p99)")
    ax.bar(x + w / 2, s_p99, width=w, color="#1D4ED8", alpha=0.88, label="RecAgentSim v3.0 (p99)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_ylabel("End-to-End p99 Latency (ms)")
    ax.set_title("(a) 3-Node 0-LLM E2E, OOD Burst & Soft Timeout", fontweight="bold", pad=8)
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="white")

    # Panel B: Suite B (10-Config What-If Ranking Fidelity Scatter)
    ax = axes[1]
    cfgs = suite_b["configs"]
    rm = suite_b["metrics"]
    rx = np.array([c["real"]["p99_ms"] for c in cfgs])
    sy = np.array([c["simulator"]["p99_ms"] for c in cfgs])
    ax.scatter(rx, sy, s=55, color="#1D4ED8", edgecolors="#0F172A", linewidth=0.7, zorder=4)
    lim_max = max(float(rx.max()), float(sy.max())) * 1.15
    ax.plot([0, lim_max], [0, lim_max], ls="--", color="#64748B", lw=1.2, label="Ideal y = x")
    for idx, c in enumerate(cfgs):
        tag = c["name"].split("_")[0]
        ax.annotate(tag, (rx[idx], sy[idx]), textcoords="offset points", xytext=(4, 3), fontsize=7.2, color="#334155")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Real 3-Node Cluster p99 (ms)")
    ax.set_ylabel("RecAgentSim v3.0 Predicted p99 (ms)")
    ax.set_title(
        f"(b) 10-Config What-If Ranking\nSpearman ρ={rm['p99_spearman_rho']:.3f}, Kendall τ={rm['p99_kendall_tau']:.3f}",
        fontweight="bold",
        pad=6,
    )
    ax.grid(True)
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, facecolor="white")

    # Panel C: Suite C Closed-Loop Right-Size Before vs After (Real vs Sim)
    ax = axes[2]
    cats = ["Before\n(Starved)", "After\n(Sim Right-Size)"]
    cx = np.arange(len(cats))
    cw = 0.30
    real_ba = [suite_c["before_real"]["p99_ms"], suite_c["after_real"]["p99_ms"]]
    sim_ba = [suite_c["before_sim"]["p99_ms"], suite_c["after_sim"]["p99_ms"]]
    b_r = ax.bar(cx - cw / 2, real_ba, width=cw, color="#0F172A", label="Real 3-Node Cluster")
    b_s = ax.bar(cx + cw / 2, sim_ba, width=cw, color="#059669", label="RecAgentSim v3.0")
    sla = suite_c["sla_target_p99_ms"]
    ax.axhline(sla, color="#DC2626", ls="--", lw=1.6, label=f"SLA Target ({sla:.0f} ms)")
    for bars in (b_r, b_s):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(real_ba) * 0.02, f"{h:.1f}ms", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(max(real_ba), max(sim_ba), sla) * 1.22)
    ax.set_ylabel("End-to-End p99 Latency (ms)")
    ax.set_title("(c) Closed-Loop Right-Size Verification on Real Nodes", fontweight="bold", pad=8)
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_v3_3node_e2e_ranking_rightsize.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_v3_3node_e2e_ranking_rightsize.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_DIR / 'fig6_v3_3node_e2e_ranking_rightsize.png'}")


if __name__ == "__main__":
    main()
