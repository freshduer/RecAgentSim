#!/usr/bin/env python3
"""Controlled Ablation Refinement for S2 (64-GPU 0-LLM 5-Stage Bottleneck Progression)
and S3 (Balanced 64-GPU 36x7B + 20xGR + 8xDLRM KV HBM Cliff)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_scaleout_experiments import (
    _build_zero_llm_64_or_128_blueprint,
    _execute_pool,
    _run_direct_des_task,
    _run_v3_blueprint_task,
)


def _with_ann_timeout(bp: Dict[str, Any], timeout_ms: float | None, rg: int = 12) -> Dict[str, Any]:
    bp = json.loads(json.dumps(bp))
    for n in bp["dag_nodes"]:
        if n["kind"] == "ann_search":
            n["timeout_ms"] = timeout_ms
            n["params"]["replica_groups"] = rg
    return bp


def main() -> None:
    out_dir = Path("data/results_scaleout")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # ── Clean S2: 64-GPU (24 hosts) 0-LLM 5-Architecture Controlled Progression ──
    print("\n=== [Clean S2] 64-GPU 0-LLM 5-Stage Bottleneck Progression ===", flush=True)
    qps_grid = [200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1600.0, 2000.0, 2400.0]
    configs = [
        ("v1_no_softto_dram", "V100S No-SoftTO + DRAM Spill", "dram_spill", None, 6),
        ("v2_softto_dram", "V100S + SoftTO (DRAM Spill)", "dram_spill", 15.0, 12),
        ("v3_softto_mp8", "V100S + SoftTO + MP-HBM (S=8)", "mp_sharded", 15.0, 12),
        ("v4_softto_hybrid", "V100S + SoftTO + Hybrid Cache", "hybrid_cache", 15.0, 12),
        ("v5_hetero_hybrid", "Hetero 4090+V100S + Hybrid", "hetero_opt", 15.0, 12),
    ]
    s2_tasks: List[Dict[str, Any]] = []
    for ckey, clabel, base_var, ann_to, ann_rg in configs:
        bp = _with_ann_timeout(_build_zero_llm_64_or_128_blueprint(64, base_var), ann_to, ann_rg)
        # Ensure enough CPU nodes (12 CPU nodes) for 12 replica groups when SoftTO enabled so CPU isn't confounded
        if ann_rg == 12:
            bp["cpu_nodes"] = 12
            bp["hardware"]["num_cpu_nodes"] = 12
        for q in qps_grid:
            wl = {
                "lc_qps": q,
                "feed_qps": 0.0,
                "burst_multiplier": 1.0,
                "sla_lc_e2e_p99_ms": 50.0,
                "sla_lc_ttft_p99_ms": 50.0,
                "sla_feed_e2e_p99_ms": 50.0,
                "duration_seconds": 14.0,
                "warmup_seconds": 3.0,
                "active_user_pool": 12000,
                "seed": 6100 + int(q),
            }
            s2_tasks.append(
                {
                    "blueprint": bp,
                    "workload": wl,
                    "meta": {
                        "sub_exp": "S2_clean_64gpu_0llm",
                        "label": f"64G-{ckey}-q{int(q)}",
                        "variant": ckey,
                        "variant_label": clabel,
                    },
                }
            )
    s2_rows = _execute_pool(_run_v3_blueprint_task, s2_tasks, workers=45, tag="S2-clean")
    s2_df = pd.DataFrame(s2_rows).sort_values(["variant", "offered_lc_qps"])
    s2_df.to_csv(out_dir / "exp_s2_clean_64gpu_0llm.csv", index=False)

    # ── Clean S3: Balanced 64-GPU (36x 7B LLM + 20x GR + 8x DLRM) KV Cliff ────
    print("\n=== [Clean S3] Balanced 64-GPU (36x 7B) KV HBM Cliff ===", flush=True)
    # 9x the 4x7B setup -> 36x 7B LLM + 20x GR + 8x DLRM = 64 GPUs (16 GPU nodes + 8 CPU nodes = 24 hosts)
    qps_s3 = [36.0, 54.0, 67.5, 81.0, 94.5, 112.5]
    kv_policies = [
        ("lru_recompute", "LRU-Recompute"),
        ("cdf_lease", "CDF-Lease (Continuum)"),
        ("semantic_hint", "Semantic-Hint (Sutradhara)"),
        ("dram_offload", "DRAM-Offload (Async PCIe)"),
    ]
    s3_tasks: List[Dict[str, Any]] = []
    for q in qps_s3:
        for pkey, plabel in kv_policies:
            s3_tasks.append(
                {
                    "candidate_kwargs": {
                        "candidate_id": f"s3c_64g_7b_{pkey}_q{int(q)}",
                        "cluster_mode": "dual_mode_shared",
                        "llm_model": "Qwen2.5-7B-Instruct",
                        "gpu_type": "V100S-32GB",
                        "num_llm_replicas": 36,
                        "num_gr_replicas": 20,
                        "num_dlrm_replicas": 8,
                        "num_ann_replicas": 8,
                        "cpu_nodes": 8,
                        "gr_enabled": True,
                        "routing_policy": "gr_only",
                        "gr_beam_width": 16,
                        "kv_policy": pkey,
                        "dram_offload_gb": 64.0,
                        "max_num_seqs": 64,
                        "warm_cache_fraction": 0.92,
                        "context_token_scale": 1.0,
                        "min_prompt_tokens": 1800,
                        "decode_token_scale": 0.65,
                        "dlrm_max_batch_size": 32,
                    },
                    "lc_qps": q,
                    "feed_qps": 90.0,
                    "duration_seconds": 50.0,
                    "warmup_seconds": 10.0,
                    "active_user_pool": 12000,
                    "seed": 7100 + int(q * 10),
                    "meta": {
                        "sub_exp": "S3_clean_64gpu_7b_kv",
                        "label": f"64G-7B-{pkey}-q{q}",
                        "policy": pkey,
                        "policy_label": plabel,
                        "num_gpu_nodes": 16,
                        "num_cpu_nodes": 8,
                        "total_nodes": 24,
                    },
                }
            )
    s3_rows = _execute_pool(_run_direct_des_task, s3_tasks, workers=24, tag="S3-clean")
    s3_df = pd.DataFrame(s3_rows).sort_values(["policy", "offered_lc_qps"])
    s3_df.to_csv(out_dir / "exp_s3_clean_64gpu_7b_kv.csv", index=False)

    print(f"\n[OK] Clean S2 & S3 completed in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
