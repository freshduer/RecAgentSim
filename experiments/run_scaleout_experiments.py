#!/usr/bin/env python3
"""Large-Scale Production Scale-Out & Heterogeneous Fleet Experiments (16 -> 256 GPUs).

Executes 100% real RecAgentSim v3.2 DES + 4D per-node placement simulations across
production-scale clusters (16, 32, 64, 128, 256 GPUs; 6 -> 80 physical hosts):

  - Exp S1 (`exp_s1_cluster_scaleout_16_to_256.csv`):
      (a) Dual-Mode Flash-Sale Storm Scheduler Scale-Out (Static-Split, Naive-Colocate,
          SOTA-Prio, DualMode-Coord) from 16 -> 32 -> 64 -> 128 -> 256 GPUs.
      (b) Heterogeneous Fleet Cost-Performance Scale-Out (Homo V100S vs Homo RTX4090
          vs Hetero 4090+V100S+A100) from 16 -> 256 GPUs, recording Goodput, p99,
          $/hr, $/1k req, Goodput/$, AND warm DES wall-clock runtime + events/sec.

  - Exp S2 (`exp_s2_zero_llm_4d_hybrid_cache_scale.csv` & `exp_s2_rightsize_64gpu.json`):
      Large-scale 0-LLM 11-stage Multi-Table RecSys DAG (2 parallel Vector Indices +
      Feature Store + Coarse Funnel + Parallel CTR 48GB HBM + CVR 192GB Sparse Table +
      Wukong Fusion + 2nd-Stage Reranker + Biz Guardrail) on 64 GPUs (24 hosts) and
      128 GPUs (48 hosts) up to 3,200 QPS, comparing:
        1) V100S Host-DRAM Spill (0 GB HBM Cache)
        2) V100S MP-Sharded HBM (S=8 Cross-Node All-to-All)
        3) V100S Hybrid HBM Cache (16 GB / 90% hit)
        4) Hetero 4090+V100S + Hybrid Cache + ANN Soft Timeout
      Plus closed-loop 64-GPU 0-CPU-Node Co-location -> `run_right_size()` BOM diff.

  - Exp S3 (`exp_s3_kv_cliff_64gpu_7b.csv`):
      64-GPU (16 GPU hosts + 8 CPU hosts = 24 hosts) Qwen2.5-7B 9.69 GiB KV HBM Cliff
      across all 4 KV retention policies (LRU-Recompute, CDF-Lease, Semantic-Hint,
      DRAM-Offload) from 48 -> 150 LC QPS (12x larger than legacy 4-GPU run).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ═════════════════════════════════════════════════════════════════════════════
# Worker-Process Warm Cache (eliminates cold CSV-loading from wall-clock timing)
# ═════════════════════════════════════════════════════════════════════════════
_WORKER_READY = False
_WORKER_BUNDLES: Dict[str, Any] = {}
_WORKER_TRACE_TABLE: Any = None


def _init_worker() -> None:
    global _WORKER_READY, _WORKER_BUNDLES, _WORKER_TRACE_TABLE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from rec_sim.api.server import _run_sim_from_dicts, _build_presets
    from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
    from rec_sim.core.workload_generator import TrajectoryLookupTable

    profile_dir = str(REPO_ROOT / "data" / "profiles")
    trace_pq = str(REPO_ROOT / "data" / "traces" / "offline_trajectories.parquet")
    _WORKER_TRACE_TABLE = TrajectoryLookupTable(trace_pq)
    for model_name in ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"):
        _WORKER_BUNDLES[model_name] = HardwareCalibrationBundle(
            model_name=model_name,
            profile_dir=profile_dir,
            ann_backend="faiss_ivf",
            ann_catalog_size=1000000,
            gr_beam_width=16,
            orchestrator_transport="grpc",
            fast_init=True,
        )
    # Warm server singleton caches via tiny 5s preset run
    p0 = _build_presets()[0]
    wl0 = dict(p0["workload"])
    wl0["duration_seconds"] = 5.0
    wl0["warmup_seconds"] = 1.0
    wl0["lc_qps"] = 20.0
    _run_sim_from_dicts(p0["blueprint"], wl0)
    _WORKER_READY = True


def _run_direct_des_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run WholeSessionSimulator directly (supports arbitrary 16..256 GPU fleets & bursts)."""
    from rec_sim.core.session_engine import WholeSessionSimulator
    from rec_sim.core.workload_generator import generate_open_loop_trace
    from rec_sim.planner.rec_search import CandidateConfig, _scale_event_prompts

    if not _WORKER_READY:
        _init_worker()

    cand = CandidateConfig(**task["candidate_kwargs"])
    bundle = _WORKER_BUNDLES[cand.llm_model]
    topo = cand.to_topology()

    events = generate_open_loop_trace(
        lc_qps=float(task["lc_qps"]),
        feed_qps=float(task["feed_qps"]),
        duration_seconds=float(task["duration_seconds"]),
        gr_enabled=cand.gr_enabled,
        trace_table=_WORKER_TRACE_TABLE,
        routing_policy=cand.routing_policy,
        adaptive_gr_fraction=cand.adaptive_gr_fraction,
        active_user_pool=int(task["active_user_pool"]),
        bursts=task.get("bursts"),
        seed=int(task["seed"]),
    )
    if cand.context_token_scale != 1.0 or cand.min_prompt_tokens > 0 or cand.decode_token_scale != 1.0:
        events = _scale_event_prompts(
            events,
            scale=cand.context_token_scale,
            min_prompt_tokens=cand.min_prompt_tokens,
            decode_scale=cand.decode_token_scale,
        )
    sim = WholeSessionSimulator(
        topology=topo,
        calibration=bundle,
        trace_table=_WORKER_TRACE_TABLE,
        adaptive_early_exit_queue_threshold=cand.adaptive_early_exit_queue_threshold,
        be_staleness_deadline_ms=cand.be_staleness_deadline_ms,
        sla_lc_e2e_p99_ms=float(task.get("sla_lc_e2e_p99_ms", 6000.0)),
        sla_lc_ttft_p99_ms=float(task.get("sla_lc_ttft_p99_ms", 500.0)),
        sla_feed_fallback_ms=float(task.get("sla_feed_e2e_p99_ms", 100.0)),
        warm_cache_fraction=cand.warm_cache_fraction,
        enable_staleness_expiry=cand.enable_staleness_expiry,
        dlrm_max_batch_size=cand.dlrm_max_batch_size,
        seed=int(task["seed"]),
    )

    t0 = time.perf_counter()
    res = sim.run(events, warmup_ms=float(task["warmup_seconds"]) * 1000.0)
    wall_s = time.perf_counter() - t0
    m = res.summary
    n_events = len(events)
    hr_cost = float(cand.hourly_cost_usd)
    lc_gp = float(m.get("lc_goodput_qps", 0.0))

    out = dict(task["meta"])
    out.update(
        {
            "total_gpus": int(cand.num_llm_replicas + cand.num_gr_replicas + cand.num_dlrm_replicas),
            "offered_lc_qps": float(task["lc_qps"]),
            "offered_feed_qps": float(task["feed_qps"]),
            "total_input_events": int(n_events),
            "sim_wall_s": round(wall_s, 3),
            "sim_events_per_sec": round(n_events / max(wall_s, 1e-6), 1),
            "lc_goodput_qps": round(lc_gp, 3),
            "lc_slo_attainment": round(float(m.get("lc_slo_attainment", 0.0)), 4),
            "lc_e2e_p50_ms": round(float(m.get("lc_e2e_p50_ms", 0.0)), 2),
            "lc_e2e_p99_ms": round(float(m.get("lc_e2e_p99_ms", 0.0)), 2),
            "lc_ttft_p50_ms": round(float(m.get("lc_ttft_p50_ms", 0.0)), 2),
            "feed_e2e_p99_ms": round(float(m.get("feed_e2e_p99_ms", 0.0)), 2),
            "feed_cache_hit_rate": round(float(m.get("feed_cache_hit_rate", 0.0)), 4),
            "kv_evictions": int(m.get("kv_evictions", 0)),
            "kv_offloads": int(m.get("kv_offloads", 0)),
            "wasted_be_token_ratio": round(float(m.get("wasted_be_token_ratio", 0.0)), 4),
            "hourly_cost_usd": round(hr_cost, 2),
            "cost_per_1k_lc_usd": round((hr_cost / 3600.0) / max(lc_gp, 1e-4) * 1000.0, 4),
            "goodput_per_dollar": round(lc_gp / max(hr_cost, 1e-6), 4),
        }
    )
    return out


def _run_v3_blueprint_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run full RecAgentSim v3.2 4D per-node placement + heterogeneous GPU DES."""
    from rec_sim.api.server import _run_sim_from_dicts

    if not _WORKER_READY:
        _init_worker()

    t0 = time.perf_counter()
    res = _run_sim_from_dicts(task["blueprint"], task["workload"])
    wall_s = time.perf_counter() - t0
    k = res["kpis"]
    r4 = res["resources_4d"]
    bns = res.get("bottleneck_ranking") or []
    top_bn = str(bns[0].get("dimension", "none")) if bns else "none"
    top_bn_title = str(bns[0].get("title") or bns[0].get("component_label") or bns[0].get("message") or "none") if bns else "none"

    out = dict(task["meta"])
    out.update(
        {
            "total_gpus": int(k["total_gpus"]),
            "num_gpu_nodes": int(k["num_gpu_nodes"]),
            "num_cpu_nodes": int(k["num_cpu_nodes"]),
            "total_nodes": int(k["total_nodes"]),
            "total_cpu_cores": int(k["total_cpu_cores"]),
            "total_host_dram_gb": float(k["total_host_dram_gb"]),
            "offered_lc_qps": float(task["workload"]["lc_qps"]),
            "offered_feed_qps": float(task["workload"]["feed_qps"]),
            "lc_completed": int(k["lc_completed"]),
            "feed_completed": int(k["feed_completed"]),
            "sim_wall_s": round(wall_s, 3),
            "lc_goodput_qps": round(float(k["lc_goodput_qps"]), 3),
            "lc_slo_attainment": round(float(k["lc_slo_attainment"]), 4),
            "lc_e2e_p50_ms": round(float(k["lc_e2e_p50_ms"]), 2),
            "lc_e2e_p90_ms": round(float(k["lc_e2e_p90_ms"]), 2),
            "lc_e2e_p99_ms": round(float(k["lc_e2e_p99_ms"]), 2),
            "feed_e2e_p99_ms": round(float(k["feed_e2e_p99_ms"]), 2),
            "feed_cache_hit_rate": round(float(k["feed_cache_hit_rate"]), 4),
            "timeout_degrade_rate": round(float(k["timeout_degrade_rate"]), 4),
            "kv_evictions": int(k["kv_evictions"]),
            "kv_offloads": int(k["kv_offloads"]),
            "nic_utilization_pct": round(float(k["nic_utilization_pct"]), 2),
            "gpu_host_dram_pct": round(float(k["gpu_host_dram_pct"]), 2),
            "cpu_node_cpu_oversub_ratio": round(float(k["cpu_node_cpu_oversub_ratio"]), 3),
            "pcie_contention_factor": round(float(k["pcie_contention_factor"]), 3),
            "hourly_cost_usd": round(float(k["hourly_cost_usd"]), 2),
            "cost_per_1k_lc_usd": round(float(k["cost_per_1k_lc_usd"]), 4),
            "goodput_per_dollar": round(float(k["goodput_per_dollar"]), 4),
            "meets_all_sla": bool(k["meets_all_sla"]),
            "is_physically_feasible": bool(k["is_physically_feasible"]),
            "schedulable": bool(k["schedulable"]),
            "dlrm_hbm_oom": bool(r4.get("dlrm_hbm_oom", False)),
            "top_bottleneck_dim": top_bn,
            "top_bottleneck_title": top_bn_title,
        }
    )
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Blueprint Builders for 16 -> 256 GPU Heterogeneous Agentic & 0-LLM Clusters
# ═════════════════════════════════════════════════════════════════════════════
def _build_agentic_v3_blueprint(total_gpus: int, fleet_kind: str) -> Dict[str, Any]:
    """Build a realistic 4D-packed Dual-Mode Agentic blueprint at 16/32/64/128/256 GPUs."""
    assert total_gpus % 16 == 0
    scale = total_gpus // 16  # 1, 2, 4, 8, 16
    n_llm = 12 * scale
    n_gr = 2 * scale
    n_dlrm = 2 * scale
    n_gpu_nodes = 4 * scale  # 4 GPUs/node -> 4, 8, 16, 32, 64 GPU nodes
    n_cpu_nodes = min(32, 2 * scale)

    if fleet_kind == "homo_v100s":
        gpu_groups = [
            {
                "group_id": "v100s_pool",
                "gpu_type": "V100S-32GB",
                "num_nodes": n_gpu_nodes,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 32.0,
                "cpu_cores_per_node": 48,
                "host_dram_gb_per_node": 512.0,
                "pcie_agg_bw_gbps": 48.0,
                "intra_node_interconnect": "pcie_gen3",
                "nic_gbps": 100.0,
            }
        ]
        llm_params: Dict[str, Any] = {
            "llm_model": "Qwen2.5-3B-Instruct",
            "num_replicas": n_llm,
            "gpu_type": "V100S-32GB",
            "kv_policy": "dram_offload",
            "dram_offload_gb": 64.0,
            "max_num_seqs": 32,
            "early_exit_turn_cap": 2,
        }
        gr_gpu = "V100S-32GB"
        dlrm_gpu = "V100S-32GB"
        default_gpu = "V100S-32GB"
    elif fleet_kind == "homo_rtx4090":
        gpu_groups = [
            {
                "group_id": "rtx4090_pool",
                "gpu_type": "RTX4090-24GB",
                "num_nodes": n_gpu_nodes,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 24.0,
                "cpu_cores_per_node": 64,
                "host_dram_gb_per_node": 512.0,
                "pcie_agg_bw_gbps": 64.0,
                "intra_node_interconnect": "pcie_gen4",
                "nic_gbps": 100.0,
            }
        ]
        llm_params = {
            "llm_model": "Qwen2.5-3B-Instruct",
            "num_replicas": n_llm,
            "gpu_type": "RTX4090-24GB",
            "kv_policy": "dram_offload",
            "dram_offload_gb": 64.0,
            "max_num_seqs": 32,
            "early_exit_turn_cap": 2,
        }
        gr_gpu = "RTX4090-24GB"
        dlrm_gpu = "RTX4090-24GB"
        default_gpu = "RTX4090-24GB"
    else:  # hetero_4090_v100s_a100: 50% RTX4090 + 25% V100S + 25% A100-80GB
        n_4090_nodes = 2 * scale
        n_v100_nodes = 1 * scale
        n_a100_nodes = 1 * scale
        gpu_groups = [
            {
                "group_id": "a100_pool",
                "gpu_type": "A100-80GB",
                "num_nodes": n_a100_nodes,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 80.0,
                "cpu_cores_per_node": 64,
                "host_dram_gb_per_node": 512.0,
                "pcie_agg_bw_gbps": 128.0,
                "intra_node_interconnect": "nvlink",
                "nic_gbps": 100.0,
            },
            {
                "group_id": "rtx4090_pool",
                "gpu_type": "RTX4090-24GB",
                "num_nodes": n_4090_nodes,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 24.0,
                "cpu_cores_per_node": 64,
                "host_dram_gb_per_node": 512.0,
                "pcie_agg_bw_gbps": 96.0,
                "intra_node_interconnect": "pcie_gen4",
                "nic_gbps": 100.0,
            },
            {
                "group_id": "v100s_pool",
                "gpu_type": "V100S-32GB",
                "num_nodes": n_v100_nodes,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 32.0,
                "cpu_cores_per_node": 48,
                "host_dram_gb_per_node": 768.0,
                "pcie_agg_bw_gbps": 48.0,
                "intra_node_interconnect": "pcie_gen3",
                "nic_gbps": 100.0,
            },
        ]
        # Workload-matched placement:
        #   LLM (12*s): 4*s A100 + 6*s 4090 + 2*s V100S = 12*s
        #   GR  (2*s):  2*s 4090
        #   DLRM(2*s):  2*s V100S (high Host DRAM + 16GB HBM cache)
        llm_params = {
            "llm_model": "Qwen2.5-3B-Instruct",
            "num_replicas": n_llm,
            "gpu_mix": {
                "A100-80GB": 4 * scale,
                "RTX4090-24GB": 6 * scale,
                "V100S-32GB": 2 * scale,
            },
            "kv_policy": "dram_offload",
            "dram_offload_gb": 64.0,
            "max_num_seqs": 32,
            "early_exit_turn_cap": 2,
        }
        gr_gpu = "RTX4090-24GB"
        dlrm_gpu = "V100S-32GB"
        default_gpu = "V100S-32GB"

    ann_rg = min(64, max(2, 2 * scale))
    dag_nodes = [
        {"id": "control_plane", "kind": "control_plane", "label": "Dual-Mode Gateway", "enabled": True, "node_group": "cpu_pool", "params": {}},
        {"id": "small_llm_pool", "kind": "small_llm_pool", "label": "Small-LLM Pool", "enabled": True, "node_group": "gpu_pool", "params": llm_params},
        {"id": "feed_cache", "kind": "feed_cache", "label": "Materialized Feed Cache", "enabled": True, "node_group": "cpu_pool", "params": {}},
        {
            "id": "gr_onerec",
            "kind": "gr_onerec",
            "label": "GR-OneRec",
            "enabled": True,
            "node_group": "gpu_pool",
            "params": {
                "num_replicas": n_gr,
                "gpu_type": gr_gpu,
                "beam_width": 8,
                "gr_arch": "onerec_enc_dec",
                "model_params_b": 0.5,
                "sid_depth": 4,
                "trie_mode": "cpp_trie",
                "max_batch_size": 4,
                "traffic_fraction": 0.50,
            },
        },
        {
            "id": "ann_search",
            "kind": "ann_search",
            "label": "Vector Index (FAISS-IVF)",
            "enabled": True,
            "node_group": "cpu_pool",
            "timeout_ms": 20.0,
            "on_timeout": "partial_degrade",
            "params": {
                "index_shards": 4,
                "replica_groups": ann_rg,
                "cpu_cores_per_shard": 4,
                "ram_gb_per_replica_group": 12.0,
                "catalog_million": 2.0,
            },
        },
        {
            "id": "feature_store",
            "kind": "feature_store",
            "label": "Feature Store",
            "enabled": True,
            "node_group": "cpu_pool",
            "params": {"cpu_cores": min(128, 12 * scale), "ram_gb": min(512.0, 32.0 * scale), "bytes_per_item": 1024, "k_candidates": 500},
        },
        {
            "id": "dlrm_ranker",
            "kind": "dlrm_ranker",
            "label": "Sparse Ranker (DLRM 192G Hybrid)",
            "enabled": True,
            "node_group": "gpu_pool",
            "params": {
                "dp_replicas": n_dlrm,
                "mp_shards": 1,
                "gpu_type": dlrm_gpu,
                "emb_table_gb": 192.0,
                "emb_dim": 64,
                "num_sparse_fields": 64,
                "mlp_size": "med",
                "interaction_arch": "dcn_v2",
                "k_candidates": 200,
                "emb_placement": "host_dram",
                "hbm_cache_gb": 16.0,
                "hbm_cache_hit_rate": 0.90,
                "max_batch_size": 32,
                "cpu_cores_per_replica": 4,
            },
        },
    ]
    dag_edges = [
        {"id": "e1", "source": "control_plane", "target": "small_llm_pool", "edge_kind": "lc_main"},
        {"id": "e2", "source": "control_plane", "target": "feed_cache", "edge_kind": "feed_hot"},
        {"id": "e3", "source": "small_llm_pool", "target": "gr_onerec", "edge_kind": "lc_main"},
        {"id": "e4", "source": "small_llm_pool", "target": "ann_search", "edge_kind": "lc_main"},
        {"id": "e5", "source": "feed_cache", "target": "ann_search", "edge_kind": "feed_fallback"},
        {"id": "e6", "source": "gr_onerec", "target": "feature_store", "edge_kind": "lc_main"},
        {"id": "e7", "source": "ann_search", "target": "feature_store", "edge_kind": "lc_main"},
        {"id": "e8", "source": "feature_store", "target": "dlrm_ranker", "edge_kind": "lc_main"},
    ]

    return {
        "name": f"Agentic-{total_gpus}GPU-{fleet_kind}",
        "cluster_mode": "dual_mode_shared",
        "llm_model": "Qwen2.5-3B-Instruct",
        "gpu_type": default_gpu,
        "num_llm_replicas": n_llm,
        "num_gr_replicas": n_gr,
        "num_dlrm_replicas": n_dlrm,
        "num_ann_replicas": ann_rg,
        "cpu_nodes": n_cpu_nodes,
        "gr_enabled": True,
        "routing_policy": "adaptive",
        "adaptive_gr_fraction": 0.50,
        "gr_beam_width": 8,
        "kv_policy": "dram_offload",
        "dram_offload_gb": 64.0,
        "max_num_seqs": 32,
        "early_exit_turn_cap": 2,
        "orchestrator_protocol": "grpc",
        "enable_staleness_expiry": True,
        "be_staleness_deadline_ms": 4000.0,
        "warm_cache_fraction": 0.80,
        "orch_cpu_cores": min(64, 8 * scale),
        "feed_cache_ram_gb": min(256.0, 16.0 * scale),
        "hardware": {
            "fleet_mode": "fixed_fleet",
            "num_gpu_nodes": n_gpu_nodes,
            "gpus_per_node": 4,
            "gpu_hbm_gb": 32.0 if default_gpu == "V100S-32GB" else 24.0,
            "gpu_node_cpu_cores": 64,
            "gpu_node_host_dram_gb": 512.0,
            "pcie_agg_bw_gbps": 64.0,
            "intra_node_interconnect": "pcie_gen4",
            "gpu_node_nic_gbps": 100.0,
            "gpu_node_groups": gpu_groups,
            "num_cpu_nodes": n_cpu_nodes,
            "cpu_node_cores": 64,
            "cpu_node_ram_gb": 256.0,
            "cpu_node_nic_gbps": 100.0,
        },
        "dag_nodes": dag_nodes,
        "dag_edges": dag_edges,
    }


def _build_zero_llm_64_or_128_blueprint(
    total_gpus: int,
    variant: str,
    num_cpu_nodes_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Build 64-GPU (16 GPU nodes + 8 CPU nodes) or 128-GPU (32+16) 0-LLM Multi-Table Pipeline.

    Variants (all strictly equal GPU budget: 64 GPUs or 128 GPUs!):
      - `dram_spill`   : V100S, CVR 192GB in Host DRAM (0 GB HBM cache)
      - `mp_sharded`   : V100S, CVR 192GB model-parallel sharded across S=8 GPUs in HBM (cross-node All-to-All!)
      - `hybrid_cache` : V100S, CVR 192GB in Host DRAM + 16 GB / 90% Hybrid HBM Hot-Cache
      - `hetero_opt`   : Hetero (4090 + V100S) + Hybrid HBM Cache + 15ms ANN Soft Timeout
    """
    assert total_gpus in (64, 128)
    s = total_gpus // 64  # 1 for 64 GPU, 2 for 128 GPU
    n_gpu_nodes = 16 * s  # 4 GPUs/node
    n_cpu_nodes = (8 * s) if num_cpu_nodes_override is None else num_cpu_nodes_override

    # GPU allocation summing strictly to 64*s GPUs:
    #   Coarse Funnel (GPU): 8*s
    #   CTR DLRM (48GB HBM, mp=2): dp=8*s, mp=2 -> 16*s GPUs
    #   CVR DLRM (192GB table): 24*s GPUs total!
    #       - For dram_spill / hybrid_cache / hetero_opt: dp=24*s, mp=1 -> 24*s GPUs
    #       - For mp_sharded: dp=3*s, mp=8 -> 24*s GPUs (fits 192/8 = 24GB <= 27.2GB usable HBM!)
    #   Wukong Fusion (16GB HBM): dp=8*s, mp=1 -> 8*s GPUs
    #   2nd-Stage Reranker (GPU): 8*s GPUs
    #   TOTAL = (8 + 16 + 24 + 8 + 8) * s = 64 * s GPUs!
    is_hetero = variant == "hetero_opt"
    if is_hetero:
        # 40*s RTX4090 (10*s nodes) for Coarse(8s)+CTR(16s)+Fusion(8s)+Reranker(8s)
        # 24*s V100S (6*s nodes) for CVR 192GB Hybrid HBM Cache(24s)
        gpu_groups = [
            {
                "group_id": "rtx4090_pool",
                "gpu_type": "RTX4090-24GB",
                "num_nodes": 10 * s,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 24.0,
                "cpu_cores_per_node": 64,
                "host_dram_gb_per_node": 512.0,
                "pcie_agg_bw_gbps": 64.0,
                "intra_node_interconnect": "pcie_gen4",
                "nic_gbps": 100.0,
            },
            {
                "group_id": "v100s_pool",
                "gpu_type": "V100S-32GB",
                "num_nodes": 6 * s,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 32.0,
                "cpu_cores_per_node": 48,
                "host_dram_gb_per_node": 1024.0,
                "pcie_agg_bw_gbps": 48.0,
                "intra_node_interconnect": "pcie_gen3",
                "nic_gbps": 100.0,
            },
        ]
        compute_gpu = "RTX4090-24GB"
        cvr_gpu = "V100S-32GB"
        ctr_mp = 4  # 48GB / 4 = 12GB fits RTX4090 24GB HBM cleanly! dp=4*s, mp=4 -> 16*s GPUs
        ctr_dp = 4 * s
    else:
        gpu_groups = [
            {
                "group_id": "v100s_pool",
                "gpu_type": "V100S-32GB",
                "num_nodes": n_gpu_nodes,
                "gpus_per_node": 4,
                "gpu_hbm_gb": 32.0,
                "cpu_cores_per_node": 48,
                "host_dram_gb_per_node": 1024.0,
                "pcie_agg_bw_gbps": 36.0,
                "intra_node_interconnect": "pcie_gen3",
                "nic_gbps": 100.0,
            }
        ]
        compute_gpu = "V100S-32GB"
        cvr_gpu = "V100S-32GB"
        ctr_mp = 2
        ctr_dp = 8 * s

    if variant == "dram_spill":
        cvr_params = {
            "dp_replicas": 24 * s, "mp_shards": 1, "gpu_type": cvr_gpu,
            "emb_table_gb": 192.0, "emb_dim": 128, "num_sparse_fields": 128,
            "mlp_size": "large", "interaction_arch": "din_attention", "k_candidates": 300,
            "emb_placement": "host_dram", "hbm_cache_gb": 0.0, "hbm_cache_hit_rate": 0.0,
            "max_batch_size": 32, "cpu_cores_per_replica": 4,
        }
        ann_timeout = None
    elif variant == "mp_sharded":
        cvr_params = {
            "dp_replicas": 3 * s, "mp_shards": 8, "gpu_type": cvr_gpu,
            "emb_table_gb": 192.0, "emb_dim": 128, "num_sparse_fields": 128,
            "mlp_size": "large", "interaction_arch": "din_attention", "k_candidates": 300,
            "emb_placement": "gpu_hbm", "hbm_cache_gb": 0.0, "hbm_cache_hit_rate": 0.0,
            "max_batch_size": 32, "cpu_cores_per_replica": 4,
        }
        ann_timeout = None
    elif variant == "hybrid_cache":
        cvr_params = {
            "dp_replicas": 24 * s, "mp_shards": 1, "gpu_type": cvr_gpu,
            "emb_table_gb": 192.0, "emb_dim": 128, "num_sparse_fields": 128,
            "mlp_size": "large", "interaction_arch": "din_attention", "k_candidates": 300,
            "emb_placement": "host_dram", "hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90,
            "max_batch_size": 32, "cpu_cores_per_replica": 4,
        }
        ann_timeout = None
    else:  # hetero_opt
        cvr_params = {
            "dp_replicas": 24 * s, "mp_shards": 1, "gpu_type": cvr_gpu,
            "emb_table_gb": 192.0, "emb_dim": 128, "num_sparse_fields": 128,
            "mlp_size": "large", "interaction_arch": "din_attention", "k_candidates": 300,
            "emb_placement": "host_dram", "hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90,
            "max_batch_size": 32, "cpu_cores_per_replica": 4,
        }
        ann_timeout = 15.0

    dag_nodes = [
        {"id": "control_plane", "kind": "control_plane", "label": "RecSys Gateway (0-LLM)", "enabled": True, "node_group": "cpu_pool", "params": {}},
        {
            "id": "ann_vector", "kind": "ann_search", "label": "Vector Index (8-Shard 4M)", "enabled": True, "node_group": "cpu_pool",
            "timeout_ms": ann_timeout, "on_timeout": "partial_degrade",
            "params": {"index_shards": 8, "replica_groups": 6 * s, "cpu_cores_per_shard": 4, "ram_gb_per_replica_group": 16.0, "catalog_million": 4.0},
        },
        {
            "id": "ann_item_cf", "kind": "ann_search", "label": "Item-CF Index (4-Shard 2M)", "enabled": True, "node_group": "cpu_pool",
            "timeout_ms": ann_timeout, "on_timeout": "partial_degrade",
            "params": {"index_shards": 4, "replica_groups": 6 * s, "cpu_cores_per_shard": 4, "ram_gb_per_replica_group": 12.0, "catalog_million": 2.0},
        },
        {
            "id": "hot_rule_recall", "kind": "custom_stage", "label": "Hot & Rule Recall", "enabled": True, "node_group": "cpu_pool",
            "params": {"label": "Hot & Rule Recall", "p50_ms": 1.8, "p99_ms": 4.5, "cpu_cores": 12 * s, "ram_gb": 16.0},
        },
        {
            "id": "feature_store", "kind": "feature_store", "label": "Feature Store (KV)", "enabled": True, "node_group": "cpu_pool",
            "params": {"cpu_cores": 48 * s, "ram_gb": 128.0 * s, "bytes_per_item": 1024, "k_candidates": 1000},
        },
        {
            "id": "coarse_ranker", "kind": "coarse_ranker", "label": "GPU Coarse Funnel", "enabled": True, "node_group": "gpu_pool",
            "params": {"device": "gpu", "gpu_replicas": 8 * s, "gpu_type": compute_gpu, "cpu_cores": 16, "ram_gb": 32.0, "k_in": 1000, "k_out": 300, "emb_dim": 64},
        },
        {
            "id": "dlrm_ctr", "kind": "dlrm_ranker", "label": "CTR Sparse Ranker (48G HBM)", "enabled": True, "node_group": "gpu_pool",
            "params": {
                "dp_replicas": ctr_dp, "mp_shards": ctr_mp, "gpu_type": compute_gpu,
                "emb_table_gb": 48.0, "emb_dim": 64, "num_sparse_fields": 64,
                "mlp_size": "med", "interaction_arch": "dcn_v2", "k_candidates": 300,
                "emb_placement": "gpu_hbm", "max_batch_size": 32, "cpu_cores_per_replica": 4,
            },
        },
        {
            "id": "dlrm_cvr", "kind": "dlrm_ranker", "label": f"CVR Sparse Ranker (192G {variant})", "enabled": True, "node_group": "gpu_pool",
            "params": cvr_params,
        },
        {
            "id": "dlrm_fusion", "kind": "dlrm_ranker", "label": "Wukong Multi-Task Fusion", "enabled": True, "node_group": "gpu_pool",
            "params": {
                "dp_replicas": 8 * s, "mp_shards": 1, "gpu_type": compute_gpu,
                "emb_table_gb": 16.0, "emb_dim": 64, "num_sparse_fields": 26,
                "mlp_size": "med", "interaction_arch": "wukong", "k_candidates": 100,
                "emb_placement": "gpu_hbm", "max_batch_size": 32, "cpu_cores_per_replica": 4,
            },
        },
        {
            "id": "second_stage_reranker", "kind": "second_stage_reranker", "label": "2nd-Stage Reranker", "enabled": True, "node_group": "gpu_pool",
            "params": {"device": "gpu", "gpu_replicas": 8 * s, "gpu_type": compute_gpu, "cpu_cores": 16, "ram_gb": 16.0, "k_in": 50, "mlp_size": "large"},
        },
        {
            "id": "biz_guardrail", "kind": "custom_stage", "label": "Ad Mix & Diversity Guardrail", "enabled": True, "node_group": "cpu_pool",
            "params": {"label": "Ad Mix & Diversity Guardrail", "p50_ms": 2.5, "p99_ms": 6.0, "cpu_cores": 16 * s, "ram_gb": 16.0},
        },
    ]
    dag_edges = [
        {"id": "e-cp-ann1", "source": "control_plane", "target": "ann_vector", "edge_kind": "lc_main"},
        {"id": "e-cp-ann2", "source": "control_plane", "target": "ann_item_cf", "edge_kind": "lc_main"},
        {"id": "e-cp-hot", "source": "control_plane", "target": "hot_rule_recall", "edge_kind": "lc_main"},
        {"id": "e-ann1-fs", "source": "ann_vector", "target": "feature_store", "edge_kind": "lc_main"},
        {"id": "e-ann2-fs", "source": "ann_item_cf", "target": "feature_store", "edge_kind": "lc_main"},
        {"id": "e-hot-fs", "source": "hot_rule_recall", "target": "feature_store", "edge_kind": "lc_main"},
        {"id": "e-fs-cr", "source": "feature_store", "target": "coarse_ranker", "edge_kind": "lc_main"},
        {"id": "e-cr-ctr", "source": "coarse_ranker", "target": "dlrm_ctr", "edge_kind": "lc_main"},
        {"id": "e-cr-cvr", "source": "coarse_ranker", "target": "dlrm_cvr", "edge_kind": "lc_main"},
        {"id": "e-ctr-fus", "source": "dlrm_ctr", "target": "dlrm_fusion", "edge_kind": "lc_main"},
        {"id": "e-cvr-fus", "source": "dlrm_cvr", "target": "dlrm_fusion", "edge_kind": "lc_main"},
        {"id": "e-fus-rr", "source": "dlrm_fusion", "target": "second_stage_reranker", "edge_kind": "lc_main"},
        {"id": "e-rr-biz", "source": "second_stage_reranker", "target": "biz_guardrail", "edge_kind": "lc_main"},
    ]

    return {
        "name": f"ZeroLLM-{total_gpus}GPU-{variant}",
        "cluster_mode": "dual_mode_shared",
        "llm_model": "Qwen2.5-3B-Instruct",
        "gpu_type": "V100S-32GB",
        "num_llm_replicas": 0,
        "num_gr_replicas": 0,
        "num_dlrm_replicas": 48 * s,
        "num_ann_replicas": 6 * s,
        "cpu_nodes": n_cpu_nodes,
        "gr_enabled": False,
        "routing_policy": "ann_only",
        "orchestrator_protocol": "grpc",
        "orch_cpu_cores": 16 * s,
        "hardware": {
            "fleet_mode": "fixed_fleet",
            "num_gpu_nodes": n_gpu_nodes,
            "gpus_per_node": 4,
            "gpu_hbm_gb": 32.0,
            "gpu_node_cpu_cores": 48,
            "gpu_node_host_dram_gb": 1024.0,
            "pcie_agg_bw_gbps": 36.0,
            "intra_node_interconnect": "pcie_gen3",
            "gpu_node_nic_gbps": 100.0,
            "gpu_node_groups": gpu_groups,
            "num_cpu_nodes": n_cpu_nodes,
            "cpu_node_cores": 64,
            "cpu_node_ram_gb": 256.0,
            "cpu_node_nic_gbps": 100.0,
        },
        "dag_nodes": dag_nodes,
        "dag_edges": dag_edges,
    }


def _execute_pool(fn: Any, tasks: List[Dict[str, Any]], workers: int, tag: str) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    n_workers = min(max(1, workers), max(1, len(tasks)))
    if n_workers == 1:
        _init_worker()
        for idx, t in enumerate(tasks, 1):
            r = fn(t)
            results.append(r)
            print(f"  [{tag} {idx}/{len(tasks)}] {r.get('label', r.get('variant', ''))} wall={r.get('sim_wall_s')}s", flush=True)
        return results

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        fut_map = {ex.submit(fn, t): t for t in tasks}
        done_n = 0
        for fut in as_completed(fut_map):
            r = fut.result()
            results.append(r)
            done_n += 1
            if done_n % 5 == 0 or done_n == len(tasks):
                print(
                    f"  [{tag} {done_n}/{len(tasks)}] elapsed={time.perf_counter()-t0:.1f}s | "
                    f"last={r.get('label', r.get('variant', ''))} ({r.get('total_gpus')}G) wall={r.get('sim_wall_s')}s",
                    flush=True,
                )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--output-dir", type=str, default="data/results_scaleout")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # ── EXP S1: 16 -> 256 GPU Agentic Scale-Out (Schedulers + Hetero Fleets) ──
    print("\n================ [Exp S1] 16 -> 256 GPU Production Scale-Out ================", flush=True)
    scales_s1 = [16, 64] if args.dry_run else [16, 32, 64, 128, 256]
    dur_storm = 25.0 if args.dry_run else 55.0
    warm_storm = 5.0 if args.dry_run else 10.0
    storm_burst = (
        [{"start_second": 10.0, "end_second": 18.0, "lc_multiplier": 3.0, "feed_multiplier": 3.5}]
        if args.dry_run
        else [{"start_second": 20.0, "end_second": 36.0, "lc_multiplier": 3.0, "feed_multiplier": 3.5}]
    )

    s1a_tasks: List[Dict[str, Any]] = []
    modes = [
        ("static_split", "Static-Split"),
        ("naive_colocate", "Naive-Colocate"),
        ("sota_prio", "SOTA-Prio"),
        ("dual_mode_shared", "DualMode-Coord"),
    ]
    for ng in scales_s1:
        sc = ng // 16
        for mode_key, mlabel in modes:
            is_coord = mode_key == "dual_mode_shared"
            s1a_tasks.append(
                {
                    "candidate_kwargs": {
                        "candidate_id": f"s1a_{ng}g_{mode_key}",
                        "cluster_mode": mode_key,
                        "llm_model": "Qwen2.5-3B-Instruct",
                        "gpu_type": "V100S-32GB",
                        "num_llm_replicas": 12 * sc,
                        "num_gr_replicas": 2 * sc,
                        "num_dlrm_replicas": 2 * sc,
                        "num_ann_replicas": 2 * sc,
                        "cpu_nodes": min(32, 2 * sc),
                        "gr_enabled": True,
                        "routing_policy": "adaptive",
                        "adaptive_gr_fraction": 0.50,
                        "gr_beam_width": 16,
                        "kv_policy": "dram_offload" if is_coord else "lru_recompute",
                        "max_num_seqs": 32,
                        "adaptive_early_exit_queue_threshold": 10 if is_coord else None,
                        "be_staleness_deadline_ms": 4000.0,
                        "enable_staleness_expiry": True,
                        "warm_cache_fraction": 0.55,
                        "dlrm_max_batch_size": 32,
                    },
                    "lc_qps": 14.0 * sc,
                    "feed_qps": 150.0 * sc,
                    "duration_seconds": dur_storm,
                    "warmup_seconds": warm_storm,
                    "active_user_pool": min(40000, 4000 * sc),
                    "bursts": storm_burst,
                    "seed": 3100 + ng,
                    "meta": {
                        "sub_exp": "S1a_flash_sale_schedulers",
                        "label": f"{ng}G-{mlabel}",
                        "arch_label": mlabel,
                        "cluster_mode": mode_key,
                        "fleet_kind": "homo_v100s",
                        "num_gpu_nodes": 4 * sc,
                        "num_cpu_nodes": min(32, 2 * sc),
                        "total_nodes": 4 * sc + min(32, 2 * sc),
                    },
                }
            )
    s1a_rows = _execute_pool(_run_direct_des_task, s1a_tasks, args.workers, "S1a")
    s1a_df = pd.DataFrame(s1a_rows).sort_values(["total_gpus", "arch_label"])
    s1a_df.to_csv(out_dir / "exp_s1a_flash_sale_scaleout_16_to_256.csv", index=False)

    # S1b: Full v3.2 4D Heterogeneous Fleet Cost-Performance Scale-Out (16 -> 256 GPUs)
    s1b_tasks: List[Dict[str, Any]] = []
    dur_v3 = 15.0 if args.dry_run else 30.0
    warm_v3 = 3.0 if args.dry_run else 6.0
    for ng in scales_s1:
        sc = ng // 16
        for fkind, flabel in (
            ("homo_v100s", "Homo V100S-32GB"),
            ("homo_rtx4090", "Homo RTX4090-24GB"),
            ("hetero_4090_v100s_a100", "Hetero (4090+V100S+A100)"),
        ):
            bp = _build_agentic_v3_blueprint(ng, fkind)
            # Load calibrated to ~high utilization of V100S baseline (26 LC + 200 Feed per 16 GPUs)
            wl = {
                "lc_qps": 26.0 * sc,
                "feed_qps": 180.0 * sc,
                "burst_multiplier": 2.2,
                "sla_lc_e2e_p99_ms": 6000.0,
                "sla_lc_ttft_p99_ms": 500.0,
                "sla_feed_e2e_p99_ms": 100.0,
                "duration_seconds": dur_v3,
                "warmup_seconds": warm_v3,
                "active_user_pool": min(40000, 4000 * sc),
                "seed": 3200 + ng,
            }
            s1b_tasks.append(
                {
                    "blueprint": bp,
                    "workload": wl,
                    "meta": {
                        "sub_exp": "S1b_hetero_fleet_scaleout",
                        "label": f"{ng}G-{fkind}",
                        "fleet_kind": fkind,
                        "fleet_label": flabel,
                    },
                }
            )
    s1b_rows = _execute_pool(_run_v3_blueprint_task, s1b_tasks, args.workers, "S1b")
    s1b_df = pd.DataFrame(s1b_rows).sort_values(["total_gpus", "fleet_kind"])
    s1b_df.to_csv(out_dir / "exp_s1b_hetero_fleet_scaleout_16_to_256.csv", index=False)

    # ── EXP S2: 64-GPU & 128-GPU 0-LLM Multi-Table 4D & Hybrid HBM Cache ──────
    print("\n================ [Exp S2] 64 & 128 GPU 0-LLM Multi-Table 4D Scaling ================", flush=True)
    s2_tasks: List[Dict[str, Any]] = []
    qps_64 = [400.0, 1200.0] if args.dry_run else [200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1600.0, 2000.0]
    qps_128 = [1600.0] if args.dry_run else [1200.0, 1800.0, 2400.0, 3200.0]
    dur_s2 = 10.0 if args.dry_run else 16.0
    warm_s2 = 2.0 if args.dry_run else 3.0

    variants = [
        ("dram_spill", "V100S Host-DRAM Spill"),
        ("mp_sharded", "V100S MP-Sharded HBM (S=8)"),
        ("hybrid_cache", "V100S Hybrid HBM Cache (16G/90%)"),
        ("hetero_opt", "Hetero 4090+V100S + Hybrid + SoftTO"),
    ]
    for ng, q_list in ((64, qps_64), (128, qps_128)):
        for vkey, vlabel in variants:
            bp = _build_zero_llm_64_or_128_blueprint(ng, vkey)
            for q in q_list:
                wl = {
                    "lc_qps": q,
                    "feed_qps": 0.0,
                    "burst_multiplier": 1.0,
                    "sla_lc_e2e_p99_ms": 50.0,
                    "sla_lc_ttft_p99_ms": 50.0,
                    "sla_feed_e2e_p99_ms": 50.0,
                    "duration_seconds": dur_s2,
                    "warmup_seconds": warm_s2,
                    "active_user_pool": 10000,
                    "seed": 4100 + int(q) + ng,
                }
                s2_tasks.append(
                    {
                        "blueprint": bp,
                        "workload": wl,
                        "meta": {
                            "sub_exp": f"S2_zero_llm_{ng}gpu",
                            "label": f"{ng}G-{vkey}-q{int(q)}",
                            "variant": vkey,
                            "variant_label": vlabel,
                        },
                    }
                )
    s2_rows = _execute_pool(_run_v3_blueprint_task, s2_tasks, args.workers, "S2")
    s2_df = pd.DataFrame(s2_rows).sort_values(["total_gpus", "variant", "offered_lc_qps"])
    s2_df.to_csv(out_dir / "exp_s2_zero_llm_4d_hybrid_cache_scale.csv", index=False)

    # S2b: 64-GPU 0-CPU-Node Co-location -> Closed-Loop Right-Size BOM Diff
    print("\n--- [Exp S2b] 64-GPU 0-CPU-Node Starved Co-location -> Right-Size BOM Diff ---", flush=True)
    from rec_sim.api.server import _run_sim_from_dicts
    from rec_sim.core.capacity_planner import run_right_size

    bp_starved = _build_zero_llm_64_or_128_blueprint(64, "dram_spill", num_cpu_nodes_override=0)
    wl_rs = {
        "lc_qps": 1200.0,
        "feed_qps": 0.0,
        "burst_multiplier": 1.0,
        "sla_lc_e2e_p99_ms": 50.0,
        "sla_lc_ttft_p99_ms": 50.0,
        "sla_feed_e2e_p99_ms": 50.0,
        "duration_seconds": 12.0,
        "warmup_seconds": 2.0,
        "active_user_pool": 10000,
        "seed": 4200,
    }
    rs_res = run_right_size(
        blueprint_dict=bp_starved,
        workload_dict=wl_rs,
        run_sim_fn=_run_sim_from_dicts,
        target_lc_qps=1200.0,
        target_feed_qps=0.0,
        sla_lc_e2e_p99_ms=50.0,
        sla_lc_ttft_p99_ms=50.0,
        sla_feed_e2e_p99_ms=50.0,
        max_gpu_nodes=32,
        max_cpu_nodes=32,
        max_steps=8,
    )
    rs_summary = {
        "converged": rs_res.get("converged"),
        "steps_taken": len(rs_res.get("step_log", [])),
        "elapsed_ms": rs_res.get("elapsed_ms"),
        "before_metrics": rs_res.get("before_metrics", {}),
        "after_metrics": rs_res.get("after_metrics", {}),
        "node_diffs": rs_res.get("node_diffs", []),
        "component_diffs": rs_res.get("component_diffs", []),
        "step_log": rs_res.get("step_log", []),
    }
    (out_dir / "exp_s2_rightsize_64gpu.json").write_text(json.dumps(rs_summary, indent=2), encoding="utf-8")
    bm, am = rs_summary["before_metrics"], rs_summary["after_metrics"]
    print(
        f"  [Right-Size 64G] converged={rs_summary['converged']} steps={rs_summary['steps_taken']} | "
        f"Before p99={bm.get('p99_ms')}ms GP={bm.get('goodput_qps')} sched={bm.get('schedulable')} -> "
        f"After p99={am.get('p99_ms')}ms GP={am.get('goodput_qps')} sched={am.get('schedulable')}",
        flush=True,
    )

    # ── EXP S3: 64-GPU (16-Host) Qwen2.5-7B 9.69 GiB KV HBM Cliff ────────────
    print("\n================ [Exp S3] 64-GPU (48x 7B) KV HBM Cliff Showdown ================", flush=True)
    # 12x the legacy 4x7B experiment -> 48x Qwen2.5-7B + 8x GR + 8x DLRM = 64 GPUs (16 GPU hosts + 8 CPU hosts)!
    qps_s3 = [48.0, 126.0, 150.0] if args.dry_run else [48.0, 72.0, 90.0, 108.0, 126.0, 150.0]
    dur_s3 = 25.0 if args.dry_run else 50.0
    warm_s3 = 5.0 if args.dry_run else 10.0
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
                        "candidate_id": f"s3_64g_7b_{pkey}_q{int(q)}",
                        "cluster_mode": "dual_mode_shared",
                        "llm_model": "Qwen2.5-7B-Instruct",
                        "gpu_type": "V100S-32GB",
                        "num_llm_replicas": 48,
                        "num_gr_replicas": 8,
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
                    "feed_qps": 120.0,
                    "duration_seconds": dur_s3,
                    "warmup_seconds": warm_s3,
                    "active_user_pool": 12000,
                    "seed": 5100 + int(q),
                    "meta": {
                        "sub_exp": "S3_64gpu_7b_kv_cliff",
                        "label": f"64G-7B-{pkey}-q{int(q)}",
                        "policy": pkey,
                        "policy_label": plabel,
                        "num_gpu_nodes": 16,
                        "num_cpu_nodes": 8,
                        "total_nodes": 24,
                    },
                }
            )
    s3_rows = _execute_pool(_run_direct_des_task, s3_tasks, args.workers, "S3")
    s3_df = pd.DataFrame(s3_rows).sort_values(["policy", "offered_lc_qps"])
    s3_df.to_csv(out_dir / "exp_s3_kv_cliff_64gpu_7b.csv", index=False)

    manifest = {
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "workers": args.workers,
        "dry_run": args.dry_run,
        "counts": {
            "s1a_rows": len(s1a_df),
            "s1b_rows": len(s1b_df),
            "s2_rows": len(s2_df),
            "s3_rows": len(s3_df),
        },
    }
    (out_dir / "scaleout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Total wall time = {manifest['total_wall_seconds']}s | Manifest -> {out_dir / 'scaleout_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
