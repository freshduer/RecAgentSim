"""
RecAgentSim v3.0 Architecture Verification Suite (Pure Software / CPU, Zero Mock Data).

Covers all 5 v3.0 pillars:
1. Accuracy Decoupling: Pure Performance Mode default + optional user QualityProfileConfig plugin.
2. Typed Multi-Instance DAG + 0-LLM Pure RecSys Mode (dual parallel heterogeneous DLRM CTR+CVR).
3. Per-Node Physical Placement (local single-node Host DRAM OOM vs cluster-sufficient RAM + same/cross-node comm).
4. DLRM Industrial Hybrid HBM Hot Cache acceleration.
5. Soft Timeout slow-node / slow-shard truncation (p99 reduction + timeout_degrade_rate).
6. Dynamic LLM HBM Linkage + Real CSV/JSONL Traffic Trace Replay + /api/sample_trace.
7. v3.0 4D Native Auto-Planner in both pure_recsys and agentic modes with OOM filtering.
"""

from __future__ import annotations

import copy
import pytest
from fastapi.testclient import TestClient

from rec_sim.api.server import app
from rec_sim.core.v2_resources import (
    ClusterHardwareConfig,
    DLRMV2Spec,
    DAGNodeSpec,
    DAGEdgeSpec,
    QualityProfileConfig,
    V2HardwareModels,
    validate_and_compile_dag,
)
from rec_sim.core.v3_placement import audit_4d_resources_v3
from rec_sim.core.vidur_adapter import SmallLLMPredictor
from rec_sim.core.workload_generator import (
    generate_sample_production_trace_jsonl,
    parse_custom_trace_content,
)


def _get_preset(client: TestClient, preset_id: str) -> dict:
    resp = client.get("/api/presets")
    assert resp.status_code == 200
    presets = resp.json()["presets"]
    for p in presets:
        if p["id"] == preset_id:
            return p
    raise AssertionError(f"Preset {preset_id} not found")


def test_v3_pure_recsys_0llm_multi_dlrm_end_to_end():
    """Preset #2: 0-LLM Pure RecSys with 3-way Recall + Feature Store + GPU Coarse + CTR/CVR + Fusion + Reranker."""
    client = TestClient(app)
    p2 = _get_preset(client, "preset_t2_medium_multitask_funnel")
    bp = p2["blueprint"]
    wl = dict(p2["workload"])
    wl["duration_seconds"] = 12.0
    wl["warmup_seconds"] = 2.0

    resp = client.post("/api/simulate", json={"blueprint": bp, "workload": wl})
    assert resp.status_code == 200, resp.text
    data = resp.json()

    kpis = data["kpis"]
    assert kpis["is_pure_recsys"] is True
    assert kpis["quality_enabled"] is False
    assert kpis["quality_score"] is None
    assert kpis["lc_completed"] > 200
    assert kpis["lc_e2e_p99_ms"] > 0.0
    assert kpis["lc_e2e_p99_ms"] < 200.0
    assert kpis["lc_e2e_p90_ms"] >= kpis["lc_e2e_p50_ms"]
    assert kpis["hourly_cost_usd"] > 0.0
    assert kpis["is_physically_feasible"] is True

    # Both heterogeneous parallel DLRM instances and both ANN instances must be present in telemetry
    tel = data["node_telemetry"]
    assert "small_llm_pool" not in tel
    assert "dlrm_ctr" in tel
    assert "dlrm_cvr" in tel
    assert "dlrm_fusion" in tel
    assert "ann_vector" in tel
    assert "ann_item_cf" in tel
    assert tel["dlrm_ctr"]["gpus"] == 4   # R=2 * S=2
    assert tel["dlrm_cvr"]["gpus"] == 2   # R=2 * S=1
    assert data["resources_4d"]["cluster_footprint"]["total_gpus"] == 12  # 2 coarse + 4 ctr + 2 cvr + 2 fusion + 2 rerank
    assert len(data["resources_4d"]["physical_nodes"]) >= 5


def test_v3_per_node_local_oom_vs_cluster_sufficient_and_locality():
    """Single-node local Host DRAM OOM must be caught even when cluster-wide DRAM is sufficient."""
    hw = ClusterHardwareConfig(
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=48,
        gpu_node_host_dram_gb=128.0,  # 2 GPU nodes = 256 GB cluster-wide
        num_cpu_nodes=1,
        cpu_node_cores=64,
        cpu_node_ram_gb=256.0,
    )
    # Two host_dram DLRM instances, 80 GB each -> 160 GB total < 256 GB cluster DRAM,
    # BUT pinning both to gpu_node_0 exceeds its 128 GB local Host DRAM!
    dlrm_pinned_same = {
        "dlrm_a": DLRMV2Spec(
            instance_id="dlrm_a", dp_replicas=1, mp_shards=2, emb_table_gb=80.0,
            emb_placement="host_dram", physical_node_id="gpu_node_0",
        ),
        "dlrm_b": DLRMV2Spec(
            instance_id="dlrm_b", dp_replicas=1, mp_shards=2, emb_table_gb=80.0,
            emb_placement="host_dram", physical_node_id="gpu_node_0",
        ),
    }
    dag_nodes = [
        DAGNodeSpec(id="control_plane", kind="control_plane", label="CP", node_group="cpu_pool"),
        DAGNodeSpec(id="dlrm_a", kind="dlrm_ranker", label="A", node_group="gpu_pool", physical_node_id="gpu_node_0"),
        DAGNodeSpec(id="dlrm_b", kind="dlrm_ranker", label="B", node_group="gpu_pool", physical_node_id="gpu_node_0"),
    ]
    dag_edges = [
        DAGEdgeSpec(id="e1", source="control_plane", target="dlrm_a"),
        DAGEdgeSpec(id="e2", source="control_plane", target="dlrm_b"),
    ]
    dag = validate_and_compile_dag(dag_nodes, dag_edges)
    assert dag.valid and dag.is_pure_recsys

    # Case 1: Both pinned to gpu_node_0 + a 1-GPU reranker on gpu_node_1 -> 2 GPU nodes (256 GB total), local OOM on gpu_node_0
    from rec_sim.core.v2_resources import SecondStageRerankerSpec

    rr_node1 = {
        "reranker": SecondStageRerankerSpec(
            instance_id="reranker", enabled=True, device="gpu", gpu_replicas=1,
            ram_gb=8.0, node_group="gpu_pool", physical_node_id="gpu_node_1",
        )
    }
    rep_oom = audit_4d_resources_v3(
        hw=hw,
        llm_instances={},
        gr_instances={},
        dlrm_instances=dlrm_pinned_same,
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances=rr_node1,
        custom_stages={},
        feed_cache_enabled=False,
    )
    assert rep_oom.gpu_host_dram_used_gb < rep_oom.gpu_host_dram_capacity_gb  # Cluster-wide RAM is sufficient (168 < 256 GB)
    assert rep_oom.local_node_oom is True
    assert rep_oom.gpu_host_dram_oom is True
    assert rep_oom.is_physically_feasible is False

    # Case 2: Pin dlrm_a to gpu_node_0 and dlrm_b to gpu_node_1 -> 80 GB & 88 GB per node <= 128 GB -> FEASIBLE!
    dlrm_spread = {
        "dlrm_a": DLRMV2Spec(
            instance_id="dlrm_a", dp_replicas=1, mp_shards=2, emb_table_gb=80.0,
            emb_placement="host_dram", physical_node_id="gpu_node_0",
        ),
        "dlrm_b": DLRMV2Spec(
            instance_id="dlrm_b", dp_replicas=1, mp_shards=2, emb_table_gb=80.0,
            emb_placement="host_dram", physical_node_id="gpu_node_1",
        ),
    }
    rep_ok = audit_4d_resources_v3(
        hw=hw,
        llm_instances={},
        gr_instances={},
        dlrm_instances=dlrm_spread,
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances=rr_node1,
        custom_stages={},
        feed_cache_enabled=False,
    )
    assert rep_ok.local_node_oom is False
    assert rep_ok.gpu_host_dram_oom is False
    assert rep_ok.is_physically_feasible is True
    assert rep_ok.instance_node_map["dlrm_a"] == ["gpu_node_0"]
    assert rep_ok.instance_node_map["dlrm_b"] == ["gpu_node_1"]


def test_v3_dlrm_hybrid_hbm_hot_cache_speedup():
    """DLRM Hybrid HBM hot-ID cache (TorchRec style) must substantially cut host_dram & remote_ps lookup latency."""
    models = V2HardwareModels()
    hw = ClusterHardwareConfig(gpu_hbm_gb=32.0, gpu_node_nic_gbps=20.0)

    spec_uncached = DLRMV2Spec(
        dp_replicas=1, mp_shards=1, emb_table_gb=256.0, emb_dim=128,
        num_sparse_fields=128, mlp_size="med", k_candidates=500,
        emb_placement="host_dram", hbm_cache_gb=0.0, hbm_cache_hit_rate=0.0,
    )
    spec_cached = DLRMV2Spec(
        dp_replicas=1, mp_shards=1, emb_table_gb=256.0, emb_dim=128,
        num_sparse_fields=128, mlp_size="med", k_candidates=500,
        emb_placement="host_dram", hbm_cache_gb=16.0, hbm_cache_hit_rate=0.90,
    )

    c_uncached = models.predict_dlrm_v2_components_ms(spec_uncached, effective_placement="host_dram", batch_requests=16, nic_gbps=hw.gpu_node_nic_gbps)
    c_cached = models.predict_dlrm_v2_components_ms(spec_cached, effective_placement="host_dram", batch_requests=16, nic_gbps=hw.gpu_node_nic_gbps)

    t_uncached = sum(c_uncached.values())
    t_cached = sum(c_cached.values())
    assert t_cached < t_uncached * 0.35, f"Expected >2.8x speedup from 90% HBM cache: {t_cached:.2f} vs {t_uncached:.2f}"
    assert c_cached["h2d_transfer_ms"] < c_uncached["h2d_transfer_ms"] * 0.25

    # Also verify remote_ps NIC savings with HBM cache
    spec_ps_uncached = DLRMV2Spec(
        dp_replicas=1, mp_shards=2, emb_table_gb=256.0, emb_dim=64,
        num_sparse_fields=64, mlp_size="med", k_candidates=200,
        emb_placement="remote_ps", hbm_cache_gb=0.0, hbm_cache_hit_rate=0.0,
    )
    spec_ps_cached = DLRMV2Spec(
        dp_replicas=1, mp_shards=2, emb_table_gb=256.0, emb_dim=64,
        num_sparse_fields=64, mlp_size="med", k_candidates=200,
        emb_placement="remote_ps", hbm_cache_gb=16.0, hbm_cache_hit_rate=0.90,
    )
    ps_u = models.predict_dlrm_v2_components_ms(spec_ps_uncached, effective_placement="remote_ps", batch_requests=4, nic_gbps=hw.gpu_node_nic_gbps)
    ps_c = models.predict_dlrm_v2_components_ms(spec_ps_cached, effective_placement="remote_ps", batch_requests=4, nic_gbps=hw.gpu_node_nic_gbps)
    assert ps_c["nic_transfer_ms"] < ps_u["nic_transfer_ms"] * 0.20


def test_v3_soft_timeout_truncation_reduces_p99():
    """Soft timeout on a slow stage must truncate long tail latency and report timeout_degrade_rate."""
    client = TestClient(app)
    p7 = _get_preset(client, "preset_t2_medium_multitask_funnel")

    def _run_with_slow_stage(timeout_ms, on_timeout="partial_degrade"):
        bp = dict(p7["blueprint"])
        bp["custom_stages"] = [
            {
                "stage_id": "slow_rules",
                "label": "Slow External Scoring",
                "p50_ms": 25.0,
                "p99_ms": 95.0,
                "cpu_cores": 8,
                "ram_gb": 4.0,
                "payload_kb": 16.0,
                "node_group": "cpu_pool",
            }
        ]
        bp["dag_nodes"] = [
            {"id": "control_plane", "kind": "control_plane", "label": "Gateway", "enabled": True, "node_group": "cpu_pool", "x": 0, "y": 0},
            {
                "id": "slow_rules",
                "kind": "custom_stage",
                "label": "Slow External Scoring",
                "enabled": True,
                "node_group": "cpu_pool",
                "x": 250,
                "y": 0,
                "timeout_ms": timeout_ms,
                "on_timeout": on_timeout,
                "params": {"p50_ms": 25.0, "p99_ms": 95.0, "cpu_cores": 8, "ram_gb": 4.0, "payload_kb": 16.0},
            },
            {
                "id": "dlrm_ctr",
                "kind": "dlrm_ranker",
                "label": "DLRM CTR",
                "enabled": True,
                "node_group": "gpu_pool",
                "x": 500,
                "y": 0,
                "params": {"dp_replicas": 2, "mp_shards": 1, "emb_table_gb": 16.0, "emb_placement": "gpu_hbm"},
            },
        ]
        bp["dag_edges"] = [
            {"id": "e1", "source": "control_plane", "target": "slow_rules", "edge_kind": "lc_main"},
            {"id": "e2", "source": "slow_rules", "target": "dlrm_ctr", "edge_kind": "lc_main"},
        ]
        wl = {
            "lc_qps": 40.0,
            "feed_qps": 0.0,
            "sla_lc_e2e_p99_ms": 60.0,
            "sla_lc_ttft_p99_ms": 20.0,
            "sla_feed_e2e_p99_ms": 50.0,
            "duration_seconds": 12.0,
            "warmup_seconds": 2.0,
            "seed": 42,
        }
        r = client.post("/api/simulate", json={"blueprint": bp, "workload": wl})
        assert r.status_code == 200, r.text
        return r.json()

    no_to = _run_with_slow_stage(None)
    soft_to = _run_with_slow_stage(15.0, "partial_degrade")
    fail_to = _run_with_slow_stage(15.0, "fail")

    assert no_to["kpis"]["timeout_degrade_rate"] == 0.0
    assert soft_to["kpis"]["timeout_degrade_rate"] > 0.30
    assert soft_to["kpis"]["timeout_saved_mean_ms"] > 5.0
    assert soft_to["kpis"]["lc_e2e_p99_ms"] < no_to["kpis"]["lc_e2e_p99_ms"] * 0.65
    assert fail_to["kpis"]["timeout_fail_rate"] > 0.30


def test_v3_llm_dynamic_hbm_linkage():
    """SmallLLMPredictor KV HBM capacity must scale dynamically with hardware.gpu_hbm_gb."""
    pred_7b = SmallLLMPredictor("Qwen2.5-7B-Instruct")
    kv_32 = pred_7b.usable_kv_mb_for_hbm(32.0)
    kv_80 = pred_7b.usable_kv_mb_for_hbm(80.0)
    assert kv_80 > kv_32 * 4.0

    # Verify via full API simulation
    client = TestClient(app)
    p0 = _get_preset(client, "preset_t5_future_agentic_fullstack")
    bp32 = copy.deepcopy(p0["blueprint"])
    bp32["llm_model"] = "Qwen2.5-7B-Instruct"
    bp32["hardware"] = {**bp32["hardware"], "gpu_hbm_gb": 32.0, "gpu_node_groups": []}
    for n in bp32["dag_nodes"]:
        if n["kind"] == "small_llm_pool":
            n["params"] = {**{k: v for k, v in n["params"].items() if k != "gpu_mix"}, "llm_model": "Qwen2.5-7B-Instruct"}
        elif n.get("params") and "gpu_mix" in n["params"]:
            n["params"] = {k: v for k, v in n["params"].items() if k != "gpu_mix"}
    bp80 = copy.deepcopy(bp32)
    bp80["hardware"] = {**bp32["hardware"], "gpu_hbm_gb": 80.0}

    wl = dict(p0["workload"], duration_seconds=10.0, warmup_seconds=2.0, lc_qps=4.0, feed_qps=10.0)
    r32 = client.post("/api/simulate", json={"blueprint": bp32, "workload": wl}).json()
    r80 = client.post("/api/simulate", json={"blueprint": bp80, "workload": wl}).json()
    assert r80["kpis"]["kv_hbm_capacity_mb"] > r32["kpis"]["kv_hbm_capacity_mb"] * 4.0


def test_v3_real_trace_replay_csv_jsonl_and_sample_endpoint():
    """CSV and JSONL real production traffic traces must replay cleanly via engine and API."""
    csv_trace = (
        "timestamp_s,req_type,k_candidates\n"
        "0.05,recsys,100\n"
        "0.12,recsys,200\n"
        "0.25,recsys,500\n"
        "0.40,recsys,100\n"
    )
    events_csv, meta_csv = parse_custom_trace_content(csv_trace, fmt="csv")
    assert meta_csv["format"] == "csv"
    assert len(events_csv) == 4
    assert events_csv[2].k_candidates_override == 500

    jsonl_sample = generate_sample_production_trace_jsonl(mode="pure_recsys", duration_seconds=10.0)
    events_j, meta_j = parse_custom_trace_content(jsonl_sample, fmt="jsonl")
    assert meta_j["format"] == "jsonl"
    assert len(events_j) > 100

    # End-to-end via API + /api/sample_trace
    client = TestClient(app)
    sr = client.get("/api/sample_trace?mode=pure_recsys")
    assert sr.status_code == 200
    sample_payload = sr.json()
    assert sample_payload["meta"]["total_requests"] > 100

    p7 = _get_preset(client, "preset_t2_medium_multitask_funnel")
    wl = dict(
        p7["workload"],
        duration_seconds=12.0,
        warmup_seconds=2.0,
        custom_trace_content=sample_payload["content"],
        custom_trace_format="jsonl",
        custom_trace_name=sample_payload["name"],
    )
    sim = client.post("/api/simulate", json={"blueprint": p7["blueprint"], "workload": wl})
    assert sim.status_code == 200, sim.text
    sim_data = sim.json()
    assert sim_data["kpis"]["trace_meta"] is not None
    assert sim_data["kpis"]["trace_meta"]["total_requests"] == sample_payload["meta"]["total_requests"]
    assert sim_data["kpis"]["lc_completed"] > 50


def test_v3_optional_quality_profile_plugin_vs_pure_perf():
    """Default Pure Perf mode disables quality; attaching custom QualityProfileConfig computes weighted score."""
    client = TestClient(app)
    p7 = _get_preset(client, "preset_t2_medium_multitask_funnel")
    wl = dict(p7["workload"], duration_seconds=10.0, warmup_seconds=2.0)

    # 1) Default Pure Performance Mode
    r_perf = client.post("/api/simulate", json={"blueprint": p7["blueprint"], "workload": wl}).json()
    assert r_perf["kpis"]["quality_enabled"] is False
    assert r_perf["kpis"]["quality_score"] is None

    # 2) Attach user-supplied QualityProfileConfig
    bp_q = dict(p7["blueprint"])
    bp_q["quality_profile"] = {
        "enabled": True,
        "mode": "custom",
        "metric_name": "Offline-AUC",
        "branch_scores": {"default": 0.780},
        "node_bonuses": {"reranker_gpu": 0.025},
        "timeout_degrade_penalty": 0.04,
    }
    r_q = client.post("/api/simulate", json={"blueprint": bp_q, "workload": wl}).json()
    assert r_q["kpis"]["quality_enabled"] is True
    assert r_q["kpis"]["quality_mode"] == "custom"
    assert r_q["kpis"]["quality_metric_name"] == "Offline-AUC"
    assert r_q["kpis"]["quality_score"] is not None
    assert 0.75 <= r_q["kpis"]["quality_score"] <= 0.81


def test_v3_4d_native_auto_planner_pure_recsys_and_agentic():
    """4D Native Auto-Planner must support both pure_recsys (0-LLM) and agentic modes and filter OOM plans."""
    client = TestClient(app)

    # 1) Pure RecSys mode with 128 GB embedding table (forces S>=4 HBM or Hybrid Cache; S=1 HBM is OOM-filtered)
    req_pure = {
        "mode": "pure_recsys",
        "total_gpu_budget": 12,
        "max_cpu_nodes": 4,
        "target_lc_qps": 100.0,
        "target_feed_qps": 0.0,
        "emb_table_gb": 128.0,
        "gpu_hbm_gb": 32.0,
        "gpu_node_host_dram_gb": 512.0,
        "gpus_per_node": 4,
        "sla_lc_e2e_p99_ms": 120.0,
        "optimize_for": "goodput_per_dollar",
        "allow_hybrid_cache": True,
        "duration_seconds": 10.0,
    }
    r_pure = client.post("/api/auto_plan", json=req_pure)
    assert r_pure.status_code == 200, r_pure.text
    d_pure = r_pure.json()
    assert d_pure["mode"] == "pure_recsys"
    assert d_pure["evaluated_candidates"] >= 4
    assert d_pure["feasible_candidates"] >= 1
    assert d_pure["recommended"] is not None
    assert d_pure["recommended"]["is_pure_recsys"] is True
    assert d_pure["recommended"]["is_physically_feasible"] is True
    assert d_pure["recommended"]["blueprint"]["num_llm_replicas"] == 0
    assert d_pure["recommended"]["hourly_cost_usd"] > 0.0

    # 2) Agentic mode with min_cost objective
    req_agent = {
        "mode": "agentic",
        "total_gpu_budget": 16,
        "max_cpu_nodes": 4,
        "target_lc_qps": 12.0,
        "target_feed_qps": 80.0,
        "llm_model": "Qwen2.5-3B-Instruct",
        "emb_table_gb": 64.0,
        "gpu_hbm_gb": 32.0,
        "sla_lc_e2e_p99_ms": 6000.0,
        "optimize_for": "min_cost",
        "allow_early_exit": True,
        "allow_hybrid_cache": True,
        "duration_seconds": 10.0,
    }
    r_agent = client.post("/api/auto_plan", json=req_agent)
    assert r_agent.status_code == 200, r_agent.text
    d_agent = r_agent.json()
    assert d_agent["mode"] == "agentic"
    assert d_agent["recommended"] is not None
    assert d_agent["recommended"]["is_physically_feasible"] is True
    assert d_agent["recommended"]["blueprint"]["num_llm_replicas"] >= 2
