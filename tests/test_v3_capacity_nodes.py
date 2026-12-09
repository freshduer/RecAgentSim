"""
RecAgentSim v3.1 Physical-Node-First 4D Packing, Find Max Capacity & Right-Size Tests.

Verifies:
1. Fixed Fleet strict capacity enforcement (GPU deficit, single-replica gpus_per_node violation,
   cross-node sharding S > gpus_per_node, never silently spawning extra machines).
2. num_cpu_nodes=0 colocation of pure-CPU components (ANN, Feature Store, Control Plane, Feed Cache)
   onto GPU nodes' idle CPU cores & Host DRAM, constrained by that GPU node's real CPU/DRAM ceiling.
3. GPU components (Small-LLM, DLRM, GR-SID) 4D host quotas (cpu_cores_per_replica,
   host_dram_gb_per_replica) impacting resident GPU node watermarks & OOM triggers.
4. POST /api/capacity_probe finding max sustainable QPS, load-latency curve, and Top-3 bottlenecks
   on both 0-LLM Pure RecSys and Agentic DAGs (plus unschedulable fixed fleet).
5. POST /api/right_size calculating accurate Resource BOM Diff & converging on both
   custom 0-LLM multi-DLRM DAGs and Agentic DAGs.
"""

from __future__ import annotations

import copy

from fastapi.testclient import TestClient

from rec_sim.api.server import app
from rec_sim.core.v2_resources import (
    ANNV2Spec,
    ClusterHardwareConfig,
    DLRMV2Spec,
    FeatureStoreSpec,
    GRInstanceSpec,
    SmallLLMInstanceSpec,
)
from rec_sim.core.v3_placement import audit_4d_resources_v3

client = TestClient(app)


def _get_preset(preset_id: str) -> dict:
    r = client.get("/api/presets")
    assert r.status_code == 200
    for p in r.json()["presets"]:
        if p["id"] == preset_id:
            return p
    raise AssertionError(f"Preset {preset_id} not found")


def test_fixed_fleet_strict_gpu_limit_and_single_replica_guard():
    """fixed_fleet must NEVER silently add nodes and must reject single-replica > gpus_per_node."""
    # Case 1: 1 GPU node x 4 GPUs = 4 provisioned, but 6 GPUs requested -> unschedulable with deficit=2
    hw = ClusterHardwareConfig(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=1,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=48,
        gpu_node_host_dram_gb=512.0,
        num_cpu_nodes=1,
    )
    rep = audit_4d_resources_v3(
        hw=hw,
        llm_instances={"llm_a": SmallLLMInstanceSpec(instance_id="llm_a", num_replicas=4)},
        gr_instances={},
        dlrm_instances={"dlrm_a": DLRMV2Spec(instance_id="dlrm_a", dp_replicas=2, mp_shards=1)},
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        feed_cache_enabled=False,
    )
    assert rep.cluster_footprint["num_gpu_nodes"] == 1  # Strictly did NOT auto-spawn a 2nd node!
    assert rep.schedulable is False
    assert rep.is_physically_feasible is False
    gpu_sfs = [s for s in rep.resource_shortfalls if s["type"] == "gpu_deficit"]
    assert len(gpu_sfs) == 1
    assert gpu_sfs[0]["deficit"] == 2
    assert gpu_sfs[0]["extra_gpu_nodes_needed"] == 1

    # Case 2: Single unsharded replica requests 6 GPUs > gpus_per_node=4 -> rejected!
    hw2 = ClusterHardwareConfig(fleet_mode="fixed_fleet", num_gpu_nodes=2, gpus_per_node=4, num_cpu_nodes=1)
    rep_gpr = audit_4d_resources_v3(
        hw=hw2,
        llm_instances={"llm_big": SmallLLMInstanceSpec(instance_id="llm_big", num_replicas=1, gpus_per_replica=6)},
        gr_instances={},
        dlrm_instances={},
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        feed_cache_enabled=False,
    )
    assert rep_gpr.schedulable is False
    assert any(s["type"] == "single_replica_gpu_limit" for s in rep_gpr.resource_shortfalls)

    # Case 3: Cross-node sharded DLRM (S=8 > gpus_per_node=4) on 2 GPU nodes -> schedulable & flagged cross-node
    rep_cn = audit_4d_resources_v3(
        hw=hw2,
        llm_instances={},
        gr_instances={},
        dlrm_instances={"dlrm_wide": DLRMV2Spec(instance_id="dlrm_wide", dp_replicas=1, mp_shards=8, emb_table_gb=128.0)},
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        feed_cache_enabled=False,
    )
    assert rep_cn.schedulable is True
    assert "dlrm_wide" in rep_cn.cross_node_sharded_instances
    assert len(rep_cn.instance_node_map["dlrm_wide"]) == 2


def test_zero_cpu_nodes_colocation_on_gpu_hosts_and_host_dram_limit():
    """With num_cpu_nodes=0, ANN/FeatureStore/ControlPlane/FeedCache colocate onto GPU hosts' idle CPU & DRAM."""
    hw_ok = ClusterHardwareConfig(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=2,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=64,
        gpu_node_host_dram_gb=256.0,
        num_cpu_nodes=0,
    )
    ann = {"ann_vec": ANNV2Spec(instance_id="ann_vec", index_shards=2, replica_groups=2, cpu_cores_per_shard=4, ram_gb_per_replica_group=16.0)}
    fs = {"fs": FeatureStoreSpec(instance_id="fs", enabled=True, cpu_cores=12, ram_gb=48.0)}
    dlrm = {"dlrm_ctr": DLRMV2Spec(instance_id="dlrm_ctr", dp_replicas=2, mp_shards=2, emb_table_gb=32.0, cpu_cores_per_replica=4)}

    rep_ok = audit_4d_resources_v3(
        hw=hw_ok,
        llm_instances={},
        gr_instances={},
        dlrm_instances=dlrm,
        ann_instances=ann,
        fs_instances=fs,
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        orch_cpu_cores=8,
        feed_cache_enabled=True,
        feed_cache_ram_gb=16.0,
    )
    assert rep_ok.cluster_footprint["num_cpu_nodes"] == 0
    assert rep_ok.schedulable is True
    assert all(nid.startswith("gpu_node_") for nid in rep_ok.instance_node_map["ann_vec"])
    assert all(nid.startswith("gpu_node_") for nid in rep_ok.instance_node_map["fs"])
    assert all(nid.startswith("gpu_node_") for nid in rep_ok.instance_node_map["control_plane"])
    assert all(nid.startswith("gpu_node_") for nid in rep_ok.instance_node_map["feed_cache"])
    assert rep_ok.gpu_node_cpu_allocated >= 8 + 16 + 12 + 8

    # Now shrink GPU host DRAM so colocated services exceed physical host RAM -> local OOM!
    hw_tight = ClusterHardwareConfig(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=1,
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=64,
        gpu_node_host_dram_gb=64.0,  # 16 OS + 32 ANN + 48 FS = 96 GB > 64 GB -> OOM!
        num_cpu_nodes=0,
    )
    rep_oom = audit_4d_resources_v3(
        hw=hw_tight,
        llm_instances={},
        gr_instances={},
        dlrm_instances=dlrm,
        ann_instances=ann,
        fs_instances=fs,
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        orch_cpu_cores=8,
        feed_cache_enabled=False,
    )
    assert rep_oom.gpu_host_dram_oom is True
    assert rep_oom.schedulable is False


def test_gpu_components_4d_cpu_and_host_dram_quotas():
    """Editing cpu_cores_per_replica & host_dram_gb_per_replica on LLM/GR/DLRM must impact resident GPU host."""
    hw = ClusterHardwareConfig(
        fleet_mode="fixed_fleet",
        num_gpu_nodes=1,
        gpus_per_node=4,
        gpu_node_cpu_cores=32,
        gpu_node_host_dram_gb=128.0,
        num_cpu_nodes=1,
    )
    rep_low = audit_4d_resources_v3(
        hw=hw,
        llm_instances={"llm": SmallLLMInstanceSpec(instance_id="llm", num_replicas=2, kv_policy="lru_recompute", cpu_cores_per_replica=2, host_dram_gb_per_replica=4.0)},
        gr_instances={"gr": GRInstanceSpec(instance_id="gr", num_replicas=1, cpu_cores_per_replica=4, host_dram_gb_per_replica=4.0)},
        dlrm_instances={"dlrm": DLRMV2Spec(instance_id="dlrm", dp_replicas=1, mp_shards=1, cpu_cores_per_replica=4, host_dram_gb_per_replica=4.0)},
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        feed_cache_enabled=False,
    )
    g0_low = next(p for p in rep_low.physical_nodes if p.node_id == "gpu_node_0")
    assert g0_low.cpu_cores_used == 12   # 2*2 + 1*4 + 1*4
    assert g0_low.dram_used_gb == 32.0   # 16 OS + 8 + 4 + 4
    assert rep_low.schedulable is True

    # Crank up host CPU & Host DRAM per replica -> triggers CPU oversub & Host DRAM OOM on gpu_node_0!
    rep_high = audit_4d_resources_v3(
        hw=hw,
        llm_instances={"llm": SmallLLMInstanceSpec(instance_id="llm", num_replicas=2, kv_policy="lru_recompute", cpu_cores_per_replica=12, host_dram_gb_per_replica=40.0)},
        gr_instances={"gr": GRInstanceSpec(instance_id="gr", num_replicas=1, cpu_cores_per_replica=12, host_dram_gb_per_replica=32.0)},
        dlrm_instances={"dlrm": DLRMV2Spec(instance_id="dlrm", dp_replicas=1, mp_shards=1, cpu_cores_per_replica=8, host_dram_gb_per_replica=24.0)},
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        feed_cache_enabled=False,
    )
    g0_high = next(p for p in rep_high.physical_nodes if p.node_id == "gpu_node_0")
    assert g0_high.cpu_cores_used == 44  # > 32 cores
    assert g0_high.cpu_oversub_ratio > 1.0
    assert g0_high.dram_oom is True      # 16 + 80 + 32 + 24 = 152 > 128 GB
    assert rep_high.schedulable is False


def test_capacity_probe_pure_recsys_and_unschedulable_fleet():
    """POST /api/capacity_probe must find max QPS, load curve, and Top-3 bottlenecks cleanly."""
    p7 = _get_preset("preset_t2_medium_multitask_funnel")
    bp = copy.deepcopy(p7["blueprint"])
    wl = copy.deepcopy(p7["workload"])
    wl["sla_lc_e2e_p99_ms"] = 25.0
    wl["sla_feed_e2e_p99_ms"] = 25.0

    r = client.post("/api/capacity_probe", json={"blueprint": bp, "workload": wl, "probe_duration_s": 7.0})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["is_pure_recsys"] is True
    assert data["schedulable"] is True
    assert data["max_sustainable_qps"] > 50.0
    assert len(data["load_curve"]) >= 3
    qps_list = [pt["offered_qps"] for pt in data["load_curve"]]
    assert qps_list == sorted(qps_list)
    assert len(data["bottleneck_ranking"]) >= 1
    bn1 = data["bottleneck_ranking"][0]
    assert bn1["rank"] == 1
    assert bn1["component_id"]
    assert bn1["physical_node_id"]
    assert bn1["dimension"]

    # Unschedulable fixed fleet (shrink GPU nodes to 1 for a 12-GPU DAG) -> immediate 0 QPS + GPU deficit #1 bottleneck
    bp_small = copy.deepcopy(bp)
    bp_small["hardware"]["fleet_mode"] = "fixed_fleet"
    bp_small["hardware"]["num_gpu_nodes"] = 1
    r_bad = client.post("/api/capacity_probe", json={"blueprint": bp_small, "workload": wl, "probe_duration_s": 6.0})
    assert r_bad.status_code == 200, r_bad.text
    d_bad = r_bad.json()
    assert d_bad["schedulable"] is False
    assert d_bad["max_sustainable_qps"] == 0.0
    assert d_bad["bottleneck_ranking"][0]["dimension"] == "Fleet GPU Capacity"


def test_right_size_custom_0llm_multi_dlrm_and_agentic_dag():
    """POST /api/right_size must converge and return Resource BOM Diff on both 0-LLM & Agentic DAGs."""
    # Case 1: Custom 0-LLM Multi-DLRM DAG starting under-provisioned (only 1 GPU node for 12 GPUs!)
    p7 = _get_preset("preset_t2_medium_multitask_funnel")
    bp_under = copy.deepcopy(p7["blueprint"])
    bp_under["hardware"]["fleet_mode"] = "fixed_fleet"
    bp_under["hardware"]["num_gpu_nodes"] = 1  # Shortfall! Needs at least 3 GPU nodes for 12 GPUs

    r1 = client.post(
        "/api/right_size",
        json={
            "blueprint": bp_under,
            "workload": p7["workload"],
            "target_lc_qps": 200.0,
            "target_feed_qps": 0.0,
            "sla_lc_e2e_p99_ms": 40.0,
            "sla_feed_e2e_p99_ms": 40.0,
            "max_gpu_nodes": 8,
            "max_cpu_nodes": 8,
        },
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["is_pure_recsys"] is True
    assert d1["before_metrics"]["schedulable"] is False
    assert d1["converged"] is True
    assert d1["after_metrics"]["meets_sla"] is True
    assert d1["after_metrics"]["schedulable"] is True
    gpu_nd = next(x for x in d1["node_diffs"] if "GPU Nodes" in x["resource"])
    assert gpu_nd["before"] == 1
    assert gpu_nd["after"] >= 3
    assert gpu_nd["delta"] >= 2

    # Case 2: Under-provisioned Agentic DAG (only 2 LLM replicas on 5 homogeneous GPU nodes) targeting 16 LC QPS @ 4000ms SLA
    p1 = _get_preset("preset_t5_future_agentic_fullstack")
    bp_ag = copy.deepcopy(p1["blueprint"])
    bp_ag["num_llm_replicas"] = 2
    bp_ag["hardware"]["fleet_mode"] = "fixed_fleet"
    bp_ag["hardware"]["gpu_node_groups"] = []
    bp_ag["hardware"]["num_gpu_nodes"] = 5
    bp_ag["hardware"]["gpu_node_host_dram_gb"] = 768.0
    for n in bp_ag["dag_nodes"]:
        p = dict(n.get("params") or {})
        p.pop("gpu_mix", None)
        if "gpu_type" in p:
            p["gpu_type"] = "V100S-32GB"
        if n["id"] == "small_llm_pool":
            p["num_replicas"] = 2
        n["params"] = p

    r2 = client.post(
        "/api/right_size",
        json={
            "blueprint": bp_ag,
            "workload": p1["workload"],
            "target_lc_qps": 16.0,
            "target_feed_qps": 100.0,
            "sla_lc_e2e_p99_ms": 4000.0,
            "sla_lc_ttft_p99_ms": 500.0,
            "sla_feed_e2e_p99_ms": 100.0,
            "max_gpu_nodes": 8,
            "max_cpu_nodes": 4,
            "max_steps": 8,
        },
    )
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["is_pure_recsys"] is False
    assert d2["before_metrics"]["meets_sla"] is False
    assert d2["converged"] is True
    assert d2["after_metrics"]["meets_sla"] is True
    assert len(d2["step_log"]) >= 1
    assert any(cd["component_id"] == "small_llm_pool" and cd["gpu_delta"] > 0 for cd in d2["component_diffs"])


def test_node_inline_root_cause_issues_and_quick_fixes_all_5_faults():
    """Verify structured node_telemetry[id].issues accurately diagnose 5 canonical faults with Quick-Fixes."""
    p1 = _get_preset("preset_t5_future_agentic_fullstack")
    p7 = _get_preset("preset_t2_medium_multitask_funnel")

    def _sim(bp, wl):
        r = client.post("/api/simulate", json={"blueprint": bp, "workload": wl})
        assert r.status_code == 200, r.text
        return r.json()

    def _assert_has_issue(tel_item, dim):
        issues = tel_item.get("issues", [])
        matches = [i for i in issues if i["dimension"] == dim]
        assert matches, f"Expected dimension '{dim}' in issues={issues}"
        iss = matches[0]
        assert iss["short_tag"]
        assert iss["reason"]
        assert iss["fix_suggestion"]
        assert len(iss["quick_fixes"]) >= 1
        assert "patch" in iss["quick_fixes"][0]
        return iss

    # 1. DLRM exceeds GPU HBM -> gpu_hbm issue with HBM Cache & mp_shards quick-fixes
    bp_hbm = copy.deepcopy(p7["blueprint"])
    for n in bp_hbm["dag_nodes"]:
        if n["id"] == "dlrm_ctr":
            n["params"] = {**n["params"], "mp_shards": 1, "emb_table_gb": 128.0, "emb_placement": "gpu_hbm"}
    res_hbm = _sim(bp_hbm, dict(p7["workload"], duration_seconds=8.0, warmup_seconds=1.5))
    iss_hbm = _assert_has_issue(res_hbm["node_telemetry"]["dlrm_ctr"], "gpu_hbm")
    assert res_hbm["node_telemetry"]["dlrm_ctr"]["status"] == "critical"
    assert any("hbm_cache_gb" in qf["patch"]["fields"] for qf in iss_hbm["quick_fixes"])

    # 2. ANN with tiny CPU cores (2c/shard under load) -> cpu_cores issue with CPU core bump quick-fix
    bp_cpu = copy.deepcopy(p7["blueprint"])
    for n in bp_cpu["dag_nodes"]:
        if n["id"] == "ann_vector":
            n["params"] = {**n["params"], "index_shards": 1, "replica_groups": 1, "cpu_cores_per_shard": 2}
    res_cpu = _sim(bp_cpu, dict(p7["workload"], lc_qps=200.0, duration_seconds=8.0, warmup_seconds=1.5))
    iss_cpu = _assert_has_issue(res_cpu["node_telemetry"]["ann_vector"], "cpu_cores")
    assert any("cpu_cores_per_shard" in qf["patch"]["fields"] for qf in iss_cpu["quick_fixes"])

    # 3. CPU node RAM too small -> host_dram issue on CPU/FS nodes
    bp_dram = copy.deepcopy(p7["blueprint"])
    bp_dram["hardware"]["num_cpu_nodes"] = 1
    bp_dram["hardware"]["cpu_node_ram_gb"] = 64.0
    res_dram = _sim(bp_dram, dict(p7["workload"], duration_seconds=8.0, warmup_seconds=1.5))
    dram_issues = [
        iss
        for nid, t in res_dram["node_telemetry"].items()
        for iss in t.get("issues", [])
        if iss["dimension"] == "host_dram"
    ]
    assert len(dram_issues) >= 1
    assert all(i["short_tag"] and i["reason"] and i["fix_suggestion"] and i["quick_fixes"] for i in dram_issues)

    # 4. Fixed fleet cannot fit GPUs -> unschedulable issue with +N GPU Node quick-fix
    bp_unsched = copy.deepcopy(p7["blueprint"])
    bp_unsched["hardware"]["fleet_mode"] = "fixed_fleet"
    bp_unsched["hardware"]["num_gpu_nodes"] = 1
    res_unsched = _sim(bp_unsched, dict(p7["workload"], duration_seconds=6.0, warmup_seconds=1.0))
    iss_unsched = _assert_has_issue(res_unsched["node_telemetry"]["control_plane"], "unschedulable")
    assert res_unsched["node_telemetry"]["control_plane"]["status"] == "critical"
    assert any("num_gpu_nodes" in qf["patch"]["fields"] for qf in iss_unsched["quick_fixes"])

    # 5. Control plane using http_json at high QPS -> protocol_cliff issue with 1-click switch to gRPC
    bp_http = copy.deepcopy(p1["blueprint"])
    bp_http["orchestrator_protocol"] = "http_json"
    res_http = _sim(bp_http, dict(p1["workload"], lc_qps=16.0, feed_qps=420.0, duration_seconds=8.0, warmup_seconds=1.5))
    iss_http = _assert_has_issue(res_http["node_telemetry"]["control_plane"], "protocol_cliff")
    assert any(qf["patch"]["fields"].get("orchestrator_protocol") == "grpc" for qf in iss_http["quick_fixes"])

