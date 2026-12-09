"""Stage 2 v2.0 Tests: 4D Heterogeneous Resources, Sharding vs Replication,
Cross-Hardware All-to-All Scaling, ANN Scatter-Gather Tail, and Free-Form DAG API.
"""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np

from rec_sim.api.server import app
from rec_sim.core.v2_resources import (
    ANNV2Spec,
    ClusterHardwareConfig,
    CoarseRankerSpec,
    CustomStageSpec,
    DAGEdgeSpec,
    DAGNodeSpec,
    DLRMV2Spec,
    FeatureStoreSpec,
    SecondStageRerankerSpec,
    V2HardwareModels,
    audit_4d_resources,
    validate_and_compile_dag,
)

client = TestClient(app)


def test_v2_alltoall_cross_hardware_scaling() -> None:
    models = V2HardwareModels("data/profiles")
    # 16 MB per rank across S=4 shards: NVLink < PCIe Gen4 < PCIe Gen3 < Cross-Node 20 Gbps NIC
    t_nv = models.predict_alltoall_ms(4, 16.0, "nvlink", gpus_per_node=8, nic_gbps=20.0)
    t_g4 = models.predict_alltoall_ms(4, 16.0, "pcie_gen4", gpus_per_node=8, nic_gbps=20.0)
    t_g3 = models.predict_alltoall_ms(4, 16.0, "pcie_gen3", gpus_per_node=8, nic_gbps=8, nic_gbps_unused=None) if False else models.predict_alltoall_ms(4, 16.0, "pcie_gen3", gpus_per_node=8, nic_gbps=20.0)
    t_xnode = models.predict_alltoall_ms(8, 16.0, "pcie_gen3", gpus_per_node=4, nic_gbps=20.0)

    assert t_nv > 0.0
    assert t_nv < t_g4 < t_g3 < t_xnode
    # S=1 must have strictly zero All-to-All communication
    assert models.predict_alltoall_ms(1, 16.0, "pcie_gen3", gpus_per_node=4, nic_gbps=20.0) == 0.0


def test_v2_dlrm_hbm_vs_host_dram_vs_remote_ps() -> None:
    models = V2HardwareModels("data/profiles")
    spec = DLRMV2Spec(
        dp_replicas=1,
        mp_shards=1,
        emb_table_gb=128.0,
        emb_dim=128,
        num_sparse_fields=128,
        mlp_size="med",
        k_candidates=500,
    )
    hbm = models.predict_dlrm_v2_components_ms(spec, batch_requests=16, effective_placement="gpu_hbm")
    dram = models.predict_dlrm_v2_components_ms(spec, batch_requests=16, effective_placement="host_dram")
    ps = models.predict_dlrm_v2_components_ms(spec, batch_requests=16, effective_placement="remote_ps", nic_gbps=20.0)

    tot_hbm = sum(hbm.values())
    tot_dram = sum(dram.values())
    tot_ps = sum(ps.values())
    # Real Stage 1 measured ~19x slowdown from GPU HBM to Host DRAM on heavy config
    assert tot_dram > tot_hbm * 8.0
    assert dram["h2d_transfer_ms"] > 5.0
    # Remote PS physically adds inter-node NIC latency on top of lookup + H2D + MLP
    assert ps["nic_transfer_ms"] > 1.0
    assert tot_ps > tot_dram


def test_v2_cpu_16core_memory_bw_knee() -> None:
    models = V2HardwareModels("data/profiles")
    f2 = models.cpu_core_speed_factor(2)
    f8 = models.cpu_core_speed_factor(8)
    f16 = models.cpu_core_speed_factor(16)
    f32 = models.cpu_core_speed_factor(32)
    assert f2 < f8 < f16
    assert abs(f16 - 1.0) < 0.05
    # Above 16 cores, real 1M FAISS memory bandwidth saturates (~flat vs 16 cores)
    assert f32 <= f16 * 1.15


def test_v2_ann_scatter_gather_tail_amplification() -> None:
    models = V2HardwareModels("data/profiles")
    rng = np.random.default_rng(123)
    s1_samples = [models.sample_ann_scatter_gather_ms(1, 32, 8, 1.0, rng) for _ in range(120)]
    s8_samples = [models.sample_ann_scatter_gather_ms(8, 32, 8, 1.0, rng) for _ in range(120)]
    s1_tails = [x[1] for x in s1_samples]
    s8_tails = [x[1] for x in s8_samples]
    s1_tot = [sum(x) for x in s1_samples]
    s8_tot = [sum(x) for x in s8_samples]
    assert float(np.mean(s1_tails)) == 0.0
    assert float(np.mean(s8_tails)) > 1.5
    assert float(np.percentile(s8_tot, 99)) > float(np.percentile(s1_tot, 99)) * 1.5


def test_v2_4d_resource_oom_kv_degradation_and_pcie_contention() -> None:
    hw = ClusterHardwareConfig(
        gpus_per_node=4,
        gpu_hbm_gb=32.0,
        gpu_node_cpu_cores=24,
        gpu_node_host_dram_gb=128.0,
        pcie_agg_bw_gbps=20.0,
        intra_node_interconnect="pcie_gen3",
        num_cpu_nodes=1,
        cpu_node_cores=32,
        cpu_node_ram_gb=128.0,
    )
    # 200GB Emb on S=1 -> triggers GPU HBM OOM -> spills to Host DRAM -> exceeds 128GB/node GPU DRAM!
    dlrm = DLRMV2Spec(dp_replicas=2, mp_shards=1, emb_table_gb=200.0, emb_placement="gpu_hbm")
    ann = ANNV2Spec(index_shards=8, replica_groups=1, cpu_cores_per_shard=4, ram_gb_per_replica_group=80.0)
    fs = FeatureStoreSpec(enabled=True, cpu_cores=16, ram_gb=64.0)
    rep = audit_4d_resources(
        hw=hw,
        num_llm_replicas=4,
        llm_dram_offload_gb_per_replica=32.0,
        llm_kv_policy="dram_offload",
        gr_enabled=True,
        num_gr_replicas=2,
        dlrm=dlrm,
        ann=ann,
        fs=fs,
        coarse=CoarseRankerSpec(enabled=False),
        reranker=SecondStageRerankerSpec(enabled=False),
        custom_stages=[],
        orch_cpu_cores=8,
        feed_cache_ram_gb=32.0,
    )
    assert rep.dlrm_hbm_oom is True
    assert rep.dlrm_effective_placement == "host_dram"
    assert rep.gpu_host_dram_oom is True
    assert rep.kv_offload_degraded_to_recompute is True
    assert rep.effective_kv_offload_gb_per_replica == 0.0
    assert rep.cpu_host_dram_oom is True
    assert rep.feed_cache_ram_truncated is True
    assert rep.cpu_node_cpu_oversub_ratio > 1.0
    assert rep.pcie_contention_factor > 1.0
    assert len(rep.hardware_alerts) >= 4


def test_v2_dag_validation_cycles_and_be_refresh_allowed() -> None:
    nodes = [
        DAGNodeSpec(id="control_plane", kind="control_plane"),
        DAGNodeSpec(id="small_llm_pool", kind="small_llm_pool"),
        DAGNodeSpec(id="feed_cache", kind="feed_cache"),
        DAGNodeSpec(id="ann_search", kind="ann_search"),
        DAGNodeSpec(id="dlrm_ranker", kind="dlrm_ranker"),
    ]
    # Valid DAG with legal `be_refresh` back-edge
    good_edges = [
        DAGEdgeSpec(id="e1", source="control_plane", target="small_llm_pool", edge_kind="lc_main"),
        DAGEdgeSpec(id="e2", source="control_plane", target="feed_cache", edge_kind="feed_hot"),
        DAGEdgeSpec(id="e3", source="feed_cache", target="small_llm_pool", edge_kind="be_refresh"),
        DAGEdgeSpec(id="e4", source="small_llm_pool", target="ann_search", edge_kind="lc_main"),
        DAGEdgeSpec(id="e5", source="ann_search", target="dlrm_ranker", edge_kind="lc_main"),
        DAGEdgeSpec(id="e6", source="feed_cache", target="ann_search", edge_kind="feed_fallback"),
    ]
    v_ok = validate_and_compile_dag(nodes, good_edges)
    assert v_ok.valid is True
    assert v_ok.lc_tool_stages == [["ann_search"], ["dlrm_ranker"]]
    assert v_ok.fallback_stages == [["ann_search"], ["dlrm_ranker"]]

    # Illegal synchronous cycle in `lc_main`: dlrm_ranker -> ann_search
    bad_edges = good_edges + [
        DAGEdgeSpec(id="e_cyc", source="dlrm_ranker", target="ann_search", edge_kind="lc_main"),
    ]
    v_bad = validate_and_compile_dag(nodes, bad_edges)
    assert v_bad.valid is False
    assert any("Cycle" in err for err in v_bad.errors)


def test_v2_api_presets_and_custom_dag_simulation() -> None:
    presets = client.get("/api/presets").json()["presets"]
    by_id = {p["id"]: p for p in presets}
    assert "preset_t2_medium_multitask_funnel" in by_id
    assert "preset_t5_future_agentic_fullstack" in by_id

    # Simulate Preset #5 (24-GPU Full-Stack Agentic + Sharded DLRM + Coarse Funnel + Reranker + Guardrail)
    p5 = by_id["preset_t5_future_agentic_fullstack"]
    wl5 = dict(p5["workload"])
    wl5["duration_seconds"] = 14.0
    wl5["warmup_seconds"] = 3.0
    r5 = client.post("/api/simulate", json={"blueprint": p5["blueprint"], "workload": wl5})
    assert r5.status_code == 200, r5.text
    d5 = r5.json()
    assert d5["kpis"]["total_gpus"] == 24
    assert d5["kpis"]["total_cpu_cores"] > 200
    assert d5["kpis"]["total_host_dram_gb"] > 1000
    bd5 = d5["breakdown_ms"]
    assert bd5["tool_feature_store"] > 0.0
    assert bd5["tool_coarse_ranker"] > 0.0
    assert bd5["alltoall_comm"] > 0.0
    assert bd5["tool_reranker"] > 0.0
    assert bd5["tool_custom"] > 0.0
    assert bd5["inter_node_nic"] > 0.0
    assert "feature_store" in d5["node_telemetry"]
    assert "coarse_ranker" in d5["node_telemetry"]
    assert "safety_guardrail" in d5["node_telemetry"]

    # Stress Test: Host-DRAM OOM & 8-Shard ANN Tail Stress (constructed directly on constrained 128GB CPU node)
    p2 = by_id["preset_t2_medium_multitask_funnel"]
    bp_stress = {
        **p2["blueprint"],
        "hardware": {
            **p2["blueprint"]["hardware"],
            "num_cpu_nodes": 1,
            "cpu_node_cores": 32,
            "cpu_node_ram_gb": 128.0,
        },
        "dag_nodes": [
            (
                {**n, "params": {**n["params"], "index_shards": 8, "replica_groups": 1, "cpu_cores_per_shard": 4, "ram_gb_per_replica_group": 80.0}}
                if n["id"] == "ann_vector"
                else (
                    {**n, "params": {**n["params"], "ram_gb": 80.0}}
                    if n["id"] == "feature_store"
                    else n
                )
            )
            for n in p2["blueprint"]["dag_nodes"]
        ],
    }
    wl6 = dict(p2["workload"], duration_seconds=12.0, warmup_seconds=2.0)
    r6 = client.post("/api/simulate", json={"blueprint": bp_stress, "workload": wl6})
    assert r6.status_code == 200, r6.text
    d6 = r6.json()
    assert d6["resources_4d"]["cpu_host_dram_oom"] is True
    assert d6["resources_4d"]["cpu_node_cpu_oversub_ratio"] > 1.0
    assert d6["breakdown_ms"]["scatter_gather_tail"] > 0.0
    assert any(a["severity"] == "critical" for a in d6["diagnostics"])

    # Invalid cyclic DAG submitted to /api/simulate must return 400
    bad_bp = dict(p5["blueprint"])
    bad_bp["dag_edges"] = list(bad_bp["dag_edges"]) + [
        {"id": "e_bad_cyc", "source": "dlrm_ctr", "target": "ann_search", "edge_kind": "lc_main"}
    ]
    r_bad = client.post("/api/simulate", json={"blueprint": bad_bp, "workload": wl5})
    assert r_bad.status_code == 400
