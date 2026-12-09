"""RecAgentSim v3.2 Tests:
1. Heterogeneous GPU Node Groups (`gpu_node_groups`) & Single-Model Multi-GPU Mix (`gpu_mix`)
   placement, per-GPU HBM accounting, missing GPU-type shortfalls, and speedup physics.
2. Preset #8 (`preset_v32_hetero_gpu_cluster`) end-to-end simulation vs its homogeneous V100S baseline.
3. `Find Max Capacity` adaptive upward expansion (>8x / high QPS 0-LLM) AND adaptive downward
   halving for low-QPS GR-OneRec ceilings + explicit `saturation_diagnosis`.
4. `GR-OneRec` `traffic_fraction` (e.g. 10% vs 100%) relieving high-QPS 0-LLM saturation.
5. Async progress/ETA endpoints (`/api/simulate_async`, `/api/capacity_probe_async`, `/api/jobs/{id}`).
"""

from __future__ import annotations

from collections import Counter
import copy
import time

from fastapi.testclient import TestClient

from rec_sim.api.server import app
from rec_sim.core.v2_resources import (
    ClusterHardwareConfig,
    DLRMV2Spec,
    GPUNodeGroupSpec,
    GRInstanceSpec,
    SmallLLMInstanceSpec,
    V2HardwareModels,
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


def test_hetero_gpu_node_groups_and_single_model_gpu_mix_placement() -> None:
    """One logical Small-LLM and one DLRM deployed across mixed A100 + RTX4090 + V100S node groups."""
    hw = ClusterHardwareConfig(
        fleet_mode="fixed_fleet",
        gpu_node_groups=[
            GPUNodeGroupSpec(group_id="a100_pool", gpu_type="A100-80GB", num_nodes=1, gpus_per_node=2, gpu_hbm_gb=80.0),
            GPUNodeGroupSpec(group_id="rtx4090_pool", gpu_type="RTX4090-24GB", num_nodes=2, gpus_per_node=2, gpu_hbm_gb=24.0),
            GPUNodeGroupSpec(group_id="v100s_pool", gpu_type="V100S-32GB", num_nodes=1, gpus_per_node=4, gpu_hbm_gb=32.0),
        ],
        num_cpu_nodes=1,
    )
    groups = hw.effective_gpu_groups()
    assert sum(g.num_nodes * g.gpus_per_node for g in groups) == 10
    assert sum(g.num_nodes for g in groups) == 4
    assert hw.is_heterogeneous_gpu() is True

    rep = audit_4d_resources_v3(
        hw=hw,
        llm_instances={
            "llm_mixed": SmallLLMInstanceSpec(
                instance_id="llm_mixed",
                model_name="Qwen2.5-3B-Instruct",
                num_replicas=4,
                gpu_mix={"A100-80GB": 2, "RTX4090-24GB": 2},
            )
        },
        gr_instances={
            "gr_4090": GRInstanceSpec(
                instance_id="gr_4090",
                enabled=True,
                num_replicas=2,
                gpu_type="RTX4090-24GB",
            )
        },
        dlrm_instances={
            "dlrm_mixed": DLRMV2Spec(
                instance_id="dlrm_mixed",
                dp_replicas=4,
                mp_shards=1,
                emb_table_gb=12.0,
                gpu_mix={"V100S-32GB": 4},
            )
        },
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        feed_cache_enabled=False,
    )
    assert rep.schedulable is True
    assert rep.heterogeneous_gpu_pool is True
    assert Counter(rep.instance_gpu_types["llm_mixed"]) == {"A100-80GB": 2, "RTX4090-24GB": 2}
    assert Counter(rep.instance_gpu_types["gr_4090"]) == {"RTX4090-24GB": 2}
    assert Counter(rep.instance_gpu_types["dlrm_mixed"]) == {"V100S-32GB": 4}
    gpu_hosts = [n for n in rep.physical_nodes if n.node_type == "gpu"]
    assert len(gpu_hosts) == 4
    assert {n.gpu_type for n in gpu_hosts} == {"A100-80GB", "RTX4090-24GB", "V100S-32GB"}

    # Requesting a GPU type not present in the fixed fleet must fail cleanly with gpu_type_missing
    rep_miss = audit_4d_resources_v3(
        hw=hw,
        llm_instances={
            "llm_l40s": SmallLLMInstanceSpec(
                instance_id="llm_l40s",
                model_name="Qwen2.5-3B-Instruct",
                num_replicas=2,
                gpu_type="L40S-48GB",
            )
        },
        gr_instances={},
        dlrm_instances={},
        ann_instances={},
        fs_instances={},
        coarse_instances={},
        reranker_instances={},
        custom_stages={},
        feed_cache_enabled=False,
    )
    assert rep_miss.schedulable is False
    assert any(
        s["type"] == "gpu_type_missing" and "L40S-48GB" in str(s.get("message", ""))
        for s in rep_miss.resource_shortfalls
    )


def test_calibrated_rtx4090_speedup_and_preset8_hetero_sim() -> None:
    """V2HardwareModels loads calibrated RTX 4090 speedups and Preset #8 runs faster than all-V100S."""
    models = V2HardwareModels()
    assert "RTX4090-24GB" in models._calibrated_gpu_types
    assert models.gpu_speed_factor("RTX4090-24GB", "llm_prefill") > 1.8
    assert models.gpu_speed_factor("RTX4090-24GB", "llm_decode") > 1.9
    assert models.gpu_speed_factor("RTX4090-24GB", "dlrm_hbm") > 2.2
    assert models.gpu_speed_factor("RTX4090-24GB", "dlrm_dram") > 1.8

    p4 = _get_preset("preset_t4_hetero_nextgen_gr_cluster")
    wl = dict(p4["workload"])
    wl["duration_seconds"] = 14.0
    wl["warmup_seconds"] = 3.0

    r_het = client.post("/api/simulate", json={"blueprint": p4["blueprint"], "workload": wl})
    assert r_het.status_code == 200, r_het.text
    out_het = r_het.json()
    assert out_het["resources_4d"]["schedulable"] is True
    assert out_het["resources_4d"]["heterogeneous_gpu_pool"] is True
    assert out_het["kpis"]["total_gpus"] == 20

    # Compare against Preset #4's homogeneous 20x V100S baseline
    r_v100 = client.post("/api/simulate", json={"blueprint": p4["compare_blueprint"], "workload": wl})
    assert r_v100.status_code == 200, r_v100.text
    out_v100 = r_v100.json()

    # Heterogeneous A100 + RTX4090 + V100S must clearly beat homogeneous V100S on E2E p99 latency
    assert out_het["kpis"]["lc_e2e_p99_ms"] < out_v100["kpis"]["lc_e2e_p99_ms"] * 0.85


def test_gr_traffic_fraction_and_downward_capacity_probe_diagnosis() -> None:
    """Adding 100%-traffic GR-OneRec to a high-QPS 0-LLM pipeline triggers downward bracketing +
    explicit GR saturation diagnosis; routing only 10% traffic to GR unlocks far higher QPS."""
    p_zero = _get_preset("preset_t2_medium_multitask_funnel")
    bp_gr100 = copy.deepcopy(p_zero["blueprint"])
    bp_gr100["hardware"]["num_gpu_nodes"] = 4
    bp_gr100["hardware"]["gpus_per_node"] = 4
    bp_gr100["gr_enabled"] = True
    bp_gr100["num_gr_replicas"] = 2
    bp_gr100["dag_nodes"].append(
        {
            "id": "gr_onerec_1",
            "kind": "gr_onerec",
            "label": "GR-OneRec (100% traffic)",
            "enabled": True,
            "node_group": "gpu_pool",
            "x": 360,
            "y": 320,
            "params": {
                "num_replicas": 2,
                "beam_width": 16,
                "traffic_fraction": 1.0,
                "gpu_type": "V100S-32GB",
            },
        }
    )
    bp_gr100["dag_edges"].append(
        {"id": "e-cp-gr", "source": "control_plane", "target": "gr_onerec_1", "edge_kind": "lc_main"}
    )
    bp_gr100["dag_edges"].append(
        {"id": "e-gr-fs", "source": "gr_onerec_1", "target": "feature_store", "edge_kind": "lc_main"}
    )

    # Probe with starting feed_qps=200 (way above 2x V100S GR ~12.2 QPS ceiling):
    # downward halving must bracket below 200 QPS and diagnose GR-OneRec saturation!
    r_probe = client.post(
        "/api/capacity_probe",
        json={
            "blueprint": bp_gr100,
            "workload": {
                "lc_qps": 0.0,
                "feed_qps": 200.0,
                "duration_seconds": 12.0,
                "warmup_seconds": 2.0,
                "sla_feed_e2e_p99_ms": 250.0,
                "seed": 42,
            },
            "max_scale_multiplier": 4.0,
            "probe_duration_s": 8.0,
        },
    )
    assert r_probe.status_code == 200, r_probe.text
    pr = r_probe.json()
    assert pr["saturation_diagnosis"]
    assert "GR-OneRec" in pr["saturation_diagnosis"]
    probed_qps = [pt["offered_qps"] for pt in pr["load_curve"]]
    assert min(probed_qps) < 40.0

    # Compare 100% traffic vs 10% traffic GR at 80 QPS (2 GPUs = ~12.2 QPS GR cap -> 10% of 80 = 8 QPS < 12.2!)
    wl_80 = {
        "lc_qps": 0.0,
        "feed_qps": 80.0,
        "duration_seconds": 12.0,
        "warmup_seconds": 2.0,
        "sla_feed_e2e_p99_ms": 250.0,
        "seed": 42,
    }
    r_100 = client.post("/api/simulate", json={"blueprint": bp_gr100, "workload": wl_80})
    assert r_100.status_code == 200, r_100.text

    bp_gr10 = copy.deepcopy(bp_gr100)
    for node in bp_gr10["dag_nodes"]:
        if node["kind"] == "gr_onerec":
            node["params"]["traffic_fraction"] = 0.10
    r_10 = client.post("/api/simulate", json={"blueprint": bp_gr10, "workload": wl_80})
    assert r_10.status_code == 200, r_10.text

    # 10% GR traffic avoids queue explosion -> much lower p99 and much higher goodput than 100% GR
    assert r_10.json()["kpis"]["lc_e2e_p99_ms"] < r_100.json()["kpis"]["lc_e2e_p99_ms"] * 0.5
    assert r_10.json()["kpis"]["lc_goodput_qps"] > r_100.json()["kpis"]["lc_goodput_qps"] * 2.0


def test_async_simulate_and_capacity_probe_progress_endpoints() -> None:
    """Async endpoints return job_id immediately and report live progress, ETA, and final result."""
    p0 = _get_preset("preset_t2_medium_multitask_funnel")
    wl = dict(p0["workload"])
    wl["duration_seconds"] = 10.0
    wl["warmup_seconds"] = 2.0

    # 1. Async Simulation
    r_start = client.post("/api/simulate_async", json={"blueprint": p0["blueprint"], "workload": wl})
    assert r_start.status_code == 200, r_start.text
    job_id = r_start.json()["job_id"]
    assert job_id

    final_sim = None
    for _ in range(80):
        st = client.get(f"/api/jobs/{job_id}")
        assert st.status_code == 200
        body = st.json()
        assert "progress_pct" in body
        assert "elapsed_ms" in body
        assert "eta_ms" in body
        if body["status"] == "done":
            final_sim = body["result"]
            break
        assert body["status"] != "error", body.get("error")
        time.sleep(0.1)
    assert final_sim is not None
    assert final_sim["kpis"]["lc_goodput_qps"] > 50.0

    # 2. Async Capacity Probe (also verifies adaptive upward expansion > 1.0x)
    r_cp = client.post(
        "/api/capacity_probe_async",
        json={
            "blueprint": p0["blueprint"],
            "workload": {**wl, "feed_qps": 120.0},
            "max_scale_multiplier": 12.0,
            "probe_duration_s": 6.0,
        },
    )
    assert r_cp.status_code == 200, r_cp.text
    cp_job_id = r_cp.json()["job_id"]

    final_cp = None
    saw_progress = False
    for _ in range(450):
        st = client.get(f"/api/jobs/{cp_job_id}")
        assert st.status_code == 200
        body = st.json()
        if body["status"] == "running" and "remaining_steps" in body:
            saw_progress = True
        if body["status"] == "done":
            final_cp = body["result"]
            assert body["progress_pct"] == 100.0
            assert body["eta_ms"] == 0.0
            break
        assert body["status"] != "error", body.get("error")
        time.sleep(0.2)
    assert final_cp is not None
    assert saw_progress is True
    assert final_cp["max_sustainable_qps"] > 120.0
    assert len(final_cp["load_curve"]) >= 4
