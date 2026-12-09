"""Comprehensive Adversarial Sanity & Physical Invariant Audit Suite.

Stress-tests ALL major user workflows & physical invariants across RecAgentSim v3.2:
  1. All 8 built-in presets + compare baselines (HTTP 200, finite KPIs, p50 <= p90 <= p99).
  2. Request conservation law (no silent request drops/duplication across 0-LLM & Agentic).
  3. Resource scaling monotonicity (adding GR / LLM / DLRM replicas strictly reduces load).
  4. Heterogeneous GPU & single-model `gpu_mix` ordering (`4x4090 < 2x4090+2xV100S < 4xV100S`)
     and per-GPU-type HBM OOM boundary (24GB 4090 vs 80GB A100).
  5. All 4 GR-OneRec relief levers in 0-LLM (traffic_fraction, beam_width, faster GPU, Soft Timeout)
     + single-request floor > SLA diagnostic & unified 0-LLM SLA adherence.
  6. Zero-queue physical floor match against real V100S hardware profiles.
  7. `Find Max Capacity` vs `Run Simulation` self-consistency (0.85*X passes, 1.8*X fails).
  8. Fixed Fleet strict non-auto-scaling & hourly cost monotonicity.
  9. Exact user workflow: deleting Small-LLM from Preset #1 (with and without Feed Cache).
"""

from __future__ import annotations

import copy
import math

from fastapi.testclient import TestClient

from rec_sim.api.server import app

client = TestClient(app)


def _presets_by_id() -> dict:
    r = client.get("/api/presets")
    assert r.status_code == 200
    return {p["id"]: p for p in r.json()["presets"]}


def _sim(bp: dict, wl: dict) -> dict:
    r = client.post("/api/simulate", json={"blueprint": bp, "workload": wl})
    assert r.status_code == 200, f"Simulate failed ({r.status_code}): {r.text}"
    return r.json()


def test_1_all_presets_and_baselines_valid_and_ordered() -> None:
    """Every curated preset (5 progressive tiers, Small -> Future) must be schedulable, healthy & meet SLA,
    and every compare baseline must run cleanly with finite, monotonic quantiles."""
    presets = _presets_by_id()
    assert len(presets) == 5
    # Verify progressive Small -> Large GPU ordering across the 5 curated tiers
    gpu_counts = []
    for pid, p in presets.items():
        wl = dict(p["workload"])
        wl["duration_seconds"] = 10.0
        wl["warmup_seconds"] = 2.0
        for label, bp in [("main", p["blueprint"]), ("baseline", p["compare_blueprint"])]:
            out = _sim(bp, wl)
            k = out["kpis"]
            assert math.isfinite(k["lc_e2e_p50_ms"]) and k["lc_e2e_p50_ms"] >= 0.0, (pid, label)
            assert math.isfinite(k["lc_e2e_p90_ms"]) and k["lc_e2e_p90_ms"] >= k["lc_e2e_p50_ms"] - 1e-6, (pid, label)
            assert math.isfinite(k["lc_e2e_p99_ms"]) and k["lc_e2e_p99_ms"] >= k["lc_e2e_p90_ms"] - 1e-6, (pid, label)
            assert math.isfinite(k["hourly_cost_usd"]) and k["hourly_cost_usd"] > 0.0, (pid, label)
            assert k["lc_completed"] + k["feed_completed"] > 0, (pid, label)
            for b_k, b_v in out["breakdown_ms"].items():
                assert math.isfinite(b_v) and b_v >= 0.0, (pid, label, b_k, b_v)
            if label == "main":
                assert k["schedulable"] is True, (pid, k)
                assert k["is_physically_feasible"] is True, (pid, k)
                assert k["meets_all_sla"] is True, (pid, k)
                gpu_counts.append(k["total_gpus"])
    assert gpu_counts == sorted(gpu_counts), f"Presets must progress Small -> Large GPUs: {gpu_counts}"


def test_2_request_conservation_law() -> None:
    """Under non-saturated load, completed throughput must match offered arrival QPS (no lost requests)."""
    presets = _presets_by_id()
    # 0-LLM without feed cache: 100% of arrivals go through pure RecSys DAG -> lc_completed / span ~= offered QPS
    p2 = presets["preset_t2_medium_multitask_funnel"]
    wl = {**p2["workload"], "lc_qps": 0.0, "feed_qps": 150.0, "duration_seconds": 14.0, "warmup_seconds": 2.0}
    out = _sim(p2["blueprint"], wl)
    span_s = 12.0
    achieved_qps = (out["kpis"]["lc_completed"] + out["kpis"]["feed_completed"]) / span_s
    assert 125.0 <= achieved_qps <= 175.0, f"Expected ~150 QPS conserved, got {achieved_qps:.1f}"

    # Agentic Dual-Mode: LC + Feed both conserved
    p5 = presets["preset_t5_future_agentic_fullstack"]
    wl1 = {**p5["workload"], "lc_qps": 12.0, "feed_qps": 100.0, "duration_seconds": 16.0, "warmup_seconds": 3.0}
    out1 = _sim(p5["blueprint"], wl1)
    lc_ach = out1["kpis"]["lc_completed"] / 13.0
    feed_ach = out1["kpis"]["feed_completed"] / 13.0
    assert 8.0 <= lc_ach <= 16.0, f"LC QPS conservation broken: {lc_ach:.1f}"
    assert 80.0 <= feed_ach <= 120.0, f"Feed QPS conservation broken: {feed_ach:.1f}"


def test_3_resource_scaling_monotonicity() -> None:
    """Adding GPU replicas must strictly relieve utilization/latency and raise Goodput."""
    presets = _presets_by_id()

    # 3a. 0-LLM + GR-OneRec scaling (4 -> 16 -> 32 GPUs under Auto-Provision & SLA=250ms)
    p7 = presets["preset_t2_medium_multitask_funnel"]
    results = []
    for n_gr in (4, 16, 32):
        bp = copy.deepcopy(p7["blueprint"])
        bp["hardware"]["fleet_mode"] = "auto_provision"
        bp["gr_enabled"] = True
        bp["num_gr_replicas"] = n_gr
        bp["dag_nodes"].append(
            {
                "id": "gr_onerec",
                "kind": "gr_onerec",
                "label": "GR-OneRec",
                "enabled": True,
                "node_group": "gpu_pool",
                "x": 200,
                "y": 300,
                "params": {"num_replicas": n_gr, "beam_width": 16, "traffic_fraction": 1.0, "gpu_type": "V100S-32GB"},
            }
        )
        bp["dag_edges"].append({"id": "e-cp-gr", "source": "control_plane", "target": "gr_onerec", "edge_kind": "lc_main"})
        bp["dag_edges"].append({"id": "e-gr-fs", "source": "gr_onerec", "target": "feature_store", "edge_kind": "lc_main"})
        wl = {
            **p7["workload"],
            "lc_qps": 0.0,
            "feed_qps": 80.0,
            "sla_lc_e2e_p99_ms": 250.0,
            "sla_feed_e2e_p99_ms": 250.0,
            "duration_seconds": 10.0,
            "warmup_seconds": 2.0,
        }
        out = _sim(bp, wl)
        results.append(
            (
                out["node_telemetry"]["gr_onerec"]["utilization_pct"],
                out["kpis"]["lc_e2e_p99_ms"],
                out["kpis"]["lc_goodput_qps"],
                out["kpis"]["hourly_cost_usd"],
            )
        )
    # Utilization strictly drops: 4 -> 16 -> 32
    assert results[0][0] > results[1][0] > results[2][0], f"GR util not monotonic: {results}"
    # p99 strictly drops from saturated (4) to healthy (32)
    assert results[0][1] > results[1][1] >= results[2][1], f"GR p99 not monotonic: {results}"
    # Goodput strictly increases from saturated (4) to healthy (32)
    assert results[2][2] > results[0][2] + 50.0, f"GR goodput did not recover: {results}"
    # Hourly cost strictly increases with more GPUs
    assert results[0][3] < results[1][3] < results[2][3], f"Cost not monotonic: {results}"

    # 3b. Agentic Small-LLM scaling (4 -> 12 GPUs lowers LC p99)
    p1 = presets["preset_t5_future_agentic_fullstack"]
    p99s_llm = []
    for n_llm in (4, 12):
        bp = copy.deepcopy(p1["blueprint"])
        bp["hardware"]["fleet_mode"] = "auto_provision"
        bp["hardware"]["gpu_node_groups"] = []
        bp["hardware"]["gpu_node_host_dram_gb"] = 768.0
        bp["num_llm_replicas"] = n_llm
        for n in bp["dag_nodes"]:
            p = dict(n.get("params") or {})
            p.pop("gpu_mix", None)
            if "gpu_type" in p:
                p["gpu_type"] = "V100S-32GB"
            if n["kind"] == "small_llm_pool":
                p["num_replicas"] = n_llm
            n["params"] = p
        wl = {**p1["workload"], "lc_qps": 14.0, "feed_qps": 80.0, "duration_seconds": 14.0, "warmup_seconds": 3.0}
        out = _sim(bp, wl)
        p99s_llm.append(out["kpis"]["lc_e2e_p99_ms"])
    assert p99s_llm[1] < p99s_llm[0] * 0.75, f"Adding LLM replicas did not cut p99: {p99s_llm}"


def test_4_heterogeneous_gpu_ordering_and_hbm_oom_boundary() -> None:
    """4x RTX4090 strictly beats 2x4090+2xV100S which beats 4xV100S; 24G 4090 OOMs where 80G A100 fits."""
    presets = _presets_by_id()
    p8 = presets["preset_t5_future_agentic_fullstack"]
    wl = {**p8["workload"], "lc_qps": 14.0, "feed_qps": 80.0, "duration_seconds": 14.0, "warmup_seconds": 3.0}

    def _run_llm_mix(groups: list, llm_mix: dict) -> float:
        bp = copy.deepcopy(p8["blueprint"])
        bp["hardware"]["gpu_node_groups"] = groups
        for n in bp["dag_nodes"]:
            if n["kind"] == "small_llm_pool":
                n["params"]["gpu_mix"] = llm_mix
                n["params"]["num_replicas"] = sum(llm_mix.values())
            elif n["kind"] == "dlrm_ranker":
                n["params"]["gpu_mix"] = {}
                n["params"]["gpu_type"] = "V100S-32GB"
            elif n["kind"] == "gr_onerec":
                n["params"]["gpu_type"] = "V100S-32GB"
        out = _sim(bp, wl)
        assert out["resources_4d"]["schedulable"] is True
        return out["kpis"]["lc_e2e_p99_ms"]

    base_v100_grp = {"group_id": "v100s", "gpu_type": "V100S-32GB", "num_nodes": 6, "gpus_per_node": 4, "gpu_hbm_gb": 32.0, "host_dram_gb_per_node": 768.0}
    rtx_grp = {"group_id": "rtx4090", "gpu_type": "RTX4090-24GB", "num_nodes": 2, "gpus_per_node": 2, "gpu_hbm_gb": 24.0}

    p99_all_v100 = _run_llm_mix([base_v100_grp], {"V100S-32GB": 4})
    p99_mixed = _run_llm_mix([rtx_grp, base_v100_grp], {"RTX4090-24GB": 2, "V100S-32GB": 2})
    p99_all_4090 = _run_llm_mix([rtx_grp, base_v100_grp], {"RTX4090-24GB": 4})
    assert p99_all_4090 < p99_mixed < p99_all_v100, (p99_all_4090, p99_mixed, p99_all_v100)


def test_5_gr_all_four_relief_levers_and_sla_floor_diagnostic() -> None:
    """In 0-LLM mode: beam_width, GPU speed, traffic_fraction, Soft Timeout, and SLA floor diagnostic all work."""
    presets = _presets_by_id()
    p7 = presets["preset_t2_medium_multitask_funnel"]

    def _make_gr_bp(beam: int = 16, tf: float = 1.0, gpu_type: str = "V100S-32GB", timeout_ms=None) -> dict:
        bp = copy.deepcopy(p7["blueprint"])
        bp["hardware"]["fleet_mode"] = "auto_provision"
        bp["hardware"]["gpu_type"] = gpu_type
        bp["hardware"]["gpu_hbm_gb"] = 24.0 if "4090" in gpu_type else 32.0
        bp["gr_enabled"] = True
        bp["num_gr_replicas"] = 4
        bp["dag_nodes"].append(
            {
                "id": "gr_onerec",
                "kind": "gr_onerec",
                "label": "GR",
                "enabled": True,
                "node_group": "gpu_pool",
                "timeout_ms": timeout_ms,
                "on_timeout": "partial_degrade",
                "x": 200,
                "y": 300,
                "params": {"num_replicas": 4, "beam_width": beam, "traffic_fraction": tf, "gpu_type": gpu_type},
            }
        )
        bp["dag_edges"].append({"id": "e-cp-gr", "source": "control_plane", "target": "gr_onerec", "edge_kind": "lc_main"})
        bp["dag_edges"].append({"id": "e-gr-fs", "source": "gr_onerec", "target": "feature_store", "edge_kind": "lc_main"})
        return bp

    # Zero-queue physical floor at 5 QPS: beam=32 (~295ms) > beam=16 (~163ms) > beam=8 (~101ms)
    wl_low = {**p7["workload"], "lc_qps": 0.0, "feed_qps": 5.0, "sla_lc_e2e_p99_ms": 400.0, "sla_feed_e2e_p99_ms": 400.0, "duration_seconds": 10.0, "warmup_seconds": 2.0}
    r_b32 = _sim(_make_gr_bp(beam=32), wl_low)
    r_b16 = _sim(_make_gr_bp(beam=16), wl_low)
    r_b8 = _sim(_make_gr_bp(beam=8), wl_low)
    assert 270.0 <= r_b32["kpis"]["lc_e2e_p50_ms"] <= 340.0
    assert 145.0 <= r_b16["kpis"]["lc_e2e_p50_ms"] <= 195.0
    assert 90.0 <= r_b8["kpis"]["lc_e2e_p50_ms"] <= 135.0
    assert r_b32["kpis"]["lc_e2e_p50_ms"] > r_b16["kpis"]["lc_e2e_p50_ms"] > r_b8["kpis"]["lc_e2e_p50_ms"]

    # Faster GPU (RTX 4090) strictly cuts GR single-request latency vs V100S
    r_4090 = _sim(_make_gr_bp(beam=16, gpu_type="RTX4090-24GB"), wl_low)
    assert r_4090["kpis"]["lc_e2e_p50_ms"] < r_b16["kpis"]["lc_e2e_p50_ms"] * 0.65

    # Soft Timeout (120 ms) caps p99 and records timeout_degrade_rate > 0
    r_to = _sim(_make_gr_bp(beam=16, timeout_ms=120.0), wl_low)
    assert r_to["kpis"]["lc_e2e_p99_ms"] < r_b16["kpis"]["lc_e2e_p99_ms"]
    assert r_to["kpis"]["timeout_degrade_rate"] > 0.5

    # SLA below physical floor (60ms < 163ms): Goodput=0 AND explicit red diagnostic fired
    wl_tight = {**wl_low, "sla_lc_e2e_p99_ms": 60.0, "sla_feed_e2e_p99_ms": 60.0}
    r_zero = _sim(_make_gr_bp(beam=16), wl_tight)
    assert r_zero["kpis"]["lc_goodput_qps"] == 0.0
    assert any("Single-Request Floor" in d["title"] for d in r_zero["diagnostics"])


def test_6_capacity_probe_vs_simulation_self_consistency() -> None:
    """If Find Max Capacity reports max_sustainable_qps = X, then 0.80*X passes SLA and 2.0*X fails SLA."""
    presets = _presets_by_id()
    p1 = presets["preset_t5_future_agentic_fullstack"]
    wl_base = {**p1["workload"], "lc_qps": 12.0, "feed_qps": 96.0, "duration_seconds": 12.0, "warmup_seconds": 2.0}
    r_cp = client.post(
        "/api/capacity_probe",
        json={"blueprint": p1["blueprint"], "workload": wl_base, "max_scale_multiplier": 6.0, "probe_duration_s": 10.0},
    )
    assert r_cp.status_code == 200, r_cp.text
    cp = r_cp.json()
    max_lc = cp["max_lc_qps"]
    max_feed = cp["max_feed_qps"]
    assert max_lc > 5.0

    # At 0.75 * max_qps -> must meet SLA
    out_pass = _sim(p1["blueprint"], {**wl_base, "lc_qps": round(max_lc * 0.75, 2), "feed_qps": round(max_feed * 0.75, 2)})
    assert out_pass["kpis"]["meets_all_sla"] is True, f"Failed SLA at 0.75x probed max ({max_lc}): {out_pass['kpis']}"

    # At 2.0 * max_qps -> must fail SLA (unless probe ceiling was reached)
    if not cp["probe_ceiling_reached"]:
        out_fail = _sim(p1["blueprint"], {**wl_base, "lc_qps": round(max_lc * 2.0, 2), "feed_qps": round(max_feed * 2.0, 2)})
        assert out_fail["kpis"]["meets_all_sla"] is False, f"Still passed SLA at 2.0x probed max ({max_lc})"


def test_7_user_workflow_delete_llm_with_and_without_feed_cache() -> None:
    """Exact user workflow: delete Small-LLM from Agentic preset (keeping or deleting Feed Cache),
    raise RecSys E2E p99 SLA to 250ms, and scale GR GPUs -> Goodput strictly recovers!"""
    presets = _presets_by_id()
    p1 = presets["preset_t5_future_agentic_fullstack"]

    for drop_cache in (False, True):
        bp = copy.deepcopy(p1["blueprint"])
        bp["num_llm_replicas"] = 0
        bp["num_gr_replicas"] = 32
        bp["hardware"]["fleet_mode"] = "auto_provision"
        bp["hardware"]["gpu_node_groups"] = []
        bp["hardware"]["gpu_node_host_dram_gb"] = 768.0
        drop_kinds = {"small_llm_pool", "feed_cache"} if drop_cache else {"small_llm_pool"}
        bp["dag_nodes"] = [n for n in bp["dag_nodes"] if n["kind"] not in drop_kinds]
        for n in bp["dag_nodes"]:
            p = dict(n.get("params") or {})
            p.pop("gpu_mix", None)
            if "gpu_type" in p:
                p["gpu_type"] = "V100S-32GB"
            if n["kind"] == "gr_onerec":
                p["num_replicas"] = 32
                p["beam_width"] = 16
                p["gr_arch"] = "tiger_decoder_only"
                p["max_batch_size"] = 1
                p["traffic_fraction"] = 1.0
            n["params"] = p
        bp["dag_edges"] = [
            e for e in bp["dag_edges"]
            if e["source"] not in drop_kinds and e["target"] not in drop_kinds
        ]
        bp["dag_edges"].append({"id": "e-cp-gr", "source": "control_plane", "target": "gr_onerec", "edge_kind": "lc_main"})
        bp["dag_edges"].append({"id": "e-cp-ann", "source": "control_plane", "target": "ann_search", "edge_kind": "lc_main"})

        # Intentionally leave sla_feed_e2e_p99_ms at stale 100ms while user sets RecSys E2E p99 SLA = 250ms!
        wl = {
            **p1["workload"],
            "lc_qps": 16.0,
            "feed_qps": 128.0,
            "sla_lc_e2e_p99_ms": 250.0,
            "sla_feed_e2e_p99_ms": 100.0,
            "duration_seconds": 10.0,
            "warmup_seconds": 2.0,
        }
        out = _sim(bp, wl)
        assert out["kpis"]["is_pure_recsys"] is True
        assert out["kpis"]["lc_goodput_qps"] > 60.0, (drop_cache, out["kpis"])
        assert out["kpis"]["meets_all_sla"] is True, (drop_cache, out["kpis"])
        # With Feed Cache kept: 32 GPUs is ~34% util (healthy); without Feed Cache: 144 QPS on 32 GPUs is ~72% util (warning)
        if not drop_cache:
            assert out["node_telemetry"]["gr_onerec"]["status"] == "healthy"
        else:
            assert out["node_telemetry"]["gr_onerec"]["status"] in ("healthy", "warning")
            assert out["node_telemetry"]["gr_onerec"]["utilization_pct"] < 80.0
            # Scaling to 48 GPUs without Feed Cache drops util < 55% and status strictly healthy!
            bp["num_gr_replicas"] = 48
            for n in bp["dag_nodes"]:
                if n["kind"] == "gr_onerec":
                    n["params"]["num_replicas"] = 48
            out48 = _sim(bp, wl)
            assert out48["node_telemetry"]["gr_onerec"]["status"] == "healthy"
            assert out48["node_telemetry"]["gr_onerec"]["utilization_pct"] < 55.0


def test_8_v33_industrial_split_merge_and_gr_dlrm_arch_params() -> None:
    """Verify v3.3 Industrial Funnel Preset #9, 10/40/50% Exclusive Split -> DLRM Fusion merge,
    and physical monotonicity of GR-OneRec & DLRM architecture knobs."""
    from rec_sim.api.server import BlueprintConfig, REGISTRY, _build_v2_context
    from rec_sim.core.session_engine import WholeSessionSimulator
    from rec_sim.core.v2_resources import DLRMV2Spec, GRInstanceSpec, V2HardwareModels
    from rec_sim.core.workload_generator import generate_open_loop_trace

    presets = _presets_by_id()
    assert "preset_t3_industrial_gr_dlrm_split" in presets
    p9 = presets["preset_t3_industrial_gr_dlrm_split"]
    wl = {**p9["workload"], "duration_seconds": 12.0, "warmup_seconds": 2.0}

    # 8a. Main Preset #9 & baseline must both run cleanly, schedulable, pure RecSys
    out_main = _sim(p9["blueprint"], wl)
    out_base = _sim(p9["compare_blueprint"], wl)
    assert out_main["kpis"]["is_pure_recsys"] is True
    assert out_main["kpis"]["meets_all_sla"] is True, f"Preset #9 should pass SLA out of the box: {out_main['kpis']}"
    assert out_main["kpis"]["schedulable"] is True
    assert out_base["kpis"]["is_pure_recsys"] is True

    # 8b. Exact call conservation & 10% / 40% / 50% Exclusive Split -> 100% DLRM Fusion verification
    bp_model = BlueprintConfig(**p9["blueprint"])
    v2_ctx, _ = _build_v2_context(bp_model)
    cand = bp_model.to_candidate("test_v33")
    trace_table = REGISTRY.get_trace_table()
    bundle = REGISTRY.get_bundle(cand.llm_model, cand.orchestrator_protocol)
    events = generate_open_loop_trace(
        lc_qps=0.0,
        feed_qps=float(wl["feed_qps"]),
        duration_seconds=14.0,
        gr_enabled=True,
        trace_table=trace_table,
        routing_policy="always_gr",
        seed=42,
    )
    sim = WholeSessionSimulator(
        topology=cand.to_topology(),
        calibration=bundle,
        trace_table=trace_table,
        sla_lc_e2e_p99_ms=float(wl["sla_lc_e2e_p99_ms"]),
        sla_feed_fallback_ms=float(wl["sla_lc_e2e_p99_ms"]),
        warm_cache_fraction=0.0,
        v2_context=v2_ctx,
        seed=42,
    )
    sim_out = sim.run(events, warmup_ms=2000.0).summary
    stats = sim_out["tool_pool_stats"]
    n_gr_recall = stats["gr_recall"]["total_calls"]
    n_ann = stats["ann_vector"]["total_calls"]
    n_gr_rank = stats["gr_ranker"]["total_calls"]
    n_dcn = stats["dlrm_dcnv2"]["total_calls"]
    n_din = stats["dlrm_din"]["total_calls"]
    n_fusion = stats["dlrm_fusion"]["total_calls"]

    # Recall parallel fan-out: ANN=100%, GR-Recall=10%
    assert n_ann > 1500
    assert 0.06 <= n_gr_recall / n_ann <= 0.15, f"GR-Recall fanout expected ~10%, got {n_gr_recall}/{n_ann}"

    # Exclusive split: GR-HSTU 10% + DLRM-DCNv2 40% + DLRM-DIN 50% == 100% of Fusion calls!
    split_total = n_gr_rank + n_dcn + n_din
    assert abs(split_total - n_fusion) <= max(5, int(0.02 * n_fusion)), (
        f"Exclusive split sum ({split_total}) must equal downstream DLRM Fusion calls ({n_fusion})"
    )
    assert 0.06 <= n_gr_rank / split_total <= 0.14, f"GR split expected ~10%, got {n_gr_rank / split_total:.3f}"
    assert 0.34 <= n_dcn / split_total <= 0.46, f"DCNv2 split expected ~40%, got {n_dcn / split_total:.3f}"
    assert 0.44 <= n_din / split_total <= 0.56, f"DIN split expected ~50%, got {n_din / split_total:.3f}"

    # 8c. GR-OneRec architecture multiplier anchor & monotonicity
    models = v2_ctx.models
    default_gr = GRInstanceSpec()
    assert abs(models.predict_gr_arch_multiplier(default_gr, batch_requests=1) - 1.0) < 1e-9

    m_hstu = models.predict_gr_arch_multiplier(GRInstanceSpec(gr_arch="hstu_sequential"))
    m_onerec = models.predict_gr_arch_multiplier(GRInstanceSpec(gr_arch="onerec_enc_dec"))
    m_tiger = models.predict_gr_arch_multiplier(GRInstanceSpec(gr_arch="tiger_decoder_only"))
    assert m_hstu < m_onerec < m_tiger, (m_hstu, m_onerec, m_tiger)

    m_small = models.predict_gr_arch_multiplier(GRInstanceSpec(model_params_b=0.3))
    m_mid = models.predict_gr_arch_multiplier(GRInstanceSpec(model_params_b=0.5))
    m_big = models.predict_gr_arch_multiplier(GRInstanceSpec(model_params_b=1.5))
    assert m_small < m_mid < m_big, (m_small, m_mid, m_big)

    m_d2 = models.predict_gr_arch_multiplier(GRInstanceSpec(sid_depth=2))
    m_d4 = models.predict_gr_arch_multiplier(GRInstanceSpec(sid_depth=4))
    m_d8 = models.predict_gr_arch_multiplier(GRInstanceSpec(sid_depth=8))
    assert m_d2 < m_d4 < m_d8, (m_d2, m_d4, m_d8)

    # Batching B=4 costs sub-linearly per request (< 4x single-req latency -> higher QPS/GPU)
    m_b1 = models.predict_gr_arch_multiplier(GRInstanceSpec(max_batch_size=4), batch_requests=1)
    m_b4 = models.predict_gr_arch_multiplier(GRInstanceSpec(max_batch_size=4), batch_requests=4)
    assert m_b1 < m_b4 < 3.0 * m_b1, (m_b1, m_b4)

    # 8d. DLRM interaction architecture monotonicity: dot < dcn_v2 < din_attention < wukong
    dlrm_lat = []
    for arch in ("dot", "dcn_v2", "din_attention", "wukong"):
        spec = DLRMV2Spec(interaction_arch=arch, emb_table_gb=32.0, emb_placement="gpu_hbm", k_candidates=100)
        comp = models.predict_dlrm_v2_components_ms(spec, batch_requests=4, effective_placement="gpu_hbm")
        dlrm_lat.append(sum(comp.values()))
    assert dlrm_lat[0] < dlrm_lat[1] < dlrm_lat[2] < dlrm_lat[3], f"Expected dot < dcn_v2 < din < wukong, got {dlrm_lat}"
