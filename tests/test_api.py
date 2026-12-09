"""End-to-end API tests for Rec-Vidur Visual Blueprint Studio (`rec_sim/api/server.py`).

Verifies:
  - `/api/catalog` exposes only Phase 1 calibrated models & real profile stats
  - `/api/presets` returns all 4 paper presets with valid compare baselines
  - `/api/simulate` invokes real `WholeSessionSimulator` and returns KPIs, breakdown,
    per-node heatmap telemetry, bottleneck diagnostics, and exportable YAML
  - `/api/compare` runs parallel baseline vs candidate simulation and computes real deltas
  - `/api/auto_plan` invokes real `RecAutoPlanner` and returns ranked optimal topologies
  - Uncalibrated fake model names are strictly rejected (422)
  - Single-port static SPA mounting serves `studio_ui/dist/index.html` when built
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from rec_sim.api.server import STUDIO_DIST_DIR, app

client = TestClient(app)


def test_health_and_catalog() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    health = r.json()
    assert health["status"] == "ok"
    assert health["profiles_present"] is True
    assert health["traces_present"] is True

    cat = client.get("/api/catalog")
    assert cat.status_code == 200
    data = cat.json()
    model_ids = [m["id"] for m in data["llm_models"]]
    assert model_ids == ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]
    # Verify real V100S KV capacities from Phase 1 profiles
    kv_by_model = {m["id"]: m["kv_hbm_capacity_gib"] for m in data["llm_models"]}
    assert 15.0 <= kv_by_model["Qwen2.5-3B-Instruct"] <= 19.0
    assert 8.5 <= kv_by_model["Qwen2.5-7B-Instruct"] <= 11.0
    # Verify GR beam profile options
    beams = [b["beam_width"] for b in data["tools"]["gr_onerec"]["beams"]]
    assert beams == [4, 8, 16, 32]
    # Verify transport protocols
    protos = [p["id"] for p in data["protocols"]]
    assert set(protos) == {"grpc", "http_json"}


def test_presets_and_simulate_real_engine() -> None:
    pr = client.get("/api/presets")
    assert pr.status_code == 200
    presets = pr.json()["presets"]
    assert len(presets) == 4

    # Simulate Preset 0 (16-GPU Optimal GR + Turn-2 EE) with a fast interactive window
    p0 = presets[0]
    wl = dict(p0["workload"])
    wl["duration_seconds"] = 18.0
    wl["warmup_seconds"] = 4.0

    r = client.post("/api/simulate", json={"blueprint": p0["blueprint"], "workload": wl})
    assert r.status_code == 200, r.text
    out = r.json()

    kpis = out["kpis"]
    assert kpis["lc_completed"] > 20
    assert kpis["lc_goodput_qps"] > 5.0
    assert kpis["lc_e2e_p99_ms"] > 500.0
    assert 0.25 <= kpis["effective_hit_at_10"] <= 0.55
    assert 0.08 <= kpis["effective_ndcg_at_10"] <= 0.25
    assert kpis["total_gpus"] == 16
    assert kpis["cost_per_1k_lc_usd"] > 0.0

    bd = out["breakdown_ms"]
    assert bd["llm_prefill"] > 0.0
    assert bd["llm_decode"] > 0.0
    assert bd["tool_gr"] > 0.0

    # All 6 canvas nodes must carry real telemetry
    nt = out["node_telemetry"]
    assert set(nt.keys()) == {
        "control_plane",
        "small_llm_pool",
        "ann_search",
        "gr_onerec",
        "dlrm_ranker",
        "feed_cache",
    }
    assert nt["small_llm_pool"]["gpus"] == 10
    assert nt["gr_onerec"]["gpus"] == 4
    assert len(out["diagnostics"]) >= 1
    assert "small_llm_pool:" in out["topology_yaml"]


def test_reject_uncalibrated_fake_model() -> None:
    r = client.post(
        "/api/simulate",
        json={
            "blueprint": {"llm_model": "Llama-3-70B-Fake"},
            "workload": {"lc_qps": 4.0, "feed_qps": 20.0, "duration_seconds": 15.0},
        },
    )
    assert r.status_code == 422


def test_compare_endpoint_shows_real_deltas() -> None:
    presets = client.get("/api/presets").json()["presets"]
    # Preset 0: 16-GPU GR+EE2 vs ANN-Only (GR disabled) -> Hit@10 & p99 must improve substantially
    p0 = presets[0]
    wl = dict(p0["workload"])
    wl["duration_seconds"] = 18.0
    wl["warmup_seconds"] = 4.0

    r = client.post(
        "/api/compare",
        json={
            "baseline": p0["compare_blueprint"],
            "candidate": p0["blueprint"],
            "workload": wl,
        },
    )
    assert r.status_code == 200, r.text
    comp = r.json()
    assert comp["deltas"]["effective_hit_at_10_delta_pp"] > 5.0
    assert comp["deltas"]["lc_e2e_p99_delta_pct"] < -15.0


def test_auto_plan_endpoint() -> None:
    r = client.post(
        "/api/auto_plan",
        json={
            "total_gpu_budget": 16,
            "target_lc_qps": 14.0,
            "target_feed_qps": 112.0,
            "llm_model": "Qwen2.5-3B-Instruct",
            "sla_lc_e2e_p99_ms": 6000.0,
            "sla_lc_ttft_p99_ms": 500.0,
            "sla_feed_e2e_p99_ms": 100.0,
            "optimize_for": "utility_weighted_goodput",
            "allow_early_exit": True,
            "duration_seconds": 15.0,
        },
    )
    assert r.status_code == 200, r.text
    ap = r.json()
    assert ap["evaluated_candidates"] >= 10
    assert ap["recommended"] is not None
    assert ap["recommended"]["meets_all_sla"] is True
    assert ap["recommended"]["effective_hit_at_10"] > 0.25
    assert "blueprint" in ap["recommended"]


def test_single_port_spa_serving() -> None:
    r = client.get("/")
    assert r.status_code == 200
    if (STUDIO_DIST_DIR / "index.html").exists():
        assert "text/html" in r.headers.get("content-type", "")
        assert "Rec-Vidur Visual Blueprint Studio" in r.text
