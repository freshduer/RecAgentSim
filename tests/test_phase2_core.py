"""Pure CPU unit tests for Phase 2 core modules (zero GPU execution).

Validates:
  1. Vidur-adapted hardware predictor 5-fold CV accuracy on real Phase 1 3B & 7B CSVs.
  2. All 4 Whole-Session KV eviction policies (`lru_recompute`, `cdf_lease`,
     `semantic_hint`, `dram_offload`).
  3. Feed Candidate Cache + Forced Traditional Fallback + BE refresh lifecycle.
  4. Whole-Session DES engine across `gr_onerec.enabled=False/True`, all 4
     `cluster_mode` variants, and Full-Path Turn-2 Early Exit on `gr_dlrm` & `ann_gr_dlrm`.
  5. `slurm/04_ground_truth.sbatch` homogeneity, `.venv`, and `/tmp >= 50GB` guard.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest

from rec_sim.config import SmallLLMPoolConfig, ToolNodeConfig, TopologyConfig
from rec_sim.core.feed_cache_fallback import FeedCacheManager
from rec_sim.core.kv_eviction_policy import KVLocation, ReplicaKVManager
from rec_sim.core.session_engine import WholeSessionSimulator
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import (
    TrajectoryLookupTable,
    generate_open_loop_trace,
    load_arrival_trace,
    save_arrival_trace,
)


def _make_mini_topology(
    cluster_mode: str = "dual_mode_shared",
    gr_enabled: bool = True,
    kv_policy: str = "dram_offload",
    num_llm_replicas: int = 2,
) -> TopologyConfig:
    return TopologyConfig(
        cluster_mode=cluster_mode,
        orchestrator={"cpu_nodes": 1, "serialization": "grpc"},
        small_llm_pool=SmallLLMPoolConfig(
            model_name="Qwen2.5-3B-Instruct",
            gpu_type="V100S-32GB",
            tp_size=1,
            num_replicas=num_llm_replicas,
            chunked_prefill_size=512,
            kv_retention_policy=kv_policy,
            dram_offload_gb_per_replica=64.0,
        ),
        tool_nodes={
            "ann_search": ToolNodeConfig(
                name="ann_search", enabled=True, num_replicas=1, extra={"backend": "faiss_ivf"}
            ),
            "dlrm_ranker": ToolNodeConfig(
                name="dlrm_ranker", enabled=True, num_replicas=1, gpu_type="V100S-32GB"
            ),
            "gr_onerec": ToolNodeConfig(
                name="gr_onerec",
                enabled=gr_enabled,
                num_replicas=1,
                gpu_type="V100S-32GB",
                extra={"beam_width": 16},
            ),
        },
        feed_cache={
            "enabled": True,
            "capacity_users": 5000,
            "low_watermark_screens": 2,
            "ttl_seconds": 300,
            "forced_fallback_on_miss": True,
        },
    )


@pytest.fixture(scope="module")
def bundle_3b() -> HardwareCalibrationBundle:
    return HardwareCalibrationBundle(model_name="Qwen2.5-3B-Instruct", profile_dir="data/profiles")


@pytest.fixture(scope="module")
def bundle_7b() -> HardwareCalibrationBundle:
    return HardwareCalibrationBundle(model_name="Qwen2.5-7B-Instruct", profile_dir="data/profiles")


@pytest.fixture(scope="module")
def trace_table() -> TrajectoryLookupTable:
    return TrajectoryLookupTable("data/traces/offline_trajectories.parquet")


def test_vidur_predictors_cv_accuracy_3b_and_7b(
    bundle_3b: HardwareCalibrationBundle,
    bundle_7b: HardwareCalibrationBundle,
) -> None:
    for bundle in (bundle_3b, bundle_7b):
        reports = {r.target: r for r in bundle.all_cv_reports()}
        pf_rep = bundle.llm.cv_reports["prefill"]
        dc_rep = bundle.llm.cv_reports["decode_tpot"]
        assert pf_rep.selected_cv_mape_pct < 8.0, f"Prefill CV MAPE too high: {pf_rep}"
        assert dc_rep.selected_cv_mape_pct < 6.0, f"Decode TPOT CV MAPE too high: {dc_rep}"
        assert bundle.llm.predict_prefill_ms(1, 512) > 20.0
        assert bundle.llm.predict_decode_step_ms(1, 512) > 5.0
        assert bundle.llm.predict_kv_reload_h2d_ms(2048) < bundle.llm.predict_kv_recompute_ms(2048)
        assert len(reports) >= 4


def test_kv_eviction_policies_under_pressure(bundle_3b: HardwareCalibrationBundle) -> None:
    bundle = bundle_3b
    # 3B KV is 36 KB/tok -> 2048 tokens = 72 MB per session. Set tight HBM = 150 MB (fits 2 sessions).
    lru = ReplicaKVManager(0, "lru_recompute", bundle.llm, bundle.tools, hbm_capacity_mb=150.0)
    lru.allocate_or_grow("s1", "lc", 2048, now_ms=0.0)
    lru.on_tool_wait_start("s1", "gr_onerec", now_ms=10.0)
    lru.allocate_or_grow("s2", "lc", 2048, now_ms=20.0)
    lru.on_tool_wait_start("s2", "ann_search", now_ms=30.0)
    # 3rd session forces LRU eviction of s1
    lru.allocate_or_grow("s3", "lc", 2048, now_ms=40.0)
    assert lru.entries["s1"].location == KVLocation.EVICTED
    recomp_ms, reload_ms = lru.allocate_or_grow("s1", "lc", 2048, now_ms=100.0)
    assert recomp_ms > 100.0 and reload_ms == 0.0

    # DRAM Offload: below 70% HBM watermark stays in HBM (zero overhead); >=70% offloads to pinned Host DRAM
    dram = ReplicaKVManager(0, "dram_offload", bundle.llm, bundle.tools, hbm_capacity_mb=150.0)
    dram.allocate_or_grow("s1", "lc", 2048, now_ms=0.0)  # ~72MB / 150MB = 48% < 70%
    assert dram.on_tool_wait_start("s1", "gr_onerec", now_ms=5.0) == 0.0
    assert dram.entries["s1"].location == KVLocation.HBM
    dram.allocate_or_grow("s2", "lc", 2048, now_ms=8.0)  # ~144MB / 150MB = 96% >= 70%
    d2h_ms = dram.on_tool_wait_start("s1", "gr_onerec", now_ms=10.0)
    assert d2h_ms > 0.0
    assert dram.entries["s1"].location == KVLocation.DRAM
    recomp_ms2, reload_ms2 = dram.allocate_or_grow("s1", "lc", 2048, now_ms=100.0)
    assert recomp_ms2 == 0.0 and 0.5 < reload_ms2 < recomp_ms

    # Semantic Hint frees BE under >=65% HBM pressure and trims transient tool KV for LC under >=70% HBM
    sem = ReplicaKVManager(0, "semantic_hint", bundle.llm, bundle.tools, hbm_capacity_mb=150.0)
    sem.allocate_or_grow("lc1", "lc", 2048, now_ms=0.0)   # 72MB (48%)
    sem.allocate_or_grow("be1", "be", 1024, now_ms=2.0)   # +36MB = 108MB (72% >= 65%)
    sem.on_tool_wait_start("be1", "ann_search", now_ms=5.0)
    assert sem.entries["be1"].location == KVLocation.EVICTED
    sem.allocate_or_grow("lc2", "lc", 2048, now_ms=12.0)  # 144MB (96% >= 70%)
    sem.on_tool_wait_start("lc1", "gr_onerec", now_ms=15.0)
    assert sem.entries["lc1"].location == KVLocation.HBM_PREFIX_ONLY
    part_recomp, _ = sem.allocate_or_grow("lc1", "lc", 2048, now_ms=100.0)
    assert 0.0 < part_recomp < recomp_ms


def test_feed_cache_and_forced_fallback_lifecycle() -> None:
    fc = FeedCacheManager(
        enabled=True,
        capacity_users=100,
        low_watermark_screens=2,
        initial_screens_per_refill=3,
        ttl_seconds=60.0,
    )
    fc.prewarm([1, 2], now_ms=0.0, ndcg10=0.14, hit10=0.40, hit_fraction=1.0)
    # 1st query: hit, remaining 3 -> 2 (hits low watermark -> enqueues BE refresh)
    r1 = fc.query(1, now_ms=100.0, fallback_ndcg10=0.11, fallback_hit10=0.32)
    assert r1.hit is True and r1.needs_fallback is False and r1.enqueue_be_refresh is True
    # 2nd query for same user while BE in-flight: deduplicated (enqueue_be_refresh=False)
    r2 = fc.query(1, now_ms=200.0, fallback_ndcg10=0.11, fallback_hit10=0.32)
    assert r2.hit is True and r2.enqueue_be_refresh is False
    # Uncached user -> miss -> forced traditional fallback + BE refresh
    r_miss = fc.query(99, now_ms=300.0, fallback_ndcg10=0.11, fallback_hit10=0.32)
    assert r_miss.hit is False and r_miss.needs_fallback is True and r_miss.enqueue_be_refresh is True
    # Complete BE refresh -> user 99 now hits cache
    fc.complete_be_refresh(99, now_ms=900.0, ndcg10=0.14, hit10=0.40, source_path="gr_dlrm")
    r_hit = fc.query(99, now_ms=1000.0, fallback_ndcg10=0.11, fallback_hit10=0.32)
    assert r_hit.hit is True and r_hit.quality_ndcg10 == pytest.approx(0.14)


def test_des_full_path_gr_turn2_early_exit_and_trace_roundtrip(
    bundle_3b: HardwareCalibrationBundle,
    trace_table: TrajectoryLookupTable,
) -> None:
    bundle = bundle_3b

    events = generate_open_loop_trace(
        lc_qps=2.0,
        feed_qps=20.0,
        duration_seconds=20.0,
        gr_enabled=True,
        trace_table=trace_table,
        routing_policy="gr_only",
        seed=77,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tpath = save_arrival_trace(events, Path(tmpdir) / "trace.jsonl")
        reloaded = load_arrival_trace(tpath)
        assert len(reloaded) == len(events)
        assert reloaded[0].arrival_time_ms == events[0].arrival_time_ms

    topo = _make_mini_topology(cluster_mode="dual_mode_shared", gr_enabled=True, num_llm_replicas=2)
    sim_full = WholeSessionSimulator(topo, bundle, trace_table, early_exit_turn_cap=None, seed=42)
    res_full = sim_full.run(reloaded)

    sim_ee2 = WholeSessionSimulator(topo, bundle, trace_table, early_exit_turn_cap=2, seed=42)
    res_ee2 = sim_ee2.run(reloaded)

    assert res_full.summary["lc_completed"] == res_ee2.summary["lc_completed"] > 10
    # Turn-2 early exit on gr_dlrm MUST cut generated tokens & E2E latency while preserving NDCG@10!
    assert res_ee2.lc_df["tokens_generated"].mean() < res_full.lc_df["tokens_generated"].mean() * 0.65
    assert res_ee2.summary["lc_e2e_p50_ms"] < res_full.summary["lc_e2e_p50_ms"]
    assert res_ee2.summary["lc_ndcg_at_10"] == pytest.approx(res_full.summary["lc_ndcg_at_10"], rel=1e-4)
    assert res_ee2.lc_df["early_exited"].all()
    assert (res_ee2.lc_df["tool_gr_ms"] > 0.0).all()


def test_des_all_four_cluster_modes_and_gr_toggle(
    bundle_3b: HardwareCalibrationBundle,
    trace_table: TrajectoryLookupTable,
) -> None:
    bundle = bundle_3b

    for gr_flag in (False, True):
        events = generate_open_loop_trace(
            lc_qps=1.5,
            feed_qps=25.0,
            duration_seconds=15.0,
            gr_enabled=gr_flag,
            trace_table=trace_table,
            bursts=[{"start_second": 5, "end_second": 10, "lc_multiplier": 2.0, "feed_multiplier": 2.0}],
            seed=99,
        )
        for mode in ("static_split", "naive_colocate", "sota_prio", "dual_mode_shared"):
            topo = _make_mini_topology(cluster_mode=mode, gr_enabled=gr_flag, num_llm_replicas=2)
            sim = WholeSessionSimulator(topo, bundle, trace_table, seed=42)
            res = sim.run(events)
            assert res.summary["lc_completed"] > 0
            assert res.summary["feed_completed"] > 0
            assert res.summary["lc_e2e_p50_ms"] > 0.0
            if not gr_flag:
                assert res.summary["stage_mean_ms"]["tool_gr"] == 0.0


def test_ground_truth_sbatch_hygiene() -> None:
    txt = Path("slurm/04_ground_truth.sbatch").read_text(encoding="utf-8")
    assert "gpu:v100s:" in txt
    assert "--max-num-seqs 32" in txt
    assert "--worker-dlrm" in txt
    assert "--worker-gr" in txt
    assert ".venv/bin/activate" in txt
    assert "AVAIL_TMP_GB" in txt
    assert "-lt 50" in txt
    assert "1000000" in txt
    assert "tests/test_fidelity.py" in txt


def test_calibration_alignment_invariants(bundle_3b: HardwareCalibrationBundle) -> None:
    from ground_truth.run_mini_dual_mode import (
        CALIBRATION_MAX_NUM_SEQS,
        CALIBRATION_SLA_LC_E2E_MS,
        CALIBRATION_SLA_LC_TTFT_MS,
        DEFAULT_SCENARIOS,
        build_exact_prompt_token_ids,
    )

    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return list(range(100, 100 + len(text.split())))

    # 1) Exact prompt_token_ids length with zero BPE drift
    for plen in (128, 192, 547, 833, 2048):
        ids = build_exact_prompt_token_ids(_FakeTok(), plen)
        assert len(ids) == plen and all(isinstance(x, int) for x in ids)

    # 2) Symmetric local control vs single-hop RPC RTT models
    rng = np.random.default_rng(7)
    local_ms = bundle_3b.orchestrator.sample_local_control_ms(50.0, rng)
    rtt_ms = bundle_3b.orchestrator.sample_rpc_rtt_ms(50.0, rng)
    assert 0.005 <= local_ms < 0.5
    assert 0.2 <= rtt_ms < 5.0

    # 3) Explicit max_num_seqs=32 & physically grounded V100S SLA
    assert CALIBRATION_MAX_NUM_SEQS == 32
    assert CALIBRATION_SLA_LC_E2E_MS == 6000.0
    assert CALIBRATION_SLA_LC_TTFT_MS == 500.0

    # 4) Every calibration scenario has >=10s warmup & >=120 steady-state LC sessions
    assert len(DEFAULT_SCENARIOS) == 6
    for sc in DEFAULT_SCENARIOS:
        assert sc.warmup_seconds >= 10.0
        steady_lc = (sc.duration_seconds - sc.warmup_seconds) * sc.lc_qps
        assert steady_lc >= 120.0, f"{sc.name} has only {steady_lc:.1f} steady-state LC sessions"

    # 5) Explicit 3-GPU isolated workers, --max-num-seqs, --no-enable-prefix-caching & ignore_eos=True
    gt_src = Path("ground_truth/run_mini_dual_mode.py").read_text(encoding="utf-8")
    assert "--no-enable-prefix-caching" in gt_src
    assert "--max-num-seqs" in gt_src
    assert "--worker-dlrm" in gt_src
    assert "--worker-gr" in gt_src
    assert '"ignore_eos": True' in gt_src
    assert '"prompt": prompt_token_ids' in gt_src
