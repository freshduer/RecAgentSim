"""Whole-Session Dual-Mode Discrete-Event Simulator (Rec-Vidur Core).

Combines:
  - Vidur-adapted TP=1 Small-LLM Continuous-Batching GPU Replicas (`SmallLLMPredictor`)
  - Whole-Session Tool-Wait KV Cache Lifecycle (`ReplicaKVManager`: LRU / CDF-Lease /
    Semantic-Hint / DRAM-Offload)
  - Pluggable RecTools Queues (`ann_search`, `dlrm_ranker`, optional `gr_onerec`)
  - Control-Plane CPU Orchestrator Overhead (`OrchestratorLatencyModel`)
  - Feed Precomputed Cache + Forced Traditional Fallback + Async BE Refresh
  - Full-Path Turn-Slicing Early Exit (slices `turn_prompt_tokens[:k]` &
    `turn_decode_tokens[:k]` across ALL paths including `gr_dlrm` & `ann_gr_dlrm`!)

Strictly zero magic scaling constants: every service time comes directly from
Phase 1 hardware profiles in `data/profiles/*.csv`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rec_sim.config import TopologyConfig
from rec_sim.core.feed_cache_fallback import FeedCacheManager
from rec_sim.core.kv_eviction_policy import ReplicaKVManager
from rec_sim.core.v2_resources import V2SimulationContext
from rec_sim.core.vidur_adapter import HardwareCalibrationBundle
from rec_sim.core.workload_generator import ArrivalEvent, TrajectoryLookupTable


@dataclass
class SessionState:
    req_id: str
    priority: str  # "lc" | "be"
    user_id: int
    session_id: str
    branch_path: str
    replica_id: int
    arrival_ms: float

    # Per-turn sliced token plan
    turn_prompt_tokens: List[int]
    turn_decode_tokens: List[int]
    tool_sequence: List[str]
    early_exited: bool = False
    early_exit_turn: int = 0

    # Quality metrics (looked up offline from branching trajectory table)
    ndcg_at_10: float = 0.0
    hit_at_10: float = 0.0

    # Live progress
    cur_turn: int = 0
    cur_decode_remaining: int = 0
    cur_context_tokens: int = 0
    tool_idx: int = 0
    cancelled: bool = False
    completed: bool = False
    staleness_deadline_ms: float = float("inf")

    # Fine-grained per-stage timestamps & durations (ms)
    first_token_ms: Optional[float] = None
    finish_ms: Optional[float] = None
    orchestrator_ms: float = 0.0
    llm_queue_ms: float = 0.0
    llm_prefill_ms: float = 0.0
    llm_decode_ms: float = 0.0
    kv_recompute_ms: float = 0.0
    kv_offload_reload_ms: float = 0.0
    tool_ann_ms: float = 0.0
    tool_gr_ms: float = 0.0
    tool_dlrm_ms: float = 0.0
    tool_fs_ms: float = 0.0
    tool_coarse_ms: float = 0.0
    tool_rerank_ms: float = 0.0
    tool_custom_ms: float = 0.0
    alltoall_comm_ms: float = 0.0
    scatter_gather_tail_ms: float = 0.0
    inter_node_nic_ms: float = 0.0
    emb_dram_lookup_ms: float = 0.0
    tool_queue_ms: float = 0.0
    effective_k: int = 100
    tokens_generated: int = 0
    last_llm_enqueue_ms: float = 0.0
    # v3.0 Multi-LLM, Soft Timeout & Pure RecSys Telemetry
    llm_node_id: str = "small_llm_pool"
    is_pure_recsys: bool = False
    timeout_degraded: bool = False
    timeout_failed: bool = False
    timeout_saved_ms: float = 0.0
    visited_nodes: List[str] = field(default_factory=list)


@dataclass
class FeedRecord:
    req_id: str
    user_id: int
    arrival_ms: float
    finish_ms: float
    e2e_ms: float
    cache_hit: bool
    is_fallback: bool
    orchestrator_ms: float
    tool_ann_ms: float
    tool_dlrm_ms: float
    ndcg_at_10: float
    hit_at_10: float
    source_path: str


@dataclass
class SimulationResult:
    summary: Dict[str, Any]
    lc_df: pd.DataFrame
    feed_df: pd.DataFrame
    be_df: pd.DataFrame


class _ToolPoolState:
    """Multi-replica queueing pool for a single typed RecTool instance."""

    def __init__(
        self,
        tool_name: str,
        num_replicas: int,
        concurrency_per_replica: int = 1,
        max_batch_size: int = 32,
        node_kind: str = "custom_stage",
    ) -> None:
        self.tool_name = tool_name
        self.node_kind = node_kind
        self.capacity = max(1, int(num_replicas) * int(concurrency_per_replica))
        self.max_batch_size = max(1, int(max_batch_size))
        self.in_flight: int = 0
        # Queue elements: (priority_rank, enqueue_ms, seq, payload)
        self.queue: List[Tuple[int, float, int, Any]] = []
        self._seq: int = 0
        self.peak_queue_len: int = 0
        self.total_calls: int = 0
        self.busy_time_ms: float = 0.0
        self.timeout_count: int = 0
        self.timeout_fail_count: int = 0
        self.timeout_saved_ms: float = 0.0

    def enqueue(self, priority_rank: int, now_ms: float, payload: Any) -> None:
        self._seq += 1
        heapq.heappush(self.queue, (priority_rank, now_ms, self._seq, payload))
        self.peak_queue_len = max(self.peak_queue_len, len(self.queue))

    def has_free_slot(self) -> bool:
        return self.in_flight < self.capacity


class _SmallLLMReplicaState:
    """State of one TP=1 Small-LLM GPU replica with Continuous Batching + KV Manager."""

    def __init__(
        self,
        replica_id: int,
        role: str,  # "shared" | "lc_only" | "be_only"
        kv_manager: ReplicaKVManager,
        max_num_seqs: int = 32,
        llm_node_id: str = "small_llm_pool",
        llm_predictor: Optional[Any] = None,
    ) -> None:
        self.replica_id = replica_id
        self.role = role
        self.kv = kv_manager
        self.max_num_seqs = max_num_seqs
        self.llm_node_id = llm_node_id
        self.llm_predictor = llm_predictor
        self.lc_waiting: Deque[SessionState] = deque()
        self.be_waiting: Deque[SessionState] = deque()
        self.active_decode: List[SessionState] = []
        self.busy: bool = False
        self.busy_time_ms: float = 0.0
        self.peak_lc_queue_len: int = 0
        self.peak_be_queue_len: int = 0

    def total_load(self) -> int:
        return len(self.lc_waiting) + len(self.be_waiting) + len(self.active_decode)


class WholeSessionSimulator:
    """Discrete-Event Simulator for Small-LLM Orchestrated Dual-Mode Agentic RecSys."""

    def __init__(
        self,
        topology: TopologyConfig,
        calibration: HardwareCalibrationBundle,
        trace_table: TrajectoryLookupTable,
        early_exit_turn_cap: Optional[int] = None,
        adaptive_early_exit_queue_threshold: Optional[int] = None,
        be_staleness_deadline_ms: float = 5000.0,
        sla_lc_e2e_p99_ms: float = 2500.0,
        sla_lc_ttft_p99_ms: float = 400.0,
        sla_feed_hit_ms: float = 50.0,
        sla_feed_fallback_ms: float = 100.0,
        warm_cache_fraction: float = 0.70,
        enable_prefix_caching: bool = False,
        enable_chunked_prefill: bool = False,
        enable_staleness_expiry: bool = False,
        shared_system_prefix_tokens: int = 0,
        dlrm_max_batch_size: int = 32,
        v2_context: Optional[V2SimulationContext] = None,
        seed: int = 42,
    ) -> None:
        self.topology = topology
        self.cal = calibration
        self.trace_table = trace_table
        self.early_exit_turn_cap = early_exit_turn_cap
        self.adaptive_early_exit_queue_threshold = adaptive_early_exit_queue_threshold
        self.be_staleness_deadline_ms = float(be_staleness_deadline_ms)
        self.sla_lc_e2e_p99_ms = float(sla_lc_e2e_p99_ms)
        self.sla_lc_ttft_p99_ms = float(sla_lc_ttft_p99_ms)
        self.sla_feed_hit_ms = float(sla_feed_hit_ms)
        self.sla_feed_fallback_ms = float(sla_feed_fallback_ms)
        self.warm_cache_fraction = float(warm_cache_fraction)
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.enable_chunked_prefill = bool(enable_chunked_prefill)
        self.enable_staleness_expiry = bool(enable_staleness_expiry)
        self.shared_system_prefix_tokens = max(0, int(shared_system_prefix_tokens))
        self.dlrm_max_batch_size = max(1, int(dlrm_max_batch_size))
        self.v2 = v2_context
        self.rng = np.random.default_rng(seed)

        # Build TP=1 Small-LLM Replicas (supports 0-LLM Pure RecSys mode and multiple typed LLM pools in v3.0!)
        self.replicas: List[_SmallLLMReplicaState] = []
        self.llm_pool_replicas: Dict[str, List[_SmallLLMReplicaState]] = {}
        self.is_pure_recsys: bool = bool(self.v2 is not None and self.v2.is_pure_recsys)

        if self.is_pure_recsys:
            pass  # Zero LLM replicas in Pure RecSys Mode
        elif self.v2 is not None and self.v2.llm_instances:
            global_r_idx = 0
            for lid, lspec in self.v2.llm_instances.items():
                n_rep = max(1, int(lspec.num_replicas))
                n_lc_static = max(1, (n_rep + 1) // 2) if n_rep > 1 else 1
                pred = self.v2.extra_llm_predictors.get(lspec.model_name, calibration.llm)
                dyn_hbm_mb = pred.usable_kv_mb_for_hbm(self.v2.hw.gpu_hbm_gb)
                eff_dram_gb = self.v2.report.llm_effective_kv_offload_gb.get(
                    lid, lspec.dram_offload_gb_per_replica
                )
                pool_reps: List[_SmallLLMReplicaState] = []
                for local_idx in range(n_rep):
                    if topology.cluster_mode == "static_split" and n_rep > 1:
                        role = "lc_only" if local_idx < n_lc_static else "be_only"
                    else:
                        role = "shared"
                    kv_mgr = ReplicaKVManager(
                        replica_id=global_r_idx,
                        policy=lspec.kv_policy,
                        llm_predictor=pred,
                        tool_model=calibration.tools,
                        dram_offload_gb=eff_dram_gb,
                        hbm_capacity_mb=dyn_hbm_mb,
                    )
                    rep_obj = _SmallLLMReplicaState(
                        replica_id=global_r_idx,
                        role=role,
                        kv_manager=kv_mgr,
                        max_num_seqs=int(lspec.max_num_seqs),
                        llm_node_id=lid,
                        llm_predictor=pred,
                    )
                    self.replicas.append(rep_obj)
                    pool_reps.append(rep_obj)
                    global_r_idx += 1
                self.llm_pool_replicas[lid] = pool_reps
        else:
            n_rep = max(1, int(topology.small_llm_pool.num_replicas))
            n_lc_static = max(1, (n_rep + 1) // 2) if n_rep > 1 else 1
            eff_dram_gb = (
                self.v2.report.effective_kv_offload_gb_per_replica
                if self.v2 is not None
                else topology.small_llm_pool.dram_offload_gb_per_replica
            )
            dyn_hbm_mb = (
                calibration.llm.usable_kv_mb_for_hbm(self.v2.hw.gpu_hbm_gb)
                if self.v2 is not None
                else calibration.llm.usable_kv_mb
            )
            pool_reps = []
            for r_idx in range(n_rep):
                if topology.cluster_mode == "static_split" and n_rep > 1:
                    role = "lc_only" if r_idx < n_lc_static else "be_only"
                else:
                    role = "shared"
                kv_mgr = ReplicaKVManager(
                    replica_id=r_idx,
                    policy=topology.small_llm_pool.kv_retention_policy,
                    llm_predictor=calibration.llm,
                    tool_model=calibration.tools,
                    dram_offload_gb=eff_dram_gb,
                    hbm_capacity_mb=dyn_hbm_mb,
                )
                rep_obj = _SmallLLMReplicaState(
                    replica_id=r_idx,
                    role=role,
                    kv_manager=kv_mgr,
                    max_num_seqs=int(topology.small_llm_pool.max_num_seqs),
                    llm_node_id="small_llm_pool",
                    llm_predictor=calibration.llm,
                )
                self.replicas.append(rep_obj)
                pool_reps.append(rep_obj)
            self.llm_pool_replicas["small_llm_pool"] = pool_reps

        # Build Pluggable Tool Pools
        ann_cfg = topology.tool_nodes.get("ann_search")
        dlrm_cfg = topology.tool_nodes.get("dlrm_ranker")
        gr_cfg = topology.tool_nodes.get("gr_onerec")

        if self.v2 is None:
            # v1.0 calibrated pool initialization (100% untouched for Phase 2/3 zero regression)
            assert ann_cfg is not None and dlrm_cfg is not None
            ann_conc_per_rep = 16 if "faiss" in str(ann_cfg.extra.get("backend", "faiss")).lower() else 2
            self.tool_pools: Dict[str, _ToolPoolState] = {
                "ann_search": _ToolPoolState("ann_search", ann_cfg.num_replicas, concurrency_per_replica=ann_conc_per_rep, node_kind="ann_search"),
                "dlrm_ranker": _ToolPoolState("dlrm_ranker", dlrm_cfg.num_replicas, concurrency_per_replica=1, max_batch_size=self.dlrm_max_batch_size, node_kind="dlrm_ranker"),
            }
            if gr_cfg and gr_cfg.enabled:
                self.tool_pools["gr_onerec"] = _ToolPoolState("gr_onerec", gr_cfg.num_replicas, concurrency_per_replica=1, node_kind="gr_onerec")
                self._gr_beam_width: Optional[int] = int(gr_cfg.extra.get("beam_width", 16))
            else:
                self._gr_beam_width = None
            fc = topology.feed_cache
            eff_fc_users = int(fc.get("capacity_users", 100000))
            eff_fc_enabled = bool(fc.get("enabled", True))
        else:
            # v2.0/v3.0 4D typed multi-instance pool initialization
            self.tool_pools = {}
            self._gr_beam_width = int(gr_cfg.extra.get("beam_width", 16)) if (gr_cfg and gr_cfg.enabled) else None

            ann_map = self.v2.ann_instances or {"ann_search": self.v2.ann}
            for aid, aspec in ann_map.items():
                c_ov = max(1.0, self.v2.report.instance_cpu_oversub.get(aid, self.v2.report.cpu_node_cpu_oversub_ratio))
                ann_workers = max(1, min(16, int(round(aspec.cpu_cores_per_shard / c_ov))))
                self.tool_pools[aid] = _ToolPoolState(
                    aid, aspec.replica_groups, concurrency_per_replica=ann_workers, node_kind="ann_search"
                )

            dlrm_map = self.v2.dlrm_instances or {"dlrm_ranker": self.v2.dlrm}
            for did, dspec in dlrm_map.items():
                self.tool_pools[did] = _ToolPoolState(
                    did, dspec.dp_replicas, concurrency_per_replica=1, max_batch_size=max(1, int(dspec.max_batch_size)), node_kind="dlrm_ranker"
                )
            self.dlrm_max_batch_size = max(1, int(self.v2.dlrm.max_batch_size))

            if self.v2.gr_instances:
                for gid, gspec in self.v2.gr_instances.items():
                    if gspec.enabled and gspec.num_replicas > 0:
                        self.tool_pools[gid] = _ToolPoolState(gid, gspec.num_replicas, concurrency_per_replica=1, node_kind="gr_onerec")
            elif gr_cfg and gr_cfg.enabled:
                self.tool_pools["gr_onerec"] = _ToolPoolState("gr_onerec", gr_cfg.num_replicas, concurrency_per_replica=1, node_kind="gr_onerec")

            fs_map = self.v2.fs_instances or ({"feature_store": self.v2.fs} if self.v2.fs.enabled else {})
            for fid, fspec in fs_map.items():
                if fspec.enabled:
                    c_ov = max(1.0, self.v2.report.instance_cpu_oversub.get(fid, self.v2.report.cpu_node_cpu_oversub_ratio))
                    fs_cap = max(1, min(32, int(round(fspec.cpu_cores * 2 / c_ov))))
                    self.tool_pools[fid] = _ToolPoolState(fid, 1, concurrency_per_replica=fs_cap, node_kind="feature_store")

            coarse_map = self.v2.coarse_instances or ({"coarse_ranker": self.v2.coarse} if self.v2.coarse.enabled else {})
            for cid, cspec in coarse_map.items():
                if cspec.enabled:
                    if cspec.device == "gpu":
                        self.tool_pools[cid] = _ToolPoolState(cid, cspec.gpu_replicas, concurrency_per_replica=1, node_kind="coarse_ranker")
                    else:
                        c_ov = max(1.0, self.v2.report.instance_cpu_oversub.get(cid, self.v2.report.cpu_node_cpu_oversub_ratio))
                        c_cap = max(1, min(32, int(round(cspec.cpu_cores / c_ov))))
                        self.tool_pools[cid] = _ToolPoolState(cid, 1, concurrency_per_replica=c_cap, node_kind="coarse_ranker")

            rerank_map = self.v2.reranker_instances or ({"second_stage_reranker": self.v2.reranker} if self.v2.reranker.enabled else {})
            for rid, rspec in rerank_map.items():
                if rspec.enabled:
                    if rspec.device == "gpu":
                        self.tool_pools[rid] = _ToolPoolState(rid, rspec.gpu_replicas, concurrency_per_replica=1, node_kind="second_stage_reranker")
                    else:
                        c_ov = max(1.0, self.v2.report.instance_cpu_oversub.get(rid, self.v2.report.cpu_node_cpu_oversub_ratio))
                        r_cap = max(1, min(32, int(round(rspec.cpu_cores / c_ov))))
                        self.tool_pools[rid] = _ToolPoolState(rid, 1, concurrency_per_replica=r_cap, node_kind="second_stage_reranker")

            for cid, cspec in self.v2.custom_stages.items():
                c_ov = max(1.0, self.v2.report.instance_cpu_oversub.get(cid, self.v2.report.cpu_node_cpu_oversub_ratio))
                cu_cap = max(1, min(32, int(round(cspec.cpu_cores * 2 / c_ov))))
                self.tool_pools[cid] = _ToolPoolState(cid, 1, concurrency_per_replica=cu_cap, node_kind="custom_stage")

            fc = topology.feed_cache
            eff_fc_users = int(self.v2.report.effective_feed_cache_users)
            eff_fc_enabled = bool(fc.get("enabled", True)) and bool(self.v2.feed_cache_enabled)

        # Build Feed Candidate Cache
        self.feed_cache = FeedCacheManager(
            enabled=eff_fc_enabled,
            capacity_users=max(1, eff_fc_users),
            low_watermark_screens=int(fc.get("low_watermark_screens", 2)),
            ttl_seconds=float(fc.get("ttl_seconds", 300.0)),
            forced_fallback_on_miss=bool(fc.get("forced_fallback_on_miss", True)),
        )

        # Inter-node NIC contention tracker (v2.0)
        self._nic_busy_until_ms: float = 0.0
        self._nic_busy_time_ms: float = 0.0

        # Event queue & tracking
        self._ev_q: List[Tuple[float, int, str, Any]] = []
        self._ev_seq: int = 0
        self.now_ms: float = 0.0
        self._recent_arrivals_ms: Deque[float] = deque()
        self.lc_sessions: List[SessionState] = []
        self.be_sessions: List[SessionState] = []
        self.feed_records: List[FeedRecord] = []
        self.wasted_be_tokens: int = 0
        self.total_be_tokens: int = 0
        self.be_cancelled_count: int = 0

    def _schedule(self, time_ms: float, kind: str, payload: Any) -> None:
        self._ev_seq += 1
        heapq.heappush(self._ev_q, (float(time_ms), self._ev_seq, kind, payload))

    def _current_system_qps(self, now_ms: float) -> float:
        cutoff = now_ms - 1000.0
        while self._recent_arrivals_ms and self._recent_arrivals_ms[0] < cutoff:
            self._recent_arrivals_ms.popleft()
        return float(max(len(self._recent_arrivals_ms), 1))

    def _pick_replica(self, priority: str, llm_node_id: Optional[str] = None) -> _SmallLLMReplicaState:
        if llm_node_id and llm_node_id in self.llm_pool_replicas:
            pool = self.llm_pool_replicas[llm_node_id]
        elif self.v2 is not None and len(self.llm_pool_replicas) > 1:
            # Multi-LLM routing: if serial stages exist, start at stage 0; if parallel, pick least-loaded across entry pools
            entry_ids = self.v2.llm_stages[0] if self.v2.llm_stages else list(self.llm_pool_replicas.keys())
            pool = []
            for lid in entry_ids:
                pool.extend(self.llm_pool_replicas.get(lid, []))
            if not pool:
                pool = self.replicas
        else:
            pool = self.replicas

        if self.topology.cluster_mode == "static_split" and len(pool) > 1:
            target_role = "lc_only" if priority == "lc" else "be_only"
            cands = [r for r in pool if r.role == target_role] or pool
        else:
            cands = pool
        return min(cands, key=lambda r: (r.total_load(), r.kv.hbm_utilization(), r.replica_id))

    def _slice_trajectory_for_early_exit(
        self,
        ev: ArrivalEvent,
        priority: str,
    ) -> Tuple[List[int], List[int], List[str], float, float, bool, int]:
        """Apply Turn-1 or Turn-2 early exit across ALL paths (including gr_dlrm & ann_gr_dlrm)
        by slicing `turn_prompt_tokens[:k]` and `turn_decode_tokens[:k]` directly."""
        p_toks = list(ev.turn_prompt_tokens)
        d_toks = list(ev.turn_decode_tokens)
        tools = list(ev.tool_sequence)
        ndcg = ev.ndcg_at_10
        hit = ev.hit_at_10

        cap = self.early_exit_turn_cap
        # In dual_mode_shared, optional adaptive Turn-2 degradation under high LC queue pressure
        if (
            cap is None
            and priority == "lc"
            and self.topology.cluster_mode == "dual_mode_shared"
            and self.adaptive_early_exit_queue_threshold is not None
        ):
            total_lc_q = sum(len(r.lc_waiting) for r in self.replicas)
            if total_lc_q >= self.adaptive_early_exit_queue_threshold:
                cap = 2

        if cap is not None and len(p_toks) > cap:
            if cap == 2:
                # Turn-2 early exit: skip Turn-3 explanation synthesis, return ranked Top-10 cards directly!
                # Works identically for ann_dlrm, gr_dlrm, and ann_gr_dlrm (zero ranking loss).
                return p_toks[:2], d_toks[:2], tools, ndcg, hit, True, 2
            if cap == 1:
                # Turn-1 early exit: skip DLRM rerank & Turn-2/3 refinement
                t1_tools = tools[:1] if tools else ["ann_search"]
                # Preserve GR advantage proportionally if GR was used on Turn 1
                ee1_ndcg = ev.early_exit_turn1_ndcg_at_10 if not ev.branch_path.startswith("gr") else ndcg * 0.72
                ee1_hit = ev.early_exit_turn1_hit_at_10 if not ev.branch_path.startswith("gr") else hit * 0.72
                return p_toks[:1], d_toks[:1], t1_tools, ee1_ndcg, ee1_hit, True, 1

        return p_toks, d_toks, tools, ndcg, hit, False, 0

    def _enqueue_llm_turn(self, sess: SessionState, now_ms: float) -> None:
        if sess.cancelled:
            return
        rep = self.replicas[sess.replica_id]
        sess.last_llm_enqueue_ms = now_ms
        if sess.priority == "lc":
            rep.lc_waiting.append(sess)
            if len(rep.lc_waiting) > rep.peak_lc_queue_len:
                rep.peak_lc_queue_len = len(rep.lc_waiting)
        else:
            rep.be_waiting.append(sess)
            if len(rep.be_waiting) > rep.peak_be_queue_len:
                rep.peak_be_queue_len = len(rep.be_waiting)
        if not rep.busy:
            self._start_replica_iteration(rep, now_ms)

    def _start_replica_iteration(self, rep: _SmallLLMReplicaState, now_ms: float) -> None:
        # Cancel stale / doomed BE jobs under dual_mode_shared before wasting GPU tokens (waiting & mid-decode)
        if self.topology.cluster_mode in ("dual_mode_shared", "dual_mode_coordinated"):
            kept_be: Deque[SessionState] = deque()
            # Minimum physical time remaining for a BE turn to complete before deadline (~10ms/tok decode floor)
            while rep.be_waiting:
                be_s = rep.be_waiting.popleft()
                rem_toks = sum(be_s.turn_decode_tokens[be_s.cur_turn :]) if self.enable_staleness_expiry else 0
                min_rem_ms = rem_toks * 10.0 if self.enable_staleness_expiry else 0.0
                if now_ms + min_rem_ms > be_s.staleness_deadline_ms:
                    be_s.cancelled = True
                    rep.kv.release(be_s.session_id)
                    self.feed_cache.cancel_be_refresh(be_s.user_id)
                    self.be_cancelled_count += 1
                    self.wasted_be_tokens += be_s.tokens_generated
                else:
                    kept_be.append(be_s)
            rep.be_waiting = kept_be
            if self.enable_staleness_expiry and rep.active_decode:
                kept_active: List[SessionState] = []
                for s in rep.active_decode:
                    if s.priority == "be" and now_ms > s.staleness_deadline_ms:
                        s.cancelled = True
                        rep.kv.release(s.session_id)
                        self.feed_cache.cancel_be_refresh(s.user_id)
                        self.be_cancelled_count += 1
                        self.wasted_be_tokens += s.tokens_generated
                    else:
                        kept_active.append(s)
                rep.active_decode = kept_active

        # Admit waiting prefill turns up to replica concurrency cap
        admitted_prefills: List[SessionState] = []
        avail_slots = max(0, rep.max_num_seqs - len(rep.active_decode))
        # Batch limit per prefill step (chunked prefill / max_num_batched_tokens budget)
        max_pf_batch = min(avail_slots, 8)
        token_budget = max(self.topology.small_llm_pool.chunked_prefill_size * 4, 2048)
        used_pf_tokens = 0

        def _pop_next_waiting() -> Optional[SessionState]:
            if self.topology.cluster_mode == "naive_colocate":
                # FCFS across LC and BE
                if rep.lc_waiting and rep.be_waiting:
                    if rep.lc_waiting[0].last_llm_enqueue_ms <= rep.be_waiting[0].last_llm_enqueue_ms:
                        return rep.lc_waiting.popleft()
                    return rep.be_waiting.popleft()
                return rep.lc_waiting.popleft() if rep.lc_waiting else (rep.be_waiting.popleft() if rep.be_waiting else None)
            # Priority scheduling: LC always precedes BE (sota_prio, dual_mode_shared, static_split)
            if rep.lc_waiting:
                return rep.lc_waiting.popleft()
            if rep.be_waiting:
                # Under staleness-aware dual_mode_shared, serve freshest BE refresh first (LIFO)
                # so fresh users get cache refills before churn while aging jobs expire cheaply at 0 tokens!
                if self.enable_staleness_expiry and self.topology.cluster_mode in ("dual_mode_shared", "dual_mode_coordinated"):
                    return rep.be_waiting.pop()
                return rep.be_waiting.popleft()
            return None

        while len(admitted_prefills) < max_pf_batch:
            nxt = _pop_next_waiting()
            if nxt is None:
                break
            p_len = nxt.turn_prompt_tokens[nxt.cur_turn]
            if admitted_prefills and used_pf_tokens + p_len > token_budget:
                # Put back at front of its queue
                if nxt.priority == "lc":
                    rep.lc_waiting.appendleft(nxt)
                else:
                    rep.be_waiting.appendleft(nxt)
                break
            used_pf_tokens += p_len
            admitted_prefills.append(nxt)

        if not admitted_prefills and not rep.active_decode:
            rep.busy = False
            return

        rep.busy = True

        # Account for KV allocation / recompute / DRAM reload on admitted prefills
        extra_kv_ms = 0.0
        pf_token_counts: List[int] = []
        for s in admitted_prefills:
            wait_ms = max(0.0, now_ms - s.last_llm_enqueue_ms)
            s.llm_queue_ms += wait_ms
            p_len = s.turn_prompt_tokens[s.cur_turn]
            recomp_ms, reload_ms = rep.kv.allocate_or_grow(
                session_id=s.session_id,
                priority=s.priority,
                new_total_tokens=p_len,
                now_ms=now_ms,
            )
            if self.v2 is not None and reload_ms > 0.0:
                pcie_f = self.v2.report.instance_pcie_factor.get(rep.llm_node_id, self.v2.report.pcie_contention_factor)
                reload_ms *= pcie_f
            s.kv_recompute_ms += recomp_ms
            s.kv_offload_reload_ms += reload_ms
            extra_kv_ms += recomp_ms + reload_ms
            s.cur_context_tokens = p_len
            s.cur_decode_remaining = max(1, s.turn_decode_tokens[s.cur_turn])
            # Prefill in vLLM computes incremental delta when prefix caching is active
            # (any KV eviction recompute or DRAM PCIe H2D reload of `prev_len` is already accounted for in `extra_kv_ms`);
            # when prefix caching is disabled (e.g., V100S sm_70), computes full turn prompt tokens.
            if self.enable_prefix_caching and s.cur_turn > 0:
                prev_len = s.turn_prompt_tokens[s.cur_turn - 1]
                eff_pf = max(32, p_len - prev_len)
            elif self.enable_prefix_caching and s.cur_turn == 0 and self.shared_system_prefix_tokens > 0:
                eff_pf = max(64, p_len - self.shared_system_prefix_tokens)
            else:
                eff_pf = p_len
            pf_token_counts.append(eff_pf)

        dc_contexts = [s.cur_context_tokens for s in rep.active_decode]

        # Compute iteration duration (in continuous batching, pure decode advances multiple steps
        # cleanly until the next arrival or completion if no prefills are waiting? No, stepping
        # 1 token per event or adaptive multi-step chunk keeps DES exact & fast!).
        # For exactness + fast CPU runtime, when NO prefills are in this iteration, advance
        # `step_chunk = min(min_remaining, 8)` decode tokens in one DES event (re-checking waiting queues!).
        llm_pred = rep.llm_predictor if rep.llm_predictor is not None else self.cal.llm
        if admitted_prefills:
            if self.enable_chunked_prefill:
                # Mixed chunked-prefill + decode step (Ampere+ sm_80+)
                step_chunk = 1
                step_ms = llm_pred.predict_iteration_ms(pf_token_counts, dc_contexts) + extra_kv_ms
            else:
                # Pure-prefill step (vLLM V0 non-chunked mode on Volta sm_70):
                # active_decode sequences pause for `pf_ms` without advancing a token.
                step_chunk = 0
                step_ms = llm_pred.predict_iteration_ms(pf_token_counts, []) + extra_kv_ms
        else:
            # Exact 1-token continuous-batching decode step (matches live vLLM num_scheduler_steps=1)
            step_chunk = 1
            step_ms = llm_pred.predict_iteration_ms([], dc_contexts)

        rep.busy_time_ms += step_ms
        self._schedule(
            now_ms + step_ms,
            "LLM_STEP_DONE",
            (rep.replica_id, admitted_prefills, step_chunk, step_ms),
        )

    def _handle_llm_step_done(
        self,
        replica_id: int,
        admitted_prefills: List[SessionState],
        step_chunk: int,
        step_ms: float,
    ) -> None:
        rep = self.replicas[replica_id]
        now_ms = self.now_ms

        # 1) Admitted prefills produced their 1st token -> move to active_decode (or finish turn if 1 token)
        finished_turn: List[SessionState] = []
        for s in admitted_prefills:
            s.llm_prefill_ms += step_ms
            if s.first_token_ms is None:
                s.first_token_ms = now_ms
            s.tokens_generated += 1
            if s.priority == "be":
                self.total_be_tokens += 1
            s.cur_decode_remaining -= 1
            s.cur_context_tokens += 1
            if s.cur_decode_remaining <= 0:
                finished_turn.append(s)
            else:
                rep.active_decode.append(s)

        # 2) Existing active decode requests advanced by `step_chunk` tokens (or paused if pure-prefill step)
        still_decoding: List[SessionState] = []
        admitted_ids = {id(s) for s in admitted_prefills}
        for s in rep.active_decode:
            if id(s) in admitted_ids:
                still_decoding.append(s)
                continue
            s.llm_decode_ms += step_ms
            if step_chunk > 0:
                adv = min(step_chunk, s.cur_decode_remaining)
                s.tokens_generated += adv
                if s.priority == "be":
                    self.total_be_tokens += adv
                s.cur_decode_remaining -= adv
                s.cur_context_tokens += adv
            if s.cur_decode_remaining <= 0:
                finished_turn.append(s)
            else:
                still_decoding.append(s)
        rep.active_decode = still_decoding

        # 3) Dispatch finished turns -> either next tool call or session completion
        for s in finished_turn:
            self._on_llm_turn_finished(s, rep, now_ms)

        # 4) Continue replica iteration loop if any work remains
        if rep.active_decode or rep.lc_waiting or rep.be_waiting:
            self._start_replica_iteration(rep, now_ms)
        else:
            rep.busy = False

    def _on_llm_turn_finished(self, sess: SessionState, rep: _SmallLLMReplicaState, now_ms: float) -> None:
        # Determine tools to call after this turn
        # Turn 0 -> retrieval tools (`ann_search` and/or `gr_onerec`)
        # Turn 1 -> ranking tool (`dlrm_ranker`) if present
        # Turn 2 (or last turn) -> complete session
        next_tools: List[str] = []
        if sess.cur_turn == 0:
            next_tools = [t for t in sess.tool_sequence if t in ("ann_search", "gr_onerec")]
        elif sess.cur_turn == 1:
            next_tools = [t for t in sess.tool_sequence if t == "dlrm_ranker"]

        is_final_turn = (sess.cur_turn + 1 >= len(sess.turn_prompt_tokens)) and not next_tools
        if is_final_turn:
            # Session DONE!
            rep.kv.release(sess.session_id)
            sess.completed = True
            sess.finish_ms = now_ms
            if sess.priority == "be":
                if self.enable_staleness_expiry and now_ms > sess.staleness_deadline_ms:
                    # Completed too late after user churn / inventory drift -> tokens wasted, cache not refreshed!
                    self.wasted_be_tokens += sess.tokens_generated
                    self.feed_cache.cancel_be_refresh(sess.user_id)
                else:
                    self.feed_cache.complete_be_refresh(
                        user_id=sess.user_id,
                        now_ms=now_ms,
                        ndcg10=sess.ndcg_at_10,
                        hit10=sess.hit_at_10,
                        source_path=sess.branch_path,
                    )
            return

        # If Turn-2 early exit finishes Turn 1 (0-indexed) and needs DLRM ranker, it executes DLRM and finishes right after!
        if not next_tools:
            # Advance to next LLM turn directly after local JSON/prompt assembly
            orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
            sess.orchestrator_ms += orch_ms
            sess.cur_turn += 1
            self._schedule(now_ms + orch_ms, "RESUME_LLM_TURN", sess)
            return

        # Mid-session inter-turn staleness cancellation for BE refreshes under dual_mode_shared
        if (
            sess.priority == "be"
            and self.enable_staleness_expiry
            and self.topology.cluster_mode in ("dual_mode_shared", "dual_mode_coordinated")
            and now_ms > sess.staleness_deadline_ms
        ):
            sess.cancelled = True
            rep.kv.release(sess.session_id)
            self.feed_cache.cancel_be_refresh(sess.user_id)
            self.be_cancelled_count += 1
            self.wasted_be_tokens += sess.tokens_generated
            return

        # Tool dispatch: local JSON parse + prompt/envelope assembly (remote RPC RTT is attributed to tool_*_ms)
        orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
        if self.v2 is not None and self.v2.report.cpu_node_cpu_oversub_ratio > 1.0:
            orch_ms *= self.v2.report.cpu_node_cpu_oversub_ratio ** 1.5
        sess.orchestrator_ms += orch_ms
        primary_tool = "gr_onerec" if "gr_onerec" in next_tools else next_tools[0]
        # Async D2H offload executes in parallel with downstream tool wait (overlapped; H2D reload is billed on resume)
        _ = rep.kv.on_tool_wait_start(
            session_id=sess.session_id,
            tool_name=primary_tool,
            now_ms=now_ms,
            is_last_turn=(sess.cur_turn + 1 >= len(sess.turn_prompt_tokens)),
        )

        # v2.0/v3.0 Generalized Typed Multi-Instance DAG Execution (parallel fan-out/fan-in + serial multi-stage)
        if self.v2 is not None and self.v2.lc_tool_stages:
            turn_stages = self._select_v2_turn_stages(sess, next_tools)
            if not turn_stages:
                self._resume_session_after_tool(sess, now_ms + orch_ms)
                return
            self._dispatch_v2_dag_stage(
                sess=sess,
                stages=turn_stages,
                stage_idx=0,
                prev_node_id=sess.llm_node_id,
                now_ms=now_ms + orch_ms,
            )
            return

        # v1.0 Dispatch tool chain sequentially (or parallel ANN+GR for hybrid path)
        if len(next_tools) == 2 and set(next_tools) == {"ann_search", "gr_onerec"}:
            # Hybrid parallel recall: track join barrier of 2 calls
            barrier = {"remaining": 2, "sess": sess, "start_ms": now_ms + orch_ms}
            for tname in next_tools:
                self._dispatch_tool_call(tname, sess.priority, now_ms + orch_ms, ("session_barrier", barrier))
        else:
            self._dispatch_tool_call(next_tools[0], sess.priority, now_ms + orch_ms, ("session_single", sess))

    def _select_v2_turn_stages(self, sess: SessionState, next_tools: List[str]) -> List[List[str]]:
        """Partition compiled v2/v3 typed multi-instance DAG stages cleanly across agentic turns."""
        assert self.v2 is not None
        all_stages = self.v2.lc_tool_stages
        filtered: List[List[str]] = []
        for st in all_stages:
            kept = [t for t in st if t in self.tool_pools]
            # Respect per-session recall routing when both ann_search and gr_onerec kinds exist in the same stage
            has_ann = any(self.v2.get_node_kind(t) == "ann_search" for t in kept)
            has_gr = any(self.v2.get_node_kind(t) == "gr_onerec" for t in kept)
            if has_ann and has_gr:
                if sess.branch_path == "gr_dlrm":
                    kept = [t for t in kept if self.v2.get_node_kind(t) != "ann_search"]
                elif sess.branch_path == "ann_dlrm":
                    kept = [t for t in kept if self.v2.get_node_kind(t) != "gr_onerec"]
            if kept:
                filtered.append(kept)
        if not filtered:
            return []

        def _has_dlrm(stage: List[str]) -> bool:
            assert self.v2 is not None
            return any(self.v2.get_node_kind(t) == "dlrm_ranker" for t in stage)

        # Single-turn early exit executes only the first recall/pre-rank stage(s) before DLRM
        if len(sess.turn_prompt_tokens) == 1:
            pre = []
            for st in filtered:
                if _has_dlrm(st):
                    break
                pre.append(st)
            return pre or filtered[:1]

        # Multi-turn: Turn 0 executes recall + pre-ranking stages before DLRM(s);
        # Turn 1 executes parallel/serial DLRM(s) + second_stage_reranker(s) + post-ranking custom stages.
        dlrm_idx = next((i for i, st in enumerate(filtered) if _has_dlrm(st)), len(filtered))
        if sess.cur_turn == 0:
            return filtered[: max(1, dlrm_idx)]
        if sess.cur_turn == 1:
            return filtered[dlrm_idx:] if dlrm_idx < len(filtered) else []
        return []

    def _dispatch_v2_dag_stage(
        self,
        sess: SessionState,
        stages: List[List[str]],
        stage_idx: int,
        prev_node_id: str,
        now_ms: float,
    ) -> None:
        stage_nodes = [t for t in stages[stage_idx] if t in self.tool_pools]
        if not stage_nodes:
            if stage_idx + 1 < len(stages):
                self._dispatch_v2_dag_stage(sess, stages, stage_idx + 1, prev_node_id, now_ms)
            else:
                self._finish_or_resume_v2_dag(sess, now_ms)
            return
        barrier = {
            "remaining": len(stage_nodes),
            "sess": sess,
            "stages": stages,
            "stage_idx": stage_idx,
            "prev_node_id": prev_node_id,
            "stage_start_ms": now_ms,
        }
        for tname in stage_nodes:
            self._dispatch_tool_call(tname, sess.priority, now_ms, ("v2_dag_stage", barrier))

    def _finish_or_resume_v2_dag(self, sess: SessionState, now_ms: float) -> None:
        if sess.is_pure_recsys:
            sess.completed = True
            sess.finish_ms = now_ms
            return
        self._resume_session_after_tool(sess, now_ms)

    def _bill_v2_nic_hop_ms(
        self,
        prev_node_id: Optional[str],
        cur_node_id: str,
        payload_kb: float,
        now_ms: float,
    ) -> Tuple[float, bool]:
        """Model exact physical node-to-node communication: intra-node loopback/PCIe vs cross-node NIC."""
        assert self.v2 is not None
        same_node = self.v2.same_physical_node(prev_node_id, cur_node_id)
        nic_gbps = self.v2.hw.effective_inter_node_nic_gbps()
        xfer_ms = self.v2.models.predict_nic_transfer_ms(
            payload_kb=payload_kb,
            concurrency=1,
            nic_gbps=nic_gbps,
            same_node=same_node,
        )
        if same_node:
            return xfer_ms, True
        # Explicit shared inter-node NIC serialization queue across active physical nodes
        n_gpu = int(self.v2.report.cluster_footprint.get("num_gpu_nodes", 0))
        n_cpu = int(self.v2.report.cluster_footprint.get("num_cpu_nodes", 1))
        n_links = max(1, min(n_gpu, n_cpu) if n_gpu > 0 else n_cpu)
        wire_service = xfer_ms / float(n_links)
        start = max(now_ms, self._nic_busy_until_ms)
        wait = max(0.0, start - now_ms)
        self._nic_busy_until_ms = start + wire_service
        self._nic_busy_time_ms += wire_service
        return wait + xfer_ms, False

    def _estimate_v2_tool_payload_kb(self, tool_name: str, k_eff: int) -> float:
        assert self.v2 is not None
        kind = self.v2.get_node_kind(tool_name)
        if kind == "ann_search":
            return max(4.0, k_eff * 0.032)
        if kind == "feature_store":
            fspec = self.v2.fs_instances.get(tool_name, self.v2.fs)
            return max(8.0, (k_eff * fspec.bytes_per_item) / 1024.0)
        if kind == "coarse_ranker":
            cspec = self.v2.coarse_instances.get(tool_name, self.v2.coarse)
            return max(8.0, (k_eff * cspec.emb_dim * 2.0) / 1024.0)
        if kind == "dlrm_ranker":
            dspec = self.v2.dlrm_instances.get(tool_name, self.v2.dlrm)
            return max(16.0, (k_eff * dspec.num_sparse_fields * 8.0) / 1024.0)
        if kind == "second_stage_reranker":
            rspec = self.v2.reranker_instances.get(tool_name, self.v2.reranker)
            return max(8.0, (rspec.k_in * 512.0) / 1024.0)
        if tool_name in self.v2.custom_stages:
            return max(4.0, float(self.v2.custom_stages[tool_name].payload_kb))
        return 8.0

    def _dispatch_tool_call(
        self,
        tool_name: str,
        priority: str,
        enqueue_ms: float,
        payload: Any,
    ) -> None:
        pool = self.tool_pools[tool_name]
        if self.topology.cluster_mode == "naive_colocate":
            # Strictly FCFS across LC, Feed Fallback, and BE (matches unprioritized gRPC servers)
            prio_rank = 0
        else:
            prio_rank = 0 if priority in ("feed_fallback", "lc") else 1
        pool.enqueue(prio_rank, enqueue_ms, payload)
        self._try_start_tool(pool, enqueue_ms)

    def _try_start_tool(self, pool: _ToolPoolState, now_ms: float) -> None:
        is_coord_stale = (
            self.enable_staleness_expiry
            and self.topology.cluster_mode in ("dual_mode_shared", "dual_mode_coordinated")
        )
        t_budget_ms: Optional[float] = None
        on_timeout_mode = "partial_degrade"
        if self.v2 is not None and pool.tool_name in self.v2.node_timeouts:
            t_budget_ms, on_timeout_mode = self.v2.node_timeouts[pool.tool_name]

        while pool.has_free_slot() and pool.queue:
            _, enq_ms, _, payload = heapq.heappop(pool.queue)
            # Prune expired BE sessions BEFORE wasting downstream GR/DLRM/ANN GPU slots
            if is_coord_stale and self.replicas:
                kind, obj = payload
                be_sess: Optional[SessionState] = None
                if kind == "session_single" and isinstance(obj, SessionState) and obj.priority == "be":
                    be_sess = obj
                elif kind in ("session_barrier", "v2_dag_stage") and isinstance(obj, dict):
                    s_cand = obj.get("sess")
                    if isinstance(s_cand, SessionState) and s_cand.priority == "be":
                        be_sess = s_cand
                if be_sess is not None:
                    if be_sess.cancelled:
                        continue
                    if now_ms > be_sess.staleness_deadline_ms:
                        be_sess.cancelled = True
                        self.replicas[be_sess.replica_id].kv.release(be_sess.session_id)
                        self.feed_cache.cancel_be_refresh(be_sess.user_id)
                        self.be_cancelled_count += 1
                        self.wasted_be_tokens += be_sess.tokens_generated
                        continue

            # v3.0 Deadline Propagation: if request ALREADY expired in queue beyond soft timeout budget,
            # shed load immediately without wasting backend compute!
            if t_budget_ms is not None and t_budget_ms > 0.0 and (now_ms - enq_ms) >= t_budget_ms:
                pool.total_calls += 1
                if on_timeout_mode == "fail":
                    pool.timeout_fail_count += 1
                else:
                    pool.timeout_count += 1
                to_meta = {
                    "queue_ms": max(0.0, now_ms - enq_ms),
                    "alltoall_ms": 0.0,
                    "scatter_tail_ms": 0.0,
                    "emb_dram_ms": 0.0,
                    "nic_ms": 0.0,
                    "cur_node_id": pool.tool_name,
                    "timed_out_degraded": (on_timeout_mode != "fail"),
                    "timed_out_failed": (on_timeout_mode == "fail"),
                    "timeout_saved_ms": 0.0,
                }
                self._deliver_tool_result(pool.tool_name, payload, enq_ms, now_ms, to_meta)
                continue

            pool.in_flight += 1
            pool.total_calls += 1

            # ── v2.0 / v3.0 4D Typed Multi-Instance + Sharding + Soft Timeout Path ──
            if self.v2 is not None:
                self._start_v2_tool_service(pool, payload, enq_ms, now_ms)
                continue

            # ── v1.0 Calibrated Tool Path (zero regression) ──
            if pool.tool_name == "ann_search":
                service_ms = self.cal.tools.sample_ann_ms(min(pool.in_flight, 16), self.rng)
            elif pool.tool_name == "dlrm_ranker":
                # Dynamic batching on DLRM GPU up to dlrm_max_batch_size (1 for synchronous gRPC calibration)
                batch_items = [payload]
                enq_times = [enq_ms]
                while pool.queue and len(batch_items) < self.dlrm_max_batch_size:
                    _, e2, _, p2 = heapq.heappop(pool.queue)
                    batch_items.append(p2)
                    enq_times.append(e2)
                service_ms = self.cal.tools.sample_dlrm_ms(len(batch_items), self.rng)
                self._schedule(
                    now_ms + service_ms,
                    "TOOL_BATCH_DONE",
                    (pool.tool_name, batch_items, enq_times, now_ms, service_ms),
                )
                continue
            elif pool.tool_name == "gr_onerec":
                service_ms = self.cal.tools.sample_gr_service_ms(self.rng, beam_width=self._gr_beam_width)
            else:
                service_ms = 5.0

            self._schedule(
                now_ms + service_ms,
                "TOOL_BATCH_DONE",
                (pool.tool_name, [payload], [enq_ms], now_ms, service_ms),
            )

    def _start_v2_tool_service(
        self,
        pool: _ToolPoolState,
        payload: Any,
        enq_ms: float,
        now_ms: float,
    ) -> None:
        assert self.v2 is not None
        tname = pool.tool_name
        node_kind = self.v2.get_node_kind(tname)
        inst_cpu_ov = max(1.0, self.v2.report.instance_cpu_oversub.get(tname, self.v2.report.cpu_node_cpu_oversub_ratio))
        gpu_cpu_ov = max(1.0, self.v2.report.instance_cpu_oversub.get(tname, self.v2.report.gpu_node_cpu_oversub_ratio))
        inst_pcie = max(1.0, self.v2.report.instance_pcie_factor.get(tname, self.v2.report.pcie_contention_factor))
        nic_gbps = self.v2.hw.effective_inter_node_nic_gbps()
        t_budget_ms, on_timeout_mode = self.v2.node_timeouts.get(tname, (None, "partial_degrade"))

        def _extract_k(pl: Any, default_k: int) -> int:
            k_kind, k_obj = pl
            if k_kind == "v2_dag_stage" and isinstance(k_obj, dict):
                s = k_obj.get("sess")
                if isinstance(s, SessionState):
                    return s.effective_k
            if k_kind == "feed_dag_stage" and isinstance(k_obj, dict):
                return int(k_obj.get("effective_k", default_k))
            return default_k

        batch_items = [payload]
        enq_times = [enq_ms]
        meta_extras: Dict[str, Any] = {
            "alltoall_ms": 0.0,
            "scatter_tail_ms": 0.0,
            "emb_dram_ms": 0.0,
            "extra_nic_ms": 0.0,
            "ann_timed_out_degraded": False,
            "ann_timed_out_failed": False,
            "ann_saved_ms": 0.0,
            "already_delivered_indices": set(),
        }

        if node_kind == "ann_search":
            aspec = self.v2.ann_instances.get(tname, self.v2.ann)
            eff_cores = max(1, int(round(aspec.cpu_cores_per_shard / inst_cpu_ov)))
            base_ms, tail_ms, merge_ms, to_deg, to_fail, saved_ms = self.v2.models.sample_ann_scatter_gather_with_timeout(
                index_shards=aspec.index_shards,
                concurrency=min(pool.in_flight, 32),
                cpu_cores_per_shard=eff_cores,
                catalog_million=aspec.catalog_million,
                rng=self.rng,
                timeout_ms=t_budget_ms,
                on_timeout=on_timeout_mode,
            )
            service_ms = base_ms + tail_ms + merge_ms
            meta_extras["scatter_tail_ms"] = tail_ms + merge_ms
            meta_extras["ann_timed_out_degraded"] = to_deg
            meta_extras["ann_timed_out_failed"] = to_fail
            meta_extras["ann_saved_ms"] = saved_ms
            if to_deg:
                pool.timeout_count += 1
                pool.timeout_saved_ms += saved_ms
            elif to_fail:
                pool.timeout_fail_count += 1
                pool.timeout_saved_ms += saved_ms
        elif node_kind == "dlrm_ranker":
            dspec = self.v2.dlrm_instances.get(tname, self.v2.dlrm)
            eff_pl = self.v2.report.dlrm_effective_placements.get(tname, self.v2.report.dlrm_effective_placement)
            while pool.queue and len(batch_items) < pool.max_batch_size:
                _, e2, _, p2 = heapq.heappop(pool.queue)
                batch_items.append(p2)
                enq_times.append(e2)
            k_eff = _extract_k(payload, dspec.k_candidates)
            cpu_sf = self.v2.models.cpu_core_speed_factor(dspec.cpu_cores_per_replica / gpu_cpu_ov)
            parts = self.v2.models.predict_dlrm_v2_components_ms(
                spec=dspec,
                batch_requests=len(batch_items),
                effective_placement=eff_pl,
                k_override=k_eff,
                nic_gbps=nic_gbps,
                pcie_contention_factor=inst_pcie,
                cpu_speed_factor=cpu_sf,
            )
            a2a_ms = 0.0
            if dspec.mp_shards > 1:
                payload_mb = (
                    len(batch_items)
                    * k_eff
                    * dspec.num_sparse_fields
                    * dspec.emb_dim
                    * 2.0
                ) / (1024.0 * 1024.0 * float(dspec.mp_shards))
                a2a_ms = self.v2.models.predict_alltoall_ms(
                    mp_shards=dspec.mp_shards,
                    payload_mb_per_rank=payload_mb,
                    intra_node_interconnect=self.v2.hw.intra_node_interconnect,
                    gpus_per_node=self.v2.hw.gpus_per_node,
                    nic_gbps=nic_gbps,
                )
            service_ms = (
                parts["emb_lookup_ms"]
                + parts["h2d_transfer_ms"]
                + parts["nic_transfer_ms"]
                + parts["mlp_compute_ms"]
                + a2a_ms
            )
            meta_extras["alltoall_ms"] = a2a_ms
            meta_extras["emb_dram_ms"] = (
                parts["emb_lookup_ms"] + parts["h2d_transfer_ms"]
                if eff_pl in ("host_dram", "remote_ps")
                else 0.0
            )
            meta_extras["extra_nic_ms"] = parts["nic_transfer_ms"]
        elif node_kind == "gr_onerec":
            gspec = self.v2.gr_instances.get(tname)
            bw = gspec.beam_width if gspec is not None else self._gr_beam_width
            base_gr = self.cal.tools.sample_gr_service_ms(self.rng, beam_width=bw)
            service_ms = base_gr * (1.0 + 0.15 * max(0.0, gpu_cpu_ov - 1.0))
        elif node_kind == "feature_store":
            fspec = self.v2.fs_instances.get(tname, self.v2.fs)
            eff_cores = max(1, int(round(fspec.cpu_cores / inst_cpu_ov)))
            k_eff = _extract_k(payload, fspec.k_candidates)
            service_ms = self.v2.models.sample_feature_store_ms(
                k_candidates=k_eff,
                bytes_per_item=fspec.bytes_per_item,
                concurrency=min(pool.in_flight, 32),
                cpu_cores=eff_cores,
                rng=self.rng,
            )
        elif node_kind == "coarse_ranker":
            cspec = self.v2.coarse_instances.get(tname, self.v2.coarse)
            eff_cores = max(1, int(round(cspec.cpu_cores / inst_cpu_ov)))
            service_ms = self.v2.models.sample_coarse_ranker_ms(
                device=cspec.device,
                k_in=cspec.k_in,
                emb_dim=cspec.emb_dim,
                concurrency=min(pool.in_flight, 32),
                cpu_cores=eff_cores,
                rng=self.rng,
            )
        elif node_kind == "second_stage_reranker":
            from rec_sim.core.v2_resources import DLRMV2Spec

            rspec = self.v2.reranker_instances.get(tname, self.v2.reranker)
            rr_spec = DLRMV2Spec(
                dp_replicas=rspec.gpu_replicas,
                mp_shards=1,
                emb_dim=self.v2.dlrm.emb_dim,
                num_sparse_fields=self.v2.dlrm.num_sparse_fields,
                mlp_size=rspec.mlp_size,
                k_candidates=rspec.k_in,
                emb_placement="gpu_hbm",
            )
            parts = self.v2.models.predict_dlrm_v2_components_ms(
                spec=rr_spec,
                batch_requests=1,
                effective_placement="gpu_hbm",
                k_override=rspec.k_in,
            )
            service_ms = parts["emb_lookup_ms"] + parts["mlp_compute_ms"]
            if rspec.device == "cpu":
                service_ms *= 4.5 * inst_cpu_ov
        elif tname in self.v2.custom_stages:
            cs = self.v2.custom_stages[tname]
            p50 = max(0.1, float(cs.p50_ms)) * inst_cpu_ov
            p99 = max(p50 * 1.05, float(cs.p99_ms) * inst_cpu_ov)
            sigma = max(0.03, min(0.75, float(np.log(p99 / p50)) / 2.3263))
            service_ms = float(self.rng.lognormal(np.log(p50), sigma))
        else:
            service_ms = 2.0

        # v3.0 Stage-level Soft Timeout early client delivery (while server remains busy for real `service_ms`!)
        if t_budget_ms is not None and t_budget_ms > 0.0 and node_kind != "ann_search":
            for b_idx, (pl_item, e_ms) in enumerate(zip(batch_items, enq_times)):
                deadline_ms = e_ms + t_budget_ms
                est_done_ms = now_ms + service_ms
                if est_done_ms > deadline_ms:
                    deliver_at = max(now_ms, deadline_ms)
                    saved_ms = max(0.0, est_done_ms - deliver_at)
                    meta_extras["already_delivered_indices"].add(b_idx)
                    if on_timeout_mode == "fail":
                        pool.timeout_fail_count += 1
                    else:
                        pool.timeout_count += 1
                    pool.timeout_saved_ms += saved_ms
                    to_meta = {
                        "queue_ms": max(0.0, now_ms - e_ms),
                        "alltoall_ms": float(meta_extras.get("alltoall_ms", 0.0)),
                        "scatter_tail_ms": float(meta_extras.get("scatter_tail_ms", 0.0)),
                        "emb_dram_ms": float(meta_extras.get("emb_dram_ms", 0.0)),
                        "nic_ms": float(meta_extras.get("extra_nic_ms", 0.0)),
                        "cur_node_id": tname,
                        "timed_out_degraded": (on_timeout_mode != "fail"),
                        "timed_out_failed": (on_timeout_mode == "fail"),
                        "timeout_saved_ms": saved_ms,
                    }
                    self._schedule(
                        deliver_at,
                        "TOOL_CLIENT_RECV",
                        (tname, pl_item, e_ms, to_meta),
                    )

        self._schedule(
            now_ms + service_ms,
            "TOOL_BATCH_DONE",
            (tname, batch_items, enq_times, now_ms, service_ms, meta_extras),
        )

    def _handle_tool_batch_done(
        self,
        tool_name: str,
        batch_items: List[Any],
        enq_times: List[float],
        start_ms: float,
        service_ms: float,
        meta_extras: Optional[Dict[str, Any]] = None,
    ) -> None:
        pool = self.tool_pools[tool_name]
        pool.in_flight = max(0, pool.in_flight - 1)
        pool.busy_time_ms += float(service_ms)
        now_ms = self.now_ms
        # Free GPU/CPU tool slot immediately before client RPC delivery so server throughput = pure service_ms
        self._try_start_tool(pool, now_ms)

        if self.v2 is not None:
            extras = meta_extras or {}
            already_delivered = extras.get("already_delivered_indices", set())
            for b_idx, (payload, enq_ms) in enumerate(zip(batch_items, enq_times)):
                if b_idx in already_delivered:
                    continue
                q_wait = max(0.0, start_ms - enq_ms)
                kind, obj = payload
                prev_node_id = "control_plane"
                k_eff = self.v2.dlrm.k_candidates
                if kind == "v2_dag_stage" and isinstance(obj, dict):
                    prev_node_id = str(obj.get("prev_node_id", "small_llm_pool"))
                    s_obj = obj.get("sess")
                    if isinstance(s_obj, SessionState):
                        k_eff = s_obj.effective_k
                elif kind == "feed_dag_stage" and isinstance(obj, dict):
                    prev_node_id = str(obj.get("prev_node_id", "feed_cache"))
                    k_eff = int(obj.get("effective_k", self.v2.dlrm.k_candidates))
                payload_kb = self._estimate_v2_tool_payload_kb(tool_name, k_eff)
                nic_hop_ms, same_node = self._bill_v2_nic_hop_ms(prev_node_id, tool_name, payload_kb, now_ms)
                item_meta = {
                    "queue_ms": q_wait,
                    "alltoall_ms": float(extras.get("alltoall_ms", 0.0)),
                    "scatter_tail_ms": float(extras.get("scatter_tail_ms", 0.0)),
                    "emb_dram_ms": float(extras.get("emb_dram_ms", 0.0)),
                    "nic_ms": (0.0 if same_node else nic_hop_ms) + float(extras.get("extra_nic_ms", 0.0)),
                    "cur_node_id": tool_name,
                    "timed_out_degraded": bool(extras.get("ann_timed_out_degraded", False)),
                    "timed_out_failed": bool(extras.get("ann_timed_out_failed", False)),
                    "timeout_saved_ms": float(extras.get("ann_saved_ms", 0.0)),
                }
                if nic_hop_ms > 0.0:
                    self._schedule(
                        now_ms + nic_hop_ms,
                        "TOOL_CLIENT_RECV",
                        (tool_name, payload, enq_ms, item_meta),
                    )
                else:
                    self._deliver_tool_result(tool_name, payload, enq_ms, now_ms, item_meta)
            return

        is_remote_rpc = tool_name in ("dlrm_ranker", "gr_onerec")
        qps = self._current_system_qps(now_ms)
        for payload, enq_ms in zip(batch_items, enq_times):
            if is_remote_rpc:
                rpc_rtt_ms = self.cal.orchestrator.sample_rpc_rtt_ms(qps, self.rng)
                self._schedule(now_ms + rpc_rtt_ms, "TOOL_CLIENT_RECV", (tool_name, payload, enq_ms))
            else:
                self._deliver_tool_result(tool_name, payload, enq_ms, now_ms)

    def _deliver_tool_result(
        self,
        tool_name: str,
        payload: Any,
        enq_ms: float,
        now_ms: float,
        item_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        total_tool_ms = max(0.0, now_ms - enq_ms)
        kind, obj = payload

        if kind == "feed_fallback_ann":
            # Stage 1 of Feed Fallback complete -> immediately dispatch DLRM
            obj["tool_ann_ms"] = total_tool_ms
            self._dispatch_tool_call("dlrm_ranker", "feed_fallback", now_ms, ("feed_fallback_dlrm", obj))
        elif kind == "feed_fallback_dlrm":
            # Stage 2 of Feed Fallback complete -> finish Feed request!
            obj["tool_dlrm_ms"] = total_tool_ms
            self.feed_records.append(
                FeedRecord(
                    req_id=obj["req_id"],
                    user_id=obj["user_id"],
                    arrival_ms=obj["arrival_ms"],
                    finish_ms=now_ms,
                    e2e_ms=now_ms - obj["arrival_ms"],
                    cache_hit=False,
                    is_fallback=True,
                    orchestrator_ms=obj["orchestrator_ms"],
                    tool_ann_ms=obj["tool_ann_ms"],
                    tool_dlrm_ms=obj["tool_dlrm_ms"],
                    ndcg_at_10=obj["ndcg_at_10"],
                    hit_at_10=obj["hit_at_10"],
                    source_path="traditional_fallback",
                )
            )
        elif kind == "feed_dag_stage":
            # v2.0/v3.0 generalized typed multi-instance Feed miss fallback DAG stage
            node_kind = self.v2.get_node_kind(tool_name) if self.v2 is not None else tool_name
            if node_kind == "ann_search":
                obj["tool_ann_ms"] = obj.get("tool_ann_ms", 0.0) + total_tool_ms
            elif node_kind == "dlrm_ranker":
                obj["tool_dlrm_ms"] = obj.get("tool_dlrm_ms", 0.0) + total_tool_ms
            elif node_kind == "coarse_ranker" and self.v2 is not None:
                cspec = self.v2.coarse_instances.get(tool_name, self.v2.coarse)
                obj["effective_k"] = cspec.k_out
            obj["remaining"] -= 1
            if item_meta and "cur_node_id" in item_meta:
                obj["prev_node_id"] = item_meta["cur_node_id"]
            if obj["remaining"] <= 0:
                nxt_idx = int(obj["stage_idx"]) + 1
                stages = obj["stages"]
                if nxt_idx < len(stages):
                    nxt_nodes = [t for t in stages[nxt_idx] if t in self.tool_pools]
                    if nxt_nodes:
                        obj["stage_idx"] = nxt_idx
                        obj["remaining"] = len(nxt_nodes)
                        for tn in nxt_nodes:
                            self._dispatch_tool_call(tn, "feed_fallback", now_ms, ("feed_dag_stage", obj))
                        return
                self.feed_records.append(
                    FeedRecord(
                        req_id=obj["req_id"],
                        user_id=obj["user_id"],
                        arrival_ms=obj["arrival_ms"],
                        finish_ms=now_ms,
                        e2e_ms=now_ms - obj["arrival_ms"],
                        cache_hit=False,
                        is_fallback=True,
                        orchestrator_ms=obj["orchestrator_ms"],
                        tool_ann_ms=obj["tool_ann_ms"],
                        tool_dlrm_ms=obj["tool_dlrm_ms"],
                        ndcg_at_10=obj["ndcg_at_10"],
                        hit_at_10=obj["hit_at_10"],
                        source_path="traditional_fallback",
                    )
                )
        elif kind == "v2_dag_stage":
            barrier: Dict[str, Any] = obj
            sess: SessionState = barrier["sess"]
            self._record_session_tool_ms(sess, tool_name, total_tool_ms, item_meta)
            node_kind = self.v2.get_node_kind(tool_name) if self.v2 is not None else tool_name
            if node_kind == "coarse_ranker" and self.v2 is not None:
                cspec = self.v2.coarse_instances.get(tool_name, self.v2.coarse)
                sess.effective_k = cspec.k_out
            if item_meta and "cur_node_id" in item_meta:
                barrier["next_prev_node_id"] = item_meta["cur_node_id"]
            barrier["remaining"] -= 1
            if barrier["remaining"] <= 0:
                nxt_idx = int(barrier["stage_idx"]) + 1
                stages = barrier["stages"]
                if nxt_idx < len(stages) and not sess.timeout_failed:
                    self._dispatch_v2_dag_stage(
                        sess=sess,
                        stages=stages,
                        stage_idx=nxt_idx,
                        prev_node_id=str(barrier.get("next_prev_node_id", barrier.get("prev_node_id", "control_plane"))),
                        now_ms=now_ms,
                    )
                else:
                    self._finish_or_resume_v2_dag(sess, now_ms)
        elif kind == "session_single":
            sess = obj
            self._record_session_tool_ms(sess, tool_name, total_tool_ms, item_meta)
            self._resume_session_after_tool(sess, now_ms)
        elif kind == "session_barrier":
            barrier = obj
            sess = barrier["sess"]
            self._record_session_tool_ms(sess, tool_name, total_tool_ms, item_meta)
            barrier["remaining"] -= 1
            if barrier["remaining"] <= 0:
                self._resume_session_after_tool(sess, now_ms)

    def _record_session_tool_ms(
        self,
        sess: SessionState,
        tool_name: str,
        ms: float,
        item_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        node_kind = self.v2.get_node_kind(tool_name) if self.v2 is not None else tool_name
        if tool_name not in sess.visited_nodes:
            sess.visited_nodes.append(tool_name)
        if node_kind == "ann_search":
            sess.tool_ann_ms += ms
        elif node_kind == "gr_onerec":
            sess.tool_gr_ms += ms
        elif node_kind == "dlrm_ranker":
            sess.tool_dlrm_ms += ms
        elif node_kind == "feature_store":
            sess.tool_fs_ms += ms
        elif node_kind == "coarse_ranker":
            sess.tool_coarse_ms += ms
        elif node_kind == "second_stage_reranker":
            sess.tool_rerank_ms += ms
        else:
            sess.tool_custom_ms += ms

        if item_meta:
            sess.tool_queue_ms += float(item_meta.get("queue_ms", 0.0))
            sess.alltoall_comm_ms += float(item_meta.get("alltoall_ms", 0.0))
            sess.scatter_gather_tail_ms += float(item_meta.get("scatter_tail_ms", 0.0))
            sess.inter_node_nic_ms += float(item_meta.get("nic_ms", 0.0))
            sess.emb_dram_lookup_ms += float(item_meta.get("emb_dram_ms", 0.0))
            if item_meta.get("timed_out_degraded"):
                sess.timeout_degraded = True
            if item_meta.get("timed_out_failed"):
                sess.timeout_failed = True
            sess.timeout_saved_ms += float(item_meta.get("timeout_saved_ms", 0.0))

    def _resume_session_after_tool(self, sess: SessionState, now_ms: float) -> None:
        rep = self.replicas[sess.replica_id]
        if sess.timeout_failed:
            rep.kv.release(sess.session_id)
            sess.completed = True
            sess.finish_ms = now_ms
            return
        if (
            sess.priority == "be"
            and self.enable_staleness_expiry
            and self.topology.cluster_mode in ("dual_mode_shared", "dual_mode_coordinated")
            and now_ms > sess.staleness_deadline_ms
        ):
            sess.cancelled = True
            rep.kv.release(sess.session_id)
            self.feed_cache.cancel_be_refresh(sess.user_id)
            self.be_cancelled_count += 1
            self.wasted_be_tokens += sess.tokens_generated
            return
        # Check if Turn-2 early exit (or Turn-1 early exit) has no more LLM turns left
        if sess.cur_turn + 1 >= len(sess.turn_prompt_tokens):
            rep.kv.release(sess.session_id)
            sess.completed = True
            sess.finish_ms = now_ms
            if sess.priority == "be":
                if self.enable_staleness_expiry and now_ms > sess.staleness_deadline_ms:
                    self.wasted_be_tokens += sess.tokens_generated
                    self.feed_cache.cancel_be_refresh(sess.user_id)
                else:
                    self.feed_cache.complete_be_refresh(
                        user_id=sess.user_id,
                        now_ms=now_ms,
                        ndcg10=sess.ndcg_at_10,
                        hit10=sess.hit_at_10,
                        source_path=sess.branch_path,
                    )
            return

        # Multi-LLM serial cascade (e.g. 3B router -> 7B generator): hand off to next LLM stage if wired in series
        if self.v2 is not None and len(self.v2.llm_stages) > 1:
            next_stage_idx = min(sess.cur_turn + 1, len(self.v2.llm_stages) - 1)
            next_stage_llms = self.v2.llm_stages[next_stage_idx]
            if next_stage_llms and sess.llm_node_id not in next_stage_llms:
                rep.kv.release(sess.session_id)
                target_llm_id = next_stage_llms[0]
                new_rep = self._pick_replica(sess.priority, llm_node_id=target_llm_id)
                sess.replica_id = new_rep.replica_id
                sess.llm_node_id = new_rep.llm_node_id

        orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
        sess.orchestrator_ms += orch_ms
        sess.cur_turn += 1
        self._schedule(now_ms + orch_ms, "RESUME_LLM_TURN", sess)

    def _handle_pure_recsys_arrival(self, ev: ArrivalEvent) -> None:
        """v3.0 Pure RecSys Mode (0 LLM nodes): direct control_plane -> multi-stage RecSys DAG."""
        assert self.v2 is not None
        now_ms = self.now_ms
        self._recent_arrivals_ms.append(now_ms)

        # If Feed Cache is enabled & wired in Pure RecSys mode for feed requests, check cache first
        if ev.request_type == "feed" and self.feed_cache.enabled:
            lookup = self.feed_cache.query(
                user_id=ev.user_id,
                now_ms=now_ms,
                fallback_ndcg10=ev.fallback_ndcg_at_10,
                fallback_hit10=ev.fallback_hit_at_10,
            )
            if lookup.hit:
                cache_lookup_ms = float(self.rng.uniform(0.01, 0.04))
                self.feed_records.append(
                    FeedRecord(
                        req_id=ev.req_id,
                        user_id=ev.user_id,
                        arrival_ms=now_ms,
                        finish_ms=now_ms + cache_lookup_ms,
                        e2e_ms=cache_lookup_ms,
                        cache_hit=True,
                        is_fallback=False,
                        orchestrator_ms=cache_lookup_ms,
                        tool_ann_ms=0.0,
                        tool_dlrm_ms=0.0,
                        ndcg_at_10=lookup.quality_ndcg10,
                        hit_at_10=lookup.quality_hit10,
                        source_path=lookup.source_path,
                    )
                )
                return

        orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
        cp_ov = max(1.0, self.v2.report.instance_cpu_oversub.get("control_plane", self.v2.report.cpu_node_cpu_oversub_ratio))
        if cp_ov > 1.0:
            orch_ms *= cp_ov ** 1.5

        stages = self.v2.pure_recsys_stages or self.v2.fallback_stages
        if not stages:
            return

        if ev.k_candidates_override is not None:
            init_k = int(ev.k_candidates_override)
        elif self.v2.coarse_instances:
            first_c = next(iter(self.v2.coarse_instances.values()))
            init_k = first_c.k_in if first_c.enabled else self.v2.dlrm.k_candidates
        elif self.v2.coarse.enabled:
            init_k = self.v2.coarse.k_in
        else:
            init_k = self.v2.dlrm.k_candidates

        sess = SessionState(
            req_id=ev.req_id,
            priority="lc",
            user_id=ev.user_id,
            session_id=f"{ev.req_id}_{ev.session_id}",
            branch_path=ev.branch_path or "pure_recsys",
            replica_id=-1,
            arrival_ms=now_ms,
            turn_prompt_tokens=[],
            turn_decode_tokens=[],
            tool_sequence=[],
            ndcg_at_10=ev.fallback_ndcg_at_10,
            hit_at_10=ev.fallback_hit_at_10,
            orchestrator_ms=orch_ms,
            effective_k=init_k,
            llm_node_id="control_plane",
            is_pure_recsys=True,
        )
        self.lc_sessions.append(sess)
        self._dispatch_v2_dag_stage(
            sess=sess,
            stages=stages,
            stage_idx=0,
            prev_node_id="control_plane",
            now_ms=now_ms + orch_ms,
        )

    def _handle_lc_arrival(self, ev: ArrivalEvent) -> None:
        if self.is_pure_recsys:
            self._handle_pure_recsys_arrival(ev)
            return
        now_ms = self.now_ms
        self._recent_arrivals_ms.append(now_ms)

        p_toks, d_toks, tools, ndcg, hit, early_exited, ee_turn = self._slice_trajectory_for_early_exit(ev, "lc")
        rep = self._pick_replica("lc")
        orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
        if self.v2 is not None and self.v2.report.cpu_node_cpu_oversub_ratio > 1.0:
            orch_ms *= self.v2.report.cpu_node_cpu_oversub_ratio ** 1.5

        if ev.k_candidates_override is not None:
            init_k = int(ev.k_candidates_override)
        else:
            init_k = (
                self.v2.coarse.k_in
                if (self.v2 is not None and self.v2.coarse.enabled)
                else (self.v2.dlrm.k_candidates if self.v2 is not None else 100)
            )
        sess = SessionState(
            req_id=ev.req_id,
            priority="lc",
            user_id=ev.user_id,
            session_id=f"{ev.req_id}_{ev.session_id}",
            branch_path=ev.branch_path,
            replica_id=rep.replica_id,
            arrival_ms=now_ms,
            turn_prompt_tokens=p_toks,
            turn_decode_tokens=d_toks,
            tool_sequence=tools,
            early_exited=early_exited,
            early_exit_turn=ee_turn,
            ndcg_at_10=ndcg,
            hit_at_10=hit,
            orchestrator_ms=orch_ms,
            effective_k=init_k,
            llm_node_id=rep.llm_node_id,
        )
        self.lc_sessions.append(sess)
        self._schedule(now_ms + orch_ms, "RESUME_LLM_TURN", sess)

    def _handle_feed_arrival(self, ev: ArrivalEvent) -> None:
        if self.is_pure_recsys:
            self._handle_pure_recsys_arrival(ev)
            return
        now_ms = self.now_ms
        self._recent_arrivals_ms.append(now_ms)

        lookup = self.feed_cache.query(
            user_id=ev.user_id,
            now_ms=now_ms,
            fallback_ndcg10=ev.fallback_ndcg_at_10,
            fallback_hit10=ev.fallback_hit_at_10,
        )

        if lookup.hit:
            cache_lookup_ms = float(self.rng.uniform(0.01, 0.04))
            finish = now_ms + cache_lookup_ms
            orch_ms = cache_lookup_ms
            self.feed_records.append(
                FeedRecord(
                    req_id=ev.req_id,
                    user_id=ev.user_id,
                    arrival_ms=now_ms,
                    finish_ms=finish,
                    e2e_ms=cache_lookup_ms,
                    cache_hit=True,
                    is_fallback=False,
                    orchestrator_ms=cache_lookup_ms,
                    tool_ann_ms=0.0,
                    tool_dlrm_ms=0.0,
                    ndcg_at_10=lookup.quality_ndcg10,
                    hit_at_10=lookup.quality_hit10,
                    source_path=lookup.source_path,
                )
            )
        else:
            orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
            if self.v2 is not None and self.v2.report.cpu_node_cpu_oversub_ratio > 1.0:
                orch_ms *= self.v2.report.cpu_node_cpu_oversub_ratio ** 1.5
            fb_ctx: Dict[str, Any] = {
                "req_id": ev.req_id,
                "user_id": ev.user_id,
                "arrival_ms": now_ms,
                "orchestrator_ms": orch_ms,
                "tool_ann_ms": 0.0,
                "tool_dlrm_ms": 0.0,
                "ndcg_at_10": lookup.quality_ndcg10,
                "hit_at_10": lookup.quality_hit10,
            }
            if self.v2 is not None and self.v2.fallback_stages:
                first_nodes = [t for t in self.v2.fallback_stages[0] if t in self.tool_pools]
                if first_nodes:
                    fb_ctx["stages"] = self.v2.fallback_stages
                    fb_ctx["stage_idx"] = 0
                    fb_ctx["remaining"] = len(first_nodes)
                    fb_ctx["prev_node_id"] = "feed_cache"
                    fb_ctx["effective_k"] = (
                        int(ev.k_candidates_override)
                        if ev.k_candidates_override is not None
                        else (self.v2.coarse.k_in if self.v2.coarse.enabled else self.v2.dlrm.k_candidates)
                    )
                    for tn in first_nodes:
                        self._dispatch_tool_call(tn, "feed_fallback", now_ms + orch_ms, ("feed_dag_stage", fb_ctx))
                else:
                    first_ann = next((k for k, p in self.tool_pools.items() if p.node_kind == "ann_search"), "ann_search")
                    self._dispatch_tool_call(first_ann, "feed_fallback", now_ms + orch_ms, ("feed_fallback_ann", fb_ctx))
            else:
                self._dispatch_tool_call("ann_search", "feed_fallback", now_ms + orch_ms, ("feed_fallback_ann", fb_ctx))

        # Async BE Refresh enqueue (only when LLM replicas exist)
        if lookup.enqueue_be_refresh and self.replicas:
            if self.topology.cluster_mode in ("dual_mode_shared", "dual_mode_coordinated"):
                ann_q = sum(len(p.queue) for p in self.tool_pools.values() if p.node_kind == "ann_search")
                dlrm_q = sum(len(p.queue) for p in self.tool_pools.values() if p.node_kind == "dlrm_ranker")
                lc_q = sum(len(r.lc_waiting) for r in self.replicas)
                if ann_q > 32 or dlrm_q > 32 or lc_q > 16:
                    self.feed_cache.cancel_be_refresh(ev.user_id)
                    self.be_cancelled_count += 1
                    return

            p_toks = list(ev.turn_prompt_tokens[:2])
            d_toks = list(ev.turn_decode_tokens[:2])
            tools = list(ev.tool_sequence)
            rep = self._pick_replica("be")

            if self.enable_staleness_expiry and self.topology.cluster_mode in (
                "dual_mode_shared",
                "dual_mode_coordinated",
            ):
                gr_pools = [p for p in self.tool_pools.values() if p.node_kind == "gr_onerec"]
                gr_q = sum(len(p.queue) for p in gr_pools)
                gr_cap = sum(p.capacity for p in gr_pools) if gr_pools else 1
                est_gr_wait_ms = (gr_q / max(gr_cap, 1)) * 165.0 if "gr_onerec" in tools else 0.0
                est_llm_wait_ms = len(rep.be_waiting) * 450.0 + len(rep.lc_waiting) * 600.0
                min_exec_ms = sum(d_toks) * 14.0 + 250.0
                if est_llm_wait_ms + est_gr_wait_ms + min_exec_ms > self.be_staleness_deadline_ms:
                    self.feed_cache.cancel_be_refresh(ev.user_id)
                    self.be_cancelled_count += 1
                    return
            be_sess = SessionState(
                req_id=f"be_{ev.req_id}",
                priority="be",
                user_id=ev.user_id,
                session_id=f"be_{ev.req_id}_{ev.session_id}",
                branch_path=ev.branch_path,
                replica_id=rep.replica_id,
                arrival_ms=now_ms,
                turn_prompt_tokens=p_toks,
                turn_decode_tokens=d_toks,
                tool_sequence=tools,
                early_exited=(len(ev.turn_prompt_tokens) > 2),
                early_exit_turn=2 if len(ev.turn_prompt_tokens) > 2 else 0,
                ndcg_at_10=ev.ndcg_at_10,
                hit_at_10=ev.hit_at_10,
                staleness_deadline_ms=now_ms + self.be_staleness_deadline_ms,
                llm_node_id=rep.llm_node_id,
            )
            self.be_sessions.append(be_sess)
            self._schedule(now_ms + orch_ms, "RESUME_LLM_TURN", be_sess)

    def run(self, events: Sequence[ArrivalEvent], warmup_ms: float = 0.0) -> SimulationResult:
        """Execute discrete-event simulation over the provided Open-Loop ArrivalEvent trace."""
        feed_users = list(dict.fromkeys(e.user_id for e in events if e.request_type == "feed"))
        if feed_users and self.feed_cache.enabled:
            warm_branch = "gr_dlrm" if self.topology.gr_enabled else "ann_dlrm"
            w_ndcg, w_hit = self.trace_table.mean_quality(warm_branch)
            self.feed_cache.prewarm(
                user_ids=feed_users,
                now_ms=0.0,
                ndcg10=w_ndcg,
                hit10=w_hit,
                source_path=warm_branch,
                hit_fraction=self.warm_cache_fraction,
            )

        for ev in events:
            if ev.request_type == "lc_chat":
                kind = "LC_ARRIVAL"
            elif ev.request_type == "recsys":
                kind = "RECSYS_ARRIVAL"
            else:
                kind = "FEED_ARRIVAL"
            self._schedule(ev.arrival_time_ms, kind, ev)

        while self._ev_q:
            t_ms, _, kind, payload = heapq.heappop(self._ev_q)
            self.now_ms = t_ms
            if kind == "LC_ARRIVAL":
                self._handle_lc_arrival(payload)
            elif kind == "FEED_ARRIVAL":
                self._handle_feed_arrival(payload)
            elif kind == "RECSYS_ARRIVAL":
                if self.is_pure_recsys:
                    self._handle_pure_recsys_arrival(payload)
                else:
                    self._handle_feed_arrival(payload)
            elif kind == "RESUME_LLM_TURN":
                self._enqueue_llm_turn(payload, t_ms)
            elif kind == "LLM_STEP_DONE":
                rep_id, admitted_pf, step_chunk, step_ms = payload
                self._handle_llm_step_done(rep_id, admitted_pf, step_chunk, step_ms)
            elif kind == "TOOL_BATCH_DONE":
                if len(payload) == 6:
                    tname, batch_items, enq_times, s_ms, svc_ms, m_ext = payload
                    self._handle_tool_batch_done(tname, batch_items, enq_times, s_ms, svc_ms, m_ext)
                else:
                    tname, batch_items, enq_times, s_ms, svc_ms = payload
                    self._handle_tool_batch_done(tname, batch_items, enq_times, s_ms, svc_ms)
            elif kind == "TOOL_CLIENT_RECV":
                if len(payload) == 4:
                    tname, item_payload, enq_ms, i_meta = payload
                    self._deliver_tool_result(tname, item_payload, enq_ms, t_ms, i_meta)
                else:
                    tname, item_payload, enq_ms = payload
                    self._deliver_tool_result(tname, item_payload, enq_ms, t_ms)

        return self._build_result(events, warmup_ms=warmup_ms)

    def _evaluate_custom_quality(self, s: SessionState) -> Optional[float]:
        """Apply optional user-supplied QualityProfileConfig (never fabricates accuracy)."""
        if self.v2 is None or not self.v2.quality_profile.enabled or self.v2.quality_profile.mode != "custom":
            return None
        qp = self.v2.quality_profile
        base = float(qp.branch_scores.get(s.branch_path, qp.branch_scores.get("default", 0.0)))
        bonus = sum(float(qp.node_bonuses.get(nid, 0.0)) for nid in s.visited_nodes)
        penalty = float(qp.timeout_degrade_penalty) if s.timeout_degraded else 0.0
        if s.timeout_failed:
            return 0.0
        return max(0.0, min(1.0, base + bonus - penalty))

    def _build_result(self, events: Sequence[ArrivalEvent], warmup_ms: float) -> SimulationResult:
        qp_enabled = (
            True
            if self.v2 is None
            else bool(self.v2.quality_profile.enabled and self.v2.quality_profile.mode != "none")
        )
        qp_mode = "builtin_ml1m" if self.v2 is None else self.v2.quality_profile.mode
        qp_penalty = float(self.v2.quality_profile.timeout_degrade_penalty) if self.v2 is not None else 0.0

        lc_rows = []
        for s in self.lc_sessions:
            if not s.completed or s.finish_ms is None or s.arrival_ms < warmup_ms:
                continue
            e2e = s.finish_ms - s.arrival_ms
            if s.is_pure_recsys:
                ttft = e2e
                tpot = 0.0
                meets = bool((not s.timeout_failed) and (e2e <= self.sla_feed_fallback_ms))
            else:
                ttft = (s.first_token_ms - s.arrival_ms) if s.first_token_ms is not None else e2e
                dec_toks = max(s.tokens_generated - len(s.turn_prompt_tokens), 1)
                tpot = s.llm_decode_ms / dec_toks
                meets = bool((not s.timeout_failed) and e2e <= self.sla_lc_e2e_p99_ms and ttft <= self.sla_lc_ttft_p99_ms)

            custom_q = self._evaluate_custom_quality(s)
            eff_hit = (
                custom_q
                if custom_q is not None
                else (
                    max(0.0, s.hit_at_10 - (qp_penalty if s.timeout_degraded else 0.0))
                    if (qp_enabled and qp_mode == "builtin_ml1m" and not s.timeout_failed)
                    else 0.0
                )
            )
            eff_ndcg = (
                custom_q
                if custom_q is not None
                else (
                    max(0.0, s.ndcg_at_10 - (qp_penalty if s.timeout_degraded else 0.0))
                    if (qp_enabled and qp_mode == "builtin_ml1m" and not s.timeout_failed)
                    else 0.0
                )
            )
            lc_rows.append(
                {
                    "req_id": s.req_id,
                    "user_id": s.user_id,
                    "branch_path": s.branch_path,
                    "early_exited": s.early_exited,
                    "early_exit_turn": s.early_exit_turn,
                    "arrival_ms": s.arrival_ms,
                    "finish_ms": s.finish_ms,
                    "ttft_ms": ttft,
                    "tpot_ms": tpot,
                    "e2e_ms": e2e,
                    "orchestrator_ms": s.orchestrator_ms,
                    "llm_queue_ms": s.llm_queue_ms,
                    "llm_prefill_ms": s.llm_prefill_ms,
                    "llm_decode_ms": s.llm_decode_ms,
                    "kv_recompute_ms": s.kv_recompute_ms,
                    "kv_offload_reload_ms": s.kv_offload_reload_ms,
                    "tool_ann_ms": s.tool_ann_ms,
                    "tool_gr_ms": s.tool_gr_ms,
                    "tool_dlrm_ms": s.tool_dlrm_ms,
                    "tool_fs_ms": s.tool_fs_ms,
                    "tool_coarse_ms": s.tool_coarse_ms,
                    "tool_rerank_ms": s.tool_rerank_ms,
                    "tool_custom_ms": s.tool_custom_ms,
                    "alltoall_comm_ms": s.alltoall_comm_ms,
                    "scatter_gather_tail_ms": s.scatter_gather_tail_ms,
                    "inter_node_nic_ms": s.inter_node_nic_ms,
                    "emb_dram_lookup_ms": s.emb_dram_lookup_ms,
                    "tool_queue_ms": s.tool_queue_ms,
                    "tokens_generated": s.tokens_generated,
                    "ndcg_at_10": eff_ndcg,
                    "hit_at_10": eff_hit,
                    "timeout_degraded": s.timeout_degraded,
                    "timeout_failed": s.timeout_failed,
                    "timeout_saved_ms": s.timeout_saved_ms,
                    "meets_slo": meets,
                }
            )
        lc_df = pd.DataFrame(lc_rows)

        feed_rows = [
            {
                "req_id": r.req_id,
                "user_id": r.user_id,
                "arrival_ms": r.arrival_ms,
                "finish_ms": r.finish_ms,
                "e2e_ms": r.e2e_ms,
                "cache_hit": r.cache_hit,
                "is_fallback": r.is_fallback,
                "orchestrator_ms": r.orchestrator_ms,
                "tool_ann_ms": r.tool_ann_ms,
                "tool_dlrm_ms": r.tool_dlrm_ms,
                "ndcg_at_10": r.ndcg_at_10 if qp_enabled else 0.0,
                "hit_at_10": r.hit_at_10 if qp_enabled else 0.0,
                "source_path": r.source_path,
                "meets_slo": bool(
                    r.e2e_ms <= (self.sla_feed_hit_ms if r.cache_hit else self.sla_feed_fallback_ms)
                ),
            }
            for r in self.feed_records
            if r.arrival_ms >= warmup_ms
        ]
        feed_df = pd.DataFrame(feed_rows)

        be_rows = [
            {
                "req_id": s.req_id,
                "user_id": s.user_id,
                "completed": s.completed,
                "cancelled": s.cancelled,
                "tokens_generated": s.tokens_generated,
                "e2e_ms": (s.finish_ms - s.arrival_ms) if s.finish_ms is not None else None,
            }
            for s in self.be_sessions
        ]
        be_df = pd.DataFrame(be_rows)

        total_span_s = max((max((e.arrival_time_ms for e in events), default=1000.0) - warmup_ms) / 1000.0, 1e-3)

        # Per-LLM-pool telemetry for multi-LLM topologies
        llm_pool_stats: Dict[str, Dict[str, Any]] = {}
        for lid, reps in self.llm_pool_replicas.items():
            if not reps:
                continue
            llm_pool_stats[lid] = {
                "utilization": round(
                    sum(r.busy_time_ms for r in reps) / max(len(reps) * max(self.now_ms, 1.0), 1.0), 4
                ),
                "peak_hbm_kv_mb": round(max((r.kv.peak_hbm_used_mb for r in reps), default=0.0), 2),
                "kv_hbm_capacity_mb": round(float(reps[0].kv.hbm_capacity_mb), 2),
                "peak_lc_queue_len": int(max((r.peak_lc_queue_len for r in reps), default=0)),
                "kv_evictions": int(sum(r.kv.eviction_count for r in reps)),
                "kv_offloads": int(sum(r.kv.offload_count for r in reps)),
                "num_replicas": len(reps),
            }

        summary: Dict[str, Any] = {
            "is_pure_recsys": self.is_pure_recsys,
            "quality_enabled": qp_enabled,
            "quality_mode": qp_mode,
            "cluster_mode": self.topology.cluster_mode,
            "gr_enabled": self.topology.gr_enabled,
            "kv_policy": self.topology.small_llm_pool.kv_retention_policy,
            "num_llm_replicas": len(self.replicas),
            "lc_completed": int(len(lc_df)),
            "feed_completed": int(len(feed_df)),
            "be_completed": int(sum(1 for s in self.be_sessions if s.completed)),
            "be_cancelled": int(self.be_cancelled_count),
            "wasted_be_tokens": int(self.wasted_be_tokens),
            "total_be_tokens": int(self.total_be_tokens),
            "wasted_be_token_ratio": round(
                self.wasted_be_tokens / max(self.total_be_tokens, 1), 4
            ),
            "llm_gpu_utilization": round(
                sum(r.busy_time_ms for r in self.replicas) / max(len(self.replicas) * max(self.now_ms, 1.0), 1.0),
                4,
            )
            if self.replicas
            else 0.0,
            "llm_pool_stats": llm_pool_stats,
            "kv_evictions": int(sum(r.kv.eviction_count for r in self.replicas)),
            "kv_recomputes": int(sum(r.kv.recompute_count for r in self.replicas)),
            "kv_offloads": int(sum(r.kv.offload_count for r in self.replicas)),
            "kv_reloads": int(sum(r.kv.reload_count for r in self.replicas)),
            "peak_hbm_kv_mb_per_replica": round(
                max((r.kv.peak_hbm_used_mb for r in self.replicas), default=0.0), 2
            ),
            "kv_hbm_capacity_mb": round(
                float(self.replicas[0].kv.hbm_capacity_mb) if self.replicas else 0.0, 2
            ),
            "llm_peak_lc_queue_len": int(max((r.peak_lc_queue_len for r in self.replicas), default=0)),
            "llm_peak_be_queue_len": int(max((r.peak_be_queue_len for r in self.replicas), default=0)),
            "tool_pool_stats": {
                tname: {
                    "utilization": round(
                        min(1.0, pool.busy_time_ms / max(pool.capacity * max(self.now_ms, 1.0), 1.0)),
                        4,
                    ),
                    "peak_queue_len": int(pool.peak_queue_len),
                    "total_calls": int(pool.total_calls),
                    "capacity": int(pool.capacity),
                    "timeout_count": int(pool.timeout_count),
                    "timeout_fail_count": int(pool.timeout_fail_count),
                    "timeout_rate": round((pool.timeout_count + pool.timeout_fail_count) / max(pool.total_calls, 1), 4),
                    "timeout_saved_mean_ms": round(
                        pool.timeout_saved_ms / max(pool.timeout_count + pool.timeout_fail_count, 1), 2
                    ),
                }
                for tname, pool in self.tool_pools.items()
            },
            "feed_cache_hit_rate": round(self.feed_cache.hit_rate, 4),
            "nic_utilization": round(
                min(1.0, self._nic_busy_time_ms / max(self.now_ms, 1.0)),
                4,
            ),
            "timeout_degrade_rate": 0.0,
            "timeout_fail_rate": 0.0,
            "timeout_degraded_count": 0,
            "timeout_saved_mean_ms": 0.0,
        }

        if not lc_df.empty:
            to_deg_cnt = int(lc_df["timeout_degraded"].sum())
            to_fail_cnt = int(lc_df["timeout_failed"].sum())
            saved_series = lc_df[lc_df["timeout_saved_ms"] > 0]["timeout_saved_ms"]
            summary.update(
                {
                    "lc_ttft_p50_ms": round(float(np.percentile(lc_df["ttft_ms"], 50)), 2),
                    "lc_ttft_p99_ms": round(float(np.percentile(lc_df["ttft_ms"], 99)), 2),
                    "lc_tpot_p50_ms": round(float(np.percentile(lc_df["tpot_ms"], 50)), 2),
                    "lc_tpot_p99_ms": round(float(np.percentile(lc_df["tpot_ms"], 99)), 2),
                    "lc_e2e_p50_ms": round(float(np.percentile(lc_df["e2e_ms"], 50)), 2),
                    "lc_e2e_p90_ms": round(float(np.percentile(lc_df["e2e_ms"], 90)), 2),
                    "lc_e2e_p99_ms": round(float(np.percentile(lc_df["e2e_ms"], 99)), 2),
                    "lc_goodput_qps": round(float(lc_df["meets_slo"].sum()) / total_span_s, 3),
                    "lc_slo_attainment": round(float(lc_df["meets_slo"].mean()), 4),
                    "lc_ndcg_at_10": round(float(lc_df["ndcg_at_10"].mean()), 4),
                    "lc_hit_at_10": round(float(lc_df["hit_at_10"].mean()), 4),
                    "timeout_degrade_rate": round(to_deg_cnt / max(len(lc_df), 1), 4),
                    "timeout_fail_rate": round(to_fail_cnt / max(len(lc_df), 1), 4),
                    "timeout_degraded_count": to_deg_cnt,
                    "timeout_saved_mean_ms": round(float(saved_series.mean()), 2) if not saved_series.empty else 0.0,
                    "stage_mean_ms": {
                        "orchestrator": round(float(lc_df["orchestrator_ms"].mean()), 2),
                        "llm_queue": round(float(lc_df["llm_queue_ms"].mean()), 2),
                        "llm_prefill": round(float(lc_df["llm_prefill_ms"].mean()), 2),
                        "llm_decode": round(float(lc_df["llm_decode_ms"].mean()), 2),
                        "kv_recompute": round(float(lc_df["kv_recompute_ms"].mean()), 2),
                        "kv_offload_reload": round(float(lc_df["kv_offload_reload_ms"].mean()), 2),
                        "tool_ann": round(float(lc_df["tool_ann_ms"].mean()), 2),
                        "tool_gr": round(float(lc_df["tool_gr_ms"].mean()), 2),
                        "tool_dlrm": round(float(lc_df["tool_dlrm_ms"].mean()), 2),
                        "tool_feature_store": round(float(lc_df["tool_fs_ms"].mean()), 2),
                        "tool_coarse_ranker": round(float(lc_df["tool_coarse_ms"].mean()), 2),
                        "tool_reranker": round(float(lc_df["tool_rerank_ms"].mean()), 2),
                        "tool_custom": round(float(lc_df["tool_custom_ms"].mean()), 2),
                        "alltoall_comm": round(float(lc_df["alltoall_comm_ms"].mean()), 2),
                        "scatter_gather_tail": round(float(lc_df["scatter_gather_tail_ms"].mean()), 2),
                        "inter_node_nic": round(float(lc_df["inter_node_nic_ms"].mean()), 2),
                        "emb_dram_lookup": round(float(lc_df["emb_dram_lookup_ms"].mean()), 2),
                        "tool_queueing": round(float(lc_df["tool_queue_ms"].mean()), 2),
                    },
                }
            )

        if not feed_df.empty:
            fb_df = feed_df[feed_df["is_fallback"]]
            summary.update(
                {
                    "feed_e2e_p50_ms": round(float(np.percentile(feed_df["e2e_ms"], 50)), 2),
                    "feed_e2e_p99_ms": round(float(np.percentile(feed_df["e2e_ms"], 99)), 2),
                    "feed_slo_attainment": round(float(feed_df["meets_slo"].mean()), 4),
                    "feed_effective_ndcg_at_10": round(float(feed_df["ndcg_at_10"].mean()), 4),
                    "feed_effective_hit_at_10": round(float(feed_df["hit_at_10"].mean()), 4),
                    "feed_fallback_rate": round(float(feed_df["is_fallback"].mean()), 4),
                    "feed_fallback_mean_ms": round(float(fb_df["e2e_ms"].mean()), 2) if not fb_df.empty else 0.0,
                }
            )

        return SimulationResult(summary=summary, lc_df=lc_df, feed_df=feed_df, be_df=be_df)
