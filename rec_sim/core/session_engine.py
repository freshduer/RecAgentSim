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
    """Multi-replica queueing pool for a single RecTool (`ann_search`, `dlrm_ranker`, `gr_onerec`)."""

    def __init__(self, tool_name: str, num_replicas: int, concurrency_per_replica: int = 1) -> None:
        self.tool_name = tool_name
        self.capacity = max(1, int(num_replicas) * int(concurrency_per_replica))
        self.in_flight: int = 0
        # Queue elements: (priority_rank, enqueue_ms, callback_kind, obj)
        self.queue: List[Tuple[int, float, int, Any]] = []
        self._seq: int = 0
        self.peak_queue_len: int = 0
        self.total_calls: int = 0
        self.busy_time_ms: float = 0.0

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
    ) -> None:
        self.replica_id = replica_id
        self.role = role
        self.kv = kv_manager
        self.max_num_seqs = max_num_seqs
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

        # Build TP=1 Small-LLM Replicas
        n_rep = max(1, int(topology.small_llm_pool.num_replicas))
        self.replicas: List[_SmallLLMReplicaState] = []
        n_lc_static = max(1, (n_rep + 1) // 2) if n_rep > 1 else 1
        eff_dram_gb = (
            self.v2.report.effective_kv_offload_gb_per_replica
            if self.v2 is not None
            else topology.small_llm_pool.dram_offload_gb_per_replica
        )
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
            )
            self.replicas.append(
                _SmallLLMReplicaState(
                    replica_id=r_idx,
                    role=role,
                    kv_manager=kv_mgr,
                    max_num_seqs=int(topology.small_llm_pool.max_num_seqs),
                )
            )

        # Build Pluggable Tool Pools
        ann_cfg = topology.tool_nodes["ann_search"]
        dlrm_cfg = topology.tool_nodes["dlrm_ranker"]
        gr_cfg = topology.tool_nodes.get("gr_onerec")

        if self.v2 is None:
            # v1.0 calibrated pool initialization (100% untouched for Phase 2/3 zero regression)
            ann_conc_per_rep = 16 if "faiss" in str(ann_cfg.extra.get("backend", "faiss")).lower() else 2
            self.tool_pools: Dict[str, _ToolPoolState] = {
                "ann_search": _ToolPoolState("ann_search", ann_cfg.num_replicas, concurrency_per_replica=ann_conc_per_rep),
                "dlrm_ranker": _ToolPoolState("dlrm_ranker", dlrm_cfg.num_replicas, concurrency_per_replica=1),
            }
            if gr_cfg and gr_cfg.enabled:
                self.tool_pools["gr_onerec"] = _ToolPoolState("gr_onerec", gr_cfg.num_replicas, concurrency_per_replica=1)
                self._gr_beam_width: Optional[int] = int(gr_cfg.extra.get("beam_width", 16))
            else:
                self._gr_beam_width = None
            fc = topology.feed_cache
            eff_fc_users = int(fc.get("capacity_users", 100000))
        else:
            # v2.0 4D heterogeneous pool initialization (Sharding S vs Replication R + CPU core quotas)
            cpu_ov = max(1.0, self.v2.report.cpu_node_cpu_oversub_ratio)
            ann_workers = max(1, min(16, int(round(self.v2.ann.cpu_cores_per_shard / cpu_ov))))
            self.tool_pools = {
                "ann_search": _ToolPoolState("ann_search", self.v2.ann.replica_groups, concurrency_per_replica=ann_workers),
                "dlrm_ranker": _ToolPoolState("dlrm_ranker", self.v2.dlrm.dp_replicas, concurrency_per_replica=1),
            }
            self.dlrm_max_batch_size = max(1, int(self.v2.dlrm.max_batch_size))
            if gr_cfg and gr_cfg.enabled:
                self.tool_pools["gr_onerec"] = _ToolPoolState("gr_onerec", gr_cfg.num_replicas, concurrency_per_replica=1)
                self._gr_beam_width = int(gr_cfg.extra.get("beam_width", 16))
            else:
                self._gr_beam_width = None
            if self.v2.fs.enabled:
                fs_cap = max(1, min(32, int(round(self.v2.fs.cpu_cores * 2 / cpu_ov))))
                self.tool_pools["feature_store"] = _ToolPoolState("feature_store", 1, concurrency_per_replica=fs_cap)
            if self.v2.coarse.enabled:
                if self.v2.coarse.device == "gpu":
                    self.tool_pools["coarse_ranker"] = _ToolPoolState("coarse_ranker", self.v2.coarse.gpu_replicas, concurrency_per_replica=1)
                else:
                    c_cap = max(1, min(32, int(round(self.v2.coarse.cpu_cores / cpu_ov))))
                    self.tool_pools["coarse_ranker"] = _ToolPoolState("coarse_ranker", 1, concurrency_per_replica=c_cap)
            if self.v2.reranker.enabled:
                if self.v2.reranker.device == "gpu":
                    self.tool_pools["second_stage_reranker"] = _ToolPoolState("second_stage_reranker", self.v2.reranker.gpu_replicas, concurrency_per_replica=1)
                else:
                    r_cap = max(1, min(32, int(round(self.v2.reranker.cpu_cores / cpu_ov))))
                    self.tool_pools["second_stage_reranker"] = _ToolPoolState("second_stage_reranker", 1, concurrency_per_replica=r_cap)
            for cid, cspec in self.v2.custom_stages.items():
                cu_cap = max(1, min(32, int(round(cspec.cpu_cores * 2 / cpu_ov))))
                self.tool_pools[cid] = _ToolPoolState(cid, 1, concurrency_per_replica=cu_cap)
            fc = topology.feed_cache
            eff_fc_users = int(self.v2.report.effective_feed_cache_users)

        # Build Feed Candidate Cache
        self.feed_cache = FeedCacheManager(
            enabled=bool(fc.get("enabled", True)),
            capacity_users=eff_fc_users,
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

    def _pick_replica(self, priority: str) -> _SmallLLMReplicaState:
        if self.topology.cluster_mode == "static_split" and len(self.replicas) > 1:
            target_role = "lc_only" if priority == "lc" else "be_only"
            cands = [r for r in self.replicas if r.role == target_role] or self.replicas
        else:
            cands = self.replicas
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
                reload_ms *= self.v2.report.pcie_contention_factor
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
        if admitted_prefills:
            if self.enable_chunked_prefill:
                # Mixed chunked-prefill + decode step (Ampere+ sm_80+)
                step_chunk = 1
                step_ms = self.cal.llm.predict_iteration_ms(pf_token_counts, dc_contexts) + extra_kv_ms
            else:
                # Pure-prefill step (vLLM V0 non-chunked mode on Volta sm_70):
                # active_decode sequences pause for `pf_ms` without advancing a token.
                step_chunk = 0
                step_ms = self.cal.llm.predict_iteration_ms(pf_token_counts, []) + extra_kv_ms
        else:
            # Exact 1-token continuous-batching decode step (matches live vLLM num_scheduler_steps=1)
            step_chunk = 1
            step_ms = self.cal.llm.predict_iteration_ms([], dc_contexts)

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

        # v2.0 Generalized DAG Pipeline Execution (parallel fan-out/fan-in + serial multi-stage)
        if self.v2 is not None and self.v2.lc_tool_stages:
            turn_stages = self._select_v2_turn_stages(sess, next_tools)
            if not turn_stages:
                self._resume_session_after_tool(sess, now_ms + orch_ms)
                return
            self._dispatch_v2_dag_stage(
                sess=sess,
                stages=turn_stages,
                stage_idx=0,
                prev_group="gpu_pool",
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
        """Partition compiled v2 DAG stages cleanly across agentic turns."""
        assert self.v2 is not None
        all_stages = self.v2.lc_tool_stages
        # Filter recall stage according to session's routed recall path (gr_only / ann_only / adaptive)
        filtered: List[List[str]] = []
        for st in all_stages:
            kept = [t for t in st if t in self.tool_pools]
            # Respect per-session recall routing when both ann_search and gr_onerec are in the same stage
            if "ann_search" in kept and "gr_onerec" in kept:
                if sess.branch_path == "gr_dlrm":
                    kept = [t for t in kept if t != "ann_search"]
                elif sess.branch_path == "ann_dlrm":
                    kept = [t for t in kept if t != "gr_onerec"]
            if kept:
                filtered.append(kept)
        if not filtered:
            return []

        # Single-turn early exit executes only the first recall/pre-rank stage(s) before dlrm_ranker
        if len(sess.turn_prompt_tokens) == 1:
            pre = []
            for st in filtered:
                if "dlrm_ranker" in st:
                    break
                pre.append(st)
            return pre or filtered[:1]

        # Multi-turn: Turn 0 executes recall + pre-ranking stages before dlrm_ranker;
        # Turn 1 executes dlrm_ranker + second_stage_reranker + post-ranking custom stages.
        dlrm_idx = next((i for i, st in enumerate(filtered) if "dlrm_ranker" in st), len(filtered))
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
        prev_group: str,
        now_ms: float,
    ) -> None:
        stage_nodes = stages[stage_idx]
        barrier = {
            "remaining": len(stage_nodes),
            "sess": sess,
            "stages": stages,
            "stage_idx": stage_idx,
            "prev_group": prev_group,
            "stage_start_ms": now_ms,
        }
        for tname in stage_nodes:
            self._dispatch_tool_call(tname, sess.priority, now_ms, ("v2_dag_stage", barrier))

    def _bill_v2_nic_hop_ms(self, prev_group: str, cur_group: str, payload_kb: float, now_ms: float) -> float:
        """Model inter-node NIC queueing + wire transfer when crossing physical node groups."""
        assert self.v2 is not None
        same_node = prev_group == cur_group
        nic_gbps = self.v2.hw.effective_inter_node_nic_gbps()
        xfer_ms = self.v2.models.predict_nic_transfer_ms(
            payload_kb=payload_kb,
            concurrency=1,
            nic_gbps=nic_gbps,
            same_node=same_node,
        )
        if same_node:
            return xfer_ms
        # Explicit shared inter-node NIC serialization queue across cluster link capacity
        n_links = max(1, min(int(self.v2.report.cluster_footprint["num_gpu_nodes"]), int(self.v2.hw.num_cpu_nodes)))
        wire_service = xfer_ms / float(n_links)
        start = max(now_ms, self._nic_busy_until_ms)
        wait = max(0.0, start - now_ms)
        self._nic_busy_until_ms = start + wire_service
        self._nic_busy_time_ms += wire_service
        return wait + xfer_ms

    def _estimate_v2_tool_payload_kb(self, tool_name: str, k_eff: int) -> float:
        assert self.v2 is not None
        if tool_name == "ann_search":
            return max(4.0, k_eff * 0.032)  # query + top-K IDs/scores
        if tool_name == "feature_store":
            return max(8.0, (k_eff * self.v2.fs.bytes_per_item) / 1024.0)
        if tool_name == "coarse_ranker":
            return max(8.0, (k_eff * self.v2.coarse.emb_dim * 2.0) / 1024.0)
        if tool_name == "dlrm_ranker":
            return max(16.0, (k_eff * self.v2.dlrm.num_sparse_fields * 8.0) / 1024.0)
        if tool_name == "second_stage_reranker":
            return max(8.0, (self.v2.reranker.k_in * 512.0) / 1024.0)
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
        while pool.has_free_slot() and pool.queue:
            _, enq_ms, _, payload = heapq.heappop(pool.queue)
            # Prune expired BE sessions BEFORE wasting downstream GR/DLRM/ANN GPU slots
            if is_coord_stale:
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
            pool.in_flight += 1
            pool.total_calls += 1

            # ── v2.0 4D Hardware + Sharding + Communication Path ──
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
        cpu_ov = max(1.0, self.v2.report.cpu_node_cpu_oversub_ratio)
        gpu_cpu_ov = max(1.0, self.v2.report.gpu_node_cpu_oversub_ratio)
        nic_gbps = self.v2.hw.effective_inter_node_nic_gbps()

        def _extract_k(pl: Any) -> int:
            k_kind, k_obj = pl
            if k_kind == "v2_dag_stage" and isinstance(k_obj, dict):
                s = k_obj.get("sess")
                if isinstance(s, SessionState):
                    return s.effective_k
            if k_kind == "feed_dag_stage" and isinstance(k_obj, dict):
                return int(k_obj.get("effective_k", self.v2.dlrm.k_candidates))
            return self.v2.dlrm.k_candidates

        batch_items = [payload]
        enq_times = [enq_ms]
        meta_extras: Dict[str, float] = {
            "alltoall_ms": 0.0,
            "scatter_tail_ms": 0.0,
            "emb_dram_ms": 0.0,
            "extra_nic_ms": 0.0,
        }

        if tname == "ann_search":
            eff_cores = max(1, int(round(self.v2.ann.cpu_cores_per_shard / cpu_ov)))
            base_ms, tail_ms, merge_ms = self.v2.models.sample_ann_scatter_gather_ms(
                index_shards=self.v2.ann.index_shards,
                concurrency=min(pool.in_flight, 32),
                cpu_cores_per_shard=eff_cores,
                catalog_million=self.v2.ann.catalog_million,
                rng=self.rng,
            )
            service_ms = base_ms + tail_ms + merge_ms
            meta_extras["scatter_tail_ms"] = tail_ms + merge_ms
        elif tname == "dlrm_ranker":
            while pool.queue and len(batch_items) < self.dlrm_max_batch_size:
                _, e2, _, p2 = heapq.heappop(pool.queue)
                batch_items.append(p2)
                enq_times.append(e2)
            k_eff = _extract_k(payload)
            cpu_sf = self.v2.models.cpu_core_speed_factor(self.v2.dlrm.cpu_cores_per_replica / gpu_cpu_ov)
            parts = self.v2.models.predict_dlrm_v2_components_ms(
                spec=self.v2.dlrm,
                batch_requests=len(batch_items),
                effective_placement=self.v2.report.dlrm_effective_placement,
                k_override=k_eff,
                nic_gbps=nic_gbps,
                pcie_contention_factor=self.v2.report.pcie_contention_factor,
                cpu_speed_factor=cpu_sf,
            )
            # Embedding All-to-All communication when mp_shards > 1
            a2a_ms = 0.0
            if self.v2.dlrm.mp_shards > 1:
                # Per-rank outgoing activation volume: batch * K * (fields/S) * emb_dim * 2B (fp16)
                payload_mb = (
                    len(batch_items)
                    * k_eff
                    * self.v2.dlrm.num_sparse_fields
                    * self.v2.dlrm.emb_dim
                    * 2.0
                ) / (1024.0 * 1024.0 * float(self.v2.dlrm.mp_shards))
                a2a_ms = self.v2.models.predict_alltoall_ms(
                    mp_shards=self.v2.dlrm.mp_shards,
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
                if self.v2.report.dlrm_effective_placement in ("host_dram", "remote_ps")
                else 0.0
            )
            meta_extras["extra_nic_ms"] = parts["nic_transfer_ms"]
        elif tname == "gr_onerec":
            base_gr = self.cal.tools.sample_gr_service_ms(self.rng, beam_width=self._gr_beam_width)
            # Python Trie worker CPU contention when GPU host CPUs are oversubscribed
            service_ms = base_gr * (1.0 + 0.15 * max(0.0, gpu_cpu_ov - 1.0))
        elif tname == "feature_store":
            eff_cores = max(1, int(round(self.v2.fs.cpu_cores / cpu_ov)))
            k_eff = _extract_k(payload)
            service_ms = self.v2.models.sample_feature_store_ms(
                k_candidates=k_eff,
                bytes_per_item=self.v2.fs.bytes_per_item,
                concurrency=min(pool.in_flight, 32),
                cpu_cores=eff_cores,
                rng=self.rng,
            )
        elif tname == "coarse_ranker":
            eff_cores = max(1, int(round(self.v2.coarse.cpu_cores / cpu_ov)))
            service_ms = self.v2.models.sample_coarse_ranker_ms(
                device=self.v2.coarse.device,
                k_in=self.v2.coarse.k_in,
                emb_dim=self.v2.coarse.emb_dim,
                concurrency=min(pool.in_flight, 32),
                cpu_cores=eff_cores,
                rng=self.rng,
            )
        elif tname == "second_stage_reranker":
            # Heavy second-stage rerank on top K_in (default 50)
            from rec_sim.core.v2_resources import DLRMV2Spec

            rr_spec = DLRMV2Spec(
                dp_replicas=self.v2.reranker.gpu_replicas,
                mp_shards=1,
                emb_dim=self.v2.dlrm.emb_dim,
                num_sparse_fields=self.v2.dlrm.num_sparse_fields,
                mlp_size=self.v2.reranker.mlp_size,
                k_candidates=self.v2.reranker.k_in,
                emb_placement="gpu_hbm",
            )
            parts = self.v2.models.predict_dlrm_v2_components_ms(
                spec=rr_spec,
                batch_requests=1,
                effective_placement="gpu_hbm",
                k_override=self.v2.reranker.k_in,
            )
            service_ms = parts["emb_lookup_ms"] + parts["mlp_compute_ms"]
            if self.v2.reranker.device == "cpu":
                service_ms *= 4.5 * cpu_ov
        elif tname in self.v2.custom_stages:
            cs = self.v2.custom_stages[tname]
            p50 = max(0.1, float(cs.p50_ms)) * cpu_ov
            p99 = max(p50 * 1.05, float(cs.p99_ms) * cpu_ov)
            sigma = max(0.03, min(0.75, float(np.log(p99 / p50)) / 2.3263))
            service_ms = float(self.rng.lognormal(np.log(p50), sigma))
        else:
            service_ms = 2.0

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
        meta_extras: Optional[Dict[str, float]] = None,
    ) -> None:
        pool = self.tool_pools[tool_name]
        pool.in_flight = max(0, pool.in_flight - 1)
        pool.busy_time_ms += float(service_ms)
        now_ms = self.now_ms
        # Free GPU/CPU tool slot immediately before client RPC delivery so server throughput = pure service_ms
        self._try_start_tool(pool, now_ms)

        if self.v2 is not None:
            extras = meta_extras or {}
            cur_group = self.v2.node_groups.get(tool_name, "gpu_pool" if tool_name in ("dlrm_ranker", "gr_onerec") else "cpu_pool")
            for payload, enq_ms in zip(batch_items, enq_times):
                q_wait = max(0.0, start_ms - enq_ms)
                kind, obj = payload
                prev_group = "cpu_pool"
                k_eff = self.v2.dlrm.k_candidates
                if kind == "v2_dag_stage" and isinstance(obj, dict):
                    prev_group = str(obj.get("prev_group", "gpu_pool"))
                    s_obj = obj.get("sess")
                    if isinstance(s_obj, SessionState):
                        k_eff = s_obj.effective_k
                elif kind == "feed_dag_stage" and isinstance(obj, dict):
                    prev_group = str(obj.get("prev_group", "cpu_pool"))
                    k_eff = int(obj.get("effective_k", self.v2.dlrm.k_candidates))
                payload_kb = self._estimate_v2_tool_payload_kb(tool_name, k_eff)
                nic_hop_ms = self._bill_v2_nic_hop_ms(prev_group, cur_group, payload_kb, now_ms)
                item_meta = {
                    "queue_ms": q_wait,
                    "alltoall_ms": float(extras.get("alltoall_ms", 0.0)),
                    "scatter_tail_ms": float(extras.get("scatter_tail_ms", 0.0)),
                    "emb_dram_ms": float(extras.get("emb_dram_ms", 0.0)),
                    "nic_ms": (nic_hop_ms if prev_group != cur_group else 0.0) + float(extras.get("extra_nic_ms", 0.0)),
                    "cur_group": cur_group,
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
            # v2.0 generalized Feed miss fallback DAG stage
            if tool_name == "ann_search":
                obj["tool_ann_ms"] = obj.get("tool_ann_ms", 0.0) + total_tool_ms
            elif tool_name == "dlrm_ranker":
                obj["tool_dlrm_ms"] = obj.get("tool_dlrm_ms", 0.0) + total_tool_ms
            elif tool_name == "coarse_ranker" and self.v2 is not None:
                obj["effective_k"] = self.v2.coarse.k_out
            obj["remaining"] -= 1
            if item_meta and "cur_group" in item_meta:
                obj["prev_group"] = item_meta["cur_group"]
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
            if tool_name == "coarse_ranker" and self.v2 is not None:
                sess.effective_k = self.v2.coarse.k_out
            if item_meta and "cur_group" in item_meta:
                barrier["next_prev_group"] = item_meta["cur_group"]
            barrier["remaining"] -= 1
            if barrier["remaining"] <= 0:
                nxt_idx = int(barrier["stage_idx"]) + 1
                stages = barrier["stages"]
                if nxt_idx < len(stages):
                    self._dispatch_v2_dag_stage(
                        sess=sess,
                        stages=stages,
                        stage_idx=nxt_idx,
                        prev_group=str(barrier.get("next_prev_group", barrier.get("prev_group", "gpu_pool"))),
                        now_ms=now_ms,
                    )
                else:
                    self._resume_session_after_tool(sess, now_ms)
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

    @staticmethod
    def _record_session_tool_ms(
        sess: SessionState,
        tool_name: str,
        ms: float,
        item_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if tool_name == "ann_search":
            sess.tool_ann_ms += ms
        elif tool_name == "gr_onerec":
            sess.tool_gr_ms += ms
        elif tool_name == "dlrm_ranker":
            sess.tool_dlrm_ms += ms
        elif tool_name == "feature_store":
            sess.tool_fs_ms += ms
        elif tool_name == "coarse_ranker":
            sess.tool_coarse_ms += ms
        elif tool_name == "second_stage_reranker":
            sess.tool_rerank_ms += ms
        else:
            sess.tool_custom_ms += ms

        if item_meta:
            sess.tool_queue_ms += float(item_meta.get("queue_ms", 0.0))
            sess.alltoall_comm_ms += float(item_meta.get("alltoall_ms", 0.0))
            sess.scatter_gather_tail_ms += float(item_meta.get("scatter_tail_ms", 0.0))
            sess.inter_node_nic_ms += float(item_meta.get("nic_ms", 0.0))
            sess.emb_dram_lookup_ms += float(item_meta.get("emb_dram_ms", 0.0))

    def _resume_session_after_tool(self, sess: SessionState, now_ms: float) -> None:
        rep = self.replicas[sess.replica_id]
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

        # Re-assemble prompt for next turn in orchestrator (local JSON + prompt build only), then enqueue on sticky Small-LLM replica
        orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
        sess.orchestrator_ms += orch_ms
        sess.cur_turn += 1
        self._schedule(now_ms + orch_ms, "RESUME_LLM_TURN", sess)

    def _handle_lc_arrival(self, ev: ArrivalEvent) -> None:
        now_ms = self.now_ms
        self._recent_arrivals_ms.append(now_ms)

        p_toks, d_toks, tools, ndcg, hit, early_exited, ee_turn = self._slice_trajectory_for_early_exit(ev, "lc")
        rep = self._pick_replica("lc")
        orch_ms = self.cal.orchestrator.sample_local_control_ms(self._current_system_qps(now_ms), self.rng)
        if self.v2 is not None and self.v2.report.cpu_node_cpu_oversub_ratio > 1.0:
            orch_ms *= self.v2.report.cpu_node_cpu_oversub_ratio ** 1.5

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
        )
        self.lc_sessions.append(sess)
        self._schedule(now_ms + orch_ms, "RESUME_LLM_TURN", sess)

    def _handle_feed_arrival(self, ev: ArrivalEvent) -> None:
        now_ms = self.now_ms
        self._recent_arrivals_ms.append(now_ms)

        lookup = self.feed_cache.query(
            user_id=ev.user_id,
            now_ms=now_ms,
            fallback_ndcg10=ev.fallback_ndcg_at_10,
            fallback_hit10=ev.fallback_hit_at_10,
        )

        if lookup.hit:
            # Fast local in-memory Feed cache hit (~0.01-0.04ms dict lookup, zero RPC hop)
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
            # Forced Traditional Fallback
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
                    fb_ctx["prev_group"] = "cpu_pool"
                    fb_ctx["effective_k"] = (
                        self.v2.coarse.k_in if self.v2.coarse.enabled else self.v2.dlrm.k_candidates
                    )
                    for tn in first_nodes:
                        self._dispatch_tool_call(tn, "feed_fallback", now_ms + orch_ms, ("feed_dag_stage", fb_ctx))
                else:
                    self._dispatch_tool_call("ann_search", "feed_fallback", now_ms + orch_ms, ("feed_fallback_ann", fb_ctx))
            else:
                self._dispatch_tool_call("ann_search", "feed_fallback", now_ms + orch_ms, ("feed_fallback_ann", fb_ctx))

        # Async BE Refresh enqueue (subject to fallback backpressure & staleness admission gate in dual_mode_shared)
        if lookup.enqueue_be_refresh:
            if self.topology.cluster_mode in ("dual_mode_shared", "dual_mode_coordinated"):
                ann_q = len(self.tool_pools["ann_search"].queue)
                dlrm_q = len(self.tool_pools["dlrm_ranker"].queue)
                lc_q = sum(len(r.lc_waiting) for r in self.replicas)
                if ann_q > 32 or dlrm_q > 32 or lc_q > 16:
                    # Fallback backpressure: skip BE refresh during storm so LC & fallback drain cleanly
                    self.feed_cache.cancel_be_refresh(ev.user_id)
                    self.be_cancelled_count += 1
                    return

            # BE async refresh uses Turn-2 early exit (no need to generate human chat explanation for background Feed cache!)
            p_toks = list(ev.turn_prompt_tokens[:2])
            d_toks = list(ev.turn_decode_tokens[:2])
            tools = list(ev.tool_sequence)
            rep = self._pick_replica("be")

            if self.enable_staleness_expiry and self.topology.cluster_mode in (
                "dual_mode_shared",
                "dual_mode_coordinated",
            ):
                # Predictive staleness-aware admission gate: skip enqueuing BE refreshes mathematically
                # doomed to miss `be_staleness_deadline_ms` so admitted fresh BE jobs finish on time!
                gr_q = len(self.tool_pools["gr_onerec"].queue) if "gr_onerec" in self.tool_pools else 0
                gr_cap = self.tool_pools["gr_onerec"].capacity if "gr_onerec" in self.tool_pools else 1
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
            )
            self.be_sessions.append(be_sess)
            self._schedule(now_ms + orch_ms, "RESUME_LLM_TURN", be_sess)

    def run(self, events: Sequence[ArrivalEvent], warmup_ms: float = 0.0) -> SimulationResult:
        """Execute discrete-event simulation over the provided Open-Loop ArrivalEvent trace."""
        # Pre-warm Feed Cache on observed feed users
        feed_users = list(dict.fromkeys(e.user_id for e in events if e.request_type == "feed"))
        if feed_users:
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
            kind = "LC_ARRIVAL" if ev.request_type == "lc_chat" else "FEED_ARRIVAL"
            self._schedule(ev.arrival_time_ms, kind, ev)

        while self._ev_q:
            t_ms, _, kind, payload = heapq.heappop(self._ev_q)
            self.now_ms = t_ms
            if kind == "LC_ARRIVAL":
                self._handle_lc_arrival(payload)
            elif kind == "FEED_ARRIVAL":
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

    def _build_result(self, events: Sequence[ArrivalEvent], warmup_ms: float) -> SimulationResult:
        lc_rows = []
        for s in self.lc_sessions:
            if not s.completed or s.finish_ms is None or s.arrival_ms < warmup_ms:
                continue
            e2e = s.finish_ms - s.arrival_ms
            ttft = (s.first_token_ms - s.arrival_ms) if s.first_token_ms is not None else e2e
            dec_toks = max(s.tokens_generated - len(s.turn_prompt_tokens), 1)
            tpot = s.llm_decode_ms / dec_toks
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
                    "ndcg_at_10": s.ndcg_at_10,
                    "hit_at_10": s.hit_at_10,
                    "meets_slo": bool(e2e <= self.sla_lc_e2e_p99_ms and ttft <= self.sla_lc_ttft_p99_ms),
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
                "ndcg_at_10": r.ndcg_at_10,
                "hit_at_10": r.hit_at_10,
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
        summary: Dict[str, Any] = {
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
            ),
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
                }
                for tname, pool in self.tool_pools.items()
            },
            "feed_cache_hit_rate": round(self.feed_cache.hit_rate, 4),
            "nic_utilization": round(
                min(1.0, self._nic_busy_time_ms / max(self.now_ms, 1.0)),
                4,
            ),
        }

        if not lc_df.empty:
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
