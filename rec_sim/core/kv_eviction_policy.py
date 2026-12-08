"""Whole-Session Tool-Wait KV Cache Lifecycle & Eviction Policies.

Models Phenomenon #1 in `PROJECT_SPEC.md`: High-concurrency waiting-session KV
pressure when hundreds of agentic sessions pause mid-turn waiting for downstream
RecTools (`ann_search`, `dlrm_ranker`, `gr_onerec`).

Implements all 4 academic comparison policies (Rule C):
  1. `lru_recompute` : Pin until HBM full; evict LRU waiting session -> full Prefill recompute.
  2. `cdf_lease`     : Continuum/TAO style historical tool latency CDF-based KV TTL lease.
  3. `semantic_hint` : MSR Sutradhara style tool-type & priority-aware semantic eviction hints.
  4. `dram_offload`  : Async Host-DRAM PCIe Offload (D2H) & Reload (H2D) into pinned host RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from rec_sim.core.vidur_adapter import SmallLLMPredictor, ToolLatencyModel


class KVLocation(str, Enum):
    HBM = "hbm"
    DRAM = "dram"
    EVICTED = "evicted"


@dataclass
class SessionKVEntry:
    session_id: str
    priority: str  # "lc" | "be"
    context_tokens: int
    kv_mb: float
    location: KVLocation
    last_active_ms: float
    waiting_for_tool: Optional[str] = None
    lease_expire_ms: float = float("inf")


class ReplicaKVManager:
    """Manages HBM and pinned Host-DRAM KV cache allocations for one TP=1 Small-LLM GPU replica."""

    def __init__(
        self,
        replica_id: int,
        policy: str,
        llm_predictor: SmallLLMPredictor,
        tool_model: ToolLatencyModel,
        dram_offload_gb: float = 64.0,
        hbm_capacity_mb: Optional[float] = None,
    ) -> None:
        valid = {"lru_recompute", "cdf_lease", "semantic_hint", "dram_offload"}
        if policy not in valid:
            raise ValueError(f"Unknown KV retention policy '{policy}'; expected one of {sorted(valid)}")
        self.replica_id = replica_id
        self.policy = policy
        self.llm = llm_predictor
        self.tools = tool_model
        self.hbm_capacity_mb = float(hbm_capacity_mb if hbm_capacity_mb is not None else llm_predictor.usable_kv_mb)
        self.dram_capacity_mb = float(dram_offload_gb) * 1024.0

        self.entries: Dict[str, SessionKVEntry] = {}
        self.hbm_used_mb: float = 0.0
        self.dram_used_mb: float = 0.0

        # Telemetry counters
        self.eviction_count: int = 0
        self.offload_count: int = 0
        self.reload_count: int = 0
        self.recompute_count: int = 0
        self.peak_hbm_used_mb: float = 0.0

    def hbm_utilization(self) -> float:
        return self.hbm_used_mb / max(self.hbm_capacity_mb, 1e-6)

    def _evict_entry(self, entry: SessionKVEntry) -> None:
        if entry.location == KVLocation.HBM:
            self.hbm_used_mb = max(0.0, self.hbm_used_mb - entry.kv_mb)
        elif entry.location == KVLocation.DRAM:
            self.dram_used_mb = max(0.0, self.dram_used_mb - entry.kv_mb)
        entry.location = KVLocation.EVICTED
        self.eviction_count += 1

    def _offload_entry_to_dram(self, entry: SessionKVEntry) -> float:
        """Move an HBM KV entry to pinned Host DRAM; returns PCIe D2H time in ms (or evicts if DRAM full)."""
        if entry.location != KVLocation.HBM:
            return 0.0
        if self.dram_used_mb + entry.kv_mb <= self.dram_capacity_mb:
            self.hbm_used_mb = max(0.0, self.hbm_used_mb - entry.kv_mb)
            self.dram_used_mb += entry.kv_mb
            entry.location = KVLocation.DRAM
            self.offload_count += 1
            return self.llm.predict_kv_offload_d2h_ms(entry.context_tokens)
        self._evict_entry(entry)
        return 0.0

    def _make_hbm_room(self, needed_mb: float, now_ms: float, protect_session_id: Optional[str] = None) -> float:
        """Reclaim HBM from paused/waiting sessions until `needed_mb` fits. Returns offload overhead ms."""
        offload_ms = 0.0
        if self.hbm_used_mb + needed_mb <= self.hbm_capacity_mb:
            return 0.0

        # Step 1: Under cdf_lease, reclaim expired leases first
        if self.policy == "cdf_lease":
            expired = [
                e
                for e in self.entries.values()
                if e.location == KVLocation.HBM
                and e.waiting_for_tool is not None
                and e.session_id != protect_session_id
                and now_ms >= e.lease_expire_ms
            ]
            for e in sorted(expired, key=lambda x: x.lease_expire_ms):
                self._evict_entry(e)
                if self.hbm_used_mb + needed_mb <= self.hbm_capacity_mb:
                    return offload_ms

        # Step 2: Candidate waiting sessions currently holding HBM
        waiting = [
            e
            for e in self.entries.values()
            if e.location == KVLocation.HBM
            and e.waiting_for_tool is not None
            and e.session_id != protect_session_id
        ]

        # Priority ordering: always evict BE before LC; within same priority use policy order
        if self.policy == "semantic_hint":
            # Slow GR-waiting sessions evicted before fast ANN/DLRM sessions
            def _rank(e: SessionKVEntry) -> Tuple[int, int, float]:
                prio = 0 if e.priority == "be" else 1
                slow_tool = 0 if e.waiting_for_tool == "gr_onerec" else 1
                return (prio, slow_tool, e.last_active_ms)

            waiting.sort(key=_rank)
        else:
            waiting.sort(key=lambda e: (0 if e.priority == "be" else 1, e.last_active_ms))

        for victim in waiting:
            if self.policy == "dram_offload":
                offload_ms += self._offload_entry_to_dram(victim)
            else:
                self._evict_entry(victim)
            if self.hbm_used_mb + needed_mb <= self.hbm_capacity_mb:
                break

        return offload_ms

    def allocate_or_grow(
        self,
        session_id: str,
        priority: str,
        new_total_tokens: int,
        now_ms: float,
    ) -> Tuple[float, float]:
        """Ensure session KV cache resides in HBM for active prefill/decode.

        Returns `(kv_recompute_ms, kv_reload_ms)` incurred to restore KV before resuming.
        """
        new_mb = self.llm.kv_footprint_mb(new_total_tokens)
        entry = self.entries.get(session_id)

        recompute_ms = 0.0
        reload_ms = 0.0

        if entry is None:
            self._make_hbm_room(new_mb, now_ms, protect_session_id=session_id)
            self.entries[session_id] = SessionKVEntry(
                session_id=session_id,
                priority=priority,
                context_tokens=new_total_tokens,
                kv_mb=new_mb,
                location=KVLocation.HBM,
                last_active_ms=now_ms,
                waiting_for_tool=None,
            )
            self.hbm_used_mb += new_mb
        else:
            entry.waiting_for_tool = None
            entry.lease_expire_ms = float("inf")
            prev_tokens = entry.context_tokens

            if entry.location == KVLocation.HBM:
                delta_mb = max(0.0, new_mb - entry.kv_mb)
                if delta_mb > 0:
                    self._make_hbm_room(delta_mb, now_ms, protect_session_id=session_id)
                    self.hbm_used_mb += delta_mb
            elif entry.location == KVLocation.DRAM:
                # Reload previous context from pinned Host DRAM over PCIe H2D
                self._make_hbm_room(new_mb, now_ms, protect_session_id=session_id)
                self.dram_used_mb = max(0.0, self.dram_used_mb - entry.kv_mb)
                self.hbm_used_mb += new_mb
                entry.location = KVLocation.HBM
                reload_ms = self.llm.predict_kv_reload_h2d_ms(prev_tokens)
                self.reload_count += 1
            else:
                # KVLocation.EVICTED -> full Prefill recompute of previous context
                self._make_hbm_room(new_mb, now_ms, protect_session_id=session_id)
                self.hbm_used_mb += new_mb
                entry.location = KVLocation.HBM
                recompute_ms = self.llm.predict_kv_recompute_ms(prev_tokens)
                self.recompute_count += 1

            entry.context_tokens = new_total_tokens
            entry.kv_mb = new_mb
            entry.last_active_ms = now_ms

        self.peak_hbm_used_mb = max(self.peak_hbm_used_mb, self.hbm_used_mb)
        return recompute_ms, reload_ms

    def on_tool_wait_start(
        self,
        session_id: str,
        tool_name: str,
        now_ms: float,
        is_last_turn: bool = False,
    ) -> float:
        """Called when a session pauses mid-turn waiting for a downstream RecTool.

        Returns immediate offload D2H latency (ms) if async offload is triggered.
        """
        entry = self.entries.get(session_id)
        if entry is None or entry.location != KVLocation.HBM:
            return 0.0

        entry.waiting_for_tool = tool_name
        entry.last_active_ms = now_ms

        if self.policy == "lru_recompute":
            # Keep in HBM passively until evicted under memory pressure
            return 0.0

        if self.policy == "cdf_lease":
            # Pin for historical p90 tool wait + 20ms slack; release immediately if expected wait is huge
            p90_wait = self.tools.empirical_tool_cdf_ms(tool_name, percentile=90.0)
            recomp_cost = self.llm.predict_kv_recompute_ms(entry.context_tokens)
            # If HBM is already >75% full AND expected wait exceeds 3x recompute cost, release proactively
            if self.hbm_utilization() > 0.75 and p90_wait > 3.0 * recomp_cost:
                self._evict_entry(entry)
                return 0.0
            entry.lease_expire_ms = now_ms + p90_wait + 20.0
            return 0.0

        if self.policy == "semantic_hint":
            # Proactive eviction hint: BE sessions or slow GR calls under pressure release HBM immediately
            if is_last_turn or entry.priority == "be":
                self._evict_entry(entry)
                return 0.0
            if tool_name == "gr_onerec" and self.hbm_utilization() > 0.65:
                self._evict_entry(entry)
                return 0.0
            return 0.0

        if self.policy == "dram_offload":
            # Offload to pinned Host DRAM whenever HBM usage exceeds 55% or waiting for slow GR tool
            if self.hbm_utilization() > 0.55 or tool_name == "gr_onerec":
                return self._offload_entry_to_dram(entry)
            return 0.0

        return 0.0

    def release(self, session_id: str) -> None:
        """Free all KV resources when a session completes or is cancelled."""
        entry = self.entries.pop(session_id, None)
        if entry is None:
            return
        if entry.location == KVLocation.HBM:
            self.hbm_used_mb = max(0.0, self.hbm_used_mb - entry.kv_mb)
        elif entry.location == KVLocation.DRAM:
            self.dram_used_mb = max(0.0, self.dram_used_mb - entry.kv_mb)
