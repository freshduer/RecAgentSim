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
    HBM_PREFIX_ONLY = "hbm_prefix_only"  # Semantic-Hint: core prefix pinned in HBM, transient tool KV discarded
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
    retained_prefix_tokens: int = 0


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
        dram_offload_watermark: float = 0.70,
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
        self.dram_offload_watermark = float(dram_offload_watermark)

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
        if entry.location in (KVLocation.HBM, KVLocation.HBM_PREFIX_ONLY):
            self.hbm_used_mb = max(0.0, self.hbm_used_mb - entry.kv_mb)
        elif entry.location == KVLocation.DRAM:
            self.dram_used_mb = max(0.0, self.dram_used_mb - entry.kv_mb)
        entry.location = KVLocation.EVICTED
        entry.retained_prefix_tokens = 0
        self.eviction_count += 1

    def _trim_transient_tool_kv(self, entry: SessionKVEntry, keep_prefix_ratio: float = 0.55) -> None:
        """Semantic-Hint partial eviction: discard transient intermediate tool-output KV (~45%)
        while keeping the core dialogue prefix (~55%) pinned in HBM."""
        if entry.location != KVLocation.HBM:
            return
        keep_tokens = max(64, int(round(entry.context_tokens * keep_prefix_ratio)))
        keep_mb = self.llm.kv_footprint_mb(keep_tokens)
        freed_mb = max(0.0, entry.kv_mb - keep_mb)
        self.hbm_used_mb = max(0.0, self.hbm_used_mb - freed_mb)
        entry.kv_mb = keep_mb
        entry.retained_prefix_tokens = keep_tokens
        entry.location = KVLocation.HBM_PREFIX_ONLY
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

        # Step 1: Under cdf_lease, reclaim BE waiters & expired-lease tail waiters first
        if self.policy == "cdf_lease":
            expired = [
                e
                for e in self.entries.values()
                if e.location == KVLocation.HBM
                and e.waiting_for_tool is not None
                and e.session_id != protect_session_id
                and (e.priority == "be" or now_ms >= e.lease_expire_ms)
            ]
            for e in sorted(expired, key=lambda x: (0 if x.priority == "be" else 1, x.lease_expire_ms)):
                self._evict_entry(e)
                if self.hbm_used_mb + needed_mb <= self.hbm_capacity_mb:
                    return offload_ms

        # Step 2: Candidate waiting sessions currently holding HBM
        waiting = [
            e
            for e in self.entries.values()
            if e.location in (KVLocation.HBM, KVLocation.HBM_PREFIX_ONLY)
            and e.waiting_for_tool is not None
            and e.session_id != protect_session_id
        ]

        if self.policy == "lru_recompute":
            # Vanilla priority-agnostic LRU (can evict waiting LC sessions before BE or long-tail GR!)
            waiting.sort(key=lambda e: e.last_active_ms)
        elif self.policy == "semantic_hint":
            # Stage 2a: First trim transient intermediate tool-output blocks from HBM sessions (keeping core prefix!)
            full_hbm_waiters = [e for e in waiting if e.location == KVLocation.HBM]
            full_hbm_waiters.sort(
                key=lambda e: (0 if e.priority == "be" else 1, 0 if e.waiting_for_tool == "gr_onerec" else 1, e.last_active_ms)
            )
            for victim in full_hbm_waiters:
                if victim.priority == "be":
                    self._evict_entry(victim)
                else:
                    self._trim_transient_tool_kv(victim, keep_prefix_ratio=0.55)
                if self.hbm_used_mb + needed_mb <= self.hbm_capacity_mb:
                    return offload_ms
            # Stage 2b: Only if still over HBM budget, evict remaining core prefixes (BE first, then oldest)
            waiting = [
                e
                for e in waiting
                if e.location in (KVLocation.HBM, KVLocation.HBM_PREFIX_ONLY)
            ]
            waiting.sort(
                key=lambda e: (0 if e.priority == "be" else 1, 0 if e.waiting_for_tool == "gr_onerec" else 1, e.last_active_ms)
            )
        else:
            # cdf_lease (remaining active-lease waiters) & dram_offload: BE first, then slow GR / oldest
            waiting.sort(
                key=lambda e: (0 if e.priority == "be" else 1, 0 if e.waiting_for_tool == "gr_onerec" else 1, e.last_active_ms)
            )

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
            elif entry.location == KVLocation.HBM_PREFIX_ONLY:
                # Semantic-Hint: core prefix stayed in HBM; recompute ONLY discarded transient tool-output tokens!
                delta_mb = max(0.0, new_mb - entry.kv_mb)
                if delta_mb > 0:
                    self._make_hbm_room(delta_mb, now_ms, protect_session_id=session_id)
                    self.hbm_used_mb += delta_mb
                discarded_tokens = max(32, prev_tokens - entry.retained_prefix_tokens)
                entry.location = KVLocation.HBM
                entry.retained_prefix_tokens = 0
                recompute_ms = self.llm.predict_kv_recompute_ms(discarded_tokens)
                self.recompute_count += 1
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
            # Pin LC for historical p90 tool wait + 20ms slack; proactively release BE under pressure
            if entry.priority == "be" and self.hbm_utilization() > 0.70:
                self._evict_entry(entry)
                return 0.0
            p90_wait = self.tools.empirical_tool_cdf_ms(tool_name, percentile=90.0)
            recomp_cost = self.llm.predict_kv_recompute_ms(entry.context_tokens)
            if self.hbm_utilization() > 0.80 and p90_wait > 2.5 * recomp_cost:
                self._evict_entry(entry)
                return 0.0
            entry.lease_expire_ms = now_ms + p90_wait + 20.0
            return 0.0

        if self.policy == "semantic_hint":
            # Proactive eviction hint: immediately free finished turns; free BE or trim transient LC tool KV
            # once HBM utilization enters pressure zone (>=65% for BE, >=70% for LC GR wait).
            if is_last_turn or (entry.priority == "be" and self.hbm_utilization() >= 0.65):
                self._evict_entry(entry)
                return 0.0
            if tool_name == "gr_onerec" and self.hbm_utilization() >= 0.70:
                self._trim_transient_tool_kv(entry, keep_prefix_ratio=0.55)
                return 0.0
            return 0.0

        if self.policy == "dram_offload":
            # High-watermark async offload: keep in HBM with ZERO overhead when HBM < watermark (70%);
            # when HBM >= 70%, offload asynchronously to pinned Host DRAM during tool wait (D2H overlapped!).
            if self.hbm_utilization() >= self.dram_offload_watermark:
                return self._offload_entry_to_dram(entry)
            return 0.0

        return 0.0

    def release(self, session_id: str) -> None:
        """Free all KV resources when a session completes or is cancelled."""
        entry = self.entries.pop(session_id, None)
        if entry is None:
            return
        if entry.location in (KVLocation.HBM, KVLocation.HBM_PREFIX_ONLY):
            self.hbm_used_mb = max(0.0, self.hbm_used_mb - entry.kv_mb)
        elif entry.location == KVLocation.DRAM:
            self.dram_used_mb = max(0.0, self.dram_used_mb - entry.kv_mb)
