"""Feed Precomputed Candidate Cache + Forced Traditional Fallback Engine.

Implements the dual-mode Feed serving contract from `PROJECT_SPEC.md`:
  1. Foreground Feed queries check the in-memory `Feed Candidate Cache` first
     (cache hit -> `<50ms` SLA, zero LLM/GR wait).
  2. Cache Miss or Stale Expiry -> IMMEDIATELY triggers Forced Traditional
     Fallback (`ANN + DLRM`, `<100ms` hard SLA), NEVER synchronously waiting
     on Small-LLM or GR-SID.
  3. Cache Miss or Low-Watermark (`remaining_screens <= low_watermark_screens`)
     enqueues an asynchronous **BE (Best-Effort)** refresh job into the Shared
     Small-LLM Pool (subject to deduplication and optional backpressure).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class FeedCacheEntry:
    user_id: int
    remaining_screens: int
    created_ms: float
    expires_ms: float
    quality_ndcg10: float
    quality_hit10: float
    source_path: str  # e.g. "gr_dlrm" | "ann_dlrm" | "warm_init"


@dataclass
class FeedLookupResult:
    hit: bool
    needs_fallback: bool
    enqueue_be_refresh: bool
    quality_ndcg10: float
    quality_hit10: float
    source_path: str


class FeedCacheManager:
    """LRU + TTL in-memory Feed Candidate Cache with watermark-triggered BE refresh."""

    def __init__(
        self,
        enabled: bool = True,
        capacity_users: int = 100000,
        low_watermark_screens: int = 2,
        initial_screens_per_refill: int = 5,
        ttl_seconds: float = 300.0,
        forced_fallback_on_miss: bool = True,
    ) -> None:
        self.enabled = enabled
        self.capacity_users = max(int(capacity_users), 1)
        self.low_watermark_screens = max(int(low_watermark_screens), 0)
        self.initial_screens_per_refill = max(int(initial_screens_per_refill), 1)
        self.ttl_ms = float(ttl_seconds) * 1000.0
        self.forced_fallback_on_miss = forced_fallback_on_miss

        self._cache: OrderedDict[int, FeedCacheEntry] = OrderedDict()
        self._inflight_be_users: Dict[int, float] = {}

        # Metrics
        self.total_queries: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.stale_expiries: int = 0
        self.be_refills_triggered: int = 0
        self.be_refills_completed: int = 0

    def prewarm(
        self,
        user_ids: list[int],
        now_ms: float,
        ndcg10: float,
        hit10: float,
        source_path: str = "gr_dlrm",
        hit_fraction: float = 0.70,
    ) -> None:
        """Pre-populate a fraction of active users to represent steady-state warm Feed Cache."""
        if not self.enabled:
            return
        n_warm = min(len(user_ids), int(len(user_ids) * hit_fraction), self.capacity_users)
        for uid in user_ids[:n_warm]:
            self._cache[uid] = FeedCacheEntry(
                user_id=uid,
                remaining_screens=self.initial_screens_per_refill,
                created_ms=now_ms,
                expires_ms=now_ms + self.ttl_ms,
                quality_ndcg10=ndcg10,
                quality_hit10=hit10,
                source_path=source_path,
            )

    def query(
        self,
        user_id: int,
        now_ms: float,
        fallback_ndcg10: float,
        fallback_hit10: float,
    ) -> FeedLookupResult:
        """Query the Feed Candidate Cache for a foreground Feed arrival."""
        self.total_queries += 1
        if not self.enabled:
            self.cache_misses += 1
            return FeedLookupResult(
                hit=False,
                needs_fallback=True,
                enqueue_be_refresh=False,
                quality_ndcg10=fallback_ndcg10,
                quality_hit10=fallback_hit10,
                source_path="traditional_fallback",
            )

        entry = self._cache.get(user_id)
        if entry is not None:
            if now_ms > entry.expires_ms or entry.remaining_screens <= 0:
                self._cache.pop(user_id, None)
                self.stale_expiries += 1
                entry = None

        if entry is not None:
            # Cache HIT
            self.cache_hits += 1
            self._cache.move_to_end(user_id)
            entry.remaining_screens -= 1
            need_be = (
                entry.remaining_screens <= self.low_watermark_screens
                and user_id not in self._inflight_be_users
            )
            if need_be:
                self._inflight_be_users[user_id] = now_ms
                self.be_refills_triggered += 1
            return FeedLookupResult(
                hit=True,
                needs_fallback=False,
                enqueue_be_refresh=need_be,
                quality_ndcg10=entry.quality_ndcg10,
                quality_hit10=entry.quality_hit10,
                source_path=entry.source_path,
            )

        # Cache MISS -> Forced Traditional Fallback + Async BE Refresh
        self.cache_misses += 1
        need_be = user_id not in self._inflight_be_users
        if need_be:
            self._inflight_be_users[user_id] = now_ms
            self.be_refills_triggered += 1
        return FeedLookupResult(
            hit=False,
            needs_fallback=self.forced_fallback_on_miss,
            enqueue_be_refresh=need_be,
            quality_ndcg10=fallback_ndcg10,
            quality_hit10=fallback_hit10,
            source_path="traditional_fallback",
        )

    def complete_be_refresh(
        self,
        user_id: int,
        now_ms: float,
        ndcg10: float,
        hit10: float,
        source_path: str,
    ) -> None:
        """Install freshly computed agentic recommendations from a completed BE refresh job."""
        self._inflight_be_users.pop(user_id, None)
        if not self.enabled:
            return
        if user_id in self._cache:
            self._cache.move_to_end(user_id)
        elif len(self._cache) >= self.capacity_users:
            self._cache.popitem(last=False)
        self._cache[user_id] = FeedCacheEntry(
            user_id=user_id,
            remaining_screens=self.initial_screens_per_refill,
            created_ms=now_ms,
            expires_ms=now_ms + self.ttl_ms,
            quality_ndcg10=ndcg10,
            quality_hit10=hit10,
            source_path=source_path,
        )
        self.be_refills_completed += 1

    def cancel_be_refresh(self, user_id: int) -> None:
        self._inflight_be_users.pop(user_id, None)

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / max(self.total_queries, 1)

    @property
    def miss_rate(self) -> float:
        return self.cache_misses / max(self.total_queries, 1)
