"""Strict Open-Loop Inhomogeneous Poisson Workload & Arrival Trace Generator.

Strictly enforces Rule B (`PROJECT_SPEC.md`): NEVER uses closed-loop worker pools.
Generates deterministic, replayable Arrival Trace files (JSONL) so BOTH the
discrete-event simulator (`rec_sim/core/session_engine.py`) and the live 2-GPU
ground-truth deployment (`ground_truth/run_mini_dual_mode.py`) replay the
EXACT SAME request arrival timestamps, user IDs, and trajectory specifications.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class ArrivalEvent:
    """One deterministic open-loop request arrival shared by simulator and ground-truth."""

    req_id: str
    request_type: str  # "lc_chat" | "feed"
    arrival_time_ms: float
    user_id: int
    session_id: str
    branch_path: str  # "ann_dlrm" | "gr_dlrm" | "ann_gr_dlrm" | "traditional_fallback"
    turn_prompt_tokens: List[int] = field(default_factory=list)
    turn_decode_tokens: List[int] = field(default_factory=list)
    tool_sequence: List[str] = field(default_factory=list)
    ndcg_at_10: float = 0.0
    hit_at_10: float = 0.0
    fallback_ndcg_at_10: float = 0.0
    fallback_hit_at_10: float = 0.0
    early_exit_turn1_ndcg_at_10: float = 0.0
    early_exit_turn1_hit_at_10: float = 0.0


class TrajectoryLookupTable:
    """Loads Phase 1 `data/traces/offline_trajectories.parquet` for fast branch lookup."""

    def __init__(self, parquet_path: str | Path = "data/traces/offline_trajectories.parquet") -> None:
        p = Path(parquet_path)
        if not p.exists():
            raise FileNotFoundError(f"Offline trajectory table not found: {p}")
        self.df = pd.read_parquet(p)
        self.session_ids: List[str] = sorted(self.df["session_id"].unique().tolist())
        self._by_sess_branch: Dict[tuple[str, str], Dict[str, Any]] = {}
        for row in self.df.to_dict(orient="records"):
            row["turn_prompt_tokens"] = [int(x) for x in row["turn_prompt_tokens"]]
            row["turn_decode_tokens"] = [int(x) for x in row["turn_decode_tokens"]]
            row["tool_sequence"] = [str(x) for x in row["tool_sequence"]]
            self._by_sess_branch[(str(row["session_id"]), str(row["branch_path"]))] = row

    def get(self, session_id: str, branch_path: str) -> Dict[str, Any]:
        return self._by_sess_branch[(session_id, branch_path)]

    def mean_quality(self, branch_path: str) -> tuple[float, float]:
        sub = self.df[self.df["branch_path"] == branch_path]
        if sub.empty:
            return 0.0, 0.0
        return float(sub["ndcg_at_10"].mean()), float(sub["hit_at_10"].mean())


def _sample_inhomogeneous_poisson_ms(
    base_qps: float,
    duration_s: float,
    bursts: Sequence[Dict[str, Any]],
    multiplier_key: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate exact inhomogeneous Poisson arrivals via Lewis-Shedler thinning."""
    if base_qps <= 0.0 or duration_s <= 0.0:
        return np.empty(0, dtype=np.float64)

    max_mult = 1.0
    for b in bursts:
        max_mult = max(max_mult, float(b.get(multiplier_key, 1.0)))
    lambda_max = base_qps * max_mult

    # Draw homogeneous Poisson at lambda_max
    expected = int(lambda_max * duration_s * 1.4) + 64
    gaps = rng.exponential(1.0 / lambda_max, size=expected)
    times = np.cumsum(gaps)
    while len(times) == 0 or times[-1] < duration_s:
        extra = rng.exponential(1.0 / lambda_max, size=max(64, int(lambda_max * duration_s * 0.5)))
        offset = float(times[-1]) if len(times) else 0.0
        times = np.concatenate([times, offset + np.cumsum(extra)])
    times = times[times < duration_s]

    if max_mult <= 1.0 + 1e-9:
        return times * 1000.0

    # Thin each candidate timestamp t with probability lambda(t) / lambda_max
    keep = np.zeros(len(times), dtype=bool)
    u = rng.random(len(times))
    for i, t in enumerate(times):
        mult = 1.0
        for b in bursts:
            if float(b["start_second"]) <= t < float(b["end_second"]):
                mult = max(mult, float(b.get(multiplier_key, 1.0)))
        keep[i] = u[i] < (mult / max_mult)
    return times[keep] * 1000.0


def _sample_zipf_users(n: int, pool_size: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Sample user IDs in [0, pool_size) following a Zipf(alpha) popularity curve."""
    if n == 0:
        return np.empty(0, dtype=np.int64)
    ranks = np.arange(1, pool_size + 1, dtype=np.float64)
    weights = np.power(ranks, -max(alpha, 0.01))
    probs = weights / weights.sum()
    return rng.choice(pool_size, size=n, replace=True, p=probs).astype(np.int64)


def generate_open_loop_trace(
    lc_qps: float,
    feed_qps: float,
    duration_seconds: float,
    gr_enabled: bool,
    trace_table: TrajectoryLookupTable,
    routing_policy: str = "adaptive",
    adaptive_gr_fraction: float = 0.45,
    bursts: Optional[Sequence[Dict[str, Any]]] = None,
    active_user_pool: int = 2000,
    zipf_alpha: float = 1.05,
    seed: int = 42,
) -> List[ArrivalEvent]:
    """Generate a deterministic list of sorted Open-Loop Poisson ArrivalEvents."""
    rng = np.random.default_rng(seed)
    burst_list = list(bursts or [])

    lc_times_ms = _sample_inhomogeneous_poisson_ms(
        lc_qps, duration_seconds, burst_list, "lc_multiplier", rng
    )
    feed_times_ms = _sample_inhomogeneous_poisson_ms(
        feed_qps, duration_seconds, burst_list, "feed_multiplier", rng
    )

    lc_users = _sample_zipf_users(len(lc_times_ms), active_user_pool, zipf_alpha, rng)
    feed_users = _sample_zipf_users(len(feed_times_ms), active_user_pool, zipf_alpha, rng)

    sess_pool = trace_table.session_ids
    events: List[ArrivalEvent] = []

    for idx, (t_ms, uid) in enumerate(zip(lc_times_ms.tolist(), lc_users.tolist())):
        sess_id = sess_pool[int(rng.integers(0, len(sess_pool)))]
        if not gr_enabled or routing_policy == "ann_only":
            branch = "ann_dlrm"
        elif routing_policy == "gr_only":
            branch = "gr_dlrm"
        else:
            # Adaptive routing: split across gr_dlrm, ann_gr_dlrm, and ann_dlrm
            r = float(rng.random())
            if r < adaptive_gr_fraction * 0.65:
                branch = "gr_dlrm"
            elif r < adaptive_gr_fraction:
                branch = "ann_gr_dlrm"
            else:
                branch = "ann_dlrm"

        rec = trace_table.get(sess_id, branch)
        fb = trace_table.get(sess_id, "traditional_fallback")
        ee1 = trace_table.get(sess_id, "early_exit_turn1")
        events.append(
            ArrivalEvent(
                req_id=f"lc_{idx:06d}",
                request_type="lc_chat",
                arrival_time_ms=round(float(t_ms), 4),
                user_id=int(uid),
                session_id=sess_id,
                branch_path=branch,
                turn_prompt_tokens=list(rec["turn_prompt_tokens"]),
                turn_decode_tokens=list(rec["turn_decode_tokens"]),
                tool_sequence=list(rec["tool_sequence"]),
                ndcg_at_10=float(rec["ndcg_at_10"]),
                hit_at_10=float(rec["hit_at_10"]),
                fallback_ndcg_at_10=float(fb["ndcg_at_10"]),
                fallback_hit_at_10=float(fb["hit_at_10"]),
                early_exit_turn1_ndcg_at_10=float(ee1["ndcg_at_10"]),
                early_exit_turn1_hit_at_10=float(ee1["hit_at_10"]),
            )
        )

    for idx, (t_ms, uid) in enumerate(zip(feed_times_ms.tolist(), feed_users.tolist())):
        sess_id = sess_pool[int(uid) % len(sess_pool)]
        be_branch = "gr_dlrm" if gr_enabled else "ann_dlrm"
        rec = trace_table.get(sess_id, be_branch)
        fb = trace_table.get(sess_id, "traditional_fallback")
        events.append(
            ArrivalEvent(
                req_id=f"feed_{idx:06d}",
                request_type="feed",
                arrival_time_ms=round(float(t_ms), 4),
                user_id=int(uid),
                session_id=sess_id,
                branch_path=be_branch,
                turn_prompt_tokens=list(rec["turn_prompt_tokens"]),
                turn_decode_tokens=list(rec["turn_decode_tokens"]),
                tool_sequence=list(rec["tool_sequence"]),
                ndcg_at_10=float(rec["ndcg_at_10"]),
                hit_at_10=float(rec["hit_at_10"]),
                fallback_ndcg_at_10=float(fb["ndcg_at_10"]),
                fallback_hit_at_10=float(fb["hit_at_10"]),
            )
        )

    events.sort(key=lambda e: (e.arrival_time_ms, 0 if e.request_type == "lc_chat" else 1))
    return events


def save_arrival_trace(events: Sequence[ArrivalEvent], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(asdict(ev)) + "\n")
    return p


def load_arrival_trace(path: str | Path) -> List[ArrivalEvent]:
    p = Path(path)
    out: List[ArrivalEvent] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(ArrivalEvent(**json.loads(line)))
    return out
