"""Strict Open-Loop Inhomogeneous Poisson Workload & Arrival Trace Generator.

Strictly enforces Rule B (`PROJECT_SPEC.md`): NEVER uses closed-loop worker pools.
Generates deterministic, replayable Arrival Trace files (JSONL) so BOTH the
discrete-event simulator (`rec_sim/core/session_engine.py`) and the live 2-GPU
ground-truth deployment (`ground_truth/run_mini_dual_mode.py`) replay the
EXACT SAME request arrival timestamps, user IDs, and trajectory specifications.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    k_candidates_override: Optional[int] = None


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


def parse_custom_trace_content(
    content: str,
    fmt: str = "auto",
    trace_table: Optional[TrajectoryLookupTable] = None,
    gr_enabled: bool = True,
    routing_policy: str = "adaptive",
    adaptive_gr_fraction: float = 0.45,
    seed: int = 42,
) -> Tuple[List[ArrivalEvent], Dict[str, Any]]:
    """Parse real production traffic traces (CSV or JSONL) into deterministic ArrivalEvents.

    Supported columns / JSON keys:
      - `timestamp_s` (or `timestamp_ms` / `arrival_time_ms`) [required]
      - `req_type` (or `request_type`): `"lc_chat"` | `"feed"` | `"recsys"` (default `"recsys"` / `"feed"`)
      - `user_id` (optional int)
      - `k_candidates` (optional int, overrides candidate count K for downstream tools)
      - `prompt_tokens` (optional int or list[int] for LLM sessions)
      - `decode_tokens` (optional int or list[int] for LLM sessions)
      - `branch_path` (optional str)
    """
    text = content.strip()
    if not text:
        raise ValueError("Uploaded trace content is empty.")

    detected_fmt = fmt.lower().strip()
    if detected_fmt == "auto":
        first_line = text.splitlines()[0].strip()
        detected_fmt = "jsonl" if first_line.startswith("{") else "csv"

    raw_rows: List[Dict[str, Any]] = []
    if detected_fmt == "jsonl":
        for line_no, line in enumerate(text.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} must be a JSON object.")
            raw_rows.append(obj)
    elif detected_fmt == "csv":
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            cleaned = {str(k).strip(): v for k, v in row.items() if k is not None}
            if any(str(v).strip() for v in cleaned.values()):
                raw_rows.append(cleaned)
    else:
        raise ValueError(f"Unsupported trace format '{fmt}'; expected 'auto', 'csv', or 'jsonl'.")

    if not raw_rows:
        raise ValueError("No valid trace rows parsed.")

    rng = np.random.default_rng(seed)
    sess_pool = trace_table.session_ids if trace_table is not None else ["sess_0000"]

    def _parse_int_list(val: Any, default_list: List[int]) -> List[int]:
        if val is None or val == "":
            return list(default_list)
        if isinstance(val, list):
            return [max(1, int(x)) for x in val]
        s = str(val).strip()
        if s.startswith("["):
            parsed = json.loads(s)
            return [max(1, int(x)) for x in parsed]
        num = max(1, int(round(float(s))))
        # Expand scalar token count into realistic 2-turn or 3-turn progression
        return [num, num + 192, num + 320] if len(default_list) >= 3 else [num]

    events: List[ArrivalEvent] = []
    min_ts_ms: Optional[float] = None
    max_ts_ms: float = 0.0
    lc_count = 0
    feed_count = 0
    recsys_count = 0

    for idx, row in enumerate(raw_rows):
        # Timestamp extraction
        if row.get("arrival_time_ms") not in (None, ""):
            ts_ms = float(row["arrival_time_ms"])
        elif row.get("timestamp_ms") not in (None, ""):
            ts_ms = float(row["timestamp_ms"])
        elif row.get("timestamp_s") not in (None, ""):
            ts_ms = float(row["timestamp_s"]) * 1000.0
        else:
            raise ValueError(f"Row {idx + 1} missing timestamp (`timestamp_s`, `timestamp_ms`, or `arrival_time_ms`).")

        if min_ts_ms is None or ts_ms < min_ts_ms:
            min_ts_ms = ts_ms
        if ts_ms > max_ts_ms:
            max_ts_ms = ts_ms

        raw_type = str(row.get("req_type") or row.get("request_type") or "recsys").strip().lower()
        if raw_type in ("lc", "lc_chat", "chat", "agent"):
            req_type = "lc_chat"
            lc_count += 1
        elif raw_type in ("feed", "home_feed"):
            req_type = "feed"
            feed_count += 1
        else:
            req_type = "recsys"
            recsys_count += 1

        uid = int(float(row["user_id"])) if row.get("user_id") not in (None, "") else int(idx % 4000)
        k_ov = int(float(row["k_candidates"])) if row.get("k_candidates") not in (None, "") else None
        if k_ov is not None:
            k_ov = max(10, min(10000, k_ov))

        sess_id = str(row.get("session_id") or sess_pool[uid % len(sess_pool)])
        branch = str(row.get("branch_path") or "").strip()
        if not branch:
            if req_type == "recsys":
                branch = "traditional_fallback"
            elif not gr_enabled or routing_policy == "ann_only":
                branch = "ann_dlrm"
            elif routing_policy == "gr_only":
                branch = "gr_dlrm"
            else:
                r = float(rng.random())
                branch = "gr_dlrm" if r < adaptive_gr_fraction * 0.65 else ("ann_gr_dlrm" if r < adaptive_gr_fraction else "ann_dlrm")

        default_p = [512, 768, 960]
        default_d = [48, 64, 96]
        default_tools = ["gr_onerec", "dlrm_ranker"] if "gr" in branch else ["ann_search", "dlrm_ranker"]
        ndcg, hit, fb_ndcg, fb_hit, ee1_ndcg, ee1_hit = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        if trace_table is not None:
            lookup_sid = sess_id if (sess_id, branch) in trace_table._by_sess_branch else sess_pool[uid % len(sess_pool)]
            lookup_branch = branch if (lookup_sid, branch) in trace_table._by_sess_branch else "ann_dlrm"
            rec = trace_table.get(lookup_sid, lookup_branch)
            fb = trace_table.get(lookup_sid, "traditional_fallback")
            ee1 = trace_table.get(lookup_sid, "early_exit_turn1")
            default_p = list(rec["turn_prompt_tokens"])
            default_d = list(rec["turn_decode_tokens"])
            default_tools = list(rec["tool_sequence"])
            ndcg, hit = float(rec["ndcg_at_10"]), float(rec["hit_at_10"])
            fb_ndcg, fb_hit = float(fb["ndcg_at_10"]), float(fb["hit_at_10"])
            ee1_ndcg, ee1_hit = float(ee1["ndcg_at_10"]), float(ee1["hit_at_10"])

        p_toks = _parse_int_list(row.get("prompt_tokens"), default_p)
        d_toks = _parse_int_list(row.get("decode_tokens"), default_d)
        # Align lengths of prompt/decode turn arrays
        n_turns = min(len(p_toks), len(d_toks))
        p_toks = p_toks[:n_turns]
        d_toks = d_toks[:n_turns]

        events.append(
            ArrivalEvent(
                req_id=f"tr_{idx:06d}",
                request_type=req_type,
                arrival_time_ms=ts_ms,
                user_id=uid,
                session_id=sess_id,
                branch_path=branch,
                turn_prompt_tokens=p_toks,
                turn_decode_tokens=d_toks,
                tool_sequence=default_tools,
                ndcg_at_10=ndcg,
                hit_at_10=hit,
                fallback_ndcg_at_10=fb_ndcg,
                fallback_hit_at_10=fb_hit,
                early_exit_turn1_ndcg_at_10=ee1_ndcg,
                early_exit_turn1_hit_at_10=ee1_hit,
                k_candidates_override=k_ov,
            )
        )

    # Normalize timestamps to start at 0ms if trace uses Unix epoch / non-zero offset
    offset_ms = float(min_ts_ms or 0.0)
    if offset_ms > 1000.0:
        for ev in events:
            ev.arrival_time_ms = round(ev.arrival_time_ms - offset_ms, 4)
        span_s = max((max_ts_ms - offset_ms) / 1000.0, 1.0)
    else:
        span_s = max(max_ts_ms / 1000.0, 1.0)

    events.sort(key=lambda e: (e.arrival_time_ms, 0 if e.request_type == "lc_chat" else 1))
    meta = {
        "format": detected_fmt,
        "total_requests": len(events),
        "lc_requests": lc_count,
        "feed_requests": feed_count,
        "recsys_requests": recsys_count,
        "duration_seconds": round(span_s, 2),
        "effective_qps": round(len(events) / span_s, 2),
    }
    return events, meta


def generate_sample_production_trace_jsonl(
    mode: str = "pure_recsys",
    duration_seconds: float = 15.0,
    seed: int = 2026,
) -> str:
    """Generate a realistic built-in sample production trace (diurnal burst + varying K & tokens)."""
    rng = np.random.default_rng(seed)
    lines: List[str] = []
    if mode == "pure_recsys":
        # Non-stationary production RecSys trace: 180 QPS baseline with a 2.5x flash-burst in [5s, 9s]
        ts = _sample_inhomogeneous_poisson_ms(
            base_qps=180.0,
            duration_s=duration_seconds,
            bursts=[{"start_second": 5.0, "end_second": 9.0, "mult": 2.5}],
            multiplier_key="mult",
            rng=rng,
        )
        users = _sample_zipf_users(len(ts), 5000, 1.08, rng)
        k_choices = [100, 200, 500, 1000]
        k_probs = [0.25, 0.40, 0.25, 0.10]
        for t_ms, uid in zip(ts.tolist(), users.tolist()):
            k = int(rng.choice(k_choices, p=k_probs))
            lines.append(
                json.dumps(
                    {
                        "timestamp_s": round(t_ms / 1000.0, 4),
                        "req_type": "recsys",
                        "user_id": int(uid),
                        "k_candidates": k,
                    }
                )
            )
    else:
        # Mixed dual-mode production trace (LC chat + Feed)
        lc_ts = _sample_inhomogeneous_poisson_ms(
            base_qps=12.0,
            duration_s=duration_seconds,
            bursts=[{"start_second": 5.0, "end_second": 9.0, "mult": 2.0}],
            multiplier_key="mult",
            rng=rng,
        )
        feed_ts = _sample_inhomogeneous_poisson_ms(
            base_qps=100.0,
            duration_s=duration_seconds,
            bursts=[{"start_second": 5.0, "end_second": 9.0, "mult": 2.0}],
            multiplier_key="mult",
            rng=rng,
        )
        lc_users = _sample_zipf_users(len(lc_ts), 4000, 1.05, rng)
        feed_users = _sample_zipf_users(len(feed_ts), 4000, 1.05, rng)
        records = []
        for t_ms, uid in zip(lc_ts.tolist(), lc_users.tolist()):
            p0 = int(rng.choice([384, 512, 768, 1024], p=[0.2, 0.4, 0.25, 0.15]))
            d0 = int(rng.choice([32, 48, 64, 96], p=[0.25, 0.35, 0.25, 0.15]))
            records.append(
                (
                    t_ms,
                    {
                        "timestamp_s": round(t_ms / 1000.0, 4),
                        "req_type": "lc_chat",
                        "user_id": int(uid),
                        "k_candidates": int(rng.choice([100, 200, 500])),
                        "prompt_tokens": [p0, p0 + 192, p0 + 320],
                        "decode_tokens": [d0, d0 + 16, d0 + 32],
                    },
                )
            )
        for t_ms, uid in zip(feed_ts.tolist(), feed_users.tolist()):
            records.append(
                (
                    t_ms,
                    {
                        "timestamp_s": round(t_ms / 1000.0, 4),
                        "req_type": "feed",
                        "user_id": int(uid),
                        "k_candidates": int(rng.choice([100, 200])),
                    },
                )
            )
        records.sort(key=lambda x: x[0])
        lines = [json.dumps(r) for _, r in records]
    return "\n".join(lines)
