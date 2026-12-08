#!/usr/bin/env python3
"""Phase 2 Mini End-to-End Ground-Truth Calibration Deployment (3x Tesla V100S-32GB).

Deploys a REAL isolated dual-mode agentic recommendation serving mini-cluster on 1 Slurm node
(3x V100S-32GB, strictly using `.venv` with vLLM 0.8.5.post1 float16 TP=1):
  - GPU 0 (`CUDA_VISIBLE_DEVICES=<id0>`): Live vLLM OpenAI-compatible HTTP server
    serving `Qwen/Qwen2.5-3B-Instruct` (`--max-num-seqs 32`, `--no-enable-prefix-caching`,
    shared LC + BE FCFS pool matching simulator `max_num_seqs=32`).
  - GPU 1 (`CUDA_VISIBLE_DEVICES=<id1>`): Dedicated isolated Python gRPC process serving
    ONLY real PyTorch `DLRMModel` (K=100), eliminating GR-SID GIL interference on Feed fallback.
  - GPU 2 (`CUDA_VISIBLE_DEVICES=<id2>`): Dedicated isolated Python gRPC process serving
    ONLY real 4-layer OneRec `GR-SID` Prefix-Trie Beam Search (`Qwen/Qwen2.5-0.5B-Instruct`,
    100K real SIDs, beam=16).
  - Host CPU: Async `asyncio` + `grpcio` orchestrator, real **1,000,000-item FAISS IVF-Flat**
    index built from local `amazon-reviews`, and real in-memory `FeedCacheManager`
    with forced `FAISS + DLRM` fallback on cache miss.

Replays deterministic Open-Loop Poisson Arrival Trace files (`trace_<scenario>.jsonl`)
across 2 topologies (`gr_enabled=False`, `gr_enabled=True`) x 3 healthy-to-near-saturation
load levels (low / medium / near-saturation) with strictly symmetric metric attribution
and logs exact per-stage timestamps into `data/ground_truth/gt_<scenario>_*.parquet`
and `gt_summary.json`.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiohttp
import grpc
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from profiler.common import (
    configure_scratch_caches,
    detect_gpu_info,
    ensure_slurm_or_explicit_override,
    prefetch_hf_model_with_retry,
    select_torch_dtype_name,
    utc_now_iso,
)
from profiler.tool_microbench import (
    ANNSearchPlugin,
    DLRMRankerPlugin,
    GROneRecSIDPlugin,
    load_real_item_catalog,
)
from rec_sim.config import ToolNodeConfig, load_cluster_config
from rec_sim.core.feed_cache_fallback import FeedCacheManager
from rec_sim.core.workload_generator import (
    ArrivalEvent,
    TrajectoryLookupTable,
    generate_open_loop_trace,
    save_arrival_trace,
)
from rec_sim.tool_registry import ToolRequest

# Physically grounded V100S-32GB (Qwen2.5-3B-Instruct FP16) SLA & batching alignment constants:
# Single-session bs=1 3-turn physical floor is ~2.4-2.6s on V100S -> E2E SLA = 6.0s, TTFT SLA = 0.5s.
CALIBRATION_MAX_NUM_SEQS = 32
CALIBRATION_SLA_LC_E2E_MS = 6000.0
CALIBRATION_SLA_LC_TTFT_MS = 500.0


@dataclass
class CalibrationScenario:
    name: str
    gr_enabled: bool
    lc_qps: float
    feed_qps: float
    duration_seconds: float
    warmup_seconds: float = 10.0
    adaptive_gr_fraction: float = 0.50
    beam_width: int = 16
    warm_cache_fraction: float = 0.85
    seed: int = 42


# Simulator-verified 3-regime load tiers covering:
#   - low  : Goodput attainment > 90% (healthy continuous batching, TTFT p99 < 200ms)
#   - med  : Goodput attainment ~50-65% (clear batching slowdown, moderate queueing)
#   - high : Near-saturation Goodput ~15-30% (real queueing without runaway collapse)
# Every scenario runs a 10s warmup + >=120-155 steady-state LC sessions for stable p99 estimation
# (total live replay across all 6 scenarios = 800s ≈ 13.3 min -> total job ~20-24 min).
DEFAULT_SCENARIOS: List[CalibrationScenario] = [
    CalibrationScenario(
        "gr_off_low", False, lc_qps=0.85, feed_qps=5.0, duration_seconds=175.0,
        warmup_seconds=10.0, warm_cache_fraction=0.88, seed=101,
    ),
    CalibrationScenario(
        "gr_off_med", False, lc_qps=1.30, feed_qps=11.0, duration_seconds=125.0,
        warmup_seconds=10.0, warm_cache_fraction=0.80, seed=102,
    ),
    CalibrationScenario(
        "gr_off_high", False, lc_qps=1.70, feed_qps=16.0, duration_seconds=100.0,
        warmup_seconds=10.0, warm_cache_fraction=0.75, seed=103,
    ),
    CalibrationScenario(
        "gr_on_low", True, lc_qps=0.85, feed_qps=5.0, duration_seconds=175.0,
        warmup_seconds=10.0, warm_cache_fraction=0.88, seed=201,
    ),
    CalibrationScenario(
        "gr_on_med", True, lc_qps=1.30, feed_qps=11.0, duration_seconds=125.0,
        warmup_seconds=10.0, warm_cache_fraction=0.80, seed=202,
    ),
    CalibrationScenario(
        "gr_on_high", True, lc_qps=1.70, feed_qps=16.0, duration_seconds=100.0,
        warmup_seconds=10.0, warm_cache_fraction=0.75, seed=203,
    ),
]


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_gpu1_dlrm_grpc_server(port: int, dtype_name: str, bind_host: str = "127.0.0.1") -> None:
    """Dedicated isolated GPU process serving ONLY real PyTorch DLRM over gRPC (zero GR GIL interference)."""
    os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"

    dlrm = DLRMRankerPlugin(
        ToolNodeConfig(name="dlrm_ranker", enabled=True, num_replicas=1),
        dtype_name=dtype_name,
        device="cuda:0",
    )
    dlrm.setup()
    for _ in range(5):
        dlrm.invoke(ToolRequest("w", 0, {"batch_requests": 1, "k_candidates": 100}))

    dlrm_lock = threading.Lock()
    server = grpc.server(ThreadPoolExecutor(max_workers=16))

    def _handle_dlrm(req_bytes: bytes, context: grpc.ServicerContext) -> bytes:
        body = json.loads(req_bytes.decode("utf-8"))
        t0 = time.perf_counter()
        with dlrm_lock:
            resp = dlrm.invoke(
                ToolRequest(
                    session_id=str(body.get("session_id", "s")),
                    turn_idx=int(body.get("turn_idx", 0)),
                    payload={"batch_requests": 1, "k_candidates": int(body.get("k_candidates", 100))},
                )
            )
        t1 = time.perf_counter()
        return json.dumps(
            {"ok": True, "gpu_ms": resp.latency_ms, "total_srv_ms": (t1 - t0) * 1000.0, "n": len(resp.items)}
        ).encode("utf-8")

    def _handle_health(req_bytes: bytes, context: grpc.ServicerContext) -> bytes:
        return b'{"status":"ready"}'

    generic_handler = grpc.method_handlers_generic_handler(
        "recagentsim.DLRMService",
        {
            "DLRMRank": grpc.unary_unary_rpc_method_handler(
                _handle_dlrm, request_deserializer=lambda b: b, response_serializer=lambda b: b
            ),
            "Health": grpc.unary_unary_rpc_method_handler(
                _handle_health, request_deserializer=lambda b: b, response_serializer=lambda b: b
            ),
        },
    )
    server.add_generic_rpc_handlers((generic_handler,))
    server.add_insecure_port(f"{bind_host}:{port}")
    server.start()
    print(f"[GPU-DLRM] Dedicated gRPC server listening on {bind_host}:{port}", flush=True)
    server.wait_for_termination()


def run_gpu2_gr_grpc_server(
    port: int,
    cluster_config_path: str,
    gr_model_dir: str,
    dtype_name: str,
    beam_width: int,
    bind_host: str = "127.0.0.1",
    cache_root: str = "/tmp/cswjyu_recagentsim_cache",
) -> None:
    """Dedicated isolated GPU process serving ONLY real OneRec 4-layer GR-SID over gRPC."""
    os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
    configure_scratch_caches(cache_root)
    cluster_cfg = load_cluster_config(cluster_config_path)

    resolved_model_dir = gr_model_dir
    if not Path(resolved_model_dir).exists():
        resolved_model_dir = prefetch_hf_model_with_retry(resolved_model_dir, max_retries=6, max_workers=2)

    gr = GROneRecSIDPlugin(
        ToolNodeConfig(name="gr_onerec", enabled=True, num_replicas=1, extra={"beam_width": beam_width}),
        cluster_cfg=cluster_cfg,
        model_name=resolved_model_dir,
        dtype_name=dtype_name,
        device="cuda:0",
    )
    gr.setup()
    for _ in range(3):
        gr.invoke(ToolRequest("w", 0, {"beam_width": beam_width, "prompt_len": 128, "batch_size": 1}))

    gr_lock = threading.Lock()
    server = grpc.server(ThreadPoolExecutor(max_workers=16))

    def _handle_gr(req_bytes: bytes, context: grpc.ServicerContext) -> bytes:
        body = json.loads(req_bytes.decode("utf-8"))
        t0 = time.perf_counter()
        with gr_lock:
            resp = gr.invoke(
                ToolRequest(
                    session_id=str(body.get("session_id", "s")),
                    turn_idx=int(body.get("turn_idx", 0)),
                    payload={
                        "beam_width": int(body.get("beam_width", beam_width)),
                        "prompt_len": int(body.get("prompt_len", 128)),
                        "batch_size": 1,
                    },
                )
            )
        t1 = time.perf_counter()
        return json.dumps(
            {
                "ok": True,
                "gpu_ms": resp.metadata.get("gpu_ms", 0.0),
                "trie_py_ms": resp.metadata.get("trie_python_ms", 0.0),
                "total_srv_ms": (t1 - t0) * 1000.0,
                "n": len(resp.items),
            }
        ).encode("utf-8")

    def _handle_health(req_bytes: bytes, context: grpc.ServicerContext) -> bytes:
        return b'{"status":"ready"}'

    generic_handler = grpc.method_handlers_generic_handler(
        "recagentsim.GRService",
        {
            "GRRetrieve": grpc.unary_unary_rpc_method_handler(
                _handle_gr, request_deserializer=lambda b: b, response_serializer=lambda b: b
            ),
            "Health": grpc.unary_unary_rpc_method_handler(
                _handle_health, request_deserializer=lambda b: b, response_serializer=lambda b: b
            ),
        },
    )
    server.add_generic_rpc_handlers((generic_handler,))
    server.add_insecure_port(f"{bind_host}:{port}")
    server.start()
    print(f"[GPU-GR] Dedicated gRPC server listening on {bind_host}:{port}", flush=True)
    server.wait_for_termination()


def start_vllm_server_gpu0(
    model_dir: str,
    served_name: str,
    port: int,
    dtype_name: str,
    gpu_id: str,
    supports_bf16: bool,
    max_num_seqs: int,
    log_path: Path,
) -> subprocess.Popen[Any]:
    """Launch real vLLM OpenAI-compatible HTTP server on GPU 0 with explicit `--max-num-seqs`."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["no_proxy"] = "localhost,127.0.0.1,::1"
    env["NO_PROXY"] = "localhost,127.0.0.1,::1"
    if not supports_bf16:
        env["VLLM_USE_V1"] = "0"
        env["VLLM_ATTENTION_BACKEND"] = "XFORMERS"

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_dir,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--dtype",
        dtype_name,
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(int(max_num_seqs)),
        "--gpu-memory-utilization",
        "0.80",
        "--trust-remote-code",
        "--disable-log-requests",
    ]
    if supports_bf16:
        cmd.extend(["--enable-chunked-prefill", "--max-num-batched-tokens", "1024", "--no-enable-prefix-caching"])
    else:
        # Explicitly disable prefix caching on Volta sm_70 to match simulator `enable_prefix_caching=False`
        cmd.extend(["--no-enable-prefix-caching"])

    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    return proc


def start_gpu1_dlrm_process(
    port: int,
    dtype_name: str,
    gpu_id: str,
    log_path: Path,
) -> subprocess.Popen[Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["no_proxy"] = "localhost,127.0.0.1,::1"
    env["NO_PROXY"] = "localhost,127.0.0.1,::1"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-dlrm",
        "--worker-port",
        str(port),
        "--dtype",
        dtype_name,
    ]
    log_file = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)


def start_gpu2_gr_process(
    port: int,
    cluster_config_path: str,
    gr_model_dir: str,
    dtype_name: str,
    beam_width: int,
    gpu_id: str,
    log_path: Path,
) -> subprocess.Popen[Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["no_proxy"] = "localhost,127.0.0.1,::1"
    env["NO_PROXY"] = "localhost,127.0.0.1,::1"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-gr",
        "--worker-port",
        str(port),
        "--cluster-config",
        cluster_config_path,
        "--gr-model-dir",
        gr_model_dir,
        "--dtype",
        dtype_name,
        "--beam-width",
        str(beam_width),
    ]
    log_file = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)


async def wait_for_vllm_ready(port: int, timeout_s: float = 240.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.perf_counter() + timeout_s
    async with aiohttp.ClientSession(trust_env=False) as sess:
        while time.perf_counter() < deadline:
            try:
                async with sess.get(url, timeout=aiohttp.ClientTimeout(total=3)) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(1.5)
    raise TimeoutError(f"vLLM server on port {port} did not become healthy within {timeout_s}s")


async def wait_for_grpc_ready(endpoint: str, service_name: str, timeout_s: float = 300.0) -> None:
    channel = grpc.aio.insecure_channel(
        endpoint, options=[("grpc.enable_http_proxy", 0)]
    )
    stub = channel.unary_unary(
        f"/{service_name}/Health",
        request_serializer=lambda b: b,
        response_deserializer=lambda b: b,
    )
    deadline = time.perf_counter() + timeout_s
    try:
        while time.perf_counter() < deadline:
            try:
                resp = await stub(b"{}", timeout=3.0)
                if b"ready" in resp:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.5)
    finally:
        await channel.close()
    raise TimeoutError(f"gRPC server {service_name} on {endpoint} did not become ready within {timeout_s}s")


def build_exact_prompt_token_ids(tokenizer: Any, target_tokens: int) -> List[int]:
    """Build exact-length integer prompt_token_ids (`len == target_tokens`) so vLLM
    executes the EXACT token count recorded in `turn_prompt_tokens` with zero BPE drift."""
    unit = " movie recommendation preference action thriller drama sci-fi comedy"
    seed_ids = tokenizer.encode(unit, add_special_tokens=False)
    if not seed_ids:
        seed_ids = [100, 101, 102, 103]
    reps = (target_tokens // len(seed_ids)) + 2
    return (seed_ids * reps)[: max(1, int(target_tokens))]


async def call_vllm_streaming_turn(
    http_sess: aiohttp.ClientSession,
    vllm_url: str,
    model_name: str,
    prompt_token_ids: List[int],
    max_tokens: int,
) -> Tuple[float, float, int]:
    """Call real vLLM /v1/completions with exact token IDs, ignore_eos=True, and stream=True.

    Returns `(ttft_ms, total_ms, gen_tokens)` where `gen_tokens == max_tokens`.
    """
    payload = {
        "model": model_name,
        "prompt": prompt_token_ids,
        "max_tokens": max(1, int(max_tokens)),
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    chunks = 0
    async with http_sess.post(vllm_url, json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            chunks += 1
    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) if first_tok_t is not None else (t_end - t0)) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    return ttft_ms, total_ms, max(chunks, 1)


async def replay_scenario_live(
    scenario: CalibrationScenario,
    events: Sequence[ArrivalEvent],
    vllm_port: int,
    dlrm_endpoint: str,
    gr_endpoint: str,
    served_llm_name: str,
    tokenizer: Any,
    ann_plugin: ANNSearchPlugin,
    ann_executor: ThreadPoolExecutor,
    trace_table: TrajectoryLookupTable,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Replay an exact Open-Loop Poisson ArrivalEvent trace against isolated V100S servers."""
    vllm_url = f"http://127.0.0.1:{vllm_port}/v1/completions"
    dlrm_channel = grpc.aio.insecure_channel(
        dlrm_endpoint, options=[("grpc.enable_http_proxy", 0)]
    )
    gr_channel = grpc.aio.insecure_channel(
        gr_endpoint, options=[("grpc.enable_http_proxy", 0)]
    )
    dlrm_stub = dlrm_channel.unary_unary(
        "/recagentsim.DLRMService/DLRMRank",
        request_serializer=lambda b: b,
        response_deserializer=lambda b: b,
    )
    gr_stub = gr_channel.unary_unary(
        "/recagentsim.GRService/GRRetrieve",
        request_serializer=lambda b: b,
        response_deserializer=lambda b: b,
    )

    # Pre-cache exact-length integer prompt_token_ids (zero BPE drift vs simulator)
    prompt_cache: Dict[int, List[int]] = {}
    for ev in events:
        for plen in ev.turn_prompt_tokens:
            if plen not in prompt_cache:
                prompt_cache[plen] = build_exact_prompt_token_ids(tokenizer, plen)

    # Warm Feed Cache bit-identically to WholeSessionSimulator using the exact same `feed_users` order
    feed_cache = FeedCacheManager(
        enabled=True,
        capacity_users=100000,
        low_watermark_screens=2,
        ttl_seconds=300.0,
        forced_fallback_on_miss=True,
    )
    feed_users = list(dict.fromkeys(e.user_id for e in events if e.request_type == "feed"))
    if feed_users:
        warm_branch = "gr_dlrm" if scenario.gr_enabled else "ann_dlrm"
        w_ndcg, w_hit = trace_table.mean_quality(warm_branch)
        feed_cache.prewarm(
            feed_users,
            now_ms=0.0,
            ndcg10=w_ndcg,
            hit10=w_hit,
            source_path=warm_branch,
            hit_fraction=scenario.warm_cache_fraction,
        )

    loop = asyncio.get_running_loop()
    lc_records: List[Dict[str, Any]] = []
    feed_records: List[Dict[str, Any]] = []
    be_tasks: List[asyncio.Task[Any]] = []
    lc_sem = asyncio.Semaphore(128)

    connector = aiohttp.TCPConnector(limit=256)
    async with aiohttp.ClientSession(connector=connector, trust_env=False) as http_sess:
        # Warmup vLLM with 2 quick calls before starting open-loop clock
        await call_vllm_streaming_turn(http_sess, vllm_url, served_llm_name, prompt_cache[min(prompt_cache)], 8)
        await call_vllm_streaming_turn(http_sess, vllm_url, served_llm_name, prompt_cache[min(prompt_cache)], 8)

        t0_wall = time.perf_counter()

        async def _call_ann(q_idx: int) -> float:
            ta0 = time.perf_counter()
            await loop.run_in_executor(
                ann_executor,
                lambda: ann_plugin.invoke(ToolRequest("ann", 0, {"mode": "faiss_ivf", "query_idx": q_idx, "top_k": 100})),
            )
            return (time.perf_counter() - ta0) * 1000.0

        async def _call_dlrm(sess_id: str, turn_idx: int) -> float:
            # Client-observed gRPC RTT + isolated GPU-1 DLRM kernel time (symmetric with simulator)
            td0 = time.perf_counter()
            req_b = json.dumps({"session_id": sess_id, "turn_idx": turn_idx, "k_candidates": 100}).encode("utf-8")
            await dlrm_stub(req_b)
            return (time.perf_counter() - td0) * 1000.0

        async def _call_gr(sess_id: str, turn_idx: int) -> float:
            # Client-observed gRPC RTT + isolated GPU-2 GR-SID execution time (symmetric with simulator)
            tg0 = time.perf_counter()
            req_b = json.dumps(
                {"session_id": sess_id, "turn_idx": turn_idx, "beam_width": scenario.beam_width, "prompt_len": 128}
            ).encode("utf-8")
            await gr_stub(req_b)
            return (time.perf_counter() - tg0) * 1000.0

        async def _run_be_refresh(ev: ArrivalEvent) -> None:
            # BE refresh slices Turn-1 & Turn-2 (skips Turn-3 explanation synthesis)
            try:
                p_toks = ev.turn_prompt_tokens[:2]
                d_toks = ev.turn_decode_tokens[:2]
                for t_idx, (plen, dlen) in enumerate(zip(p_toks, d_toks)):
                    await call_vllm_streaming_turn(http_sess, vllm_url, served_llm_name, prompt_cache[plen], dlen)
                    if t_idx == 0:
                        if "gr_onerec" in ev.tool_sequence and scenario.gr_enabled:
                            await _call_gr(ev.session_id, 0)
                        else:
                            await _call_ann(ev.user_id)
                    elif t_idx == 1 and "dlrm_ranker" in ev.tool_sequence:
                        await _call_dlrm(ev.session_id, 1)
                now_ms = (time.perf_counter() - t0_wall) * 1000.0
                feed_cache.complete_be_refresh(ev.user_id, now_ms, ev.ndcg_at_10, ev.hit_at_10, ev.branch_path)
            except asyncio.CancelledError:
                return

        async def _handle_lc(ev: ArrivalEvent) -> None:
            sched_t = t0_wall + ev.arrival_time_ms / 1000.0
            now = time.perf_counter()
            if sched_t > now:
                await asyncio.sleep(sched_t - now)
            t_arrive = time.perf_counter()

            # Strictly local JSON parse + prompt assembly only (symmetric with simulator `sample_local_control_ms`)
            orch_ms = 0.0
            llm_total_ms = 0.0
            llm_ttft_first: Optional[float] = None
            llm_decode_ms = 0.0
            tool_ann_ms = 0.0
            tool_gr_ms = 0.0
            tool_dlrm_ms = 0.0
            total_gen = 0

            async with lc_sem:
                for t_idx, (plen, dlen) in enumerate(zip(ev.turn_prompt_tokens, ev.turn_decode_tokens)):
                    to0 = time.perf_counter()
                    _env = json.loads(
                        json.dumps({"sid": ev.req_id, "user_id": ev.user_id, "turn": t_idx, "path": ev.branch_path})
                    )
                    _prompt_meta = f"u={_env['user_id']}|t={t_idx}|p={_env['path']}|len={plen}"
                    prompt_ids = prompt_cache[plen]
                    orch_ms += (time.perf_counter() - to0) * 1000.0

                    ttft_turn, tot_turn, gen_n = await call_vllm_streaming_turn(
                        http_sess, vllm_url, served_llm_name, prompt_ids, dlen
                    )
                    if llm_ttft_first is None:
                        llm_ttft_first = (time.perf_counter() - t_arrive) * 1000.0 - max(0.0, tot_turn - ttft_turn)
                    llm_total_ms += tot_turn
                    llm_decode_ms += max(0.0, tot_turn - ttft_turn)
                    total_gen += gen_n

                    # Execute downstream RecTools between turns matching DES session_engine
                    if t_idx == 0:
                        t_tools = [t for t in ev.tool_sequence if t in ("ann_search", "gr_onerec")]
                        if len(t_tools) == 2:
                            a_ms, g_ms = await asyncio.gather(
                                _call_ann(ev.user_id), _call_gr(ev.session_id, 0)
                            )
                            tool_ann_ms += a_ms
                            tool_gr_ms += g_ms
                        elif t_tools == ["gr_onerec"]:
                            tool_gr_ms += await _call_gr(ev.session_id, 0)
                        elif t_tools == ["ann_search"]:
                            tool_ann_ms += await _call_ann(ev.user_id)
                    elif t_idx == 1 and "dlrm_ranker" in ev.tool_sequence:
                        tool_dlrm_ms += await _call_dlrm(ev.session_id, 1)

            t_done = time.perf_counter()
            e2e_ms = (t_done - t_arrive) * 1000.0
            lc_records.append(
                {
                    "req_id": ev.req_id,
                    "user_id": ev.user_id,
                    "branch_path": ev.branch_path,
                    "arrival_ms": ev.arrival_time_ms,
                    "finish_ms": (t_done - t0_wall) * 1000.0,
                    "ttft_ms": float(llm_ttft_first if llm_ttft_first is not None else e2e_ms),
                    "e2e_ms": e2e_ms,
                    "orchestrator_ms": orch_ms,
                    "llm_total_ms": llm_total_ms,
                    "llm_decode_ms": llm_decode_ms,
                    "tool_ann_ms": tool_ann_ms,
                    "tool_gr_ms": tool_gr_ms,
                    "tool_dlrm_ms": tool_dlrm_ms,
                    "tokens_generated": total_gen,
                    "ndcg_at_10": ev.ndcg_at_10,
                    "hit_at_10": ev.hit_at_10,
                }
            )

        async def _handle_feed(ev: ArrivalEvent) -> None:
            sched_t = t0_wall + ev.arrival_time_ms / 1000.0
            now = time.perf_counter()
            if sched_t > now:
                await asyncio.sleep(sched_t - now)
            t_arrive = time.perf_counter()
            now_rel_ms = (t_arrive - t0_wall) * 1000.0

            # Local in-memory Feed cache lookup (~0.01-0.03ms, symmetric with simulator)
            lookup = feed_cache.query(
                user_id=ev.user_id,
                now_ms=now_rel_ms,
                fallback_ndcg10=ev.fallback_ndcg_at_10,
                fallback_hit10=ev.fallback_hit_at_10,
            )
            orch_ms = (time.perf_counter() - t_arrive) * 1000.0
            tool_ann_ms = 0.0
            tool_dlrm_ms = 0.0
            if not lookup.hit:
                to0 = time.perf_counter()
                _fb_env = json.loads(json.dumps({"req_id": ev.req_id, "user_id": ev.user_id, "mode": "fallback"}))
                orch_ms += (time.perf_counter() - to0) * 1000.0
                tool_ann_ms = await _call_ann(ev.user_id)
                tool_dlrm_ms = await _call_dlrm(ev.req_id, 0)

            t_done = time.perf_counter()
            feed_records.append(
                {
                    "req_id": ev.req_id,
                    "user_id": ev.user_id,
                    "arrival_ms": ev.arrival_time_ms,
                    "finish_ms": (t_done - t0_wall) * 1000.0,
                    "e2e_ms": (t_done - t_arrive) * 1000.0,
                    "cache_hit": lookup.hit,
                    "is_fallback": not lookup.hit,
                    "orchestrator_ms": orch_ms,
                    "tool_ann_ms": tool_ann_ms,
                    "tool_dlrm_ms": tool_dlrm_ms,
                    "ndcg_at_10": lookup.quality_ndcg10,
                    "hit_at_10": lookup.quality_hit10,
                }
            )
            if lookup.enqueue_be_refresh:
                be_tasks.append(asyncio.create_task(_run_be_refresh(ev)))

        fg_tasks = [
            asyncio.create_task(_handle_lc(ev) if ev.request_type == "lc_chat" else _handle_feed(ev))
            for ev in events
        ]
        await asyncio.gather(*fg_tasks)
        # Drain in-flight BE refresh tasks cleanly so zero residual load leaks into the next scenario
        if be_tasks:
            _, pending = await asyncio.wait(be_tasks, timeout=45.0)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    await dlrm_channel.close()
    await gr_channel.close()
    await asyncio.sleep(1.5)

    warmup_ms = scenario.warmup_seconds * 1000.0
    lc_df = pd.DataFrame([r for r in lc_records if r["arrival_ms"] >= warmup_ms])
    feed_df = pd.DataFrame([r for r in feed_records if r["arrival_ms"] >= warmup_ms])
    eff_span_s = max((max((e.arrival_time_ms for e in events), default=1000.0) - warmup_ms) / 1000.0, 1e-3)

    if not lc_df.empty:
        meets_slo = (lc_df["e2e_ms"] <= CALIBRATION_SLA_LC_E2E_MS) & (
            lc_df["ttft_ms"] <= CALIBRATION_SLA_LC_TTFT_MS
        )
        lc_goodput = round(float(meets_slo.sum()) / eff_span_s, 3)
        lc_slo_att = round(float(meets_slo.mean()), 4)
    else:
        lc_goodput = 0.0
        lc_slo_att = 0.0

    summary = {
        "scenario": scenario.name,
        "gr_enabled": scenario.gr_enabled,
        "lc_qps": scenario.lc_qps,
        "feed_qps": scenario.feed_qps,
        "duration_seconds": scenario.duration_seconds,
        "warmup_seconds": scenario.warmup_seconds,
        "warm_cache_fraction": scenario.warm_cache_fraction,
        "max_num_seqs": CALIBRATION_MAX_NUM_SEQS,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "ignore_eos": True,
        "sla_lc_e2e_ms": CALIBRATION_SLA_LC_E2E_MS,
        "sla_lc_ttft_ms": CALIBRATION_SLA_LC_TTFT_MS,
        "num_gpus": 3,
        "lc_completed": int(len(lc_df)),
        "feed_completed": int(len(feed_df)),
        "lc_avg_tokens_generated": round(float(lc_df["tokens_generated"].mean()), 2) if not lc_df.empty else 0.0,
        "lc_ttft_p50_ms": round(float(np.percentile(lc_df["ttft_ms"], 50)), 2) if not lc_df.empty else 0.0,
        "lc_ttft_p99_ms": round(float(np.percentile(lc_df["ttft_ms"], 99)), 2) if not lc_df.empty else 0.0,
        "lc_e2e_p50_ms": round(float(np.percentile(lc_df["e2e_ms"], 50)), 2) if not lc_df.empty else 0.0,
        "lc_e2e_p90_ms": round(float(np.percentile(lc_df["e2e_ms"], 90)), 2) if not lc_df.empty else 0.0,
        "lc_e2e_p99_ms": round(float(np.percentile(lc_df["e2e_ms"], 99)), 2) if not lc_df.empty else 0.0,
        "lc_goodput_qps": lc_goodput,
        "lc_slo_attainment": lc_slo_att,
        "feed_e2e_p50_ms": round(float(np.percentile(feed_df["e2e_ms"], 50)), 2) if not feed_df.empty else 0.0,
        "feed_e2e_p99_ms": round(float(np.percentile(feed_df["e2e_ms"], 99)), 2) if not feed_df.empty else 0.0,
        "feed_cache_hit_rate": round(feed_cache.hit_rate, 4),
        "stage_mean_ms": {
            "orchestrator": round(float(lc_df["orchestrator_ms"].mean()), 2) if not lc_df.empty else 0.0,
            "llm_total": round(float(lc_df["llm_total_ms"].mean()), 2) if not lc_df.empty else 0.0,
            "tool_ann": round(float(lc_df["tool_ann_ms"].mean()), 2) if not lc_df.empty else 0.0,
            "tool_gr": round(float(lc_df["tool_gr_ms"].mean()), 2) if not lc_df.empty else 0.0,
            "tool_dlrm": round(float(lc_df["tool_dlrm_ms"].mean()), 2) if not lc_df.empty else 0.0,
        },
    }
    return lc_df, feed_df, summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 3x V100S Isolated Mini Dual-Mode Ground-Truth Calibration.")
    p.add_argument("--cluster-config", type=str, default="configs/slurm_cluster.yaml")
    p.add_argument("--trace-parquet", type=str, default="data/traces/offline_trajectories.parquet")
    p.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--gr-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--ann-catalog-size", type=int, default=1000000)
    p.add_argument("--beam-width", type=int, default=16)
    p.add_argument("--max-num-seqs", type=int, default=CALIBRATION_MAX_NUM_SEQS)
    p.add_argument("--output-dir", type=str, default="data/ground_truth")
    p.add_argument("--cache-root", type=str, default="/tmp/cswjyu_recagentsim_cache")
    p.add_argument("--dtype", type=str, choices=["auto", "float16", "bfloat16"], default="auto")
    p.add_argument("--allow-non-slurm", action="store_true")
    # Optional remote gRPC endpoints (for multi-node idle V100S deployments e.g. gpu23 + gpu24)
    p.add_argument("--dlrm-endpoint", type=str, default="")
    p.add_argument("--gr-endpoint", type=str, default="")
    # Internal flags for isolated DLRM and GR-SID child/remote worker processes
    p.add_argument("--worker-dlrm", action="store_true")
    p.add_argument("--worker-gr", action="store_true")
    p.add_argument("--worker-port", type=int, default=0)
    p.add_argument("--bind-host", type=str, default="127.0.0.1")
    p.add_argument("--gr-model-dir", type=str, default="")
    return p.parse_args()


async def main_async(args: argparse.Namespace) -> None:
    ensure_slurm_or_explicit_override(allow_non_slurm=args.allow_non_slurm, require_gpu=True)
    configure_scratch_caches(args.cache_root)
    gpu_info = detect_gpu_info()
    dtype_name = select_torch_dtype_name(gpu_info, args.dtype)

    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if v.strip()]
    use_external_tools = bool(args.dlrm_endpoint and args.gr_endpoint)
    if not use_external_tools and len(visible) < 2:
        raise RuntimeError(
            f"Local ground-truth requires >=2 visible GPUs (or pass --dlrm-endpoint & --gr-endpoint); "
            f"got CUDA_VISIBLE_DEVICES={visible}"
        )
    gpu0_id = visible[0]

    cluster_cfg = load_cluster_config(args.cluster_config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Ensure LLM (and GR if running locally) models are cached locally in /tmp
    llm_local_dir = prefetch_hf_model_with_retry(args.llm_model, max_retries=6, max_workers=2)
    gr_local_dir = (
        "" if use_external_tools else prefetch_hf_model_with_retry(args.gr_model, max_retries=6, max_workers=2)
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(llm_local_dir, trust_remote_code=True)

    # 2) Build real 1M-item FAISS IVF-Flat on Host CPU
    print(f"[GT] Building real {args.ann_catalog_size:,}-item FAISS IVF-Flat index on Host CPU...", flush=True)
    pids, texts, cats, src_name = load_real_item_catalog(cluster_cfg, max_items=args.ann_catalog_size)
    ann_plugin = ANNSearchPlugin(
        ToolNodeConfig(name="ann_search", enabled=True, num_replicas=1),
        pids=pids,
        texts=texts,
        cats=cats,
        catalog_source=src_name,
    )
    ann_plugin.setup()
    ann_executor = ThreadPoolExecutor(max_workers=16)

    # 3) Spawn GPU-0 vLLM server (+ local isolated DLRM/GR workers unless external endpoints given)
    vllm_port = find_free_port()
    procs_to_clean: List[subprocess.Popen[Any]] = []

    vllm_proc = start_vllm_server_gpu0(
        model_dir=llm_local_dir,
        served_name=args.llm_model,
        port=vllm_port,
        dtype_name=dtype_name,
        gpu_id=gpu0_id,
        supports_bf16=bool(gpu_info.get("supports_bf16", False)),
        max_num_seqs=int(args.max_num_seqs),
        log_path=out_dir / "vllm_gpu0.log",
    )
    procs_to_clean.append(vllm_proc)

    if use_external_tools:
        dlrm_endpoint = args.dlrm_endpoint
        gr_endpoint = args.gr_endpoint
        print(
            f"[GT] Starting GPU-{gpu0_id} vLLM (port {vllm_port}, max_num_seqs={args.max_num_seqs}) "
            f"with external isolated gRPC workers DLRM={dlrm_endpoint}, GR-SID={gr_endpoint}...",
            flush=True,
        )
    else:
        gpu1_id = visible[1]
        gpu2_id = visible[2] if len(visible) >= 3 else visible[1]
        dlrm_port = find_free_port()
        gr_port = find_free_port()
        dlrm_endpoint = f"127.0.0.1:{dlrm_port}"
        gr_endpoint = f"127.0.0.1:{gr_port}"
        print(
            f"[GT] Starting local isolated GPU servers: GPU-{gpu0_id} vLLM (port {vllm_port}, max_num_seqs={args.max_num_seqs}), "
            f"GPU-{gpu1_id} DLRM (port {dlrm_port}), GPU-{gpu2_id} GR-SID (port {gr_port})...",
            flush=True,
        )
        procs_to_clean.append(
            start_gpu1_dlrm_process(
                port=dlrm_port,
                dtype_name=dtype_name,
                gpu_id=gpu1_id,
                log_path=out_dir / "dlrm_gpu1.log",
            )
        )
        procs_to_clean.append(
            start_gpu2_gr_process(
                port=gr_port,
                cluster_config_path=args.cluster_config,
                gr_model_dir=gr_local_dir,
                dtype_name=dtype_name,
                beam_width=args.beam_width,
                gpu_id=gpu2_id,
                log_path=out_dir / "gr_gpu2.log",
            )
        )

    try:
        await asyncio.gather(
            wait_for_vllm_ready(vllm_port),
            wait_for_grpc_ready(dlrm_endpoint, "recagentsim.DLRMService"),
            wait_for_grpc_ready(gr_endpoint, "recagentsim.GRService"),
        )
        print("[GT] All isolated GPU servers (vLLM, DLRM, GR-SID) are READY!", flush=True)

        trace_table = TrajectoryLookupTable(args.trace_parquet)
        all_summaries: List[Dict[str, Any]] = []

        for sc in DEFAULT_SCENARIOS:
            print(
                f"\n[GT] === Running Scenario {sc.name} (gr={sc.gr_enabled}, lc={sc.lc_qps} QPS, "
                f"feed={sc.feed_qps} QPS, warm={sc.warm_cache_fraction}, dur={sc.duration_seconds}s) ===",
                flush=True,
            )
            events = generate_open_loop_trace(
                lc_qps=sc.lc_qps,
                feed_qps=sc.feed_qps,
                duration_seconds=sc.duration_seconds,
                gr_enabled=sc.gr_enabled,
                trace_table=trace_table,
                routing_policy="adaptive" if sc.gr_enabled else "ann_only",
                adaptive_gr_fraction=sc.adaptive_gr_fraction,
                active_user_pool=1500,
                seed=sc.seed,
            )
            trace_path = save_arrival_trace(events, out_dir / f"trace_{sc.name}.jsonl")
            lc_df, feed_df, summary = await replay_scenario_live(
                scenario=sc,
                events=events,
                vllm_port=vllm_port,
                dlrm_endpoint=dlrm_endpoint,
                gr_endpoint=gr_endpoint,
                served_llm_name=args.llm_model,
                tokenizer=tokenizer,
                ann_plugin=ann_plugin,
                ann_executor=ann_executor,
                trace_table=trace_table,
            )
            summary.update(
                {
                    "gpu_name": gpu_info["gpu_name"],
                    "dtype": dtype_name,
                    "llm_model": args.llm_model,
                    "gr_model": args.gr_model,
                    "ann_catalog_size": len(pids),
                    "trace_path": str(trace_path),
                    "recorded_at_utc": utc_now_iso(),
                }
            )
            lc_df.to_parquet(out_dir / f"gt_{sc.name}_lc.parquet", index=False)
            feed_df.to_parquet(out_dir / f"gt_{sc.name}_feed.parquet", index=False)
            all_summaries.append(summary)
            print(f"[GT] Summary {sc.name}: {json.dumps(summary)}", flush=True)

        summary_path = out_dir / "gt_summary.json"
        summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
        print(f"\n[DONE] Saved all 6 real isolated ground-truth summaries -> {summary_path}", flush=True)
    finally:
        ann_executor.shutdown(wait=False)
        for proc in procs_to_clean:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main() -> None:
    args = parse_args()
    if args.worker_dlrm:
        run_gpu1_dlrm_grpc_server(port=args.worker_port, dtype_name=args.dtype, bind_host=args.bind_host)
        return
    if args.worker_gr:
        run_gpu2_gr_grpc_server(
            port=args.worker_port,
            cluster_config_path=args.cluster_config,
            gr_model_dir=args.gr_model_dir or args.gr_model,
            dtype_name=args.dtype,
            beam_width=args.beam_width,
            bind_host=args.bind_host,
            cache_root=args.cache_root,
        )
        return
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
