#!/usr/bin/env python3
"""Phase 1 Micro-benchmark: Control-Plane CPU Orchestrator & Serialization Overhead.

Measures real Python async orchestrator overhead under STRICT OPEN-LOOP POISSON
arrivals (50-500 QPS, zero closed-loop worker throttling):
  1. Multi-turn LLM tool-call JSON parsing + Pydantic schema validation.
  2. Multi-turn conversation prompt assembly (user history + candidate metadata).
  3. Local loopback HTTP/JSON (`aiohttp`) AND local loopback gRPC (`grpcio`)
     serialization/deserialization & IPC round-trip latency.
  4. Asyncio event-loop scheduling lag under load.

Outputs:
  - data/profiles/orchestrator_overhead.csv
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Dict, List, Tuple

import aiohttp
from aiohttp import web
import grpc
import numpy as np
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from profiler.common import detect_gpu_info, summarize_latencies_ms, utc_now_iso, write_rows_csv


class ToolCallSchema(BaseModel):
    session_id: str
    turn_idx: int
    tool_name: str
    query: str
    filters: Dict[str, Any] = Field(default_factory=dict)
    top_k: int = 20
    reasoning_summary: str = ""


def build_realistic_payload(session_id: str, turn_idx: int, n_candidates: int = 20) -> Tuple[str, List[Dict[str, Any]]]:
    tool_call_json = json.dumps(
        {
            "session_id": session_id,
            "turn_idx": turn_idx,
            "tool_name": "ann_search" if turn_idx == 0 else "dlrm_ranker",
            "query": "wireless noise cancelling headphones under 150 dollars long battery",
            "filters": {"category": "electronics", "max_price": 150.0, "min_rating": 4.2},
            "top_k": n_candidates,
            "reasoning_summary": "User wants budget ANC headphones with long battery life and high comfort.",
        }
    )
    candidates = [
        {
            "item_id": f"B0{turn_idx:02d}{i:05d}",
            "title": f"AudioTech ANC Headphones Model {i} Bluetooth 5.3 50H Playtime",
            "price": round(59.99 + (i * 4.5), 2),
            "rating": round(4.1 + (i % 9) * 0.1, 1),
            "score": round(0.95 - i * 0.02, 4),
            "tags": ["wireless", "anc", "over-ear", "usb-c"],
        }
        for i in range(n_candidates)
    ]
    return tool_call_json, candidates


def assemble_next_turn_prompt(parsed: ToolCallSchema, candidates: List[Dict[str, Any]], history_turns: int) -> str:
    hist_blocks = [
        f"<|im_start|>user\nTurn {t}: Looking for comfortable headphones for commuting.<|im_end|>\n"
        f"<|im_start|>assistant\nCalling tool {parsed.tool_name} for query '{parsed.query}'.<|im_end|>"
        for t in range(history_turns)
    ]
    cand_lines = [
        f"- [{c['item_id']}] {c['title']} (${c['price']}, rating={c['rating']}, score={c['score']})"
        for c in candidates
    ]
    return (
        "<|im_start|>system\nYou are a helpful agentic recommendation assistant.<|im_end|>\n"
        + "\n".join(hist_blocks)
        + "\n<|im_start|>tool\n"
        + "\n".join(cand_lines)
        + "\n<|im_end|>\n<|im_start|>assistant\n"
    )


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_local_grpc_server(port: int) -> grpc.Server:
    """Start a real local loopback gRPC server echoing serialized RecTool payloads."""
    server = grpc.server(ThreadPoolExecutor(max_workers=16))

    def _echo_handler(request_bytes: bytes, context: grpc.ServicerContext) -> bytes:
        # Simulate lightweight server-side envelope unpack & repack (pure RPC/serialization cost)
        payload = json.loads(request_bytes.decode("utf-8"))
        resp = {
            "ok": True,
            "session_id": payload.get("session_id", ""),
            "n_items": len(payload.get("candidates", [])),
        }
        return json.dumps(resp).encode("utf-8")

    rpc_method = grpc.unary_unary_rpc_method_handler(
        _echo_handler,
        request_deserializer=lambda b: b,
        response_serializer=lambda b: b,
    )
    generic_handler = grpc.method_handlers_generic_handler(
        "recagentsim.ToolBridge", {"Invoke": rpc_method}
    )
    server.add_generic_rpc_handlers((generic_handler,))
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    return server


async def start_local_http_server(port: int) -> web.AppRunner:
    async def handle_invoke(request: web.Request) -> web.Response:
        body = await request.json()
        return web.json_response(
            {
                "ok": True,
                "session_id": body.get("session_id", ""),
                "n_items": len(body.get("candidates", [])),
            }
        )

    app = web.Application()
    app.router.add_post("/invoke", handle_invoke)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    return runner


async def run_open_loop_point(
    target_qps: float,
    duration_s: float,
    transport: str,
    http_url: str,
    grpc_stub: Any,
    history_turns: int,
    seed: int,
) -> Dict[str, Any]:
    """Generate strict Open-Loop Poisson arrivals at target_qps and measure control-plane latency."""
    rng = np.random.default_rng(seed)
    inter_arrivals = rng.exponential(1.0 / target_qps, size=int(target_qps * duration_s * 1.5) + 10)
    arrival_offsets = np.cumsum(inter_arrivals)
    arrival_offsets = arrival_offsets[arrival_offsets <= duration_s]

    json_ms: List[float] = []
    prompt_ms: List[float] = []
    rpc_ms: List[float] = []
    lag_ms: List[float] = []
    total_ms: List[float] = []

    connector = aiohttp.TCPConnector(limit=0)
    # trust_env=False ensures local 127.0.0.1 traffic NEVER routes through cluster http_proxy
    async with aiohttp.ClientSession(connector=connector, trust_env=False) as http_sess:
        t0_wall = time.perf_counter()
        cpu_t0 = time.process_time()

        async def _handle_one(req_idx: int, sched_offset: float) -> None:
            sched_time = t0_wall + sched_offset
            now = time.perf_counter()
            if sched_time > now:
                await asyncio.sleep(sched_time - now)
            actual_start = time.perf_counter()
            lag_ms.append(max(0.0, (actual_start - sched_time) * 1000.0))

            raw_json, cands = build_realistic_payload(f"s_{req_idx}", req_idx % max(history_turns, 1))

            # 1) JSON parse + Pydantic validation
            t_j0 = time.perf_counter()
            parsed = ToolCallSchema.model_validate_json(raw_json)
            t_j1 = time.perf_counter()
            json_ms.append((t_j1 - t_j0) * 1000.0)

            # 2) RPC / Serialization round-trip
            wire_obj = {"session_id": parsed.session_id, "query": parsed.query, "candidates": cands}
            t_r0 = time.perf_counter()
            if transport == "http_json":
                async with http_sess.post(http_url, json=wire_obj) as resp:
                    _ = await resp.json()
            else:
                wire_bytes = json.dumps(wire_obj).encode("utf-8")
                resp_bytes = await grpc_stub(wire_bytes)
                _ = json.loads(resp_bytes.decode("utf-8"))
            t_r1 = time.perf_counter()
            rpc_ms.append((t_r1 - t_r0) * 1000.0)

            # 3) Prompt assembly for next Small-LLM turn
            t_p0 = time.perf_counter()
            _prompt = assemble_next_turn_prompt(parsed, cands, history_turns=history_turns)
            t_p1 = time.perf_counter()
            prompt_ms.append((t_p1 - t_p0) * 1000.0)

            total_ms.append((t_p1 - actual_start) * 1000.0)

        tasks = [
            asyncio.create_task(_handle_one(idx, float(offset)))
            for idx, offset in enumerate(arrival_offsets)
        ]
        await asyncio.gather(*tasks)
        wall_elapsed = max(time.perf_counter() - t0_wall, 1e-6)
        cpu_elapsed = max(time.process_time() - cpu_t0, 0.0)

    j_s = summarize_latencies_ms(json_ms)
    p_s = summarize_latencies_ms(prompt_ms)
    r_s = summarize_latencies_ms(rpc_ms)
    l_s = summarize_latencies_ms(lag_ms)
    t_s = summarize_latencies_ms(total_ms)

    return {
        "target_qps": target_qps,
        "achieved_qps": round(len(total_ms) / wall_elapsed, 2),
        "n_requests": len(total_ms),
        "transport": transport,
        "history_turns": history_turns,
        "json_parse_p50_ms": j_s["p50_ms"],
        "json_parse_p99_ms": j_s["p99_ms"],
        "prompt_build_p50_ms": p_s["p50_ms"],
        "prompt_build_p99_ms": p_s["p99_ms"],
        "rpc_roundtrip_p50_ms": r_s["p50_ms"],
        "rpc_roundtrip_p99_ms": r_s["p99_ms"],
        "event_loop_lag_p50_ms": l_s["p50_ms"],
        "event_loop_lag_p99_ms": l_s["p99_ms"],
        "total_control_p50_ms": t_s["p50_ms"],
        "total_control_p90_ms": t_s["p90_ms"],
        "total_control_p99_ms": t_s["p99_ms"],
        "p90_to_p50_ratio": t_s["p90_to_p50_ratio"],
        "cpu_util_pct": round(100.0 * cpu_elapsed / wall_elapsed, 2),
    }


async def run_all(args: argparse.Namespace) -> None:
    # Ensure gRPC does not attempt to route loopback through cluster HTTP proxy
    os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
    os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "0"

    http_port = find_free_port()
    grpc_port = find_free_port()

    http_runner = await start_local_http_server(http_port)
    grpc_server = start_local_grpc_server(grpc_port)
    grpc_channel = grpc.aio.insecure_channel(
        f"127.0.0.1:{grpc_port}",
        options=[("grpc.enable_http_proxy", 0)],
    )
    grpc_stub = grpc_channel.unary_unary(
        "/recagentsim.ToolBridge/Invoke",
        request_serializer=lambda b: b,
        response_deserializer=lambda b: b,
    )

    gpu_info = detect_gpu_info()
    ts = utc_now_iso()
    qps_list = [float(x) for x in args.qps_levels.split(",") if x.strip()]
    rows: List[Dict[str, Any]] = []

    try:
        for transport in ("http_json", "grpc"):
            # Warmup burst
            await run_open_loop_point(
                target_qps=50.0,
                duration_s=1.0,
                transport=transport,
                http_url=f"http://127.0.0.1:{http_port}/invoke",
                grpc_stub=grpc_stub,
                history_turns=args.history_turns,
                seed=args.seed,
            )
            for idx, qps in enumerate(qps_list):
                metrics = await run_open_loop_point(
                    target_qps=qps,
                    duration_s=args.duration_seconds,
                    transport=transport,
                    http_url=f"http://127.0.0.1:{http_port}/invoke",
                    grpc_stub=grpc_stub,
                    history_turns=args.history_turns,
                    seed=args.seed + idx * 17,
                )
                row = {
                    "timestamp_utc": ts,
                    "slurm_job_id": gpu_info["slurm_job_id"],
                    "host": gpu_info["host"],
                    "cpu_count": gpu_info["cpu_count"],
                    **metrics,
                }
                rows.append(row)
                print(
                    f"  [Orchestrator:{transport:9s}] target={qps:5.0f} QPS achieved={row['achieved_qps']:6.1f} "
                    f"ctrl_p50={row['total_control_p50_ms']:5.2f}ms ctrl_p99={row['total_control_p99_ms']:6.2f}ms "
                    f"lag_p99={row['event_loop_lag_p99_ms']:5.2f}ms cpu={row['cpu_util_pct']:5.1f}%",
                    flush=True,
                )
    finally:
        await grpc_channel.close()
        grpc_server.stop(grace=1)
        await http_runner.cleanup()

    out_path = write_rows_csv(Path(args.output_dir) / "orchestrator_overhead.csv", rows)
    print(f"[DONE] Wrote {len(rows)} rows -> {out_path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile Open-Loop Control-Plane CPU Orchestrator Overhead.")
    p.add_argument("--qps-levels", type=str, default="50,100,200,300,400,500")
    p.add_argument("--duration-seconds", type=float, default=6.0)
    p.add_argument("--history-turns", type=int, default=3)
    p.add_argument("--output-dir", type=str, default="data/profiles")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
