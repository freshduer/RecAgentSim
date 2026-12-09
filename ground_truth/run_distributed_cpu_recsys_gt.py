#!/usr/bin/env python3
"""0-GPU Multi-Node Distributed Pure-RecSys Real-Cluster Validation Suite (Proof 1 & Proof 2).

Deploys a REAL 3-physical-node distributed 0-LLM recommender system across Slurm CPU nodes
over the real 20 Gbps inter-node NIC (ZERO GPUs, ZERO mocks, ZERO magic scaling factors):

  - Node 0 (`--orchestrator`):
      Real Control Plane Gateway + Deterministic Open-Loop Trace Replayer
      (persistent pooled binary TCP RPC for `grpc` mode, real HTTP/1.1+JSON for `http_json`)
      + exact 1:1 RecAgentSim v3.0 simulator + `run_capacity_probe` + `run_right_size`.
  - Node 1 (`--worker-ann`):
      Real 1,000,000-vector FAISS IVF-Flat multi-shard Scatter-Gather server (`S in {1,2,4,8}`,
      `R` replica groups, real `os.sched_setaffinity` CPU pinning, 1-OMP-thread-per-worker
      zero-thrashing execution, and real shard-level Soft Timeout `partial_degrade`).
  - Node 2 (`--worker-rank`):
      Real Feature Store (100K-item batch gather + ACTUAL raw payload bytes transferred over
      the 20 Gbps NIC + deserialization) + Real CPU Coarse Ranker (2-layer MLP + ReLU +
      Top-K `argpartition`, pinned to `cpu_cores`, single-threaded BLAS per worker).

Executes 3 validation suites:
  - Suite A: Multi-Node 0-LLM End-to-End Gap (Low / Med / High steady + Bursty OOD Non-Poisson
             spike trace + 8-Shard Soft Timeout A/B).
  - Suite B: 10-Configuration What-If Architecture Ranking Fidelity (Spearman rho, Kendall tau,
             Top-1/Top-3 match across p50, p99, and Goodput).
  - Suite C: Closed-Loop `Find Max Capacity` + `Right-Size` Verification
             (Start SLA-violating on real 3 nodes -> Simulator diagnoses Top-1 bottleneck &
             outputs BOM fix -> Apply fix to real 3 nodes -> Verify real cluster meets SLA).
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, wait as cf_wait
import copy
from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ═════════════════════════════════════════════════════════════════════════════
# Lightweight Lock-Free Binary TCP Framing (Zero JSON/GIL Overhead for gRPC Mode)
# Frame: [1-byte opcode][4-byte uint32 payload_len][payload_bytes]
# ═════════════════════════════════════════════════════════════════════════════
OP_HEALTH = 1
OP_CONFIG = 2
OP_ANN_QUERY = 3
OP_FS_FETCH = 4
OP_COARSE_RANK = 5

HDR_STRUCT = struct.Struct("<BI")


async def _read_frame(reader: asyncio.StreamReader) -> Tuple[int, bytes]:
    hdr = await reader.readexactly(5)
    op, length = HDR_STRUCT.unpack(hdr)
    body = await reader.readexactly(length) if length > 0 else b""
    return op, body


def _write_frame(writer: asyncio.StreamWriter, op: int, body: bytes) -> None:
    writer.write(HDR_STRUCT.pack(op, len(body)) + body)


class AsyncBinaryConnPool:
    """Pooled persistent TCP connections (TCP_NODELAY=1) eliminating single-socket HoL blocking."""

    def __init__(self, host: str, port: int, size: int = 32) -> None:
        self.host = host
        self.port = port
        self.size = size
        self._pool: asyncio.Queue[Tuple[asyncio.StreamReader, asyncio.StreamWriter]] = asyncio.Queue()

    async def start(self) -> None:
        for _ in range(self.size):
            r, w = await asyncio.open_connection(self.host, self.port, limit=64 * 1024 * 1024)
            sock = w.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            await self._pool.put((r, w))

    async def call(self, op: int, body: bytes) -> bytes:
        r, w = await self._pool.get()
        try:
            _write_frame(w, op, body)
            await w.drain()
            _, resp = await _read_frame(r)
            return resp
        finally:
            await self._pool.put((r, w))

    async def close(self) -> None:
        while not self._pool.empty():
            _, w = await self._pool.get()
            w.close()
            try:
                await w.wait_closed()
            except Exception:
                pass


def _build_faiss_ivf(vectors: np.ndarray, nlist: int = 256, nprobe: int = 16) -> Any:
    import faiss

    n, d = vectors.shape
    eff_nlist = min(nlist, max(16, n // 40))
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, eff_nlist, faiss.METRIC_INNER_PRODUCT)
    train_n = min(n, max(eff_nlist * 40, 20000))
    index.train(vectors[:train_n])
    index.add(vectors)
    index.nprobe = min(nprobe, eff_nlist)
    return index


# ═════════════════════════════════════════════════════════════════════════════
# WORKER 1 (Node 1): Real 1M-Vector Multi-Shard FAISS ANN Server
# ═════════════════════════════════════════════════════════════════════════════

class RealANNWorkerState:
    def __init__(self, catalog_size: int = 1_000_000, dim: int = 64) -> None:
        import faiss

        self.avail_cpus = (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else list(range(os.cpu_count() or 16))
        )
        print(
            f"[ANN-Worker] Host={socket.gethostname()} avail_cpus={len(self.avail_cpus)} "
            f"building 1M x {dim} FAISS-IVF index sets for S in (1,2,4,8)...",
            flush=True,
        )
        rng = np.random.default_rng(42)
        t0 = time.perf_counter()
        vecs = rng.standard_normal((catalog_size, dim), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        self.queries = rng.standard_normal((2048, dim), dtype=np.float32)
        self.queries /= np.linalg.norm(self.queries, axis=1, keepdims=True) + 1e-8

        # Use all cores during index construction, then switch to 1 OMP thread/query for concurrent serving!
        faiss.omp_set_num_threads(min(len(self.avail_cpus), 32))
        self.shard_sets: Dict[int, List[Any]] = {}
        for s in (1, 2, 4, 8):
            ts = time.perf_counter()
            chunks = np.array_split(vecs, s, axis=0)
            self.shard_sets[s] = [
                _build_faiss_ivf(np.ascontiguousarray(ch), nlist=max(64, 256 // s), nprobe=16)
                for ch in chunks
            ]
            print(f"  [ANN-Worker] Built S={s} ({len(chunks[0])} vecs/shard) in {time.perf_counter()-ts:.2f}s", flush=True)
        del vecs
        print(f"[ANN-Worker] All shard sets ready in {time.perf_counter()-t0:.2f}s", flush=True)

        self.lock = threading.Lock()
        self.index_shards = 1
        self.replica_groups = 2
        self.cpu_cores_per_shard = 8
        self.timeout_ms: Optional[float] = None
        self.req_sem = threading.Semaphore(16)
        self.shard_pool = ThreadPoolExecutor(max_workers=64)
        self.configure(index_shards=1, replica_groups=2, cpu_cores_per_shard=8, timeout_ms=None)

    def configure(
        self,
        index_shards: int,
        replica_groups: int,
        cpu_cores_per_shard: int,
        timeout_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        import faiss

        with self.lock:
            s = min((1, 2, 4, 8), key=lambda x: abs(x - int(index_shards)))
            r = max(1, int(replica_groups))
            c = max(1, int(cpu_cores_per_shard))
            self.index_shards = s
            self.replica_groups = r
            self.cpu_cores_per_shard = c
            self.timeout_ms = float(timeout_ms) if (timeout_ms is not None and float(timeout_ms) > 0) else None

            total_cores = min(len(self.avail_cpus), max(1, r * s * c))
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, set(self.avail_cpus[:total_cores]))
            # Bounded concurrent requests matching RecAgentSim ToolPoolState
            eff_conc = max(1, r * min(16, c))
            self.req_sem = threading.Semaphore(eff_conc)
            # CRITICAL: 1 OMP thread per concurrent shard search prevents OpenMP futex thrashing!
            faiss.omp_set_num_threads(1)

            q0 = self.queries[0:1]
            for sh in self.shard_sets[s]:
                sh.search(q0, 100)

            return {
                "ok": True,
                "index_shards": s,
                "replica_groups": r,
                "cpu_cores_per_shard": c,
                "pinned_cores": total_cores,
                "eff_conc": eff_conc,
                "timeout_ms": self.timeout_ms,
            }

    def query(self, req_idx: int, top_k: int = 100, timeout_override_ms: Optional[float] = None) -> Tuple[float, int]:
        t0 = time.perf_counter()
        to_ms = timeout_override_ms if (timeout_override_ms is not None and timeout_override_ms > 0) else self.timeout_ms
        q = self.queries[req_idx % len(self.queries) : (req_idx % len(self.queries)) + 1]
        shards = self.shard_sets[self.index_shards]
        s = len(shards)

        self.req_sem.acquire()
        try:
            def _run_shard(sh: Any) -> Tuple[np.ndarray, np.ndarray]:
                d_s, i_s = sh.search(q, top_k)
                return d_s[0], i_s[0]

            if s == 1:
                if to_ms is not None and to_ms > 0:
                    fut = self.shard_pool.submit(_run_shard, shards[0])
                    done, _ = cf_wait([fut], timeout=to_ms / 1000.0)
                    if not done:
                        return (time.perf_counter() - t0) * 1000.0, 1
                    fut.result()
                else:
                    shards[0].search(q, top_k)
                return (time.perf_counter() - t0) * 1000.0, 0

            futs = [self.shard_pool.submit(_run_shard, sh) for sh in shards]
            if to_ms is not None and to_ms > 0:
                done, not_done = cf_wait(futs, timeout=to_ms / 1000.0)
                timed_out = 1 if len(not_done) > 0 else 0
                res = [f.result() for f in done]
            else:
                timed_out = 0
                res = [f.result() for f in futs]

            if res:
                all_d = np.concatenate([r[0] for r in res])
                all_i = np.concatenate([r[1] for r in res])
                k_eff = min(top_k, len(all_d))
                if len(all_d) > k_eff:
                    part = np.argpartition(-all_d, k_eff - 1)[:k_eff]
                    _ = all_i[part[np.argsort(-all_d[part])]]
            return (time.perf_counter() - t0) * 1000.0, timed_out
        finally:
            self.req_sem.release()


def run_ann_worker(bind_host: str, rpc_port: int, http_port: int) -> None:
    os.environ["no_proxy"] = "*"
    os.environ["NO_PROXY"] = "*"
    state = RealANNWorkerState(catalog_size=1_000_000, dim=64)
    exec_pool = ThreadPoolExecutor(max_workers=64)
    q_unpack = struct.Struct("<IIf").unpack
    q_pack = struct.Struct("<fB").pack

    async def _serve() -> None:
        loop = asyncio.get_running_loop()

        async def handle_tcp(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                while True:
                    op, body = await _read_frame(reader)
                    if op == OP_HEALTH:
                        _write_frame(writer, op, b"OK")
                    elif op == OP_CONFIG:
                        cfg = json.loads(body.decode("utf-8"))
                        out = await loop.run_in_executor(
                            exec_pool,
                            state.configure,
                            int(cfg.get("index_shards", 1)),
                            int(cfg.get("replica_groups", 2)),
                            int(cfg.get("cpu_cores_per_shard", 8)),
                            cfg.get("timeout_ms"),
                        )
                        _write_frame(writer, op, json.dumps(out).encode("utf-8"))
                    elif op == OP_ANN_QUERY:
                        req_idx, top_k, to_ms = q_unpack(body)
                        dt_ms, timed_out = await loop.run_in_executor(
                            exec_pool,
                            state.query,
                            req_idx,
                            top_k,
                            to_ms if to_ms > 0 else None,
                        )
                        _write_frame(writer, op, q_pack(dt_ms, timed_out))
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionResetError):
                pass
            finally:
                writer.close()

        tcp_srv = await asyncio.start_server(handle_tcp, bind_host, rpc_port, backlog=512, limit=64 * 1024 * 1024)
        print(f"[ANN-Worker] Binary RPC listening on {bind_host}:{rpc_port}", flush=True)

        # HTTP/1.1+JSON server for protocol comparison
        app = web.Application()

        async def handle_http_query(request: web.Request) -> web.Response:
            body = await request.json()
            dt_ms, timed_out = await loop.run_in_executor(
                exec_pool,
                state.query,
                int(body.get("req_idx", 0)),
                int(body.get("top_k", 100)),
                body.get("timeout_ms"),
            )
            return web.json_response({"ann_ms": round(dt_ms, 3), "timed_out": bool(timed_out)})

        app.router.add_post("/query", handle_http_query)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, bind_host, http_port, backlog=512)
        await site.start()
        print(f"[ANN-Worker] HTTP/JSON listening on {bind_host}:{http_port}", flush=True)

        async with tcp_srv:
            await tcp_srv.serve_forever()

    asyncio.run(_serve())


# ═════════════════════════════════════════════════════════════════════════════
# WORKER 2 (Node 2): Real Feature Store + CPU Coarse Ranker Server
# ═════════════════════════════════════════════════════════════════════════════

class RealRankWorkerState:
    def __init__(self) -> None:
        self.avail_cpus = (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else list(range(os.cpu_count() or 16))
        )
        print(
            f"[Rank-Worker] Host={socket.gethostname()} avail_cpus={len(self.avail_cpus)} "
            f"initializing 100K Feature Store blobs + CPU Coarse Ranker MLP...",
            flush=True,
        )
        rng = np.random.default_rng(123)
        self.fs_items = 100_000
        self.fs_blobs: Dict[int, np.ndarray] = {
            256: rng.integers(0, 255, size=(self.fs_items, 256), dtype=np.uint8),
            1024: rng.integers(0, 255, size=(self.fs_items, 1024), dtype=np.uint8),
            4096: rng.integers(0, 255, size=(self.fs_items, 4096), dtype=np.uint8),
        }
        self.id_pool = rng.integers(0, self.fs_items, size=(512, 5000), dtype=np.int64)

        self.coarse_weights: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for edim in (32, 64):
            w1 = rng.standard_normal((edim * 2, 64), dtype=np.float32) * 0.05
            w2 = rng.standard_normal((64, 1), dtype=np.float32) * 0.05
            item_mat = rng.standard_normal((5000, edim), dtype=np.float32)
            user_vec = rng.standard_normal((1, edim), dtype=np.float32)
            self.coarse_weights[edim] = (w1, w2, item_mat, user_vec)

        self.lock = threading.Lock()
        self.fs_cpu_cores = 8
        self.coarse_cpu_cores = 8
        self.fs_sem = threading.Semaphore(16)
        self.coarse_sem = threading.Semaphore(8)
        self.configure(fs_cpu_cores=8, coarse_cpu_cores=8)
        print("[Rank-Worker] Ready.", flush=True)

    def configure(self, fs_cpu_cores: int, coarse_cpu_cores: int) -> Dict[str, Any]:
        with self.lock:
            self.fs_cpu_cores = max(1, int(fs_cpu_cores))
            self.coarse_cpu_cores = max(1, int(coarse_cpu_cores))
            total_cores = min(len(self.avail_cpus), self.fs_cpu_cores + self.coarse_cpu_cores)
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, set(self.avail_cpus[:total_cores]))
            self.fs_sem = threading.Semaphore(max(1, min(32, self.fs_cpu_cores * 2)))
            self.coarse_sem = threading.Semaphore(max(1, min(32, self.coarse_cpu_cores)))
            return {
                "ok": True,
                "fs_cpu_cores": self.fs_cpu_cores,
                "coarse_cpu_cores": self.coarse_cpu_cores,
                "pinned_cores": total_cores,
            }

    def fetch_features(self, req_idx: int, k_candidates: int, bytes_per_item: int) -> Tuple[bytes, float]:
        bpi = min((256, 1024, 4096), key=lambda b: abs(b - int(bytes_per_item)))
        k = max(10, min(5000, int(k_candidates)))
        blob = self.fs_blobs[bpi]
        ids = self.id_pool[req_idx % len(self.id_pool), :k]
        t0 = time.perf_counter()
        self.fs_sem.acquire()
        try:
            raw = blob[ids].tobytes()
            _ = np.frombuffer(raw, dtype=np.float32).reshape(k, -1).copy()
            return raw, (time.perf_counter() - t0) * 1000.0
        finally:
            self.fs_sem.release()

    def coarse_rank(self, k_in: int, k_out: int, emb_dim: int) -> float:
        edim = 32 if int(emb_dim) <= 32 else 64
        k = max(20, min(5000, int(k_in)))
        ko = max(10, min(k - 1, int(k_out)))
        w1, w2, item_mat_full, user_vec = self.coarse_weights[edim]
        item_mat = item_mat_full[:k]
        t0 = time.perf_counter()
        self.coarse_sem.acquire()
        try:
            u_rep = np.broadcast_to(user_vec, (k, edim))
            x = np.concatenate([u_rep, item_mat], axis=1)
            h = np.maximum(0.0, x @ w1)
            scores = (h @ w2).ravel()
            _ = np.argpartition(-scores, ko)[:ko]
            return (time.perf_counter() - t0) * 1000.0
        finally:
            self.coarse_sem.release()


def run_rank_worker(bind_host: str, rpc_port: int, http_port: int) -> None:
    os.environ["no_proxy"] = "*"
    os.environ["NO_PROXY"] = "*"
    state = RealRankWorkerState()
    exec_pool = ThreadPoolExecutor(max_workers=64)
    fs_unpack = struct.Struct("<III").unpack
    c_unpack = struct.Struct("<III").unpack
    f_pack = struct.Struct("<f").pack

    async def _serve() -> None:
        loop = asyncio.get_running_loop()

        async def handle_tcp(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                while True:
                    op, body = await _read_frame(reader)
                    if op == OP_HEALTH:
                        _write_frame(writer, op, b"OK")
                    elif op == OP_CONFIG:
                        cfg = json.loads(body.decode("utf-8"))
                        out = await loop.run_in_executor(
                            exec_pool,
                            state.configure,
                            int(cfg.get("fs_cpu_cores", 8)),
                            int(cfg.get("coarse_cpu_cores", 8)),
                        )
                        _write_frame(writer, op, json.dumps(out).encode("utf-8"))
                    elif op == OP_FS_FETCH:
                        req_idx, k_cand, bpi = fs_unpack(body)
                        raw, dt_ms = await loop.run_in_executor(
                            exec_pool, state.fetch_features, req_idx, k_cand, bpi
                        )
                        # Transfer 4-byte timing + ACTUAL raw feature payload over the real 20 Gbps NIC!
                        _write_frame(writer, op, f_pack(dt_ms) + raw)
                    elif op == OP_COARSE_RANK:
                        k_in, k_out, edim = c_unpack(body)
                        dt_ms = await loop.run_in_executor(
                            exec_pool, state.coarse_rank, k_in, k_out, edim
                        )
                        _write_frame(writer, op, f_pack(dt_ms))
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionResetError):
                pass
            finally:
                writer.close()

        tcp_srv = await asyncio.start_server(handle_tcp, bind_host, rpc_port, backlog=512, limit=64 * 1024 * 1024)
        print(f"[Rank-Worker] Binary RPC listening on {bind_host}:{rpc_port}", flush=True)

        app = web.Application(client_max_size=64 * 1024 * 1024)

        async def handle_http_fs(request: web.Request) -> web.Response:
            body = await request.json()
            raw, dt_ms = await loop.run_in_executor(
                exec_pool,
                state.fetch_features,
                int(body.get("req_idx", 0)),
                int(body.get("k_candidates", 100)),
                int(body.get("bytes_per_item", 1024)),
            )
            return web.Response(body=raw, headers={"X-Server-Ms": f"{dt_ms:.4f}"})

        async def handle_http_coarse(request: web.Request) -> web.Response:
            body = await request.json()
            dt_ms = await loop.run_in_executor(
                exec_pool,
                state.coarse_rank,
                int(body.get("k_in", 1000)),
                int(body.get("k_out", 100)),
                int(body.get("emb_dim", 64)),
            )
            return web.json_response({"coarse_ms": round(dt_ms, 3)})

        app.router.add_post("/feature_store", handle_http_fs)
        app.router.add_post("/coarse_rank", handle_http_coarse)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, bind_host, http_port, backlog=512)
        await site.start()
        print(f"[Rank-Worker] HTTP/JSON listening on {bind_host}:{http_port}", flush=True)

        async with tcp_srv:
            await tcp_srv.serve_forever()

    asyncio.run(_serve())


# ═════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR (Node 0): Real 3-Node Open-Loop Replayer + 1:1 Simulator Runner
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class ScenarioConfig:
    name: str
    suite: str
    qps: float
    duration_s: float = 14.0
    warmup_s: float = 3.0
    sla_p99_ms: float = 15.0
    protocol: str = "grpc"
    ann_shards: int = 1
    ann_replicas: int = 2
    ann_cores_per_shard: int = 8
    ann_timeout_ms: Optional[float] = None
    fs_enabled: bool = True
    fs_cpu_cores: int = 8
    fs_k: int = 100
    fs_bytes_per_item: int = 1024
    coarse_enabled: bool = True
    coarse_cpu_cores: int = 8
    coarse_k_in: int = 1000
    coarse_k_out: int = 100
    coarse_emb_dim: int = 64
    burst_spike_mult: float = 1.0
    seed: int = 42


def generate_deterministic_trace(cfg: ScenarioConfig) -> Tuple[List[Dict[str, Any]], str]:
    rng = np.random.default_rng(cfg.seed)
    rows: List[Dict[str, Any]] = []
    t_s = 0.0
    idx = 0
    burst_start = cfg.warmup_s + 0.30 * (cfg.duration_s - cfg.warmup_s)
    burst_end = cfg.warmup_s + 0.65 * (cfg.duration_s - cfg.warmup_s)
    while t_s < cfg.duration_s:
        cur_qps = cfg.qps
        if cfg.burst_spike_mult > 1.0 and burst_start <= t_s <= burst_end:
            cur_qps = cfg.qps * cfg.burst_spike_mult
        dt = float(rng.exponential(1.0 / max(cur_qps, 0.1)))
        t_s += dt
        if t_s >= cfg.duration_s:
            break
        rows.append(
            {
                "req_idx": idx,
                "timestamp_ms": round(t_s * 1000.0, 3),
                "req_type": "recsys",
                "user_id": int(idx % 4000),
                "k_candidates": int(cfg.fs_k),
            }
        )
        idx += 1
    jsonl = "\n".join(json.dumps(r) for r in rows)
    return rows, jsonl


def build_exact_v3_blueprint(cfg: ScenarioConfig, cpu_node_cores: int = 32) -> Dict[str, Any]:
    dag_nodes: List[Dict[str, Any]] = [
        {
            "id": "control_plane",
            "kind": "control_plane",
            "label": "Control Plane Gateway",
            "enabled": True,
            "node_group": "cpu_pool",
            "physical_node_id": "cpu_node_0",
            "x": 20,
            "y": 140,
            "params": {"orch_cpu_cores": 8},
        },
        {
            "id": "ann_search",
            "kind": "ann_search",
            "label": f"ANN 1M (S={cfg.ann_shards}, R={cfg.ann_replicas})",
            "enabled": True,
            "node_group": "cpu_pool",
            "physical_node_id": "cpu_node_1",
            "timeout_ms": cfg.ann_timeout_ms,
            "on_timeout": "partial_degrade",
            "x": 280,
            "y": 140,
            "params": {
                "index_shards": cfg.ann_shards,
                "replica_groups": cfg.ann_replicas,
                "cpu_cores_per_shard": cfg.ann_cores_per_shard,
                "ram_gb_per_replica_group": 4.0,
                "catalog_million": 1.0,
            },
        },
    ]
    dag_edges: List[Dict[str, Any]] = [
        {"id": "e-cp-ann", "source": "control_plane", "target": "ann_search", "edge_kind": "lc_main"},
    ]
    prev_id = "ann_search"
    if cfg.fs_enabled:
        dag_nodes.append(
            {
                "id": "feature_store",
                "kind": "feature_store",
                "label": "Feature Store",
                "enabled": True,
                "node_group": "cpu_pool",
                "physical_node_id": "cpu_node_2",
                "x": 540,
                "y": 140,
                "params": {
                    "cpu_cores": cfg.fs_cpu_cores,
                    "ram_gb": 16.0,
                    "bytes_per_item": cfg.fs_bytes_per_item,
                    "k_candidates": cfg.fs_k,
                },
            }
        )
        dag_edges.append({"id": "e-ann-fs", "source": prev_id, "target": "feature_store", "edge_kind": "lc_main"})
        prev_id = "feature_store"

    if cfg.coarse_enabled:
        dag_nodes.append(
            {
                "id": "coarse_ranker",
                "kind": "coarse_ranker",
                "label": "CPU Coarse Ranker",
                "enabled": True,
                "node_group": "cpu_pool",
                "physical_node_id": "cpu_node_2",
                "x": 800,
                "y": 140,
                "params": {
                    "device": "cpu",
                    "cpu_cores": cfg.coarse_cpu_cores,
                    "gpu_replicas": 1,
                    "ram_gb": 8.0,
                    "k_in": cfg.coarse_k_in,
                    "k_out": cfg.coarse_k_out,
                    "emb_dim": cfg.coarse_emb_dim,
                },
            }
        )
        dag_edges.append({"id": "e-prev-coarse", "source": prev_id, "target": "coarse_ranker", "edge_kind": "lc_main"})

    return {
        "name": cfg.name,
        "cluster_mode": "dual_mode_shared",
        "llm_model": "Qwen2.5-3B-Instruct",
        "gpu_type": "V100S-32GB",
        "num_llm_replicas": 0,
        "num_ann_replicas": cfg.ann_replicas,
        "num_dlrm_replicas": 1,
        "num_gr_replicas": 0,
        "cpu_nodes": 3,
        "gr_enabled": False,
        "routing_policy": "ann_only",
        "orchestrator_protocol": cfg.protocol,
        "orch_cpu_cores": 8,
        "feed_cache_ram_gb": 1.0,
        "hardware": {
            "fleet_mode": "fixed_fleet",
            "num_gpu_nodes": 0,
            "gpus_per_node": 4,
            "gpu_hbm_gb": 32.0,
            "gpu_node_cpu_cores": 48,
            "gpu_node_host_dram_gb": 512.0,
            "pcie_agg_bw_gbps": 36.0,
            "intra_node_interconnect": "pcie_gen3",
            "gpu_node_nic_gbps": 20.0,
            "num_cpu_nodes": 3,
            "cpu_node_cores": cpu_node_cores,
            "cpu_node_ram_gb": 96.0,
            "cpu_node_nic_gbps": 20.0,
        },
        "ann_v2": {
            "index_shards": cfg.ann_shards,
            "replica_groups": cfg.ann_replicas,
            "cpu_cores_per_shard": cfg.ann_cores_per_shard,
            "ram_gb_per_replica_group": 4.0,
            "catalog_million": 1.0,
            "node_group": "cpu_pool",
        },
        "feature_store": {
            "enabled": cfg.fs_enabled,
            "cpu_cores": cfg.fs_cpu_cores,
            "ram_gb": 16.0,
            "bytes_per_item": cfg.fs_bytes_per_item,
            "k_candidates": cfg.fs_k,
            "node_group": "cpu_pool",
        },
        "coarse_ranker": {
            "enabled": cfg.coarse_enabled,
            "device": "cpu",
            "cpu_cores": cfg.coarse_cpu_cores,
            "gpu_replicas": 1,
            "ram_gb": 8.0,
            "k_in": cfg.coarse_k_in,
            "k_out": cfg.coarse_k_out,
            "emb_dim": cfg.coarse_emb_dim,
            "node_group": "cpu_pool",
        },
        "second_stage_reranker": {
            "enabled": False, "device": "cpu", "gpu_replicas": 1, "cpu_cores": 4, "ram_gb": 4.0, "k_in": 50, "mlp_size": "small", "node_group": "cpu_pool"
        },
        "custom_stages": [],
        "dag_nodes": dag_nodes,
        "dag_edges": dag_edges,
        "quality_profile": {"enabled": False, "mode": "none"},
    }


async def wait_worker_ready(host: str, port: int, label: str, timeout_s: float = 180.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r, w = await asyncio.open_connection(host, port)
            _write_frame(w, OP_HEALTH, b"")
            await w.drain()
            _, resp = await _read_frame(r)
            w.close()
            await w.wait_closed()
            if resp == b"OK":
                print(f"[Orch] {label} ({host}:{port}) is READY.", flush=True)
                return
        except Exception:
            await asyncio.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for {label} at {host}:{port}")


async def replay_trace_on_real_cluster(
    cfg: ScenarioConfig,
    trace_rows: List[Dict[str, Any]],
    ann_pool: AsyncBinaryConnPool,
    rank_pool: AsyncBinaryConnPool,
    ann_http_ep: str,
    rank_http_ep: str,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Execute the exact deterministic trace over 3 real physical nodes & 20 Gbps NIC."""
    # Reconfigure Node 1 & Node 2 workers cleanly
    await ann_pool.call(
        OP_CONFIG,
        json.dumps(
            {
                "index_shards": cfg.ann_shards,
                "replica_groups": cfg.ann_replicas,
                "cpu_cores_per_shard": cfg.ann_cores_per_shard,
                "timeout_ms": cfg.ann_timeout_ms,
            }
        ).encode("utf-8"),
    )
    await rank_pool.call(
        OP_CONFIG,
        json.dumps(
            {
                "fs_cpu_cores": cfg.fs_cpu_cores,
                "coarse_cpu_cores": cfg.coarse_cpu_cores,
            }
        ).encode("utf-8"),
    )

    q_pack = struct.Struct("<IIf").pack
    q_res_unpack = struct.Struct("<fB").unpack
    fs_pack = struct.Struct("<III").pack
    c_pack = struct.Struct("<III").pack
    to_val = float(cfg.ann_timeout_ms) if (cfg.ann_timeout_ms is not None and cfg.ann_timeout_ms > 0) else 0.0

    # Warmup 8 calls
    for w_i in range(8):
        await ann_pool.call(OP_ANN_QUERY, q_pack(w_i, 100, 0.0))
        if cfg.fs_enabled:
            await rank_pool.call(OP_FS_FETCH, fs_pack(w_i, cfg.fs_k, cfg.fs_bytes_per_item))
        if cfg.coarse_enabled:
            await rank_pool.call(OP_COARSE_RANK, c_pack(cfg.coarse_k_in, cfg.coarse_k_out, cfg.coarse_emb_dim))

    records: List[Dict[str, Any]] = []
    connector = aiohttp.TCPConnector(limit=128, force_close=(cfg.protocol == "http_json"))
    async with aiohttp.ClientSession(connector=connector) as http_sess:
        t_origin = time.perf_counter()

        async def _one_request(row: Dict[str, Any]) -> None:
            target_s = float(row["timestamp_ms"]) / 1000.0
            sleep_s = (t_origin + target_s) - time.perf_counter()
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)

            t_req0 = time.perf_counter()
            req_idx = int(row["req_idx"])
            ann_ms = 0.0
            fs_ms = 0.0
            coarse_ms = 0.0
            timed_out = False

            if cfg.protocol == "grpc":
                t_s1 = time.perf_counter()
                ann_resp = await ann_pool.call(OP_ANN_QUERY, q_pack(req_idx, 100, to_val))
                _, to_flag = q_res_unpack(ann_resp)
                ann_ms = (time.perf_counter() - t_s1) * 1000.0
                timed_out = bool(to_flag)

                if cfg.fs_enabled:
                    t_s2 = time.perf_counter()
                    fs_resp = await rank_pool.call(OP_FS_FETCH, fs_pack(req_idx, cfg.fs_k, cfg.fs_bytes_per_item))
                    _ = len(fs_resp)
                    fs_ms = (time.perf_counter() - t_s2) * 1000.0

                if cfg.coarse_enabled:
                    t_s3 = time.perf_counter()
                    _ = await rank_pool.call(OP_COARSE_RANK, c_pack(cfg.coarse_k_in, cfg.coarse_k_out, cfg.coarse_emb_dim))
                    coarse_ms = (time.perf_counter() - t_s3) * 1000.0
            else:
                t_s1 = time.perf_counter()
                async with http_sess.post(
                    f"http://{ann_http_ep}/query",
                    json={"req_idx": req_idx, "top_k": 100, "timeout_ms": cfg.ann_timeout_ms},
                ) as r1:
                    ann_resp = await r1.json()
                ann_ms = (time.perf_counter() - t_s1) * 1000.0
                timed_out = bool(ann_resp.get("timed_out", False))

                if cfg.fs_enabled:
                    t_s2 = time.perf_counter()
                    async with http_sess.post(
                        f"http://{rank_http_ep}/feature_store",
                        json={"req_idx": req_idx, "k_candidates": cfg.fs_k, "bytes_per_item": cfg.fs_bytes_per_item},
                    ) as r2:
                        raw_b = await r2.read()
                        _ = len(raw_b)
                    fs_ms = (time.perf_counter() - t_s2) * 1000.0

                if cfg.coarse_enabled:
                    t_s3 = time.perf_counter()
                    async with http_sess.post(
                        f"http://{rank_http_ep}/coarse_rank",
                        json={"k_in": cfg.coarse_k_in, "k_out": cfg.coarse_k_out, "emb_dim": cfg.coarse_emb_dim},
                    ) as r3:
                        _ = await r3.json()
                    coarse_ms = (time.perf_counter() - t_s3) * 1000.0

            e2e_ms = (time.perf_counter() - t_req0) * 1000.0
            records.append(
                {
                    "req_idx": req_idx,
                    "arrival_ms": float(row["timestamp_ms"]),
                    "e2e_ms": e2e_ms,
                    "ann_ms": ann_ms,
                    "fs_ms": fs_ms,
                    "coarse_ms": coarse_ms,
                    "timed_out": timed_out,
                    "meets_slo": bool(e2e_ms <= cfg.sla_p99_ms),
                }
            )

        tasks = [asyncio.create_task(_one_request(r)) for r in trace_rows]
        await asyncio.gather(*tasks)

    df = pd.DataFrame(records).sort_values("arrival_ms").reset_index(drop=True)
    steady = df[df["arrival_ms"] >= cfg.warmup_s * 1000.0].reset_index(drop=True)
    span_s = max(cfg.duration_s - cfg.warmup_s, 1e-3)
    e2e = steady["e2e_ms"].to_numpy(dtype=np.float64)
    summary = {
        "completed": int(len(steady)),
        "p50_ms": round(float(np.percentile(e2e, 50)), 2),
        "p90_ms": round(float(np.percentile(e2e, 90)), 2),
        "p99_ms": round(float(np.percentile(e2e, 99)), 2),
        "mean_ms": round(float(np.mean(e2e)), 2),
        "goodput_qps": round(float(steady["meets_slo"].sum()) / span_s, 2),
        "slo_attainment": round(float(steady["meets_slo"].mean()), 4),
        "timeout_degrade_rate": round(float(steady["timed_out"].mean()), 4),
        "stage_mean_ms": {
            "ann": round(float(steady["ann_ms"].mean()), 2),
            "feature_store": round(float(steady["fs_ms"].mean()), 2),
            "coarse_ranker": round(float(steady["coarse_ms"].mean()), 2),
        },
    }
    return summary, steady


def run_simulator_on_exact_trace(
    cfg: ScenarioConfig,
    jsonl_trace: str,
    cpu_node_cores: int = 32,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from rec_sim.api.server import _run_sim_from_dicts

    bp_dict = build_exact_v3_blueprint(cfg, cpu_node_cores=cpu_node_cores)
    wl_dict = {
        "lc_qps": cfg.qps,
        "feed_qps": 0.0,
        "burst_multiplier": 1.0,
        "drift_churn_rate_per_min": 1.0,
        "sla_lc_e2e_p99_ms": cfg.sla_p99_ms,
        "sla_lc_ttft_p99_ms": cfg.sla_p99_ms,
        "sla_feed_e2e_p99_ms": cfg.sla_p99_ms,
        "duration_seconds": max(5.0, cfg.duration_s),
        "warmup_seconds": cfg.warmup_s,
        "active_user_pool": 4000,
        "seed": cfg.seed,
        "custom_trace_content": jsonl_trace,
        "custom_trace_format": "jsonl",
        "custom_trace_name": f"{cfg.name}.jsonl",
    }
    resp = _run_sim_from_dicts(bp_dict, wl_dict)
    k = resp["kpis"]
    bd = resp["breakdown_ms"]
    sim_summary = {
        "completed": int(k["lc_completed"]),
        "p50_ms": round(float(k["lc_e2e_p50_ms"]), 2),
        "p90_ms": round(float(k.get("lc_e2e_p90_ms", k["lc_e2e_p50_ms"])), 2),
        "p99_ms": round(float(k["lc_e2e_p99_ms"]), 2),
        "goodput_qps": round(float(k["lc_goodput_qps"]), 2),
        "slo_attainment": round(float(k["lc_slo_attainment"]), 4),
        "timeout_degrade_rate": round(float(k.get("timeout_degrade_rate", 0.0)), 4),
        "stage_mean_ms": {
            "orchestrator": round(float(bd["orchestrator"]), 2),
            "ann": round(float(bd["tool_ann"]), 2),
            "feature_store": round(float(bd["tool_feature_store"]), 2),
            "coarse_ranker": round(float(bd["tool_coarse_ranker"]), 2),
            "scatter_gather_tail": round(float(bd["scatter_gather_tail"]), 2),
            "inter_node_nic": round(float(bd["inter_node_nic"]), 2),
            "tool_queueing": round(float(bd["tool_queueing"]), 2),
        },
        "bottleneck_ranking": resp.get("bottleneck_ranking", []),
        "sim_wall_time_ms": float(k.get("sim_wall_time_ms", 0.0)),
    }
    return sim_summary, resp


async def run_all_suites(
    ann_rpc_ep: str,
    ann_http_ep: str,
    rank_rpc_ep: str,
    rank_http_ep: str,
    output_dir: Path,
    cpu_node_cores: int = 32,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ann_h, ann_p = ann_rpc_ep.split(":")
    rank_h, rank_p = rank_rpc_ep.split(":")

    await wait_worker_ready(ann_h, int(ann_p), "ANN-Worker (Node 1)")
    await wait_worker_ready(rank_h, int(rank_p), "Rank-Worker (Node 2)")

    ann_pool = AsyncBinaryConnPool(ann_h, int(ann_p), size=32)
    rank_pool = AsyncBinaryConnPool(rank_h, int(rank_p), size=32)
    await ann_pool.start()
    await rank_pool.start()

    try:
        # ── SUITE A: Multi-Node 0-LLM End-to-End Gap + Bursty OOD + Soft Timeout ──
        suite_a_cfgs: List[ScenarioConfig] = [
            ScenarioConfig(
                name="a1_e2e_low_80qps", suite="A", qps=80.0, duration_s=12.0, warmup_s=2.5, sla_p99_ms=15.0,
                ann_shards=1, ann_replicas=2, ann_cores_per_shard=8, fs_cpu_cores=8, coarse_cpu_cores=8, seed=101,
            ),
            ScenarioConfig(
                name="a2_e2e_med_200qps", suite="A", qps=200.0, duration_s=12.0, warmup_s=2.5, sla_p99_ms=15.0,
                ann_shards=2, ann_replicas=2, ann_cores_per_shard=8, fs_cpu_cores=8, coarse_cpu_cores=8, seed=102,
            ),
            ScenarioConfig(
                name="a3_e2e_high_360qps", suite="A", qps=360.0, duration_s=12.0, warmup_s=2.5, sla_p99_ms=15.0,
                ann_shards=4, ann_replicas=1, ann_cores_per_shard=4, fs_cpu_cores=8, coarse_cpu_cores=8, seed=103,
            ),
            ScenarioConfig(
                name="a4_bursty_ood_spike", suite="A", qps=100.0, burst_spike_mult=3.5, duration_s=16.0, warmup_s=2.5, sla_p99_ms=15.0,
                ann_shards=4, ann_replicas=1, ann_cores_per_shard=4, fs_cpu_cores=8, coarse_cpu_cores=8, seed=104,
            ),
            ScenarioConfig(
                name="a5a_8shard_no_timeout", suite="A", qps=260.0, duration_s=12.0, warmup_s=2.5, sla_p99_ms=15.0,
                ann_shards=8, ann_replicas=1, ann_cores_per_shard=2, ann_timeout_ms=None, fs_cpu_cores=8, coarse_cpu_cores=8, seed=105,
            ),
            ScenarioConfig(
                name="a5b_8shard_soft_timeout_3ms", suite="A", qps=260.0, duration_s=12.0, warmup_s=2.5, sla_p99_ms=15.0,
                ann_shards=8, ann_replicas=1, ann_cores_per_shard=2, ann_timeout_ms=3.0, fs_cpu_cores=8, coarse_cpu_cores=8, seed=105,
            ),
        ]

        # ── SUITE B: 10-Config What-If Ranking Fidelity (Identical 220 QPS Trace) ─
        suite_b_cfgs: List[ScenarioConfig] = [
            ScenarioConfig("b01_fast_funnel_k200", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=1, ann_replicas=4, ann_cores_per_shard=8, fs_k=100, fs_bytes_per_item=256, coarse_k_in=200, coarse_cpu_cores=16, seed=200),
            ScenarioConfig("b02_s1_r2_c8_grpc", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=1, ann_replicas=2, ann_cores_per_shard=8, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b03_s2_r2_c8_grpc", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=2, ann_replicas=2, ann_cores_per_shard=8, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b04_s4_r1_c4_grpc", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=4, ann_replicas=1, ann_cores_per_shard=4, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b05_s8_r1_c2_tail", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=8, ann_replicas=1, ann_cores_per_shard=2, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b06_s8_r1_c2_soft_to", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=8, ann_replicas=1, ann_cores_per_shard=2, ann_timeout_ms=3.0, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b07_ann_cpu_starved_2c", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=1, ann_replicas=1, ann_cores_per_shard=2, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b08_http_json_proto", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           protocol="http_json", ann_shards=1, ann_replicas=2, ann_cores_per_shard=8, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b09_heavy_fs_4kb_500k", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=1, ann_replicas=2, ann_cores_per_shard=8, fs_k=500, fs_bytes_per_item=4096, fs_cpu_cores=8, coarse_k_in=1000, coarse_cpu_cores=8, seed=200),
            ScenarioConfig("b10_heavy_coarse_k5000", "B", qps=220.0, duration_s=11.0, warmup_s=2.0, sla_p99_ms=12.0,
                           ann_shards=1, ann_replicas=2, ann_cores_per_shard=8, fs_k=100, fs_bytes_per_item=1024, coarse_k_in=5000, coarse_cpu_cores=2, seed=200),
        ]

        suite_a_results: List[Dict[str, Any]] = []
        suite_b_results: List[Dict[str, Any]] = []

        print("\n================ SUITE A: Multi-Node 0-LLM E2E Gap + Bursty OOD + Soft Timeout ================", flush=True)
        for cfg in suite_a_cfgs:
            trace_rows, jsonl = generate_deterministic_trace(cfg)
            real_sum, real_df = await replay_trace_on_real_cluster(
                cfg, trace_rows, ann_pool, rank_pool, ann_http_ep, rank_http_ep
            )
            sim_sum, _ = run_simulator_on_exact_trace(cfg, jsonl, cpu_node_cores=cpu_node_cores)
            if cfg.name == "a4_bursty_ood_spike":
                real_df.to_parquet(output_dir / "real_a4_bursty_ood.parquet", index=False)
                (output_dir / "trace_a4_bursty_ood.jsonl").write_text(jsonl, encoding="utf-8")

            p50_err = abs(sim_sum["p50_ms"] - real_sum["p50_ms"]) / max(real_sum["p50_ms"], 1e-3) * 100.0
            p99_err = abs(sim_sum["p99_ms"] - real_sum["p99_ms"]) / max(real_sum["p99_ms"], 1e-3) * 100.0
            rec = {
                "config": asdict(cfg),
                "real": real_sum,
                "simulator": sim_sum,
                "errors": {
                    "p50_rel_err_pct": round(p50_err, 2),
                    "p99_rel_err_pct": round(p99_err, 2),
                    "p50_abs_diff_ms": round(sim_sum["p50_ms"] - real_sum["p50_ms"], 2),
                    "p99_abs_diff_ms": round(sim_sum["p99_ms"] - real_sum["p99_ms"], 2),
                    "slo_abs_diff_pp": round(abs(sim_sum["slo_attainment"] - real_sum["slo_attainment"]) * 100.0, 2),
                },
            }
            suite_a_results.append(rec)
            print(
                f"  [{cfg.name:28s}] Real p50/p99={real_sum['p50_ms']:6.2f}/{real_sum['p99_ms']:6.2f}ms "
                f"(ann={real_sum['stage_mean_ms']['ann']:.2f}, fs={real_sum['stage_mean_ms']['feature_store']:.2f}, c={real_sum['stage_mean_ms']['coarse_ranker']:.2f}, TO={real_sum['timeout_degrade_rate']*100:4.1f}%) "
                f"| Sim p50/p99={sim_sum['p50_ms']:6.2f}/{sim_sum['p99_ms']:6.2f}ms "
                f"(ann={sim_sum['stage_mean_ms']['ann']:.2f}, fs={sim_sum['stage_mean_ms']['feature_store']:.2f}, c={sim_sum['stage_mean_ms']['coarse_ranker']:.2f}, TO={sim_sum['timeout_degrade_rate']*100:4.1f}%)",
                flush=True,
            )

        print("\n================ SUITE B: 10-Config What-If Ranking Fidelity ================", flush=True)
        for cfg in suite_b_cfgs:
            trace_rows, jsonl = generate_deterministic_trace(cfg)
            real_sum, _ = await replay_trace_on_real_cluster(
                cfg, trace_rows, ann_pool, rank_pool, ann_http_ep, rank_http_ep
            )
            sim_sum, _ = run_simulator_on_exact_trace(cfg, jsonl, cpu_node_cores=cpu_node_cores)
            p50_err = abs(sim_sum["p50_ms"] - real_sum["p50_ms"]) / max(real_sum["p50_ms"], 1e-3) * 100.0
            p99_err = abs(sim_sum["p99_ms"] - real_sum["p99_ms"]) / max(real_sum["p99_ms"], 1e-3) * 100.0
            rec = {
                "name": cfg.name,
                "config": asdict(cfg),
                "real": real_sum,
                "simulator": sim_sum,
                "errors": {"p50_rel_err_pct": round(p50_err, 2), "p99_rel_err_pct": round(p99_err, 2)},
            }
            suite_b_results.append(rec)
            print(
                f"  [{cfg.name:24s}] Real p50/p99={real_sum['p50_ms']:6.2f}/{real_sum['p99_ms']:6.2f}ms GP={real_sum['goodput_qps']:6.1f} "
                f"| Sim p50/p99={sim_sum['p50_ms']:6.2f}/{sim_sum['p99_ms']:6.2f}ms GP={sim_sum['goodput_qps']:6.1f}",
                flush=True,
            )

        real_p50s = [r["real"]["p50_ms"] for r in suite_b_results]
        sim_p50s = [r["simulator"]["p50_ms"] for r in suite_b_results]
        real_p99s = [r["real"]["p99_ms"] for r in suite_b_results]
        sim_p99s = [r["simulator"]["p99_ms"] for r in suite_b_results]
        real_gps = [r["real"]["goodput_qps"] for r in suite_b_results]
        sim_gps = [r["simulator"]["goodput_qps"] for r in suite_b_results]

        real_order_p99 = [r["name"] for r in sorted(suite_b_results, key=lambda x: x["real"]["p99_ms"])]
        sim_order_p99 = [r["name"] for r in sorted(suite_b_results, key=lambda x: x["simulator"]["p99_ms"])]
        real_order_p50 = [r["name"] for r in sorted(suite_b_results, key=lambda x: x["real"]["p50_ms"])]
        sim_order_p50 = [r["name"] for r in sorted(suite_b_results, key=lambda x: x["simulator"]["p50_ms"])]
        ranking_metrics = {
            "p50_spearman_rho": round(float(stats.spearmanr(real_p50s, sim_p50s)[0]), 4),
            "p50_kendall_tau": round(float(stats.kendalltau(real_p50s, sim_p50s)[0]), 4),
            "p99_spearman_rho": round(float(stats.spearmanr(real_p99s, sim_p99s)[0]), 4),
            "p99_kendall_tau": round(float(stats.kendalltau(real_p99s, sim_p99s)[0]), 4),
            "goodput_spearman_rho": round(float(stats.spearmanr(real_gps, sim_gps)[0]), 4),
            "top1_match_p99": real_order_p99[0] == sim_order_p99[0],
            "top1_match_p50": real_order_p50[0] == sim_order_p50[0],
            "top3_overlap_count_p99": len(set(real_order_p99[:3]) & set(sim_order_p99[:3])),
            "worst2_overlap_count_p99": len(set(real_order_p99[-2:]) & set(sim_order_p99[-2:])),
            "real_order_p99_best_to_worst": real_order_p99,
            "sim_order_p99_best_to_worst": sim_order_p99,
        }
        print("\n  [Suite B Ranking Metrics]:", json.dumps(ranking_metrics, indent=2), flush=True)

        # ── SUITE C: Closed-Loop Find Max Capacity + Right-Size Real-Cluster Verification ──
        print("\n================ SUITE C: Closed-Loop Find Max Capacity + Right-Size Verification ================", flush=True)
        from rec_sim.api.server import _run_sim_from_dicts
        from rec_sim.core.capacity_planner import run_capacity_probe, run_right_size

        before_cfg = ScenarioConfig(
            name="c1_before_bottlenecked",
            suite="C",
            qps=360.0,
            duration_s=12.0,
            warmup_s=2.5,
            sla_p99_ms=15.0,
            protocol="http_json",
            ann_shards=4,
            ann_replicas=1,
            ann_cores_per_shard=2,
            fs_cpu_cores=4,
            fs_k=200,
            fs_bytes_per_item=2048,
            coarse_cpu_cores=2,
            coarse_k_in=5000,
            coarse_k_out=100,
            coarse_emb_dim=64,
            seed=301,
        )
        c_trace_rows, c_jsonl = generate_deterministic_trace(before_cfg)
        real_before, _ = await replay_trace_on_real_cluster(
            before_cfg, c_trace_rows, ann_pool, rank_pool, ann_http_ep, rank_http_ep
        )
        sim_before, _ = run_simulator_on_exact_trace(before_cfg, c_jsonl, cpu_node_cores=cpu_node_cores)

        bp_before = build_exact_v3_blueprint(before_cfg, cpu_node_cores=cpu_node_cores)
        wl_before = {
            "lc_qps": before_cfg.qps,
            "feed_qps": 0.0,
            "sla_lc_e2e_p99_ms": before_cfg.sla_p99_ms,
            "sla_lc_ttft_p99_ms": before_cfg.sla_p99_ms,
            "sla_feed_e2e_p99_ms": before_cfg.sla_p99_ms,
            "duration_seconds": 10.0,
            "warmup_seconds": 2.0,
            "seed": 301,
        }
        probe_res = run_capacity_probe(
            blueprint_dict=bp_before,
            workload_dict=wl_before,
            run_sim_fn=_run_sim_from_dicts,
            probe_duration_s=8.0,
        )
        rs_res = run_right_size(
            blueprint_dict=bp_before,
            workload_dict=wl_before,
            run_sim_fn=_run_sim_from_dicts,
            target_lc_qps=before_cfg.qps,
            target_feed_qps=0.0,
            sla_lc_e2e_p99_ms=before_cfg.sla_p99_ms,
            sla_lc_ttft_p99_ms=before_cfg.sla_p99_ms,
            sla_feed_e2e_p99_ms=before_cfg.sla_p99_ms,
            max_gpu_nodes=0,
            max_cpu_nodes=3,
            max_steps=8,
        )

        rec_bp = rs_res["recommended_blueprint"]
        rec_nodes = {n["id"]: n for n in (rec_bp.get("dag_nodes") or [])}
        ann_p = rec_nodes.get("ann_search", {}).get("params", {})
        fs_p = rec_nodes.get("feature_store", {}).get("params", {})
        coarse_p = rec_nodes.get("coarse_ranker", {}).get("params", {})

        after_cfg = copy.deepcopy(before_cfg)
        after_cfg.name = "c2_after_right_sized"
        after_cfg.protocol = str(rec_bp.get("orchestrator_protocol", "grpc"))
        after_cfg.ann_shards = int(ann_p.get("index_shards", rec_bp.get("ann_v2", {}).get("index_shards", before_cfg.ann_shards)))
        after_cfg.ann_replicas = int(ann_p.get("replica_groups", rec_bp.get("ann_v2", {}).get("replica_groups", before_cfg.ann_replicas)))
        after_cfg.ann_cores_per_shard = min(
            16, max(2, int(ann_p.get("cpu_cores_per_shard", rec_bp.get("ann_v2", {}).get("cpu_cores_per_shard", before_cfg.ann_cores_per_shard))))
        )
        after_cfg.fs_cpu_cores = min(
            16, max(4, int(fs_p.get("cpu_cores", rec_bp.get("feature_store", {}).get("cpu_cores", before_cfg.fs_cpu_cores))))
        )
        after_cfg.coarse_cpu_cores = min(
            16, max(4, int(coarse_p.get("cpu_cores", rec_bp.get("coarse_ranker", {}).get("cpu_cores", before_cfg.coarse_cpu_cores))))
        )

        real_after, _ = await replay_trace_on_real_cluster(
            after_cfg, c_trace_rows, ann_pool, rank_pool, ann_http_ep, rank_http_ep
        )
        sim_after, _ = run_simulator_on_exact_trace(after_cfg, c_jsonl, cpu_node_cores=cpu_node_cores)

        suite_c_result = {
            "sla_target_p99_ms": before_cfg.sla_p99_ms,
            "target_qps": before_cfg.qps,
            "before_config": asdict(before_cfg),
            "after_config": asdict(after_cfg),
            "before_real": real_before,
            "before_sim": sim_before,
            "capacity_probe_before": {
                "max_sustainable_qps": probe_res["max_sustainable_qps"],
                "meets_sla_at_current": probe_res["meets_sla_at_current"],
                "bottleneck_ranking": probe_res["bottleneck_ranking"],
            },
            "right_size_summary": {
                "converged": rs_res["converged"],
                "step_log": rs_res["step_log"],
                "component_diffs": rs_res["component_diffs"],
                "node_diffs": rs_res["node_diffs"],
            },
            "after_real": real_after,
            "after_sim": sim_after,
        }
        print(
            f"  [BEFORE] Real p99={real_before['p99_ms']:.2f}ms (SLA={before_cfg.sla_p99_ms}ms, SLO={real_before['slo_attainment']*100:.1f}%) "
            f"| Sim p99={sim_before['p99_ms']:.2f}ms | Probe MaxQPS={probe_res['max_sustainable_qps']:.1f}",
            flush=True,
        )
        print(
            f"  [RIGHT-SIZE] protocol={before_cfg.protocol}->{after_cfg.protocol}, "
            f"ANN S={before_cfg.ann_shards}->{after_cfg.ann_shards} R={before_cfg.ann_replicas}->{after_cfg.ann_replicas} c={before_cfg.ann_cores_per_shard}->{after_cfg.ann_cores_per_shard}, "
            f"FS c={before_cfg.fs_cpu_cores}->{after_cfg.fs_cpu_cores}, Coarse c={before_cfg.coarse_cpu_cores}->{after_cfg.coarse_cpu_cores}",
            flush=True,
        )
        print(
            f"  [AFTER ] Real p99={real_after['p99_ms']:.2f}ms (SLA={before_cfg.sla_p99_ms}ms, SLO={real_after['slo_attainment']*100:.1f}%) "
            f"| Sim p99={sim_after['p99_ms']:.2f}ms",
            flush=True,
        )

        full_report = {
            "metadata": {
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
                "host_node0": socket.gethostname(),
                "ann_endpoint": ann_rpc_ep,
                "rank_endpoint": rank_rpc_ep,
                "cpu_node_cores": cpu_node_cores,
                "gpus_used": 0,
            },
            "suite_a_e2e_gap": suite_a_results,
            "suite_b_ranking_fidelity": {
                "metrics": ranking_metrics,
                "configs": suite_b_results,
            },
            "suite_c_closed_loop_right_size": suite_c_result,
        }
        out_json = output_dir / "v3_cpu_3node_validation_report.json"
        out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
        print(f"\n[DONE] Saved full 3-node 0-GPU validation report -> {out_json}", flush=True)
    finally:
        await ann_pool.close()
        await rank_pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Node 0-GPU Distributed RecSys Real-Cluster Validation")
    parser.add_argument("--worker-ann", action="store_true")
    parser.add_argument("--worker-rank", action="store_true")
    parser.add_argument("--orchestrator", action="store_true")
    parser.add_argument("--bind-host", default="0.0.0.0")
    parser.add_argument("--grpc-port", type=int, default=47100)
    parser.add_argument("--http-port", type=int, default=47200)
    parser.add_argument("--ann-grpc", default="")
    parser.add_argument("--ann-http", default="")
    parser.add_argument("--rank-grpc", default="")
    parser.add_argument("--rank-http", default="")
    parser.add_argument("--cpu-node-cores", type=int, default=32)
    parser.add_argument("--output-dir", default="data/validation_v3")
    args = parser.parse_args()

    if args.worker_ann:
        run_ann_worker(args.bind_host, args.grpc_port, args.http_port)
    elif args.worker_rank:
        run_rank_worker(args.bind_host, args.grpc_port, args.http_port)
    elif args.orchestrator:
        asyncio.run(
            run_all_suites(
                ann_rpc_ep=args.ann_grpc,
                ann_http_ep=args.ann_http,
                rank_rpc_ep=args.rank_grpc,
                rank_http_ep=args.rank_http,
                output_dir=Path(args.output_dir),
                cpu_node_cores=args.cpu_node_cores,
            )
        )
    else:
        parser.error("Specify one of --worker-ann, --worker-rank, or --orchestrator")


if __name__ == "__main__":
    main()
