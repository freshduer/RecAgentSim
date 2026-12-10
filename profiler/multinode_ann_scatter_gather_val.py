#!/usr/bin/env python3
"""Real 9-Node Physical Slurm Distributed Multi-Shard ANN Scatter-Gather Validation.

Deploys REAL isolated FAISS-IVF shard servers across 8 distinct physical Slurm nodes
(1 gateway node + 8 physical shard nodes = 9 physical hosts over the real 20 Gbps NIC):
  - Zero cross-shard Python GIL sharing (every shard runs on a separate physical server).
  - Measures:
      (1) Strong-scaling 1M-vector catalog across S in {1, 2, 4, 8} physical nodes
      (2) Weak-scaling up to 8M vectors (1M vectors/node x 8 physical nodes)
      (3) Real cross-node Soft Timeout (partial_degrade) at S=8 physical nodes
  - Compares measured p50/p99 and tail amplification directly against RecAgentSim v3.2's
    hardware-calibrated ANN Scatter-Gather + 20 Gbps NIC model.

Outputs:
  - data/validation_v3/multinode_8shard_ann_validation.csv
  - data/validation_v3/multinode_8shard_ann_report.json
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Binary framing: [1B op][4B payload_len][payload]
OP_HEALTH = 1
OP_CONFIG = 2
OP_SEARCH = 3
HDR = struct.Struct("<BI")
SEARCH_REQ = struct.Struct("<II")       # (query_idx, top_k)
SEARCH_RESP = struct.Struct("<dI")      # (server_compute_ms, n_results)


def _percentiles(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0, "p99_ms": 0.0}
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p90_ms": round(float(np.percentile(arr, 90)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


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


async def _read_frame(reader: asyncio.StreamReader) -> Tuple[int, bytes]:
    hdr = await reader.readexactly(5)
    op, length = HDR.unpack(hdr)
    body = await reader.readexactly(length) if length > 0 else b""
    return op, body


def _write_frame(writer: asyncio.StreamWriter, op: int, body: bytes) -> None:
    writer.write(HDR.pack(op, len(body)) + body)


# ═════════════════════════════════════════════════════════════════════════════
# Physical Shard Worker (1 process per physical node)
# ═════════════════════════════════════════════════════════════════════════════
class PhysicalShardServer:
    def __init__(self, shard_rank: int, dim: int = 64, max_threads: int = 16) -> None:
        import faiss

        self.shard_rank = shard_rank
        self.dim = dim
        self.host = socket.gethostname()
        avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 16))
        self.n_cpus = min(len(avail), max_threads)
        print(
            f"[Shard-{shard_rank}@{self.host}] Building real FAISS-IVF shards "
            f"(125K, 250K, 500K, 1M x {dim}D) using {self.n_cpus} CPUs...",
            flush=True,
        )
        t0 = time.perf_counter()
        rng = np.random.default_rng(1000 + shard_rank * 37)
        vecs_1m = rng.standard_normal((1_000_000, dim), dtype=np.float32)
        vecs_1m /= np.linalg.norm(vecs_1m, axis=1, keepdims=True) + 1e-8

        q_rng = np.random.default_rng(42)
        self.queries = q_rng.standard_normal((2048, dim), dtype=np.float32)
        self.queries /= np.linalg.norm(self.queries, axis=1, keepdims=True) + 1e-8

        faiss.omp_set_num_threads(self.n_cpus)
        # Build indices for each shard size (strong-scaling 1M/S and weak-scaling 1M/node)
        self.indices: Dict[int, Any] = {}
        for sz, nlist in ((125_000, 64), (250_000, 128), (500_000, 256), (1_000_000, 256)):
            self.indices[sz] = _build_faiss_ivf(np.ascontiguousarray(vecs_1m[:sz]), nlist=nlist, nprobe=16)
        del vecs_1m

        # 1 OMP thread per search worker eliminates OpenMP futex contention under concurrency
        faiss.omp_set_num_threads(1)
        self.active_size = 1_000_000
        self.pool = ThreadPoolExecutor(max_workers=max(4, self.n_cpus))
        # Warmup
        for idx in self.indices.values():
            idx.search(self.queries[0:1], 100)
        print(f"[Shard-{shard_rank}@{self.host}] Ready in {time.perf_counter()-t0:.2f}s", flush=True)

    def _search_sync(self, q_idx: int, top_k: int) -> bytes:
        t0 = time.perf_counter()
        q = self.queries[q_idx % len(self.queries) : (q_idx % len(self.queries)) + 1]
        dists, ids = self.indices[self.active_size].search(q, top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Return realistic top-k (score float32 + id int64 = 12 bytes/item = 1.2KB for top-100)
        payload = dists[0].astype(np.float32).tobytes() + ids[0].astype(np.int64).tobytes()
        return SEARCH_RESP.pack(dt_ms, top_k) + payload

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        loop = asyncio.get_running_loop()
        try:
            while True:
                op, body = await _read_frame(reader)
                if op == OP_HEALTH:
                    _write_frame(writer, OP_HEALTH, self.host.encode("utf-8"))
                    await writer.drain()
                elif op == OP_CONFIG:
                    cfg = json.loads(body.decode("utf-8"))
                    sz = int(cfg["vectors_per_shard"])
                    if sz in self.indices:
                        self.active_size = sz
                    _write_frame(writer, OP_CONFIG, b'{"ok":true}')
                    await writer.drain()
                elif op == OP_SEARCH:
                    q_idx, top_k = SEARCH_REQ.unpack(body)
                    resp = await loop.run_in_executor(self.pool, self._search_sync, q_idx, top_k)
                    _write_frame(writer, OP_SEARCH, resp)
                    await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def run_worker(rank: int, bind_host: str, port: int, max_threads: int) -> None:
    srv_state = PhysicalShardServer(shard_rank=rank, max_threads=max_threads)
    server = await asyncio.start_server(srv_state.handle_client, bind_host, port, limit=16 * 1024 * 1024)
    print(f"[Shard-{rank}@{srv_state.host}] Listening on {bind_host}:{port}", flush=True)
    async with server:
        await server.serve_forever()


# ═════════════════════════════════════════════════════════════════════════════
# Gateway / Orchestrator (Node 0)
# ═════════════════════════════════════════════════════════════════════════════
class ShardConnPool:
    def __init__(self, host: str, port: int, size: int = 32) -> None:
        self.host = host
        self.port = port
        self.size = size
        self._q: asyncio.Queue[Tuple[asyncio.StreamReader, asyncio.StreamWriter]] = asyncio.Queue()

    async def connect(self, timeout_s: float = 120.0) -> str:
        t0 = time.perf_counter()
        last_err: Optional[Exception] = None
        while time.perf_counter() - t0 < timeout_s:
            try:
                r, w = await asyncio.open_connection(self.host, self.port, limit=16 * 1024 * 1024)
                sock = w.get_extra_info("socket")
                if sock is not None:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                _write_frame(w, OP_HEALTH, b"")
                await w.drain()
                _, hbytes = await _read_frame(r)
                await self._q.put((r, w))
                for _ in range(self.size - 1):
                    r2, w2 = await asyncio.open_connection(self.host, self.port, limit=16 * 1024 * 1024)
                    s2 = w2.get_extra_info("socket")
                    if s2 is not None:
                        s2.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    await self._q.put((r2, w2))
                return hbytes.decode("utf-8")
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(1.0)
        raise RuntimeError(f"Failed connecting to shard {self.host}:{self.port}: {last_err}")

    async def call(self, op: int, body: bytes) -> bytes:
        r, w = await self._q.get()
        try:
            _write_frame(w, op, body)
            await w.drain()
            _, resp = await _read_frame(r)
            return resp
        finally:
            await self._q.put((r, w))

    async def close(self) -> None:
        while not self._q.empty():
            _, w = await self._q.get()
            w.close()
            try:
                await w.wait_closed()
            except Exception:
                pass


async def _run_scatter_gather_trial(
    pools: List[ShardConnPool],
    n_shards: int,
    vectors_per_shard: int,
    concurrency: int,
    n_requests: int,
    top_k: int = 100,
    soft_timeout_ms: Optional[float] = None,
) -> Dict[str, Any]:
    active_pools = pools[:n_shards]
    cfg_bytes = json.dumps({"vectors_per_shard": vectors_per_shard}).encode("utf-8")
    await asyncio.gather(*[p.call(OP_CONFIG, cfg_bytes) for p in active_pools])

    # Warmup
    req_warm = SEARCH_REQ.pack(0, top_k)
    for _ in range(8):
        await asyncio.gather(*[p.call(OP_SEARCH, req_warm) for p in active_pools])

    sem = asyncio.Semaphore(concurrency)
    rng = np.random.default_rng(77 + n_shards * 13 + concurrency)
    q_indices = rng.integers(0, 2048, size=n_requests)

    e2e_lats: List[float] = []
    rpc_max_lats: List[float] = []
    shard_compute_lats: List[float] = []
    merge_lats: List[float] = []
    shards_returned_list: List[int] = []
    timed_out_count = 0

    async def _one_query(q_idx: int) -> None:
        nonlocal timed_out_count
        async with sem:
            t_e0 = time.perf_counter()
            req_body = SEARCH_REQ.pack(int(q_idx), top_k)

            async def _rpc(pool: ShardConnPool) -> Tuple[float, float, np.ndarray, np.ndarray]:
                tr0 = time.perf_counter()
                resp = await pool.call(OP_SEARCH, req_body)
                rtt_ms = (time.perf_counter() - tr0) * 1000.0
                srv_ms, nk = SEARCH_RESP.unpack_from(resp, 0)
                off = SEARCH_RESP.size
                d_bytes = nk * 4
                dists = np.frombuffer(resp, dtype=np.float32, count=nk, offset=off)
                ids = np.frombuffer(resp, dtype=np.int64, count=nk, offset=off + d_bytes)
                return rtt_ms, srv_ms, dists, ids

            tasks = [asyncio.create_task(_rpc(p)) for p in active_pools]
            if soft_timeout_ms is not None and soft_timeout_ms > 0:
                done, pending = await asyncio.wait(tasks, timeout=soft_timeout_ms / 1000.0)
                if pending:
                    timed_out_count += 1
                    # Keep background tasks draining connections cleanly, proceed with partial_degrade
                results = [t.result() for t in done if not t.cancelled() and t.exception() is None]
                shards_returned_list.append(len(results))
            else:
                results = await asyncio.gather(*tasks)
                shards_returned_list.append(len(results))

            if results:
                rtts = [r[0] for r in results]
                srvs = [r[1] for r in results]
                rpc_max_lats.append(max(rtts))
                shard_compute_lats.extend(srvs)

                tm0 = time.perf_counter()
                if len(results) > 1:
                    all_d = np.concatenate([r[2] for r in results])
                    all_i = np.concatenate([r[3] for r in results])
                    k_eff = min(top_k, len(all_d))
                    part = np.argpartition(-all_d, k_eff - 1)[:k_eff]
                    _ = all_i[part[np.argsort(-all_d[part])]]
                merge_lats.append((time.perf_counter() - tm0) * 1000.0)

            e2e_lats.append((time.perf_counter() - t_e0) * 1000.0)
            if soft_timeout_ms is not None and soft_timeout_ms > 0:
                # Drain any stragglers asynchronously without blocking the measured E2E latency
                for t in tasks:
                    if not t.done():
                        t.add_done_callback(lambda fut: fut.exception() if not fut.cancelled() else None)

    t_w0 = time.perf_counter()
    await asyncio.gather(*[_one_query(int(q)) for q in q_indices])
    wall_s = max(time.perf_counter() - t_w0, 1e-6)
    # Give stragglers a brief moment to return their pooled connections before next trial
    await asyncio.sleep(0.15)

    st_e = _percentiles(e2e_lats)
    st_r = _percentiles(rpc_max_lats)
    st_s = _percentiles(shard_compute_lats)
    st_m = _percentiles(merge_lats)
    tail_amp = st_e["p99_ms"] / max(st_s["p50_ms"], 1e-4)

    return {
        "n_shards": n_shards,
        "physical_nodes_used": n_shards + 1,
        "vectors_per_shard": vectors_per_shard,
        "total_catalog_vectors": n_shards * vectors_per_shard,
        "concurrency": concurrency,
        "soft_timeout_ms": soft_timeout_ms if soft_timeout_ms else 0.0,
        "n_requests": n_requests,
        "achieved_qps": round(n_requests / wall_s, 2),
        "shard_compute_p50_ms": st_s["p50_ms"],
        "shard_compute_p99_ms": st_s["p99_ms"],
        "rpc_max_p50_ms": st_r["p50_ms"],
        "rpc_max_p99_ms": st_r["p99_ms"],
        "merge_p50_ms": st_m["p50_ms"],
        "e2e_p50_ms": st_e["p50_ms"],
        "e2e_p90_ms": st_e["p90_ms"],
        "e2e_p99_ms": st_e["p99_ms"],
        "tail_amplification_ratio": round(tail_amp, 3),
        "timeout_degrade_rate_pct": round(100.0 * timed_out_count / max(n_requests, 1), 2),
        "avg_shards_returned": round(float(np.mean(shards_returned_list)) if shards_returned_list else 0.0, 3),
    }


async def run_gateway(endpoints: List[str], output_dir: Path) -> None:
    from rec_sim.core.v2_resources import V2HardwareModels

    output_dir.mkdir(parents=True, exist_ok=True)
    pools: List[ShardConnPool] = []
    hosts: List[str] = []
    for ep in endpoints:
        h, p_str = ep.rsplit(":", 1)
        pool = ShardConnPool(h, int(p_str), size=40)
        hname = await pool.connect()
        pools.append(pool)
        hosts.append(hname)
    print(f"[Gateway@{socket.gethostname()}] Connected to {len(pools)} physical shard nodes: {hosts}", flush=True)

    v2_models = V2HardwareModels(profile_dir=str(REPO_ROOT / "data" / "profiles"))

    def _sim_ann_percentiles(
        index_shards: int,
        concurrency: int,
        catalog_million: float,
        cpu_cores_per_shard: int = 16,
        nic_gbps: float = 20.0,
        timeout_ms: Optional[float] = None,
        n_draws: int = 2000,
    ) -> Dict[str, float]:
        rng_s = np.random.default_rng(12345 + index_shards * 31 + concurrency)
        # Cross-node payload per shard: query 256B + top-100 response 1.2KB ~ 1.5KB per shard
        nic_ms = v2_models.predict_nic_transfer_ms(
            payload_kb=1.5 * index_shards,
            concurrency=concurrency,
            nic_gbps=nic_gbps,
            same_node=False,
        )
        tots = []
        degraded = 0
        for _ in range(n_draws):
            b_ms, t_ms, m_ms, is_deg, _, _ = v2_models.sample_ann_scatter_gather_with_timeout(
                index_shards=index_shards,
                concurrency=concurrency,
                cpu_cores_per_shard=cpu_cores_per_shard,
                catalog_million=catalog_million,
                rng=rng_s,
                timeout_ms=timeout_ms,
                on_timeout="partial_degrade",
            )
            tots.append(b_ms + t_ms + m_ms + nic_ms)
            if is_deg:
                degraded += 1
        arr = np.asarray(tots, dtype=np.float64)
        return {
            "e2e_p50_ms": float(np.percentile(arr, 50)),
            "e2e_p99_ms": float(np.percentile(arr, 99)),
            "degrade_pct": round(100.0 * degraded / n_draws, 2),
        }

    rows: List[Dict[str, Any]] = []

    # 1. Strong-scaling 1M catalog across S in {1, 2, 4, 8} physical nodes
    print("\n=== [1/3] Real Physical Multi-Node Strong Scaling (1M catalog across 1..8 nodes) ===", flush=True)
    for s in (1, 2, 4, 8):
        if s > len(pools):
            continue
        vps = 1_000_000 // s
        for conc in (1, 4, 16, 32):
            n_req = max(120, conc * 12)
            row = await _run_scatter_gather_trial(pools, s, vps, conc, n_req, top_k=100, soft_timeout_ms=None)
            sim_res = _sim_ann_percentiles(
                index_shards=s,
                concurrency=conc,
                catalog_million=1.0,
                cpu_cores_per_shard=16,
                nic_gbps=20.0,
            )
            row["regime"] = "strong_1m"
            row["sim_e2e_p50_ms"] = round(float(sim_res["e2e_p50_ms"]), 4)
            row["sim_e2e_p99_ms"] = round(float(sim_res["e2e_p99_ms"]), 4)
            row["p50_abs_err_ms"] = round(abs(row["e2e_p50_ms"] - row["sim_e2e_p50_ms"]), 4)
            row["p99_abs_err_ms"] = round(abs(row["e2e_p99_ms"] - row["sim_e2e_p99_ms"]), 4)
            rows.append(row)
            print(
                f"  [Strong-1M] S={s} ({s+1} nodes) c={conc:2d} | QPS={row['achieved_qps']:7.1f} | "
                f"Real p50/p99={row['e2e_p50_ms']:5.2f}/{row['e2e_p99_ms']:5.2f}ms (amp={row['tail_amplification_ratio']:.2f}x) | "
                f"Sim p50/p99={row['sim_e2e_p50_ms']:5.2f}/{row['sim_e2e_p99_ms']:5.2f}ms",
                flush=True,
            )

    # 2. Weak-scaling 1M vectors PER physical node (up to 8M vectors across 8 physical nodes!)
    print("\n=== [2/3] Real Physical Multi-Node Weak Scaling (1M/node -> up to 8M vectors on 8 nodes) ===", flush=True)
    for s in (1, 2, 4, 8):
        if s > len(pools):
            continue
        for conc in (1, 8, 16, 32):
            n_req = max(120, conc * 12)
            row = await _run_scatter_gather_trial(pools, s, 1_000_000, conc, n_req, top_k=100, soft_timeout_ms=None)
            sim_res = _sim_ann_percentiles(
                index_shards=s,
                concurrency=conc,
                catalog_million=float(s),
                cpu_cores_per_shard=16,
                nic_gbps=20.0,
            )
            row["regime"] = "weak_1m_per_node"
            row["sim_e2e_p50_ms"] = round(float(sim_res["e2e_p50_ms"]), 4)
            row["sim_e2e_p99_ms"] = round(float(sim_res["e2e_p99_ms"]), 4)
            row["p50_abs_err_ms"] = round(abs(row["e2e_p50_ms"] - row["sim_e2e_p50_ms"]), 4)
            row["p99_abs_err_ms"] = round(abs(row["e2e_p99_ms"] - row["sim_e2e_p99_ms"]), 4)
            rows.append(row)
            print(
                f"  [Weak-{s}M ] S={s} ({s+1} nodes) c={conc:2d} | QPS={row['achieved_qps']:7.1f} | "
                f"Real p50/p99={row['e2e_p50_ms']:5.2f}/{row['e2e_p99_ms']:5.2f}ms (amp={row['tail_amplification_ratio']:.2f}x) | "
                f"Sim p50/p99={row['sim_e2e_p50_ms']:5.2f}/{row['sim_e2e_p99_ms']:5.2f}ms",
                flush=True,
            )

    # 3. Real 8-Node (8M-vector) Soft Timeout A/B (partial_degrade cutting tail latency)
    print("\n=== [3/3] Real 9-Node (8M-Vector) Soft Timeout Tail-Cutting A/B ===", flush=True)
    if len(pools) >= 8:
        base_8m = [r for r in rows if r["regime"] == "weak_1m_per_node" and r["n_shards"] == 8 and r["concurrency"] == 32][-1]
        p50_ref = base_8m["e2e_p50_ms"]
        p90_ref = base_8m["e2e_p90_ms"]
        for to_ms in (None, round(p90_ref * 1.05, 2), round(p50_ref * 1.25, 2)):
            row = await _run_scatter_gather_trial(pools, 8, 1_000_000, 32, 320, top_k=100, soft_timeout_ms=to_ms)
            sim_res = _sim_ann_percentiles(
                index_shards=8,
                concurrency=32,
                catalog_million=8.0,
                cpu_cores_per_shard=16,
                nic_gbps=20.0,
                timeout_ms=to_ms,
            )
            row["regime"] = "soft_timeout_8node_8m"
            row["sim_e2e_p50_ms"] = round(float(sim_res["e2e_p50_ms"]), 4)
            row["sim_e2e_p99_ms"] = round(float(sim_res["e2e_p99_ms"]), 4)
            row["p50_abs_err_ms"] = round(abs(row["e2e_p50_ms"] - row["sim_e2e_p50_ms"]), 4)
            row["p99_abs_err_ms"] = round(abs(row["e2e_p99_ms"] - row["sim_e2e_p99_ms"]), 4)
            rows.append(row)
            print(
                f"  [SoftTO-8N] TO={row['soft_timeout_ms']:5.2f}ms | Real p50/p99={row['e2e_p50_ms']:5.2f}/{row['e2e_p99_ms']:5.2f}ms "
                f"| Sim p50/p99={row['sim_e2e_p50_ms']:5.2f}/{row['sim_e2e_p99_ms']:5.2f}ms "
                f"| degrade={row['timeout_degrade_rate_pct']:5.1f}% avg_shards={row['avg_shards_returned']:.2f}/8",
                flush=True,
            )

    for p in pools:
        await p.close()

    df = pd.DataFrame(rows)
    csv_path = output_dir / "multinode_8shard_ann_validation.csv"
    df.to_csv(csv_path, index=False)

    report = {
        "gateway_host": socket.gethostname(),
        "shard_hosts": hosts,
        "total_physical_nodes": len(hosts) + 1,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "rows": rows,
    }
    json_path = output_dir / "multinode_8shard_ann_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {len(rows)} rows -> {csv_path} & {json_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--bind-host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=47100)
    ap.add_argument("--max-threads", type=int, default=16)
    ap.add_argument("--gateway", action="store_true")
    ap.add_argument("--endpoints", type=str, default="")
    ap.add_argument("--output-dir", type=str, default="data/validation_v3")
    args = ap.parse_args()

    if args.worker:
        asyncio.run(run_worker(args.rank, args.bind_host, args.port, args.max_threads))
    elif args.gateway:
        eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
        asyncio.run(run_gateway(eps, Path(args.output_dir)))
    else:
        raise SystemExit("Specify --worker or --gateway")


if __name__ == "__main__":
    main()
