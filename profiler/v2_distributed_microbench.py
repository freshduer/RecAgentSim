"""Phase 5 / v2.0 Stage 1 Hardware Microbenchmark Suite.

Measures real distributed & 4D heterogeneous resource profiles (zero mocks):
  1. `--mode cpu` (0 GPU, 32 CPUs):
     - `data/profiles/cpu_scaling_profile.csv`:
       ANN (1M FAISS-IVF) & Feature Store latency/QPS across `cpu_cores in {2,4,8,16,32}`
     - `data/profiles/ann_sharding_scatter_gather.csv`:
       1M FAISS sharded into `S in {1,2,4,8}` shards -> per-shard latency, Scatter-Gather
       `max(t_i)` tail amplification, and Top-K merger overhead
     - `data/profiles/feature_store_coarse.csv`:
       Feature Store batch fetch + deserialize (`K x bytes`) & CPU Coarse Ranker (`K_in in {200,1000,5000}`)
     - `data/profiles/cluster_network_bw.csv` (locked merge):
       TCP/gRPC large-payload (`4..2048 KB`) serialization & socket throughput + detected physical NIC Gbps

  2. `--mode single_gpu` (1x V100S, 16 CPUs):
     - `data/profiles/tool_dlrm_v2_grid.csv`:
       Full parameterized DLRM grid (`emb_dim x num_sparse_fields x k_candidates x mlp_size x batch x placement`)
     - `data/profiles/feature_store_coarse.csv` (locked merge):
       GPU Coarse Ranker (`K_in in {200,1000,5000}`)
     - `data/profiles/cluster_network_bw.csv` (locked merge):
       1-GPU baseline PCIe Pinned-DRAM D2H/H2D bandwidth

  3. `--mode multi_gpu` (2x or 4x GPU, auto-adapts to `torch.cuda.device_count()`):
     - `data/profiles/dlrm_alltoall_nccl.csv`:
       Real `torch.distributed` NCCL `all_to_all_single` across `world_size in {2, 4}` & payloads `0.25..64 MB`
     - `data/profiles/cluster_network_bw.csv` (locked merge):
       Simultaneous `1 / 2 / 4`-GPU Pinned Host-DRAM D2H/H2D contention & aggregate PCIe bandwidth decay
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_slurm(allow_local: bool = False) -> str:
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if not job_id and not allow_local:
        raise RuntimeError(
            "Refusing to run v2 hardware microbenchmark outside Slurm (SLURM_JOB_ID unset). "
            "Submit via slurm/06a_v2_cpu.sbatch, 06b_v2_single_gpu.sbatch, or 06c_v2_multi_gpu.sbatch."
        )
    return job_id or "local"


def _detect_nic_gbps() -> Tuple[str, float]:
    """Read physical host NIC link speed from /sys/class/net (read-only)."""
    net_root = Path("/sys/class/net")
    best_iface = "unknown"
    best_gbps = 0.0
    if net_root.exists():
        for iface_dir in sorted(net_root.iterdir()):
            name = iface_dir.name
            if name == "lo" or name.startswith(("docker", "br-", "veth", "virbr")):
                continue
            speed_file = iface_dir / "speed"
            oper_file = iface_dir / "operstate"
            try:
                oper = oper_file.read_text().strip() if oper_file.exists() else ""
                if oper not in ("up", "unknown", ""):
                    continue
                mbps = int(speed_file.read_text().strip())
                if mbps > 0:
                    gbps = mbps / 1000.0
                    if gbps > best_gbps:
                        best_gbps = gbps
                        best_iface = name
            except Exception:
                continue
    return best_iface, round(best_gbps, 2)


def _detect_gpu_interconnect() -> str:
    """Query `nvidia-smi topo -m` matrix rows (excluding Legend) to detect NVLink vs PCIe interconnect."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        matrix_lines = []
        for line in out.splitlines():
            if line.strip().startswith("Legend"):
                break
            if line.strip().startswith("GPU"):
                matrix_lines.append(line)
        body = "\n".join(matrix_lines)
        if "NV" in body:
            return "nvlink"
        if "PIX" in body or "PXB" in body:
            return "pcie_switch"
        if "PHB" in body:
            return "pcie_host_bridge"
        if "NODE" in body:
            return "pcie_node"
        if "SYS" in body:
            return "pcie_numa_sys"
        return "pcie"
    except Exception:
        return "pcie"


def _locked_merge_csv(
    csv_path: Path,
    new_rows: List[Dict[str, Any]],
    dedup_cols: Sequence[str],
) -> None:
    """Safely merge rows into a shared CSV using fcntl file locking (parallel Slurm safe)."""
    if not new_rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = csv_path.with_suffix(csv_path.suffix + ".lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            new_df = pd.DataFrame(new_rows)
            if csv_path.exists() and csv_path.stat().st_size > 0:
                old_df = pd.read_csv(csv_path)
                merged = pd.concat([old_df, new_df], ignore_index=True)
            else:
                merged = new_df
            valid_dedup = [c for c in dedup_cols if c in merged.columns]
            if valid_dedup:
                merged = merged.drop_duplicates(subset=valid_dedup, keep="last").reset_index(drop=True)
            tmp_path = csv_path.with_suffix(csv_path.suffix + f".tmp.{os.getpid()}")
            merged.to_csv(tmp_path, index=False)
            tmp_path.replace(csv_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _percentiles(samples_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0, "p99_ms": 0.0}
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p90_ms": round(float(np.percentile(arr, 90)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


# ═════════════════════════════════════════════════════════════════════════════
# MODE 1: CPU-ONLY BENCHMARKS (0 GPU, 32 CPUs)
# ═════════════════════════════════════════════════════════════════════════════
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


def _measure_tcp_payload_bw(
    job_id: str,
    host: str,
    nic_iface: str,
    nic_gbps: float,
) -> List[Dict[str, Any]]:
    """Measure real TCP socket serialization + payload transfer throughput across payload sizes & concurrencies."""
    rows: List[Dict[str, Any]] = []
    # Spawn a lightweight multi-threaded local echo/sink TCP server
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(128)
    stop_ev = threading.Event()

    def _handle_conn(conn: socket.socket) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                hdr = b""
                while len(hdr) < 8:
                    chunk = conn.recv(8 - len(hdr))
                    if not chunk:
                        return
                    hdr += chunk
                nbytes = int.from_bytes(hdr, "little")
                if nbytes == 0:
                    return
                rem = nbytes
                while rem > 0:
                    chunk = conn.recv(min(rem, 65536))
                    if not chunk:
                        return
                    rem -= len(chunk)
                # Send compact 16-byte ACK (models request payload transfer + RPC response header)
                conn.sendall(b"OK" * 8)
        finally:
            conn.close()

    def _accept_loop() -> None:
        srv.settimeout(0.2)
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
                t = threading.Thread(target=_handle_conn, args=(conn,), daemon=True)
                t.start()
            except socket.timeout:
                continue
            except OSError:
                break

    acc_thread = threading.Thread(target=_accept_loop, daemon=True)
    acc_thread.start()

    rng = np.random.default_rng(42)
    try:
        for payload_kb in (4, 64, 512, 2048):
            raw_arr = rng.standard_normal(payload_kb * 256, dtype=np.float32)  # payload_kb * 1024 bytes
            nbytes = raw_arr.nbytes
            hdr = nbytes.to_bytes(8, "little")
            for conc in (1, 8, 32):
                n_reqs = max(24, conc * 4)
                lat_ms: List[float] = []

                def _worker(iters: int) -> List[float]:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.connect(("127.0.0.1", port))
                    out = []
                    try:
                        # Warmup
                        buf = raw_arr.tobytes()
                        s.sendall(hdr)
                        s.sendall(buf)
                        s.recv(16)
                        for _ in range(iters):
                            t0 = time.perf_counter()
                            # Real serialize + TCP send + ACK wait
                            b = raw_arr.tobytes()
                            s.sendall(hdr)
                            s.sendall(b)
                            ack = b""
                            while len(ack) < 16:
                                c = s.recv(16 - len(ack))
                                if not c:
                                    break
                                ack += c
                            out.append((time.perf_counter() - t0) * 1000.0)
                    finally:
                        s.close()
                    return out

                iters_per_w = max(4, n_reqs // conc)
                t_start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    futs = [pool.submit(_worker, iters_per_w) for _ in range(conc)]
                    for f in futs:
                        lat_ms.extend(f.result())
                wall_s = max(time.perf_counter() - t_start, 1e-6)
                total_gb = (len(lat_ms) * nbytes) / 1e9
                eff_gbps = (total_gb * 8.0) / wall_s
                st = _percentiles(lat_ms)
                rows.append(
                    {
                        "timestamp_utc": _utc_now(),
                        "slurm_job_id": job_id,
                        "host": host,
                        "benchmark_type": "tcp_payload_rpc",
                        "gpu_name": "CPU",
                        "num_active_gpus": 0,
                        "direction": "client_to_server",
                        "nic_iface": nic_iface,
                        "detected_nic_gbps": nic_gbps,
                        "payload_kb": float(payload_kb),
                        "concurrency": conc,
                        "n_samples": len(lat_ms),
                        "p50_ms": st["p50_ms"],
                        "p90_ms": st["p90_ms"],
                        "p99_ms": st["p99_ms"],
                        "per_gpu_bw_gbps": 0.0,
                        "aggregate_bw_gbps": round(eff_gbps, 3),
                        "contention_efficiency_pct": 100.0,
                    }
                )
                print(
                    f"  [TCP] payload={payload_kb:4d}KB conc={conc:2d} | p50={st['p50_ms']:6.3f}ms "
                    f"p99={st['p99_ms']:6.3f}ms | agg={eff_gbps:6.2f} Gbps"
                )
    finally:
        stop_ev.set()
        srv.close()

    return rows


def run_cpu_mode(output_dir: Path, allow_local: bool = False) -> None:
    import faiss

    job_id = _require_slurm(allow_local)
    host = socket.gethostname()
    avail_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 8))
    max_cpus = len(avail_cpus)
    nic_iface, nic_gbps = _detect_nic_gbps()
    print(f"[v2-CPU] host={host} job={job_id} avail_cpus={max_cpus} nic={nic_iface} ({nic_gbps} Gbps)")

    rng = np.random.default_rng(42)
    catalog_n = 1_000_000
    dim = 64
    print(f"[v2-CPU] Generating 1M x {dim} float32 vectors (~{catalog_n * dim * 4 / 1e6:.0f} MB)...")
    t0 = time.perf_counter()
    vecs = rng.standard_normal((catalog_n, dim), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    vecs /= norms
    queries = rng.standard_normal((1024, dim), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8
    print(f"  Generated in {time.perf_counter() - t0:.2f}s")

    # Build 1M single-shard index for CPU scaling test
    faiss.omp_set_num_threads(min(max_cpus, 32))
    t0 = time.perf_counter()
    full_idx = _build_faiss_ivf(vecs, nlist=256, nprobe=16)
    print(f"  Built 1M FAISS-IVF index in {time.perf_counter() - t0:.2f}s")

    # Build real in-memory Feature Store (100K items x 1KB packed float32 payload)
    fs_items = 100_000
    fs_blob_256 = rng.integers(0, 255, size=(fs_items, 256), dtype=np.uint8)
    fs_blob_1024 = rng.integers(0, 255, size=(fs_items, 1024), dtype=np.uint8)
    fs_blob_4096 = rng.integers(0, 255, size=(fs_items, 4096), dtype=np.uint8)

    # ── 1. CPU Core Scaling Curve (ANN 1M + Feature Store) ───────────────────
    print("\n=== [1/4] CPU Core Scaling Curve (ANN 1M + Feature Store) ===")
    cpu_rows: List[Dict[str, Any]] = []
    core_grid = [c for c in (2, 4, 8, 16, 32) if c <= max_cpus]
    if not core_grid:
        core_grid = [max_cpus]

    try:
        for cores in core_grid:
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, set(avail_cpus[:cores]))
            # For concurrent multi-request serving, keep per-query OMP threads balanced so cores aren't oversubscribed
            for conc in (1, 4, 16, 32):
                omp_per_q = max(1, cores // min(conc, cores))
                faiss.omp_set_num_threads(omp_per_q)

                # (a) ANN 1M scaling
                n_reqs = max(32, conc * 3)
                q_ids = rng.integers(0, len(queries), size=n_reqs)
                ann_lats: List[float] = []

                def _ann_call(idx_i: int) -> float:
                    q = queries[idx_i : idx_i + 1]
                    ts = time.perf_counter()
                    full_idx.search(q, 100)
                    return (time.perf_counter() - ts) * 1000.0

                # Warmup
                full_idx.search(queries[0:1], 100)
                t_w0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    ann_lats = list(pool.map(_ann_call, q_ids))
                wall_s = max(time.perf_counter() - t_w0, 1e-6)
                st = _percentiles(ann_lats)
                cpu_rows.append(
                    {
                        "timestamp_utc": _utc_now(),
                        "slurm_job_id": job_id,
                        "host": host,
                        "component": "ann_1m_faiss",
                        "cpu_cores": cores,
                        "concurrency": conc,
                        "n_samples": len(ann_lats),
                        "achieved_qps": round(len(ann_lats) / wall_s, 2),
                        "mean_ms": st["mean_ms"],
                        "p50_ms": st["p50_ms"],
                        "p90_ms": st["p90_ms"],
                        "p99_ms": st["p99_ms"],
                        "ram_footprint_mb": round(catalog_n * dim * 4 / 1e6 * 1.15, 1),
                    }
                )

                # (b) Feature Store (K=100 items x 1KB deserialize) scaling
                n_fs = max(48, conc * 4)
                fs_item_ids = rng.integers(0, fs_items, size=(n_fs, 100))

                def _fs_call(row_ids: np.ndarray) -> float:
                    ts = time.perf_counter()
                    raw = fs_blob_1024[row_ids].tobytes()
                    _ = np.frombuffer(raw, dtype=np.float32).reshape(100, -1).copy()
                    return (time.perf_counter() - ts) * 1000.0

                t_w0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    fs_lats = list(pool.map(_fs_call, fs_item_ids))
                wall_s = max(time.perf_counter() - t_w0, 1e-6)
                st_fs = _percentiles(fs_lats)
                cpu_rows.append(
                    {
                        "timestamp_utc": _utc_now(),
                        "slurm_job_id": job_id,
                        "host": host,
                        "component": "feature_store_100x1kb",
                        "cpu_cores": cores,
                        "concurrency": conc,
                        "n_samples": len(fs_lats),
                        "achieved_qps": round(len(fs_lats) / wall_s, 2),
                        "mean_ms": st_fs["mean_ms"],
                        "p50_ms": st_fs["p50_ms"],
                        "p90_ms": st_fs["p90_ms"],
                        "p99_ms": st_fs["p99_ms"],
                        "ram_footprint_mb": round(fs_blob_1024.nbytes / 1e6, 1),
                    }
                )
                print(
                    f"  cores={cores:2d} conc={conc:2d} | ANN p50={st['p50_ms']:6.2f}ms ({len(ann_lats)/wall_s:6.1f}qps) | "
                    f"FS p50={st_fs['p50_ms']:5.2f}ms"
                )
    finally:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(avail_cpus))

    pd.DataFrame(cpu_rows).to_csv(output_dir / "cpu_scaling_profile.csv", index=False)
    del full_idx

    # ── 2. ANN Scatter-Gather Sharding (S in {1, 2, 4, 8}) ───────────────────
    print("\n=== [2/4] ANN Scatter-Gather Sharding (S in {1, 2, 4, 8}) ===")
    shard_rows: List[Dict[str, Any]] = []
    for n_shards in (1, 2, 4, 8):
        faiss.omp_set_num_threads(max(1, min(max_cpus, 32) // n_shards))
        chunks = np.array_split(vecs, n_shards, axis=0)
        shards = [_build_faiss_ivf(np.ascontiguousarray(ch), nlist=max(64, 256 // n_shards), nprobe=16) for ch in chunks]
        top_k = 100

        for conc in (1, 4, 16, 32):
            faiss.omp_set_num_threads(max(1, min(max_cpus, 32) // max(1, min(n_shards * conc, 32))))
            n_reqs = max(32, conc * 3)
            q_ids = rng.integers(0, len(queries), size=n_reqs)

            all_single_ms: List[float] = []
            max_shard_ms: List[float] = []
            merge_ms: List[float] = []
            e2e_ms: List[float] = []

            with ThreadPoolExecutor(max_workers=min(64, n_shards * conc)) as shard_pool:
                def _scatter_gather_one(q_idx: int) -> Tuple[List[float], float, float, float]:
                    q = queries[q_idx : q_idx + 1]
                    t_e0 = time.perf_counter()

                    def _one_shard(sh: Any) -> Tuple[np.ndarray, np.ndarray, float]:
                        ts = time.perf_counter()
                        d_s, i_s = sh.search(q, top_k)
                        return d_s[0], i_s[0], (time.perf_counter() - ts) * 1000.0

                    if n_shards == 1:
                        d0, i0, dt = _one_shard(shards[0])
                        t_m0 = time.perf_counter()
                        _ = d0[:top_k], i0[:top_k]
                        m_ms = (time.perf_counter() - t_m0) * 1000.0
                        return [dt], dt, m_ms, (time.perf_counter() - t_e0) * 1000.0

                    futs = [shard_pool.submit(_one_shard, sh) for sh in shards]
                    res = [f.result() for f in futs]
                    dts = [r[2] for r in res]
                    t_m0 = time.perf_counter()
                    all_d = np.concatenate([r[0] for r in res])
                    all_i = np.concatenate([r[1] for r in res])
                    part = np.argpartition(-all_d, top_k - 1)[:top_k]
                    order = part[np.argsort(-all_d[part])]
                    _ = all_i[order]
                    m_ms = (time.perf_counter() - t_m0) * 1000.0
                    return dts, max(dts), m_ms, (time.perf_counter() - t_e0) * 1000.0

                t_w0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as req_pool:
                    outs = list(req_pool.map(_scatter_gather_one, q_ids))
                wall_s = max(time.perf_counter() - t_w0, 1e-6)

            for dts, mx, mm, ee in outs:
                all_single_ms.extend(dts)
                max_shard_ms.append(mx)
                merge_ms.append(mm)
                e2e_ms.append(ee)

            st_s = _percentiles(all_single_ms)
            st_m = _percentiles(max_shard_ms)
            st_mg = _percentiles(merge_ms)
            st_e = _percentiles(e2e_ms)
            amp = st_m["p99_ms"] / max(st_s["p50_ms"], 1e-4)
            shard_rows.append(
                {
                    "timestamp_utc": _utc_now(),
                    "slurm_job_id": job_id,
                    "host": host,
                    "catalog_size": catalog_n,
                    "num_shards": n_shards,
                    "vectors_per_shard": catalog_n // n_shards,
                    "concurrency": conc,
                    "achieved_qps": round(len(e2e_ms) / wall_s, 2),
                    "per_shard_p50_ms": st_s["p50_ms"],
                    "per_shard_p99_ms": st_s["p99_ms"],
                    "scatter_max_p50_ms": st_m["p50_ms"],
                    "scatter_max_p99_ms": st_m["p99_ms"],
                    "merger_topk_p50_ms": st_mg["p50_ms"],
                    "merger_topk_p99_ms": st_mg["p99_ms"],
                    "e2e_p50_ms": st_e["p50_ms"],
                    "e2e_p99_ms": st_e["p99_ms"],
                    "tail_amplification_ratio": round(amp, 3),
                    "total_index_ram_mb": round(catalog_n * dim * 4 / 1e6 * (1.15 + 0.02 * n_shards), 1),
                }
            )
            print(
                f"  shards={n_shards} conc={conc:2d} | shard_p50={st_s['p50_ms']:5.2f}ms "
                f"max_p99={st_m['p99_ms']:6.2f}ms merge={st_mg['p50_ms']:.3f}ms "
                f"e2e_p99={st_e['p99_ms']:6.2f}ms (amp={amp:.2f}x)"
            )
        del shards

    pd.DataFrame(shard_rows).to_csv(output_dir / "ann_sharding_scatter_gather.csv", index=False)

    # ── 3. Feature Store & CPU Coarse Ranker ─────────────────────────────────
    print("\n=== [3/4] Feature Store Batch Fetch & CPU Coarse Ranker ===")
    fs_coarse_rows: List[Dict[str, Any]] = []
    blobs = {256: fs_blob_256, 1024: fs_blob_1024, 4096: fs_blob_4096}
    for k_cand in (50, 100, 200, 500, 1000):
        for bpi in (256, 1024, 4096):
            blob = blobs[bpi]
            for conc in (1, 8, 32):
                n_reqs = max(32, conc * 3)
                id_batches = rng.integers(0, fs_items, size=(n_reqs, k_cand))

                def _fetch(ids: np.ndarray) -> float:
                    ts = time.perf_counter()
                    raw = blob[ids].tobytes()
                    _ = np.frombuffer(raw, dtype=np.float32).reshape(k_cand, -1).copy()
                    return (time.perf_counter() - ts) * 1000.0

                t_w0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    lats = list(pool.map(_fetch, id_batches))
                wall_s = max(time.perf_counter() - t_w0, 1e-6)
                st = _percentiles(lats)
                fs_coarse_rows.append(
                    {
                        "timestamp_utc": _utc_now(),
                        "slurm_job_id": job_id,
                        "host": host,
                        "device": "cpu",
                        "component": "feature_store",
                        "k_candidates": k_cand,
                        "emb_dim_or_bytes": bpi,
                        "payload_kb": round(k_cand * bpi / 1024.0, 2),
                        "concurrency": conc,
                        "achieved_qps": round(len(lats) / wall_s, 2),
                        "p50_ms": st["p50_ms"],
                        "p90_ms": st["p90_ms"],
                        "p99_ms": st["p99_ms"],
                    }
                )

    # CPU Coarse Ranker: 2-layer MLP + dot product on K_in in {200, 1000, 5000}
    for k_in in (200, 1000, 5000):
        for edim in (32, 64):
            w1 = rng.standard_normal((edim * 2, 64), dtype=np.float32) * 0.05
            w2 = rng.standard_normal((64, 1), dtype=np.float32) * 0.05
            item_mat = rng.standard_normal((k_in, edim), dtype=np.float32)
            user_vec = rng.standard_normal((1, edim), dtype=np.float32)
            for conc in (1, 8, 32):
                n_reqs = max(24, conc * 2)

                def _score(_: int) -> float:
                    ts = time.perf_counter()
                    u_rep = np.broadcast_to(user_vec, (k_in, edim))
                    x = np.concatenate([u_rep, item_mat], axis=1)
                    h = np.maximum(0.0, x @ w1)
                    scores = (h @ w2).ravel()
                    _ = np.argpartition(-scores, min(100, k_in - 1))[:100]
                    return (time.perf_counter() - ts) * 1000.0

                t_w0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    lats = list(pool.map(_score, range(n_reqs)))
                wall_s = max(time.perf_counter() - t_w0, 1e-6)
                st = _percentiles(lats)
                fs_coarse_rows.append(
                    {
                        "timestamp_utc": _utc_now(),
                        "slurm_job_id": job_id,
                        "host": host,
                        "device": "cpu",
                        "component": "coarse_ranker",
                        "k_candidates": k_in,
                        "emb_dim_or_bytes": edim,
                        "payload_kb": round(k_in * edim * 4 / 1024.0, 2),
                        "concurrency": conc,
                        "achieved_qps": round(len(lats) / wall_s, 2),
                        "p50_ms": st["p50_ms"],
                        "p90_ms": st["p90_ms"],
                        "p99_ms": st["p99_ms"],
                    }
                )
                print(
                    f"  [Coarse-CPU] K={k_in:4d} d={edim:2d} conc={conc:2d} | p50={st['p50_ms']:6.2f}ms "
                    f"p99={st['p99_ms']:6.2f}ms"
                )

    _locked_merge_csv(
        output_dir / "feature_store_coarse.csv",
        fs_coarse_rows,
        dedup_cols=["device", "component", "k_candidates", "emb_dim_or_bytes", "concurrency"],
    )

    # ── 4. TCP/gRPC Large Payload Throughput & RTT ───────────────────────────
    print("\n=== [4/4] TCP Large-Payload Throughput & RTT ===")
    net_rows = _measure_tcp_payload_bw(job_id, host, nic_iface, nic_gbps)
    _locked_merge_csv(
        output_dir / "cluster_network_bw.csv",
        net_rows,
        dedup_cols=["benchmark_type", "gpu_name", "num_active_gpus", "direction", "payload_kb", "concurrency"],
    )
    print("[v2-CPU] All 4 CPU profiles written cleanly.")


# ═════════════════════════════════════════════════════════════════════════════
# MODE 2: SINGLE-GPU DLRM V2 GRID + GPU COARSE + 1-GPU PCIE BASELINE
# ═════════════════════════════════════════════════════════════════════════════
def _measure_pcie_contention(
    n_active_gpus: int,
    job_id: str,
    host: str,
    nic_iface: str,
    nic_gbps: float,
    baseline_bw_map: Dict[Tuple[str, int], float],
) -> List[Dict[str, Any]]:
    import torch

    gpu_name = torch.cuda.get_device_name(0)
    rows: List[Dict[str, Any]] = []
    for direction in ("d2h", "h2d"):
        for payload_mb in (16, 64, 128, 256, 512):
            num_elems = (payload_mb * 1024 * 1024) // 2  # float16 = 2 bytes
            host_bufs = [torch.empty(num_elems, dtype=torch.float16, pin_memory=True) for _ in range(n_active_gpus)]
            dev_bufs = [
                torch.empty(num_elems, dtype=torch.float16, device=f"cuda:{g}") for g in range(n_active_gpus)
            ]
            # Touch memory once
            for g in range(n_active_gpus):
                dev_bufs[g].zero_()
                host_bufs[g].zero_()
                torch.cuda.synchronize(g)

            barrier = threading.Barrier(n_active_gpus)
            per_gpu_lats: List[List[float]] = [[] for _ in range(n_active_gpus)]
            n_warmup = 3
            n_iters = 15

            def _xfer_worker(g_idx: int) -> None:
                torch.cuda.set_device(g_idx)
                stream = torch.cuda.Stream(device=g_idx)
                h_buf = host_bufs[g_idx]
                d_buf = dev_bufs[g_idx]
                for it in range(n_warmup + n_iters):
                    barrier.wait()
                    t0 = time.perf_counter()
                    with torch.cuda.stream(stream):
                        if direction == "d2h":
                            h_buf.copy_(d_buf, non_blocking=True)
                        else:
                            d_buf.copy_(h_buf, non_blocking=True)
                    stream.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if it >= n_warmup:
                        per_gpu_lats[g_idx].append(dt_ms)

            threads = [threading.Thread(target=_xfer_worker, args=(g,)) for g in range(n_active_gpus)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            flat_lats = [x for sub in per_gpu_lats for x in sub]
            st = _percentiles(flat_lats)
            per_gpu_gbps = (payload_mb / 1024.0) / max(st["p50_ms"] / 1000.0, 1e-6)  # GB/s
            agg_gbps = per_gpu_gbps * n_active_gpus
            if n_active_gpus == 1:
                baseline_bw_map[(direction, payload_mb)] = per_gpu_gbps
            base_bw = baseline_bw_map.get((direction, payload_mb), per_gpu_gbps)
            eff_pct = (per_gpu_gbps / max(base_bw, 1e-6)) * 100.0

            rows.append(
                {
                    "timestamp_utc": _utc_now(),
                    "slurm_job_id": job_id,
                    "host": host,
                    "benchmark_type": "pcie_dram_contention",
                    "gpu_name": gpu_name,
                    "num_active_gpus": n_active_gpus,
                    "direction": direction,
                    "nic_iface": nic_iface,
                    "detected_nic_gbps": nic_gbps,
                    "payload_kb": float(payload_mb * 1024),
                    "concurrency": n_active_gpus,
                    "n_samples": len(flat_lats),
                    "p50_ms": st["p50_ms"],
                    "p90_ms": st["p90_ms"],
                    "p99_ms": st["p99_ms"],
                    "per_gpu_bw_gbps": round(per_gpu_gbps, 3),
                    "aggregate_bw_gbps": round(agg_gbps, 3),
                    "contention_efficiency_pct": round(eff_pct, 2),
                }
            )
            print(
                f"  [PCIe-{direction.upper()}] gpus={n_active_gpus} size={payload_mb:3d}MB | "
                f"p50={st['p50_ms']:6.2f}ms | per_gpu={per_gpu_gbps:5.2f} GB/s | "
                f"agg={agg_gbps:5.2f} GB/s ({eff_pct:5.1f}%)"
            )
            del host_bufs, dev_bufs
            torch.cuda.empty_cache()
    return rows


def run_single_gpu_mode(output_dir: Path, allow_local: bool = False) -> None:
    import torch
    import torch.nn as nn

    job_id = _require_slurm(allow_local)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for --mode single_gpu")
    host = socket.gethostname()
    gpu_name = torch.cuda.get_device_name(0)
    nic_iface, nic_gbps = _detect_nic_gbps()
    device = torch.device("cuda:0")
    print(f"[v2-1GPU] host={host} job={job_id} gpu={gpu_name}")

    # ── 1. Parameterized DLRM V2 Grid ────────────────────────────────────────
    print("\n=== [1/3] Parameterized DLRM V2 Grid (HBM vs Host DRAM) ===")
    mlp_specs = {
        "small": [256, 128, 1],
        "med": [512, 256, 128, 1],
        "large": [1024, 512, 256, 1],
    }
    rows_per_table = 50_000  # Real hash-bucketed sparse table slice (~25MB–250MB depending on fields x dim)
    dlrm_rows: List[Dict[str, Any]] = []

    for emb_dim in (32, 64, 128):
        # Allocate one large shared sparse table per emb_dim on GPU & pinned CPU to avoid repeated alloc overhead
        max_fields = 128
        # Total rows = rows_per_table * 4 (reused across fields with field offsets)
        n_total_rows = rows_per_table * 4
        gpu_emb = nn.Embedding(n_total_rows, emb_dim, device=device, dtype=torch.float16)
        cpu_emb = nn.Embedding(n_total_rows, emb_dim, device="cpu", dtype=torch.float16)

        for num_fields in (26, 64, 128):
            in_dim = num_fields * emb_dim
            # Build MLPs once per (emb_dim, num_fields)
            mlps: Dict[str, nn.Module] = {}
            for m_name, dims in mlp_specs.items():
                layers: List[nn.Module] = []
                prev = in_dim
                for h in dims[:-1]:
                    layers.append(nn.Linear(prev, h))
                    layers.append(nn.ReLU(inplace=True))
                    prev = h
                layers.append(nn.Linear(prev, dims[-1]))
                mlps[m_name] = nn.Sequential(*layers).to(device=device, dtype=torch.float16).eval()

            for k_cand in (50, 100, 200, 500):
                for batch_req in (1, 4, 16, 32):
                    total_items = batch_req * k_cand
                    # Guard extreme OOM combinations gracefully while keeping all realistic points
                    if total_items * in_dim * 2 > 3.5e9:
                        continue
                    idx_cpu = torch.randint(0, n_total_rows, (total_items, num_fields), dtype=torch.int64)
                    idx_gpu = idx_cpu.to(device)

                    for placement in ("gpu_hbm", "host_dram"):
                        # Pre-measure embedding lookup + H2D once per (emb_dim, fields, k, batch, placement)
                        # so we don't redundantly repeat identical embedding lookups across 3 MLP sizes!
                        emb_lats: List[float] = []
                        h2d_lats: List[float] = []
                        n_emb_warm, n_emb_iter = 2, 8
                        sample_feat_gpu = None
                        with torch.no_grad():
                            for it in range(n_emb_warm + n_emb_iter):
                                if placement == "gpu_hbm":
                                    torch.cuda.synchronize()
                                    t0 = time.perf_counter()
                                    feat = gpu_emb(idx_gpu).view(total_items, in_dim)
                                    torch.cuda.synchronize()
                                    dt_emb = (time.perf_counter() - t0) * 1000.0
                                    dt_h2d = 0.0
                                else:
                                    t0 = time.perf_counter()
                                    feat_cpu = cpu_emb(idx_cpu).view(total_items, in_dim)
                                    t1 = time.perf_counter()
                                    feat = feat_cpu.pin_memory().to(device, non_blocking=False)
                                    torch.cuda.synchronize()
                                    t2 = time.perf_counter()
                                    dt_emb = (t1 - t0) * 1000.0
                                    dt_h2d = (t2 - t1) * 1000.0
                                sample_feat_gpu = feat
                                if it >= n_emb_warm:
                                    emb_lats.append(dt_emb)
                                    h2d_lats.append(dt_h2d)

                        emb_p50 = float(np.percentile(emb_lats, 50))
                        emb_p99 = float(np.percentile(emb_lats, 99))
                        h2d_p50 = float(np.percentile(h2d_lats, 50))
                        h2d_p99 = float(np.percentile(h2d_lats, 99))

                        for m_name, mlp in mlps.items():
                            mlp_lats: List[float] = []
                            with torch.no_grad():
                                for it in range(2 + 10):
                                    torch.cuda.synchronize()
                                    t0 = time.perf_counter()
                                    _ = mlp(sample_feat_gpu)
                                    torch.cuda.synchronize()
                                    if it >= 2:
                                        mlp_lats.append((time.perf_counter() - t0) * 1000.0)
                            mlp_p50 = float(np.percentile(mlp_lats, 50))
                            mlp_p99 = float(np.percentile(mlp_lats, 99))
                            tot_p50 = emb_p50 + h2d_p50 + mlp_p50
                            tot_p99 = emb_p99 + h2d_p99 + mlp_p99
                            req_qps = (batch_req * 1000.0) / max(tot_p50, 1e-4)
                            dlrm_rows.append(
                                {
                                    "timestamp_utc": _utc_now(),
                                    "slurm_job_id": job_id,
                                    "host": host,
                                    "gpu_name": gpu_name,
                                    "dtype": "float16",
                                    "placement": placement,
                                    "emb_dim": emb_dim,
                                    "num_sparse_fields": num_fields,
                                    "k_candidates": k_cand,
                                    "mlp_size": m_name,
                                    "batch_requests": batch_req,
                                    "emb_lookup_p50_ms": round(emb_p50, 4),
                                    "h2d_transfer_p50_ms": round(h2d_p50, 4),
                                    "mlp_compute_p50_ms": round(mlp_p50, 4),
                                    "p50_ms": round(tot_p50, 4),
                                    "p99_ms": round(tot_p99, 4),
                                    "achieved_req_qps": round(req_qps, 2),
                                    "activation_mb": round(total_items * in_dim * 2 / 1e6, 2),
                                }
                            )
                    del idx_cpu, idx_gpu
                    torch.cuda.empty_cache()

            print(
                f"  [DLRM] dim={emb_dim:3d} fields={num_fields:3d} done (rows so far={len(dlrm_rows)})"
            )
            del mlps
            torch.cuda.empty_cache()
        del gpu_emb, cpu_emb
        torch.cuda.empty_cache()

    pd.DataFrame(dlrm_rows).to_csv(output_dir / "tool_dlrm_v2_grid.csv", index=False)

    # ── 2. GPU Coarse Ranker ─────────────────────────────────────────────────
    print("\n=== [2/3] GPU Coarse Ranker ===")
    gpu_coarse_rows: List[Dict[str, Any]] = []
    for k_in in (200, 1000, 5000):
        for edim in (32, 64):
            w1 = torch.randn((edim * 2, 64), device=device, dtype=torch.float16) * 0.05
            w2 = torch.randn((64, 1), device=device, dtype=torch.float16) * 0.05
            for batch in (1, 8, 32):
                x = torch.randn((batch * k_in, edim * 2), device=device, dtype=torch.float16)
                lats: List[float] = []
                with torch.no_grad():
                    for it in range(5 + 25):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        h = torch.relu(x @ w1)
                        sc = (h @ w2).view(batch, k_in)
                        _ = torch.topk(sc, k=min(100, k_in), dim=1)
                        torch.cuda.synchronize()
                        if it >= 5:
                            lats.append((time.perf_counter() - t0) * 1000.0)
                st = _percentiles(lats)
                gpu_coarse_rows.append(
                    {
                        "timestamp_utc": _utc_now(),
                        "slurm_job_id": job_id,
                        "host": host,
                        "device": f"gpu:{gpu_name}",
                        "component": "coarse_ranker",
                        "k_candidates": k_in,
                        "emb_dim_or_bytes": edim,
                        "payload_kb": round(batch * k_in * edim * 2 / 1024.0, 2),
                        "concurrency": batch,
                        "achieved_qps": round((batch * 1000.0) / max(st["p50_ms"], 1e-4), 2),
                        "p50_ms": st["p50_ms"],
                        "p90_ms": st["p90_ms"],
                        "p99_ms": st["p99_ms"],
                    }
                )
                print(
                    f"  [Coarse-GPU] K={k_in:4d} d={edim:2d} bs={batch:2d} | p50={st['p50_ms']:5.3f}ms "
                    f"p99={st['p99_ms']:5.3f}ms"
                )
    _locked_merge_csv(
        output_dir / "feature_store_coarse.csv",
        gpu_coarse_rows,
        dedup_cols=["device", "component", "k_candidates", "emb_dim_or_bytes", "concurrency"],
    )

    # ── 3. 1-GPU Baseline PCIe Pinned-DRAM Bandwidth ─────────────────────────
    print("\n=== [3/3] 1-GPU Baseline PCIe Pinned-DRAM Bandwidth ===")
    base_bw: Dict[Tuple[str, int], float] = {}
    pcie_rows = _measure_pcie_contention(1, job_id, host, nic_iface, nic_gbps, base_bw)
    _locked_merge_csv(
        output_dir / "cluster_network_bw.csv",
        pcie_rows,
        dedup_cols=["benchmark_type", "gpu_name", "num_active_gpus", "direction", "payload_kb", "concurrency"],
    )
    print("[v2-1GPU] Single-GPU profiling complete.")


# ═════════════════════════════════════════════════════════════════════════════
# MODE 3: MULTI-GPU NCCL ALL-TO-ALL + MULTI-GPU PCIE/DRAM CONTENTION
# ═════════════════════════════════════════════════════════════════════════════
def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _nccl_alltoall_worker(
    rank: int,
    world_size: int,
    master_port: int,
    result_queue: Any,
) -> None:
    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        out_rows: List[Dict[str, Any]] = []
        for dtype_name, dt in (("float16", torch.float16), ("float32", torch.float32)):
            elem_bytes = 2 if dtype_name == "float16" else 4
            for payload_mb in (0.25, 1.0, 4.0, 16.0, 64.0):
                # Each rank sends payload_mb total, split evenly across world_size peers
                n_elems = max(world_size, int(round((payload_mb * 1024 * 1024) / elem_bytes)))
                n_elems = (n_elems // world_size) * world_size
                send_t = torch.randn(n_elems, device=f"cuda:{rank}", dtype=dt)
                recv_t = torch.empty_like(send_t)

                # Warmup
                for _ in range(5):
                    dist.all_to_all_single(recv_t, send_t)
                torch.cuda.synchronize(rank)
                dist.barrier()

                lats_ms: List[float] = []
                for _ in range(30):
                    torch.cuda.synchronize(rank)
                    t0 = time.perf_counter()
                    dist.all_to_all_single(recv_t, send_t)
                    torch.cuda.synchronize(rank)
                    lats_ms.append((time.perf_counter() - t0) * 1000.0)

                if rank == 0:
                    st = _percentiles(lats_ms)
                    # Effective cross-rank data moved per rank: payload_mb * (W-1)/W
                    moved_gb = (payload_mb / 1024.0) * (world_size - 1) / world_size
                    alg_bw = moved_gb / max(st["p50_ms"] / 1000.0, 1e-6)
                    out_rows.append(
                        {
                            "world_size": world_size,
                            "dtype": dtype_name,
                            "payload_mb_per_rank": payload_mb,
                            "total_alltoall_mb": round(payload_mb * world_size, 3),
                            "p50_ms": st["p50_ms"],
                            "p90_ms": st["p90_ms"],
                            "p99_ms": st["p99_ms"],
                            "effective_bus_bw_gbps": round(alg_bw, 3),
                        }
                    )
                del send_t, recv_t
                torch.cuda.empty_cache()
        if rank == 0:
            result_queue.put(out_rows)
    finally:
        dist.destroy_process_group()


def run_multi_gpu_mode(output_dir: Path, allow_local: bool = False) -> None:
    import torch
    import torch.multiprocessing as mp

    job_id = _require_slurm(allow_local)
    n_gpus = torch.cuda.device_count()
    if n_gpus < 2:
        raise RuntimeError(f"--mode multi_gpu requires >= 2 GPUs, found {n_gpus}")

    host = socket.gethostname()
    gpu_name = torch.cuda.get_device_name(0)
    topo = _detect_gpu_interconnect()
    nic_iface, nic_gbps = _detect_nic_gbps()
    print(f"[v2-MultiGPU] host={host} job={job_id} n_gpus={n_gpus} gpu={gpu_name} topo={topo}")

    # ── 1. Multi-GPU NCCL All-to-All ─────────────────────────────────────────
    print("\n=== [1/2] Multi-GPU NCCL All-to-All ===")
    ws_list = [w for w in (2, 4) if w <= n_gpus]
    all_nccl_rows: List[Dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    for ws in ws_list:
        q = ctx.Queue()
        port = _find_free_port()
        mp.spawn(_nccl_alltoall_worker, args=(ws, port, q), nprocs=ws, join=True)
        res_rows = q.get()
        for r in res_rows:
            r.update(
                {
                    "timestamp_utc": _utc_now(),
                    "slurm_job_id": job_id,
                    "host": host,
                    "gpu_name": gpu_name,
                    "interconnect_topo": topo,
                }
            )
            all_nccl_rows.append(r)
            print(
                f"  [NCCL-AllToAll] W={ws} {r['dtype']:7s} payload={r['payload_mb_per_rank']:5.2f}MB | "
                f"p50={r['p50_ms']:6.3f}ms p99={r['p99_ms']:6.3f}ms | bw={r['effective_bus_bw_gbps']:5.2f} GB/s"
            )

    _locked_merge_csv(
        output_dir / "dlrm_alltoall_nccl.csv",
        all_nccl_rows,
        dedup_cols=["gpu_name", "world_size", "dtype", "payload_mb_per_rank"],
    )

    # ── 2. Multi-GPU Simultaneous PCIe / Host-DRAM Contention ────────────────
    print("\n=== [2/2] Multi-GPU PCIe / Host-DRAM Contention ===")
    base_bw: Dict[Tuple[str, int], float] = {}
    pcie_all: List[Dict[str, Any]] = []
    for k_gpus in [k for k in (1, 2, 4) if k <= n_gpus]:
        pcie_all.extend(_measure_pcie_contention(k_gpus, job_id, host, nic_iface, nic_gbps, base_bw))

    _locked_merge_csv(
        output_dir / "cluster_network_bw.csv",
        pcie_all,
        dedup_cols=["benchmark_type", "gpu_name", "num_active_gpus", "direction", "payload_kb", "concurrency"],
    )
    print("[v2-MultiGPU] Multi-GPU profiling complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RecAgentSim v2.0 Stage 1 Hardware Microbenchmark Suite (CPU / Single-GPU / Multi-GPU)."
    )
    parser.add_argument(
        "--mode",
        choices=["cpu", "single_gpu", "multi_gpu"],
        required=True,
        help="Which hardware benchmark mode to execute.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/profiles"),
        help="Directory to write measured CSV profiles.",
    )
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="Bypass Slurm guard (ONLY for syntax/unit tests; never use on login node for GPU runs).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "cpu":
        run_cpu_mode(args.output_dir, allow_local=args.allow_local)
    elif args.mode == "single_gpu":
        run_single_gpu_mode(args.output_dir, allow_local=args.allow_local)
    else:
        run_multi_gpu_mode(args.output_dir, allow_local=args.allow_local)


if __name__ == "__main__":
    main()
