#!/usr/bin/env python3
"""Real Cross-Node & Intra-Node V100S NCCL All-to-All Validation.

Measures real PyTorch NCCL `all_to_all_single` latency across:
  - Inter-node 2x V100S over real 20 Gbps cluster NIC (gpu23 <-> gpu24)
  - Intra-node 2x V100S over PCIe Gen3 (if run with --mode intra)
Compares directly against RecAgentSim v3.2 `V2HardwareModels.predict_alltoall_ms()`.

Outputs:
  - data/validation_v3/v100s_multinode_nccl_alltoall.csv
  - data/validation_v3/v100s_multinode_nccl_report.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _percentiles(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p90_ms": round(float(np.percentile(arr, 90)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def main() -> None:
    import torch
    import torch.distributed as dist
    from rec_sim.core.v2_resources import V2HardwareModels

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["inter_node", "intra_node"], required=True)
    ap.add_argument("--master-addr", type=str, required=True)
    ap.add_argument("--master-port", type=int, default=29588)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--local-rank", type=int, default=0)
    ap.add_argument("--output-dir", type=str, default="data/validation_v3")
    args = ap.parse_args()

    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend="nccl", rank=args.rank, world_size=args.world_size)

    gpu_name = torch.cuda.get_device_name(args.local_rank)
    host = socket.gethostname()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    v2 = V2HardwareModels(profile_dir=str(REPO_ROOT / "data" / "profiles")) if args.rank == 0 else None

    try:
        for dtype_name, dt in (("float16", torch.float16), ("float32", torch.float32)):
            elem_bytes = 2 if dtype_name == "float16" else 4
            for payload_mb in (0.25, 1.0, 4.0, 16.0, 64.0):
                n_elems = max(args.world_size, int(round((payload_mb * 1024 * 1024) / elem_bytes)))
                n_elems = (n_elems // args.world_size) * args.world_size
                send_t = torch.randn(n_elems, device=f"cuda:{args.local_rank}", dtype=dt)
                recv_t = torch.empty_like(send_t)

                for _ in range(5):
                    dist.all_to_all_single(recv_t, send_t)
                torch.cuda.synchronize(args.local_rank)
                dist.barrier()

                lats: List[float] = []
                for _ in range(30):
                    torch.cuda.synchronize(args.local_rank)
                    t0 = time.perf_counter()
                    dist.all_to_all_single(recv_t, send_t)
                    torch.cuda.synchronize(args.local_rank)
                    lats.append((time.perf_counter() - t0) * 1000.0)

                if args.rank == 0 and v2 is not None:
                    st = _percentiles(lats)
                    moved_gb = (payload_mb / 1024.0) * (args.world_size - 1) / args.world_size
                    alg_bw = moved_gb / max(st["p50_ms"] / 1000.0, 1e-6)
                    sim_ms = v2.predict_alltoall_ms(
                        mp_shards=args.world_size,
                        payload_mb_per_rank=payload_mb,
                        intra_node_interconnect="pcie_gen3",
                        gpus_per_node=1 if args.mode == "inter_node" else args.world_size,
                        nic_gbps=20.0,
                    )
                    rel_err = abs(sim_ms - st["p50_ms"]) / max(st["p50_ms"], 1e-4) * 100.0
                    row = {
                        "mode": args.mode,
                        "world_size": args.world_size,
                        "gpu_name": gpu_name,
                        "host": host,
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
                        "dtype": dtype_name,
                        "payload_mb_per_rank": payload_mb,
                        "real_p50_ms": st["p50_ms"],
                        "real_p99_ms": st["p99_ms"],
                        "effective_bus_bw_gbps": round(alg_bw, 3),
                        "sim_pred_ms": sim_ms,
                        "rel_err_pct": round(rel_err, 2),
                    }
                    rows.append(row)
                    print(
                        f"  [{args.mode:10s}] W={args.world_size} {dtype_name:7s} {payload_mb:5.2f}MB | "
                        f"Real p50={st['p50_ms']:7.3f}ms (bw={alg_bw:5.2f} GB/s) | Sim={sim_ms:7.3f}ms (err={rel_err:5.1f}%)",
                        flush=True,
                    )
                del send_t, recv_t
                torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()

    if args.rank == 0:
        csv_path = out_dir / "v100s_multinode_nccl_alltoall.csv"
        new_df = pd.DataFrame(rows)
        if csv_path.exists():
            old_df = pd.read_csv(csv_path)
            df = pd.concat([old_df, new_df], ignore_index=True)
            df = df.drop_duplicates(subset=["mode", "world_size", "dtype", "payload_mb_per_rank"], keep="last")
        else:
            df = new_df
        df.to_csv(csv_path, index=False)
        rep = {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "rows": df.to_dict(orient="records"),
        }
        (out_dir / "v100s_multinode_nccl_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[OK] Saved {len(df)} rows -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
