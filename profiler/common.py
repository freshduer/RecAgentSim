"""Shared utilities for Phase 1 hardware profiling and Slurm guardrails."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import socket
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def ensure_slurm_or_explicit_override(allow_non_slurm: bool = False, require_gpu: bool = True) -> None:
    """Enforce the Slurm guardrail: never accidentally run heavy GPU workloads on login nodes."""
    if not require_gpu:
        return
    in_slurm = bool(os.environ.get("SLURM_JOB_ID"))
    if not in_slurm and not allow_non_slurm:
        raise RuntimeError(
            "Refusing to run GPU workload outside a Slurm job allocation (SLURM_JOB_ID not set). "
            "Submit via `sbatch slurm/*.sbatch` or pass `--allow-non-slurm` ONLY inside an approved compute allocation."
        )


def configure_scratch_caches(scratch_root: str = "/tmp/cswjyu_recagentsim_cache") -> Dict[str, str]:
    """Redirect HuggingFace/Torch/vLLM/Triton caches away from $HOME to large local scratch."""
    root = Path(os.environ.get("RECAGENTSIM_CACHE_ROOT", scratch_root))
    mapping = {
        "HF_HOME": str(root / "huggingface"),
        "HUGGINGFACE_HUB_CACHE": str(root / "huggingface" / "hub"),
        "TORCH_HOME": str(root / "torch"),
        "VLLM_CACHE_ROOT": str(root / "vllm"),
        "TRITON_CACHE_DIR": str(root / "triton"),
    }
    for key, val in mapping.items():
        os.environ.setdefault(key, val)
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    return {k: os.environ[k] for k in mapping}


def detect_gpu_info() -> Dict[str, Any]:
    """Query actual GPU metadata via PyTorch / nvidia-smi without hardcoding."""
    info: Dict[str, Any] = {
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "cpu_model": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "gpu_name": "CPU_ONLY",
        "gpu_vram_gb": 0.0,
        "compute_capability": "0.0",
        "supports_bf16": False,
        "cuda_version": "",
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cc = f"{props.major}.{props.minor}"
            info.update(
                {
                    "gpu_name": props.name,
                    "gpu_vram_gb": round(props.total_memory / (1024**3), 2),
                    "compute_capability": cc,
                    "supports_bf16": bool(props.major >= 8 and torch.cuda.is_bf16_supported()),
                    "cuda_version": str(torch.version.cuda or ""),
                }
            )
            return info
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            first = out.splitlines()[0].split(",")
            info["gpu_name"] = first[0].strip()
            info["gpu_vram_gb"] = round(float(first[1].strip()) / 1024.0, 2)
    except Exception:
        pass
    return info


def select_torch_dtype_name(gpu_info: Dict[str, Any], requested: str = "auto") -> str:
    """Choose bfloat16 on Ampere+ (cc >= 8.0) and float16 on Volta/Turing (e.g., V100S)."""
    if requested in ("float16", "bfloat16"):
        if requested == "bfloat16" and not gpu_info.get("supports_bf16", False):
            return "float16"
        return requested
    return "bfloat16" if gpu_info.get("supports_bf16", False) else "float16"


def summarize_latencies_ms(samples_ms: Sequence[float]) -> Dict[str, float]:
    """Compute real latency distribution statistics from measured millisecond samples."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize empty latency sample list.")
    p50 = float(np.percentile(arr, 50))
    p90 = float(np.percentile(arr, 90))
    return {
        "n_samples": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "p50_ms": round(p50, 4),
        "p90_ms": round(p90, 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "p90_to_p50_ratio": round(p90 / max(p50, 1e-6), 4),
    }


def write_rows_csv(
    path: str | Path,
    rows: Iterable[Dict[str, Any]],
    fieldnames: Optional[List[str]] = None,
) -> Path:
    """Write profiling measurements to CSV atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    if not row_list:
        raise ValueError(f"Refusing to write empty profile CSV to {out_path}")
    cols = fieldnames or list(row_list[0].keys())
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in row_list:
            writer.writerow(r)
    tmp_path.replace(out_path)
    return out_path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def prefetch_hf_model_with_retry(
    model_name: str,
    max_retries: int = 6,
    max_workers: int = 2,
) -> str:
    """Resiliently prefetch HuggingFace model files into HF_HOME with low concurrency & retries.

    Prevents transient campus-proxy disconnects during vLLM's internal multi-threaded download.
    """
    import time
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            print(
                f"[HF Prefetch] Ensuring {model_name} in {os.environ.get('HF_HOME')} "
                f"(attempt {attempt}/{max_retries}, max_workers={max_workers})...",
                flush=True,
            )
            local_dir = snapshot_download(
                repo_id=model_name,
                max_workers=max_workers,
                ignore_patterns=["*.msgpack", "*.h5", "original/*"],
            )
            print(f"[HF Prefetch] Ready: {model_name} -> {local_dir}", flush=True)
            return local_dir
        except Exception as exc:
            last_err = exc
            wait_s = min(30, 5 * attempt)
            print(
                f"[HF Prefetch] Attempt {attempt}/{max_retries} failed for {model_name}: {exc}; "
                f"retrying in {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to prefetch {model_name} after {max_retries} attempts: {last_err}") from last_err
