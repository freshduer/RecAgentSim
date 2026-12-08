#!/usr/bin/env python3
"""Phase 1 Micro-benchmark: Small-LLM (1.5B-8B, TP=1) Prefill/Decode & Waiting-Session KV Lifecycle.

Measures on real GPU hardware (zero synthetic/mocked numbers):
  1. Prefill latency grid (prompt_len x batch_size) with TP=1 + Chunked Prefill.
  2. Decode latency grid (context_len x batch_size x decode_tokens).
  3. High-concurrency waiting-session KV pressure:
     - Actual HBM KV cache footprint (MB/session, KB/token).
     - KV eviction + full Prefill recompute latency.
     - Async Host-DRAM KV offload (D2H pinned memory) and reload (H2D) latency & bandwidth.
     - vLLM Prefix-Caching hit vs cold recompute latency (when vLLM backend is active).

Outputs:
  - data/profiles/llm_prefill_decode_<model_slug>.csv
  - data/profiles/llm_kv_lifecycle_<model_slug>.csv
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Ensure repo root is importable when launched directly via `python profiler/llm_microbench.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from profiler.common import (
    configure_scratch_caches,
    detect_gpu_info,
    ensure_slurm_or_explicit_override,
    select_torch_dtype_name,
    summarize_latencies_ms,
    utc_now_iso,
    write_rows_csv,
)


def slugify_model(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_").lower()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def build_synthetic_token_ids(vocab_size: int, batch_size: int, seq_len: int, seed: int) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    low = min(100, max(1, vocab_size // 10))
    high = max(low + 10, vocab_size - 100)
    arr = rng.integers(low=low, high=high, size=(batch_size, seq_len), dtype=np.int64)
    return arr.tolist()


def measure_kv_bytes(past_key_values: Any) -> int:
    """Measure exact GPU tensor bytes occupied by a transformers KV cache object."""
    total = 0
    if past_key_values is None:
        return 0
    # Transformers v4/v5 DynamicCache exposes key_cache/value_cache or layers
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            if torch.is_tensor(k):
                total += k.numel() * k.element_size()
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
        return total
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            for attr in ("keys", "values", "key_cache", "value_cache"):
                t = getattr(layer, attr, None)
                if torch.is_tensor(t):
                    total += t.numel() * t.element_size()
        if total > 0:
            return total
    # Tuple-of-tuples fallback
    if isinstance(past_key_values, (tuple, list)):
        for item in past_key_values:
            total += measure_kv_bytes(item)
    elif torch.is_tensor(past_key_values):
        total += past_key_values.numel() * past_key_values.element_size()
    return total


def extract_kv_tensors(past_key_values: Any) -> List[torch.Tensor]:
    """Flatten KV cache into a list of GPU tensors for real D2H/H2D offload timing."""
    tensors: List[torch.Tensor] = []
    if past_key_values is None:
        return tensors
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            if torch.is_tensor(k):
                tensors.append(k)
            if torch.is_tensor(v):
                tensors.append(v)
        return tensors
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if torch.is_tensor(t):
                    tensors.append(t)
        if tensors:
            return tensors
    if isinstance(past_key_values, (tuple, list)):
        for item in past_key_values:
            tensors.extend(extract_kv_tensors(item))
    elif torch.is_tensor(past_key_values):
        tensors.append(past_key_values)
    return tensors


def profile_prefill_decode_vllm(
    model_name: str,
    dtype_name: str,
    gpu_info: Dict[str, Any],
    chunked_prefill_size: int,
    prefill_lengths: List[int],
    prefill_batches: List[int],
    decode_contexts: List[int],
    decode_batches: List[int],
    decode_tokens: int,
    warmup_iters: int,
    measure_iters: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run real vLLM (TP=1 + Chunked Prefill) Prefill/Decode and Prefix-Cache KV pressure profiling."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    print(
        f"[vLLM] Initializing model={model_name}, tp=1, dtype={dtype_name}, "
        f"chunked_prefill={chunked_prefill_size}, max_model_len={max_model_len}",
        flush=True,
    )
    llm = LLM(
        model=model_name,
        tensor_parallel_size=1,
        dtype=dtype_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_chunked_prefill=True,
        max_num_batched_tokens=max(chunked_prefill_size, 512),
        enable_prefix_caching=False,
        enforce_eager=False,
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()
    vocab_size = int(getattr(tokenizer, "vocab_size", 32000) or 32000)

    rows: List[Dict[str, Any]] = []
    ts = utc_now_iso()

    # 1) Prefill latency grid (max_tokens=1 -> TTFT / prefill + 1st token)
    prefill_params = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    for plen in prefill_lengths:
        if plen + 4 > max_model_len:
            continue
        for bs in prefill_batches:
            try:
                token_batches = build_synthetic_token_ids(vocab_size, bs, plen, seed + plen * 31 + bs)
                prompts = [TokensPrompt(prompt_token_ids=ids) for ids in token_batches]

                for _ in range(warmup_iters):
                    llm.generate(prompts, prefill_params, use_tqdm=False)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                samples_ms: List[float] = []
                for it in range(measure_iters):
                    # Vary first token slightly to avoid any accidental internal caching
                    iter_prompts = [
                        TokensPrompt(prompt_token_ids=[(ids[0] + it + 1) % (vocab_size - 100) + 50] + ids[1:])
                        for ids in token_batches
                    ]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    llm.generate(iter_prompts, prefill_params, use_tqdm=False)
                    torch.cuda.synchronize()
                    samples_ms.append((time.perf_counter() - t0) * 1000.0)

                stats = summarize_latencies_ms(samples_ms)
                total_toks = bs * plen
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
                rows.append(
                    {
                        "timestamp_utc": ts,
                        "slurm_job_id": gpu_info["slurm_job_id"],
                        "host": gpu_info["host"],
                        "gpu_name": gpu_info["gpu_name"],
                        "gpu_vram_gb": gpu_info["gpu_vram_gb"],
                        "dtype": dtype_name,
                        "engine": "vllm",
                        "model_name": model_name,
                        "tp_size": 1,
                        "chunked_prefill_size": chunked_prefill_size,
                        "phase": "prefill",
                        "batch_size": bs,
                        "prompt_len": plen,
                        "decode_len": 1,
                        "n_samples": stats["n_samples"],
                        "mean_ms": stats["mean_ms"],
                        "p50_ms": stats["p50_ms"],
                        "p90_ms": stats["p90_ms"],
                        "p99_ms": stats["p99_ms"],
                        "per_token_p50_ms": round(stats["p50_ms"] / max(total_toks, 1), 6),
                        "tokens_per_sec": round(total_toks / max(stats["p50_ms"] / 1000.0, 1e-6), 2),
                        "peak_vram_mb": peak_mb,
                    }
                )
                print(
                    f"  [vLLM prefill] plen={plen:4d} bs={bs:2d} -> p50={stats['p50_ms']:7.2f}ms "
                    f"p99={stats['p99_ms']:7.2f}ms ({rows[-1]['tokens_per_sec']:.0f} tok/s)",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError:
                print(f"  [vLLM prefill] OOM at plen={plen} bs={bs}, skipping.", flush=True)
                torch.cuda.empty_cache()
                break

    # 2) Decode latency grid: isolate decode duration by subtracting 1-token prefill latency
    decode_params = SamplingParams(temperature=0.0, max_tokens=decode_tokens, ignore_eos=True)
    for clen in decode_contexts:
        if clen + decode_tokens + 4 > max_model_len:
            continue
        for bs in decode_batches:
            try:
                token_batches = build_synthetic_token_ids(vocab_size, bs, clen, seed + clen * 17 + bs)
                prompts = [TokensPrompt(prompt_token_ids=ids) for ids in token_batches]

                for _ in range(warmup_iters):
                    llm.generate(prompts, decode_params, use_tqdm=False)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                prefill1_ms_list: List[float] = []
                full_ms_list: List[float] = []
                for it in range(measure_iters):
                    iter_prompts = [
                        TokensPrompt(prompt_token_ids=[(ids[0] + it + 7) % (vocab_size - 100) + 50] + ids[1:])
                        for ids in token_batches
                    ]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    llm.generate(iter_prompts, prefill_params, use_tqdm=False)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    llm.generate(iter_prompts, decode_params, use_tqdm=False)
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    prefill1_ms_list.append((t1 - t0) * 1000.0)
                    full_ms_list.append((t2 - t1) * 1000.0)

                # Decode portion for (decode_tokens - 1) steps
                decode_only_ms = [max(f - p, 0.01) for f, p in zip(full_ms_list, prefill1_ms_list)]
                stats = summarize_latencies_ms(decode_only_ms)
                steps = max(decode_tokens - 1, 1)
                tpot_p50_ms = stats["p50_ms"] / steps
                toks_per_sec = (bs * steps) / max(stats["p50_ms"] / 1000.0, 1e-6)
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
                rows.append(
                    {
                        "timestamp_utc": ts,
                        "slurm_job_id": gpu_info["slurm_job_id"],
                        "host": gpu_info["host"],
                        "gpu_name": gpu_info["gpu_name"],
                        "gpu_vram_gb": gpu_info["gpu_vram_gb"],
                        "dtype": dtype_name,
                        "engine": "vllm",
                        "model_name": model_name,
                        "tp_size": 1,
                        "chunked_prefill_size": chunked_prefill_size,
                        "phase": "decode",
                        "batch_size": bs,
                        "prompt_len": clen,
                        "decode_len": decode_tokens,
                        "n_samples": stats["n_samples"],
                        "mean_ms": stats["mean_ms"],
                        "p50_ms": stats["p50_ms"],
                        "p90_ms": stats["p90_ms"],
                        "p99_ms": stats["p99_ms"],
                        "per_token_p50_ms": round(tpot_p50_ms, 4),
                        "tokens_per_sec": round(toks_per_sec, 2),
                        "peak_vram_mb": peak_mb,
                    }
                )
                print(
                    f"  [vLLM decode]  clen={clen:4d} bs={bs:2d} -> dec_p50={stats['p50_ms']:7.2f}ms "
                    f"TPOT={tpot_p50_ms:5.2f}ms ({toks_per_sec:.0f} tok/s)",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError:
                print(f"  [vLLM decode] OOM at clen={clen} bs={bs}, skipping.", flush=True)
                torch.cuda.empty_cache()
                break

    # Cleanly tear down vLLM before HF CUDA KV-lifecycle micro-measurements
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # 3) Measure vLLM Automatic Prefix Caching hit vs miss under waiting-session eviction pressure
    kv_vllm_rows: List[Dict[str, Any]] = []
    try:
        llm_apc = LLM(
            model=model_name,
            tensor_parallel_size=1,
            dtype=dtype_name,
            max_model_len=max_model_len,
            gpu_memory_utilization=min(gpu_memory_utilization, 0.75),
            enable_chunked_prefill=True,
            max_num_batched_tokens=max(chunked_prefill_size, 512),
            enable_prefix_caching=True,
            enforce_eager=False,
            trust_remote_code=True,
        )
        sp_resume = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        for ctx_len in [512, 1024, 2048]:
            if ctx_len + 128 > max_model_len:
                continue
            prefix_ids = build_synthetic_token_ids(vocab_size, 1, ctx_len, seed + 900 + ctx_len)[0]
            suffix_ids = build_synthetic_token_ids(vocab_size, 1, 64, seed + 950 + ctx_len)[0]
            full_prompt = TokensPrompt(prompt_token_ids=prefix_ids + suffix_ids)

            # Cold prefill (simulates evicted KV -> full recompute)
            cold_ms: List[float] = []
            warm_ms: List[float] = []
            for it in range(max(3, measure_iters)):
                # Unique prefix for cold miss
                cold_prefix = [(prefix_ids[0] + it * 13 + 3) % (vocab_size - 100) + 50] + prefix_ids[1:]
                p_cold = TokensPrompt(prompt_token_ids=cold_prefix)
                p_resume = TokensPrompt(prompt_token_ids=cold_prefix + suffix_ids)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                llm_apc.generate([p_cold], sp_resume, use_tqdm=False)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                # Immediate resume hits prefix cache (only computes 64 new tool-return tokens)
                llm_apc.generate([p_resume], sp_resume, use_tqdm=False)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                cold_ms.append((t1 - t0) * 1000.0)
                warm_ms.append((t2 - t1) * 1000.0)

            cold_s = summarize_latencies_ms(cold_ms)
            warm_s = summarize_latencies_ms(warm_ms)
            kv_vllm_rows.append(
                {
                    "timestamp_utc": ts,
                    "slurm_job_id": gpu_info["slurm_job_id"],
                    "host": gpu_info["host"],
                    "gpu_name": gpu_info["gpu_name"],
                    "gpu_vram_gb": gpu_info["gpu_vram_gb"],
                    "dtype": dtype_name,
                    "engine": "vllm_apc",
                    "model_name": model_name,
                    "context_len": ctx_len,
                    "num_waiting_sessions": 1,
                    "kv_mb_per_session": 0.0,
                    "kv_kb_per_token": 0.0,
                    "total_kv_mb": 0.0,
                    "recompute_p50_ms": cold_s["p50_ms"],
                    "recompute_p90_ms": cold_s["p90_ms"],
                    "recompute_p99_ms": cold_s["p99_ms"],
                    "prefix_hit_resume_p50_ms": warm_s["p50_ms"],
                    "offload_d2h_p50_ms": 0.0,
                    "offload_d2h_p99_ms": 0.0,
                    "reload_h2d_p50_ms": 0.0,
                    "reload_h2d_p99_ms": 0.0,
                    "d2h_gbps": 0.0,
                    "h2d_gbps": 0.0,
                }
            )
            print(
                f"  [vLLM APC] ctx={ctx_len:4d} cold_recompute_p50={cold_s['p50_ms']:.2f}ms "
                f"prefix_hit_resume_p50={warm_s['p50_ms']:.2f}ms",
                flush=True,
            )
        del llm_apc
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[WARN] vLLM APC comparison skipped due to error: {exc}", flush=True)

    return rows, kv_vllm_rows


def profile_hf_cuda_prefill_decode_and_kv(
    model_name: str,
    dtype_name: str,
    gpu_info: Dict[str, Any],
    chunked_prefill_size: int,
    prefill_lengths: List[int],
    prefill_batches: List[int],
    decode_contexts: List[int],
    decode_batches: List[int],
    decode_tokens: int,
    kv_contexts: List[int],
    waiting_session_counts: List[int],
    warmup_iters: int,
    measure_iters: int,
    run_prefill_decode: bool,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run exact CUDA-event PyTorch/HF profiling for KV eviction/recompute + DRAM offload/reload
    (and optionally Prefill/Decode grid when vLLM is unavailable or --backend hf_cuda)."""
    from transformers import AutoModelForCausalLM

    torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    print(
        f"[HF-CUDA] Loading {model_name} in {dtype_name} on cuda:0 for exact KV/operator profiling...",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    vocab_size = int(getattr(model.config, "vocab_size", 32000))
    ts = utc_now_iso()

    pd_rows: List[Dict[str, Any]] = []
    if run_prefill_decode:
        # Real Prefill grid
        for plen in prefill_lengths:
            for bs in prefill_batches:
                try:
                    ids = torch.tensor(
                        build_synthetic_token_ids(vocab_size, bs, plen, seed + plen + bs),
                        dtype=torch.long,
                        device="cuda:0",
                    )
                    with torch.inference_mode():
                        for _ in range(warmup_iters):
                            out = model(input_ids=ids, use_cache=True)
                            del out
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()

                        samples_ms: List[float] = []
                        for _ in range(measure_iters):
                            ev_s = torch.cuda.Event(enable_timing=True)
                            ev_e = torch.cuda.Event(enable_timing=True)
                            ev_s.record()
                            out = model(input_ids=ids, use_cache=True)
                            ev_e.record()
                            torch.cuda.synchronize()
                            samples_ms.append(float(ev_s.elapsed_time(ev_e)))
                            del out

                    stats = summarize_latencies_ms(samples_ms)
                    total_toks = bs * plen
                    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
                    pd_rows.append(
                        {
                            "timestamp_utc": ts,
                            "slurm_job_id": gpu_info["slurm_job_id"],
                            "host": gpu_info["host"],
                            "gpu_name": gpu_info["gpu_name"],
                            "gpu_vram_gb": gpu_info["gpu_vram_gb"],
                            "dtype": dtype_name,
                            "engine": "hf_cuda",
                            "model_name": model_name,
                            "tp_size": 1,
                            "chunked_prefill_size": chunked_prefill_size,
                            "phase": "prefill",
                            "batch_size": bs,
                            "prompt_len": plen,
                            "decode_len": 1,
                            "n_samples": stats["n_samples"],
                            "mean_ms": stats["mean_ms"],
                            "p50_ms": stats["p50_ms"],
                            "p90_ms": stats["p90_ms"],
                            "p99_ms": stats["p99_ms"],
                            "per_token_p50_ms": round(stats["p50_ms"] / max(total_toks, 1), 6),
                            "tokens_per_sec": round(total_toks / max(stats["p50_ms"] / 1000.0, 1e-6), 2),
                            "peak_vram_mb": peak_mb,
                        }
                    )
                    del ids
                    torch.cuda.empty_cache()
                    print(
                        f"  [HF prefill] plen={plen:4d} bs={bs:2d} -> p50={stats['p50_ms']:7.2f}ms",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError:
                    print(f"  [HF prefill] OOM at plen={plen} bs={bs}, skipping.", flush=True)
                    torch.cuda.empty_cache()
                    break

        # Real Decode grid (cached incremental decoding steps)
        for clen in decode_contexts:
            for bs in decode_batches:
                try:
                    ids = torch.tensor(
                        build_synthetic_token_ids(vocab_size, bs, clen, seed + clen * 7 + bs),
                        dtype=torch.long,
                        device="cuda:0",
                    )
                    next_tok = torch.ones((bs, 1), dtype=torch.long, device="cuda:0") * 42
                    with torch.inference_mode():
                        base_out = model(input_ids=ids, use_cache=True)
                        pkv = base_out.past_key_values
                        del base_out
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()

                        step_ms: List[float] = []
                        cur_pkv = pkv
                        for step in range(warmup_iters + decode_tokens):
                            ev_s = torch.cuda.Event(enable_timing=True)
                            ev_e = torch.cuda.Event(enable_timing=True)
                            ev_s.record()
                            out = model(input_ids=next_tok, past_key_values=cur_pkv, use_cache=True)
                            ev_e.record()
                            torch.cuda.synchronize()
                            cur_pkv = out.past_key_values
                            del out
                            if step >= warmup_iters:
                                step_ms.append(float(ev_s.elapsed_time(ev_e)))

                    stats = summarize_latencies_ms(step_ms)
                    total_dec_p50 = stats["p50_ms"] * decode_tokens
                    toks_per_sec = bs / max(stats["p50_ms"] / 1000.0, 1e-6)
                    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
                    pd_rows.append(
                        {
                            "timestamp_utc": ts,
                            "slurm_job_id": gpu_info["slurm_job_id"],
                            "host": gpu_info["host"],
                            "gpu_name": gpu_info["gpu_name"],
                            "gpu_vram_gb": gpu_info["gpu_vram_gb"],
                            "dtype": dtype_name,
                            "engine": "hf_cuda",
                            "model_name": model_name,
                            "tp_size": 1,
                            "chunked_prefill_size": chunked_prefill_size,
                            "phase": "decode",
                            "batch_size": bs,
                            "prompt_len": clen,
                            "decode_len": decode_tokens,
                            "n_samples": stats["n_samples"],
                            "mean_ms": round(stats["mean_ms"] * decode_tokens, 4),
                            "p50_ms": round(total_dec_p50, 4),
                            "p90_ms": round(stats["p90_ms"] * decode_tokens, 4),
                            "p99_ms": round(stats["p99_ms"] * decode_tokens, 4),
                            "per_token_p50_ms": stats["p50_ms"],
                            "tokens_per_sec": round(toks_per_sec, 2),
                            "peak_vram_mb": peak_mb,
                        }
                    )
                    del ids, next_tok, cur_pkv, pkv
                    torch.cuda.empty_cache()
                    print(
                        f"  [HF decode]  clen={clen:4d} bs={bs:2d} -> TPOT={stats['p50_ms']:5.2f}ms "
                        f"({toks_per_sec:.0f} tok/s)",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError:
                    print(f"  [HF decode] OOM at clen={clen} bs={bs}, skipping.", flush=True)
                    torch.cuda.empty_cache()
                    break

    # Real Waiting-Session KV Footprint, Eviction+Recompute, and Pinned Host-DRAM Offload/Reload
    kv_rows: List[Dict[str, Any]] = []
    for ctx_len in kv_contexts:
        # 1) Measure single-session KV size, recompute latency, and pinned D2H/H2D latency
        single_ids = torch.tensor(
            build_synthetic_token_ids(vocab_size, 1, ctx_len, seed + 500 + ctx_len),
            dtype=torch.long,
            device="cuda:0",
        )
        with torch.inference_mode():
            # Warmup
            out = model(input_ids=single_ids, use_cache=True)
            kv_bytes_single = measure_kv_bytes(out.past_key_values)
            kv_tensors_gpu = [t.contiguous() for t in extract_kv_tensors(out.past_key_values)]
            del out
            torch.cuda.synchronize()

            kv_mb_single = kv_bytes_single / (1024**2)
            kv_kb_per_tok = (kv_bytes_single / 1024.0) / max(ctx_len, 1)

            # Recompute latency (evict KV -> full prefill recompute)
            recomp_ms: List[float] = []
            for _ in range(measure_iters):
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                out = model(input_ids=single_ids, use_cache=True)
                ev_e.record()
                torch.cuda.synchronize()
                recomp_ms.append(float(ev_s.elapsed_time(ev_e)))
                del out

            # Pinned Host-DRAM Offload (D2H) and Reload (H2D) across waiting session counts
            for n_sess in waiting_session_counts:
                total_kv_bytes = kv_bytes_single * n_sess
                total_kv_mb = total_kv_bytes / (1024**2)
                free_vram_bytes, _ = torch.cuda.mem_get_info()
                # Check if holding n_sess KV caches simultaneously fits in remaining HBM (with 1.5GB headroom)
                if total_kv_bytes > max(0, free_vram_bytes - int(1.5 * 1024**3)):
                    print(
                        f"  [KV lifecycle] ctx={ctx_len} n_sess={n_sess} requires {total_kv_mb:.0f}MB > "
                        f"free HBM {free_vram_bytes/(1024**2):.0f}MB -> HBM eviction cliff reached!",
                        flush=True,
                    )
                    break

                try:
                    # Allocate real stacked KV buffer representing n_sess paused sessions
                    # Pack all layers into contiguous GPU & pinned CPU buffers to reflect real paged KV block transfer
                    n_elems_single = sum(t.numel() for t in kv_tensors_gpu)
                    gpu_pool = torch.empty(
                        (n_sess, n_elems_single), dtype=torch_dtype, device="cuda:0"
                    )
                    cpu_pinned = torch.empty(
                        (n_sess, n_elems_single), dtype=torch_dtype, device="cpu", pin_memory=True
                    )
                    # Warmup transfers
                    cpu_pinned.copy_(gpu_pool, non_blocking=True)
                    gpu_pool.copy_(cpu_pinned, non_blocking=True)
                    torch.cuda.synchronize()

                    d2h_ms: List[float] = []
                    h2d_ms: List[float] = []
                    for _ in range(measure_iters):
                        s1 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        s1.record()
                        cpu_pinned.copy_(gpu_pool, non_blocking=True)
                        e1.record()
                        torch.cuda.synchronize()
                        d2h_ms.append(float(s1.elapsed_time(e1)))

                        s2 = torch.cuda.Event(enable_timing=True)
                        e2 = torch.cuda.Event(enable_timing=True)
                        s2.record()
                        gpu_pool.copy_(cpu_pinned, non_blocking=True)
                        e2.record()
                        torch.cuda.synchronize()
                        h2d_ms.append(float(s2.elapsed_time(e2)))

                    rec_s = summarize_latencies_ms(recomp_ms)
                    d2h_s = summarize_latencies_ms(d2h_ms)
                    h2d_s = summarize_latencies_ms(h2d_ms)
                    gb_moved = total_kv_bytes / (1024**3)
                    d2h_gbps = gb_moved / max(d2h_s["p50_ms"] / 1000.0, 1e-6)
                    h2d_gbps = gb_moved / max(h2d_s["p50_ms"] / 1000.0, 1e-6)

                    kv_rows.append(
                        {
                            "timestamp_utc": ts,
                            "slurm_job_id": gpu_info["slurm_job_id"],
                            "host": gpu_info["host"],
                            "gpu_name": gpu_info["gpu_name"],
                            "gpu_vram_gb": gpu_info["gpu_vram_gb"],
                            "dtype": dtype_name,
                            "engine": "hf_cuda_kv",
                            "model_name": model_name,
                            "context_len": ctx_len,
                            "num_waiting_sessions": n_sess,
                            "kv_mb_per_session": round(kv_mb_single, 3),
                            "kv_kb_per_token": round(kv_kb_per_tok, 3),
                            "total_kv_mb": round(total_kv_mb, 2),
                            "recompute_p50_ms": rec_s["p50_ms"],
                            "recompute_p90_ms": rec_s["p90_ms"],
                            "recompute_p99_ms": rec_s["p99_ms"],
                            "prefix_hit_resume_p50_ms": 0.0,
                            "offload_d2h_p50_ms": d2h_s["p50_ms"],
                            "offload_d2h_p99_ms": d2h_s["p99_ms"],
                            "reload_h2d_p50_ms": h2d_s["p50_ms"],
                            "reload_h2d_p99_ms": h2d_s["p99_ms"],
                            "d2h_gbps": round(d2h_gbps, 3),
                            "h2d_gbps": round(h2d_gbps, 3),
                        }
                    )
                    print(
                        f"  [KV lifecycle] ctx={ctx_len:4d} n_sess={n_sess:3d} kv={total_kv_mb:7.1f}MB "
                        f"recomp_1sess={rec_s['p50_ms']:6.2f}ms D2H={d2h_s['p50_ms']:6.2f}ms ({d2h_gbps:.1f} GB/s) "
                        f"H2D={h2d_s['p50_ms']:6.2f}ms ({h2d_gbps:.1f} GB/s)",
                        flush=True,
                    )
                    del gpu_pool, cpu_pinned
                    torch.cuda.empty_cache()
                except torch.cuda.OutOfMemoryError:
                    print(f"  [KV lifecycle] OOM at ctx={ctx_len} n_sess={n_sess}.", flush=True)
                    torch.cuda.empty_cache()
                    break

        del single_ids, kv_tensors_gpu
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return pd_rows, kv_rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile Small-LLM (TP=1) Prefill/Decode & KV Lifecycle on GPU.")
    p.add_argument("--models", type=str, default="Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--backend", type=str, choices=["auto", "vllm", "hf_cuda"], default="auto")
    p.add_argument("--dtype", type=str, choices=["auto", "float16", "bfloat16"], default="auto")
    p.add_argument("--chunked-prefill-size", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--prefill-lengths", type=str, default="128,256,512,1024,2048,4096")
    p.add_argument("--prefill-batches", type=str, default="1,2,4,8,16")
    p.add_argument("--decode-contexts", type=str, default="128,512,1024,2048")
    p.add_argument("--decode-batches", type=str, default="1,4,8,16,32")
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--kv-contexts", type=str, default="512,1024,2048,4096")
    p.add_argument("--waiting-sessions", type=str, default="1,8,16,32,64,128")
    p.add_argument("--warmup-iters", type=int, default=2)
    p.add_argument("--measure-iters", type=int, default=5)
    p.add_argument("--output-dir", type=str, default="data/profiles")
    p.add_argument("--cache-root", type=str, default="/tmp/cswjyu_recagentsim_cache")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-non-slurm", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_slurm_or_explicit_override(allow_non_slurm=args.allow_non_slurm, require_gpu=True)
    caches = configure_scratch_caches(args.cache_root)
    gpu_info = detect_gpu_info()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for llm_microbench.py; refusing to run on CPU.")

    dtype_name = select_torch_dtype_name(gpu_info, args.dtype)
    print(f"[INFO] GPU: {gpu_info}", flush=True)
    print(f"[INFO] Scratch caches: {caches}", flush=True)
    print(f"[INFO] Selected dtype: {dtype_name}, backend: {args.backend}", flush=True)

    prefill_lengths = parse_int_list(args.prefill_lengths)
    prefill_batches = parse_int_list(args.prefill_batches)
    decode_contexts = parse_int_list(args.decode_contexts)
    decode_batches = parse_int_list(args.decode_batches)
    kv_contexts = parse_int_list(args.kv_contexts)
    waiting_sessions = parse_int_list(args.waiting_sessions)

    out_dir = Path(args.output_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    for model_name in models:
        slug = slugify_model(model_name)
        print(f"\n==================== Profiling Small-LLM: {model_name} ====================", flush=True)
        pd_rows: List[Dict[str, Any]] = []
        kv_rows: List[Dict[str, Any]] = []
        vllm_ok = False

        if args.backend in ("auto", "vllm"):
            try:
                vllm_pd, vllm_kv = profile_prefill_decode_vllm(
                    model_name=model_name,
                    dtype_name=dtype_name,
                    gpu_info=gpu_info,
                    chunked_prefill_size=args.chunked_prefill_size,
                    prefill_lengths=prefill_lengths,
                    prefill_batches=prefill_batches,
                    decode_contexts=decode_contexts,
                    decode_batches=decode_batches,
                    decode_tokens=args.decode_tokens,
                    warmup_iters=args.warmup_iters,
                    measure_iters=args.measure_iters,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    max_model_len=args.max_model_len,
                    seed=args.seed,
                )
                pd_rows.extend(vllm_pd)
                kv_rows.extend(vllm_kv)
                vllm_ok = len(vllm_pd) > 0
            except Exception as exc:
                print(f"[WARN] vLLM backend failed for {model_name}: {exc}", flush=True)
                traceback.print_exc()
                if args.backend == "vllm":
                    raise
                print("[INFO] Falling back to real HF-CUDA backend (zero mocks).", flush=True)

        hf_pd, hf_kv = profile_hf_cuda_prefill_decode_and_kv(
            model_name=model_name,
            dtype_name=dtype_name,
            gpu_info=gpu_info,
            chunked_prefill_size=args.chunked_prefill_size,
            prefill_lengths=prefill_lengths,
            prefill_batches=prefill_batches,
            decode_contexts=decode_contexts,
            decode_batches=decode_batches,
            decode_tokens=args.decode_tokens,
            kv_contexts=kv_contexts,
            waiting_session_counts=waiting_sessions,
            warmup_iters=args.warmup_iters,
            measure_iters=args.measure_iters,
            run_prefill_decode=(not vllm_ok),
            seed=args.seed,
        )
        pd_rows.extend(hf_pd)
        kv_rows.extend(hf_kv)

        pd_path = write_rows_csv(out_dir / f"llm_prefill_decode_{slug}.csv", pd_rows)
        kv_path = write_rows_csv(out_dir / f"llm_kv_lifecycle_{slug}.csv", kv_rows)
        print(f"[DONE] Wrote {len(pd_rows)} rows -> {pd_path}", flush=True)
        print(f"[DONE] Wrote {len(kv_rows)} rows -> {kv_path}", flush=True)


if __name__ == "__main__":
    main()
