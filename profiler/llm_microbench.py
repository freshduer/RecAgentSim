#!/usr/bin/env python3
"""Phase 1 Micro-benchmark: Small-LLM (1.5B-8B, TP=1) Prefill/Decode & Waiting-Session KV Lifecycle.

STRICT ENGINE RULE:
  Must execute on real vLLM (PagedAttention + Chunked Prefill, TP=1).
  NEVER silently falls back to `hf_cuda` — raises and exits non-zero if vLLM fails.

Measures on real GPU hardware (zero synthetic/mocked numbers):
  1. vLLM Prefill latency grid (prompt_len x batch_size) with TP=1 + Chunked Prefill.
  2. vLLM Decode latency grid (context_len x batch_size x decode_tokens).
  3. High-concurrency waiting-session KV lifecycle:
     - vLLM Automatic Prefix Caching (APC) cold KV-evicted Prefill recompute vs
       warm Prefix-Cache hit resume latency across context lengths [512..4096].
     - Exact per-session KV cache HBM footprint derived from model architecture config.
     - Real CUDA-Event pinned Host-DRAM PCIe Offload (D2H) and Reload (H2D) latency
       and bandwidth across waiting-session counts [1, 8, 16, 32, 64, 128].

Outputs:
  - data/profiles/llm_prefill_decode_<model_slug>.csv
  - data/profiles/llm_kv_lifecycle_<model_slug>.csv
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from profiler.common import (
    configure_scratch_caches,
    detect_gpu_info,
    ensure_slurm_or_explicit_override,
    prefetch_hf_model_with_retry,
    select_torch_dtype_name,
    summarize_latencies_ms,
    utc_now_iso,
    write_rows_csv,
)


def slugify_model(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_").lower()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def build_token_ids(vocab_size: int, batch_size: int, seq_len: int, seed: int) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    low = min(100, max(1, vocab_size // 10))
    high = max(low + 10, vocab_size - 100)
    arr = rng.integers(low=low, high=high, size=(batch_size, seq_len), dtype=np.int64)
    return arr.tolist()


def compute_exact_kv_bytes_per_token(model_name: str, dtype_name: str) -> int:
    """Compute exact KV cache bytes per token from model architecture config (K + V across all layers)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = int(getattr(cfg, "num_hidden_layers"))
    num_attn_heads = int(getattr(cfg, "num_attention_heads"))
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_attn_heads))
    hidden_size = int(getattr(cfg, "hidden_size"))
    head_dim = int(getattr(cfg, "head_dim", hidden_size // num_attn_heads))
    dtype_bytes = 2 if dtype_name in ("float16", "bfloat16") else 4
    # 2 tensors (K and V) * num_layers * num_kv_heads * head_dim * dtype_bytes
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes


def cleanup_vllm(llm_obj: Any) -> None:
    """Release vLLM engine & CUDA allocator cleanly between model/engine phases."""
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        del llm_obj
        destroy_model_parallel()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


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
) -> List[Dict[str, Any]]:
    """Run strict vLLM (TP=1 + PagedAttention + Chunked Prefill) Prefill/Decode grid."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    supports_chunked_prefill = bool(gpu_info.get("supports_bf16", False))
    print(
        f"[vLLM] Initializing model={model_name}, tp=1, dtype={dtype_name}, "
        f"chunked_prefill={chunked_prefill_size if supports_chunked_prefill else 'disabled_on_sm70'}, "
        f"max_model_len={max_model_len}",
        flush=True,
    )
    llm_kwargs: Dict[str, Any] = dict(
        model=model_name,
        tensor_parallel_size=1,
        dtype=dtype_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_chunked_prefill=supports_chunked_prefill,
        enable_prefix_caching=False,
        enforce_eager=False,
        trust_remote_code=True,
    )
    if supports_chunked_prefill:
        llm_kwargs["max_num_batched_tokens"] = max(chunked_prefill_size, 512)
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    vocab_size = int(getattr(tokenizer, "vocab_size", 32000) or 32000)

    rows: List[Dict[str, Any]] = []
    ts = utc_now_iso()

    # 1) Prefill latency grid (max_tokens=1 -> TTFT / prefill + 1st decode step)
    prefill_params = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    for plen in prefill_lengths:
        if plen + 4 > max_model_len:
            continue
        for bs in prefill_batches:
            try:
                token_batches = build_token_ids(vocab_size, bs, plen, seed + plen * 31 + bs)
                prompts = [TokensPrompt(prompt_token_ids=ids) for ids in token_batches]

                for _ in range(warmup_iters):
                    llm.generate(prompts, prefill_params, use_tqdm=False)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                samples_ms: List[float] = []
                for it in range(measure_iters):
                    iter_prompts = [
                        TokensPrompt(
                            prompt_token_ids=[(ids[0] + it + 1) % (vocab_size - 100) + 50] + ids[1:]
                        )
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
                print(f"  [vLLM prefill] OOM at plen={plen} bs={bs}, skipping larger batches.", flush=True)
                torch.cuda.empty_cache()
                break

    # 2) Decode latency grid: isolate (decode_tokens - 1) decode steps by subtracting 1-token prefill
    decode_params = SamplingParams(temperature=0.0, max_tokens=decode_tokens, ignore_eos=True)
    for clen in decode_contexts:
        if clen + decode_tokens + 4 > max_model_len:
            continue
        for bs in decode_batches:
            try:
                token_batches = build_token_ids(vocab_size, bs, clen, seed + clen * 17 + bs)
                prompts = [TokensPrompt(prompt_token_ids=ids) for ids in token_batches]

                for _ in range(warmup_iters):
                    llm.generate(prompts, decode_params, use_tqdm=False)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                prefill1_ms_list: List[float] = []
                full_ms_list: List[float] = []
                for it in range(measure_iters):
                    iter_prompts = [
                        TokensPrompt(
                            prompt_token_ids=[(ids[0] + it + 7) % (vocab_size - 100) + 50] + ids[1:]
                        )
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
                print(f"  [vLLM decode] OOM at clen={clen} bs={bs}, skipping larger batches.", flush=True)
                torch.cuda.empty_cache()
                break

    cleanup_vllm(llm)
    if not rows:
        raise RuntimeError(f"vLLM prefill/decode profiling produced zero rows for {model_name}.")
    return rows


def profile_kv_lifecycle_vllm(
    model_name: str,
    dtype_name: str,
    gpu_info: Dict[str, Any],
    chunked_prefill_size: int,
    kv_contexts: List[int],
    waiting_session_counts: List[int],
    measure_iters: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Measure real vLLM Prefix-Caching hit vs KV-evicted cold recompute AND exact PCIe Host-DRAM
    KV offload/reload transfer curves for waiting sessions."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kv_bytes_per_token = compute_exact_kv_bytes_per_token(model_name, dtype_name)
    kv_kb_per_token = kv_bytes_per_token / 1024.0
    print(
        f"[vLLM KV Lifecycle] model={model_name} exact KV size={kv_kb_per_token:.2f} KB/token "
        f"({kv_bytes_per_token} B/tok)",
        flush=True,
    )

    # Phase A: Real vLLM cold KV-evicted recompute vs warm prefix-hit resume.
    # On Ampere+ (sm_80+), enable_prefix_caching=True + chunked_prefill runs native FlashAttn-2.
    # On Volta (V100S sm_70), vLLM 0.8.5 XFormers prefix Triton kernel triggers an LLVM slice-layout bug,
    # so we disable APC/chunked-prefill and measure cold full-context recompute vs 64-token incremental resume.
    supports_apc = bool(gpu_info.get("supports_bf16", False))
    apc_kwargs: Dict[str, Any] = dict(
        model=model_name,
        tensor_parallel_size=1,
        dtype=dtype_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=min(gpu_memory_utilization, 0.80),
        enable_chunked_prefill=supports_apc,
        enable_prefix_caching=supports_apc,
        swap_space=16,
        enforce_eager=False,
        trust_remote_code=True,
    )
    if supports_apc:
        apc_kwargs["max_num_batched_tokens"] = max(chunked_prefill_size, 512)
    llm_apc = LLM(**apc_kwargs)
    tokenizer = llm_apc.get_tokenizer()
    vocab_size = int(getattr(tokenizer, "vocab_size", 32000) or 32000)
    sp_resume = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    recomp_stats_by_ctx: Dict[int, Tuple[Dict[str, float], Dict[str, float]]] = {}
    for ctx_len in kv_contexts:
        if ctx_len + 80 > max_model_len:
            continue
        prefix_ids = build_token_ids(vocab_size, 1, ctx_len, seed + 900 + ctx_len)[0]
        suffix_ids = build_token_ids(vocab_size, 1, 64, seed + 950 + ctx_len)[0]

        # Warmup
        llm_apc.generate([TokensPrompt(prompt_token_ids=prefix_ids)], sp_resume, use_tqdm=False)

        cold_ms: List[float] = []
        warm_ms: List[float] = []
        for it in range(max(3, measure_iters)):
            cold_prefix = [(prefix_ids[0] + it * 19 + 5) % (vocab_size - 100) + 50] + prefix_ids[1:]
            p_cold = TokensPrompt(prompt_token_ids=cold_prefix)
            p_resume = TokensPrompt(
                prompt_token_ids=(cold_prefix + suffix_ids) if supports_apc else suffix_ids
            )

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm_apc.generate([p_cold], sp_resume, use_tqdm=False)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            llm_apc.generate([p_resume], sp_resume, use_tqdm=False)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            cold_ms.append((t1 - t0) * 1000.0)
            warm_ms.append((t2 - t1) * 1000.0)

        cold_s = summarize_latencies_ms(cold_ms)
        warm_s = summarize_latencies_ms(warm_ms)
        recomp_stats_by_ctx[ctx_len] = (cold_s, warm_s)
        print(
            f"  [vLLM APC] ctx={ctx_len:4d} evicted_recompute_p50={cold_s['p50_ms']:7.2f}ms "
            f"(p99={cold_s['p99_ms']:7.2f}ms) | prefix_hit_resume_p50={warm_s['p50_ms']:6.2f}ms",
            flush=True,
        )

    cleanup_vllm(llm_apc)

    # Phase B: Exact CUDA-event Pinned Host-DRAM KV Offload (D2H) & Reload (H2D) on the same GPU
    # (Measures true PCIe bandwidth & latency for the exact KV tensor footprint of N paused sessions)
    torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    elem_bytes = 2 if dtype_name in ("float16", "bfloat16") else 4
    ts = utc_now_iso()
    kv_rows: List[Dict[str, Any]] = []

    for ctx_len, (cold_s, warm_s) in recomp_stats_by_ctx.items():
        kv_bytes_single = kv_bytes_per_token * ctx_len
        kv_mb_single = kv_bytes_single / (1024**2)
        n_elems_single = kv_bytes_single // elem_bytes

        for n_sess in waiting_session_counts:
            total_kv_bytes = kv_bytes_single * n_sess
            total_kv_mb = total_kv_bytes / (1024**2)
            free_vram_bytes, _ = torch.cuda.mem_get_info()
            if total_kv_bytes > max(0, free_vram_bytes - int(2.0 * 1024**3)):
                print(
                    f"  [KV DRAM Offload] ctx={ctx_len} n_sess={n_sess} requires {total_kv_mb:.0f}MB > "
                    f"free HBM {free_vram_bytes/(1024**2):.0f}MB -> HBM capacity cliff reached.",
                    flush=True,
                )
                break

            gpu_buf = torch.empty((n_sess, n_elems_single), dtype=torch_dtype, device="cuda:0")
            cpu_pinned = torch.empty((n_sess, n_elems_single), dtype=torch_dtype, device="cpu", pin_memory=True)

            # Warmup PCIe transfers
            cpu_pinned.copy_(gpu_buf, non_blocking=True)
            gpu_buf.copy_(cpu_pinned, non_blocking=True)
            torch.cuda.synchronize()

            d2h_ms: List[float] = []
            h2d_ms: List[float] = []
            for _ in range(measure_iters):
                s1 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                s1.record()
                cpu_pinned.copy_(gpu_buf, non_blocking=True)
                e1.record()
                torch.cuda.synchronize()
                d2h_ms.append(float(s1.elapsed_time(e1)))

                s2 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                s2.record()
                gpu_buf.copy_(cpu_pinned, non_blocking=True)
                e2.record()
                torch.cuda.synchronize()
                h2d_ms.append(float(s2.elapsed_time(e2)))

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
                    "engine": "vllm",
                    "model_name": model_name,
                    "context_len": ctx_len,
                    "num_waiting_sessions": n_sess,
                    "kv_mb_per_session": round(kv_mb_single, 3),
                    "kv_kb_per_token": round(kv_kb_per_token, 3),
                    "total_kv_mb": round(total_kv_mb, 2),
                    "recompute_p50_ms": cold_s["p50_ms"],
                    "recompute_p90_ms": cold_s["p90_ms"],
                    "recompute_p99_ms": cold_s["p99_ms"],
                    "prefix_hit_resume_p50_ms": warm_s["p50_ms"],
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
                f"vllm_recomp={cold_s['p50_ms']:6.2f}ms D2H={d2h_s['p50_ms']:6.2f}ms ({d2h_gbps:.1f} GB/s) "
                f"H2D={h2d_s['p50_ms']:6.2f}ms ({h2d_gbps:.1f} GB/s)",
                flush=True,
            )
            del gpu_buf, cpu_pinned
            torch.cuda.empty_cache()

    if not kv_rows:
        raise RuntimeError(f"vLLM KV lifecycle profiling produced zero rows for {model_name}.")
    return kv_rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strict vLLM Small-LLM (TP=1) Prefill/Decode & KV Lifecycle Profiler.")
    p.add_argument("--models", type=str, default="Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-7B-Instruct")
    p.add_argument(
        "--backend",
        type=str,
        choices=["vllm"],
        default="vllm",
        help="Strict vLLM engine required (no silent fallback to hf_cuda).",
    )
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
    if not gpu_info.get("supports_bf16", False):
        # Volta (e.g., V100S sm_70) requires vLLM V0 + XFormers backend with FP16 PagedAttention
        os.environ.setdefault("VLLM_USE_V1", "0")
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
    print(f"[INFO] GPU: {gpu_info}", flush=True)
    print(f"[INFO] Scratch caches: {caches}", flush=True)
    print(
        f"[INFO] Strict backend: {args.backend} | dtype: {dtype_name} | "
        f"VLLM_USE_V1={os.environ.get('VLLM_USE_V1', 'default')} | "
        f"VLLM_ATTENTION_BACKEND={os.environ.get('VLLM_ATTENTION_BACKEND', 'default')}",
        flush=True,
    )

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
        print(f"\n==================== Profiling Small-LLM (STRICT vLLM): {model_name} ====================", flush=True)
        local_model_dir = prefetch_hf_model_with_retry(model_name, max_retries=6, max_workers=2)
        pd_rows = profile_prefill_decode_vllm(
            model_name=local_model_dir,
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
        for r in pd_rows:
            r["model_name"] = model_name
        kv_rows = profile_kv_lifecycle_vllm(
            model_name=local_model_dir,
            dtype_name=dtype_name,
            gpu_info=gpu_info,
            chunked_prefill_size=args.chunked_prefill_size,
            kv_contexts=kv_contexts,
            waiting_session_counts=waiting_sessions,
            measure_iters=args.measure_iters,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            seed=args.seed,
        )
        for r in kv_rows:
            r["model_name"] = model_name

        pd_path = write_rows_csv(out_dir / f"llm_prefill_decode_{slug}.csv", pd_rows)
        kv_path = write_rows_csv(out_dir / f"llm_kv_lifecycle_{slug}.csv", kv_rows)
        print(f"[DONE] Wrote {len(pd_rows)} vLLM rows -> {pd_path}", flush=True)
        print(f"[DONE] Wrote {len(kv_rows)} vLLM KV rows -> {kv_path}", flush=True)


if __name__ == "__main__":
    main()
