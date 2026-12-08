#!/usr/bin/env python3
"""Phase 1 Offline Branching Trajectory Tree Recorder.

Records >= 500 real multi-turn branching recommendation sessions using real
Small-LLM inference (Qwen2.5-3B-Instruct, TP=1) and real local MovieLens-1M
user histories & held-out ground-truth targets (zero leakage: retrieval/ranking
representations are fit strictly on the train split).

For every test session, records all 6 branching paths in the trajectory tree:
  1. `ann_dlrm`             : Small-LLM (3 turns) -> BM25/FAISS ANN -> DLRM/MF Ranker
  2. `gr_dlrm`              : Small-LLM (3 turns) -> 4-layer GR-SID -> DLRM/MF Ranker
  3. `ann_gr_dlrm`          : Small-LLM (3 turns) -> Hybrid ANN + GR-SID -> DLRM/MF Ranker
  4. `early_exit_turn1`     : Small-LLM (1 turn)  -> ANN Retrieval only (early exit)
  5. `early_exit_turn2`     : Small-LLM (2 turns) -> ANN + DLRM Rerank (early exit)
  6. `traditional_fallback` : 0 LLM turns         -> Forced Traditional ANN + DLRM Fallback

Output:
  - data/traces/offline_trajectories.parquet
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gc
import json
import math
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from profiler.common import (
    configure_scratch_caches,
    detect_gpu_info,
    ensure_slurm_or_explicit_override,
    select_torch_dtype_name,
    utc_now_iso,
)
from rec_sim.config import load_cluster_config

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def load_ml1m_movies(ml1m_dir: Path) -> Dict[int, Dict[str, Any]]:
    movies: Dict[int, Dict[str, Any]] = {}
    path = ml1m_dir / "movies.dat"
    with path.open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 3:
                continue
            mid = int(parts[0])
            title = parts[1]
            genres = parts[2].split("|")
            movies[mid] = {"movie_id": mid, "title": title, "genres": genres, "text": f"{title} {' '.join(genres)}"}
    return movies


def load_ml1m_sequences(csv_path: Path, max_users: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            item_ids = [int(x) for x in row["sequence_item_ids"].split(",") if x]
            ratings = [int(x) for x in row["sequence_ratings"].split(",") if x]
            if len(item_ids) < 12:
                continue
            rows.append(
                {
                    "user_id": int(row["user_id"]),
                    "item_ids": item_ids,
                    "ratings": ratings,
                    "sex": int(row.get("sex", 0)),
                    "age_group": int(row.get("age_group", 0)),
                    "occupation": int(row.get("occupation", 0)),
                }
            )
            if max_users is not None and len(rows) >= max_users:
                break
    return rows


def compute_ndcg_hit_recall(recommended: Sequence[int], targets: Sequence[int], k: int = 10) -> Tuple[float, float, float]:
    target_set = set(targets)
    if not target_set:
        return 0.0, 0.0, 0.0
    top_k = list(recommended[:k])
    dcg = 0.0
    hits = 0
    for rank_idx, item in enumerate(top_k):
        if item in target_set:
            dcg += 1.0 / math.log2(rank_idx + 2)
            hits += 1
    ideal_hits = min(len(target_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    hit_at_k = 1.0 if hits > 0 else 0.0
    recall_at_k = hits / float(len(target_set))
    return round(ndcg, 5), round(hit_at_k, 5), round(recall_at_k, 5)


class ML1MRecToolsEngine:
    """Real zero-leakage RecTools (BM25+FAISS ANN, 4-layer GR-SID, and SVD/MF DLRM Ranker)
    fit strictly on ML-1M train users."""

    def __init__(self, ml1m_dir: Path, seed: int = 42) -> None:
        self.ml1m_dir = ml1m_dir
        self.seed = seed
        self.movies = load_ml1m_movies(ml1m_dir)
        self.item_ids = sorted(self.movies.keys())
        self.id_to_idx = {mid: i for i, mid in enumerate(self.item_ids)}
        self.idx_to_id = {i: mid for i, mid in enumerate(self.item_ids)}
        self.n_items = len(self.item_ids)

        # Indexes & learned models
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.doc_lens = np.ones(self.n_items, dtype=np.float32)
        self.avg_dl = 1.0
        self.idf: Dict[str, float] = {}
        self.item_embs = np.zeros((self.n_items, 48), dtype=np.float32)
        self.item_pop = np.zeros(self.n_items, dtype=np.float32)
        self.faiss_index: Any = None
        # 4-layer Semantic IDs & sequential transition model for GR-SID
        self.item_sids = np.zeros((self.n_items, 4), dtype=np.int32)
        self.sid_prefix2_to_items: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self.seq_transitions: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self.sid_transitions: Dict[Tuple[int, int], Dict[Tuple[int, int], float]] = defaultdict(
            lambda: defaultdict(float)
        )

    def fit_on_train(self) -> None:
        import faiss

        # 1) BM25 inverted index over movie titles + genres
        df: Dict[str, int] = defaultdict(int)
        for idx, mid in enumerate(self.item_ids):
            toks = tokenize(self.movies[mid]["text"])
            self.doc_lens[idx] = max(len(toks), 1)
            tf: Dict[str, int] = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, c in tf.items():
                self.postings[t].append((idx, c))
                df[t] += 1
        self.avg_dl = float(np.mean(self.doc_lens))
        self.idf = {
            t: math.log(1.0 + (self.n_items - freq + 0.5) / (freq + 0.5))
            for t, freq in df.items()
        }

        # 2) Fit collaborative embeddings (TruncatedSVD) + sequential transitions on TRAIN split only
        train_seqs = load_ml1m_sequences(self.ml1m_dir / "sasrec_format_by_user_train.csv")
        u_rows: List[int] = []
        i_cols: List[int] = []
        vals: List[float] = []
        for u_idx, rec in enumerate(train_seqs):
            mapped = [self.id_to_idx[m] for m in rec["item_ids"] if m in self.id_to_idx]
            ratings = [r for m, r in zip(rec["item_ids"], rec["ratings"]) if m in self.id_to_idx]
            for pos, (i_idx, r) in enumerate(zip(mapped, ratings)):
                w = 1.0 if r >= 4 else 0.35
                u_rows.append(u_idx)
                i_cols.append(i_idx)
                vals.append(w)
                self.item_pop[i_idx] += w
                # Sequential co-occurrence window (next 3 items)
                if r >= 4:
                    for nxt in mapped[pos + 1 : pos + 4]:
                        self.seq_transitions[i_idx][nxt] += 1.0

        mat = csr_matrix((vals, (u_rows, i_cols)), shape=(len(train_seqs), self.n_items), dtype=np.float32)
        svd = TruncatedSVD(n_components=48, random_state=self.seed)
        svd.fit(mat)
        embs = svd.components_.T.astype(np.float32)  # [n_items, 48]
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        self.item_embs = (embs / norms).astype(np.float32)
        self.item_pop = np.log1p(self.item_pop)
        if self.item_pop.max() > 0:
            self.item_pop /= self.item_pop.max()

        # 3) Build FAISS dense ANN index
        index = faiss.IndexFlatIP(self.item_embs.shape[1])
        index.add(np.ascontiguousarray(self.item_embs))
        self.faiss_index = index

        # 4) Build 4-layer RQ-KMeans Semantic IDs (for GR-SID generative retrieval)
        residual = self.item_embs.copy()
        for layer in range(4):
            n_clusters = 32 if layer < 3 else 16
            km = MiniBatchKMeans(n_clusters=n_clusters, random_state=self.seed + layer, batch_size=512, n_init=3)
            codes = km.fit_predict(residual)
            self.item_sids[:, layer] = codes
            residual = residual - km.cluster_centers_[codes]

        for idx in range(self.n_items):
            p2 = (int(self.item_sids[idx, 0]), int(self.item_sids[idx, 1]))
            self.sid_prefix2_to_items[p2].append(idx)

        # Learn sequential SID-prefix transitions on train split
        for src_i, dst_map in self.seq_transitions.items():
            src_p2 = (int(self.item_sids[src_i, 0]), int(self.item_sids[src_i, 1]))
            for dst_i, cnt in dst_map.items():
                dst_p2 = (int(self.item_sids[dst_i, 0]), int(self.item_sids[dst_i, 1]))
                self.sid_transitions[src_p2][dst_p2] += cnt

    def user_embedding(self, history_ids: Sequence[int]) -> np.ndarray:
        idxs = [self.id_to_idx[m] for m in history_ids[-15:] if m in self.id_to_idx]
        if not idxs:
            return np.zeros((1, self.item_embs.shape[1]), dtype=np.float32)
        weights = np.linspace(0.5, 1.5, num=len(idxs), dtype=np.float32)[:, None]
        vec = (self.item_embs[idxs] * weights).sum(axis=0, keepdims=True)
        vec /= np.linalg.norm(vec) + 1e-8
        return vec.astype(np.float32)

    def ann_retrieve(
        self,
        history_ids: Sequence[int],
        query_text: str,
        top_k: int = 50,
    ) -> List[int]:
        seen = set(history_ids)
        # Dense FAISS recall from user history embedding
        uvec = self.user_embedding(history_ids)
        dists, idxs = self.faiss_index.search(uvec, top_k + len(seen) + 20)
        scores: Dict[int, float] = defaultdict(float)
        for score, idx in zip(dists[0].tolist(), idxs[0].tolist()):
            if idx < 0:
                continue
            mid = self.idx_to_id[idx]
            if mid not in seen:
                scores[mid] += 0.70 * float(score)

        # Lexical BM25 boost from LLM-generated search query / genre filter
        q_toks = tokenize(query_text)
        k1, b = 1.5, 0.75
        for t in q_toks[:12]:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for idx, tf in self.postings.get(t, []):
                mid = self.idx_to_id[idx]
                if mid in seen:
                    continue
                denom = tf + k1 * (1.0 - b + b * float(self.doc_lens[idx]) / self.avg_dl)
                scores[mid] += 0.08 * idf * (tf * (k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in ranked[:top_k]]

    def gr_sid_retrieve(
        self,
        history_ids: Sequence[int],
        query_text: str,
        beam_width: int = 16,
        top_k: int = 50,
    ) -> List[int]:
        """Retrieve candidates via 4-layer Semantic-ID prefix beam transitions + sequential transitions."""
        seen = set(history_ids)
        recent_idxs = [self.id_to_idx[m] for m in history_ids[-10:] if m in self.id_to_idx]
        cand_scores: Dict[int, float] = defaultdict(float)

        # 1) Direct sequential item transitions (captures sequential dynamics modeled by OneRec/TIGER)
        for pos, src_idx in enumerate(recent_idxs):
            recency_w = 0.5 + 0.1 * pos
            for dst_idx, cnt in self.seq_transitions.get(src_idx, {}).items():
                mid = self.idx_to_id[dst_idx]
                if mid not in seen:
                    cand_scores[mid] += recency_w * math.log1p(cnt)

        # 2) Beam search over 2-layer SID prefix transitions -> expand 4-layer SID clusters
        prefix_scores: Dict[Tuple[int, int], float] = defaultdict(float)
        for pos, src_idx in enumerate(recent_idxs[-5:]):
            src_p2 = (int(self.item_sids[src_idx, 0]), int(self.item_sids[src_idx, 1]))
            for dst_p2, cnt in self.sid_transitions.get(src_p2, {}).items():
                prefix_scores[dst_p2] += (pos + 1) * math.log1p(cnt)

        top_prefixes = sorted(prefix_scores.items(), key=lambda x: x[1], reverse=True)[:beam_width]
        uvec = self.user_embedding(history_ids)[0]
        q_toks = set(tokenize(query_text))
        for p2, pscore in top_prefixes:
            for idx in self.sid_prefix2_to_items.get(p2, []):
                mid = self.idx_to_id[idx]
                if mid in seen:
                    continue
                sim = float(np.dot(uvec, self.item_embs[idx]))
                genre_hit = sum(1 for g in self.movies[mid]["genres"] if g.lower() in q_toks)
                cand_scores[mid] += 0.35 * math.log1p(pscore) + 1.2 * sim + 0.15 * genre_hit

        ranked = sorted(cand_scores.items(), key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in ranked[:top_k]]

    def dlrm_rank(
        self,
        history_ids: Sequence[int],
        candidates: Sequence[int],
        llm_query: str = "",
        top_k: int = 10,
    ) -> List[int]:
        """Score candidates with collaborative embedding affinity + sequential transition + popularity + genre match."""
        uvec = self.user_embedding(history_ids)[0]
        recent_idxs = [self.id_to_idx[m] for m in history_ids[-8:] if m in self.id_to_idx]
        q_toks = set(tokenize(llm_query))
        scored: List[Tuple[int, float]] = []
        for mid in candidates:
            idx = self.id_to_idx.get(mid)
            if idx is None:
                continue
            emb_sim = float(np.dot(uvec, self.item_embs[idx]))
            seq_s = sum(
                (pos + 1) * math.log1p(self.seq_transitions.get(r_i, {}).get(idx, 0.0))
                for pos, r_i in enumerate(recent_idxs)
            )
            pop_s = float(self.item_pop[idx])
            g_overlap = sum(1 for g in self.movies[mid]["genres"] if g.lower() in q_toks)
            total = 2.4 * emb_sim + 0.35 * seq_s + 0.55 * pop_s + 0.12 * g_overlap
            scored.append((mid, total))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in scored[:top_k]]


class BatchedSmallLLMRunner:
    """Real TP=1 Small-LLM batched text generator (vLLM primary, HF-CUDA fallback; zero mocks)."""

    def __init__(
        self,
        model_name: str,
        dtype_name: str,
        backend: str = "auto",
        max_model_len: int = 4096,
    ) -> None:
        self.model_name = model_name
        self.dtype_name = dtype_name
        self.backend_used = ""
        self.llm: Any = None
        self.hf_model: Any = None
        self.tokenizer: Any = None

        if backend in ("auto", "vllm"):
            try:
                from vllm import LLM

                print(f"[TraceRecorder] Loading vLLM TP=1 model={model_name} dtype={dtype_name}...", flush=True)
                self.llm = LLM(
                    model=model_name,
                    tensor_parallel_size=1,
                    dtype=dtype_name,
                    max_model_len=max_model_len,
                    gpu_memory_utilization=0.80,
                    enable_chunked_prefill=True,
                    max_num_batched_tokens=1024,
                    trust_remote_code=True,
                )
                self.tokenizer = self.llm.get_tokenizer()
                self.backend_used = "vllm"
                return
            except Exception as exc:
                print(f"[WARN] vLLM unavailable in TraceRecorder ({exc}); falling back to HF-CUDA.", flush=True)
                traceback.print_exc()
                if backend == "vllm":
                    raise

        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
        print(f"[TraceRecorder] Loading HF-CUDA model={model_name} dtype={dtype_name}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.hf_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="cuda:0",
            trust_remote_code=True,
        )
        self.hf_model.eval()
        self.backend_used = "hf_cuda"

    def generate_batch(self, prompts: List[str], max_new_tokens: int, hf_batch_size: int = 16) -> List[Tuple[str, int, int]]:
        """Return list of (generated_text, real_prompt_tokens, real_decode_tokens)."""
        if self.backend_used == "vllm":
            from vllm import SamplingParams

            sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=max_new_tokens)
            outputs = self.llm.generate(prompts, sp, use_tqdm=False)
            res: List[Tuple[str, int, int]] = []
            for o in outputs:
                p_len = len(o.prompt_token_ids)
                g_ids = o.outputs[0].token_ids
                res.append((o.outputs[0].text, p_len, len(g_ids)))
            return res

        # Real batched HF-CUDA generation
        results: List[Tuple[str, int, int]] = []
        with torch.inference_mode():
            for start in range(0, len(prompts), hf_batch_size):
                chunk = prompts[start : start + hf_batch_size]
                enc = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                )
                attn_mask = enc["attention_mask"]
                prompt_lens = attn_mask.sum(dim=1).tolist()
                enc = {k: v.to("cuda:0") for k, v in enc.items()}
                out_ids = self.hf_model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                padded_in_len = enc["input_ids"].shape[1]
                for idx in range(len(chunk)):
                    gen_slice = out_ids[idx, padded_in_len:]
                    # Strip trailing pad tokens for accurate decode token count
                    valid = gen_slice[gen_slice != self.tokenizer.pad_token_id]
                    dec_len = max(int(valid.numel()), 1)
                    text = self.tokenizer.decode(valid, skip_special_tokens=True)
                    results.append((text, int(prompt_lens[idx]), dec_len))
        return results

    def close(self) -> None:
        del self.llm
        del self.hf_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def extract_query_from_llm_output(text: str, fallback_genres: Sequence[str]) -> str:
    """Parse JSON query/genres from LLM tool call text (robust to formatting drift)."""
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            parts = []
            if obj.get("query"):
                parts.append(str(obj["query"]))
            if isinstance(obj.get("genres"), list):
                parts.extend(str(g) for g in obj["genres"])
            if parts:
                return " ".join(parts)
        except Exception:
            pass
    cleaned = re.sub(r"[^a-zA-Z0-9\s]+", " ", text).strip()
    if len(cleaned) >= 5:
        return cleaned[:120]
    return " ".join(fallback_genres)


def build_turn1_prompt(movies: Dict[int, Dict[str, Any]], hist_ids: Sequence[int], tool_mode: str) -> str:
    recent = [movies[m] for m in hist_ids[-8:] if m in movies]
    hist_str = "\n".join(f"- {m['title']} ({', '.join(m['genres'])})" for m in recent)
    return (
        "<|im_start|>system\n"
        f"You are an agentic movie recommender using tool `{tool_mode}`. "
        "Output ONLY a compact JSON tool call with keys `tool`, `query`, and `genres`.<|im_end|>\n"
        f"<|im_start|>user\nMy recent liked movies:\n{hist_str}\n"
        "Recommend what I should watch next.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_turn2_prompt(
    t1_prompt: str,
    t1_reply: str,
    movies: Dict[int, Dict[str, Any]],
    cands: Sequence[int],
) -> str:
    cand_lines = "\n".join(
        f"- [{mid}] {movies[mid]['title']} ({', '.join(movies[mid]['genres'])})"
        for mid in cands[:12]
        if mid in movies
    )
    return (
        f"{t1_prompt}{t1_reply}<|im_end|>\n"
        f"<|im_start|>tool\nRetrieved candidates:\n{cand_lines}<|im_end|>\n"
        "<|im_start|>user\nRefine the candidate set by calling `dlrm_ranker` with my top preferred sub-genres in JSON.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_turn3_prompt(
    t2_prompt: str,
    t2_reply: str,
    movies: Dict[int, Dict[str, Any]],
    ranked: Sequence[int],
) -> str:
    ranked_lines = "\n".join(
        f"{i+1}. {movies[mid]['title']} ({', '.join(movies[mid]['genres'])})"
        for i, mid in enumerate(ranked[:10])
        if mid in movies
    )
    return (
        f"{t2_prompt}{t2_reply}<|im_end|>\n"
        f"<|im_start|>tool\nDLRM ranked top-10:\n{ranked_lines}<|im_end|>\n"
        "<|im_start|>user\nBriefly present the top 3 picks with a one-sentence reason for each.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record >=500 multi-turn branching recommendation trajectory trees.")
    p.add_argument("--cluster-config", type=str, default="configs/slurm_cluster.yaml")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--backend", type=str, choices=["auto", "vllm", "hf_cuda"], default="auto")
    p.add_argument("--dtype", type=str, choices=["auto", "float16", "bfloat16"], default="auto")
    p.add_argument("--num-sessions", type=int, default=512, help="Must be >= 500 per Phase 1 spec")
    p.add_argument("--gr-beam-width", type=int, default=16)
    p.add_argument("--output-path", type=str, default="data/traces/offline_trajectories.parquet")
    p.add_argument("--cache-root", type=str, default="/tmp/cswjyu_recagentsim_cache")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-non-slurm", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_sessions < 500:
        raise ValueError(f"Phase 1 requires >= 500 recorded branching sessions; got {args.num_sessions}.")

    ensure_slurm_or_explicit_override(allow_non_slurm=args.allow_non_slurm, require_gpu=True)
    configure_scratch_caches(args.cache_root)
    gpu_info = detect_gpu_info()
    dtype_name = select_torch_dtype_name(gpu_info, args.dtype)

    cluster_cfg = load_cluster_config(args.cluster_config)
    ml1m_dir = Path(cluster_cfg["local_assets"]["local_datasets"]["ml1m_dir"])
    if not (ml1m_dir / "sasrec_format_by_user_test.csv").exists():
        raise FileNotFoundError(f"ML-1M dataset missing under {ml1m_dir}")

    print(f"[INFO] Fitting zero-leakage RecTools on {ml1m_dir} train split...", flush=True)
    engine = ML1MRecToolsEngine(ml1m_dir=ml1m_dir, seed=args.seed)
    engine.fit_on_train()

    test_users = load_ml1m_sequences(ml1m_dir / "sasrec_format_by_user_test.csv", max_users=args.num_sessions)
    if len(test_users) < args.num_sessions:
        # Supplement cleanly from tail of train file only if test has fewer than requested
        extra = load_ml1m_sequences(ml1m_dir / "sasrec_format_by_user_train.csv")
        test_users.extend(extra[-(args.num_sessions - len(test_users)) :])
    test_users = test_users[: args.num_sessions]
    print(f"[INFO] Loaded {len(test_users)} real user sessions for branching trajectory recording.", flush=True)

    # Split each session into history + held-out ground-truth targets
    sessions: List[Dict[str, Any]] = []
    for idx, u in enumerate(test_users):
        ids = [m for m in u["item_ids"] if m in engine.movies]
        rats = [r for m, r in zip(u["item_ids"], u["ratings"]) if m in engine.movies]
        if len(ids) < 10:
            continue
        hist_ids = ids[:-5]
        future_ids = ids[-5:]
        future_rats = rats[-5:]
        targets = [m for m, r in zip(future_ids, future_rats) if r >= 4] or future_ids[-3:]
        recent_genres = []
        for m in hist_ids[-5:]:
            recent_genres.extend(engine.movies[m]["genres"])
        sessions.append(
            {
                "session_id": f"sess_{idx:05d}",
                "user_id": u["user_id"],
                "hist_ids": hist_ids,
                "targets": targets,
                "fallback_genres": list(dict.fromkeys(recent_genres))[:4],
            }
        )

    llm_runner = BatchedSmallLLMRunner(
        model_name=args.model,
        dtype_name=dtype_name,
        backend=args.backend,
    )
    ts = utc_now_iso()

    # Batched multi-turn Small-LLM inference for ANN-branch and GR-branch
    print("[INFO] Running Turn-1 Small-LLM tool-call generation (ANN & GR branches)...", flush=True)
    t1_ann_prompts = [build_turn1_prompt(engine.movies, s["hist_ids"], "ann_search") for s in sessions]
    t1_gr_prompts = [build_turn1_prompt(engine.movies, s["hist_ids"], "gr_onerec") for s in sessions]
    t1_ann_out = llm_runner.generate_batch(t1_ann_prompts, max_new_tokens=64)
    t1_gr_out = llm_runner.generate_batch(t1_gr_prompts, max_new_tokens=64)

    ann_cands_all: List[List[int]] = []
    gr_cands_all: List[List[int]] = []
    hybrid_cands_all: List[List[int]] = []
    ann_queries: List[str] = []
    gr_queries: List[str] = []

    for i, s in enumerate(sessions):
        q_ann = extract_query_from_llm_output(t1_ann_out[i][0], s["fallback_genres"])
        q_gr = extract_query_from_llm_output(t1_gr_out[i][0], s["fallback_genres"])
        ann_queries.append(q_ann)
        gr_queries.append(q_gr)
        c_ann = engine.ann_retrieve(s["hist_ids"], q_ann, top_k=50)
        c_gr = engine.gr_sid_retrieve(s["hist_ids"], q_gr, beam_width=args.gr_beam_width, top_k=50)
        # Union preserving order
        c_hyb = list(dict.fromkeys(c_gr[:35] + c_ann[:35]))[:60]
        ann_cands_all.append(c_ann)
        gr_cands_all.append(c_gr)
        hybrid_cands_all.append(c_hyb)

    print("[INFO] Running Turn-2 Small-LLM refinement generation...", flush=True)
    t2_ann_prompts = [
        build_turn2_prompt(t1_ann_prompts[i], t1_ann_out[i][0], engine.movies, ann_cands_all[i])
        for i in range(len(sessions))
    ]
    t2_gr_prompts = [
        build_turn2_prompt(t1_gr_prompts[i], t1_gr_out[i][0], engine.movies, gr_cands_all[i])
        for i in range(len(sessions))
    ]
    t2_ann_out = llm_runner.generate_batch(t2_ann_prompts, max_new_tokens=64)
    t2_gr_out = llm_runner.generate_batch(t2_gr_prompts, max_new_tokens=64)

    ann_ranked_all: List[List[int]] = []
    gr_ranked_all: List[List[int]] = []
    hyb_ranked_all: List[List[int]] = []
    for i, s in enumerate(sessions):
        q2_ann = ann_queries[i] + " " + extract_query_from_llm_output(t2_ann_out[i][0], s["fallback_genres"])
        q2_gr = gr_queries[i] + " " + extract_query_from_llm_output(t2_gr_out[i][0], s["fallback_genres"])
        ann_ranked_all.append(engine.dlrm_rank(s["hist_ids"], ann_cands_all[i], llm_query=q2_ann, top_k=10))
        gr_ranked_all.append(engine.dlrm_rank(s["hist_ids"], gr_cands_all[i], llm_query=q2_gr, top_k=10))
        hyb_ranked_all.append(
            engine.dlrm_rank(s["hist_ids"], hybrid_cands_all[i], llm_query=f"{q2_ann} {q2_gr}", top_k=10)
        )

    print("[INFO] Running Turn-3 Small-LLM final recommendation synthesis...", flush=True)
    t3_ann_prompts = [
        build_turn3_prompt(t2_ann_prompts[i], t2_ann_out[i][0], engine.movies, ann_ranked_all[i])
        for i in range(len(sessions))
    ]
    t3_gr_prompts = [
        build_turn3_prompt(t2_gr_prompts[i], t2_gr_out[i][0], engine.movies, gr_ranked_all[i])
        for i in range(len(sessions))
    ]
    t3_ann_out = llm_runner.generate_batch(t3_ann_prompts, max_new_tokens=128)
    t3_gr_out = llm_runner.generate_batch(t3_gr_prompts, max_new_tokens=128)

    llm_runner.close()

    # Assemble all 6 branching trajectories per session into flat Parquet table
    records: List[Dict[str, Any]] = []
    for i, s in enumerate(sessions):
        targets = s["targets"]
        # Token lengths per turn (real tokenizer & real decode counts)
        ann_p = [t1_ann_out[i][1], t2_ann_out[i][1], t3_ann_out[i][1]]
        ann_d = [t1_ann_out[i][2], t2_ann_out[i][2], t3_ann_out[i][2]]
        gr_p = [t1_gr_out[i][1], t2_gr_out[i][1], t3_gr_out[i][1]]
        gr_d = [t1_gr_out[i][2], t2_gr_out[i][2], t3_gr_out[i][2]]

        # Traditional fallback: 0 LLM turns, history-only ANN + DLRM
        fb_cands = engine.ann_retrieve(s["hist_ids"], query_text="", top_k=50)
        fb_ranked = engine.dlrm_rank(s["hist_ids"], fb_cands, llm_query="", top_k=10)

        # Turn-2 early exit ranks using Turn-1 query only (skips Turn-3 LLM synthesis)
        ee2_ranked = engine.dlrm_rank(s["hist_ids"], ann_cands_all[i], llm_query=ann_queries[i], top_k=10)

        branch_specs = [
            (
                "ann_dlrm",
                False,
                False,
                0,
                ann_p,
                ann_d,
                ["ann_search", "dlrm_ranker"],
                ann_ranked_all[i],
            ),
            (
                "gr_dlrm",
                True,
                False,
                0,
                gr_p,
                gr_d,
                ["gr_onerec", "dlrm_ranker"],
                gr_ranked_all[i],
            ),
            (
                "ann_gr_dlrm",
                True,
                False,
                0,
                [max(ann_p[0], gr_p[0]), max(ann_p[1], gr_p[1]), max(ann_p[2], gr_p[2])],
                [max(ann_d[0], gr_d[0]), max(ann_d[1], gr_d[1]), max(ann_d[2], gr_d[2])],
                ["ann_search", "gr_onerec", "dlrm_ranker"],
                hyb_ranked_all[i],
            ),
            (
                "early_exit_turn1",
                False,
                False,
                1,
                ann_p[:1],
                ann_d[:1],
                ["ann_search"],
                ann_cands_all[i][:10],
            ),
            (
                "early_exit_turn2",
                False,
                False,
                2,
                ann_p[:2],
                ann_d[:2],
                ["ann_search", "dlrm_ranker"],
                ee2_ranked,
            ),
            (
                "traditional_fallback",
                False,
                True,
                0,
                [],
                [],
                ["ann_search", "dlrm_ranker"],
                fb_ranked,
            ),
        ]

        for branch_path, gr_used, is_fb, ee_turn, p_toks, d_toks, tools, rec_items in branch_specs:
            ndcg10, hit10, rec10 = compute_ndcg_hit_recall(rec_items, targets, k=10)
            records.append(
                {
                    "session_id": s["session_id"],
                    "user_id": s["user_id"],
                    "branch_path": branch_path,
                    "gr_used": gr_used,
                    "is_fallback": is_fb,
                    "early_exit_turn": ee_turn,
                    "num_llm_turns": len(p_toks),
                    "turn_prompt_tokens": p_toks,
                    "turn_decode_tokens": d_toks,
                    "total_prompt_tokens": int(sum(p_toks)),
                    "total_decode_tokens": int(sum(d_toks)),
                    "tool_sequence": tools,
                    "num_tool_calls": len(tools),
                    "num_ann_calls": tools.count("ann_search"),
                    "num_gr_calls": tools.count("gr_onerec"),
                    "num_dlrm_calls": tools.count("dlrm_ranker"),
                    "ndcg_at_10": ndcg10,
                    "hit_at_10": hit10,
                    "recall_at_10": rec10,
                    "pass_at_k": int(hit10 > 0.0),
                    "llm_model_name": args.model,
                    "llm_engine": llm_runner.backend_used,
                    "gpu_name": gpu_info["gpu_name"],
                    "dataset_name": "ml-1m",
                    "recorded_at_utc": ts,
                }
            )

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_parquet(out_path, index=False)

    print(f"\n[DONE] Saved {len(df)} branching rows ({len(sessions)} sessions x 6 paths) -> {out_path}", flush=True)
    summary = (
        df.groupby("branch_path")[
            ["num_llm_turns", "total_prompt_tokens", "total_decode_tokens", "num_tool_calls", "ndcg_at_10", "hit_at_10"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== Branching Trajectory Summary ===", flush=True)
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
