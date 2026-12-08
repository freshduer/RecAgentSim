#!/usr/bin/env python3
"""Phase 1 Micro-benchmark: Pluggable RecTools Registry Profiler.

Profiles real latency & throughput curves (p50/p90/p95/p99, p90/p50 heavy-tail ratio,
achieved QPS, and GIL/Trie overhead breakdown) for all enabled plugins in
`configs/topology_dual_mode.yaml`:
  1. `ann_search` (Required): Real BM25 lexical search + metadata filter (τ-Rec style)
     AND real FAISS IVF-Flat dense ANN retrieval evaluated across realistic catalog
     scales (`100K`, `500K`, `1,000,000` real items from local Amazon Reviews corpus).
  2. `dlrm_ranker` (Required): Real PyTorch DLRM/Neural-MF GPU ranker scoring K candidates
     per request across concurrency/batch sizes (used by both LC and Feed fallback).
  3. `gr_onerec` (Optional/Pluggable, controlled by `gr_onerec.enabled`):
     Real 4-layer Semantic-ID (SID) Prefix-Trie Constrained Beam Search using a
     lightweight 0.5B Transformer decoder across beam widths [4, 8, 16, 32] and
     concurrency levels [1, 4, 8, 16], explicitly separating GPU decode time vs
     Python Prefix-Trie callback/GIL overhead.

Outputs:
  - data/profiles/tool_ann_search.csv
  - data/profiles/tool_dlrm_ranker.csv
  - data/profiles/tool_gr_onerec_sid.csv   (only when gr_onerec is enabled)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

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
from rec_sim.config import ToolNodeConfig, load_cluster_config, load_topology_config
from rec_sim.tool_registry import RecToolRegistry, ToolPlugin, ToolRequest


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_text(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def load_real_item_catalog(
    cluster_cfg: Dict[str, Any],
    max_items: int = 1000000,
) -> Tuple[List[int], List[str], List[int], str]:
    """Stream up to `max_items` real item titles/texts from local cluster datasets (up to 1M+)."""
    ds = cluster_cfg.get("local_assets", {}).get("local_datasets", {})
    amazon_beauty = Path(ds.get("amazon_beauty", ""))
    amazon_dir = amazon_beauty.parent if amazon_beauty.exists() else Path("/home/comp/cswjyu/data/amazon-reviews")

    # Prefer streaming real English Amazon e-commerce records across local JSONL files
    candidate_files = [
        amazon_dir / "All_Beauty.jsonl",
        amazon_dir / "Video_Games.jsonl",
        amazon_dir / "Toys_and_Games.jsonl",
    ]
    existing_files = [p for p in candidate_files if p.exists()]
    if existing_files:
        pids: List[int] = []
        texts: List[str] = []
        cats: List[int] = []
        used_names: List[str] = []
        global_idx = 0
        for file_idx, fpath in enumerate(existing_files):
            if len(pids) >= max_items:
                break
            used_names.append(fpath.name)
            with fpath.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if len(pids) >= max_items:
                        break
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    title = str(obj.get("title") or "").strip()
                    body = str(obj.get("text") or "").strip()
                    snippet = f"{title} {body[:120]}".strip()
                    if len(snippet) < 4:
                        continue
                    pids.append(global_idx)
                    texts.append(snippet[:200])
                    cats.append((file_idx * 11 + hash(str(obj.get("asin", global_idx)))) % 32)
                    global_idx += 1
        if len(pids) >= min(10000, max_items):
            return pids, texts, cats, "+".join(used_names)

    # Fallback: OneRec pid2caption.parquet (12.66M real item captions)
    onerec_cap = Path(ds.get("onerec_captions", ""))
    if onerec_cap.exists():
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(onerec_cap)
        pids, texts, cats = [], [], []
        for batch in pf.iter_batches(batch_size=100000, columns=["pid", "dense_caption"]):
            b_pids = batch.column("pid").to_pylist()
            b_caps = batch.column("dense_caption").to_pylist()
            for pid, cap in zip(b_pids, b_caps):
                if len(pids) >= max_items:
                    break
                pids.append(int(pid))
                texts.append(str(cap or "")[:160])
                cats.append(int(pid) % 32)
            if len(pids) >= max_items:
                break
        if pids:
            return pids, texts, cats, onerec_cap.name

    raise FileNotFoundError(
        "No local large-scale item catalog found under amazon-reviews or OpenOneRec; "
        "refusing to fabricate synthetic documents."
    )


def load_real_sid_table(
    cluster_cfg: Dict[str, Any],
    max_items: int = 100000,
) -> Tuple[np.ndarray, str]:
    """Load real OneRec Semantic IDs and ensure a 4-layer SID matrix [N, 4] (codebook 0..255)."""
    import pyarrow.parquet as pq

    ds = cluster_cfg.get("local_assets", {}).get("local_datasets", {})
    for key in ("onerec_product_sid", "onerec_video_sid"):
        p = Path(ds.get(key, ""))
        if p.exists():
            pf = pq.ParquetFile(p)
            sids_raw: List[Any] = []
            for batch in pf.iter_batches(batch_size=100000, columns=["sid"]):
                sids_raw.extend(batch.column("sid").to_pylist())
                if len(sids_raw) >= max_items:
                    sids_raw = sids_raw[:max_items]
                    break
            n = len(sids_raw)
            prefix_counts: Dict[Tuple[int, int, int], int] = defaultdict(int)
            mat = np.zeros((n, 4), dtype=np.int32)
            for i, sid in enumerate(sids_raw):
                a = int(sid[0]) % 256
                b = int(sid[1]) % 256 if len(sid) > 1 else 0
                c = int(sid[2]) % 256 if len(sid) > 2 else 0
                if len(sid) >= 4:
                    d = int(sid[3]) % 256
                else:
                    d = prefix_counts[(a, b, c)] % 256
                    prefix_counts[(a, b, c)] += 1
                mat[i] = (a, b, c, d)
            return mat, str(p)

    raise FileNotFoundError(
        "No local OneRec SID parquet found in configs/slurm_cluster.yaml; "
        "refusing to fabricate synthetic SIDs."
    )


class ANNSearchPlugin(ToolPlugin):
    """Required ToolNode: Real BM25 lexical search + metadata filter AND FAISS dense ANN
    supporting 100K-1M production-scale candidate catalogs."""

    tool_name = "ann_search"
    required = True

    def __init__(
        self,
        config: ToolNodeConfig,
        pids: List[int],
        texts: List[str],
        cats: List[int],
        catalog_source: str,
        embed_dim: int = 128,
        seed: int = 42,
    ) -> None:
        super().__init__(config)
        self.pids = pids
        self.texts = texts
        self.cats = np.asarray(cats, dtype=np.int32)
        self.catalog_source = catalog_source
        self.embed_dim = embed_dim
        self.seed = seed
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.doc_lens: np.ndarray = np.empty(0, dtype=np.float32)
        self.avg_dl: float = 1.0
        self.idf: Dict[str, float] = {}
        self.sample_queries: List[List[str]] = []
        self.faiss_index: Any = None
        self.query_vecs: np.ndarray = np.empty((0, embed_dim), dtype=np.float32)

    def setup(self) -> None:
        import faiss

        n_docs = len(self.texts)
        print(f"[ANN] Building real BM25 + FAISS-IVF indexes over {n_docs:,} real items ({self.catalog_source})...", flush=True)
        t_build = time.perf_counter()

        # 1) Build real Okapi BM25 inverted index + dense hashed-projection vectors in a single pass
        rng = np.random.default_rng(self.seed)
        n_buckets = 4096
        proj = rng.standard_normal((n_buckets, self.embed_dim)).astype(np.float32)
        vecs = np.zeros((n_docs, self.embed_dim), dtype=np.float32)

        doc_lens = np.zeros(n_docs, dtype=np.float32)
        df: Dict[str, int] = defaultdict(int)
        for doc_idx, text in enumerate(self.texts):
            toks = tokenize_text(text)
            doc_lens[doc_idx] = max(len(toks), 1)
            if toks:
                # Project up to 12 tokens into 128-d dense item embedding
                buckets = [hash(t) % n_buckets for t in toks[:12]]
                vecs[doc_idx] = proj[buckets].mean(axis=0)
            tf: Dict[str, int] = defaultdict(int)
            for t in toks[:24]:
                tf[t] += 1
            for t, cnt in tf.items():
                self.postings[t].append((doc_idx, cnt))
                df[t] += 1
            if len(self.sample_queries) < 4000 and len(toks) >= 3:
                self.sample_queries.append(toks[: min(6, len(toks))])

        self.doc_lens = doc_lens
        self.avg_dl = float(np.mean(doc_lens))
        self.idf = {
            t: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for t, freq in df.items()
        }

        # 2) Build real FAISS IVF-Flat dense ANN index (nlist scales with catalog size)
        faiss.normalize_L2(vecs)
        nlist = 1024 if n_docs >= 500000 else (512 if n_docs >= 200000 else 256)
        quantizer = faiss.IndexFlatIP(self.embed_dim)
        index = faiss.IndexIVFFlat(quantizer, self.embed_dim, nlist, faiss.METRIC_INNER_PRODUCT)
        train_n = min(n_docs, max(40000, nlist * 64))
        index.train(vecs[:train_n])
        # Add in chunks to keep memory smooth at 1M scale
        chunk = 100000
        for start in range(0, n_docs, chunk):
            index.add(vecs[start : start + chunk])
        index.nprobe = 32
        self.faiss_index = index
        self.query_vecs = vecs[: min(4000, n_docs)].copy()
        del vecs
        gc.collect()
        print(
            f"[ANN] Built {n_docs:,}-item BM25 (vocab={len(self.idf):,}) + "
            f"FAISS IVF{nlist} (nprobe={index.nprobe}) in {time.perf_counter() - t_build:.1f}s",
            flush=True,
        )
        self._is_ready = True

    def teardown(self) -> None:
        self.postings.clear()
        self.idf.clear()
        self.faiss_index = None
        self.query_vecs = np.empty((0, self.embed_dim), dtype=np.float32)
        super().teardown()
        gc.collect()

    def execute(self, request: ToolRequest) -> Dict[str, Any]:
        mode = str(request.payload.get("mode", "bm25"))
        top_k = int(request.payload.get("top_k", 100))
        q_idx = int(request.payload.get("query_idx", 0))
        cat_filter = request.payload.get("category_filter", None)

        if mode == "bm25":
            q_terms = self.sample_queries[q_idx % len(self.sample_queries)]
            scores: Dict[int, float] = defaultdict(float)
            k1, b = 1.5, 0.75
            # Realistic WAND posting depth proportional to scale (up to 25K postings/term)
            posting_cap = min(25000, max(5000, len(self.pids) // 20))
            for term in q_terms:
                idf = self.idf.get(term)
                if idf is None:
                    continue
                plist = self.postings.get(term, [])
                for doc_idx, tf in plist[:posting_cap]:
                    if cat_filter is not None and int(self.cats[doc_idx]) != int(cat_filter):
                        continue
                    denom = tf + k1 * (1.0 - b + b * float(self.doc_lens[doc_idx]) / self.avg_dl)
                    scores[doc_idx] += idf * (tf * (k1 + 1.0)) / denom
            top_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            return {
                "items": [self.pids[d] for d, _ in top_docs],
                "metadata": {"mode": "bm25", "matched": len(scores)},
            }

        qvec = self.query_vecs[q_idx % len(self.query_vecs) : (q_idx % len(self.query_vecs)) + 1]
        dists, idxs = self.faiss_index.search(qvec, top_k)
        valid = [self.pids[int(i)] for i in idxs[0] if i >= 0]
        return {
            "items": valid,
            "metadata": {"mode": "faiss_ivf", "top_score": float(dists[0][0]) if len(dists[0]) else 0.0},
        }


class DLRMModel(nn.Module):
    """Real PyTorch DLRM-style ranking network (Embeddings + Bottom MLP + Dot Interaction + Top MLP)."""

    def __init__(
        self,
        num_sparse_features: int = 12,
        vocab_size: int = 50000,
        embed_dim: int = 64,
        dense_dim: int = 16,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, embed_dim) for _ in range(num_sparse_features)]
        )
        self.bottom_mlp = nn.Sequential(
            nn.Linear(dense_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
            nn.ReLU(),
        )
        num_fields = num_sparse_features + 1
        interact_dim = (num_fields * (num_fields - 1)) // 2 + embed_dim
        self.top_mlp = nn.Sequential(
            nn.Linear(interact_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.register_buffer(
            "triu_i", torch.triu_indices(num_fields, num_fields, offset=1)[0], persistent=False
        )
        self.register_buffer(
            "triu_j", torch.triu_indices(num_fields, num_fields, offset=1)[1], persistent=False
        )

    def forward(self, dense_x: torch.Tensor, sparse_x: torch.Tensor) -> torch.Tensor:
        d_emb = self.bottom_mlp(dense_x).unsqueeze(1)
        s_embs = [emb(sparse_x[:, idx]).unsqueeze(1) for idx, emb in enumerate(self.embeddings)]
        feats = torch.cat([d_emb] + s_embs, dim=1)
        dot = torch.bmm(feats, feats.transpose(1, 2))
        inter = dot[:, self.triu_i, self.triu_j]
        top_in = torch.cat([d_emb.squeeze(1), inter], dim=1)
        return self.top_mlp(top_in).squeeze(-1)


class DLRMRankerPlugin(ToolPlugin):
    """Required ToolNode: Real GPU DLRM ranking scoring K candidates per request."""

    tool_name = "dlrm_ranker"
    required = True

    def __init__(self, config: ToolNodeConfig, dtype_name: str = "bfloat16", device: str = "cuda:0") -> None:
        super().__init__(config)
        self.dtype_name = dtype_name
        self.device = device
        self.model: Optional[DLRMModel] = None

    def setup(self) -> None:
        dtype = torch.bfloat16 if self.dtype_name == "bfloat16" else torch.float16
        model = DLRMModel().to(self.device)
        if self.device.startswith("cuda"):
            model = model.to(dtype=dtype)
        model.eval()
        self.model = model
        self._is_ready = True

    def execute(self, request: ToolRequest) -> Dict[str, Any]:
        assert self.model is not None
        batch_reqs = int(request.payload.get("batch_requests", 1))
        k_cands = int(request.payload.get("k_candidates", 100))
        n_rows = batch_reqs * k_cands
        dtype = torch.bfloat16 if self.dtype_name == "bfloat16" else torch.float16

        dense_cpu = torch.randn((n_rows, 16), dtype=dtype if self.device.startswith("cuda") else torch.float32)
        sparse_cpu = torch.randint(0, 50000, (n_rows, 12), dtype=torch.long)

        with torch.inference_mode():
            dense_dev = dense_cpu.to(self.device, non_blocking=True)
            sparse_dev = sparse_cpu.to(self.device, non_blocking=True)
            scores = self.model(dense_dev, sparse_dev).view(batch_reqs, k_cands)
            _, topk_idx = torch.topk(scores, k=min(20, k_cands), dim=-1)
            out_idx = topk_idx.cpu().tolist()
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
        return {"items": out_idx[0], "metadata": {"batch_requests": batch_reqs, "k_candidates": k_cands}}


class SIDPrefixTrie:
    """Real 4-layer Semantic-ID Prefix Trie (TIGER / OneRec constrained decoding)."""

    def __init__(self, sid_matrix: np.ndarray, sid_token_offset: int) -> None:
        self.sid_token_offset = sid_token_offset
        self.root: Dict[int, Any] = {}
        self.num_items = int(sid_matrix.shape[0])
        for row in sid_matrix:
            node = self.root
            for layer_idx in range(4):
                tok = sid_token_offset + layer_idx * 256 + int(row[layer_idx])
                nxt = node.get(tok)
                if nxt is None:
                    nxt = {}
                    node[tok] = nxt
                node = nxt

    def allowed_next_tokens(self, prefix: Sequence[int]) -> List[int]:
        node = self.root
        for tok in prefix:
            nxt = node.get(int(tok))
            if nxt is None:
                return [self.sid_token_offset]
            node = nxt
        if not node:
            return [self.sid_token_offset]
        return list(node.keys())


class GROneRecSIDPlugin(ToolPlugin):
    """Optional/Pluggable ToolNode: Real 4-layer OneRec/TIGER SID Prefix-Trie Beam Search."""

    tool_name = "gr_onerec"
    required = False

    def __init__(
        self,
        config: ToolNodeConfig,
        cluster_cfg: Dict[str, Any],
        model_name: str,
        dtype_name: str,
        device: str = "cuda:0",
        max_sid_items: int = 100000,
    ) -> None:
        super().__init__(config)
        self.cluster_cfg = cluster_cfg
        self.model_name = model_name
        self.dtype_name = dtype_name
        self.device = device
        self.max_sid_items = max_sid_items
        self.model: Any = None
        self.trie: Optional[SIDPrefixTrie] = None
        self.sid_source: str = ""
        self.vocab_size: int = 32000
        self.sid_token_offset: int = 1000

    def setup(self) -> None:
        from transformers import AutoModelForCausalLM

        sid_mat, sid_src = load_real_sid_table(self.cluster_cfg, max_items=self.max_sid_items)
        self.sid_source = sid_src

        torch_dtype = torch.bfloat16 if self.dtype_name == "bfloat16" else torch.float16
        print(f"[GR-SID] Loading backbone {self.model_name} ({self.dtype_name}) on {self.device}...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            device_map=self.device,
            trust_remote_code=True,
        )
        model.eval()
        self.model = model
        self.vocab_size = int(getattr(model.config, "vocab_size", 32000))
        self.sid_token_offset = min(1000, max(10, self.vocab_size - 2048))
        self.trie = SIDPrefixTrie(sid_mat, sid_token_offset=self.sid_token_offset)
        print(
            f"[GR-SID] Built 4-layer Prefix Trie with {self.trie.num_items:,} real SIDs from {sid_src}",
            flush=True,
        )
        self._is_ready = True

    def execute(self, request: ToolRequest) -> Dict[str, Any]:
        """Run real 4-layer Trie-constrained beam search, splitting GPU time vs Python Trie/GIL time."""
        assert self.model is not None and self.trie is not None
        beam_width = int(request.payload.get("beam_width", 16))
        prompt_len = int(request.payload.get("prompt_len", 128))
        batch_size = int(request.payload.get("batch_size", 1))

        input_ids = torch.randint(
            50, min(self.vocab_size - 100, 10000), (batch_size, prompt_len), dtype=torch.long, device=self.device
        )

        trie_py_ms = 0.0
        gpu_ms = 0.0

        with torch.inference_mode():
            t_g0 = time.perf_counter()
            out = self.model(input_ids=input_ids, use_cache=True)
            logits = out.logits[:, -1, :]
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            gpu_ms += (time.perf_counter() - t_g0) * 1000.0

            t_p0 = time.perf_counter()
            allowed_l0 = self.trie.allowed_next_tokens([])
            mask = torch.full_like(logits, float("-inf"))
            mask[:, allowed_l0] = 0.0
            log_probs = torch.log_softmax(logits + mask, dim=-1)
            k0 = min(beam_width, len(allowed_l0))
            top_scores, top_toks = torch.topk(log_probs, k=k0, dim=-1)
            beam_prefixes = [[(int(tok),) for tok in top_toks[b].tolist()] for b in range(batch_size)]
            beam_scores = top_scores
            trie_py_ms += (time.perf_counter() - t_p0) * 1000.0

            cur_tokens = input_ids.unsqueeze(1).expand(batch_size, k0, prompt_len).reshape(batch_size * k0, prompt_len)
            gen_tok_tensor = top_toks.reshape(batch_size * k0, 1)
            cur_seq = torch.cat([cur_tokens, gen_tok_tensor], dim=1)
            del out

            for _layer_step in range(1, 4):
                t_g = time.perf_counter()
                out = self.model(input_ids=cur_seq, use_cache=False)
                step_logits = out.logits[:, -1, :].view(batch_size, k0, -1)
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                gpu_ms += (time.perf_counter() - t_g) * 1000.0

                t_p = time.perf_counter()
                next_prefixes_all: List[List[Tuple[int, ...]]] = []
                next_tok_ids: List[int] = []
                next_parent_rows: List[int] = []
                new_scores_list: List[List[float]] = []

                step_logits_cpu = step_logits.float().cpu()
                beam_scores_cpu = beam_scores.float().cpu()
                for b in range(batch_size):
                    candidates: List[Tuple[float, int, Tuple[int, ...], int]] = []
                    for bm_idx, pref in enumerate(beam_prefixes[b]):
                        allowed = self.trie.allowed_next_tokens(pref)
                        sub_logits = step_logits_cpu[b, bm_idx, allowed]
                        sub_lp = torch.log_softmax(sub_logits, dim=-1)
                        base_s = float(beam_scores_cpu[b, bm_idx])
                        top_m = min(beam_width, len(allowed))
                        vals, idxs = torch.topk(sub_lp, k=top_m)
                        for v, ix in zip(vals.tolist(), idxs.tolist()):
                            tok = allowed[ix]
                            candidates.append((base_s + v, bm_idx, pref + (tok,), tok))
                    candidates.sort(key=lambda x: x[0], reverse=True)
                    chosen = candidates[:k0]
                    next_prefixes_all.append([c[2] for c in chosen])
                    new_scores_list.append([c[0] for c in chosen])
                    for c in chosen:
                        next_parent_rows.append(b * k0 + c[1])
                        next_tok_ids.append(c[3])

                beam_prefixes = next_prefixes_all
                beam_scores = torch.tensor(new_scores_list, dtype=torch.float32, device=self.device)
                parent_idx_t = torch.tensor(next_parent_rows, dtype=torch.long, device=self.device)
                next_tok_t = torch.tensor(next_tok_ids, dtype=torch.long, device=self.device).unsqueeze(1)
                cur_seq = torch.cat([cur_seq.index_select(0, parent_idx_t), next_tok_t], dim=1)
                trie_py_ms += (time.perf_counter() - t_p) * 1000.0

        return {
            "items": [list(p) for p in beam_prefixes[0]],
            "metadata": {
                "beam_width": beam_width,
                "sid_depth": 4,
                "gpu_ms": round(gpu_ms, 4),
                "trie_python_ms": round(trie_py_ms, 4),
            },
        }


def run_concurrent_benchmark(
    plugin: ToolPlugin,
    concurrency: int,
    n_requests: int,
    payload_fn,
) -> Tuple[List[float], float, List[Dict[str, Any]]]:
    """Execute real concurrent requests against a ToolPlugin and measure true E2E latency & throughput."""
    latencies: List[float] = []
    metas: List[Dict[str, Any]] = []

    def _one(i: int) -> Tuple[float, Dict[str, Any]]:
        req = ToolRequest(session_id=f"bench_{i}", turn_idx=0, payload=payload_fn(i))
        resp = plugin.invoke(req)
        return resp.latency_ms, resp.metadata

    t_start = time.perf_counter()
    if concurrency <= 1:
        for i in range(n_requests):
            lat, meta = _one(i)
            latencies.append(lat)
            metas.append(meta)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for lat, meta in pool.map(_one, range(n_requests)):
                latencies.append(lat)
                metas.append(meta)
    wall_s = max(time.perf_counter() - t_start, 1e-6)
    return latencies, n_requests / wall_s, metas


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile Pluggable RecTools (100K-1M ANN, DLRM, optional GR-SID).")
    p.add_argument("--topology", type=str, default="configs/topology_dual_mode.yaml")
    p.add_argument("--cluster-config", type=str, default="configs/slurm_cluster.yaml")
    p.add_argument("--disable-gr", action="store_true", help="Override topology to disable GR-OneRec plugin")
    p.add_argument("--gr-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", type=str, choices=["auto", "float16", "bfloat16"], default="auto")
    p.add_argument(
        "--ann-scales",
        type=str,
        default="100000,500000,1000000",
        help="Comma-separated real candidate catalog sizes (100K-1M scale).",
    )
    p.add_argument("--ann-concurrencies", type=str, default="1,4,8,16,32,64")
    p.add_argument("--dlrm-batches", type=str, default="1,4,8,16,32,64,128")
    p.add_argument("--dlrm-k-candidates", type=int, default=100)
    p.add_argument("--gr-beams", type=str, default="4,8,16,32")
    p.add_argument("--gr-concurrencies", type=str, default="1,4,8,16")
    p.add_argument("--requests-per-point", type=int, default=64)
    p.add_argument("--gr-requests-per-point", type=int, default=16)
    p.add_argument("--output-dir", type=str, default="data/profiles")
    p.add_argument("--cache-root", type=str, default="/tmp/cswjyu_recagentsim_cache")
    p.add_argument("--allow-non-slurm", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_slurm_or_explicit_override(allow_non_slurm=args.allow_non_slurm, require_gpu=True)
    configure_scratch_caches(args.cache_root)
    gpu_info = detect_gpu_info()
    dtype_name = select_torch_dtype_name(gpu_info, args.dtype)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    topology = load_topology_config(args.topology)
    cluster_cfg = load_cluster_config(args.cluster_config)
    if args.disable_gr and "gr_onerec" in topology.tool_nodes:
        topology.tool_nodes["gr_onerec"].enabled = False

    ann_scales = sorted([int(x.strip()) for x in args.ann_scales.split(",") if x.strip()])
    max_ann_scale = max(ann_scales)

    out_dir = Path(args.output_dir)
    ts = utc_now_iso()

    # 1) Profile ANN / Search across 100K-1M candidate scales
    if topology.tool_nodes["ann_search"].enabled:
        all_pids, all_texts, all_cats, src_name = load_real_item_catalog(cluster_cfg, max_items=max_ann_scale)
        print(f"[INFO] Streamed {len(all_pids):,} real items from {src_name} for scales={ann_scales}", flush=True)
        ann_rows: List[Dict[str, Any]] = []
        concs = [int(x) for x in args.ann_concurrencies.split(",") if x.strip()]

        for scale in ann_scales:
            eff_n = min(scale, len(all_pids))
            ann_plugin = ANNSearchPlugin(
                config=topology.tool_nodes["ann_search"],
                pids=all_pids[:eff_n],
                texts=all_texts[:eff_n],
                cats=all_cats[:eff_n],
                catalog_source=src_name,
            )
            ann_plugin.setup()
            for mode in ("bm25", "faiss_ivf"):
                for i in range(8):
                    ann_plugin.invoke(ToolRequest("w", 0, {"mode": mode, "query_idx": i, "top_k": 100}))
                for c in concs:
                    n_req = max(args.requests_per_point, c * 4)
                    lats, qps, _ = run_concurrent_benchmark(
                        ann_plugin,
                        concurrency=c,
                        n_requests=n_req,
                        payload_fn=lambda i, m=mode: {"mode": m, "query_idx": i, "top_k": 100},
                    )
                    s = summarize_latencies_ms(lats)
                    ann_rows.append(
                        {
                            "timestamp_utc": ts,
                            "slurm_job_id": gpu_info["slurm_job_id"],
                            "host": gpu_info["host"],
                            "gpu_name": gpu_info["gpu_name"],
                            "tool_name": "ann_search",
                            "backend": mode,
                            "catalog_source": src_name,
                            "catalog_size": eff_n,
                            "concurrency": c,
                            "achieved_qps": round(qps, 2),
                            **s,
                        }
                    )
                    print(
                        f"  [ANN:{mode:9s} N={eff_n:7,d}] conc={c:3d} -> p50={s['p50_ms']:6.2f}ms "
                        f"p90={s['p90_ms']:6.2f}ms p99={s['p99_ms']:6.2f}ms qps={qps:7.1f}",
                        flush=True,
                    )
            ann_plugin.teardown()

        del all_pids, all_texts, all_cats
        gc.collect()
        write_rows_csv(out_dir / "tool_ann_search.csv", ann_rows)
        print(f"[DONE] Wrote {len(ann_rows)} rows -> {out_dir / 'tool_ann_search.csv'}", flush=True)

    # Register GPU plugins via RecToolRegistry
    registry = RecToolRegistry()
    registry.register_factory(
        "dlrm_ranker",
        lambda cfg: DLRMRankerPlugin(cfg, dtype_name=dtype_name, device=device),
    )
    registry.register_factory(
        "gr_onerec",
        lambda cfg: GROneRecSIDPlugin(
            cfg,
            cluster_cfg=cluster_cfg,
            model_name=args.gr_model,
            dtype_name=dtype_name,
            device=device,
        ),
    )
    registry.build_from_topology(topology, only_enabled=False)
    print(f"[INFO] GPU Tool Registry: {registry.list_tools()}", flush=True)

    # 2) Profile DLRM Ranker on GPU
    if registry.is_enabled("dlrm_ranker"):
        dlrm_plugin: DLRMRankerPlugin = registry.get("dlrm_ranker")  # type: ignore[assignment]
        dlrm_plugin.setup()
        dlrm_rows: List[Dict[str, Any]] = []
        batches = [int(x) for x in args.dlrm_batches.split(",") if x.strip()]
        for _ in range(5):
            dlrm_plugin.invoke(ToolRequest("w", 0, {"batch_requests": 4, "k_candidates": args.dlrm_k_candidates}))
        for bs in batches:
            lats: List[float] = []
            t0 = time.perf_counter()
            n_iters = max(20, args.requests_per_point // 2)
            for i in range(n_iters):
                resp = dlrm_plugin.invoke(
                    ToolRequest(f"dlrm_{i}", 0, {"batch_requests": bs, "k_candidates": args.dlrm_k_candidates})
                )
                lats.append(resp.latency_ms)
            wall_s = max(time.perf_counter() - t0, 1e-6)
            s = summarize_latencies_ms(lats)
            req_qps = (n_iters * bs) / wall_s
            dlrm_rows.append(
                {
                    "timestamp_utc": ts,
                    "slurm_job_id": gpu_info["slurm_job_id"],
                    "host": gpu_info["host"],
                    "gpu_name": gpu_info["gpu_name"],
                    "dtype": dtype_name,
                    "tool_name": "dlrm_ranker",
                    "batch_requests": bs,
                    "k_candidates": args.dlrm_k_candidates,
                    "achieved_req_qps": round(req_qps, 2),
                    **s,
                }
            )
            print(
                f"  [DLRM] bs={bs:3d} K={args.dlrm_k_candidates} -> p50={s['p50_ms']:6.2f}ms "
                f"p99={s['p99_ms']:6.2f}ms req_qps={req_qps:8.1f}",
                flush=True,
            )
        write_rows_csv(out_dir / "tool_dlrm_ranker.csv", dlrm_rows)
        print(f"[DONE] Wrote {len(dlrm_rows)} rows -> {out_dir / 'tool_dlrm_ranker.csv'}", flush=True)

    # 3) Profile Optional GR (OneRec/SID) 4-layer Prefix-Trie Beam Search
    if registry.is_enabled("gr_onerec"):
        gr_plugin: GROneRecSIDPlugin = registry.get("gr_onerec")  # type: ignore[assignment]
        gr_plugin.setup()
        gr_rows: List[Dict[str, Any]] = []
        beams = [int(x) for x in args.gr_beams.split(",") if x.strip()]
        concs = [int(x) for x in args.gr_concurrencies.split(",") if x.strip()]

        for _ in range(2):
            gr_plugin.invoke(ToolRequest("w", 0, {"beam_width": 4, "prompt_len": 128, "batch_size": 1}))

        for bw in beams:
            for c in concs:
                n_req = max(args.gr_requests_per_point, c * 2)
                lats, qps, metas = run_concurrent_benchmark(
                    gr_plugin,
                    concurrency=c,
                    n_requests=n_req,
                    payload_fn=lambda i, b=bw: {"beam_width": b, "prompt_len": 128, "batch_size": 1},
                )
                s = summarize_latencies_ms(lats)
                gpu_s = summarize_latencies_ms([m["gpu_ms"] for m in metas])
                py_s = summarize_latencies_ms([m["trie_python_ms"] for m in metas])
                gr_rows.append(
                    {
                        "timestamp_utc": ts,
                        "slurm_job_id": gpu_info["slurm_job_id"],
                        "host": gpu_info["host"],
                        "gpu_name": gpu_info["gpu_name"],
                        "dtype": dtype_name,
                        "tool_name": "gr_onerec",
                        "model_name": args.gr_model,
                        "sid_source": Path(gr_plugin.sid_source).name,
                        "sid_depth": 4,
                        "beam_width": bw,
                        "concurrency": c,
                        "achieved_qps": round(qps, 2),
                        "gpu_p50_ms": gpu_s["p50_ms"],
                        "gpu_p99_ms": gpu_s["p99_ms"],
                        "trie_python_p50_ms": py_s["p50_ms"],
                        "trie_python_p99_ms": py_s["p99_ms"],
                        "python_gil_share_pct": round(100.0 * py_s["p50_ms"] / max(s["p50_ms"], 1e-6), 2),
                        **s,
                    }
                )
                print(
                    f"  [GR-SID] beam={bw:2d} conc={c:2d} -> e2e_p50={s['p50_ms']:7.2f}ms "
                    f"(gpu={gpu_s['p50_ms']:6.2f}ms, trie_py={py_s['p50_ms']:6.2f}ms) qps={qps:6.2f}",
                    flush=True,
                )
        write_rows_csv(out_dir / "tool_gr_onerec_sid.csv", gr_rows)
        print(f"[DONE] Wrote {len(gr_rows)} rows -> {out_dir / 'tool_gr_onerec_sid.csv'}", flush=True)
    else:
        print("[INFO] gr_onerec plugin is DISABLED in topology; skipping GR-SID profiling.", flush=True)

    registry.teardown_all()


if __name__ == "__main__":
    main()
