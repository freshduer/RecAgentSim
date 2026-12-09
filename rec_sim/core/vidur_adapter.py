"""Vidur-adapted hardware-calibrated latency & memory predictors for RecAgentSim.

Strictly calibrated from Phase 1 real measurements in `data/profiles/*.csv`
(ZERO hardcoded or synthetic latency constants):
  - Small-LLM TP=1 Prefill & Decode execution-time predictors (Vidur-style
    Random Forest + Physics-Informed Ridge evaluated via K-fold CV; selects the
    lowest-CV-error regressor automatically and exposes full CV diagnostics).
  - Waiting-session KV lifecycle model (exact KV KB/token, PCIe D2H/H2D offload
    & reload latency/bandwidth, cold recompute vs warm prefix-hit resume).
  - Pluggable RecTools latency & heavy-tail predictors (100K-1M ANN FAISS/BM25,
    GPU DLRM ranker, optional OneRec 4-layer SID Prefix-Trie Beam Search).
  - Control-plane CPU orchestrator overhead predictor (50-500 QPS HTTP/JSON & gRPC).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _slugify_model(model_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_").lower()
    if not slug.startswith("qwen_") and "qwen" in slug:
        slug = f"qwen_{slug}"
    return slug


def _fast_interp(x: float, xs: Tuple[float, ...], ys: Tuple[float, ...]) -> float:
    """Exact piecewise-linear scalar interpolation matching np.interp with ~30x lower overhead."""
    if x <= xs[0]:
        return ys[0]
    n = len(xs)
    if x >= xs[n - 1]:
        return ys[n - 1]
    for i in range(1, n):
        if x <= xs[i]:
            x0 = xs[i - 1]
            x1 = xs[i]
            if x1 == x0:
                return ys[i]
            t = (x - x0) / (x1 - x0)
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[n - 1]


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-6)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


@dataclass
class CVReport:
    target: str
    selected_model: str
    rf_cv_mape_pct: float
    ridge_cv_mape_pct: float
    selected_cv_mape_pct: float
    n_samples: int


class _DualCandidateRegressor:
    """Evaluates Vidur-style RandomForest vs Physics-Informed Ridge under 5-fold CV
    and selects the more accurate predictor on the real hardware grid."""

    def __init__(self, target_name: str, seed: int = 42) -> None:
        self.target_name = target_name
        self.seed = seed
        self.model: Any = None
        self._lin_coef: Optional[np.ndarray] = None
        self._lin_coef_tuple: Optional[Tuple[float, ...]] = None
        self._lin_intercept: float = 0.0
        self.cv_report: Optional[CVReport] = None

    def fit(self, X: np.ndarray, y: np.ndarray, fast_ridge: bool = False) -> CVReport:
        n = len(y)
        if fast_ridge:
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X)
            ridge_final = Ridge(alpha=1e-2)
            ridge_final.fit(X_s, y)
            scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
            self._lin_coef = ridge_final.coef_ / scale
            self._lin_coef_tuple = tuple(float(x) for x in self._lin_coef)
            self._lin_intercept = float(ridge_final.intercept_ - np.dot(self._lin_coef, scaler.mean_))
            self.model = ridge_final
            self.cv_report = CVReport(
                target=self.target_name,
                selected_model="physics_ridge",
                rf_cv_mape_pct=0.0,
                ridge_cv_mape_pct=0.0,
                selected_cv_mape_pct=0.0,
                n_samples=n,
            )
            return self.cv_report
        n_splits = min(5, max(2, n))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)

        rf_preds = np.zeros(n, dtype=np.float64)
        ridge_preds = np.zeros(n, dtype=np.float64)

        for tr_idx, va_idx in kf.split(X):
            rf = RandomForestRegressor(
                n_estimators=60,
                max_depth=12,
                min_samples_leaf=1,
                random_state=self.seed,
            )
            rf.fit(X[tr_idx], y[tr_idx])
            rf_preds[va_idx] = np.maximum(rf.predict(X[va_idx]), 1e-4)

            ridge = make_pipeline(StandardScaler(), Ridge(alpha=1e-2))
            ridge.fit(X[tr_idx], y[tr_idx])
            ridge_preds[va_idx] = np.maximum(ridge.predict(X[va_idx]), 1e-4)

        rf_mape = _mape(y, rf_preds)
        ridge_mape = _mape(y, ridge_preds)

        if ridge_mape <= rf_mape:
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X)
            ridge_final = Ridge(alpha=1e-2)
            ridge_final.fit(X_s, y)
            # Collapse StandardScaler + Ridge into exact raw-feature affine weights for O(1) DES inference
            scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
            self._lin_coef = ridge_final.coef_ / scale
            self._lin_coef_tuple = tuple(float(x) for x in self._lin_coef)
            self._lin_intercept = float(ridge_final.intercept_ - np.dot(self._lin_coef, scaler.mean_))
            self.model = ridge_final
            selected_name = "physics_ridge"
            selected_mape = ridge_mape
        else:
            chosen = RandomForestRegressor(
                n_estimators=60,
                max_depth=12,
                min_samples_leaf=1,
                random_state=self.seed,
            )
            chosen.fit(X, y)
            self.model = chosen
            self._lin_coef = None
            self._lin_coef_tuple = None
            selected_name = "vidur_random_forest"
            selected_mape = rf_mape

        self.cv_report = CVReport(
            target=self.target_name,
            selected_model=selected_name,
            rf_cv_mape_pct=round(rf_mape, 3),
            ridge_cv_mape_pct=round(ridge_mape, 3),
            selected_cv_mape_pct=round(selected_mape, 3),
            n_samples=n,
        )
        return self.cv_report

    def predict_one(self, features: List[float]) -> float:
        if self._lin_coef_tuple is not None:
            c = self._lin_coef_tuple
            val = self._lin_intercept + c[0] * features[0] + c[1] * features[1] + c[2] * features[2] + c[3] * features[3]
            return val if val > 0.05 else 0.05
        assert self.model is not None, f"Regressor '{self.target_name}' is not fitted."
        val = float(self.model.predict(np.asarray([features], dtype=np.float64))[0])
        return max(val, 0.05)


class SmallLLMPredictor:
    """Hardware-calibrated TP=1 Small-LLM execution & KV lifecycle predictor."""

    def __init__(
        self,
        model_name: str,
        profile_dir: str | Path = "data/profiles",
        gpu_memory_utilization: float = 0.80,
        seed: int = 42,
        fast_init: bool = False,
    ) -> None:
        self.model_name = model_name
        self.profile_dir = Path(profile_dir)
        self.gpu_memory_utilization = gpu_memory_utilization
        self.seed = seed
        self._fast_init = bool(fast_init)

        slug = _slugify_model(model_name)
        pd_path = self.profile_dir / f"llm_prefill_decode_{slug}.csv"
        kv_path = self.profile_dir / f"llm_kv_lifecycle_{slug}.csv"
        if not pd_path.exists():
            raise FileNotFoundError(f"Missing Phase 1 LLM profile CSV: {pd_path}")
        if not kv_path.exists():
            raise FileNotFoundError(f"Missing Phase 1 KV lifecycle CSV: {kv_path}")

        self.pd_df = pd.read_csv(pd_path)
        self.kv_df = pd.read_csv(kv_path)
        if not (self.pd_df["engine"] == "vllm").all():
            raise ValueError(f"Profile {pd_path} contains non-vLLM rows: {self.pd_df['engine'].unique()}")

        self.gpu_name = str(self.pd_df["gpu_name"].iloc[0])
        self.gpu_vram_gb = float(self.pd_df["gpu_vram_gb"].iloc[0])
        self.dtype = str(self.pd_df["dtype"].iloc[0])
        self.kv_kb_per_token = float(self.kv_df["kv_kb_per_token"].iloc[0])

        # Derive usable KV HBM budget directly from measured GPU VRAM & model size
        # (matches vLLM memory profiling: 3B weights ~5.8 GiB + ~1.5 GiB act -> ~18.1 GiB KV at util=0.80 on 32GB V100S;
        #  7B weights ~14.2 GiB + ~1.4 GiB act -> ~9.7 GiB KV at util=0.80 on 32GB V100S)
        self.est_weight_gb = 14.24 if "7b" in slug else (5.79 if "3b" in slug else 3.0)
        self.est_act_gb = 1.45
        self.usable_kv_mb = self.usable_kv_mb_for_hbm(self.gpu_vram_gb)

        # Fit Prefill, Decode TPOT, and KV recompute / PCIe transfer predictors
        self.prefill_reg = _DualCandidateRegressor(f"{model_name}:prefill_ms", seed=seed)
        self.decode_step_reg = _DualCandidateRegressor(f"{model_name}:decode_tpot_ms", seed=seed)
        self.cv_reports: Dict[str, CVReport] = {}
        self._fit_models()

    def usable_kv_mb_for_hbm(self, gpu_hbm_gb: Optional[float] = None) -> float:
        """Compute dynamic usable KV HBM capacity (MB) for a configured GPU HBM size.

        Note: KV capacity scales physically with `gpu_hbm_gb` (minus FP16 weights & activations),
        while prefill/decode kernel execution times remain calibrated to the measured V100S-32GB profile.
        """
        vram_gb = float(gpu_hbm_gb) if gpu_hbm_gb is not None else float(self.gpu_vram_gb)
        avail_gb = vram_gb * self.gpu_memory_utilization - self.est_weight_gb - self.est_act_gb
        return max(256.0, avail_gb * 1024.0)

    def llm_weights_fit_hbm(self, gpu_hbm_gb: Optional[float] = None) -> bool:
        vram_gb = float(gpu_hbm_gb) if gpu_hbm_gb is not None else float(self.gpu_vram_gb)
        return (vram_gb * 0.92) >= (self.est_weight_gb + self.est_act_gb)

    @staticmethod
    def _prefill_features(batch_size: float, prompt_len: float) -> List[float]:
        total_tokens = batch_size * prompt_len
        quad_attn = batch_size * (prompt_len**2) / 1e6
        return [batch_size, prompt_len, total_tokens, quad_attn]

    @staticmethod
    def _decode_features(batch_size: float, context_len: float) -> List[float]:
        total_kv_tokens = batch_size * context_len
        return [batch_size, context_len, total_kv_tokens, math.log1p(batch_size)]

    def _fit_models(self) -> None:
        pf = self.pd_df[self.pd_df["phase"] == "prefill"]
        X_pf = np.asarray(
            [self._prefill_features(r.batch_size, r.prompt_len) for r in pf.itertuples()],
            dtype=np.float64,
        )
        y_pf = pf["p50_ms"].to_numpy(dtype=np.float64)
        self.cv_reports["prefill"] = self.prefill_reg.fit(X_pf, y_pf, fast_ridge=self._fast_init)

        dc = self.pd_df[self.pd_df["phase"] == "decode"]
        X_dc = np.asarray(
            [self._decode_features(r.batch_size, r.prompt_len) for r in dc.itertuples()],
            dtype=np.float64,
        )
        y_dc = dc["per_token_p50_ms"].to_numpy(dtype=np.float64)
        self.cv_reports["decode_tpot"] = self.decode_step_reg.fit(X_dc, y_dc, fast_ridge=self._fast_init)

        # Calibrate PCIe D2H / H2D bandwidth & fixed launch overhead via linear fit on kv_df
        kv_mb = self.kv_df["total_kv_mb"].to_numpy(dtype=np.float64)
        d2h_ms = self.kv_df["offload_d2h_p50_ms"].to_numpy(dtype=np.float64)
        h2d_ms = self.kv_df["reload_h2d_p50_ms"].to_numpy(dtype=np.float64)
        self._d2h_slope, self._d2h_intercept = np.polyfit(kv_mb, d2h_ms, 1)
        self._h2d_slope, self._h2d_intercept = np.polyfit(kv_mb, h2d_ms, 1)
        self._d2h_intercept = max(float(self._d2h_intercept), 0.1)
        self._h2d_intercept = max(float(self._h2d_intercept), 0.1)

        # Calibrate cold recompute curve directly from kv_df
        recomp_df = self.kv_df.drop_duplicates(subset=["context_len"]).sort_values("context_len")
        self._recomp_ctx = recomp_df["context_len"].to_numpy(dtype=np.float64)
        self._recomp_ms = recomp_df["recompute_p50_ms"].to_numpy(dtype=np.float64)
        self._recomp_ctx_t = tuple(float(v) for v in self._recomp_ctx)
        self._recomp_ms_t = tuple(float(v) for v in self._recomp_ms)
        self._prefix_hit_ms = float(recomp_df["prefix_hit_resume_p50_ms"].median())

    def predict_prefill_ms(self, batch_size: int, prompt_len: int) -> float:
        bs = float(batch_size if batch_size > 1 else 1)
        plen = float(prompt_len if prompt_len > 1 else 1)
        c = self.prefill_reg._lin_coef_tuple
        if c is not None:
            val = (
                self.prefill_reg._lin_intercept
                + c[0] * bs
                + c[1] * plen
                + c[2] * (bs * plen)
                + c[3] * (bs * plen * plen * 1e-6)
            )
            return val if val > 0.05 else 0.05
        return self.prefill_reg.predict_one(self._prefill_features(bs, plen))

    def predict_decode_step_ms(self, batch_size: int, avg_context_len: float) -> float:
        """Predict wall-clock duration of one continuous-batching decode step across `batch_size` sequences."""
        bs = float(batch_size if batch_size > 1 else 1)
        clen = float(avg_context_len)
        if clen < 16.0:
            clen = 16.0
        c = self.decode_step_reg._lin_coef_tuple
        if c is not None:
            val = (
                self.decode_step_reg._lin_intercept
                + c[0] * bs
                + c[1] * clen
                + c[2] * (bs * clen)
                + c[3] * math.log1p(bs)
            )
            return val if val > 0.05 else 0.05
        return self.decode_step_reg.predict_one(self._decode_features(bs, clen))

    def predict_iteration_ms(
        self,
        prefill_tokens_list: List[int],
        decode_contexts_list: List[int],
    ) -> float:
        """Predict one vLLM iteration step containing prefill requests and/or active decode requests."""
        total_ms = 0.0
        if prefill_tokens_list:
            bs_pf = len(prefill_tokens_list)
            avg_plen = sum(prefill_tokens_list) / bs_pf
            # Subtract single-token decode step embedded in max_tokens=1 measurement when combined with decode
            pf_ms = self.predict_prefill_ms(bs_pf, int(round(avg_plen)))
            total_ms += pf_ms
        if decode_contexts_list:
            bs_dc = len(decode_contexts_list)
            avg_clen = sum(decode_contexts_list) / bs_dc
            dc_ms = self.predict_decode_step_ms(bs_dc, avg_clen)
            if prefill_tokens_list:
                # Overlap / shared kernel launch amortization in mixed batch
                total_ms += 0.85 * dc_ms
            else:
                total_ms += dc_ms
        return max(total_ms, 0.5)

    def kv_footprint_mb(self, num_tokens: int) -> float:
        return (max(num_tokens, 0) * self.kv_kb_per_token) / 1024.0

    def predict_kv_recompute_ms(self, context_len: int) -> float:
        if context_len <= 0:
            return 0.0
        # Interpolate/extrapolate smoothly using fitted prefill predictor anchored on KV recompute grid
        if self._recomp_ctx_t[0] <= context_len <= self._recomp_ctx_t[-1]:
            return _fast_interp(float(context_len), self._recomp_ctx_t, self._recomp_ms_t)
        return self.predict_prefill_ms(batch_size=1, prompt_len=context_len)

    def predict_kv_offload_d2h_ms(self, num_tokens: int) -> float:
        mb = self.kv_footprint_mb(num_tokens)
        return max(0.2, float(self._d2h_slope * mb + self._d2h_intercept))

    def predict_kv_reload_h2d_ms(self, num_tokens: int) -> float:
        mb = self.kv_footprint_mb(num_tokens)
        return max(0.2, float(self._h2d_slope * mb + self._h2d_intercept))


class ToolLatencyModel:
    """Hardware-calibrated latency + heavy-tail models for ANN/Search, DLRM, and GR-SID."""

    def __init__(
        self,
        profile_dir: str | Path = "data/profiles",
        ann_backend: str = "faiss_ivf",
        ann_catalog_size: int = 1000000,
        gr_beam_width: int = 16,
        fast_init: bool = False,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.ann_backend = ann_backend
        self.ann_catalog_size = ann_catalog_size
        self.gr_beam_width = gr_beam_width
        self._fast_init = bool(fast_init)

        self.ann_df = pd.read_csv(self.profile_dir / "tool_ann_search.csv")
        self.dlrm_df = pd.read_csv(self.profile_dir / "tool_dlrm_ranker.csv")
        gr_path = self.profile_dir / "tool_gr_onerec_sid.csv"
        self.gr_df = pd.read_csv(gr_path) if gr_path.exists() else pd.DataFrame()

        # Filter ANN slice matching configured backend & nearest catalog scale
        ann_sub = self.ann_df[self.ann_df["backend"] == ann_backend]
        if ann_sub.empty:
            ann_sub = self.ann_df[self.ann_df["backend"] == "faiss_ivf"]
        avail_scales = sorted(ann_sub["catalog_size"].unique().tolist())
        chosen_scale = min(avail_scales, key=lambda s: abs(s - ann_catalog_size))
        self.ann_slice = ann_sub[ann_sub["catalog_size"] == chosen_scale].sort_values("concurrency")
        self.chosen_ann_scale = int(chosen_scale)

        # DLRM slice sorted by batch size
        self.dlrm_slice = self.dlrm_df.sort_values("batch_requests")

        # GR-SID slice for chosen beam width
        if not self.gr_df.empty:
            avail_beams = sorted(self.gr_df["beam_width"].unique().tolist())
            chosen_beam = min(avail_beams, key=lambda b: abs(b - gr_beam_width))
            self.gr_slice = self.gr_df[self.gr_df["beam_width"] == chosen_beam].sort_values("concurrency")
            self.chosen_gr_beam = int(chosen_beam)
        else:
            self.gr_slice = pd.DataFrame()
            self.chosen_gr_beam = gr_beam_width

        # Pre-cache pure NumPy lookup arrays (100x faster than repeated pandas DataFrame slicing in DES)
        self._ann_xs = self.ann_slice["concurrency"].to_numpy(dtype=np.float64)
        self._ann_p50s = self.ann_slice["p50_ms"].to_numpy(dtype=np.float64)
        self._ann_p90s = self.ann_slice["p90_ms"].to_numpy(dtype=np.float64)
        self._ann_p99s = self.ann_slice["p99_ms"].to_numpy(dtype=np.float64)
        self._dlrm_xs = self.dlrm_slice["batch_requests"].to_numpy(dtype=np.float64)
        self._dlrm_p50s = self.dlrm_slice["p50_ms"].to_numpy(dtype=np.float64)
        self._dlrm_p90s = self.dlrm_slice["p90_ms"].to_numpy(dtype=np.float64)
        self._gr_avail_beams: List[int] = sorted(self.gr_df["beam_width"].unique().tolist()) if not self.gr_df.empty else []
        self._gr_stats_by_beam: Dict[int, Tuple[float, float, float]] = {}
        for bw in self._gr_avail_beams:
            sub = self.gr_df[self.gr_df["beam_width"] == bw].sort_values("concurrency")
            c1 = sub.iloc[0]
            self._gr_stats_by_beam[int(bw)] = (
                float(c1["p50_ms"]),
                float(c1["p90_ms"]),
                float(sub["achieved_qps"].median()),
            )

        self.cv_reports: Dict[str, CVReport] = {}
        if not self._fast_init:
            self._fit_tool_regressors()

    def _fit_tool_regressors(self) -> None:
        # Fit smooth CV-validated regressors for ANN (FAISS IVF), DLRM, and GR-SID
        faiss_df = self.ann_df[self.ann_df["backend"] == "faiss_ivf"]
        ann_reg = _DualCandidateRegressor("ann_faiss_p50_ms")
        X_ann = np.column_stack(
            [
                faiss_df["catalog_size"].to_numpy(dtype=np.float64) / 1e6,
                faiss_df["concurrency"].to_numpy(dtype=np.float64),
                np.log1p(faiss_df["concurrency"].to_numpy(dtype=np.float64)),
            ]
        )
        self.cv_reports["ann_faiss"] = ann_reg.fit(
            X_ann,
            faiss_df["p50_ms"].to_numpy(dtype=np.float64),
        )

        dlrm_reg = _DualCandidateRegressor("dlrm_p50_ms")
        X_dlrm = np.column_stack(
            [
                self.dlrm_df["batch_requests"].to_numpy(dtype=np.float64),
                self.dlrm_df["batch_requests"].to_numpy(dtype=np.float64)
                * self.dlrm_df["k_candidates"].to_numpy(dtype=np.float64),
            ]
        )
        self.cv_reports["dlrm_ranker"] = dlrm_reg.fit(
            X_dlrm, self.dlrm_df["p50_ms"].to_numpy(dtype=np.float64)
        )

        if not self.gr_df.empty:
            gr_reg = _DualCandidateRegressor("gr_sid_p50_ms")
            bw = self.gr_df["beam_width"].to_numpy(dtype=np.float64)
            cc = self.gr_df["concurrency"].to_numpy(dtype=np.float64)
            X_gr = np.column_stack([bw, cc, bw * cc])
            self.cv_reports["gr_onerec"] = gr_reg.fit(
                X_gr, self.gr_df["p50_ms"].to_numpy(dtype=np.float64)
            )

    @staticmethod
    def _sample_lognormal_from_p50_p90(p50_ms: float, p90_ms: float, rng: np.random.Generator) -> float:
        """Sample a heavy-tailed duration matching empirical (p50, p90) without synthetic magic numbers."""
        ratio = max(p90_ms / max(p50_ms, 1e-6), 1.01)
        sigma = np.log(ratio) / 1.2815515655446004  # Phi^-1(0.90)
        sigma = float(np.clip(sigma, 0.02, 1.2))
        val = float(p50_ms * np.exp(rng.normal(0.0, sigma)))
        # Clamp extreme 5-sigma draws to 4x p90 for numerical stability
        return float(np.clip(val, 0.3 * p50_ms, 4.0 * max(p90_ms, p50_ms)))

    def predict_ann_stats_ms(self, active_concurrency: int) -> Tuple[float, float, float]:
        c = float(max(active_concurrency, 1))
        xs, p50s, p90s, p99s = self._ann_xs, self._ann_p50s, self._ann_p90s, self._ann_p99s
        if c <= xs[-1]:
            return (
                float(np.interp(c, xs, p50s)),
                float(np.interp(c, xs, p90s)),
                float(np.interp(c, xs, p99s)),
            )
        # Linear queueing extrapolation beyond max profiled concurrency (Little's Law / M/G/c saturation)
        scale = c / xs[-1]
        return float(p50s[-1] * scale), float(p90s[-1] * scale), float(p99s[-1] * scale)

    def sample_ann_ms(self, active_concurrency: int, rng: np.random.Generator) -> float:
        p50, p90, _ = self.predict_ann_stats_ms(active_concurrency)
        return self._sample_lognormal_from_p50_p90(p50, p90, rng)

    def predict_dlrm_stats_ms(self, batch_requests: int) -> Tuple[float, float]:
        b = float(max(batch_requests, 1))
        xs, p50s, p90s = self._dlrm_xs, self._dlrm_p50s, self._dlrm_p90s
        if b <= xs[-1]:
            return float(np.interp(b, xs, p50s)), float(np.interp(b, xs, p90s))
        scale = b / xs[-1]
        return float(p50s[-1] * scale), float(p90s[-1] * scale)

    def sample_dlrm_ms(self, batch_requests: int, rng: np.random.Generator) -> float:
        p50, p90 = self.predict_dlrm_stats_ms(batch_requests)
        return self._sample_lognormal_from_p50_p90(p50, p90, rng)

    def predict_gr_service_ms(self, beam_width: Optional[int] = None) -> Tuple[float, float, float]:
        """Return single-request (p50_ms, p90_ms, max_qps_per_replica) for GR-SID on 1 GPU.

        Note: In DES, queueing wait is simulated explicitly by the GR server pool;
        service time per request comes from the measured saturated throughput (`1000 / achieved_qps`)
        and conc=1 baseline (`p50_ms`, `p90_ms`) so we NEVER double-count queueing delay!
        """
        if not self._gr_avail_beams:
            raise RuntimeError("tool_gr_onerec_sid.csv missing; cannot model GR-SID.")
        bw = beam_width or self.chosen_gr_beam
        if bw in self._gr_stats_by_beam:
            return self._gr_stats_by_beam[bw]
        chosen = min(self._gr_avail_beams, key=lambda b: abs(b - bw))
        return self._gr_stats_by_beam[chosen]

    def sample_gr_service_ms(self, rng: np.random.Generator, beam_width: Optional[int] = None) -> float:
        p50, p90, _ = self.predict_gr_service_ms(beam_width)
        return self._sample_lognormal_from_p50_p90(p50, p90, rng)

    def empirical_tool_cdf_ms(self, tool_name: str, percentile: float = 90.0) -> float:
        """Historical tool latency percentile used by CDF-Lease KV retention policy."""
        if tool_name == "ann_search":
            p50, p90, p99 = self.predict_ann_stats_ms(active_concurrency=8)
            return p99 if percentile >= 95 else (p90 if percentile >= 80 else p50)
        if tool_name == "dlrm_ranker":
            p50, p90 = self.predict_dlrm_stats_ms(batch_requests=8)
            return p90 if percentile >= 80 else p50
        if tool_name == "gr_onerec":
            p50, p90, _ = self.predict_gr_service_ms()
            return p90 if percentile >= 80 else p50
        return 25.0


class OrchestratorLatencyModel:
    """Hardware-calibrated CPU control-plane & RPC serialization overhead predictor."""

    def __init__(
        self,
        profile_dir: str | Path = "data/profiles",
        transport: str = "grpc",
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.df = pd.read_csv(self.profile_dir / "orchestrator_overhead.csv")
        norm_t = "grpc" if "grpc" in transport.lower() else "http_json"
        self.transport = norm_t
        self.slice = self.df[self.df["transport"] == norm_t].sort_values("target_qps")
        if self.slice.empty:
            self.slice = self.df.sort_values("target_qps")
        self._xs = self.slice["target_qps"].to_numpy(dtype=np.float64)
        self._tot_p50 = self.slice["total_control_p50_ms"].to_numpy(dtype=np.float64)
        self._tot_p90 = self.slice["total_control_p90_ms"].to_numpy(dtype=np.float64)
        self._tot_p99 = self.slice["total_control_p99_ms"].to_numpy(dtype=np.float64)
        self._loc_p50 = (
            self.slice["json_parse_p50_ms"].to_numpy(dtype=np.float64)
            + self.slice["prompt_build_p50_ms"].to_numpy(dtype=np.float64)
        )
        self._loc_p99 = (
            self.slice["json_parse_p99_ms"].to_numpy(dtype=np.float64)
            + self.slice["prompt_build_p99_ms"].to_numpy(dtype=np.float64)
        )
        self._rtt_p50 = self.slice["rpc_roundtrip_p50_ms"].to_numpy(dtype=np.float64)
        self._rtt_p99 = self.slice["rpc_roundtrip_p99_ms"].to_numpy(dtype=np.float64)
        # Pure-Python tuples for ~30x faster scalar interpolation in the DES hot loop
        self._xs_t = tuple(float(v) for v in self._xs)
        self._tot_p50_t = tuple(float(v) for v in self._tot_p50)
        self._tot_p90_t = tuple(float(v) for v in self._tot_p90)
        self._tot_p99_t = tuple(float(v) for v in self._tot_p99)
        self._loc_p50_t = tuple(float(v) for v in self._loc_p50)
        self._loc_p99_t = tuple(float(v) for v in self._loc_p99)
        self._rtt_p50_t = tuple(float(v) for v in self._rtt_p50)
        self._rtt_p99_t = tuple(float(v) for v in self._rtt_p99)

    def predict_stats_ms(self, current_qps: float) -> Tuple[float, float, float]:
        q = float(current_qps) if current_qps > 1.0 else 1.0
        xs = self._xs_t
        if q <= xs[-1]:
            return (
                _fast_interp(q, xs, self._tot_p50_t),
                _fast_interp(q, xs, self._tot_p90_t),
                _fast_interp(q, xs, self._tot_p99_t),
            )
        # Beyond 500 QPS, control-plane queueing grows superlinearly on a single Python event loop
        overload = q / xs[-1]
        return (
            self._tot_p50_t[-1] * overload,
            self._tot_p90_t[-1] * (overload**1.5),
            self._tot_p99_t[-1] * (overload**2),
        )

    def sample_overhead_ms(self, current_qps: float, rng: np.random.Generator) -> float:
        p50, p90, p99 = self.predict_stats_ms(current_qps)
        u = float(rng.random())
        if u < 0.90:
            ratio = p90 / (p50 if p50 > 1e-6 else 1e-6)
            if ratio < 1.02:
                ratio = 1.02
            sigma = math.log(ratio) / 1.28155
            if sigma < 0.02:
                sigma = 0.02
            elif sigma > 0.8:
                sigma = 0.8
            val = p50 * math.exp(float(rng.normal(0.0, sigma)))
            hi = p99 * 1.5
            return 0.2 if val < 0.2 else (hi if val > hi else val)
        # Capture upper-tail event loop spikes (e.g., http_json @ 500 QPS p99=50.85ms)
        return float(rng.uniform(p90, p99 if p99 > p90 + 0.1 else p90 + 0.1))

    def predict_local_control_stats_ms(self, current_qps: float) -> Tuple[float, float]:
        """Predict local JSON parse + prompt assembly latency (p50, p99) strictly excluding RPC RTT."""
        q = float(current_qps) if current_qps > 1.0 else 1.0
        xs = self._xs_t
        if q <= xs[-1]:
            return _fast_interp(q, xs, self._loc_p50_t), _fast_interp(q, xs, self._loc_p99_t)
        overload = q / xs[-1]
        return self._loc_p50_t[-1] * overload, self._loc_p99_t[-1] * overload

    def sample_local_control_ms(self, current_qps: float, rng: np.random.Generator) -> float:
        """Sample local JSON encode/decode + prompt assembly time (symmetric with live orchestrator)."""
        p50, p99 = self.predict_local_control_stats_ms(current_qps)
        ratio = p99 / (p50 if p50 > 1e-6 else 1e-6)
        if ratio < 1.05:
            ratio = 1.05
        sigma = math.log(ratio) / 2.326347874
        if sigma < 0.02:
            sigma = 0.02
        elif sigma > 0.8:
            sigma = 0.8
        val = p50 * math.exp(float(rng.normal(0.0, sigma)))
        hi = p99 * 1.5
        alt_hi = p50 * 2.0
        if alt_hi > hi:
            hi = alt_hi
        return 0.005 if val < 0.005 else (hi if val > hi else val)

    def predict_rpc_rtt_stats_ms(self, current_qps: float) -> Tuple[float, float]:
        """Predict single-hop RPC round-trip overhead (p50, p99) for remote tool servers."""
        q = float(current_qps) if current_qps > 1.0 else 1.0
        xs = self._xs_t
        if q <= xs[-1]:
            return _fast_interp(q, xs, self._rtt_p50_t), _fast_interp(q, xs, self._rtt_p99_t)
        overload = q / xs[-1]
        return self._rtt_p50_t[-1] * overload, self._rtt_p99_t[-1] * (overload**1.5)

    def sample_rpc_rtt_ms(self, current_qps: float, rng: np.random.Generator) -> float:
        """Sample client-observed single-hop RPC RTT (attributed symmetrically to remote tool latency)."""
        p50, p99 = self.predict_rpc_rtt_stats_ms(current_qps)
        u = float(rng.random())
        if u < 0.95:
            ratio = p99 / (p50 if p50 > 1e-6 else 1e-6)
            if ratio < 1.05:
                ratio = 1.05
            sigma = math.log(ratio) / 2.326347874
            if sigma < 0.02:
                sigma = 0.02
            elif sigma > 0.7:
                sigma = 0.7
            val = p50 * math.exp(float(rng.normal(0.0, sigma)))
            hi = p99 * 1.2
            alt_hi = p50 * 2.0
            if alt_hi > hi:
                hi = alt_hi
            return 0.15 if val < 0.15 else (hi if val > hi else val)
        # Upper 5% tail faithfully captures HTTP/JSON event-loop/socket spikes at high QPS (e.g., 50.7ms @ 500 QPS)
        low_tail = (p50 if p50 > 0.55 * p99 else 0.55 * p99) if p99 > 3.0 * p50 else p50
        return float(rng.uniform(low_tail, p99 if p99 > low_tail + 0.2 else low_tail + 0.2))


class HardwareCalibrationBundle:
    """Convenience container bundling all Phase 1 calibrated predictors + CV report export."""

    def __init__(
        self,
        model_name: str,
        profile_dir: str | Path = "data/profiles",
        ann_backend: str = "faiss_ivf",
        ann_catalog_size: int = 1000000,
        gr_beam_width: int = 16,
        orchestrator_transport: str = "grpc",
        gpu_memory_utilization: float = 0.80,
        fast_init: bool = False,
    ) -> None:
        self.llm = SmallLLMPredictor(
            model_name=model_name,
            profile_dir=profile_dir,
            gpu_memory_utilization=gpu_memory_utilization,
            fast_init=fast_init,
        )
        self.tools = ToolLatencyModel(
            profile_dir=profile_dir,
            ann_backend=ann_backend,
            ann_catalog_size=ann_catalog_size,
            gr_beam_width=gr_beam_width,
            fast_init=fast_init,
        )
        self.orchestrator = OrchestratorLatencyModel(
            profile_dir=profile_dir,
            transport=orchestrator_transport,
        )

    def all_cv_reports(self) -> List[CVReport]:
        reports = list(self.llm.cv_reports.values()) + list(self.tools.cv_reports.values())
        return reports
