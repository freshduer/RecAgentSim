# Rec-Vidur (`RecAgentSim`)

**Hardware-Calibrated Whole-Session Simulator, Multi-Core Auto-Planner & Visual Blueprint Studio for Small-LLM Orchestrated Agentic Recommender Systems**

`RecAgentSim` extends the Vidur discrete-event simulation paradigm from single-turn LLM inference to **dual-mode, multi-turn agentic recommender systems** where a shared **TP=1 Small-LLM pool (`Qwen2.5-3B / 7B`)** concurrently serves:
- **Latency-Critical (LC) Interactive Chat** (multi-turn tool-calling sessions with KV-cache lifecycle across tool pauses), and
- **Best-Effort (BE) Background Feed Refresh** feeding a precomputed candidate cache with **forced traditional fallback (`ANN + DLRM`)** on cache miss.

Every latency predictor, KV-eviction/offload cost, tool service distribution, and ranking utility curve is grounded in **zero-mock real hardware profiles** collected on `Tesla V100S-PCIE-32GB` (`vLLM 0.8.5.post1`, FP16, TP=1) and validated end-to-end against a real isolated multi-GPU cluster with **`<8.4%` mean p99 error** and **zero magic scaling factors**.

---

## Architecture Overview

```text
                    ┌───────────────────────────────────────────┐
                    │   Control Plane Gateway (gRPC / HTTP)     │
                    └──────┬─────────────────────────────┬──────┘
             LC Sync Chat  │                             │ Feed Hot Path
                           ▼                             ▼
          ┌────────────────────────────────┐   ┌─────────────────────────┐
          │  Small-LLM Pool (TP=1, vLLM)   │◄──┤  Feed Candidate Cache   │
          │  • Qwen2.5-3B / 7B (FP16)      │BE │  (Low-Watermark Refresh)│
          │  • KV Policy: DRAM-Offload /   │   └───────────┬─────────────┘
          │    CDF-Lease / Semantic / LRU  │               │ Miss Fallback
          │  • Turn-2 Early Exit (0% loss) │               │ (Dashed Red)
          └───────┬────────────────┬───────┘               ▼
                  │                │         ┌───────────────────────────┐
      Optional    ▼                └────────►│  ANN / FAISS-IVF (1M CPU) │
  ┌──────────────────────────┐               └─────────────┬─────────────┘
  │ GR-OneRec / TIGER SID    │                             │
  │ (4-Layer Prefix-Trie,    │                             ▼
  │  Beam 4/8/16/32, GPU)    ├────────────────►┌─────────────────────────┐
  └──────────────────────────┘                 │ DLRM Ranker (GPU Pool)  │
                                               └─────────────────────────┘
```

### Repository Layout
| Directory | Description |
|---|---|
| `profiler/` | Phase 1 real GPU/CPU microbenchmarks (`llm_microbench.py`, `tool_microbench.py`, `orchestrator_microbench.py`) & 512×6 branching trajectory recorder (`trace_tree_recorder.py`). |
| `data/profiles/` | Real `Tesla V100S-PCIE-32GB` vLLM, KV lifecycle (PCIe D2H/H2D vs recompute), 1M-item FAISS-IVF ANN, DLRM, GR-OneRec SID, and gRPC/HTTP orchestrator profiles. |
| `data/traces/` | Offline branching trajectory lookup table (`offline_trajectories.parquet`, 512 sessions × 6 paths with per-turn token splits & Hit@10/NDCG@10). |
| `rec_sim/core/` | Phase 2 whole-session dual-mode DES engine (`session_engine.py`), hardware predictors (`vidur_adapter.py`), KV policies (`kv_eviction_policy.py`), and Feed cache (`feed_cache_fallback.py`). |
| `ground_truth/` | Real multi-GPU isolated runner (`run_mini_dual_mode.py`) for `<10%` simulator fidelity calibration. |
| `rec_sim/planner/` | Phase 3 Vidur-Search multi-core CPU auto-planner (`rec_search.py`) with 3D Pareto frontier extraction. |
| `experiments/` & `figures/` | Phase 3 large-scale (16–32 GPU) MLSys/EuroSys evaluation suite (`run_phase3_experiments.py`, `plot_phase3_figures.py`) & 300-DPI PNG/PDF figures. |
| `rec_sim/api/` & `studio_ui/` | Phase 4 **Visual Blueprint Studio** — FastAPI real simulation server + React Flow / ECharts drag-and-drop architecture workbench. |
| `slurm/` | Reproducible Slurm `.sbatch` scripts for Phase 1–3 GPU profiling, calibration, and pure-CPU multi-core search. |

---

## Key Quantitative Results (Phases 1–3)

### 1. Hardware Calibration Fidelity (Phase 2 — Isolated 3× V100S Ground Truth, Job `231636`)
All 6 scenarios (`GR OFF/ON × Low/Med/High`, exact `step_chunk=1`, zero magic scaling constants):

| Metric | 6-Scenario Aggregate Mean Error | Calibration Target |
|---|---:|---:|
| LC TTFT p50 | **5.30%** | < 10% |
| LC E2E p50 | **6.96%** | < 10% |
| LC E2E p99 | **8.40%** | < 10% |
| Low / Med Goodput | **5.22%** | < 10% |
| Feed Cache Hit Rate | **0.41 pp** | < 5 pp |
| GR-OneRec SID Service Latency | **1.1% – 2.0%** | < 10% |

*(Bonus systems finding archived in `data/calibration_archive/job231624_colocated_gil_case.json`: colocating Python GR-SID prefix-trie search and DLRM in the same GPU process causes GIL contention that explodes Feed fallback p99 to `17.8s`; process/GPU isolation drops it back to `<10 ms`.)*

### 2. Large-Scale Paper Insights (Phase 3 — 48-Core Pure CPU, `data/results_phase3/`)

| Experiment | Core Finding | Figure |
|---|---|---|
| **Exp 1: Dual-Mode Architectures & Flash-Sale Storm** | Under 16/32-GPU Flash-Sale bursts, `DualMode-Coordinated` (KV lease + step-level preemption + staleness-aware BE cancellation) achieves **9.06 / 19.85 QPS** Goodput (**+38% to +52%** over `SOTA-Prio`, **4.1×–6.4×** over `Static-Split`), lifting steady Feed hit rate by **+7.3 pp** (`39.9% → 47.2%`). | [Fig. 1](figures/fig1_cluster_modes_fallback_storm.png) |
| **Exp 2: Pluggable GR-SID 3D Pareto & Early Exit** | Adding GR-OneRec SID lifts `Effective Hit@10` by **+50%–70%** over ANN-only small-LLM rewrites; combining GR-SID with **Turn-2 Explanation-Stripping Early Exit** slashes LC p99 by **-52%** with **0% ranking loss** and dominates the 3D `(Hit@10 × p99 × $/1k req)` frontier across `16` and `32` GPUs. | [Fig. 2](figures/fig2_gr_pareto_3d_and_crossover.png) |
| **Exp 3: Qwen2.5-7B 9.69 GiB HBM Cliff** | Under 4K structured JSON agentic sessions, `LRU-Recompute` hits the `9.69 GiB` HBM cliff (`1,348` evictions, `909 ms` LC recompute, `212.8s` p99). `Semantic-Hint` cuts deep-cliff p99 by `-20.5%` (with slight mid-load trim overhead), while high-watermark **Async `DRAM-Offload`** eliminates evictions (**0 evictions**, `18.6 ms` PCIe reload — **48.7× faster**) and cuts p99 by **3.58×** (`59.5s`). | [Fig. 3](figures/fig3_kv_policy_7b_hbm_cliff.png) |
| **Exp 4: Control-Plane Protocol & Drift Cancellation** | **(a)** `HTTP/1.1 + JSON` diverges sharply above `324 QPS`, reaching `69.7 ms` Feed p99 at `648 QPS` vs. `7.9 ms` on `gRPC + Protobuf` (**8.9× lower**). **(b)** Full-chain **Staleness-Aware BE Cancellation** cuts wasted BE tokens by **57%–64%** (`-19 to -37 pp` ratio), lifts Feed hit rate by **+1.3 to +5.6 pp**, and boosts LC Goodput by **+8% to +40%**. | [Fig. 4](figures/fig4_control_plane_and_staleness.png) |

---

## Paper Figures Preview

| Fig 1: Cluster Modes & Fallback Storm | Fig 2: GR-SID 3D Pareto & Crossover |
|---|---|
| ![Fig 1](figures/fig1_cluster_modes_fallback_storm.png) | ![Fig 2](figures/fig2_gr_pareto_3d_and_crossover.png) |

| Fig 3: Qwen2.5-7B KV HBM Cliff | Fig 4: Control Plane & Staleness Cancellation |
|---|---|
| ![Fig 3](figures/fig3_kv_policy_7b_hbm_cliff.png) | ![Fig 4](figures/fig4_control_plane_and_staleness.png) |

---

## Quickstart: Rec-Vidur Visual Blueprint Studio (Single-Port Deployment)

The Studio UI is served directly by FastAPI on a **single port** (no separate frontend web server needed in production), 100% backed by the calibrated Python DES engine (`rec_sim/core/session_engine.py`) and multi-core Auto-Planner (`rec_sim/planner/rec_search.py`).

### 1. First-Time Frontend Build After Cloning (Node.js ≥ 20)
> `studio_ui/dist/` is excluded from git (`.gitignore`), while `studio_ui/package-lock.json` is version-controlled for deterministic installs. Build the static SPA bundle once before launching FastAPI:

```bash
cd studio_ui
npm ci
npm run build
cd ..
```

### 2. Launch Single-Port Studio Server (Pure CPU, 0 GPUs Required)
Bind to `127.0.0.1` on shared clusters so the UI is accessible strictly over your SSH tunnel:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  .venv/bin/python -m uvicorn rec_sim.api.server:app --host 127.0.0.1 --port 8000
```

> **Tip for shared Slurm clusters**: Interactive `/api/simulate` runs cleanly on a lightweight CPU session, while heavy multi-core `/api/auto_plan` searches are best run inside a dedicated CPU `srun` allocation (e.g., `srun --cpus-per-task=8 --mem=16G --pty bash`).

### 3. Access from Your Laptop via SSH Port Forwarding (Slurm / Remote Cluster)
```bash
ssh -N -L 8000:127.0.0.1:8000 <user>@<cluster-login-host>
```
Then open **http://localhost:8000** in your browser!

- **4 Built-in Paper Presets**: One-click load *16-GPU Optimal GR + Turn-2 EE*, *Flash-Sale Storm (DualMode vs Naive)*, *Qwen2.5-7B HBM Cliff (DRAM-Offload vs LRU)*, and *Calibrated V100S Mini-Cluster*.
- **Interactive React Flow Canvas**: Drag components, toggle the optional **GR-OneRec SID** plugin on/off, inspect live GPU/HBM/Queue heatmap borders, and click any bottleneck alert to jump to the offending node.
- **A/B Compare & Auto-Planner**: Run side-by-side baseline deltas or search optimal `N_llm : N_gr : N_dlrm` GPU allocations and apply the winning topology directly onto the canvas.
- **OpenAPI Docs**: Interactive REST API explorer at `http://localhost:8000/docs`.

---

## Running Tests & Reproducing Experiments

```bash
# Run all unit, planner, and FastAPI studio tests (pure CPU)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  .venv/bin/pytest -v tests/

# Reproduce all 4 Phase 3 paper experiments on a multi-core CPU Slurm node
sbatch slurm/05_run_search_cpu.sbatch
```
