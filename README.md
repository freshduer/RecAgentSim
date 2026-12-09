# Rec-Vidur (`RecAgentSim`) v2.0

**Hardware-Calibrated Whole-Session Simulator, 4D Heterogeneous Resource Engine, Multi-Core Auto-Planner & Free-Form DAG Visual Studio for Agentic Recommender Systems**

`RecAgentSim` extends the Vidur discrete-event simulation paradigm from single-turn LLM inference to **dual-mode, multi-turn, heterogeneous agentic recommender clusters** where a shared **TP=1 Small-LLM pool (`Qwen2.5-3B / 7B`)** and a customizable multi-stage RecSys DAG concurrently serve:
- **Latency-Critical (LC) Interactive Chat** (multi-turn tool-calling sessions with KV-cache lifecycle across tool pauses), and
- **Best-Effort (BE) Background Feed Refresh** feeding a precomputed candidate cache with **forced traditional fallback (`ANN -> [Feature Store / Coarse Ranker] -> DLRM -> [Reranker]`)** on cache miss.

Every latency predictor, KV-eviction/offload cost, DLRM parameter/placement grid, NCCL All-to-All communication curve, ANN Scatter-Gather tail distribution, CPU core scaling knee, and ranking utility curve is grounded in **zero-mock real hardware profiles** collected on Slurm GPU/CPU nodes (`Tesla V100S-PCIE-32GB`, `vLLM 0.8.5.post1`, `RTX 4090` NCCL All-to-All, 32-core Xeon CPU) and validated end-to-end against an isolated multi-GPU cluster with **`<8.4%` mean p99 error** and **zero magic scaling factors**.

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
| `profiler/` | Real GPU/CPU microbenchmarks (`llm_microbench.py`, `tool_microbench.py`, `orchestrator_microbench.py`, `v2_distributed_microbench.py`) & 512×6 branching trajectory recorder (`trace_tree_recorder.py`). |
| `data/profiles/` | Real hardware CSVs: V100S vLLM & KV lifecycle, 1M FAISS ANN, DLRM v2 864-point HBM/Host-DRAM grid, NCCL All-to-All, ANN S∈{1,2,4,8} Scatter-Gather, 2–32 Core CPU scaling, Feature Store / Coarse Ranker, and 20 Gbps NIC / PCIe contention. |
| `data/traces/` | Offline branching trajectory lookup table (`offline_trajectories.parquet`, 512 sessions × 6 paths with per-turn token splits & Hit@10/NDCG@10). |
| `rec_sim/core/` | Whole-session dual-mode DES & generalized DAG executor (`session_engine.py`), 4D heterogeneous resource & sharding/comm engine (`v2_resources.py`), Vidur predictors (`vidur_adapter.py`), KV policies (`kv_eviction_policy.py`), and Feed cache (`feed_cache_fallback.py`). |
| `ground_truth/` | Real multi-GPU isolated runner (`run_mini_dual_mode.py`) for `<10%` simulator fidelity calibration. |
| `rec_sim/planner/` | Vidur-Search multi-core CPU auto-planner (`rec_search.py`) with 3D Pareto frontier extraction. |
| `experiments/` & `figures/` | Large-scale (16–32 GPU) MLSys/EuroSys evaluation suite (`run_phase3_experiments.py`, `plot_phase3_figures.py`) & 300-DPI PNG/PDF figures. |
| `rec_sim/api/` & `studio_ui/` | **Rec-Vidur Visual Blueprint Studio v2.0** — FastAPI real simulation server + Light Engineering Workbench React Flow / ECharts free-form DAG studio. |
| `slurm/` | Reproducible Slurm `.sbatch` scripts (`01`–`06c`) for Phase 1–3 & v2.0 GPU/CPU profiling, calibration, and pure-CPU multi-core search. |

---

## v2.0 Capabilities: 4D Heterogeneous Resources, Sharding & Free-Form DAGs

`RecAgentSim v2.0` upgrades the simulator and visual workbench from fixed-pipeline GPU-only modeling to full industrial cluster architecture modeling:

1. **4D Heterogeneous Resource Model (`GPU + CPU + Host DRAM + NIC`)**:
   - Explicitly models both **GPU Nodes** (`gpus_per_node`, `gpu_hbm_gb`, `gpu_node_cpu_cores`, `gpu_node_host_dram_gb`, `pcie_agg_bw_gbps`, `intra_node_interconnect`, `nic_gbps`) and **Pure-CPU / Large-Memory Nodes** (`num_cpu_nodes`, `cpu_node_cores`, `cpu_node_ram_gb`, `nic_gbps`) with dynamic hourly cost accounting.
   - **Hard Physical Constraints**: Exceeding Host DRAM triggers real **Host OOM alerts**, shrinks the LLM KV-Offload pool (forcing fallback to KV recomputation), and caps Feed cache capacity; saturating host CPU cores injects real CPU queueing & memory-BW slowdown; concurrent multi-GPU PCIe transfers contend on shared host PCIe aggregate bandwidth.
2. **Sharding ($S$) vs. Replication ($R$) & Cross-Hardware Communication**:
   - **DLRM (`dp_replicas R × mp_shards S`)**: Parameterized by `emb_table_gb`, `emb_dim ∈ {32,64,128}`, `num_sparse_fields ∈ {26,64,128}`, `mlp_size`, `k_candidates`, and `emb_placement ∈ {gpu_hbm, host_dram, remote_ps}`. Auto-detects per-GPU HBM OOM and models cross-rank NCCL All-to-All ($\alpha + \eta(\text{payload})/\text{BW}$) scaled physically to `PCIe Gen3`, `PCIe Gen4`, `NVLink`, or cross-node NIC bandwidth.
   - **ANN (`index_shards S × replica_groups R`)**: Models exact **Tail-at-Scale** Scatter-Gather amplification ($\max_{i=1}^S t_i$) and Top-K Merger overhead calibrated from 1M-vector FAISS sharding profiles.
3. **Generalized Free-Form DAG Execution & Industrial RecSys Blocks**:
   - Add, delete, configure, and wire optional blocks directly on the canvas: **Feature Store**, **Coarse Ranker** (CPU/GPU funnel $K_{\text{in}} \to K_{\text{out}}$), **Second-Stage Reranker**, **GR-OneRec SID Plugin**, and **Custom Stages** (e.g., Safety Guardrail / Business Rules) with live cycle & path validation (`POST /api/validate_dag`).
   - Fine-grained 18-item latency breakdown decomposing **Compute**, **Queueing**, **All-to-All Comm**, **Scatter-Gather Tail**, **Inter-Node NIC**, **Emb-DRAM Lookup**, **KV Offload/Recompute**, and **Orchestrator** overhead.

### Stage 1 Real Distributed Hardware Profiles (`data/profiles/`)
| Profile CSV | Hardware & Scope | Key Measured Physical Finding |
|---|---|---|
| `tool_dlrm_v2_grid.csv` | V100S-32GB (864 grid points) | Spilling large embeddings from GPU HBM to Host DRAM slows lookup+H2D by up to **19.5×** (`1.58 ms → 30.83 ms`). |
| `dlrm_alltoall_nccl.csv` | 2× RTX 4090 PCIe Gen4 (0.25–64 MB) | Captures small-message latency floor $\alpha$ and payload-dependent efficiency $\eta(\text{payload})$ for cross-hardware scaling. |
| `ann_sharding_scatter_gather.csv` | 32-core Xeon, 1M FAISS ($S \in \{1,2,4,8\}$) | 8-shard Scatter-Gather induces up to **4.47× Tail-at-Scale** p99 amplification (`2.20 ms → 9.83 ms`). |
| `cpu_scaling_profile.csv` | 32-core Xeon (`2..32` cores) | Exposes the exact **16-core memory-bandwidth saturation knee** on 1M FAISS IVF search. |
| `feature_store_coarse.csv` | Xeon CPU + V100S GPU (81 configs) | Real batch feature deserialization + CPU/GPU Coarse Ranker funnel latency (`K_in ∈ {200, 1000, 5000}`). |
| `cluster_network_bw.csv` | 20 Gbps NIC + PCIe Pinned DRAM | Real TCP payload serialization, 20 Gbps inter-node ceiling, and multi-GPU PCIe contention baselines. |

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

- **Light Engineering Workbench UI**: Clean, high-density light-mode architecture canvas (tabular monospace KPIs, publication-grade ECharts breakdown charts with By-Stage & Compute/Comm/Tail views, and 4D GPU/CPU/DRAM/NIC resource watermark gauges).
- **6 Built-in Presets (4 Paper + 2 v2.0 Industrial)**:
  1. *16-GPU Optimal GR + Turn-2 Early-Exit* (Exp 2 sweet spot)
  2. *16-GPU Flash-Sale Storm: DualMode vs Naive* (Exp 1 fallback cascade)
  3. *Qwen2.5-7B HBM Cliff: DRAM-Offload vs LRU* (Exp 3 — **6.2× Goodput rescue, 0 evictions**)
  4. *Calibrated V100S Mini-Cluster* (Phase 2 `<8.4%` GT baseline)
  5. *v2: 32-GPU Sharded DLRM (200GB Emb, R=2×S=8) + Coarse Funnel + Guardrail*
  6. *v2: Host-DRAM OOM & 8-Shard ANN Tail-at-Scale Stress Test*
- **Free-Form Editable DAG & Cluster HW Drawer**: Click **Cluster HW** to customize GPU/CPU node counts, HBM, Host DRAM, PCIe/NVLink interconnect, and NIC speed; add/delete/wire blocks from the left palette; inspect deep per-component parameters on the right; switch between **Fast 15s** (interactive demo) and **Std 30s / Full 60s** horizons.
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
