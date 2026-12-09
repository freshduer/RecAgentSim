# Rec-Vidur (`RecAgentSim`) v3.0

**Performance-First Distributed RecSys & Agentic RecSys Cluster Simulator — Per-Node Physical Placement, Multi-Instance Typed DAGs, Hybrid HBM Caching, Soft Timeout Truncation & 4D Native Auto-Planner**

`RecAgentSim` (`Rec-Vidur`) is an engineering-grade discrete-event simulator and visual workbench for capacity planning, bottleneck diagnosis, and latency/TCO optimization of **both**:
1. **Pure Distributed Recommender Systems (0-LLM Mode)** — multi-branch sharded ANN recall, Feature Store, Coarse Ranker funnel, parallel heterogeneous sharded DLRM (`CTR` + `CVR` with GPU HBM / Host DRAM / Remote PS / Hybrid HBM Hot Cache), 2nd-Stage Reranker, and Custom Stages with per-node physical placement and Soft Timeout SLA protection; and
2. **Dual-Mode Agentic Recommender Systems (LLM + RecSys Mode)** — extending the Vidur DES paradigm to heterogeneous clusters where one or more TP=1 Small-LLM pools (`Qwen2.5-3B / 7B`) and a multi-stage RecSys DAG concurrently serve Latency-Critical (LC) multi-turn chat sessions and Best-Effort (BE) background feed refresh with forced fallback on cache miss.

> **Performance-First Positioning (v3.0)**: A system performance simulator cannot and should not fabricate online recommendation accuracy (CTR/AUC/Hit@10) for arbitrary custom DAGs. By default, `RecAgentSim v3.0` runs in **Pure Performance Mode** focusing strictly on verifiable systems KPIs (Goodput, QPS, p50/p90/p99, TTFT, 18-item latency breakdown, 4D per-node resource watermarks, soft-timeout degrade rate, `$/hr`, `$/1k req`). Teams that want Utility-Cost tradeoffs can optionally attach their own offline-measured **`QualityProfileConfig`** (JSON/UI plugin).

---

## Architecture Overview

```text
  [Agentic Dual-Mode DAG]                              [0-LLM Pure RecSys DAG (v3.0)]
  Control Plane Gateway (gRPC / HTTP)                  Control Plane Gateway (gRPC / HTTP)
    ├── LC Chat ──► Small-LLM Pool(s) (TP=1)             ├──► ANN Recall #1 (S=4, Soft TO) ──┐
    │                 ├──► GR-OneRec SID (GPU)           └──► ANN Recall #2 (S=2, Soft TO) ──┤
    │                 └──► ANN Search (CPU)                                                  ▼
    └── Feed Hot ──► Feed Cache (DRAM)                                     Feature Store ──► Coarse Funnel
                       └── Miss Fallback                                         ├──► DLRM CTR (HBM, S=4) ──┐
                                                                                 └──► DLRM CVR (256G +        ├──► Reranker
                                                                                       Hybrid HBM Cache, S=2) ┘
```

### Repository Layout
| Directory | Description |
|---|---|
| `profiler/` | Real GPU/CPU microbenchmarks (`llm_microbench.py`, `tool_microbench.py`, `orchestrator_microbench.py`, `v2_distributed_microbench.py`) & branching trajectory recorder (`trace_tree_recorder.py`). |
| `data/profiles/` | Zero-mock hardware CSVs: V100S vLLM & KV lifecycle, 1M FAISS ANN, DLRM 864-point HBM/Host-DRAM grid, NCCL All-to-All, ANN $S\in\{1,2,4,8\}$ Scatter-Gather, 2–32 Core CPU scaling, Feature Store / Coarse Ranker, and 20 Gbps NIC / PCIe contention. |
| `data/traces/` | Optional built-in ML-1M offline trajectory table (`offline_trajectories.parquet`, 512×6 paths) packaged as an optional `builtin_ml1m` `QualityProfile` preset. |
| `rec_sim/core/` | Generalized multi-instance DES (`session_engine.py`), per-node bin-packing & local OOM audit (`v3_placement.py`), 4D resource/sharding/cache/timeout models (`v2_resources.py`), dynamic-HBM LLM predictors (`vidur_adapter.py`), KV policies (`kv_eviction_policy.py`), Feed cache (`feed_cache_fallback.py`), and CSV/JSONL trace loader (`workload_generator.py`). |
| `ground_truth/` | Isolated 3× V100S real-cluster validation runner (`run_mini_dual_mode.py`). |
| `rec_sim/planner/` | v3.0 4D Native Multi-Core Auto-Planner (`rec_search.py`) supporting both `agentic` and `pure_recsys` modes with OOM/NIC feasibility filtering. |
| `rec_sim/api/` & `studio_ui/` | **Rec-Vidur Visual Blueprint Studio v3.0** — Single-port FastAPI server + Light Engineering Workbench React Flow / ECharts studio. |

---

## v3.0 Capabilities

1. **Pure Performance Mode + Optional `QualityProfileConfig` Plugin**:
   - Default dashboard & API KPIs report pure systems metrics (`Goodput`, `p50/p90/p99`, `TTFT`, 18-item breakdown, 4D per-node watermarks, `timeout_degrade_rate`, `$/hr`, `$/1k req`, `GP/$`) with `quality_enabled=False` and `quality_score=None`.
   - Application teams can optionally supply a JSON `QualityProfileConfig` (`branch_scores`, `node_bonuses`, `timeout_degrade_penalty`) from their own offline A/B experiments; the simulator weights those user-provided scores by simulated execution paths and timeout rates without inventing internal accuracy models.
2. **Typed Multi-Instance DAGs & Removable LLM (0-LLM Pure RecSys Mode)**:
   - Every executor in `session_engine.py`, `v3_placement.py`, and `server.py` dispatches by `node_type` (`kind`) rather than hardcoded singleton IDs.
   - Add multiple heterogeneous instances of any block (`dlrm_ctr` + `dlrm_cvr`, multi-branch `ann`, multi-beam `gr_onerec`, multi-tier `small_llm_pool`), or delete `small_llm_pool` and `feed_cache` completely (`num_llm_replicas = 0`) to run a pure distributed RecSys simulator.
3. **Production Physics & Physical-Node-First Modeling (Core Additions)**:
   - **Physical-Node-First 4D Bin-Packing (`v3_placement.py`, Fixed Fleet vs. Auto-Provision)**: Explicit physical hosts (`gpu_node_0..N-1`, `cpu_node_0..M-1`) with `fleet_mode ∈ {"fixed_fleet", "auto_provision"}`. In `fixed_fleet` (UI default), the engine **never silently spawns machines**, enforces hard `gpus_per_node` single-replica limits & cross-node sharding (`S > gpus_per_node`), supports **`num_cpu_nodes = 0`** (colocating ANN/FeatureStore/ControlPlane/FeedCache directly onto GPU nodes' idle CPU cores & Host DRAM), exposes 4D host quotas (`cpu_cores_per_replica`, `host_dram_gb_per_replica`) on all GPU services, detects **single-node local HBM/DRAM OOM & PCIe contention**, and reports structured `resource_shortfalls`.
   - **DLRM Industrial Hybrid HBM Hot Cache**: Supports `hbm_cache_gb` + `hbm_cache_hit_rate` for oversized `host_dram` / `remote_ps` embedding tables (TorchRec / HugeCTR pattern: e.g., 256 GB table in Host DRAM with 16 GB HBM cache hitting 90% of hot IDs, sending only 10% misses over PCIe/NIC).
   - **Soft Timeout Truncation**: Optional `timeout_ms` and `on_timeout ∈ {"partial_degrade", "fail"}` on any recall/feature/ranker/custom stage (including shard-level ANN truncation) to cap long-tail stragglers while accurately occupying server slots for real service work.
   - **Dynamic LLM HBM Linkage & Real Traffic Trace Replay**: `SmallLLMPredictor` dynamically scales usable KV HBM capacity from `hardware.gpu_hbm_gb` (clearly noting kernel compute latency remains V100S-32GB calibrated); `workload_generator.py` imports real production traffic traces in **CSV or JSONL** (`timestamp_s`, `req_type`, optional `k_candidates`, `prompt_tokens`, `decode_tokens`) plus built-in sample traces (`GET /api/sample_trace`).
4. **First-Class Capacity Probing & Bottleneck-Driven Right-Sizing (`capacity_planner.py`)**:
   - **Find Max Capacity (`POST /api/capacity_probe`)**: Fast proportional load bracketing + binary refinement (~3–8s) on ANY user DAG & physical fleet, returning `max_sustainable_qps`, a 6–8 point `load_curve` (Offered QPS vs. p99 Latency & Goodput with SLA inflection marker), and **Top-3 ranked bottlenecks** (exact component, physical host, 4D dimension, utilization%, and latency share%).
   - **Right-Size Current DAG (`POST /api/right_size`)**: Bottleneck-driven iterative sizing directly on the user's arbitrary custom DAG for a target QPS & SLA redline, scaling bottleneck components and adding whole GPU/CPU nodes per `gpus_per_node` to output a **Resource BOM Diff** (node-level + component-level deltas, before/after p99 & `$/hr`, and 1-click Apply to Canvas), alongside the 4D Grid Auto-Planner (`POST /api/auto_plan`).

---

## Calibration Fidelity & Full Error Disclosure (Phase 2 — Job `231636`)

All 6 scenarios below were measured end-to-end against an isolated **3× Tesla V100S-PCIE-32GB** cluster running `vLLM 0.8.5.post1` (`Qwen2.5-3B-Instruct`), 1M-vector FAISS ANN, DLRM, and GR-OneRec (`step_chunk=1`, zero magic scaling factors; raw archive in `data/calibration_archive/job231636_fidelity_final.json`).

### Complete 6-Scenario Validation Breakdown (Sim vs. Real Ground Truth)

| Scenario (LC / Feed QPS) | LC E2E p50 (Sim / Real / Err) | LC E2E p99 (Sim / Real / Err) | LC TTFT p50 Err | LC TTFT p99 (Sim / Real) | Goodput Rel Err (SLO% Sim / Real / Diff) | Feed p99 (Sim / Real) | Feed Hit Diff | GR-SID Mean (Sim / Real) | DLRM Mean (Sim / Real) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gr_off_low` (0.85 / 5.0) | 3652 / 3561 ms (**2.54%**) | 5766 / 5359 ms (**7.59%**) | **7.43%** | 113 / 109 ms | **0.00%** (100.0% / 100.0%, 0.00pp) | 4.68 / 5.47 ms | 0.00 pp | — | 1.88 / 2.52 ms |
| `gr_off_med` (1.30 / 11.0) | 5749 / 5232 ms (**9.89%**) | 13002 / 11740 ms (**10.75%**) | **2.91%** | 1204 / 948 ms | **9.36%** (54.2% / 59.7%, 5.55pp) | 5.09 / 5.96 ms | 0.82 pp | — | 1.94 / 2.50 ms |
| `gr_off_high` (1.70 / 16.0) | 9192 / 8535 ms (**7.71%**) | 24094 / 21907 ms (**9.98%**) | **8.18%** | 4771 / 4067 ms | **28.09%** (15.0% / 20.9%, **5.89pp**) | 5.09 / 5.89 ms | 1.42 pp | — | 1.93 / 2.43 ms |
| `gr_on_low` (0.85 / 5.0) | 4076 / 3937 ms (**3.54%**) | 7081 / 6625 ms (**6.88%**) | **3.86%** | 125 / 137 ms | **3.47%** (91.0% / 94.2%, 3.20pp) | 4.79 / 5.98 ms | 0.11 pp | 87.4 / 87.8 ms | 1.88 / 2.71 ms |
| `gr_on_med` (1.30 / 11.0) | 5763 / 5405 ms (**6.61%**) | 13527 / 12447 ms (**8.68%**) | **8.01%** | 975 / 777 ms | **8.05%** (53.3% / 58.0%, 4.67pp) | 5.13 / 7.21 ms | 0.07 pp | 157.7 / 163.8 ms | 1.91 / 3.09 ms |
| `gr_on_high` (1.70 / 16.0) | 9139 / 8199 ms (**11.46%**) | 25502 / 23936 ms (**6.54%**) | **1.41%** | 5517 / 5100 ms | **30.25%** (14.5% / 20.8%, **6.28pp**) | 5.26 / 7.33 ms | 0.06 pp | 250.8 / 306.9 ms | 1.98 / 3.08 ms |

**Key Error Observations (Full Transparency)**:
- **Aggregate means across all 6 scenarios**: LC TTFT p50 **5.30%**, LC E2E p50 **6.96%**, LC E2E p99 **8.40%**, Low/Med Goodput **5.22%**, Feed Cache Hit Rate **0.41 pp**.
- **High-Load Saturation Cliff (`gr_off_high`, `gr_on_high`)**: When the cluster is deep past saturation (real SLO attainment drops to ~20.8%), a small absolute SLO attainment difference of **5.89–6.28 percentage points** (`15.0% vs 20.9%` and `14.5% vs 20.8%`) amplifies into **28.09% / 30.25% relative Goodput error**. Meanwhile E2E p99 remains within `6.54%–9.98%`.
- **Medium/High Tail & Small-Latency Floors**: Under medium-load queueing transition (`gr_off_med`, `gr_on_med`), LC TTFT p99 is overestimated by ~25%–27% (`1204 vs 948 ms`, `975 vs 777 ms`). For sub-10 ms Feed fallback and DLRM calls, simulator means are ~1–2 ms faster than real OS/Python/gRPC tail noise (`Feed p99: 5.1–5.3 ms vs 5.9–7.3 ms`; `DLRM: 1.9 ms vs 2.5–3.1 ms`), and under heavy GR queueing (`gr_on_high`), GR-SID mean is `250.8 vs 306.9 ms` (`-18.3%`).
- *(Systems finding in `data/calibration_archive/job231624_colocated_gil_case.json`: colocating Python GR-SID prefix-trie search and DLRM in one GPU process triggers GIL contention that blows Feed fallback p99 up to `17.8s`; process/GPU isolation restores `<10 ms`.)*

---

## Calibration Scope & Modeling Boundaries

To keep engineering expectations crystal clear, `RecAgentSim` separates its models into two explicit validation tiers:

### (a) End-to-End Hardware-Calibrated Core (3× V100S Ground Truth Verified)
- Single-node / small-cluster `Qwen2.5-3B-Instruct` & `Qwen2.5-7B-Instruct` TP=1 vLLM continuous batching (`prefill`, `decode`, `chunked step`, KV HBM eviction/recompute/async DRAM offload) on `Tesla V100S-PCIE-32GB`.
- Dual-mode LC + BE Feed cache hit/miss & fallback dynamics, gRPC vs HTTP/1.1+JSON orchestrator overhead, single-replica 1M FAISS ANN, single-GPU DLRM, and single-GPU GR-OneRec SID (`beam ∈ {4,8,16,32}`).
- **Validated end-to-end** against live multi-GPU execution (Job `231636` above).

### (b) Component-Calibrated Distributed Extrapolation (v2.0 / v3.0)
- **Component-calibrated on real hardware, analytically composed at cluster scale (not yet E2E multi-node calibrated)**:
  - **DLRM 864-point grid** (`tool_dlrm_v2_grid.csv`, V100S HBM & Host DRAM), **NCCL All-to-All** (`dlrm_alltoall_nccl.csv`, 2× RTX 4090 scaled by interconnect BW), **ANN 8-shard Scatter-Gather** (`ann_sharding_scatter_gather.csv`, 32-core Xeon), **16-core CPU memory-BW knee** (`cpu_scaling_profile.csv`), **Feature Store & Coarse Ranker** (`feature_store_coarse.csv`), and **20 Gbps NIC / PCIe contention** (`cluster_network_bw.csv`).
  - **v3.0 Analytical Production Models**: Per-Node physical bin-packing & local OOM audit, DLRM Hybrid HBM hot-ID cache hit/miss interpolation, stage/shard Soft Timeout truncation, and dynamic LLM KV HBM capacity scaling when `gpu_hbm_gb != 32` (compute kernels remain calibrated to V100S-32GB; when simulating A100/H100 HBM sizes, KV capacity scales accurately while kernel ms reflects V100S compute speeds).
  - **Not modeled**: Cross-rack switch/ECMP microbursts, tensor-parallel (`TP > 1`) LLM collective sync, NUMA socket pinning within a single CPU host, or online recommendation accuracy prediction (delegated to optional user-supplied `QualityProfileConfig`).

---

## Large-Scale Paper Insights (Phase 3 — 48-Core Pure CPU, `data/results_phase3/`)

| Experiment | Core Finding | Figure |
|---|---|---|
| **Exp 1: Dual-Mode Architectures & Flash-Sale Storm** | Under 16/32-GPU Flash-Sale bursts, `DualMode-Coordinated` achieves **9.06 / 19.85 QPS** Goodput (**+38% to +52%** over `SOTA-Prio`, **4.1×–6.4×** over `Static-Split`), lifting steady Feed hit rate by **+7.3 pp** (`39.9% → 47.2%`). | [Fig. 1](figures/fig1_cluster_modes_fallback_storm.png) |
| **Exp 2: Pluggable GR-SID 3D Pareto & Early Exit** | GR-OneRec SID + **Turn-2 Explanation-Stripping Early Exit** slashes LC p99 by **-52%** and dominates the 3D frontier across `16` and `32` GPUs (using the optional ML-1M `QualityProfile`). | [Fig. 2](figures/fig2_gr_pareto_3d_and_crossover.png) |
| **Exp 3: Qwen2.5-7B 9.69 GiB HBM Cliff** | Under 4K agentic sessions, `LRU-Recompute` hits the `9.69 GiB` HBM cliff (`1,348` evictions, `212.8s` p99); high-watermark **Async `DRAM-Offload`** eliminates evictions (**0 evictions**, `18.6 ms` reload) and cuts p99 by **3.58×** (`59.5s`). | [Fig. 3](figures/fig3_kv_policy_7b_hbm_cliff.png) |
| **Exp 4: Control-Plane Protocol & Drift Cancellation** | `HTTP/1.1 + JSON` diverges above `324 QPS` (`69.7 ms` Feed p99 at `648 QPS` vs. `7.9 ms` on `gRPC` — **8.9× lower**); Staleness-Aware BE Cancellation cuts wasted BE tokens by **57%–64%**. | [Fig. 4](figures/fig4_control_plane_and_staleness.png) |

| Fig 1: Cluster Modes & Fallback Storm | Fig 2: GR-SID 3D Pareto & Crossover |
|---|---|
| ![Fig 1](figures/fig1_cluster_modes_fallback_storm.png) | ![Fig 2](figures/fig2_gr_pareto_3d_and_crossover.png) |

| Fig 3: Qwen2.5-7B KV HBM Cliff | Fig 4: Control Plane & Staleness Cancellation |
|---|---|
| ![Fig 3](figures/fig3_kv_policy_7b_hbm_cliff.png) | ![Fig 4](figures/fig4_control_plane_and_staleness.png) |

---

## Quickstart: Rec-Vidur Visual Blueprint Studio v3.0 (Single-Port)

### 1. Build Frontend Once After Cloning (Node.js ≥ 20)
```bash
cd studio_ui
npm ci
npm run build
cd ..
```

### 2. Launch Single-Port Studio Server (Pure CPU, 0 GPUs Required)
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  .venv/bin/python -m uvicorn rec_sim.api.server:app --host 127.0.0.1 --port 8000
```

### 3. Access via SSH Tunnel (Remote / Slurm)
```bash
ssh -N -L 8000:127.0.0.1:8000 <user>@<cluster-login-host>
```
Open **http://localhost:8000** (OpenAPI docs at `http://localhost:8000/docs`).

- **8 Built-in Presets (4 Paper + 2 v2.0 + 1 v3.0 Pure RecSys + 1 v3.2 Heterogeneous GPU Fleet)**:
  1. *16-GPU Optimal GR + Turn-2 Early-Exit* (Exp 2, optional ML-1M profile)
  2. *16-GPU Flash-Sale Storm: DualMode vs Naive* (Exp 1)
  3. *Qwen2.5-7B HBM Cliff: DRAM-Offload vs LRU* (Exp 3)
  4. *Calibrated V100S Mini-Cluster* (Phase 2 GT baseline)
  5. *v2: 32-GPU Sharded DLRM (200GB Emb, R=2×S=8) + Coarse Funnel + Guardrail* (Pure Perf)
  6. *v2: Host-DRAM OOM & 8-Shard ANN Tail-at-Scale Stress Test* (Pure Perf)
  7. *v3: 0-LLM Pure RecSys (2× ANN w/ Soft Timeout + Parallel CTR/CVR DLRM w/ Hybrid HBM Cache)* (Pure Perf)
  8. *v3.2: Heterogeneous GPU Fleet (2×A100 + 4×RTX4090 + 4×V100S) & Single-Model Multi-GPU Mix* (Pure Perf)
- **Full Studio UI Guide & Step-by-Step Tutorial (中文)**: See [`docs/STUDIO_GUIDE_AND_TUTORIAL.md`](docs/STUDIO_GUIDE_AND_TUTORIAL.md) for a complete walkthrough of every toolbar button, inspector control, heterogeneous GPU node group / single-model `gpu_mix`, live Progress/ETA ribbon, GR-OneRec saturation diagnosis, and 4 hands-on tutorials.
- **Workbench Controls**: Multi-instance `+ Add` palette on the left, collapsible **Real Traffic Trace (CSV/JSONL)** & **Optional Quality Profile**, per-instance **4D Host Quotas**, **Heterogeneous GPU Type / Multi-GPU Mix**, **GR Traffic Fraction**, **Hybrid HBM Cache**, **Target Pool (`cpu_pool` / `gpu_pool` / `auto`) + Physical Host Pinning**, and **Soft Timeout** on the right, **Fixed Fleet & Heterogeneous GPU Node Groups (`GPU/CPU/RAM/NIC`)** drawer at the top, **Live Progress & ETA Ribbon** + **`Find Max Capacity`** (adaptive upward/downward probing up to 64× / 20k QPS) + **`Capacity & Bottlenecks`** curve/Top-3/diagnosis panel at the bottom, and **`Right-Size Current DAG` (Resource BOM Diff)** + **4D Grid Planner** modal.

---

## Running Tests

```bash
# Run all legacy regression (32) + v3.0 architecture tests (pure CPU)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  .venv/bin/pytest -v tests/
```
