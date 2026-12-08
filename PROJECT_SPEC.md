# Rec-Vidur (RecAgentSim): Small-LLM Orchestrated Agentic RecSys Serving Simulator & Auto-Planner

## 1. Project Goal & Research Scope
Build a hardware-calibrated discrete-event simulator, automated resource planner, and visual blueprint studio for **Small-LLM Orchestrated Dual-Mode Agentic Recommender Systems**, targeting MLSys / EuroSys / ISPASS / SIGMETRICS (Full Paper) and VLDB / RecSys (Demo Track).

### Target Serving Architecture (Strict Scope)
A physically pooled serving architecture where a **Small LLM (1.5B–8B, e.g., Qwen2.5-3B/7B or Llama-3.2-3B/8B)** acts as the high-throughput Agentic scheduler/orchestrator coordinating **pluggable heterogeneous RecTools**, serving two coupled workloads:

1. **Shared Small-LLM Orchestrator Pool (Data-Parallel TP=1 GPU Replicas)**:
   - Uses single-GPU replicas (`TP=1`, scaling via DP replicas + session-sticky routing + Chunked Prefill). **No heavy PD disaggregation or cross-node RDMA KV transfer** is required for 1.5B–8B models.
   - Serves two priority queues on the shared pool:
     - **LC (Latency-Critical) Interactive Chat**: Synchronous multi-turn recommendation with strict TTFT and E2E p99 SLOs.
     - **BE (Best-Effort) Async Feed Refresh**: Background agent jobs harvesting GPU bubbles left while LC sessions wait on downstream RecTools.
2. **Pluggable RecTools Registry (Separate GPU / CPU+Memory Pools)**:
   - Unified `ToolNode` abstraction allowing users and the auto-planner to freely toggle, scale, and route across:
     - `ANN / Search + Filter` (CPU BM25/FAISS/ShoppingBench or GPU cuVS/cuDF) — *Required*
     - `DLRM / Traditional Ranking` (GPU or CPU+DRAM) — *Required*
     - `GR (OneRec / Semantic-ID Generative Retrieval)` (Dedicated GPU pool with configurable replicas, beam width, and SID depth) — ***Optional / Pluggable*** (`enabled: true | false`)
3. **Feed Precomputed Cache + Forced Traditional Fallback**:
   - Feed requests query the in-memory `Feed Candidate Cache` first (hit = `<50ms`).
   - **Cache Miss / Stale Expiry**: Immediately falls back to the traditional `ANN + DLRM` pipeline (`<100ms` hard SLA) — never synchronously waits for the LLM or GR.
   - **Async Refill**: Cache miss or low watermark enqueues a BE refresh job into the Shared Small-LLM Pool.

### Key Performance Phenomena Specifically Modeled (Small-LLM Regime)
Because a 3B–8B LLM decodes tool calls in tens of milliseconds at high QPS, bottlenecks shift compared to 70B models. The simulator MUST accurately capture:
1. **High-Concurrency "Waiting-Session" KV Pressure**: Hundreds of concurrent sessions paused mid-turn waiting for RecTools simultaneously occupy HBM KV blocks, triggering severe KV eviction/recompute or DRAM offload cliffs.
2. **Downstream ToolPool Queueing & Optional GR Bottleneck**: Fast Small-LLM dispatch pushes heavy queueing onto `ANN/DLRM` and especially `GR (OneRec/SID)` (where multi-layer Trie Beam Search can hit Python GIL / serialization throughput cliffs).
3. **Control-Plane CPU & Serialization Overhead**: At hundreds of QPS with multi-turn JSON parsing and prompt assembly, CPU orchestrator + gRPC/HTTP serialization latency becomes a visible component in p99 Breakdown.
4. **Fallback Storm Cascade**: Feed cache misses flood `ANN + DLRM` fallback -> increases LC RecTool latency -> prolongs LC tool-wait KV occupancy -> starves BE refresh -> worsens cache miss rate.

### Hard Engineering Boundaries (What We Explicitly DO NOT Model)
1. **Physical Pool Separation Only**: Small-LLM Pool, Optional GR Pool, and ANN/DLRM Pool reside on distinct GPUs/nodes. Do NOT model intra-GPU SM/HBM contention between LLM and RecTools co-located on the same GPU.
2. **Offline Branching Trajectory Trees for Quality**: Do NOT run live LLM inference inside the simulator to compute NDCG/pass^k. Record offline branching trajectories across tool paths (`Small-LLM -> ANN+DLRM`, `Small-LLM -> GR`, `Small-LLM -> ANN+GR+DLRM`, early-exit turns, and traditional fallback) into Parquet lookup tables.
3. **Reuse Open-Source Vidur Core**: Adapt `microsoft/vidur`'s operator-level Random Forest predictors and Continuous Batching mechanics for the TP=1 Small-LLM pool; build custom Whole-Session tool-wait KV, pluggable ToolNode queueing, CPU orchestrator overhead, and Feed cache/fallback dynamics on top.

---

## 2. Compute Environment & Slurm Constraints
- **Cluster**: Shared Slurm cluster with **single-digit GPUs** (1–8 GPUs available per job).
- **Mandatory Slurm Rules**:
  - **NEVER** execute GPU workloads, model downloads/loading, or heavy index building on the Slurm login node.
  - All GPU jobs MUST run via `sbatch` or inside an `srun` allocation.
  - Place HuggingFace caches (`HF_HOME`), datasets, and indexes on high-capacity scratch/work storage (configured in `configs/slurm_cluster.yaml`), NOT `$HOME`.
  - **GPU Budget Allocation**:
    - Phase 1 (Micro-benchmarking & Branching Trace Recording): 1–2 GPUs per job.
    - Phase 2 (Mini End-to-End Ground-Truth Calibration): 2–3 GPUs on a single node (GPU 0: Shared Small-LLM vLLM/SGLang; GPU 1: Optional GR-SID + DLRM; Host CPU: Async Orchestrator + Search/ANN + Redis Feed Cache).
    - Phase 3 (Large-Scale Multi-GPU Simulation & Auto-Planner): **0 GPUs**, pure multi-core CPU Slurm partition.

---

## 3. Core Technical Requirements & Anti-Pitfall Rules

### Rule A: Zero Synthetic / Guessed Core Latency Numbers
- Every component model (Small-LLM Prefill/Decode, KV eviction recompute/offload, CPU orchestrator JSON/RPC overhead, ANN/Search, DLRM, and optional GR-SID Beam Search) MUST be calibrated from real measurements saved in `data/profiles/`.
- Simulator fidelity MUST be verified against the 2–3 GPU `ground_truth/` live deployment with **<10% relative error** on end-to-end p50/p99 latency and Goodput under open-loop arrival rates.

### Rule B: Strict Open-Loop Workload Generation
- NEVER use closed-loop fixed thread pools (e.g., `--max_workers 4`), which mask queueing avalanches.
- Implement an **Open-Loop Poisson Arrival Generator** supporting flash-sale bursts and heavy-tailed tool latency distributions (e.g., p90 = 1.60x–3.28x p50).

### Rule C: Explicit Academic Comparison Axes
The simulator MUST natively support toggling and comparing:
1. **Pipeline & Tool Topology Variants**:
   - `No-GR (Small-LLM + ANN + DLRM)` vs. `With-GR (Small-LLM + OneRec/SID + DLRM)` vs. `Adaptive Routing (Small-LLM dynamically chooses ANN vs. GR)`
   - `Static-Split` (dedicated LC & BE GPUs) vs. `Naive-Colocate` vs. `SOTA-Agent + Static-Prio` vs. `Dual-Mode Coordinated` (KV lease + chunked-prefill preemption + fallback backpressure + staleness-aware BE cancellation)
2. **Tool-Wait KV Retention Policies**:
   - Default LRU Evict & Recompute
   - Historical tool latency CDF-based KV-TTL Lease (Continuum / TAO style)
   - Semantic Eviction Hints (MSR Sutradhara style)
   - Async Host-DRAM Offload & Reload
3. **Evaluation Metrics (3D Pareto Frontier)**:
   - System: Max sustainable Goodput (QPS under SLA), LC p99 TTFT/TPOT/E2E, Feed p99 latency, Stage-by-stage Breakdown (Orchestrator CPU / Queue / Prefill / Decode / KV Recompute / ANN / GR / DLRM / Fallback), GPU utilization, Wasted BE Token Ratio, `$/1k req`.
   - Recommendation Utility: Effective `NDCG@K` / `pass^k` weighted by tool path (w/ vs. w/o GR), early-exit turn, and actual cache hit vs. fallback ratio.

---

## 4. Four-Phase Execution Roadmap

### Phase 1: Slurm Environment Discovery, Profiling & Branching Trace Recording
- Inspect Slurm partitions (`sinfo`), GPU models, Python/CUDA/container environment, and scratch storage; populate `configs/slurm_cluster.yaml`.
- Implement `profiler/llm_microbench.py` (`slurm/01_profile_small_llm.sbatch`): Profile 3B & 7B/8B models (TP=1) on vLLM/SGLang for Prefill/Decode latency, plus high-concurrency waiting-session KV eviction/recompute and DRAM offload overhead.
- Implement `profiler/tool_microbench.py` & `profiler/orchestrator_microbench.py` (`slurm/02_profile_tools.sbatch`): Profile concurrency vs. p50/p90/p99 curves for (a) Search/ANN (`τ-Rec` BM25 or `ShoppingBench` / FAISS), (b) DLRM/MF ranking, (c) optional OneRec-style 4-layer SID Beam Search (configurable beam widths 4/8/16/32), and (d) CPU orchestrator JSON/gRPC serialization overhead at 50–500 QPS.
- Implement `profiler/trace_tree_recorder.py` (`slurm/03_record_traces.sbatch`): Record >=500 multi-turn branching sessions capturing token lengths, tool calls, and quality metrics across paths (`ANN+DLRM`, `GR+DLRM`, `Turn-1/2 Early-Exit`, `Traditional Fallback`) into `data/traces/offline_trajectories.parquet`.

### Phase 2: Vidur-Extended Whole-Session Simulator & 2–3 GPU Ground-Truth Calibration
- Adapt `microsoft/vidur` predictors for TP=1 DP Small-LLM replicas (`rec_sim/core/vidur_adapter.py`).
- Build pluggable `ToolNode` registry (`tool_registry.py`), Whole-Session KV lifecycle (`session_engine.py`, `kv_eviction_policy.py`), and Feed cache/fallback engine (`feed_cache_fallback.py`).
- Deploy 2–3 GPU real mini-system (`ground_truth/run_mini_dual_mode.py`) and pass `<10%` fidelity error assertions in `tests/test_fidelity.py` (tested both with GR disabled and GR enabled).

### Phase 3: Auto-Planner (`Rec-Search`) & Large-Scale Insights
- Implement `rec_sim/planner/rec_search.py` (CPU Slurm batch job) using binary search over arrival QPS to optimize GPU allocation (`N_llm` vs. `N_gr` vs. `N_rank`), GR on/off toggle, KV policy, and cache sizing under fixed budget & SLA.
- Generate 3D Pareto curves answering concrete architectural questions (e.g., exact QPS/NDCG crossover where adding a GR pool beats scaling Small-LLM or Feed cache).

### Phase 4: Visual Blueprint Studio (`studio_ui/`)
- Build FastAPI bridge (`rec_sim/api/server.py`) + React Flow & ECharts frontend (`studio_ui/`).
- Users drag/toggle Gateway, Small-LLM Pool, Optional GR (OneRec/SID) Pool, ANN/DLRM Pool, and Feed Cache, adjust GPU counts and QPS sliders, and inspect real-time max QPS, stage-by-stage latency Breakdown, and bottleneck alerts.
