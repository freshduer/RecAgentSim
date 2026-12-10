# RecAgentSim (Rec-Vidur) v3.2

Performance-first discrete-event simulator and visual workbench for capacity planning and bottleneck diagnosis of **distributed RecSys** (0-LLM) and **agentic RecSys** (small LLM + RecSys DAG) clusters.

- **Typed multi-instance DAG**: ANN recall (sharded), Feature Store, Coarse Ranker, DLRM (HBM / Host DRAM / Remote PS / Hybrid HBM cache), GR-OneRec, small-LLM pool, Feed cache, custom stages. The LLM can be removed entirely.
- **Physical-node placement**: fixed fleet or auto-provision, 4D resources (GPU/CPU/DRAM/NIC), per-node OOM audit.
- **Heterogeneous GPUs (v3.2)**: per-node-group GPU type (V100S / RTX4090 measured; A100 / L40S priors) and single-model multi-GPU mix.
- **Soft timeouts**, real trace replay (CSV/JSONL), optional user-supplied quality profile.
- **Capacity tools**: `Find Max Capacity`, `Right-Size Current DAG` (BOM diff), 4D grid planner, live progress/ETA.
- Reports systems KPIs only: goodput, p50/p90/p99, TTFT, per-stage breakdown, utilization, `$/hr`, `$/1k req`.

## Demo video

Walkthrough of how to use RecAgentSim Studio (~94 s):

https://github.com/user-attachments/assets/0098dcc0-5aeb-42f0-a13d-98459dfa4552



## Quickstart

```bash
# build frontend once (Node >= 20)
cd studio_ui && npm ci && npm run build && cd ..

# start Studio (CPU only) -> http://localhost:8000  (API docs at /docs)
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  .venv/bin/python -m uvicorn rec_sim.api.server:app --host 127.0.0.1 --port 8000

# remote/Slurm: ssh -N -L 8000:127.0.0.1:8000 <user>@<login-host>

# tests
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/
```

Studio ships 5 progressive presets (1 · Small 4-GPU 0-LLM → 2 · Medium 12-GPU → 3 · Large 16-GPU GR+DLRM split → 4 · XLarge 20-GPU heterogeneous → 5 · Future 24-GPU agentic).

Studio UI notes:
- The UI and all backend diagnostics/suggestions are in English by default; use the **EN | 中** toggle in the top bar to switch to Chinese (choice is saved in the browser; English mode is never altered). Backend-generated messages are translated client-side via templates in `studio_ui/src/i18n.tsx`; untranslated strings stay English — add entries there to extend coverage.
- After changing backend code, restart `uvicorn`; after changing frontend code, re-run `npm run build`.
- "Find Max Capacity" probes the load-vs-p99 curve and reports the max sustainable QPS and top bottlenecks.

Full UI guide and tutorials (中文): [docs/STUDIO_GUIDE_AND_TUTORIAL.md](docs/STUDIO_GUIDE_AND_TUTORIAL.md).

## Repository layout

| Path | Contents |
|---|---|
| `rec_sim/core/` | DES engine, placement, 4D resource models, LLM predictors, capacity planner |
| `rec_sim/planner/`, `rec_sim/api/`, `studio_ui/` | Auto-planner, FastAPI server, React Studio |
| `profiler/`, `data/profiles/` | Real-hardware microbenchmarks and measured CSV profiles |
| `ground_truth/`, `slurm/` | Real-cluster runners and sbatch scripts |
| `experiments/`, `data/validation_v3/`, `figures/` | Validation scripts, reports, figures (`figures/vldb/` via `experiments/plot_vldb_paper_figs.py`) |

## Validation (measured vs. simulated)

**End-to-end, 3× V100S** (Qwen2.5-3B vLLM + FAISS ANN + DLRM + GR-OneRec, 6 load scenarios; [report](data/validation_v3/v100s_deep_fidelity_report.json), [Fig. 5](figures/fig5_v100s_deep_fidelity_cdf_ts_ablation.png)):

| Metric | Result |
|---|---|
| LC E2E p50 / p99 error (mean) | 6.96% / 8.40% |
| Normalized Wasserstein-1 | 7.24% |
| Per-request correlation (same `req_id`) | r = 0.995 |
| 10 s time-series correlation | r = 0.998 |
| Cross-scenario ranking | Spearman ρ = 1.0 |
| Ablation: no queueing / no batch slowdown (p99 err) | 71.2% / 22.4% |

Known gaps: LC TTFT p99 is overestimated ~25% in the medium-load transition; sub-10 ms stages are ~1–2 ms faster than real; GR-SID mean under heavy queueing is -18%.

**Heterogeneous GPU and hybrid cache** ([report](data/validation_v3/hetero_gpu_hybrid_cache_report.json), [Fig. 6](figures/fig6_hetero_gpu_and_hybrid_cache_validation.png)):

| Item | Result |
|---|---|
| RTX 4090 vs V100S speedup (measured) | LLM prefill 2.17×, decode 2.32×, DLRM HBM 2.73×, DRAM 2.30× |
| 4090 DLRM prediction, 216 points | median err 5.68%, ρ = 0.993 |
| Hybrid HBM cache law, intermediate hit rates | median err 8.04% (V100S) / 9.00% (4090), ρ > 0.99 |

A100 / L40S use architecture priors (`calibrated=False`). To calibrate: `sbatch --gres=gpu:a100:1 slurm/08_hetero_gpu_validation.sbatch`.

**Scope**: the LLM/ANN/DLRM/GR core is end-to-end validated on V100S. Multi-node distribution (sharding, All-to-All, NIC/PCIe contention) is component-calibrated and analytically composed, not end-to-end multi-node validated. Not modeled: cross-rack switch effects, TP>1 LLM collectives, NUMA pinning.

## Paper experiments (`data/results_phase3/`, Figs. 1–4)

- Flash-sale storm: DualMode-Coordinated goodput +38–52% over SOTA-Prio, 4.1–6.4× over Static-Split.
- GR-OneRec + Turn-2 early exit: LC p99 -52%.
- Qwen2.5-7B HBM cliff: async DRAM-offload cuts p99 3.58× and removes all 1,348 evictions.
- gRPC vs HTTP/1.1+JSON: Feed p99 7.9 ms vs 69.7 ms at 648 QPS.

The previous long README is kept at [docs/README_FULL_v3.0_archive.md](docs/README_FULL_v3.0_archive.md).
