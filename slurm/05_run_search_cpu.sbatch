#!/bin/bash
# Phase 3 Job 05: Pure-CPU Multi-Core Auto-Planner & 4 Paper Experiments (0 GPU)
# Runs Vidur-Search parallel binary search & large-scale (16-32x V100S equivalent)
# simulations across 48 CPU cores, saving CSVs to data/results_phase3/ and
# publication-grade PDF/PNG figures to figures/.

#SBATCH --job-name=rec_p3_search_cpu
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/results_phase3 figures

# ── Activate Isolated Virtual Environment (.venv) — Strictly 0 GPU ────────────
source "${PROJECT_DIR}/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8

WORKERS="${SLURM_CPUS_PER_TASK:-48}"

echo "====== Phase 3: Pure-CPU Auto-Planner & 4 Paper Experiments ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID:-local} | Host: $(hostname) | CPUs: ${WORKERS} | Mem: 96G | GPUs: 0"
echo "Python: $(which python)"

python experiments/run_phase3_experiments.py \
  --profile-dir data/profiles \
  --trace-parquet data/traces/offline_trajectories.parquet \
  --output-dir data/results_phase3 \
  --workers "${WORKERS}"

echo "====== Generating MLSys/EuroSys Figures ($(date)) ======"
python experiments/plot_phase3_figures.py \
  --results-dir data/results_phase3 \
  --figures-dir figures

echo "====== Completed Phase 3 Experiments & Figures ($(date)) ======"
ls -lh data/results_phase3/ figures/
