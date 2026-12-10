#!/bin/bash
# Production Scale-Out Simulation Suite (16 -> 256 GPUs, 6 -> 80 Hosts, 0 GPU required)

#SBATCH --job-name=rec_scaleout_256g
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/results_scaleout
source "${PROJECT_DIR}/.venv/bin/activate"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "====== Production Scale-Out Simulation Suite (16 -> 256 GPUs) on $(hostname) ($(date)) ======"
python experiments/run_scaleout_experiments.py --workers 48 --output-dir data/results_scaleout
echo "====== Completed Scale-Out Simulation Suite ($(date)) ======"
