#!/bin/bash
#SBATCH --job-name=rec_v2_cpu
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/rec_v2_cpu_%j.out
#SBATCH --error=logs/rec_v2_cpu_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/RecAgentSim
mkdir -p logs data/profiles

echo "=== [06a] v2.0 CPU Scaling + ANN Sharding + FeatureStore/Coarse + TCP BW ==="
echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID} | CPUs: ${SLURM_CPUS_PER_TASK}"
lscpu | grep -E "Model name|CPU\(s\):|NUMA" || true

export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

.venv/bin/python profiler/v2_distributed_microbench.py \
  --mode cpu \
  --output-dir data/profiles

echo "=== [06a] DONE ==="
