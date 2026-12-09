#!/bin/bash
#SBATCH --job-name=rec_v2_1gpu
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/rec_v2_1gpu_%j.out
#SBATCH --error=logs/rec_v2_1gpu_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/RecAgentSim
mkdir -p logs data/profiles

echo "=== [06b] v2.0 Single-GPU DLRM Parameter Grid + GPU Coarse + 1-GPU PCIe ==="
echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

.venv/bin/python profiler/v2_distributed_microbench.py \
  --mode single_gpu \
  --output-dir data/profiles

echo "=== [06b] DONE ==="
