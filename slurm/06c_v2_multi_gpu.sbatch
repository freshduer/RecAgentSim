#!/bin/bash
#SBATCH --job-name=rec_v2_mgpu
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --output=logs/rec_v2_mgpu_%j.out
#SBATCH --error=logs/rec_v2_mgpu_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/RecAgentSim
mkdir -p logs data/profiles

echo "=== [06c] v2.0 Multi-GPU NCCL All-to-All + Multi-GPU PCIe/Host-DRAM Contention ==="
echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
nvidia-smi topo -m || true

export NCCL_DEBUG=WARN
export OMP_NUM_THREADS=4

.venv/bin/python profiler/v2_distributed_microbench.py \
  --mode multi_gpu \
  --output-dir data/profiles

echo "=== [06c] DONE ==="
