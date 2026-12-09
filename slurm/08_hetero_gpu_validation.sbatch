#!/bin/bash
# Heterogeneous GPU Calibration + Real DLRM Hybrid HBM Hot-Cache Ground-Truth Validation
# Can be submitted with `--gres=gpu:rtx4090:1` or `--gres=gpu:v100s:1` (or L40S / A100)

#SBATCH --job-name=rec_hetero_gpu
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/RecAgentSim
mkdir -p logs data/profiles data/validation_v3

source .venv/bin/activate
export http_proxy="${http_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="${no_proxy}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max --format=csv
python profiler/hetero_gpu_and_hybrid_cache_bench.py --output-dir data/profiles
