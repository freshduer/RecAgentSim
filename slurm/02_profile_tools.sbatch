#!/bin/bash
# Phase 1 Job 02: Pluggable RecTools (ANN/BM25+FAISS, DLRM, Optional GR-SID) & CPU Orchestrator Profiling
# GPU budget: 1 GPU (V100S 32GB on `long` has immediate availability; works on L40S/A100/RTX4090 too)

#SBATCH --job-name=rec_p1_tools
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# ── Conda Initialization ──────────────────────────────────────────────────────
__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null || true)"
if [ -n "$__conda_setup" ]; then
    eval "$__conda_setup"
elif [ -f "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh" ]; then
    . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"
else
    export PATH="/home/comp/cswjyu/anaconda3/bin:$PATH"
fi
unset __conda_setup

conda activate onerec-infer

# ── Network Proxy & Large Local Scratch Caches ───────────────────────────────
export http_proxy="${http_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"

export RECAGENTSIM_CACHE_ROOT="/tmp/cswjyu_recagentsim_cache"
export HF_HOME="${RECAGENTSIM_CACHE_ROOT}/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${RECAGENTSIM_CACHE_ROOT}/torch"
export VLLM_CACHE_ROOT="${RECAGENTSIM_CACHE_ROOT}/vllm"
export TRITON_CACHE_DIR="${RECAGENTSIM_CACHE_ROOT}/triton"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${TORCH_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"

export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/profiles

echo "====== Phase 1.2a: Pluggable RecTools Micro-benchmark ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Host: $(hostname) | Python: $(which python)"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader

python profiler/tool_microbench.py \
  --topology configs/topology_dual_mode.yaml \
  --cluster-config configs/slurm_cluster.yaml \
  --gr-model "${REC_GR_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
  --dtype auto \
  --ann-catalog-size 50000 \
  --ann-concurrencies "1,4,8,16,32,64" \
  --dlrm-batches "1,4,8,16,32,64,128" \
  --dlrm-k-candidates 100 \
  --gr-beams "4,8,16,32" \
  --gr-concurrencies "1,4,8,16" \
  --requests-per-point 64 \
  --gr-requests-per-point 16 \
  --output-dir data/profiles \
  --cache-root "${RECAGENTSIM_CACHE_ROOT}"

echo "====== Phase 1.2b: Control-Plane CPU Orchestrator Micro-benchmark ($(date)) ======"
python profiler/orchestrator_microbench.py \
  --qps-levels "50,100,200,300,400,500" \
  --duration-seconds 6.0 \
  --history-turns 3 \
  --output-dir data/profiles

echo "====== Completed Phase 1.2 ($(date)) ======"
ls -lh data/profiles/tool_*.csv data/profiles/orchestrator_overhead.csv
