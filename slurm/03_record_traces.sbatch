#!/bin/bash
# Phase 1 Job 03: Offline Multi-Turn Branching Trajectory Tree Recording (>=500 sessions)
# GPU budget: 1 GPU (L40S 46GB on `short`, or override with `--partition=long --gres=gpu:v100s:1`)

#SBATCH --job-name=rec_p1_traces
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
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
export TOKENIZERS_PARALLELISM=false

PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/traces

echo "====== Phase 1.3: Offline Branching Trajectory Recording ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Host: $(hostname) | Python: $(which python)"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader

python profiler/trace_tree_recorder.py \
  --cluster-config configs/slurm_cluster.yaml \
  --model "${REC_TRACE_MODEL:-Qwen/Qwen2.5-3B-Instruct}" \
  --backend "${REC_LLM_BACKEND:-auto}" \
  --dtype auto \
  --num-sessions 512 \
  --gr-beam-width 16 \
  --output-path data/traces/offline_trajectories.parquet \
  --cache-root "${RECAGENTSIM_CACHE_ROOT}"

echo "====== Completed Phase 1.3 ($(date)) ======"
ls -lh data/traces/offline_trajectories.parquet
