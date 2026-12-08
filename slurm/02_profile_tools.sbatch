#!/bin/bash
# Phase 1 Job 02: Pluggable RecTools (100K-1M ANN/BM25+FAISS, DLRM, Optional GR-SID) & CPU Orchestrator Profiling
# Unified Homogeneous GPU: 1x L40S (46GB, BF16, FlashAttention-2) on `short` (aligns with gpu20/gpu21 2x L40S Phase 2 nodes)

#SBATCH --job-name=rec_p1_tools
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/profiles

# ── Activate Isolated vLLM-Compatible Virtual Environment (.venv) ─────────────
source "${PROJECT_DIR}/.venv/bin/activate"

# ── Network Proxy & Local Scratch Cache Guard (/tmp >= 50GB) ──────────────────
export http_proxy="${http_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"

AVAIL_TMP_GB=$(df -BG --output=avail /tmp | tail -n 1 | tr -dc '0-9')
echo "Local /tmp available space: ${AVAIL_TMP_GB} GB"
if [ "${AVAIL_TMP_GB}" -lt 50 ]; then
    echo "[ERROR] /tmp has only ${AVAIL_TMP_GB}GB free (<50GB required); aborting to prevent disk exhaustion."
    exit 1
fi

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

echo "====== Phase 1.2a: Pluggable RecTools Micro-benchmark (100K-1M ANN + DLRM + GR-SID) ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Host: $(hostname) | Python: $(which python)"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
df -h /tmp

python profiler/tool_microbench.py \
  --topology configs/topology_dual_mode.yaml \
  --cluster-config configs/slurm_cluster.yaml \
  --gr-model "${REC_GR_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
  --dtype auto \
  --ann-scales "100000,500000,1000000" \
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
