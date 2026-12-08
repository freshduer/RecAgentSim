#!/bin/bash
# Phase 1 Job 01: Strict vLLM Small-LLM (3B & 7B, TP=1 + Chunked Prefill) Prefill/Decode & KV Lifecycle Profiling
# Unified Homogeneous GPU: 1x V100S (32GB, FP16 vLLM V0+XFormers) on `long` (aligns with gpu23/gpu24 4x V100S Phase 2 nodes)

#SBATCH --job-name=rec_p1_small_llm
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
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
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60

echo "====== Phase 1.1: Strict vLLM Small-LLM Micro-benchmark ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Host: $(hostname) | Python: $(which python)"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
df -h /tmp

MODELS="${REC_LLM_MODELS:-Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-7B-Instruct}"

python profiler/llm_microbench.py \
  --models "${MODELS}" \
  --backend vllm \
  --dtype auto \
  --chunked-prefill-size 512 \
  --max-model-len 4096 \
  --prefill-lengths "128,256,512,1024,2048,4096" \
  --prefill-batches "1,2,4,8,16" \
  --decode-contexts "128,512,1024,2048" \
  --decode-batches "1,4,8,16,32" \
  --decode-tokens 32 \
  --kv-contexts "512,1024,2048,4096" \
  --waiting-sessions "1,8,16,32,64,128" \
  --warmup-iters 2 \
  --measure-iters 5 \
  --output-dir data/profiles \
  --cache-root "${RECAGENTSIM_CACHE_ROOT}"

echo "====== Completed Phase 1.1 ($(date)) ======"
ls -lh data/profiles/llm_*.csv
