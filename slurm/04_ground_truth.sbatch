#!/bin/bash
# Phase 2 Job 04: Mini End-to-End 3x V100S-32GB Isolated Ground-Truth Calibration Deployment
# Single-node 3-GPU homogeneous isolated deployment matching Phase 1 V100S-32GB profiles:
#   - GPU 0: Shared Small-LLM vLLM server (Qwen2.5-3B-Instruct, TP=1, float16, --max-num-seqs 32)
#   - GPU 1: Dedicated isolated gRPC DLRM worker (PyTorch DLRM, zero GR-SID GIL interference)
#   - GPU 2: Dedicated isolated gRPC GR-SID worker (4-layer OneRec Prefix-Trie Beam=16)
#   - Host CPU: Async gRPC orchestrator + real 1,000,000-item FAISS IVF-Flat + Feed Cache

#SBATCH --job-name=rec_p2_gt_cal
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100s:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/ground_truth

# ── Activate Isolated vLLM-Compatible Virtual Environment (.venv) ─────────────
source "${PROJECT_DIR}/.venv/bin/activate"

# ── Network Proxy & Local Scratch Cache Guard (/tmp >= 50GB) ──────────────────
export http_proxy="${http_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"
export GRPC_ENABLE_FORK_SUPPORT=0

AVAIL_TMP_GB=$(df -BG --output=avail /tmp | tail -n 1 | tr -dc '0-9')
echo "Local /tmp available space: ${AVAIL_TMP_GB} GB"
if [ "${AVAIL_TMP_GB}" -lt 50 ]; then
    echo "[ERROR] /tmp has only ${AVAIL_TMP_GB}GB free (<50GB required); aborting."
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
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60

echo "====== Phase 2: 3x V100S Isolated Ground-Truth Calibration ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Host: $(hostname) | Python: $(which python)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
df -h /tmp

python ground_truth/run_mini_dual_mode.py \
  --cluster-config configs/slurm_cluster.yaml \
  --trace-parquet data/traces/offline_trajectories.parquet \
  --llm-model "Qwen/Qwen2.5-3B-Instruct" \
  --gr-model "Qwen/Qwen2.5-0.5B-Instruct" \
  --ann-catalog-size 1000000 \
  --beam-width 16 \
  --max-num-seqs 32 \
  --output-dir data/ground_truth \
  --cache-root "${RECAGENTSIM_CACHE_ROOT}"

echo "====== Running Phase 2 <10% Fidelity Assertions ($(date)) ======"
pytest -v -s tests/test_fidelity.py

echo "====== Completed Phase 2 Ground-Truth Calibration ($(date)) ======"
ls -lh data/ground_truth/
