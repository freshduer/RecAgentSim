#!/bin/bash
# Phase 2 Job 04: Mini End-to-End Homogeneous V100S-32GB Isolated Ground-Truth Calibration
# Uses 2 currently idle V100S-32GB GPUs across 2 nodes (e.g., gpu23 + gpu24, 1x V100S/node):
#   - Node 0 (GPU 0): Shared Small-LLM vLLM server (Qwen2.5-3B-Instruct, TP=1, float16, --max-num-seqs 32)
#                     + Host CPU Orchestrator + real 1,000,000-item FAISS IVF-Flat + Feed Cache
#   - Node 1 (GPU 1): TWO completely separate OS processes (separate Python GILs & gRPC threadpools):
#                     1) Isolated gRPC DLRM worker (--worker-dlrm)
#                     2) Isolated gRPC GR-SID worker (--worker-gr, 4-layer OneRec Beam=16)

#SBATCH --job-name=rec_p2_gt_cal
#SBATCH --partition=long
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/ground_truth

# ── Activate Isolated vLLM-Compatible Virtual Environment (.venv) ─────────────
source "${PROJECT_DIR}/.venv/bin/activate"

# ── Resolve Node 0 (LLM + Orchestrator) & Node 1 (Isolated DLRM + GR Workers) ─
mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
NODE0="${NODES[0]}"
NODE1="${NODES[1]}"
NODE1_IP=$(getent hosts "${NODE1}" | awk '{print $1}' | head -n 1)
DLRM_PORT=$((45000 + (SLURM_JOB_ID % 1000)))
GR_PORT=$((46000 + (SLURM_JOB_ID % 1000)))

# ── Network Proxy & Local Scratch Cache Guard (/tmp >= 50GB) ──────────────────
export http_proxy="${http_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.comp.hkbu.edu.hk:8080}"
export no_proxy="localhost,127.0.0.1,::1,${NODE0},${NODE1},${NODE1_IP}"
export NO_PROXY="${no_proxy}"
export GRPC_ENABLE_FORK_SUPPORT=0

AVAIL_TMP_GB=$(df -BG --output=avail /tmp | tail -n 1 | tr -dc '0-9')
echo "Node 0 (${NODE0}) /tmp available space: ${AVAIL_TMP_GB} GB"
if [ "${AVAIL_TMP_GB}" -lt 50 ]; then
    echo "[ERROR] ${NODE0}:/tmp has only ${AVAIL_TMP_GB}GB free (<50GB required); aborting."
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
export OMP_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60

echo "====== Phase 2: 2-Node x 1x V100S Isolated Ground-Truth Calibration ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Node0 (vLLM+Orch): ${NODE0} | Node1 (DLRM+GR): ${NODE1} (${NODE1_IP})"
echo "Remote gRPC Endpoints: DLRM=${NODE1_IP}:${DLRM_PORT} | GR-SID=${NODE1_IP}:${GR_PORT}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader

# Launch BOTH isolated OS worker processes on Node 1 in a single srun step (separate Python GILs!)
srun --nodes=1 --ntasks=1 -w "${NODE1}" bash -c "
set -euo pipefail
cd '${PROJECT_DIR}'
source '${PROJECT_DIR}/.venv/bin/activate'
AVAIL1=\$(df -BG --output=avail /tmp | tail -n 1 | tr -dc '0-9')
echo \"Node 1 (${NODE1}) /tmp available space: \${AVAIL1} GB\"
if [ \"\${AVAIL1}\" -lt 50 ]; then
    echo \"[ERROR] ${NODE1}:/tmp has only \${AVAIL1}GB free (<50GB required); aborting.\"
    exit 1
fi
mkdir -p '${HF_HOME}' '${HUGGINGFACE_HUB_CACHE}' '${TORCH_HOME}' '${VLLM_CACHE_ROOT}' '${TRITON_CACHE_DIR}'
python ground_truth/run_mini_dual_mode.py \
  --worker-dlrm --bind-host 0.0.0.0 --worker-port ${DLRM_PORT} --dtype float16 \
  > data/ground_truth/dlrm_gpu1.log 2>&1 &
PID_DLRM=\$!
python ground_truth/run_mini_dual_mode.py \
  --worker-gr --bind-host 0.0.0.0 --worker-port ${GR_PORT} \
  --cluster-config configs/slurm_cluster.yaml \
  --gr-model 'Qwen/Qwen2.5-0.5B-Instruct' \
  --beam-width 16 --dtype float16 --cache-root '${RECAGENTSIM_CACHE_ROOT}' \
  > data/ground_truth/gr_gpu2.log 2>&1 &
PID_GR=\$!
trap 'kill \${PID_DLRM} \${PID_GR} 2>/dev/null || true' EXIT TERM INT
wait \${PID_DLRM} \${PID_GR}
" &
REMOTE_SRUN_PID=$!

cleanup_remote() {
    kill "${REMOTE_SRUN_PID}" 2>/dev/null || true
    wait "${REMOTE_SRUN_PID}" 2>/dev/null || true
}
trap cleanup_remote EXIT

# Run main orchestrator + GPU-0 vLLM on Node 0
python ground_truth/run_mini_dual_mode.py \
  --cluster-config configs/slurm_cluster.yaml \
  --trace-parquet data/traces/offline_trajectories.parquet \
  --llm-model "Qwen/Qwen2.5-3B-Instruct" \
  --gr-model "Qwen/Qwen2.5-0.5B-Instruct" \
  --ann-catalog-size 1000000 \
  --beam-width 16 \
  --max-num-seqs 32 \
  --dlrm-endpoint "${NODE1_IP}:${DLRM_PORT}" \
  --gr-endpoint "${NODE1_IP}:${GR_PORT}" \
  --output-dir data/ground_truth \
  --cache-root "${RECAGENTSIM_CACHE_ROOT}"

cleanup_remote

echo "====== Running Phase 2 <10% Fidelity Assertions ($(date)) ======"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v -s tests/test_fidelity.py

echo "====== Completed Phase 2 Ground-Truth Calibration ($(date)) ======"
ls -lh data/ground_truth/
