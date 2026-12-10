#!/bin/bash
# Real 9-Physical-Node Distributed Multi-Shard ANN Scatter-Gather Validation (0 GPU)
# Node 0: Gateway + RecAgentSim v3.2 comparator
# Nodes 1..8: 8 isolated physical FAISS-IVF shard servers (up to 8M vectors across 8 hosts over 20Gbps NIC)

#SBATCH --job-name=rec_9node_ann
#SBATCH --partition=long
#SBATCH --nodes=9
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/validation_v3
source "${PROJECT_DIR}/.venv/bin/activate"

export CUDA_VISIBLE_DEVICES=""
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
GW_NODE="${NODES[0]}"
BASE_PORT=$((47200 + (SLURM_JOB_ID % 400) * 10))

ENDPOINTS=""
PIDS=()
NO_PROXY_LIST="localhost,127.0.0.1,::1,${GW_NODE}"

echo "====== Real 9-Physical-Node Distributed ANN Scatter-Gather Validation ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Gateway: ${GW_NODE} | Shards: ${NODES[*]:1}"

for i in $(seq 1 8); do
    SH_NODE="${NODES[$i]}"
    SH_IP=$(getent hosts "${SH_NODE}" | awk '{print $1}' | head -n 1)
    PORT=$((BASE_PORT + i))
    NO_PROXY_LIST="${NO_PROXY_LIST},${SH_NODE},${SH_IP}"
    if [ -n "${ENDPOINTS}" ]; then
        ENDPOINTS="${ENDPOINTS},"
    fi
    ENDPOINTS="${ENDPOINTS}${SH_IP}:${PORT}"

    srun --nodes=1 --ntasks=1 -w "${SH_NODE}" bash -c "
      set -euo pipefail
      cd '${PROJECT_DIR}'
      source '${PROJECT_DIR}/.venv/bin/activate'
      export CUDA_VISIBLE_DEVICES=''
      export OPENBLAS_NUM_THREADS=1
      export MKL_NUM_THREADS=1
      python profiler/multinode_ann_scatter_gather_val.py \
        --worker --rank $((i-1)) --bind-host 0.0.0.0 --port ${PORT} --max-threads 16 \
        > logs/rec_9node_shard_$((i-1))_${SLURM_JOB_ID}.log 2>&1
    " &
    PIDS+=($!)
done

export no_proxy="${NO_PROXY_LIST}"
export NO_PROXY="${NO_PROXY_LIST}"

cleanup() {
    for p in "${PIDS[@]}"; do
        kill "$p" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python profiler/multinode_ann_scatter_gather_val.py \
  --gateway \
  --endpoints "${ENDPOINTS}" \
  --output-dir data/validation_v3

cleanup
echo "====== Completed 9-Node Real Distributed ANN Validation ($(date)) ======"
