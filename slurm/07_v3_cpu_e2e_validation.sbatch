#!/bin/bash
# 0-GPU Multi-Node Distributed Pure-RecSys Real-Cluster Validation (Proof 1 & Proof 2)
# Uses 3 real physical Slurm nodes (0 GPU, 32 CPUs & 96GB RAM per node) over real 20 Gbps NIC:
#   - Node 0: Real Control Plane Gateway + Deterministic Open-Loop Replayer + RecAgentSim v3.0
#   - Node 1: Real 1,000,000-vector Multi-Shard FAISS-IVF ANN Worker (gRPC + HTTP/JSON + Soft Timeout)
#   - Node 2: Real 100K Feature Store (raw payload over 20Gbps NIC) + CPU Coarse Ranker MLP Worker

#SBATCH --job-name=rec_v3_cpu_val
#SBATCH --partition=long
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/validation_v3 figures

source "${PROJECT_DIR}/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
export GRPC_ENABLE_FORK_SUPPORT=0
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
NODE0="${NODES[0]}"
NODE1="${NODES[1]}"
NODE2="${NODES[2]}"
NODE1_IP=$(getent hosts "${NODE1}" | awk '{print $1}' | head -n 1)
NODE2_IP=$(getent hosts "${NODE2}" | awk '{print $1}' | head -n 1)

ANN_GRPC_PORT=$((47100 + (SLURM_JOB_ID % 500)))
ANN_HTTP_PORT=$((47600 + (SLURM_JOB_ID % 500)))
RANK_GRPC_PORT=$((48100 + (SLURM_JOB_ID % 500)))
RANK_HTTP_PORT=$((48600 + (SLURM_JOB_ID % 500)))

export no_proxy="localhost,127.0.0.1,::1,${NODE0},${NODE1},${NODE2},${NODE1_IP},${NODE2_IP}"
export NO_PROXY="${no_proxy}"

echo "====== 0-GPU 3-Node Distributed RecSys Validation ($(date)) ======"
echo "Job ID : ${SLURM_JOB_ID}"
echo "Node 0 (Gateway + Sim)   : ${NODE0}"
echo "Node 1 (ANN 1M Shards)   : ${NODE1} (${NODE1_IP}:${ANN_GRPC_PORT} / :${ANN_HTTP_PORT})"
echo "Node 2 (FS + Coarse MLP) : ${NODE2} (${NODE2_IP}:${RANK_GRPC_PORT} / :${RANK_HTTP_PORT})"

# Launch Worker 1 (Node 1: Real 1M Multi-Shard FAISS ANN)
srun --nodes=1 --ntasks=1 -w "${NODE1}" bash -c "
set -euo pipefail
cd '${PROJECT_DIR}'
source '${PROJECT_DIR}/.venv/bin/activate'
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python ground_truth/run_distributed_cpu_recsys_gt.py \
  --worker-ann --bind-host 0.0.0.0 \
  --grpc-port ${ANN_GRPC_PORT} --http-port ${ANN_HTTP_PORT} \
  > data/validation_v3/worker_ann_node1.log 2>&1
" &
PID_N1=$!

# Launch Worker 2 (Node 2: Real Feature Store + CPU Coarse Ranker)
srun --nodes=1 --ntasks=1 -w "${NODE2}" bash -c "
set -euo pipefail
cd '${PROJECT_DIR}'
source '${PROJECT_DIR}/.venv/bin/activate'
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python ground_truth/run_distributed_cpu_recsys_gt.py \
  --worker-rank --bind-host 0.0.0.0 \
  --grpc-port ${RANK_GRPC_PORT} --http-port ${RANK_HTTP_PORT} \
  > data/validation_v3/worker_rank_node2.log 2>&1
" &
PID_N2=$!

cleanup() {
    kill "${PID_N1}" "${PID_N2}" 2>/dev/null || true
    wait "${PID_N1}" "${PID_N2}" 2>/dev/null || true
}
trap cleanup EXIT

# Run Node 0 Orchestrator + Exact 1:1 RecAgentSim v3.0 Comparator + Closed-Loop Right-Size
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python ground_truth/run_distributed_cpu_recsys_gt.py \
  --orchestrator \
  --ann-grpc "${NODE1_IP}:${ANN_GRPC_PORT}" \
  --ann-http "${NODE1_IP}:${ANN_HTTP_PORT}" \
  --rank-grpc "${NODE2_IP}:${RANK_GRPC_PORT}" \
  --rank-http "${NODE2_IP}:${RANK_HTTP_PORT}" \
  --cpu-node-cores 32 \
  --output-dir data/validation_v3

cleanup
echo "====== Completed 0-GPU 3-Node Validation ($(date)) ======"
