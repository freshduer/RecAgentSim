#!/bin/bash
# Real Cross-Node 2x V100S NCCL All-to-All Validation (gpu23 <-> gpu24 over 20 Gbps NIC)

#SBATCH --job-name=rec_v100s_xnode_nccl
#SBATCH --partition=long
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
PROJECT_DIR="/home/comp/cswjyu/orion-yuwenjun/RecAgentSim"
cd "${PROJECT_DIR}"
mkdir -p logs data/validation_v3
source "${PROJECT_DIR}/.venv/bin/activate"

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
MASTER_NODE="${NODES[0]}"
MASTER_IP=$(getent ahostsv4 "${MASTER_NODE}" | awk '{print $1}' | head -n 1)
MASTER_PORT=$((29600 + (SLURM_JOB_ID % 400)))

export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="^lo,docker0"

echo "====== Real 2-Node Cross-Node V100S NCCL All-to-All ($(date)) ======"
echo "Job ID: ${SLURM_JOB_ID} | Nodes: ${NODES[*]} | Master: ${MASTER_IP}:${MASTER_PORT}"

srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c "
  set -euo pipefail
  cd '${PROJECT_DIR}'
  source '${PROJECT_DIR}/.venv/bin/activate'
  python profiler/multinode_v100s_nccl_bench.py \
    --mode inter_node \
    --master-addr '${MASTER_IP}' \
    --master-port ${MASTER_PORT} \
    --rank \"\${SLURM_PROCID}\" \
    --world-size 2 \
    --local-rank 0 \
    --output-dir data/validation_v3
"
echo "====== Done Cross-Node V100S NCCL ($(date)) ======"
