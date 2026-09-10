#!/bin/bash
# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.
#
# 2 h SMOKE TEST of the log-space precip path before committing 3 x 8 h to the real
# arms. Copy of train_ESFM_s_nm_zwd_precip.sh pointed at
# configs/config_ESFM_s_nm_zwd_precip_smoke.yaml (fresh log_dir, resume: false).
#
# What to check while / after it runs -- the numbers are what distinguishes the fixed
# path from the broken one, and each catches a different failure:
#
#  1. It starts at all. Reaching step 1 proves the dataset resolves `tp_mswep_log` to
#     the raw MSWEP variable via the extended-zarr fallback (utils/dataset.py
#     _resolve_surf_var_name) -- the path that previously set nothing and would now
#     raise. A ValueError naming LOG_TRANSFORM_VARS means the registry is out of sync.
#  2. wandb `tp_mswep_log` (the per-variable MAE, logged under the bare variable name)
#     should be O(0.1-1) and falling. The broken raw run sat near 1e-3 because the
#     normalised target was the constant -0.2972 with std 0.001 -- a tiny MAE there
#     meant "predicts the mean", not "predicts well".
#  3. No NaNs. kill_on_nan_detection is on; log1p/expm1 are the failure candidates if
#     the source data ever went negative (MSWEP min is 0.0, so this should hold).
#  4. Then infer and check the physical field, which is the actual bug we are chasing:
#     min == 0 exactly (inverse transform bounds at -eps = -0.01 mm, then
#     clip_surf_var_prediction snaps it to 0), max ~0.1-0.3 m, mean ~6e-4 m. The broken
#     run gave min -0.243 m and 48.6 % of mass below zero.
#
# Step 4 needs an inference run; scripts/inference/inference_ESFM_s_nm_zwd_precip.sh
# with the log_dir and config swapped to the _smoke variants will do it.

#SBATCH --job-name=train_ESFM_s_nm_zwd_precip_smoke          # short name for the job
#SBATCH --nodes=1                   # number of nodes
#SBATCH --ntasks-per-node=1         # run 1 task per node
#SBATCH --gpus-per-node=4           # GPUs per node
#SBATCH -c 72                       # CPU cores per task
#SBATCH --mem=460000                # memory per node
#SBATCH --exclusive
#SBATCH --time=2:00:00             # total run time (HH:MM:SS)
#SBATCH --account=a0196
##SBATCH --partition=debug          # use cluster default partition
#SBATCH --output=logs/train_ESFM_s_nm_zwd_precip_smoke.out  # output log file

# ------------------------------------------------------------------------------
# Environment setup
# (Adjust or remove lines to match your environment)
# ------------------------------------------------------------------------------
source /users/$USER/.wandb_env
export OMP_NUM_THREADS=4
ulimit -c 0  # disable core dumps
ulimit -t unlimited
export NCCL_CROSS_NIC=1
export NCCL_DEBUG="INFO"
# ------------------------------------------------------------------------------
# Rendezvous setup
# ------------------------------------------------------------------------------
master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR="$master_addr"
export MASTER_PORT=29501

node_rank=$SLURM_NODEID
nnodes=$SLURM_JOB_NUM_NODES

echo "================= SLURM Info ================="
echo "Run started at:    $(date)"
echo "SLURM_JOB_ID:      $SLURM_JOB_ID"
echo "SLURM_NODELIST:    $SLURM_JOB_NODELIST"
echo "MASTER_ADDR:       $MASTER_ADDR"
echo "MASTER_PORT:       $MASTER_PORT"
echo "Number of nodes:= " $SLURM_JOB_NUM_NODES
echo "node_rank:         $node_rank"
echo "Ntasks per node:= "  $SLURM_NTASKS_PER_NODE
echo "================================================"
set -x

# Set the working directory (users can modify this environment variable)
# Defaults to the directory sbatch was launched from (i.e. the repo root),
# falling back to the checkout location if that is unavailable.
workdir="${SLURM_SUBMIT_DIR:-/users/$USER/ESFM_zwd}"
export WORKDIR=${WORKDIR:-$workdir}
tomlpath="$WORKDIR/scripts/torchcontainer_clariden.toml"
export savedir="/iopsstor/scratch/cscs/$USER/ESFM_outputs"
echo "workdir: $workdir"
echo "Run started at:" $(date)

export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="6000"
export NCCL_BLOCKING_WAIT="1"
export NCCL_TIMEOUT="6000"

export FI_CXI_RDZV_GET_MIN=0 
export FI_CXI_RDZV_THRESHOLD=0 
export FI_CXI_RDZV_EAGER_SIZE=0


srun --ntasks=$nnodes \
     --ntasks-per-node=1 \
     --cpus-per-task=72 \
     --export=ALL \
     --environment=$tomlpath \
     -u -l \
  bash -c '
    cd $WORKDIR
    
    echo "[Node ${SLURM_PROCID}] Starting torchrun ..."
    echo "[Node ${SLURM_PROCID}] Environment:"
    echo "  MASTER_ADDR=$MASTER_ADDR"
    echo "  MASTER_PORT=$MASTER_PORT"
    echo "  SLURM_JOB_NUM_NODES=$SLURM_JOB_NUM_NODES"
    echo "  SLURM_PROCID=$SLURM_PROCID"
    echo "  PWD=$(pwd)"
    echo "  PYTHONPATH=$PYTHONPATH"

    set -x  # Enable command printing

    # Patch throughput.py to map GH200 to H100 SXM
    sed -i '\''/chip = device_name.lower()/a\        # map GH200 Superchip to H100 SXM so we pick up HBM3 flops\n        if "gh200" in chip:\n            chip = "h100 sxm"'\'' /usr/local/lib/python3.10/dist-packages/lightning/fabric/utilities/throughput.py


    python3 -c "import torch; print(f\"Torch version: {torch.__version__}\")"
    python3 -c "import torch; print(f\"CUDA available: {torch.cuda.is_available()}\")"
    torchrun \
      --nnodes=$SLURM_JOB_NUM_NODES \
      --node_rank=$SLURM_PROCID \
      --nproc_per_node=4 \
      --rdzv_id=42 \
      --rdzv_backend=c10d \
      --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
      train.py \
        --config ./configs/config_ESFM_s_nm_zwd_precip_smoke.yaml \
        --num_nodes $SLURM_JOB_NUM_NODES \
        2>&1
'

echo "Run finished at: $(date)"