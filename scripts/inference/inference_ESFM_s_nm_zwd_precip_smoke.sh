#!/bin/bash
# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.
#
# SMOKE-TEST inference: the last of the four checks on the log-space precip path (see
# scripts/training/train_ESFM_s_nm_zwd_precip_smoke.sh). Training cleared checks 1-3
# (starts, tp_mswep_log MAE 1.00 -> 0.28 vs a 0.890 median-predictor baseline, no NaNs).
# This run covers check 4: that the *physical* field coming out the other side is sane.
#
# NOT a scientific run and not comparable to anything -- it exists to be inspected:
#   min == 0 exactly    (inverse transform bounds at -eps = -0.01 mm, then
#                        clip_surf_var_prediction snaps to 0)
#   max  ~0.1-0.3 m     (MSWEP's own record max over 2020 is 0.32 m)
#   mean ~6e-4 m        (MSWEP climatology is 5.91e-4)
# The broken raw-tp_mswep run gave min -0.243 m with 48.6 % of mass below zero.
#
# --subset_n 48 rather than the real arms' 6: this only needs enough samples to see the
# distribution, and a smaller stride buys nothing when no ETS is being computed. Cheaper
# and smaller than the ~44 GB / 7-9 min of the real runs.
#
# Checkpoint: the 2 h budget only reached step 2833, so there is no multiple-of-5000
# checkpoint. inference.py:649 falls back to the last multiple of 100, i.e. step 2500.
# See docs/zwd_next_steps.md, Step 4.

#SBATCH --job-name=inference_ESFM_s_nm_zwd_precip_smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 72
#SBATCH --mem=460000
#SBATCH --exclusive
#SBATCH --time=0:30:00
#SBATCH --account=ab016
#SBATCH --partition=debug
#SBATCH --output=logs/inference_ESFM_s_nm_zwd_precip_smoke%j.out

source /users/$USER/.wandb_env
export OMP_NUM_THREADS=4
ulimit -c 0
ulimit -t unlimited
export NCCL_CROSS_NIC=1
export NCCL_DEBUG="INFO"

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR="$master_addr"
export MASTER_PORT=29501

echo "================= SLURM Info ================="
echo "Run started at:    $(date)"
echo "SLURM_JOB_ID:      $SLURM_JOB_ID"
echo "SLURM_NODELIST:    $SLURM_JOB_NODELIST"
echo "================================================"
set -x

workdir="${SLURM_SUBMIT_DIR:-/users/$USER/ESFM_zwd}"
export WORKDIR=${WORKDIR:-$workdir}
tomlpath="$WORKDIR/scripts/torchcontainer_clariden.toml"
export savedir="/iopsstor/scratch/cscs/$USER/ESFM_outputs"

export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="6000"
export NCCL_BLOCKING_WAIT="1"
export NCCL_TIMEOUT="6000"
export FI_CXI_RDZV_GET_MIN=0
export FI_CXI_RDZV_THRESHOLD=0
export FI_CXI_RDZV_EAGER_SIZE=0

srun --ntasks=$SLURM_JOB_NUM_NODES \
     --ntasks-per-node=1 \
     --cpus-per-task=72 \
     --export=ALL \
     --environment=$tomlpath \
     -u -l \
  bash -c "
    cd \$WORKDIR
    python3 -c \"import torch; print(f'Torch version: {torch.__version__}')\"
    torchrun \\
      --nnodes=$SLURM_JOB_NUM_NODES \\
      --node_rank=\$SLURM_PROCID \\
      --nproc_per_node=4 \\
      --rdzv_id=42 \\
      --rdzv_backend=c10d \\
      --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \\
      inference.py \\
        --config ./configs/config_ESFM_s_nm_zwd_precip_smoke.yaml \\
        --use_test_set_from_config \\
        --use_inds_subset \\
        --subset_n 48 \\
        --no-save_only_masked_predictions_during_testing \\
        --save_surf_vars msl,2t,zwd,tp_mswep_log \\
        --save_atmos_vars q,t \\
        2>&1
  "
echo "Run finished at: $(date)"
