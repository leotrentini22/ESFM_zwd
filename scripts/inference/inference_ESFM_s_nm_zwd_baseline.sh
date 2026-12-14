#!/bin/bash
# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.
#
# Inference for the no-physics ZWD baseline (ESFM_s_nm_zwd_baseline, k2' era —
# retrained after commit 59944d6 unconditionally enforced K2_PRIME in the ZWD
# physics loss), over the config's test window (2020), subsampled to ~1
# timestep/day (phase-shifted so the sampled local hour rotates), saving only
# the variables needed for the offline q -> ZWD integration (q, t, msl, 2t,
# zwd) so we can compare against the physics run (ESFM_s_nm_zwd_phys) + ZWDX.

#SBATCH --job-name=inference_ESFM_s_nm_zwd_baseline
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 72
#SBATCH --mem=460000
#SBATCH --exclusive
#SBATCH --time=1:00:00
#SBATCH --partition=debug
#SBATCH --account=ab016
#SBATCH --output=logs/inference_ESFM_s_nm_zwd_baseline%j.out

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
        --config ./configs/config_ESFM_s_nm_zwd_baseline.yaml \\
        --ckpt_name model_ckpt-step=5000-loss_train=0.07.ckpt \\
        --use_test_set_from_config \\
        --use_inds_subset \\
        --subset_n 24 \\
        --no-save_only_masked_predictions_during_testing \\
        --save_surf_vars msl,2t,zwd \\
        --save_atmos_vars q,t \\
        2>&1
  "
echo "Run finished at: $(date)"
