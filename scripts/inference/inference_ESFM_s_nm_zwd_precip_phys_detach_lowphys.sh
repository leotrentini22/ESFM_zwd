#!/bin/bash
# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.
#
# Inference for ESFM_s_nm_zwd_precip_phys_detach_lowphys -- Step-5 Run C, the
# physics-weight-only arm (physics_loss_weight 0.04, land mask + detach) -- over the
# config's 2020 test window.
#
# Added 2026-09-01: this arm never had an inference wrapper, because it was scored off
# the checkpoints archived in ab016 (ESFM_phys_checkpoints/pre_k2p) rather than by a standalone job. It needs one now
# so predictions can be chained onto training with --dependency=afterok.
#
# Sampling and saved variables are copied verbatim from
# inference_ESFM_s_nm_zwd_precip_phys_detach.sh so the two precip arms stay directly
# comparable. In particular --subset_n 21 with the phase shift DISABLED
# (--subset_shift_every_m 999999): subset_n strides an HOURLY list, but MSWEP is
# 3-HOURLY, and the anti-aliasing +1 h shift walks the sampling off that grid and
# silently drops whole quartets (1402 requested -> 468 kept, only 204 of 366 days).
# A stride that is a multiple of 3 with the shift off is the only thing that fixes it.
#
# partition=normal, not debug: this job is submitted with a dependency on the training
# job and will sit PENDING for ~10 h. The debug partition is for short-turnaround work
# (max 1:30:00 runtime, 4 nodes) and is the wrong queue to park a long-pending
# dependency in. Runtime itself is ~7 min.
#
# inference.py takes the highest checkpoint at a multiple of 5000. The Bevis+k2' runs
# start from step 0 (resume: false) and reach ~step 11000 in their wall limit, so this
# lands on step10000 -- the same step as the already-scored Rueger-era arms.

#SBATCH --job-name=inference_ESFM_s_nm_zwd_precip_phys_detach_lowphys_bevis_k2p
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 72
#SBATCH --mem=460000
#SBATCH --exclusive
#SBATCH --time=1:00:00
#SBATCH --account=ab016
#SBATCH --partition=normal
#SBATCH --output=logs/inference_ESFM_s_nm_zwd_precip_phys_detach_lowphys_bevis_k2p%j.out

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
        --config ./configs/config_ESFM_s_nm_zwd_precip_phys_detach_lowphys.yaml \\
        --use_test_set_from_config \\
        --use_inds_subset \\
        --subset_n 21 \\
        --subset_shift_every_m 999999 \\
        --no-save_only_masked_predictions_during_testing \\
        --save_surf_vars msl,2t,zwd,tp_mswep_log \\
        --save_atmos_vars q,t \\
        2>&1
  "
echo "Run finished at: $(date)"
