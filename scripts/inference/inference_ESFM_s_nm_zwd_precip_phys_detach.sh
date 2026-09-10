#!/bin/bash
# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.
#
# Inference for ESFM_s_nm_zwd_precip_phys_detach -- the Step-4 precip arm with the
# physics loss under a land mask AND detach -- over the config's 2020 test window.
#
# Saves tp_mswep_log (the ETS target) alongside the ZWD-integration set (q, t, msl, 2t,
# zwd). tp_mswep_log is what Step 4 is actually about; the rest is kept so the same
# offline check as Step 2c can confirm the physics arms moved q the way the zwd-only
# runs did -- i.e. that the precip effect, if any, travels through the humidity
# profile. Anything missing from --save_surf_vars/--save_atmos_vars is silently
# omitted from the zarr.
#
# --subset_n 21 with the phase shift DISABLED. Both halves are load-bearing.
#
# subset_n strides an HOURLY list built over the test window (inference.py:250), so n
# really is hours. But MSWEP is 3-HOURLY, and the common_times intersection silently
# drops any timestamp off that grid. get_every_nth_index adds +1 h to the stride every
# shift_n_every_m samples (anti-aliasing, correct for hourly data) -- and that +1 walks
# the sampling off the 3-hourly grid. With the old `-n 6 -m 3`, hours 0/6/12/18 survive
# but the next two quartets (starting 25 h and 50 h, = 1 and 2 mod 3) are dropped whole:
# 1402 requested -> 468 kept, in quartets separated by 57 h, covering only 204 of 366
# days. Denser sampling does not fix it; only a stride that is a multiple of 3 with the
# shift off does.
#
# n=21 (multiple of 3, < 24 h) gives 418 forecasts over 365/366 days, max gap 21 h, all
# eight 3-hourly phases at 52-53 each, 33-36 per month. The one missing day is
# 2020-12-31, which test_time_end 2020-12-31T00 makes a single-hour sliver anyway.
# n=15 would give 366/366 and 585 forecasts, but the extra samples only change ETS above
# ~50 mm/6h where both are sample-starved. Cost: ~7 min and ~39 GB per run.
#
# Run all three arms at the SAME checkpoint step or the comparison is meaningless.
# inference.py takes the highest checkpoint at a multiple of 5000; all three 8 h jobs
# reach ~step 11500, so all three land on step10000.
# See docs/zwd_next_steps.md, Step 4.

#SBATCH --job-name=inference_ESFM_s_nm_zwd_precip_phys_detach
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 72
#SBATCH --mem=460000
#SBATCH --exclusive
#SBATCH --time=1:00:00
#SBATCH --account=a0196
#SBATCH --partition=debug
#SBATCH --output=logs/inference_ESFM_s_nm_zwd_precip_phys_detach%j.out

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
        --config ./configs/config_ESFM_s_nm_zwd_precip_phys_detach.yaml \\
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
