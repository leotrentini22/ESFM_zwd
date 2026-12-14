#!/bin/bash
# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.
#
# Checkpoint-variability inference for the Step-4 precip arms.
#
# WHY. Every number in SwissClim_Evaluations/docs/PHYSICS_CONSTRAINED_RESULTS.md comes
# from a single checkpoint (step 10000). The paired bootstrap added on 2026-08-05
# quantifies uncertainty over *which days were scored* and puts the ETS-99 gap far
# from zero -- but says nothing about uncertainty over *training state*, which is the
# larger risk: phys_detach's physics/zwd_bias_mm oscillates post-warmup at ~6x the
# batch-noise floor (sd 4.23 mm vs 0.73), so step 10000 samples an undamped
# oscillation at an arbitrary phase. If the +4.9 % ETS-99 gain is a phase artifact,
# this is what shows it. No retraining needed -- checkpoints already exist every 500
# steps to 11000; this only re-runs inference.
#
# WHICH STEPS. 9000/9500/10500/11000, a tight cluster around the existing step-10000,
# giving 5 points at near-matched training budget. Deliberately not a wide spread:
# that would confound oscillation phase (the risk being tested) with training stage.
#
# WHICH ARMS. baseline and phys_detach -- the paired difference is the quantity of
# interest, so both are required. `phys` loses to baseline at every threshold in every
# view and carries no claim needing an error bar.
#
# ############################################################################
# # DO NOT RUN TWO STEPS OF THE SAME ARM CONCURRENTLY.                       #
# ############################################################################
# Discovered the hard way on 2026-08-07. Per-batch predictions are pickled to
#     $log_dir/tmp_predictions_test_set_subset/pred_<timestamp>.pkl
# (inference.py, ~line 447). That path contains the run directory and the timestamp
# but *not* the checkpoint step and *not* the job id, so two jobs for the same arm at
# different steps write the same filenames into the same directory. Two ways that
# corrupts the result, both silent:
#
#   1. test_step() skips a batch whose pickle already exists ("resumption support"),
#      so a job can adopt another checkpoint's prediction as its own.
#   2. The merge reads whatever is in the directory at the end, so every concurrent
#      job merges the same racing mixture.
#
# The first attempt ran 4 steps per arm concurrently. Two jobs died with
# `EOFError: Ran out of input` (merging a half-written pickle); the other two
# "succeeded" and produced 39 GB of cross-contaminated output -- step10500 and
# step11000 came out byte-identical in places. The crash is the benign failure mode;
# the silent one is the dangerous one. All eight outputs were discarded.
#
# Hence: one job per arm, looping over steps sequentially. Different arms have
# different log_dirs and stay safely parallel. A proper fix would key the tmp path on
# the checkpoint step, but both routes through the existing plumbing also rename the
# output zarr (merge_predictions.py:345 derives the output suffix from the tmp path),
# so that is a deliberate change to make separately, not a drive-by.
#
# COST. ~7 min per step => ~30 min per arm, 2 arms in parallel. ~310 GB on scratch.
#
# REQUIRES the inference.py fix of 2026-08-05: an explicit --ckpt_name used to hardcode
# ckpt_step = -1, so every checkpoint wrote predictions_..._step-1.zarr and silently
# overwrote the previous one. It now parses the step out of the filename.
#
# Usage:
#   bash scripts/inference/inference_checkpoint_variability.sh            # submit
#   DRY_RUN=1 bash scripts/inference/inference_checkpoint_variability.sh  # print only

set -euo pipefail

WORKDIR="${WORKDIR:-/users/$USER/ESFM_zwd}"
SAVEDIR="/iopsstor/scratch/cscs/$USER/ESFM_outputs"

# STEPS, ARMS and TAG are overridable from the environment (space-separated) so the same
# driver -- and in particular its concurrency safety logic and its --subset_n sampling
# flags, which are what keep init_time coordinates aligned with the already-scored arms
# -- can score a different set without being copy-pasted. Unset defaults reproduce the
# original 2026-08-07 checkpoint-variability run exactly.
#
#   STEPS="9000 9500 10000" ARMS="ESFM_s_nm_zwd_precip_phys_detach_offset:config_ESFM_s_nm_zwd_precip_phys_detach_offset" \
#     TAG=restab bash scripts/inference/inference_checkpoint_variability.sh
#
# Steps with no checkpoint on disk are reported as SKIP, so passing a superset is safe.
read -r -a STEPS <<< "${STEPS:-9000 9500 10500 11000}"

# run-directory name : config basename
read -r -a ARMS <<< "${ARMS:-ESFM_s_nm_zwd_precip:config_ESFM_s_nm_zwd_precip ESFM_s_nm_zwd_precip_phys_detach:config_ESFM_s_nm_zwd_precip_phys_detach}"

TAG="${TAG:-ckptvar}"

mkdir -p "$WORKDIR/logs"
submitted=0

for arm in "${ARMS[@]}"; do
  run="${arm%%:*}"
  cfg="${arm##*:}"
  logdir="$SAVEDIR/$run"

  # Stale pickles from an earlier run would be silently adopted by the resumption
  # logic, so refuse rather than produce quietly wrong predictions.
  tmpdir="$logdir/tmp_predictions_test_set_subset"
  if [ -d "$tmpdir" ] && [ -n "$(ls -A "$tmpdir" 2>/dev/null)" ]; then
    echo "ABORT  $run -- $tmpdir is non-empty."
    echo "       Those pickles would be reused instead of recomputed. Remove it first:"
    echo "         rm -rf $tmpdir"
    exit 1
  fi

  # Build the per-step command list, skipping steps already done.
  steps_todo=()
  for step in "${STEPS[@]}"; do
    ckpt=$(ls "$logdir"/model_ckpt-step=${step}-loss_train=*.ckpt 2>/dev/null | head -n1 || true)
    if [ -z "$ckpt" ]; then
      echo "SKIP   $run step=$step -- no checkpoint in $logdir"
      continue
    fi
    if [ -e "$logdir/predictions_test_set_subset_step${step}.zarr" ]; then
      echo "SKIP   $run step=$step -- predictions already exist"
      continue
    fi
    steps_todo+=("$step:$(basename "$ckpt")")
    echo "QUEUE  $run step=$step  ($(basename "$ckpt"))"
  done
  [ ${#steps_todo[@]} -eq 0 ] && continue

  # One job per arm; the steps run one after another inside it.
  inner=""
  for entry in "${steps_todo[@]}"; do
    step="${entry%%:*}"; ckptname="${entry##*:}"
    inner+="
echo '===== ${run} step=${step} ====='
srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task=72 --export=ALL \\
     --environment=$WORKDIR/scripts/torchcontainer_clariden.toml -u -l \\
  bash -c 'cd $WORKDIR && torchrun --nnodes=1 --node_rank=0 --nproc_per_node=4 \\
    --rdzv_id=42 --rdzv_backend=c10d --rdzv_endpoint=\$MASTER_ADDR:\$MASTER_PORT \\
    inference.py \\
      --config ./configs/${cfg}.yaml \\
      --ckpt_name ${ckptname} \\
      --use_test_set_from_config \\
      --use_inds_subset \\
      --subset_n 21 \\
      --subset_shift_every_m 999999 \\
      --no-save_only_masked_predictions_during_testing \\
      --save_surf_vars msl,2t,zwd,tp_mswep_log \\
      --save_atmos_vars q,t'
# Clear the shared tmp dir between steps so the next one recomputes from scratch
# rather than adopting this step's pickles.
rm -rf ${logdir}/tmp_predictions_test_set_subset
"
  done

  echo "SUBMIT $run -- ${#steps_todo[@]} step(s), sequential"
  if [ "${DRY_RUN:-0}" = "1" ]; then continue; fi

  sbatch --job-name="${TAG}_${run}" \
         --nodes=1 --ntasks-per-node=1 --gpus-per-node=4 -c 72 \
         --mem=460000 --exclusive --time=03:00:00 \
         --account=ab016 --partition=normal \
         --output="$WORKDIR/logs/${TAG}_${run}_%j.out" \
         --wrap="
set -e
source /users/\$USER/.wandb_env
export OMP_NUM_THREADS=4 NCCL_CROSS_NIC=1 WORKDIR=$WORKDIR
export MASTER_ADDR=\$(scontrol show hostnames \"\$SLURM_JOB_NODELIST\" | head -n1)
export MASTER_PORT=29501
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=6000 NCCL_BLOCKING_WAIT=1 NCCL_TIMEOUT=6000
export FI_CXI_RDZV_GET_MIN=0 FI_CXI_RDZV_THRESHOLD=0 FI_CXI_RDZV_EAGER_SIZE=0
$inner
echo 'ARM COMPLETE: $run'
"
  submitted=$((submitted + 1))
done

echo ""
echo "Submitted $submitted job(s) (one per arm, steps sequential within each)."
echo "Verify every output is ~39 GB before scoring -- a truncated zarr means a merge failed."
