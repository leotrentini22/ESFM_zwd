#!/bin/bash
# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.
#
# Inference for ESFM_s_nm_precip_nozwd -- the no-ZWD control of the Step-4 precip
# ablation -- over the config's 2020 test window, at the SAME checkpoint steps as the
# other precip arms so the zarrs are directly comparable.
#
# STEPS. 9000/9500/10000/10500/11000. That is the union of what the other arms have:
# step 10000 is the headline number in PHYSICS_CONSTRAINED_RESULTS.md, the other four
# are the checkpoint-variability cluster from inference_checkpoint_variability.sh.
# Steps whose checkpoint does not exist are skipped loudly rather than substituted.
#
# ##########################################################################
# # AS OF 2026-08-15 ONLY step 9000 EXISTS FOR THIS ARM.                   #
# ##########################################################################
# The 2026-08-14 training job (3080428) hit its 8 h walltime at global step ~9144, so
# the last checkpoint written was step=9000. The other three arms all reach 11000.
# Until this arm is resumed (config has `resume: true`, so re-submitting
# scripts/training/train_ESFM_s_nm_precip_nozwd.sh continues from last.ckpt), the only
# matched comparison available is at step 9000 -- which baseline and phys_detach both
# have, but `phys` does not. The headline step-10000 four-arm comparison the config
# demands ("Must be trained and scored at the SAME step as the other three arms
# (10000) or the comparison is meaningless") is NOT yet possible.
#
# EXPLICIT --ckpt_name IS LOAD-BEARING. Do not fall back to the default `last.ckpt`
# path used by inference_ESFM_s_nm_zwd_precip.sh. That path (inference.py:663-685)
# takes the highest checkpoint at a multiple of 5000. The other arms reach 11000 so it
# lands on 10000 -- correct for them. This arm currently stops at 9000, where the only
# multiple of 5000 is 5000, so the default would silently score step 5000 against the
# others' step 10000 and write it as predictions_..._step5000.zarr. Nothing errors.
#
# NO zwd IN --save_surf_vars. This arm trains on era5_precip_nozwd with loss_config
# `precip_nozwd`, neither of which contains zwd, so there is no ZWD head to sample.
# inference.py silently omits anything absent from the model, so asking for it would
# not fail -- it would just produce a zarr whose variable list differs from the others
# for a reason that is invisible downstream. Listing only what exists keeps that
# explicit. Everything else (msl, 2t, tp_mswep_log, q, t) matches the other arms.
#
# SUBSET MUST MATCH. --subset_n 21 with the phase shift disabled, identical to the
# other arms. See inference_ESFM_s_nm_zwd_precip.sh for why 21-and-no-shift is the
# only correct choice against 3-hourly MSWEP; changing it here would silently score a
# different set of days than the zarrs this is meant to be compared against.
#
# ############################################################################
# # DO NOT RUN TWO STEPS OF THIS ARM CONCURRENTLY.                           #
# ############################################################################
# Per-batch predictions are pickled to $log_dir/tmp_predictions_test_set_subset/ under
# a path that encodes neither the checkpoint step nor the job id, so concurrent steps
# of one arm silently adopt each other's predictions. See the long note in
# inference_checkpoint_variability.sh. Hence one job, steps sequential inside it.
#
# COST. ~13 min and ~37 GB per step (measured, job 3088591: 12:47 for one step incl.
# container start and merge). The other arms' ~7 min/step estimate did not hold here.
# ~37 GB not ~39 GB because this arm has no zwd array -- see the note above.
#
# Usage:
#   bash scripts/inference/inference_ESFM_s_nm_precip_nozwd.sh            # submit
#   DRY_RUN=1 bash scripts/inference/inference_ESFM_s_nm_precip_nozwd.sh  # print only
#   STEPS="9000" bash scripts/inference/inference_ESFM_s_nm_precip_nozwd.sh

set -euo pipefail

WORKDIR="${WORKDIR:-/users/$USER/ESFM_zwd}"
SAVEDIR="/iopsstor/scratch/cscs/$USER/ESFM_outputs"

RUN="ESFM_s_nm_precip_nozwd"
CFG="config_ESFM_s_nm_precip_nozwd"
read -r -a STEPS <<< "${STEPS:-9000 9500 10000 10500 11000}"

logdir="$SAVEDIR/$RUN"
mkdir -p "$WORKDIR/logs"

# Stale pickles from an earlier run would be silently adopted by the resumption
# logic, so refuse rather than produce quietly wrong predictions.
tmpdir="$logdir/tmp_predictions_test_set_subset"
if [ -d "$tmpdir" ] && [ -n "$(ls -A "$tmpdir" 2>/dev/null)" ]; then
  echo "ABORT  $RUN -- $tmpdir is non-empty."
  echo "       Those pickles would be reused instead of recomputed. Remove it first:"
  echo "         rm -rf $tmpdir"
  exit 1
fi

# Build the per-step command list, skipping steps already done or not yet trained.
steps_todo=()
missing=()
for step in "${STEPS[@]}"; do
  ckpt=$(ls "$logdir"/model_ckpt-step=${step}-loss_train=*.ckpt 2>/dev/null | head -n1 || true)
  if [ -z "$ckpt" ]; then
    echo "SKIP   $RUN step=$step -- no checkpoint in $logdir (not trained this far)"
    missing+=("$step")
    continue
  fi
  if [ -e "$logdir/predictions_test_set_subset_step${step}.zarr" ]; then
    echo "SKIP   $RUN step=$step -- predictions already exist"
    continue
  fi
  steps_todo+=("$step:$(basename "$ckpt")")
  echo "QUEUE  $RUN step=$step  ($(basename "$ckpt"))"
done

if [ ${#missing[@]} -gt 0 ]; then
  echo ""
  echo "NOTE   ${#missing[@]} step(s) have no checkpoint: ${missing[*]}"
  echo "       This arm stopped at step ~9144 (8 h walltime). To fill the gap, resume:"
  echo "         sbatch scripts/training/train_ESFM_s_nm_precip_nozwd.sh"
  echo "       (config sets resume: true, so it continues from last.ckpt)"
  echo ""
fi

if [ ${#steps_todo[@]} -eq 0 ]; then
  echo "Nothing to do."
  exit 0
fi

inner=""
for entry in "${steps_todo[@]}"; do
  step="${entry%%:*}"; ckptname="${entry##*:}"
  inner+="
echo '===== ${RUN} step=${step} ====='
srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task=72 --export=ALL \\
     --environment=$WORKDIR/scripts/torchcontainer_clariden.toml -u -l \\
  bash -c 'cd $WORKDIR && torchrun --nnodes=1 --node_rank=0 --nproc_per_node=4 \\
    --rdzv_id=42 --rdzv_backend=c10d --rdzv_endpoint=\$MASTER_ADDR:\$MASTER_PORT \\
    inference.py \\
      --config ./configs/${CFG}.yaml \\
      --ckpt_name ${ckptname} \\
      --use_test_set_from_config \\
      --use_inds_subset \\
      --subset_n 21 \\
      --subset_shift_every_m 999999 \\
      --no-save_only_masked_predictions_during_testing \\
      --save_surf_vars msl,2t,tp_mswep_log \\
      --save_atmos_vars q,t'
# Clear the shared tmp dir between steps so the next one recomputes from scratch
# rather than adopting this step's pickles.
rm -rf ${logdir}/tmp_predictions_test_set_subset
"
done

echo "SUBMIT $RUN -- ${#steps_todo[@]} step(s), sequential"
if [ "${DRY_RUN:-0}" = "1" ]; then exit 0; fi

# Walltime scales with the number of steps actually queued: ~13 min each (measured),
# +15 min slack. A flat 1 h was too tight -- four steps alone is ~52 min.
walltime=$(printf '%02d:%02d:00' $(( (${#steps_todo[@]} * 13 + 15) / 60 )) $(( (${#steps_todo[@]} * 13 + 15) % 60 )))
echo "       walltime $walltime for ${#steps_todo[@]} step(s)"

sbatch --job-name="infer_${RUN}" \
       --nodes=1 --ntasks-per-node=1 --gpus-per-node=4 -c 72 \
       --mem=460000 --exclusive --time="$walltime" \
       --account=a0196 --partition=normal \
       --output="$WORKDIR/logs/infer_${RUN}_%j.out" \
       --wrap="
set -e
source /users/\$USER/.wandb_env
export OMP_NUM_THREADS=4 NCCL_CROSS_NIC=1 WORKDIR=$WORKDIR
export MASTER_ADDR=\$(scontrol show hostnames \"\$SLURM_JOB_NODELIST\" | head -n1)
export MASTER_PORT=29501
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=6000 NCCL_BLOCKING_WAIT=1 NCCL_TIMEOUT=6000
export FI_CXI_RDZV_GET_MIN=0 FI_CXI_RDZV_THRESHOLD=0 FI_CXI_RDZV_EAGER_SIZE=0
$inner
echo 'ARM COMPLETE: $RUN'
"

echo ""
echo "Verify every output is ~37 GB before scoring -- a truncated zarr means a merge failed."
echo "37 not 39 GB: this arm has no zwd array. Shapes must still match the other arms"
echo "exactly (417 init_times, 1 lead_time, 720x1440, 13 levels)."
