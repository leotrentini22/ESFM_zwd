#!/bin/bash
# Generates one sbatch script per precip checkpoint (test-set inference) + submit_all.sh.
# Re-runnable; skips checkpoints whose predictions already exist.
# Outputs stay on scratch (<log_dir>/predictions_test_set_subset_step<N>.zarr + targets zarr); copy to store by hand.
# Usage: bash scripts/inference/precip_inference/generate.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CKPT_DIR=/capstor/store/cscs/swissai/ab016/ltrentini/ESFM_phys_checkpoints/k2p/precip
SCRATCH=/capstor/scratch/cscs/ltrentini/ESFM_outputs
LINK_DIR=/capstor/scratch/cscs/ltrentini/ckpt_links_precip
mkdir -p "$LINK_DIR" "$HERE/jobs"

# file prefix : run dir name : config basename
ARMS=(
  "zwd_precip:ESFM_s_nm_zwd_precip:config_ESFM_s_nm_zwd_precip"
  "precip_nozwd:ESFM_s_nm_precip_nozwd:config_ESFM_s_nm_precip_nozwd"
  "zwd_precip_phys_global:ESFM_s_nm_zwd_precip_phys_global:config_ESFM_s_nm_zwd_precip_phys_global"
  "zwd_precip_phys_land:ESFM_s_nm_zwd_precip_phys_land:config_ESFM_s_nm_zwd_precip_phys"
)
SUBMIT="$HERE/submit_all.sh"
{ echo '#!/bin/bash'
  echo '# Submits the precip inference jobs. Per run the jobs are CHAINED (afterok), not concurrent:'
  echo '# all steps of one run share <log_dir>/tmp_predictions_test_set_subset (see'
  echo '# inference_checkpoint_variability.sh). The 4 runs are independent and run in parallel.'
  echo '# DRY_RUN=1 prints only.'
  echo 'set -euo pipefail'
  echo 'cd "$(dirname "$0")/../../.."'
  echo 'sub() { if [ "${DRY_RUN:-0}" = 1 ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }'
} > "$SUBMIT"

for arm in "${ARMS[@]}"; do
  IFS=: read -r prefix run cfg <<< "$arm"
  logdir="$SCRATCH/$run"
  surf="msl,2t,zwd,tp_mswep_log"; [ "$prefix" = precip_nozwd ] && surf="msl,2t,tp_mswep_log"  # no ZWD head
  echo "prev=" >> "$SUBMIT"
  for ckpt in $(ls "$CKPT_DIR"/${prefix}_step*.ckpt | sort -V); do
    b=$(basename "$ckpt" .ckpt); step=${b##*_step}
    [[ "$b" == "${prefix}_step${step}" && "$step" =~ ^[0-9]+$ ]] || continue   # exact-prefix match only
    if [ -e "$logdir/predictions_test_set_subset_step${step}.zarr" ]; then
      echo "SKIP  $prefix step$step -- output exists"; continue; fi
    # inference.py parses the step via split('step=')[1].split('-')[0]; store names have no 'step='
    # (would give step -1 and every job would write ..._step-1.zarr). Symlink with a parseable name;
    # kept outside the run dirs because inference.py globs model_ckpt-step* in log_dir.
    link="$LINK_DIR/${prefix}_model_ckpt-step=${step}-store.ckpt"
    ln -sfn "$ckpt" "$link"
    job="$HERE/jobs/infer_${prefix}_step${step}.sh"
    cat > "$job" <<EOF
#!/bin/bash
# Test-set inference: $run @ step $step   (ckpt: $ckpt)
# Template: scripts/inference/inference_checkpoint_variability.sh (same --subset_n 21 / no-shift settings).
# Output: $logdir/predictions_test_set_subset_step${step}.zarr (+ targets_test_set_subset_step${step}.zarr)
#SBATCH --job-name=infer_${prefix}_s${step}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 72
#SBATCH --mem=460000
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --account=ab016
#SBATCH --partition=normal
#SBATCH --output=$HOME/ESFM_zwd/logs/infer_${prefix}_s${step}_%j.out
set -euo pipefail
source /users/\$USER/.wandb_env
export OMP_NUM_THREADS=4 NCCL_CROSS_NIC=1 WORKDIR=$HOME/ESFM_zwd
export MASTER_ADDR=\$(scontrol show hostnames "\$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29501
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=6000 NCCL_BLOCKING_WAIT=1 NCCL_TIMEOUT=6000
export FI_CXI_RDZV_GET_MIN=0 FI_CXI_RDZV_THRESHOLD=0 FI_CXI_RDZV_EAGER_SIZE=0

logdir=$logdir
tmpdir=\$logdir/tmp_predictions_test_set_subset
pred=predictions_test_set_subset_step${step}.zarr
[ -e "\$logdir/\$pred" ] && { echo "output exists, nothing to do"; exit 0; }
if [ -n "\$(ls -A "\$tmpdir" 2>/dev/null)" ]; then
  echo "ABORT: \$tmpdir is non-empty (stale pickles would be adopted as predictions)"; exit 1; fi

srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task=72 --export=ALL \\
     --environment=\$WORKDIR/scripts/torchcontainer_clariden.toml -u -l \\
  bash -c 'cd \$WORKDIR && torchrun --nnodes=1 --node_rank=0 --nproc_per_node=4 \\
    --rdzv_id=42 --rdzv_backend=c10d --rdzv_endpoint=\$MASTER_ADDR:\$MASTER_PORT \\
    inference.py \\
      --config ./configs/${cfg}.yaml \\
      --ckpt_name $link \\
      --use_test_set_from_config \\
      --use_inds_subset \\
      --subset_n 21 \\
      --subset_shift_every_m 999999 \\
      --no-save_only_masked_predictions_during_testing \\
      --save_surf_vars $surf \\
      --save_atmos_vars q,t'
rm -rf "\$tmpdir"
test -e "\$logdir/\$pred"

echo "DONE $run step $step -> \$logdir/\$pred"
EOF
    chmod +x "$job"
    echo "prev=\$(sub \${prev:+--dependency=afterok:\$prev} scripts/inference/precip_inference/jobs/$(basename "$job"))" >> "$SUBMIT"
    echo "QUEUE $prefix step$step -> $cfg -> $logdir/predictions_test_set_subset_step${step}.zarr"
  done
done
echo 'echo submitted' >> "$SUBMIT"; chmod +x "$SUBMIT"
