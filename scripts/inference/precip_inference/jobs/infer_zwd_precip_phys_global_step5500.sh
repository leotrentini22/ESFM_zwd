#!/bin/bash
# Test-set inference: ESFM_s_nm_zwd_precip_phys_global @ step 5500   (ckpt: /capstor/store/cscs/swissai/ab016/ltrentini/ESFM_phys_checkpoints/k2p/precip/zwd_precip_phys_global_step5500.ckpt)
# Template: scripts/inference/inference_checkpoint_variability.sh (same --subset_n 21 / no-shift settings).
# Output: /capstor/scratch/cscs/ltrentini/ESFM_outputs/ESFM_s_nm_zwd_precip_phys_global/predictions_test_set_subset_step5500.zarr (+ targets_test_set_subset_step5500.zarr)
#SBATCH --job-name=infer_zwd_precip_phys_global_s5500
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 72
#SBATCH --mem=460000
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --account=ab016
#SBATCH --partition=normal
#SBATCH --output=/users/ltrentini/ESFM_zwd/logs/infer_zwd_precip_phys_global_s5500_%j.out
set -euo pipefail
source /users/$USER/.wandb_env
export OMP_NUM_THREADS=4 NCCL_CROSS_NIC=1 WORKDIR=/users/ltrentini/ESFM_zwd
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29501
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=6000 NCCL_BLOCKING_WAIT=1 NCCL_TIMEOUT=6000
export FI_CXI_RDZV_GET_MIN=0 FI_CXI_RDZV_THRESHOLD=0 FI_CXI_RDZV_EAGER_SIZE=0

logdir=/capstor/scratch/cscs/ltrentini/ESFM_outputs/ESFM_s_nm_zwd_precip_phys_global
tmpdir=$logdir/tmp_predictions_test_set_subset
pred=predictions_test_set_subset_step5500.zarr
[ -e "$logdir/$pred" ] && { echo "output exists, nothing to do"; exit 0; }
if [ -n "$(ls -A "$tmpdir" 2>/dev/null)" ]; then
  echo "ABORT: $tmpdir is non-empty (stale pickles would be adopted as predictions)"; exit 1; fi

srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task=72 --export=ALL \
     --environment=$WORKDIR/scripts/torchcontainer_clariden.toml -u -l \
  bash -c 'cd $WORKDIR && torchrun --nnodes=1 --node_rank=0 --nproc_per_node=4 \
    --rdzv_id=42 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    inference.py \
      --config ./configs/config_ESFM_s_nm_zwd_precip_phys_global.yaml \
      --ckpt_name /capstor/scratch/cscs/ltrentini/ckpt_links_precip/zwd_precip_phys_global_model_ckpt-step=5500-store.ckpt \
      --use_test_set_from_config \
      --use_inds_subset \
      --subset_n 21 \
      --subset_shift_every_m 999999 \
      --no-save_only_masked_predictions_during_testing \
      --save_surf_vars msl,2t,zwd,tp_mswep_log \
      --save_atmos_vars q,t'
rm -rf "$tmpdir"
test -e "$logdir/$pred"

echo "DONE ESFM_s_nm_zwd_precip_phys_global step 5500 -> $logdir/$pred"
