#!/bin/bash
# SLURM array job: one task per year, each building scripts/prepare/create_zarr_zwd_era5.py's
# zwd_era5_<year>.zarr independently. Measured on the debug partition with the
# current 3-hourly, slice-then-stride config (year 2010): 22m30s, peak RSS ~37 GB
# -- an earlier version selected the 3-hourly steps via a scattered label list,
# which measured 5x slower for identical bytes read (WB2 stores one zarr chunk per
# hour, and fancy/list-based time indexing falls back to a much slower path than a
# contiguous slice); see the module docstring for the fix. debug itself can't run
# the full array regardless of runtime -- its QOS caps a user at 1 running + 1
# submitted job (MaxJobsPerUser=1) -- so this runs on "normal" (12h cap, no such
# per-user limit) with a generous margin on --time instead.
#
# Submit with: sbatch scripts/prepare/create_zarr_zwd_era5.sh
# To resume specific years only: sbatch --array=1-10 scripts/prepare/create_zarr_zwd_era5.sh

#SBATCH --job-name=zwd_era5
#SBATCH --account=ab016
#SBATCH --partition=normal
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-10
#SBATCH --output=logs/zwd_era5_%a.out
#SBATCH --error=logs/zwd_era5_%a.err

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate zarr_env

cd "${SLURM_SUBMIT_DIR:-/users/$USER/ESFM_zwd}"
# Array index is an offset, not a year directly: the cluster's MaxArraySize (1001)
# rejects task IDs as large as a calendar year (e.g. --array=2010-2020).
year=$((2010 + SLURM_ARRAY_TASK_ID))
python scripts/prepare/create_zarr_zwd_era5.py "$year"
