#!/bin/bash
# SLURM job: merge the 11 per-year zwd_era5_<year>.zarr stores (built by the
# create_zarr_zwd_era5.sh array job) into one zwd_era5.zarr. Single task, not an
# array -- see merge_zarr_zwd_era5.py's docstring for why one store is needed.
#
# Submit with: sbatch scripts/prepare/merge_zarr_zwd_era5.sh

#SBATCH --job-name=merge_zwd_era5
#SBATCH --account=ab016
#SBATCH --partition=debug
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/merge_zwd_era5.out
#SBATCH --error=logs/merge_zwd_era5.err

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate zarr_env

cd "${SLURM_SUBMIT_DIR:-/users/$USER/ESFM_zwd}"
python scripts/prepare/merge_zarr_zwd_era5.py
