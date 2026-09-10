#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --account=a0196
#SBATCH --time=00:30:00
#SBATCH --partition=debug
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Single SLURM wrapper for every postprocess script.
#
#   ./launch.sh <script.py> [args...]     # submits with a job name derived from the script
#
# To override SLURM settings for one run, submit explicitly:
#   sbatch --time=02:00:00 -J my_run launch.sh compare_models.py --limit-times 10
#
# See README.md for the per-script invocations.

set -euo pipefail

# Not yet under SLURM: self-submit with a job name taken from the script.
# SLURM copies the batch script to a per-job spool dir on the compute node, so
# BASH_SOURCE is useless inside the job; resolve the real directory here and
# pass it through the environment (sbatch exports it by default).
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    ESFM_PP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    export ESFM_PP_DIR

    if [[ $# -lt 1 ]]; then
        echo "usage: $0 <script.py> [args...]" >&2
        echo "available:" >&2
        (cd "$ESFM_PP_DIR" && ls -1 *.py 2>/dev/null | sed 's/^/  /') >&2
        exit 2
    fi

    mkdir -p "$ESFM_PP_DIR/logs"
    # submit from here so the relative --output/--error paths land in logs/
    cd "$ESFM_PP_DIR"
    exec sbatch -J "$(basename "${1%.py}")" "$ESFM_PP_DIR/launch.sh" "$@"
fi

# Set by the submit-side branch above; falls back to the submission directory
# for a manual `sbatch launch.sh ...` from this directory.
HERE="${ESFM_PP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

script="$1"
shift

if [[ ! -f "$HERE/$script" ]]; then
    echo "$script not found in $HERE" >&2
    exit 2
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate zarr_env

python "$HERE/$script" "$@"
