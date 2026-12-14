#!/bin/bash
# Submits the precip inference jobs. Per run the jobs are CHAINED (afterok), not concurrent:
# all steps of one run share <log_dir>/tmp_predictions_test_set_subset (see
# inference_checkpoint_variability.sh). The 4 runs are independent and run in parallel.
# DRY_RUN=1 prints only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
sub() { if [ "${DRY_RUN:-0}" = 1 ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
prev=
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_step5000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_step5500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_step6000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_step6500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_step6572.sh)
prev=
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_precip_nozwd_step5000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_precip_nozwd_step5500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_precip_nozwd_step6000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_precip_nozwd_step6500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_precip_nozwd_step6572.sh)
prev=
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_global_step5000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_global_step5500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_global_step6000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_global_step6500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_global_step6572.sh)
prev=
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_land_step5000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_land_step5500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_land_step6000.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_land_step6500.sh)
prev=$(sub ${prev:+--dependency=afterok:$prev} scripts/inference/precip_inference/jobs/infer_zwd_precip_phys_land_step6572.sh)
echo submitted
