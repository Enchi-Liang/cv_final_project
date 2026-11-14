#!/bin/bash
# DDS vs VSD vs Delta-VSD on the clips where DDS over-saturates (+ dog as control). SSM off for a clean comparison.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CLIPS="camel rhino cows flamingo dog"
for D in vsd dvsd; do
  .venv/bin/python scripts/run_davis.py --tag dm_$D --only $CLIPS --set lr=0.4 lambda_s=0 lambda_t=0 distill=$D 2>&1 | grep -E "^MEAN|Error|Traceback|^optimised"
  echo ${D}_DONE
done
.venv/bin/python scripts/motion_metrics.py --tags dm_dds_only dm_full ddim_swap tokenflow dm_vsd dm_dvsd 2>&1 | grep -E "^MEAN|Error|Traceback"
.venv/bin/python scripts/summarize.py
echo VSD_RUNS_DONE
