#!/bin/bash
# TokenFlow on all clips -> DreamMotion full (stabilised SSM) on all clips -> metrics + summary table
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python scripts/run_tokenflow.py 2>&1 | grep -E "^done|^skip|Error|Traceback"
echo TOKENFLOW_ALL_DONE
.venv/bin/python scripts/run_davis.py --tag dm_full --set lr=0.4 lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.5 ssm_mask_grad=true ssm_grad_clip=0.2 2>&1 | grep -E "^MEAN|Error|Traceback"
echo DM_FULL_DONE
.venv/bin/python scripts/run_davis.py --tag tokenflow --method tokenflow 2>&1 | grep -E "^MEAN|Error|Traceback|missing"
.venv/bin/python scripts/summarize.py
echo FINAL_DONE
