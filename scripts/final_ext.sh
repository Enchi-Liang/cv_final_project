#!/bin/bash
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python scripts/run_davis.py --tag dm_sdi --set lr=0.4 lambda_s=0 lambda_t=0 noise_mode=inverted 2>&1 | grep -E "^MEAN|Error|Traceback"
echo SDI_DONE
.venv/bin/python scripts/run_davis.py --tag dm_vsd01 --set lr=0.1 guidance_scale=9 lambda_s=0 lambda_t=0 distill=vsd 2>&1 | grep -E "^MEAN|Error|Traceback"
echo VSD01_DONE
.venv/bin/python scripts/motion_metrics.py --tags dm_sdi dm_vsd01 2>&1 | grep -E "^MEAN|Error|Traceback"
.venv/bin/python scripts/summarize.py
echo FINAL_EXT_DONE
