#!/bin/bash
# Validation sweep (data/davis_val16.yaml, 16 frames, seed 0). Part 1 (V-DDS lr 0.4/0.8/1.6) already done:
# lr 0.4 is best -> SSM variants at lr 0.4. Structure defects (ghosting, vanished rider) are what SSM should fix.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=".venv/bin/python scripts/run_davis.py --pairs data/davis_val16.yaml --config configs/paper16.yaml"
SSM="lr=0.4 lambda_s=1e4 lambda_t=1e5 ssm_mask_grad=true"
$R --tag v16_full_c02      --set $SSM ssm_t_max=0.5 ssm_grad_clip=0.2 2>&1 | grep -E "^MEAN|Error|Traceback"; echo DONE v16_full_c02
$R --tag v16_full_c05      --set $SSM ssm_t_max=0.5 ssm_grad_clip=0.5 2>&1 | grep -E "^MEAN|Error|Traceback"; echo DONE v16_full_c05
$R --tag v16_full_c05_allt --set $SSM ssm_t_max=1.0 ssm_grad_clip=0.5 2>&1 | grep -E "^MEAN|Error|Traceback"; echo DONE v16_full_c05_allt
T="v16_dds_lr04 v16_dds_lr08 v16_dds_lr16 v16_full_c02 v16_full_c05 v16_full_c05_allt"
.venv/bin/python scripts/paper_metrics.py --pairs data/davis_val16.yaml --tags $T 2>&1 | grep -E "^MEAN|Error|Traceback"
.venv/bin/python scripts/motion_metrics.py --pairs data/davis_val16.yaml --tags $T 2>&1 | grep -E "^MEAN|Error|Traceback"
echo VAL_SWEEP_DONE
