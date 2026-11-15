#!/bin/bash
# Paper setting (DreamMotion Table 1 / 3): 26 DAVIS pairs, 16 frames, Zeroscope 576x320.
# Phase A (seed 0): paper-faithful DreamMotion (lr 0.4, stabilised SSM) + w/o SSM + baselines.
# Phase B (seed 0): improved recipe chosen on data/davis_val16.yaml (IMP_* below).
# Phase C: seeds 1, 2 for the three DreamMotion variants.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="--pairs data/davis_pairs16.yaml"
R=".venv/bin/python scripts/run_davis.py $P --config configs/paper16.yaml"
SSM="lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.5 ssm_mask_grad=true"
FULL="lr=0.4 $SSM ssm_grad_clip=0.2"
DDS="lr=0.4 lambda_s=0 lambda_t=0"
IMP="${IMP:?set IMP to the improved recipe}"
IMP_DDS="${IMP_DDS:?set IMP_DDS to the improved recipe without SSM}"
metrics() { .venv/bin/python scripts/paper_metrics.py $P --tags "$@" 2>&1 | grep -E "^MEAN|Error|Traceback";
            .venv/bin/python scripts/motion_metrics.py $P --tags "$@" 2>&1 | grep -E "^MEAN|Error|Traceback"; }
run() { tag=$1; shift; seed=$1; shift; $R --tag $tag --seed $seed --set "$@" 2>&1 | grep -E "^MEAN|Error|Traceback"; metrics $tag; echo DONE $tag; }

run p16_full_s0 0 $FULL
run p16_dds_s0 0 $DDS
.venv/bin/python scripts/run_tokenflow.py $P --tag p16_tokenflow --batch_size 8 2>&1 | grep -E "^done|^skip|Error|Traceback|OutOfMemory"
$R --tag p16_tokenflow --method tokenflow --tf_tag p16_tokenflow 2>&1 | grep -E "^MEAN|Error|Traceback|missing"; metrics p16_tokenflow; echo DONE p16_tokenflow
$R --tag p16_ddim_swap --method ddim_swap 2>&1 | grep -E "^MEAN|Error|Traceback"; metrics p16_ddim_swap; echo DONE p16_ddim_swap
echo PHASE_A_DONE
run p16_imp_s0 0 $IMP
run p16_impdds_s0 0 $IMP_DDS
echo PHASE_B_DONE
for s in 1 2; do
  run p16_full_s$s $s $FULL
  run p16_dds_s$s $s $DDS
  run p16_imp_s$s $s $IMP
  run p16_impdds_s$s $s $IMP_DDS
done
echo ALL_DONE
