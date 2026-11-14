#!/bin/bash
# Sweep 3: stabilised SSM (small-t only, masked gradient, clipped to a fraction of the DDS gradient) on two clips;
# then the DDIM word-swap baseline over DAVIS and a TokenFlow trial on one clip.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { # seq name src tgt extra...
  local seq=$1 name=$2 SRC=$3 TGT=$4; shift 4
  local OUT=outputs/sweep3/$seq/$name
  [ -f "$OUT/edited.mp4" ] && return
  .venv/bin/python scripts/run_edit.py --video data/davis/$seq --mask data/davis_masks/$seq --src "$SRC" --tgt "$TGT" --out "$OUT" --set lr=0.4 log_every=50 "$@" 2>&1 | grep -E "^optimised|Error" | sed "s/^/$seq $name: /"
}
for SPEC in "dog|a dog running in a yard|a wolf running in a yard" "mallard-fly|a duck flying over water|a bald eagle flying over water"; do
  IFS='|' read -r SEQ SRC TGT <<< "$SPEC"
  run $SEQ dds_only            "$SRC" "$TGT" lambda_s=0 lambda_t=0
  run $SEQ t05_mask_clip05     "$SRC" "$TGT" lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.5 ssm_mask_grad=true ssm_grad_clip=0.5
  run $SEQ t05_mask_clip02     "$SRC" "$TGT" lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.5 ssm_mask_grad=true ssm_grad_clip=0.2
  run $SEQ t03_mask_clip05_L05 "$SRC" "$TGT" lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.3 ssm_mask_grad=true ssm_grad_clip=0.5 "ssm_layers=[0,1,2,3,4,5]"
  run $SEQ t10_nomask_clip02   "$SRC" "$TGT" lambda_s=1e4 lambda_t=1e5 ssm_t_max=1.0 ssm_mask_grad=false ssm_grad_clip=0.2
done
echo SWEEP3_DONE
.venv/bin/python scripts/run_davis.py --tag ddim_swap --method ddim_swap 2>&1 | grep -E "^\{|^MEAN|Error"
echo DDIM_DONE
.venv/bin/python scripts/run_tokenflow.py --only dog 2>&1 | tail -25
echo TOKENFLOW_DONE
