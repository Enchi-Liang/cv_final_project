#!/bin/bash
# Sweep 2: coarse-layer SSM, moderate lambdas, and the no-mask scenario; then the DAVIS DDS-only batch.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=data/davis/dog; M=data/davis_masks/dog; SRC="a dog running in a yard"; TGT="a wolf running in a yard"; OUT=outputs/sweep2_dog
run() { # name, mask(or ""), extra --set args...
  local name=$1; local mask=$2; shift 2
  [ -f "$OUT/$name/edited.mp4" ] && return
  local margs=(); [ -n "$mask" ] && margs=(--mask "$mask")
  .venv/bin/python scripts/run_edit.py --video "$V" "${margs[@]}" --src "$SRC" --tgt "$TGT" --out "$OUT/$name" --set lr=0.4 log_every=50 "$@" 2>&1 | grep -E "^optimised|Error" | sed "s/^/$name: /"
}
run ls3e3_lt3e4_all      "$M" lambda_s=3e3 lambda_t=3e4
run ls1e4_lt1e5_L05      "$M" lambda_s=1e4 lambda_t=1e5 "ssm_layers=[0,1,2,3,4,5]"
run ls1e4_lt1e5_L02      "$M" lambda_s=1e4 lambda_t=1e5 "ssm_layers=[0,1,2]"
run ls1e5_lt1e6_L02      "$M" lambda_s=1e5 lambda_t=1e6 "ssm_layers=[0,1,2]"
run nomask_ls0_lt0       ""   lambda_s=0 lambda_t=0
run nomask_ls1e4_lt1e5_L05 "" lambda_s=1e4 lambda_t=1e5 "ssm_layers=[0,1,2,3,4,5]"
echo SWEEP2_DONE
.venv/bin/python scripts/run_davis.py --tag dm_dds_only --set lambda_s=0 lambda_t=0 lr=0.4 2>&1 | grep -E "^\{|^MEAN|Error|>>" 
echo DAVIS_DONE
