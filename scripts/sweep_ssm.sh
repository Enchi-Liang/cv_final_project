#!/bin/bash
# Lambda sweep for S-SSM / T-SSM on one clip (lr 0.4 as in the paper).
# Usage: sweep_ssm.sh <video_dir> <mask_dir> "<src>" "<tgt>" <outroot>
set -uo pipefail
V=$1; M=$2; SRC=$3; TGT=$4; OUT=$5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for PAIR in "0 0" "1e3 0" "1e4 0" "1e5 0" "0 1e4" "0 1e5" "0 1e6" "1e4 1e5" "1e5 1e6"; do
  set -- $PAIR; LS=$1; LT=$2
  D="$OUT/ls${LS}_lt${LT}"
  [ -f "$D/edited.mp4" ] && continue
  .venv/bin/python scripts/run_edit.py --video "$V" --mask "$M" --src "$SRC" --tgt "$TGT" \
     --out "$D" --set lr=0.4 lambda_s=$LS lambda_t=$LT log_every=50 2>&1 | grep -E "^optimised|Error" | sed "s/^/ls=$LS lt=$LT: /"
done
echo SWEEP_DONE
