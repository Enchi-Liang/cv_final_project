#!/bin/bash
# VSD stabilisation sweep on camel + dog: lower latent lr and/or lower CFG (VSD is known to work with small guidance).
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { local seq=$1 name=$2 SRC=$3 TGT=$4; shift 4
  local OUT=outputs/vsd_sweep/$seq/$name; [ -f "$OUT/edited.mp4" ] && return
  .venv/bin/python scripts/run_edit.py --video data/davis/$seq --mask data/davis_masks/$seq --src "$SRC" --tgt "$TGT" --out "$OUT" --set lambda_s=0 lambda_t=0 log_every=50 "$@" 2>&1 | grep -E "^optimised|Error" | sed "s/^/$seq $name: /"; }
for SPEC in "camel|a camel walking in the desert|a horse walking in the desert" "dog|a dog running in a yard|a wolf running in a yard"; do
  IFS='|' read -r SEQ SRC TGT <<< "$SPEC"
  run $SEQ vsd_lr0.1_cfg9   "$SRC" "$TGT" distill=vsd lr=0.1 guidance_scale=9
  run $SEQ vsd_lr0.4_cfg3   "$SRC" "$TGT" distill=vsd lr=0.4 guidance_scale=3
  run $SEQ vsd_lr0.1_cfg3   "$SRC" "$TGT" distill=vsd lr=0.1 guidance_scale=3
  run $SEQ dds_lr0.4_cfg3   "$SRC" "$TGT" distill=dds lr=0.4 guidance_scale=3
done
for SEQ in camel dog; do PR=$([ $SEQ = camel ] && echo "a horse walking in the desert" || echo "a wolf running in a yard")
  .venv/bin/python scripts/analyze_sweep.py --root outputs/vsd_sweep/$SEQ --prompt "$PR" 2>&1 | grep -E "^run|^source|^vsd|^dds" | sed "s/^/$SEQ: /"; done
echo VSD_SWEEP_DONE
