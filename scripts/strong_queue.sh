#!/bin/bash
# Strong-edit experiment, run after scripts/overnight.sh (queue 2) has finished. Log: logs/strong.log
#   1) val16 pilot: V-DDS without mask at 3 strengths  +  object-region motion metric for the existing p16 runs
#   2) scripts/select_strong.py picks the strength (largest object track error that still edits) -> logs/strong.env
#   3) 26 DAVIS pairs, no mask, that strength: V-DDS only vs Full (p16 SSM) vs IMP SSM
# Jobs run through scripts/strong_job.sh (same shared-GPU gate as p16_job.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/strong.log; }

log "waiting for queue 2 (ALL DONE in logs/overnight.log) and the TokenFlow retry window"
until grep -q "ALL DONE" logs/overnight.log && [ "$(grep -c 'END p16_tokenflow rc=' logs/jobs.log)" -ge 2 ] \
      && ! pgrep -f "^/bin/bash scripts/p16_job.sh" > /dev/null; do sleep 120; done
log "queue 2 finished -> strong-edit pilot"

export OBJ_TAGS="$(ls results/p16_*.csv | xargs -n1 basename | sed 's/\.csv$//' | grep -v impdds | tr '\n' ' ')"
log "object-region metric for: $OBJ_TAGS"
$PY scripts/motion_metrics_obj.py --pairs data/davis_val16.yaml --tags v16_dds_lr04 >> logs/strong.log 2>&1
echo "sv_dds_nomask sv_dds_nomask_lr16 sv_dds_nomask_g15 obj_existing" | tr ' ' '\n' | xargs -P 4 -I{} scripts/strong_job.sh {}
log "pilot done"

if ! $PY scripts/select_strong.py >> logs/strong.log 2>&1; then log "select_strong FAILED"; exit 1; fi
log "strong setting: $(grep -o "STRONG=.*" logs/strong.env)"

echo "se_dds se_full se_imp" | tr ' ' '\n' | xargs -P 3 -I{} scripts/strong_job.sh {}
log "STRONG ALL DONE; failures: $(grep -cE 'END (sv_|se_|obj_).* rc=[1-9]' logs/jobs.log)"
