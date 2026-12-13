#!/bin/bash
# Strong-edit experiment + V-DDS/S-SSM seeds 1-2. Runs alongside queue 2 at LOW priority: its jobs only take GPU slots
# that no queue-2 job is waiting for (rule in the gates of p16_job.sh / strong_job.sh). Log: logs/strong.log
#   1) val16 pilot: V-DDS without mask at 3 strengths
#   2) scripts/select_strong.py picks the strength (largest object track error that still edits) -> logs/strong.env
#   3) 26 DAVIS pairs, no mask, that strength: V-DDS only vs Full (p16 SSM) vs IMP SSM
#   alongside: p16_sssm_s1/s2 (paper setting, via p16_job.sh); object-region metric for all p16 runs at the end
# Jobs run through scripts/strong_job.sh (same shared-GPU gate as p16_job.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/strong.log; }

log "start (low priority, alongside queue 2): V-DDS + S-SSM seeds 1-2 and the strong-edit pilot"

# ablation row V-DDS + S-SSM gets the same 3 seeds as V-DDS only / Full (shared GPU gate limits the total)
echo "p16_sssm_s1 p16_sssm_s2" | tr ' ' '\n' | xargs -P 2 -I{} scripts/p16_job.sh {} &
SSM_SEEDS=$!
CUDA_VISIBLE_DEVICES= $PY scripts/motion_metrics_obj.py --device cpu --pairs data/davis_val16.yaml --tags v16_dds_lr04 >> logs/strong.log 2>&1
echo "sv_dds_nomask sv_dds_nomask_lr16 sv_dds_nomask_g15" | tr ' ' '\n' | xargs -P 3 -I{} scripts/strong_job.sh {}
log "pilot done"

if ! $PY scripts/select_strong.py >> logs/strong.log 2>&1; then log "select_strong FAILED"; wait $SSM_SEEDS; exit 1; fi
log "strong setting: $(grep -o "STRONG=.*" logs/strong.env)"

echo "se_dds se_full se_imp" | tr ' ' '\n' | xargs -P 3 -I{} scripts/strong_job.sh {}
log "strong main runs done"
wait $SSM_SEEDS
log "p16_sssm_s1/s2 finished; waiting for queue 2 and TokenFlow before the object-region metric of all p16 runs"
until grep -q "ALL DONE" logs/overnight.log && [ "$(grep -c 'END p16_tokenflow rc=' logs/jobs.log)" -ge 2 ]; do sleep 120; done
export OBJ_TAGS="$(ls results/p16_*.csv | xargs -n1 basename | sed 's/\.csv$//' | grep -v impdds | tr '\n' ' ')"
log "object-region metric for: $OBJ_TAGS"
scripts/strong_job.sh obj_existing
log "STRONG ALL DONE; failures: $(grep -cE 'END (sv_|se_|obj_).* rc=[1-9]' logs/jobs.log)"
