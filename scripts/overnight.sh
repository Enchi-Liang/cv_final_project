#!/bin/bash
# Unattended pipeline for the 16-frame runs (run inside tmux). Steps: wait for DAVIS -> frames -> Grounding DINO
# masks -> val16 sweep (6 tags in parallel) -> select_imp.py -> p16 job queue (N_PAR parallel workers).
# Every step is skipped if its outputs exist, so the script can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=${HF_HOME:-/mnt/NAS/LN7/hf_cache}
PY=.venv/bin/python
N_PAR=${N_PAR:-5}
mkdir -p logs
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/overnight.log; }

# 1. DAVIS (download started separately; resume it if it died)
ZIP=data/davis_dl/DAVIS-2017-trainval-480p.zip
while [ ! -d data/davis_dl/DAVIS/JPEGImages/480p/bear ] || pgrep -f "DAVIS-2017-trainval-480p.zip" >/dev/null; do
  if ! pgrep -f "DAVIS-2017-trainval-480p.zip" >/dev/null; then
    log "DAVIS not present and no download running -> wget -c + unzip"
    wget -q -c -O $ZIP https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip &&
      (cd data/davis_dl && unzip -q -o DAVIS-2017-trainval-480p.zip)
  fi
  sleep 60
done
log "DAVIS ready"

# 2. frames
for y in data/davis_pairs16.yaml data/davis_val16.yaml; do $PY scripts/prepare_davis.py --pairs $y --out data/davis16 >> logs/prepare.log 2>&1; done
log "frames ready: $(ls data/davis16 | wc -l) clips"

# 3. masks
$PY -c "import yaml
for y in ['data/davis_pairs16.yaml','data/davis_val16.yaml']:
    for c in yaml.safe_load(open(y))['clips']: print(c['seq'], c['obj'])" | while read seq obj; do
  [ -n "$(ls data/davis_masks16/$seq 2>/dev/null)" ] && continue
  $PY scripts/make_masks.py --frames data/davis16/$seq --text "$obj" --out data/davis_masks16/$seq >> logs/masks.log 2>&1 || log "MASK FAILED $seq"
done
log "masks ready: $(ls data/davis_masks16 | wc -l) clips"

# 4. Queue 1 — the proposal's experiments first (seed 0):
#    ablation V-DDS only / + S-SSM / full, distillation DDS vs VSD vs SDI, baselines; then the val16 sweep
#    (the earlier v16 outputs are not in git; the metrics scripts need them).
mkdir -p logs/v16_prev; cp -n results/v16_*.csv logs/v16_prev/ 2>/dev/null
V="v16_dds_lr04 v16_dds_lr08 v16_dds_lr16 v16_full_c02 v16_full_c05 v16_full_c05_allt"
Q1="p16_full_s0 p16_dds_s0 p16_sssm_s0 p16_vsd01_s0 p16_sdi_s0 p16_tokenflow p16_ddim_swap $V"
log "queue 1 start (N_PAR=$N_PAR)"
echo $Q1 | tr ' ' '\n' | xargs -P $N_PAR -I{} scripts/p16_job.sh {}
log "queue 1 done"
if [ ! -f logs/imp.env ]; then
  $PY scripts/paper_metrics.py --pairs data/davis_val16.yaml --tags $V > logs/v16_paper_metrics.log 2>&1
  $PY scripts/motion_metrics.py --pairs data/davis_val16.yaml --tags $V > logs/v16_motion_metrics.log 2>&1
  $PY scripts/select_imp.py > logs/select_imp.log 2>&1 || { log "select_imp FAILED, see logs/select_imp.log"; exit 1; }
  log "val16 selection: $(grep chosen logs/select_imp.log)"
fi

# 5. Queue 2 — not in the proposal: improved recipe (chosen on val16) and extra seeds.
#    impdds goes last: with every SSM candidate at lr 0.4, IMP_DDS reduces to the DDS recipe.
Q2="p16_imp_s0 p16_full_s1 p16_dds_s1 p16_full_s2 p16_dds_s2 p16_imp_s1 p16_imp_s2
    p16_impdds_s0 p16_impdds_s1 p16_impdds_s2"
log "queue 2 start"
echo $Q2 | tr ' ' '\n' | xargs -P $N_PAR -I{} scripts/p16_job.sh {}
log "ALL DONE; failures: $(grep -c 'rc=[1-9]' logs/jobs.log)"
