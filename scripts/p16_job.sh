#!/bin/bash
# One job of scripts/p16_main.sh / val16_sweep.sh, so they can run in parallel (same commands and parameters as
# the original sequential scripts; only the scheduling differs). Full output goes to logs/<job>.log, which also
# keeps run_edit.py's "optimised in Xs, peak Y GB" lines for timing / memory reporting.
# Usage: scripts/p16_job.sh <job>      (IMP / IMP_DDS are read from logs/imp.env for the imp jobs)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
job=$1
log=logs/$job.log
mkdir -p logs

P16="--pairs data/davis_pairs16.yaml"
V16="--pairs data/davis_val16.yaml"
R16="$PY scripts/run_davis.py $P16 --config configs/paper16.yaml"
RV="$PY scripts/run_davis.py $V16 --config configs/paper16.yaml"
SSM="lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.5 ssm_mask_grad=true"
FULL="lr=0.4 $SSM ssm_grad_clip=0.2"
DDS="lr=0.4 lambda_s=0 lambda_t=0"
VSSM="lr=0.4 lambda_s=1e4 lambda_t=1e5 ssm_mask_grad=true"   # val16_sweep.sh's $SSM
[ -f logs/imp.env ] && source logs/imp.env

metrics() { local pairs=$1; shift
            $PY scripts/paper_metrics.py $pairs --tags "$@"
            $PY scripts/motion_metrics.py $pairs --tags "$@"; }
run16() { local tag=$1 seed=$2; shift 2; $R16 --tag $tag --seed $seed --set "$@" && metrics "$P16" $tag; }

# --- IMP is an extra analysis beyond the proposal: seed 0 only (decided 2026-12-13, IMP is ~2x slower than Full).
if [[ $job == p16_imp_s1 || $job == p16_imp_s2 ]]; then
  echo "[$(date '+%F %T')] SKIP $job (IMP runs seed 0 only)" >> logs/jobs.log
  exit 0
fi

# --- p16_impdds_sK: IMP_DDS sets lambda_s = lambda_t = 0, so dreammotion/optimize.py never runs the SSM branch
# (use_ssm=False) and ssm_t_max / ssm_grad_clip / ssm_mask_grad have no effect: the run is identical to p16_dds_sK
# (same lr 0.4, same seed). Reuse p16_dds_sK's results instead of recomputing (no GPU used).
if [[ $job == p16_impdds_s[0-2] ]]; then
  k=${job: -1}; src=p16_dds_s$k
  echo "[$(date '+%F %T')] START $job (reuses $src: identical settings when lambda_s=lambda_t=0)" >> logs/jobs.log
  until grep -q "END $src rc=0" logs/jobs.log && [ -f results/motion_$src.csv ]; do sleep 60; done
  for pre in "" paper_ motion_; do
    awk -F, -v OFS=, -v t=$job 'NR>1{$1=t} {print}' results/$pre$src.csv > results/$pre$job.csv
  done
  ln -sfn $src outputs/$job
  echo "[$(date '+%F %T')] END $job rc=0 wall=0s (copied from $src)" >> logs/jobs.log
  exit 0
fi

# --- concurrency gate (shared lab GPU) ---
# Normal cap: P16_MAXJ (4 jobs ~= 50-60 GB). When nobody else is using much of the GPU (other users' total below
# P16_OTHERS_MB, default 15 GB, which covers the small processes that are always there) we may go up to P16_MAXJ_HI
# (6), but only while at least P16_FREE_MB (30 GB) stays free after counting jobs that just started and have not
# allocated yet (~15 GB each), so a newcomer still has room. Jobs already running are never stopped.
# Our job count = running job driver processes (one per job at a time) + start.* markers younger than 3 minutes.
MAXJ=${P16_MAXJ:-4}; MAXJ_HI=${P16_MAXJ_HI:-6}; OTHERS_MB=${P16_OTHERS_MB:-15000}; FREE_MB=${P16_FREE_MB:-30000}
gpu_ok_for_extra() {   # prints "used free ours" and returns 0 if an extra job beyond MAXJ is allowed
  local used total ours=0 pid mem m=$1
  read used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',')
  while IFS=', ' read pid mem; do
    [ "$(ps -o user= -p $pid 2>/dev/null)" = "$(id -un)" ] && ours=$((ours + mem))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  local others=$((used - ours)) free=$((total - used - m * 15000))
  [ $others -lt $OTHERS_MB ] && [ $free -ge $FREE_MB ]
}
# Priority: queue-2 / paper jobs first. A low-priority job (LOWPRIO=1: p16_sssm_s1/s2 here, every strong_job.sh job)
# takes a free slot only while no high-priority p16 job is waiting for one, i.e. a p16_job.sh whose tag has no running
# driver process (impdds copies and skipped imp seeds never need a slot and are ignored).
hi_waiting() {
  local j
  for j in $(pgrep -fa "^/bin/bash scripts/p16_job.sh" | awk '{print $NF}'); do
    case $j in p16_sssm_s1|p16_sssm_s2|p16_impdds_s*|p16_imp_s1|p16_imp_s2) continue ;; esac
    pgrep -f "scripts/(run_davis|run_tokenflow|paper_metrics|motion_metrics)\.py .*$j( |\$)" > /dev/null || return 0
  done
  return 1
}
LOWPRIO=0; [[ $job == p16_sssm_s1 || $job == p16_sssm_s2 ]] && LOWPRIO=1
acquire() {
  mkdir -p logs/slots; exec 8>logs/slots/mutex
  while :; do
    flock 8
    n=$(pgrep -fc 'scripts/(run_davis|run_tokenflow|paper_metrics|motion_metrics|motion_metrics_obj)\.py')
    m=$(find logs/slots -name 'start.*' -mmin -3 | wc -l)
    k=$((n + m))
    if [ $LOWPRIO = 1 ] && hi_waiting; then flock -u 8; sleep 60; continue; fi
    if [ $k -lt $MAXJ ] || { [ $k -lt $MAXJ_HI ] && gpu_ok_for_extra $m; }; then
      touch logs/slots/start.$$; flock -u 8
      [ $k -ge $MAXJ ] && echo "[$(date '+%F %T')] EXTRA slot for $job (ours running: $k, GPU idle enough)" >> logs/jobs.log
      break
    fi
    flock -u 8; sleep 60
  done
  exec 8>&-
}
trap 'rm -f logs/slots/start.$$' EXIT
acquire

t0=$(date +%s)
echo "[$(date '+%F %T')] START $job" >> logs/jobs.log
body() {
case $job in
  # --- validation sweep (data/davis_val16.yaml) ---
  v16_dds_lr04) $RV --tag $job --set lr=0.4 lambda_s=0 lambda_t=0 ;;
  v16_dds_lr08) $RV --tag $job --set lr=0.8 lambda_s=0 lambda_t=0 ;;
  v16_dds_lr16) $RV --tag $job --set lr=1.6 lambda_s=0 lambda_t=0 ;;
  v16_full_c02)      $RV --tag $job --set $VSSM ssm_t_max=0.5 ssm_grad_clip=0.2 ;;
  v16_full_c05)      $RV --tag $job --set $VSSM ssm_t_max=0.5 ssm_grad_clip=0.5 ;;
  v16_full_c05_allt) $RV --tag $job --set $VSSM ssm_t_max=1.0 ssm_grad_clip=0.5 ;;
  # --- p16 Phase A ---
  p16_full_s[0-2])   run16 $job ${job: -1} $FULL ;;
  p16_dds_s[0-2])    run16 $job ${job: -1} $DDS ;;
  p16_tokenflow) $PY scripts/run_tokenflow.py $P16 --tag p16_tokenflow --batch_size 8 &&
                 $R16 --tag p16_tokenflow --method tokenflow --tf_tag p16_tokenflow && metrics "$P16" p16_tokenflow ;;
  p16_ddim_swap) $R16 --tag p16_ddim_swap --method ddim_swap && metrics "$P16" p16_ddim_swap ;;
  # --- Phase B / C (recipe chosen on val16 by scripts/select_imp.py) ---
  p16_imp_s[0-2])    run16 $job ${job: -1} ${IMP:?run select_imp.py first} ;;
  p16_impdds_s[0-2]) run16 $job ${job: -1} ${IMP_DDS:?run select_imp.py first} ;;
  # --- ablation from the proposal: V-DDS + S-SSM only (FULL with T-SSM off) ---
  p16_sssm_s[0-2]) run16 $job ${job: -1} lr=0.4 lambda_s=1e4 lambda_t=0 ssm_t_max=0.5 ssm_mask_grad=true ssm_grad_clip=0.2 ;;
  # --- optional extensions (same settings as the 8-frame dm_vsd01 / dm_sdi) ---
  p16_vsd01_s0) run16 $job 0 lr=0.1 guidance_scale=9 lambda_s=0 lambda_t=0 distill=vsd ;;
  p16_sdi_s0)   run16 $job 0 lr=0.4 lambda_s=0 lambda_t=0 noise_mode=inverted ;;
  *) echo "unknown job $job"; false ;;
esac
}
# Retry on failure (e.g. CUDA OOM when another lab user's job fills the shared GPU). run_davis.py skips clips whose
# edited.mp4 already exists, so a retry only redoes the missing clips. Logs are appended, never overwritten.
for try in 1 2 3 4; do
  [ $try -gt 1 ] && acquire
  echo "===== [$(date '+%F %T')] $job attempt $try =====" >> "$log"
  body >> "$log" 2>&1; rc=$?
  [ $rc -eq 0 ] && break
  echo "[$(date '+%F %T')] RETRY $job (attempt $try rc=$rc)" >> logs/jobs.log
  sleep 180
done
echo "[$(date '+%F %T')] END $job rc=$rc wall=$(( $(date +%s) - t0 ))s" >> logs/jobs.log
exit $rc
