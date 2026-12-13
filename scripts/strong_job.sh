#!/bin/bash
# One job of the strong-edit experiment (scripts/strong_queue.sh). Question: once V-DDS alone does break the source
# motion (no object mask, larger step / CFG), does S-SSM + T-SSM restore it, as the paper's ablation claims?
# Same scheduling as scripts/p16_job.sh (shared-GPU concurrency gate, retries, logs/<job>.log, logs/jobs.log).
# Usage: scripts/strong_job.sh <job>      (se_* main jobs read STRONG from logs/strong.env)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
job=$1
log=logs/$job.log
mkdir -p logs

P16="--pairs data/davis_pairs16.yaml"
V16="--pairs data/davis_val16.yaml"
NOMASK='--masks ""'
SSM="lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.5 ssm_mask_grad=true ssm_grad_clip=0.2"   # p16_full's SSM settings
IMPSSM="lambda_s=1e4 lambda_t=1e5 ssm_mask_grad=true ssm_t_max=1.0 ssm_grad_clip=0.5" # IMP (v16_full_c05_allt)
[ -f logs/strong.env ] && source logs/strong.env

# --- concurrency gate: identical rule to scripts/p16_job.sh (4 jobs normally, up to 6 when the GPU is otherwise idle)
MAXJ=${P16_MAXJ:-4}; MAXJ_HI=${P16_MAXJ_HI:-6}; OTHERS_MB=${P16_OTHERS_MB:-15000}; FREE_MB=${P16_FREE_MB:-30000}
DRIVERS='scripts/(run_davis|run_tokenflow|paper_metrics|motion_metrics|motion_metrics_obj)\.py'
gpu_ok_for_extra() {
  local used total ours=0 pid mem m=$1
  read used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',')
  while IFS=', ' read pid mem; do
    [ "$(ps -o user= -p $pid 2>/dev/null)" = "$(id -un)" ] && ours=$((ours + mem))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  local others=$((used - ours)) free=$((total - used - m * 15000))
  [ $others -lt $OTHERS_MB ] && [ $free -ge $FREE_MB ]
}
# Priority: every strong-edit job is low priority. It takes a free slot only while no high-priority p16 job (queue 2
# etc.) is waiting for one, i.e. a p16_job.sh whose tag has no running driver process (same rule as p16_job.sh).
hi_waiting() {
  local j
  for j in $(pgrep -fa "^/bin/bash scripts/p16_job.sh" | awk '{print $NF}'); do
    case $j in p16_sssm_s1|p16_sssm_s2|p16_impdds_s*|p16_imp_s1|p16_imp_s2) continue ;; esac
    pgrep -f "scripts/(run_davis|run_tokenflow|paper_metrics|motion_metrics)\.py .*$j( |\$)" > /dev/null || return 0
  done
  return 1
}
acquire() {
  mkdir -p logs/slots; exec 8>logs/slots/mutex
  while :; do
    flock 8
    if hi_waiting; then flock -u 8; sleep 60; continue; fi
    n=$(pgrep -fc "$DRIVERS")
    m=$(find logs/slots -name 'start.*' -mmin -3 | wc -l)
    k=$((n + m))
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

metrics() { local pairs=$1; shift
            $PY scripts/paper_metrics.py $pairs --tags "$@"
            $PY scripts/motion_metrics.py $pairs --tags "$@"
            $PY scripts/motion_metrics_obj.py $pairs --tags "$@"; }
pilot() { local tag=$1; shift; eval $PY scripts/run_davis.py $V16 --config configs/paper16.yaml --tag $tag $NOMASK --set "$@" && metrics "$V16" $tag; }
main()  { local tag=$1; shift; eval $PY scripts/run_davis.py $P16 --config configs/paper16.yaml --tag $tag $NOMASK --set "$@" && metrics "$P16" $tag; }

t0=$(date +%s)
echo "[$(date '+%F %T')] START $job" >> logs/jobs.log
body() {
case $job in
  # --- pilot on data/davis_val16.yaml (V-DDS only, no mask): which "strong" setting breaks the motion? ---
  sv_dds_nomask)      pilot $job lr=0.4 lambda_s=0 lambda_t=0 ;;
  sv_dds_nomask_lr16) pilot $job lr=1.6 lambda_s=0 lambda_t=0 ;;
  sv_dds_nomask_g15)  pilot $job lr=1.6 guidance_scale=15 lambda_s=0 lambda_t=0 ;;
  # --- main on data/davis_pairs16.yaml with the setting picked by scripts/select_strong.py (STRONG) ---
  se_dds)  main $job ${STRONG:?run select_strong.py first} lambda_s=0 lambda_t=0 ;;
  se_full) main $job ${STRONG:?run select_strong.py first} $SSM ;;
  se_imp)  main $job ${STRONG:?run select_strong.py first} $IMPSSM ;;
  # --- object-region metric for the existing masked runs (comparison rows) ---
  obj_existing) $PY scripts/motion_metrics_obj.py $P16 --tags ${OBJ_TAGS:?} ;;
  *) echo "unknown job $job"; false ;;
esac
}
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
