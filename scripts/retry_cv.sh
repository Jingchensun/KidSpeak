#!/usr/bin/env bash
# Re-run scripts/run_cv.sh (finished stages are skipped) until a pass has no failure, at most MAX passes.
# Before each pass, wait until every GPU has at least MIN_FREE_MB free (the GPUs are shared with other users).
# Usage: bash scripts/retry_cv.sh [wait_pid] [max_passes] [min_free_mb]
WAIT_PID=${1:-}
MAX=${2:-5}
MIN_FREE_MB=${3:-40000}
LOG=outputs/cv5/run_cv.log
[ -n "${WAIT_PID}" ] && while kill -0 ${WAIT_PID} 2>/dev/null; do sleep 300; done
for ((pass = 1; pass <= MAX; pass++)); do
  until nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk -v m=${MIN_FREE_MB} '$1 < m {bad=1} END {exit bad}'; do
    sleep 300
  done
  START=$(wc -l < ${LOG})
  echo "$(date '+%F %T') retry pass ${pass}" >> ${LOG}
  bash scripts/run_cv.sh 5 4 5 2 1
  tail -n +$((START + 1)) ${LOG} | grep -q FAILED || { echo "$(date '+%F %T') all stages done" >> ${LOG}; exit 0; }
done
echo "$(date '+%F %T') still failing after ${MAX} passes" >> ${LOG}
