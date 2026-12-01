#!/usr/bin/env bash
# Speaker-disjoint K-fold cross-validation of KidSpeak and the LoRA-fine-tuned speech LLM baselines.
# Usage: bash scripts/run_cv.sh [num_folds] [num_gpus] [kidspeak_epochs] [baseline_epochs] [zero_shot]
# e.g.   bash scripts/run_cv.sh 5 4 5 2 1
#
# Needs the folds from: python data_prep/build_dataset.py --output_dir dataset/json_cv5 --num_folds 5
# For every fold k (test = fold k, train = the other folds), in this order:
#   KidSpeak (Whisper-small)  -> checkpoint/cv5/fold_k/kidspeak,     outputs/cv5/fold_k/kidspeak/epoch_<last>/test
#   <baseline> LoRA           -> checkpoint/cv5/fold_k/<model>_lora, outputs/baselines/cv5/fold_k/<model>_lora/epoch_<last>/test
# then, if zero_shot=1, the zero-shot baselines on every fold -> outputs/baselines/cv5/fold_k/<model>/test.
# Only the last epoch is evaluated (there is no validation split to pick one). A stage whose metrics already exist is
# skipped, so the script can be restarted after an interruption; a failed stage is retried, then the next one runs.
# Summarise with: python scripts/summarize_cv.py --num_folds 5
NUM_FOLDS=${1:-5}
NUM_GPUS=${2:-4}
KS_EPOCHS=${3:-5}
BL_EPOCHS=${4:-2}
ZERO_SHOT=${5:-1}
CV=cv${NUM_FOLDS}
BASELINES="qwen2.5-omni af3 kimi-audio"
ROOT=$(pwd)
LOG=outputs/${CV}/run_cv.log
mkdir -p outputs/${CV}

log() { echo "$(date '+%F %T') $*" | tee -a ${LOG}; }
env_of() { [ "$1" = "kimi-audio" ] && echo envs/kimi-audio || echo envs/baselines; }
done_at() { [ -f "$1/english_children.metrics.json" ]; }  # english_children is the last test set of every eval

# The GPUs are shared with other users: before every attempt wait until each GPU has GPU_MIN_FREE_MB free, and retry a
# failed stage (e.g. CUDA out of memory because someone else started a job) up to STAGE_ATTEMPTS times.
GPU_MIN_FREE_MB=${GPU_MIN_FREE_MB:-40000}
STAGE_ATTEMPTS=${STAGE_ATTEMPTS:-3}
gpus_free() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -${NUM_GPUS} \
    | awk -v m=${GPU_MIN_FREE_MB} '$1 < m {bad = 1} END {exit bad}'
}
wait_for_gpus() {
  gpus_free && return
  log "waiting for ${NUM_GPUS} GPUs with ${GPU_MIN_FREE_MB} MiB free"
  until gpus_free; do sleep 300; done
  log "GPUs free"
}

run_stage() {  # run_stage <name> <metrics dir> <env> <command...>
  local NAME=$1 OUT=$2 ENV=$3 TRY; shift 3
  if done_at ${OUT}; then log "skip ${NAME} (done)"; return; fi
  mkdir -p $(dirname ${OUT})
  for ((TRY = 1; TRY <= STAGE_ATTEMPTS; TRY++)); do
    wait_for_gpus
    log "start ${NAME} (attempt ${TRY})"
    if PATH=${ROOT}/${ENV}/bin:${PATH} "$@" > ${OUT%/test}.stdout.log 2>&1 && done_at ${OUT}; then
      log "done ${NAME}"
      return
    fi
    log "FAILED ${NAME}, see ${OUT%/test}.stdout.log"
    cp ${OUT%/test}.stdout.log ${OUT%/test}.stdout.attempt${TRY}.log
  done
}

log "cross-validation: ${NUM_FOLDS} folds, KidSpeak ${KS_EPOCHS} epochs, baselines ${BL_EPOCHS} epochs, zero-shot ${ZERO_SHOT}"
for ((K = 0; K < NUM_FOLDS; K++)); do
  export DATA_DIR=dataset/json_${CV}/fold_${K}
  RUN=${CV}/fold_${K}/kidspeak
  run_stage "fold ${K} kidspeak" outputs/${RUN}/epoch_$((KS_EPOCHS - 1))/test envs/kidspeak \
    bash -c "bash scripts/train.sh small ${NUM_GPUS} ${KS_EPOCHS} ${DATA_DIR}/merged_train.json ${RUN} && \
             bash scripts/eval.sh small $((KS_EPOCHS - 1)) test ${NUM_GPUS} ${RUN}"
  for M in ${BASELINES}; do
    RUN=${CV}/fold_${K}/${M}_lora
    run_stage "fold ${K} ${M} LoRA" outputs/baselines/${RUN}/epoch_${BL_EPOCHS}/test $(env_of ${M}) \
      env EVAL_LAST_ONLY=1 bash scripts/finetune_baselines.sh ${M} ${NUM_GPUS} ${BL_EPOCHS} ${RUN}
  done
done

if [ "${ZERO_SHOT}" = "1" ]; then
  for ((K = 0; K < NUM_FOLDS; K++)); do
    export DATA_DIR=dataset/json_${CV}/fold_${K}
    for M in ${BASELINES}; do
      RUN=${CV}/fold_${K}/${M}
      run_stage "fold ${K} ${M} zero-shot" outputs/baselines/${RUN}/test $(env_of ${M}) \
        bash scripts/eval_baselines.sh ${M} test ${NUM_GPUS} ${RUN}
    done
  done
fi
log "all done"
