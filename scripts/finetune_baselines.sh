#!/usr/bin/env bash
# Usage: bash scripts/finetune_baselines.sh <model> [num_gpus] [epochs] [run_name]
# e.g.   bash scripts/finetune_baselines.sh qwen2.5-omni 4 2
#        bash scripts/finetune_baselines.sh af3 4 2
#        bash scripts/finetune_baselines.sh kimi-audio 4 2
# LoRA fine-tuning of an off-the-shelf speech LLM on dataset/json/merged_train.json, then evaluation of the adapter
# saved after every epoch with the zero-shot prompts (scripts/eval_baselines.sh). The model's environment must be
# active (envs/baselines for qwen2.5-omni and af3, envs/kimi-audio for kimi-audio).
# Global batch 64: 4 per GPU x grad-accum 4 x 4 GPUs (Kimi-Audio: 1 per GPU x grad-accum 16 x 4 GPUs).
# DATA_DIR (env, default dataset/json): train on ${DATA_DIR}/merged_train.json and test on ${DATA_DIR}/*_test.json.
# EVAL_LAST_ONLY=1 (env): evaluate only the adapter of the last epoch.
set -e
MODEL=$1
NUM_GPUS=${2:-4}
EPOCHS=${3:-2}
RUN=${4:-${MODEL}_lora}
CKPT=checkpoint/${RUN}
LOG=outputs/baselines/${RUN}.train.log
DATA_DIR=${DATA_DIR:-dataset/json}
export DATA_DIR
mkdir -p ${CKPT} $(dirname ${LOG})

# log_history.json is written when training ends: a rerun only redoes the evaluation
if [ -f ${CKPT}/log_history.json ]; then
  echo "${CKPT} already trained, skipping training"
  if [ "${MODEL}" = "kimi-audio" ]; then export PYTHONPATH=third_party/Kimi-Audio:${PYTHONPATH}; fi
elif [ "${MODEL}" = "kimi-audio" ]; then
  export PYTHONPATH=third_party/Kimi-Audio:${PYTHONPATH}
  if [ ! -f ${CKPT}/audio_tokens.json ]; then
    PIDS=()
    for ((i = 0; i < NUM_GPUS; i++)); do
      CUDA_VISIBLE_DEVICES=${i} python baselines/finetune_kimi_audio.py tokenize --output_dir ${CKPT} --train_file ${DATA_DIR}/merged_train.json \
        --num_shards ${NUM_GPUS} --shard_id ${i} > ${CKPT}/tokenize.shard${i}.log 2>&1 &
      PIDS+=($!)
    done
    for PID in "${PIDS[@]}"; do
      wait ${PID} || { echo "tokenization failed, see ${CKPT}/tokenize.shard*.log"; exit 1; }
    done
    python baselines/finetune_kimi_audio.py merge --output_dir ${CKPT} --num_shards ${NUM_GPUS} \
      --train_file ${DATA_DIR}/merged_train.json
  fi
  TRAIN="baselines/finetune_kimi_audio.py train --grad_accum $((64 / NUM_GPUS))"
else
  TRAIN="baselines/finetune.py --model ${MODEL} --grad_accum $((16 / NUM_GPUS))"
fi
if [ ! -f ${CKPT}/log_history.json ]; then
  torchrun --nproc_per_node ${NUM_GPUS} --master_port 29512 ${TRAIN} --output_dir ${CKPT} --epochs ${EPOCHS} \
    --train_file ${DATA_DIR}/merged_train.json \
    2>&1 | tee ${LOG}
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "training failed, see ${LOG}"; exit 1; }
fi

# checkpoint-<step>/ is saved after every epoch; number them by epoch
EPOCH=1
DIRS=$(ls -d ${CKPT}/checkpoint-* | sort -t- -k2 -n)
LAST=$(echo "${DIRS}" | tail -1)
for DIR in ${DIRS}; do
  if [ "${EVAL_LAST_ONLY:-0}" != "1" ] || [ "${DIR}" = "${LAST}" ]; then
    bash scripts/eval_baselines.sh ${MODEL} test ${NUM_GPUS} ${RUN}/epoch_${EPOCH} --adapter ${DIR}
  fi
  EPOCH=$((EPOCH + 1))
done
