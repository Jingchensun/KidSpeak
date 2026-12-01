#!/usr/bin/env bash
# Usage: bash scripts/eval_baselines.sh <model> [split] [num_gpus] [run_name] [extra args for baselines/infer.py]
# e.g.   bash scripts/eval_baselines.sh qwen2.5-omni test 4
#        bash scripts/eval_baselines.sh af3 test 4
#        bash scripts/eval_baselines.sh kimi-audio test 4
#        bash scripts/eval_baselines.sh qwen2.5-omni test 4 qwen2.5-omni_lora --adapter checkpoint/qwen2.5-omni_lora
# Zero-shot evaluation of an off-the-shelf speech LLM, sharded over GPUs like scripts/eval.sh. The model's
# environment must be active (envs/baselines for qwen2.5-omni and af3, envs/kimi-audio for kimi-audio).
# DATA_DIR (env, default dataset/json) selects the split files, e.g. DATA_DIR=dataset/json_cv5/fold_0.
set -e
MODEL=$1
SPLIT=${2:-test}
NUM_GPUS=${3:-4}
RUN=${4:-${MODEL}}
shift $(( $# < 4 ? $# : 4 ))
EXTRA="$@"
DATA_DIR=${DATA_DIR:-dataset/json}
if [ "${MODEL}" = "kimi-audio" ]; then
  export PYTHONPATH=third_party/Kimi-Audio:${PYTHONPATH}
fi
OUT=outputs/baselines/${RUN}/${SPLIT}
mkdir -p ${OUT}

for TASK in ultrasuite enni english_children; do
  PRED=${OUT}/${TASK}.jsonl
  PIDS=()
  for ((i = 0; i < NUM_GPUS; i++)); do
    CUDA_VISIBLE_DEVICES=${i} python baselines/infer.py \
      --model ${MODEL} ${EXTRA} \
      --test_file ${DATA_DIR}/${TASK}_${SPLIT}.json \
      --audio_root dataset \
      --output ${PRED} \
      --num_shards ${NUM_GPUS} --shard_id ${i} > ${PRED}.shard${i}.log 2>&1 &
    PIDS+=($!)
  done
  for PID in "${PIDS[@]}"; do
    wait ${PID} || { echo "inference failed, see ${PRED}.shard*.log"; exit 1; }
  done
  cat $(for ((i = 0; i < NUM_GPUS; i++)); do echo ${PRED}.shard${i}; done) > ${PRED}
  rm -f ${PRED}.shard?
  python compute_metrics.py --pred ${PRED}
done
