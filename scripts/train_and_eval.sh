#!/usr/bin/env bash
# Train for <epochs>, evaluate every epoch's checkpoint on the test split, then plot the curves.
# Usage: bash scripts/train_and_eval.sh [whisper_model] [num_gpus] [epochs] [train_file] [run_name]
# e.g.   bash scripts/train_and_eval.sh small 4 10
set -e
WHISPER=${1:-small}
NUM_GPUS=${2:-4}
EPOCHS=${3:-10}
TRAIN_FILE=${4:-dataset/json/merged_train.json}
RUN=${5:-kidspeak_${WHISPER}}

bash scripts/train.sh ${WHISPER} ${NUM_GPUS} ${EPOCHS} ${TRAIN_FILE} ${RUN}
for ((E = 0; E < EPOCHS; E++)); do
  bash scripts/eval.sh ${WHISPER} ${E} test ${NUM_GPUS} ${RUN}
done
python scripts/plot_curves.py --run outputs/${RUN} --log checkpoint/${RUN}/train.log
