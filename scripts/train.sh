#!/usr/bin/env bash
# Usage: bash scripts/train.sh [whisper_model] [num_gpus] [epochs] [train_file] [run_name]
# e.g.   bash scripts/train.sh small 4 10
#        bash scripts/train.sh small 4 5 dataset/json_synth/merged_train_synth_1x.json kidspeak_small_synth1x
set -e
WHISPER=${1:-small}
NUM_GPUS=${2:-4}
EPOCHS=${3:-10}
TRAIN_FILE=${4:-dataset/json/merged_train.json}
RUN=${5:-kidspeak_${WHISPER}}

deepspeed --num_gpus ${NUM_GPUS} --master_port 28458 train.py \
  --train_file ${TRAIN_FILE} \
  --audio_root dataset \
  --whisper_model ${WHISPER} \
  --epochs ${EPOCHS} \
  --save_dir checkpoint/${RUN}
