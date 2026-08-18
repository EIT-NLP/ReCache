#!/bin/bash

# Activate conda environment
source /data/Anaconda3_new/bin/activate
conda activate my_llama


DATASET=../LLaMA-Factory/data/cp_test_poc.json

# Extract dataset filename without extension for log naming
DATASET_BASENAME=$(basename "$DATASET" .json)
LOG_FILE="${DATASET_BASENAME}.log"

CUDA_VISIBLE_DEVICES=7
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python eval.py \
    --dataset $DATASET > $LOG_FILE 2>&1