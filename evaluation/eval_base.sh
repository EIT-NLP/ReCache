#!/bin/bash

# Activate conda environment
source /data/Anaconda3_new/bin/activate
conda activate my_llama

# Configuration
DATASET=../dataset/dataset_poc_sharegpt/cp_test_poc.json
CAPSULE_CONFIG=../capsule/configs/models/base_config.json
CAPSULE_BASENAME=$(basename "$CAPSULE_CONFIG" .json)
if [[ "$CAPSULE_BASENAME" == *_config ]]; then
    output_name="${CAPSULE_BASENAME%_config}"
else
    output_name="$CAPSULE_BASENAME"
fi
echo "DATASET: $DATASET"
echo "output_name: $output_name"

TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
CHECKPOINT_PATH=../capsule/data/outputs/$output_name/checkpoint-180
LOG_FILE="${output_name}_${TIMESTAMP}.log"

CUDA_VISIBLE_DEVICES=2
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python eval.py \
    --capsule_config_path $CAPSULE_CONFIG \
    --checkpoint_path $CHECKPOINT_PATH \
    --dataset $DATASET > $LOG_FILE 2>&1

echo "Evaluation completed successfully!"
echo "Log file: $LOG_FILE"