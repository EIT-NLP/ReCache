#!/bin/bash

# If run with sh (e.g. "sh train_base.sh"), re-exec with bash
[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

# Activate conda environment (works when conda is in PATH from shell init)
. "$(conda info --base)/etc/profile.d/conda.sh"
# export LD_PRELOAD=/opt/conda/lib/libmkl_intel_lp64.so.2:/opt/conda/lib/libmkl_core.so.2:/opt/conda/lib/libmkl_sequential.so.2
# export KMP_DUPLICATE_LIB_OK=TRUE
# Configuration
CAPSULE_CONFIG=configs/models/config_21.json

# Set output name based on CAPSULE_CONFIG filename
CAPSULE_BASENAME=$(basename "$CAPSULE_CONFIG" .json)
if [[ "$CAPSULE_BASENAME" == *_config ]]; then
    output_name="${CAPSULE_BASENAME%_config}"
else
    output_name="$CAPSULE_BASENAME"
fi
# Optional: Add timestamp
TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
# output_name="${output_name}_${TIMESTAMP}"
echo "CAPSULE_CONFIG: $CAPSULE_CONFIG"
echo "output_name: $output_name"


DATA_DIR=../dataset/dataset_temp/cp_train_sample_1.json
# MODEL_PATH from .env (default below if unset)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && set -a && . "$SCRIPT_DIR/.env" && set +a
MODEL_PATH=${MODEL_PATH:-/code/models/Qwen3-1.7B}

# Extract data filename without extension for log naming
DATA_BASENAME=$(basename "$DATA_DIR" .json)
LOG_FILE="${output_name}_${TIMESTAMP}.log"

# Force CPU (no GPU)
export CUDA_VISIBLE_DEVICES=""
echo "Running on CPU"

# DeepSpeed master port generation (avoid conflicts by using random port)
port=$(shuf -i25000-30000 -n1)
echo "Master port: $port"

# Test mode: set to "test" to run without CUDA and skip actual training
TEST_MODE=${TEST_MODE:-"test"}

if [ "$TEST_MODE" = "test" ]; then
    echo "=== Running in TEST MODE (CPU, minimal training for correctness check) ==="
    # Test mode: validate config, args parsing, and model loading without actual training (CPU only)
    python -m main.train \
    --print_example False \
    --output_dir data/outputs/$output_name \
    --model_name_or_path $MODEL_PATH \
    --train_data $DATA_DIR \
    --max_length 4096 \
    --min_length 1 \
    --eval_strategy no \
    --group_by_stride strict \
    --enable_capsule False\
    --capsule_config_path $CAPSULE_CONFIG \
    --beacon_attn full-coverage \
    --beacon_param q k v \
    --attn_impl flash_attention_2 \
    --learning_rate 2e-5 \
    --gradient_checkpointing \
    --use_reentrant False \
    --save_only_model \
    --save_steps 60 \
    --num_train_epochs 2 \
    --save_strategy epoch \
    --save_total_limit 2 \
    --logging_steps 20 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --chat_template qwen3 > $LOG_FILE 2>&1
    echo "=== Test mode completed. Check $LOG_FILE for results. ==="
    exit 0
fi