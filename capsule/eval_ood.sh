#!/bin/bash

# If run with sh (e.g. "sh eval_config_21.sh"), re-exec with bash
[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

# Load .env (read-only: do not export; script exports below)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && . "$SCRIPT_DIR/.env"

# Export in script: single GPU or comma-separated list (read from .env or default 0)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# If DELAY_HOURS is set, wait then poll until assigned GPUs are available
DELAY_SECS=$(awk "BEGIN {printf \"%.0f\", ${DELAY_HOURS}*3600}" 2>/dev/null)
if [[ -n "${DELAY_HOURS}" && -n "${DELAY_SECS}" && "${DELAY_SECS}" -gt 0 ]]; then
    echo "Waiting DELAY_HOURS=${DELAY_HOURS} (${DELAY_SECS}s) before checking GPU availability (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})..."
    sleep "${DELAY_SECS}"
    check_gpu_available() {
        local devs="$1"
        local idx
        for idx in $(echo "$devs" | tr ',' ' '); do
            local used=$(nvidia-smi -i "$idx" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
            local total=$(nvidia-smi -i "$idx" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
            if [[ -z "$used" || -z "$total" ]]; then return 1; fi
            if [[ "$used" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]]; then
                if [[ $(( used * 100 / total )) -ge 90 ]]; then return 1; fi
            fi
        done
        return 0
    }
    until check_gpu_available "$CUDA_VISIBLE_DEVICES"; do
        echo "$(date -Iseconds) GPUs $CUDA_VISIBLE_DEVICES still in use (memory >90%). Retrying in 5 minutes..."
        sleep 300
    done
    echo "$(date -Iseconds) GPUs $CUDA_VISIBLE_DEVICES available. Proceeding."
fi

. "$(conda info --base)/etc/profile.d/conda.sh"

# Capsule config: CAPSULE_CONFIG env, or default below.
CAPSULE_CONFIG="${CAPSULE_CONFIG:-configs/models/config_11_layer15_headgroup4_4b.json}"

CAPSULE_BASENAME=$(basename "$CAPSULE_CONFIG" .json)
if [[ "$CAPSULE_BASENAME" == *_config ]]; then
    output_name="${CAPSULE_BASENAME%_config}"
else
    output_name="$CAPSULE_BASENAME"
fi
TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
echo "CAPSULE_CONFIG: $CAPSULE_CONFIG"
echo "output_name: $output_name"

MODEL_PATH=${MODEL_PATH:-/code/models/Qwen3-1.7B}

# Checkpoint: first non-flag argument, or CHECKPOINT env (required)
CHECKPOINT="${CHECKPOINT:-$SCRIPT_DIR/../capsule/data/outputs/4b/config_11/checkpoint-1542}"
if [[ -n "$1" && "$1" != -* ]]; then
    CHECKPOINT="$1"
    shift
fi
if [[ -z "$CHECKPOINT" ]]; then
    echo "Usage: $0 /path/to/checkpoint-700 [extra HF args...]" >&2
    echo "   or: CHECKPOINT=/path/to/checkpoint-700 $0 [extra HF args...]" >&2
    exit 2
fi
if [[ ! -d "$CHECKPOINT" ]]; then
    echo "Error: checkpoint directory not found: $CHECKPOINT" >&2
    exit 2
fi

# OOD JSON (default: repo dataset/cp_test_poc.json); override with OOD_EVAL_DATA
OOD_EVAL_DATA="${OOD_EVAL_DATA:-$SCRIPT_DIR/../dataset/dataset_v1/test_seen/test_1000.json}"
if [[ ! -f "$OOD_EVAL_DATA" ]]; then
    echo "Error: OOD eval file not found: $OOD_EVAL_DATA" >&2
    exit 2
fi

LOG_FILE="${output_name}_ood_eval_${TIMESTAMP}.log"
echo "OOD_EVAL_DATA: $OOD_EVAL_DATA"
echo "CHECKPOINT: $CHECKPOINT"
echo "LOG_FILE: $LOG_FILE"

NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "Number of GPUs: $NUM_GPUS"
export CAPSULE_EVAL_GEN_COMPUTE_METRICS=${CAPSULE_EVAL_GEN_COMPUTE_METRICS:-"0"}

cd "$SCRIPT_DIR" || exit 2

# Use ``python``, not ``deepspeed``: ZeRO shards embeddings; standalone evaluate() then hits
# RuntimeError: 'weight' must be 2-D. Training uses Trainer+DeepSpeed end-to-end; this script does not.
# Common model / training flags aligned with train_config_21.sh (TEST_MODE block), minus train-only options.
# ``Data.prepare_eval_data`` (same as ``main/train.py``) uses ``eval_min_length`` / ``eval_max_length``, not ``min_length``.
# HfArgumentParser only rejects argv tokens that do not map to ModelArgs / TrainingArgs (not "unused at runtime").
# Extra tokens after the checkpoint path ("$@") must also be valid HF flags.
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python -m main.eval_ood \
    --checkpoint "$CHECKPOINT" \
    --ood_eval_data "$OOD_EVAL_DATA" \
    --print_example False \
    --output_dir "data/outputs/${output_name}_ood_eval" \
    --model_name_or_path "$MODEL_PATH" \
    --max_length 4096 \
    --min_length 1 \
    --eval_max_length 4096 \
    --eval_min_length 1 \
    --group_by_stride strict \
    --enable_capsule True \
    --capsule_config_path "$CAPSULE_CONFIG" \
    --beacon_attn full-coverage \
    --beacon_param q k v \
    --attn_impl flash_attention_2 \
    --gradient_checkpointing \
    --use_reentrant False \
    --bf16 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --chat_template qwen3 \
    "$@" \
    >"$LOG_FILE" 2>&1

echo "=== OOD eval finished. See $LOG_FILE ==="
