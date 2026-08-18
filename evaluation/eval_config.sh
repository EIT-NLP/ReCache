#!/bin/bash

# If run with sh, re-exec with bash
[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

# Capsule model JSON: first CLI arg, else CAPSULE_CONFIG env, else config_00 (path relative to capsule/, same as capsule/train_config.sh).
# Checkpoint subdir matches MODEL_PATH basename (see capsule/train_config_poc.sh): Qwen3-8B -> 8b, Qwen3-1.7B -> 17b.
# Set MODEL_PATH in evaluation/.env (or env); default /code/models/Qwen3-1.7B.
# Optional CHECKPOINT_PATH: if set, used as full checkpoint directory (overrides CHECKPOINT_STEP and MODEL_PATH layout).
# Examples (from evaluation/):
#   ./eval_config.sh
#   ./eval_config.sh configs/models/config_00.json
#   ./eval_config.sh configs/models/baseline/base_auc_config.json
#   ./eval_config.sh configs/models/config_00.json --resume_from evaluation_results_2026-04-26_17-08-05.json
#   CHECKPOINT_STEP=630 ./eval_config.sh configs/models/config_311.json
#   CHECKPOINT_STEP=360 ./eval_config.sh configs/models/config_242.json
#   CHECKPOINT_STEP=1062 ./eval_config.sh configs/models/config_23.json

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && . "$SCRIPT_DIR/.env"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export RELEASE_KV_CACHE_EVERY_SAMPLES=${RELEASE_KV_CACHE_EVERY_SAMPLES:-10}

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
conda activate beacon

CAPSULE_REL="${1:-${CAPSULE_CONFIG:-configs/models/config_00.json}}"
if [[ $# -ge 1 ]]; then
    shift
fi
EXTRA_EVAL_ARGS=("$@")
if [[ "$CAPSULE_REL" == /* ]]; then
    CAPSULE_CONFIG="$CAPSULE_REL"
else
    CAPSULE_CONFIG="${SCRIPT_DIR}/../capsule/${CAPSULE_REL}"
fi
CAPSULE_BASENAME=$(basename "$CAPSULE_CONFIG" .json)
if [[ "$CAPSULE_BASENAME" == *_config ]]; then
    output_name="${CAPSULE_BASENAME%_config}"
else
    output_name="$CAPSULE_BASENAME"
fi

# Match capsule/train_config_poc.sh: checkpoint tree and eval result folder follow base model size.
MODEL_PATH="${MODEL_PATH:-/code/models/Qwen3-1.7B}"
export MODEL_PATH
MODEL_PATH_NORM="${MODEL_PATH%/}"
MODEL_BASENAME=$(basename "$MODEL_PATH_NORM")
case "$MODEL_BASENAME" in
Qwen3-8B)
    OUTPUT_SUBDIR=8b
    ;;
Qwen3-4B)
    OUTPUT_SUBDIR=4b
    ;;
Qwen3-1.7B)
    OUTPUT_SUBDIR=17b
    ;;
*)
    OUTPUT_SUBDIR=$(echo "$MODEL_BASENAME" | tr '[:upper:]' '[:lower:]')
    ;;
esac

DATASET="${SCRIPT_DIR}/../dataset/dataset_v1/test_seen/test_1000.json"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-1542}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${SCRIPT_DIR}/../capsule/data/outputs/${OUTPUT_SUBDIR}/$output_name/checkpoint-${CHECKPOINT_STEP}}"

echo "CAPSULE_CONFIG: $CAPSULE_CONFIG"
echo "DATASET: $DATASET"
echo "CHECKPOINT_STEP: $CHECKPOINT_STEP"
echo "CHECKPOINT_PATH: $CHECKPOINT_PATH"
echo "MODEL_PATH: $MODEL_PATH (OUTPUT_SUBDIR=$OUTPUT_SUBDIR)"
echo "output_name: $output_name"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
echo "MAX_NEW_TOKENS (per generate): $MAX_NEW_TOKENS"

[ ! -f "$CAPSULE_CONFIG" ] && { echo "Error: Capsule config not found: $CAPSULE_CONFIG"; exit 1; }
[ ! -f "$DATASET" ] && { echo "Error: Dataset file not found: $DATASET"; exit 1; }

TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
LOG_FILE="${output_name}_${TIMESTAMP}.log"

cd "$SCRIPT_DIR" || exit 1

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python eval.py \
    --capsule_config_path "$CAPSULE_CONFIG" \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --dataset "$DATASET" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --output_dir "results/v1_${OUTPUT_SUBDIR}" \
    "${EXTRA_EVAL_ARGS[@]}" \
    >"$LOG_FILE" 2>&1
_status=$?
echo "Finished (exit $_status). Log: $LOG_FILE"
exit $_status
