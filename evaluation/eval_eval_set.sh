#!/bin/bash

# If run with sh, re-exec with bash
[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

# Inference on the 100-sample train eval split (pre-exported JSON).
# Export first if missing: see capsule/main/export_train_eval_split.py
#
# ./eval_eval_set.sh
# ./eval_eval_set.sh configs/models/config_241.json
# DIAGNOSE=0 ./eval_eval_set.sh configs/models/config_241.json

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && . "$SCRIPT_DIR/.env"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
DELAY_HOURS=0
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

CAPSULE_REL="${1:-${CAPSULE_CONFIG:-configs/models/config_241.json}}"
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

DATASET="${DATASET:-${SCRIPT_DIR}/../dataset/dataset_temp/train_5000_global_unique_tools_eval_split_100_seed42.json}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-60}"
OUTPUT_SUBDIR="${OUTPUT_SUBDIR:-17b}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${SCRIPT_DIR}/../capsule/data/outputs/${OUTPUT_SUBDIR}/${output_name}/checkpoint-${CHECKPOINT_STEP}}"

DIAGNOSE="${DIAGNOSE:-1}"
DIAGNOSE_ARGS=()
case "$DIAGNOSE" in
1|true|True|yes|Yes) DIAGNOSE_ARGS=(--diagnose) ;;
esac

echo "CAPSULE_CONFIG: $CAPSULE_CONFIG"
echo "DATASET: $DATASET"
echo "CHECKPOINT_STEP: $CHECKPOINT_STEP"
echo "CHECKPOINT_PATH: $CHECKPOINT_PATH"
echo "output_name: $output_name"
echo "DIAGNOSE: $DIAGNOSE"

[ ! -f "$CAPSULE_CONFIG" ] && { echo "Error: Capsule config not found: $CAPSULE_CONFIG"; exit 1; }
[ ! -f "$DATASET" ] && { echo "Error: Dataset file not found: $DATASET"; exit 1; }
[ ! -d "$CHECKPOINT_PATH" ] && { echo "Error: Checkpoint not found: $CHECKPOINT_PATH"; exit 1; }

TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
LOG_FILE="${output_name}_train_eval_split_${TIMESTAMP}.log"

cd "$SCRIPT_DIR" || exit 1

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python eval.py \
    --capsule_config_path "$CAPSULE_CONFIG" \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --dataset "$DATASET" \
    --max_new_tokens 1024 \
    --output_dir "results/test_eval" \
    "${DIAGNOSE_ARGS[@]}" \
    "${EXTRA_EVAL_ARGS[@]}" \
    >"$LOG_FILE" 2>&1
_status=$?
echo "Finished (exit $_status). Log: $LOG_FILE"
exit $_status
