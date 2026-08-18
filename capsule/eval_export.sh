#!/bin/bash
# Export the training held-out eval split (train_test_split on processed train_data).
# Defaults match train_config_poc.sh + eval_eval_set.sh dataset path.

[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && . "$SCRIPT_DIR/.env"

CAPSULE_CONFIG="${1:-configs/models/config_241.json}"
TRAIN_DATA="${TRAIN_DATA:-${SCRIPT_DIR}/../dataset/dataset_v1/train/train_5000.json}"
EVAL_SPLIT_SIZE="${EVAL_SPLIT_SIZE:-100}"
SEED="${SEED:-42}"
MODEL_PATH="${MODEL_PATH:-/code/models/Qwen3-1.7B}"
ENABLE_CAPSULE="${ENABLE_CAPSULE:-True}"

TRAIN_BASENAME=$(basename "$TRAIN_DATA" .json)
OUTPUT="${OUTPUT:-${SCRIPT_DIR}/../dataset/dataset_temp/${TRAIN_BASENAME}_eval_split_${EVAL_SPLIT_SIZE}_seed${SEED}.json}"

case "$(basename "${MODEL_PATH%/}")" in
Qwen3-1.7B) MAX_LENGTH="${MAX_LENGTH:-4096}" ;;
*) MAX_LENGTH="${MAX_LENGTH:-2048}" ;;
esac

echo "CAPSULE_CONFIG: $CAPSULE_CONFIG"
echo "TRAIN_DATA: $TRAIN_DATA"
echo "OUTPUT: $OUTPUT"
echo "EVAL_SPLIT_SIZE: $EVAL_SPLIT_SIZE SEED: $SEED MAX_LENGTH: $MAX_LENGTH"

. "$(conda info --base)/etc/profile.d/conda.sh"
conda activate beacon

cd "$SCRIPT_DIR" || exit 1
python -m main.eval_export \
    --model_name_or_path "$MODEL_PATH" \
    --train_data "$TRAIN_DATA" \
    --eval_split_size "$EVAL_SPLIT_SIZE" \
    --seed "$SEED" \
    --max_length "$MAX_LENGTH" \
    --min_length 1 \
    --print_example False \
    --enable_capsule "$ENABLE_CAPSULE" \
    --capsule_config_path "$CAPSULE_CONFIG" \
    --chat_template qwen3 \
    --output "$OUTPUT"
