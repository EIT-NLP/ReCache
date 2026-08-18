#!/bin/bash

# If run with sh (e.g. "sh train_base.sh"), re-exec with bash
[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

# Model JSON: first CLI arg wins, else CAPSULE_CONFIG env, else config_00.
# Examples (run from capsule/):
#   ./train_config_poc.sh
#   ./train_config_poc.sh configs/models/config_00.json
#   ./train_config_poc.sh configs/models/baseline/base_auc_config.json
#   NUM_TRAIN_EPOCHS=6 ./train_config_poc.sh configs/models/config_00.json
#   TRAIN_BY_STEPS=1 RESUME_FROM_CHECKPOINT=data/outputs/config_31/checkpoint-531 ./train_config_poc.sh configs/models/config_311.json
# ENABLE_CAPSULE: unset -> False for config_00.json basename only, else True; or set True/False explicitly.
# TRAIN_BY_STEPS: 1|true = --max_steps + save by steps; 0|false (default) = --num_train_epochs + save by epoch.
# RESUME_FROM_CHECKPOINT: optional; unrelated to TRAIN_BY_STEPS / ENABLE_CAPSULE (set both as needed).
# Qwen3-8B + LoRA (default): learning_rate=2e-5, NUM_TRAIN_EPOCHS=2 (override with LEARNING_RATE / NUM_TRAIN_EPOCHS).
# configs/models/baseline/* + LoRA: --lora_extra_params from token.vocab_mode (new -> embed_tokens lm_head; virtual -> capsule_embed_tokens).

# Load .env (read-only: do not export; script exports below)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && . "$SCRIPT_DIR/.env"

# Export in script: single GPU or comma-separated list (read from .env or default 0)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Default horizon behavior: keep consistent across all configs unless explicitly overridden.
TRAIN_BY_STEPS=${TRAIN_BY_STEPS:-0}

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
            # Consider available if at least 10% free (used < 90% of total)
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

# Support both interactive conda shells and non-interactive worker processes.
if command -v conda >/dev/null 2>&1; then
    . "$(conda info --base)/etc/profile.d/conda.sh"
else
    export PATH="/home/FangYichu/.conda/envs/beacon/bin:$PATH"
fi
# export LD_PRELOAD=/opt/conda/lib/libmkl_intel_lp64.so.2:/opt/conda/lib/libmkl_core.so.2:/opt/conda/lib/libmkl_sequential.so.2
# export KMP_DUPLICATE_LIB_OK=TRUE

CAPSULE_CONFIG="${1:-${CAPSULE_CONFIG:-configs/models/config_00.json}}"
CAPSULE_BASENAME=$(basename "$CAPSULE_CONFIG" .json)
if [[ -z "${ENABLE_CAPSULE+x}" ]]; then
    if [[ "$CAPSULE_BASENAME" == "config_00" ]]; then
        ENABLE_CAPSULE=False
    else
        ENABLE_CAPSULE=True
    fi
fi

# Set output name based on CAPSULE_CONFIG filename
if [[ "$CAPSULE_BASENAME" == *_config ]]; then
    output_name="${CAPSULE_BASENAME%_config}"
else
    output_name="$CAPSULE_BASENAME"
fi
TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
echo "CAPSULE_CONFIG: $CAPSULE_CONFIG"
echo "ENABLE_CAPSULE: $ENABLE_CAPSULE"
echo "output_name: $output_name"

DATA_DIR="${DATA_DIR:-../dataset/dataset_v1/train/train_5000.json}"
MODEL_PATH=${MODEL_PATH:-/code/models/Qwen3-1.7B}

DATA_BASENAME=$(basename "$DATA_DIR" .json)
LOG_FILE="${output_name}_${TIMESTAMP}.log"

NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
echo "Number of GPUs: $NUM_GPUS"
export CAPSULE_EVAL_GEN_COMPUTE_METRICS=${CAPSULE_EVAL_GEN_COMPUTE_METRICS:-"0"}

MODEL_PATH_NORM="${MODEL_PATH%/}"
MODEL_BASENAME=$(basename "$MODEL_PATH_NORM")
case "$MODEL_BASENAME" in
Qwen3-8B)
    MAX_LENGTH="${MAX_LENGTH:-2048}"
    export APPLY_DECODER_LAYER_FREEZE=1
    OUTPUT_SUBDIR=8b
    ;;
Qwen3-4B)
    MAX_LENGTH="${MAX_LENGTH:-2048}"
    unset APPLY_DECODER_LAYER_FREEZE
    OUTPUT_SUBDIR=4b
    ;;
Qwen3-1.7B)
    MAX_LENGTH="${MAX_LENGTH:-4096}"
    unset APPLY_DECODER_LAYER_FREEZE
    OUTPUT_SUBDIR=17b
    ;;
*)
    MAX_LENGTH="${MAX_LENGTH:-2048}"
    unset APPLY_DECODER_LAYER_FREEZE
    # e.g. Qwen3-32B -> qwen3-32b
    OUTPUT_SUBDIR=$(echo "$MODEL_BASENAME" | tr '[:upper:]' '[:lower:]')
    ;;
esac

# Qwen3-8B: LoRA by default (override with LORA_TUNE=0|false).
lora_args=()
LORA_ENABLED=false
if [[ "$MODEL_BASENAME" == "Qwen3-8B" ]]; then
    _lora_tune="${LORA_TUNE:-True}"
    case "$_lora_tune" in
    1|true|True|yes|Yes)
        lora_args=(--lora_tune True)
        LORA_ENABLED=true
        ;;
    0|false|False|no|No) lora_args=(--lora_tune False) ;;
    esac
fi

# LoRA training defaults (override via LEARNING_RATE / NUM_TRAIN_EPOCHS env).
if [[ "$LORA_ENABLED" == true ]]; then
    LEARNING_RATE="${LEARNING_RATE:-2e-5}"
    NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
else
    LEARNING_RATE="${LEARNING_RATE:-8e-6}"
    NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
fi

# Baseline configs: modules_to_save via --lora_extra_params from token.vocab_mode.
if [[ "$LORA_ENABLED" == true && "$CAPSULE_CONFIG" == *"/baseline/"* ]]; then
    _cfg_path="$CAPSULE_CONFIG"
    [[ "$_cfg_path" != /* ]] && _cfg_path="$SCRIPT_DIR/$_cfg_path"
    if [[ -f "$_cfg_path" ]]; then
        _vocab_mode=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print((d.get('token') or {}).get('vocab_mode',''))" "$_cfg_path" 2>/dev/null || true)
        case "$_vocab_mode" in
        new)
            lora_args+=(--lora_extra_params embed_tokens lm_head)
            echo "lora_extra_params: embed_tokens lm_head (baseline token.vocab_mode=new)"
            ;;
        virtual)
            lora_args+=(--lora_extra_params capsule_embed_tokens embed_tokens lm_head)
            echo "lora_extra_params: capsule_embed_tokens embed_tokens lm_head (baseline token.vocab_mode=virtual)"
            ;;
        esac
    fi
fi

if [ "$NUM_GPUS" -eq 2 ] && [ "${DEEPSPEED_STAGE3:-0}" != "1" ]; then
    if [[ "$MODEL_BASENAME" == "Qwen3-1.7B" ]]; then
        DEEPSPEED_CFG="data/deepspeed/stage2.json"
        echo "Using ZeRO-2 (stage2) for Qwen3-1.7B."
    elif [[ "$MODEL_BASENAME" == "Qwen3-4B" ]]; then
        DEEPSPEED_CFG="data/deepspeed/stage2.json"
        echo "Using ZeRO-2 (stage2) for Qwen3-4B."
    elif [[ "$MODEL_BASENAME" == "Qwen3-8B" ]]; then
        DEEPSPEED_CFG="data/deepspeed/stage2.json"
        echo "Using ZeRO-2 (stage2) for Qwen3-8B."
    else
        DEEPSPEED_CFG="data/deepspeed/stage2.json"
        echo "Using ZeRO-2 (stage2) for 2-GPU to avoid NCCL timeout. Set DEEPSPEED_STAGE3=1 to force ZeRO-2."
    fi
else
    if [[ "$MODEL_BASENAME" == "Qwen3-4B" ]]; then
        DEEPSPEED_CFG="data/deepspeed/stage3.json"
        echo "Using ZeRO-3 (stage3) for Qwen3-4B."
    elif [[ "$MODEL_BASENAME" == "Qwen3-8B" ]]; then
        DEEPSPEED_CFG="data/deepspeed/stage2-offload.json"
        echo "Using ZeRO-2 (stage2-offload) for Qwen3-8B."
    else
        DEEPSPEED_CFG="${DEEPSPEED_CFG:-data/deepspeed/stage3.json}"
    fi
fi
# Non-reentrant gradient checkpointing is unreliable with ZeRO-2; default True for stage2.
if [[ "$DEEPSPEED_CFG" == *stage2* ]]; then
    USE_REENTRANT="${USE_REENTRANT:-True}"
else
    USE_REENTRANT="${USE_REENTRANT:-False}"
fi
echo "DeepSpeed config: $DEEPSPEED_CFG"
echo "MAX_LENGTH: $MAX_LENGTH"
echo "OUTPUT_SUBDIR: $OUTPUT_SUBDIR (under data/outputs/)"
echo "use_reentrant (gradient checkpointing): $USE_REENTRANT"
if [[ ${#lora_args[@]} -gt 0 ]]; then
    echo "lora_tune: ${lora_args[1]}"
else
    echo "lora_tune: False (default)"
fi
echo "learning_rate: $LEARNING_RATE"
echo "num_train_epochs (epoch mode): $NUM_TRAIN_EPOCHS"

port=$(shuf -i25000-30000 -n1)
echo "Master port: $port"

MAX_STEPS="${MAX_STEPS:-240}"

resume_args=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    resume_args=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

horizon_args=()
if [[ "${TRAIN_BY_STEPS:-}" == "1" || "${TRAIN_BY_STEPS:-}" == "true" ]]; then
    horizon_args=(--max_steps "$MAX_STEPS" --save_strategy steps)
else
    horizon_args=(--num_train_epochs "$NUM_TRAIN_EPOCHS" --save_strategy steps)
fi

CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES deepspeed --master_port $port --module main.train \
    --print_example False \
    --output_dir "data/outputs/${OUTPUT_SUBDIR}/$output_name" \
    --model_name_or_path $MODEL_PATH \
    --train_data $DATA_DIR \
    --max_length "$MAX_LENGTH" \
    --min_length 1 \
    --eval_split_size 100 \
    --eval_steps "${EVAL_STEPS:-20}" \
    --eval_strategy steps \
    --group_by_stride strict \
    --enable_capsule $ENABLE_CAPSULE \
    --capsule_config_path $CAPSULE_CONFIG \
    --beacon_attn full-coverage \
    --beacon_param q k v \
    --attn_impl sdpa \
    --warmup_steps 15 \
    --weight_decay 0.1 \
    --learning_rate "$LEARNING_RATE" \
    --gradient_checkpointing \
    --use_reentrant "$USE_REENTRANT" \
    --save_steps "${SAVE_STEPS:-60}" \
    "${horizon_args[@]}" \
    "${resume_args[@]}" \
    --save_total_limit 2 \
    --logging_steps "${LOGGING_STEPS:-10}" \
    --bf16 \
    --deepspeed $DEEPSPEED_CFG \
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-1}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-32}" \
    "${lora_args[@]}" \
    --chat_template qwen3 >"$LOG_FILE" 2>&1
_train_status=$?
echo "Finished (exit $_train_status). Log: $LOG_FILE"
exit $_train_status
