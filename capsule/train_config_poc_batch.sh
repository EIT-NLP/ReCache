#!/bin/bash

# If run with sh, re-exec with bash
[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

# Run train_config_poc.sh sequentially for multiple capsule model configs.
# Only the model JSON path changes per run; all other settings come from
# capsule/.env and the environment (CUDA_VISIBLE_DEVICES, NUM_TRAIN_EPOCHS, etc.).
#
# Examples (from capsule/):
"""
./train_config_poc_batch.sh \
       configs/models/config_11_cped_name_resource.json \
       configs/models/config_11_cped_last_one.json
"""
#   CONFIG_GLOB='configs/models/config_11_*17b*.json' ./train_config_poc_batch.sh
#
#   CONFIG_LIST_FILE=configs_to_train.txt ./train_config_poc_batch.sh
#
#   NUM_TRAIN_EPOCHS=2 CUDA_VISIBLE_DEVICES=0,1 \
#       CONFIG_GLOB='configs/models/config_11_layerall_headgroup*_17b.json' \
#       ./train_config_poc_batch.sh
#
# Env (also read from capsule/.env):
#   CONFIG_GLOB       - glob under capsule/ when no config args are given
#   CONFIG_LIST_FILE  - one config path per line (comments and blank lines ignored)
#   STOP_ON_ERROR     - 1 = stop after first failure (default); 0 = continue
#   DRY_RUN           - 1 = print planned runs only

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && . "$SCRIPT_DIR/.env"

TRAIN_SCRIPT="${SCRIPT_DIR}/train_config_poc.sh"
CAPSULE_DIR="$SCRIPT_DIR"
STOP_ON_ERROR="${STOP_ON_ERROR:-1}"
DRY_RUN="${DRY_RUN:-0}"

DEFAULT_GLOB='configs/models/config_11_*17b*.json'

declare -a CONFIGS=()

usage() {
    sed -n '6,26p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

collect_from_glob() {
    local pattern="$1"
    local path
    shopt -s nullglob
    for path in "${CAPSULE_DIR}"/${pattern}; do
        CONFIGS+=("configs/models/$(basename "$path")")
    done
    shopt -u nullglob
}

collect_from_list_file() {
    local list_file="$1"
    local line rel
    [[ -f "$list_file" ]] || { echo "Error: CONFIG_LIST_FILE not found: $list_file"; exit 1; }
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%%#*}"
        line="$(echo "$line" | xargs)"
        [[ -z "$line" ]] && continue
        if [[ "$line" == /* ]]; then
            rel="${line#${CAPSULE_DIR}/}"
            if [[ "$rel" == "$line" ]]; then
                echo "Error: config outside capsule/: $line"
                exit 1
            fi
            CONFIGS+=("$rel")
        else
            CONFIGS+=("$line")
        fi
    done <"$list_file"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage 0
            ;;
        -n|--dry-run)
            DRY_RUN=1
            shift
            ;;
        *)
            CONFIGS+=("$1")
            shift
            ;;
    esac
done

if [[ ${#CONFIGS[@]} -eq 0 && -n "${CONFIG_LIST_FILE:-}" ]]; then
    collect_from_list_file "$CONFIG_LIST_FILE"
fi

if [[ ${#CONFIGS[@]} -eq 0 ]]; then
    collect_from_glob "${CONFIG_GLOB:-$DEFAULT_GLOB}"
fi

if [[ ${#CONFIGS[@]} -eq 0 ]]; then
    echo "Error: no configs to train."
    echo "Pass config paths, set CONFIG_GLOB, or set CONFIG_LIST_FILE."
    usage 1
fi

[[ -x "$TRAIN_SCRIPT" ]] || chmod +x "$TRAIN_SCRIPT"

BATCH_TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
BATCH_LOG="${SCRIPT_DIR}/train_config_poc_batch_${BATCH_TIMESTAMP}.log"
SUMMARY_FILE="${SCRIPT_DIR}/train_config_poc_batch_${BATCH_TIMESTAMP}.summary"

declare -a FAILED_CONFIGS=()
declare -a PASSED_CONFIGS=()

echo "Batch training started: $(date -Iseconds)"
echo "Configs (${#CONFIGS[@]}): ${CONFIGS[*]}"
echo "STOP_ON_ERROR: $STOP_ON_ERROR"
echo "Batch log: $BATCH_LOG"
echo "Summary: $SUMMARY_FILE"
echo

if [[ "$DRY_RUN" == "1" ]]; then
    _run_idx=0
    for rel in "${CONFIGS[@]}"; do
        _run_idx=$((_run_idx + 1))
        abs="${CAPSULE_DIR}/${rel}"
        if [[ -f "$abs" ]]; then
            echo "[$_run_idx/${#CONFIGS[@]}] would run: ./train_config_poc.sh $rel"
        else
            echo "[$_run_idx/${#CONFIGS[@]}] missing: $rel"
        fi
    done
    exit 0
fi

{
    echo "batch_started=$(date -Iseconds)"
    echo "config_count=${#CONFIGS[@]}"
    echo
} >"$SUMMARY_FILE"

_run_idx=0
for rel in "${CONFIGS[@]}"; do
    _run_idx=$((_run_idx + 1))
    abs="${CAPSULE_DIR}/${rel}"
    if [[ ! -f "$abs" ]]; then
        echo "[$_run_idx/${#CONFIGS[@]}] SKIP missing config: $rel"
        FAILED_CONFIGS+=("$rel")
        echo "status=missing config=$rel" >>"$SUMMARY_FILE"
        if [[ "$STOP_ON_ERROR" == "1" ]]; then
            break
        fi
        continue
    fi

    echo "========================================"
    echo "[$_run_idx/${#CONFIGS[@]}] $(date -Iseconds) START $rel"
    echo "========================================"

    set +e
    "$TRAIN_SCRIPT" "$rel" 2>&1 | tee -a "$BATCH_LOG"
    _status=${PIPESTATUS[0]}
    set -e

    if [[ $_status -eq 0 ]]; then
        echo "[$_run_idx/${#CONFIGS[@]}] OK   $rel"
        PASSED_CONFIGS+=("$rel")
        echo "status=ok config=$rel" >>"$SUMMARY_FILE"
    else
        echo "[$_run_idx/${#CONFIGS[@]}] FAIL $rel (exit $_status)"
        FAILED_CONFIGS+=("$rel")
        echo "status=fail exit=$_status config=$rel" >>"$SUMMARY_FILE"
        if [[ "$STOP_ON_ERROR" == "1" ]]; then
            echo "Stopping batch (STOP_ON_ERROR=1)."
            break
        fi
    fi
    echo
done

echo "Batch training finished: $(date -Iseconds)"
echo "Passed (${#PASSED_CONFIGS[@]}): ${PASSED_CONFIGS[*]:-<none>}"
echo "Failed (${#FAILED_CONFIGS[@]}): ${FAILED_CONFIGS[*]:-<none>}"
echo "Batch log: $BATCH_LOG"
echo "Summary: $SUMMARY_FILE"

{
    echo
    echo "batch_finished=$(date -Iseconds)"
    echo "passed_count=${#PASSED_CONFIGS[@]}"
    echo "failed_count=${#FAILED_CONFIGS[@]}"
} >>"$SUMMARY_FILE"

if [[ ${#FAILED_CONFIGS[@]} -gt 0 ]]; then
    exit 1
fi
