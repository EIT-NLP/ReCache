#!/bin/bash

# If run with sh, re-exec with bash
[ -z "$BASH" ] && exec /bin/bash "$0" "$@"

# Run eval_config.sh sequentially for multiple capsule configs.
#
# Configs are resolved relative to capsule/ (same as eval_config.sh).
#
# Examples (from evaluation/):
"""
  ./eval_config_batch.sh \
      configs/models/config_11_layerall_headgroup5_17b.json \
      configs/models/config_11_layerall_headgroup6_17b.json \
      configs/models/config_11_layerall_headgroup7_17b.json \
      configs/models/config_11_layerall_headgroup8_17b.json
"""
#
#   CONFIG_GLOB='configs/models/config_11_layerall_headgroup*_17b.json' ./eval_config_batch.sh
#
#   CONFIG_LIST_FILE=configs_to_eval.txt ./eval_config_batch.sh
#
# Env (also read from evaluation/.env):
#   CONFIG_GLOB       - glob under capsule/ when no config args are given
#   CONFIG_LIST_FILE  - one config path per line (comments and blank lines ignored)
#   STOP_ON_ERROR     - 1 = stop after first failure (default); 0 = continue
#
# All eval parameters (CHECKPOINT_PATH, CHECKPOINT_STEP, etc.) are handled by eval_config.sh.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/.env" ] && . "$SCRIPT_DIR/.env"

EVAL_SCRIPT="${SCRIPT_DIR}/eval_config.sh"
CAPSULE_DIR="${SCRIPT_DIR}/../capsule"
STOP_ON_ERROR="${STOP_ON_ERROR:-1}"
DRY_RUN="${DRY_RUN:-0}"

DEFAULT_GLOB='configs/models/config_11_layer20_headgroup3_4b.json'

declare -a CONFIGS=()

usage() {
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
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
    echo "Error: no configs to evaluate."
    echo "Pass config paths, set CONFIG_GLOB, or set CONFIG_LIST_FILE."
    usage 1
fi

[[ -x "$EVAL_SCRIPT" ]] || chmod +x "$EVAL_SCRIPT"

BATCH_TIMESTAMP=$(date +%Y-%m-%d-%H-%M)
BATCH_LOG="${SCRIPT_DIR}/eval_config_batch_${BATCH_TIMESTAMP}.log"
SUMMARY_FILE="${SCRIPT_DIR}/eval_config_batch_${BATCH_TIMESTAMP}.summary"

declare -a FAILED_CONFIGS=()
declare -a PASSED_CONFIGS=()

echo "Batch eval started: $(date -Iseconds)"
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
            echo "[$_run_idx/${#CONFIGS[@]}] would run: $rel"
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
    "$EVAL_SCRIPT" "$rel" 2>&1 | tee -a "$BATCH_LOG"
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

echo "Batch eval finished: $(date -Iseconds)"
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
