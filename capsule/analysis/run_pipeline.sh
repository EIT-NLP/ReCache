#!/usr/bin/env bash
# Run analysis steps in order. Examples:
#   bash capsule/analysis/run_pipeline.sh resource_kv resource_wise_full_hit
#   bash capsule/analysis/run_pipeline.sh combination_kv combination_full_hit
#   bash capsule/analysis/run_pipeline.sh resource_kv combination_kv
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

DATA="${DATA:-dataset/dataset_v1/test_seen/test_1000.json}"
CKPT_4B="${CKPT_4B:-capsule/data/outputs/4b}"
MAX_REQUESTS="${MAX_REQUESTS:-1000}"

resource_kv() {
  python capsule/analysis/build_resource_kv_cache.py \
    --cache-unit resource \
    --data "$DATA" \
    --checkpoint "${CKPT_RESOURCE:-$CKPT_4B/config_11/checkpoint-1542}" \
    --capsule-config "${CFG_RESOURCE:-capsule/configs/models/config_11.json}" \
    --output-dir "${OUT_RESOURCE:-capsule/kv_cache/config_11_resource_kv}"
}

combination_kv() {
  python capsule/analysis/build_resource_kv_cache.py \
    --cache-unit combination \
    --data "$DATA" \
    --checkpoint "${CKPT_COMBO:-$CKPT_4B/config_00/checkpoint-1542}" \
    --capsule-config "${CFG_COMBO:-capsule/configs/models/config_00.json}" \
    --output-dir "${OUT_COMBO:-capsule/kv_cache/config_00_combinations}"
}

combination_full_hit() {
  python capsule/analysis/benchmark_full_hit.py \
    --mode combination-full-hit \
    --data "$DATA" \
    --checkpoint "${CKPT_COMBO:-$CKPT_4B/config_00/checkpoint-1542}" \
    --capsule-config "${CFG_COMBO:-capsule/configs/models/config_00.json}" \
    --manifest "${MANIFEST_COMBO:-capsule/kv_cache/config_00_combinations/manifest.json}" \
    --max-requests "$MAX_REQUESTS" \
    --warmup-requests "${WARMUP_REQUESTS:-0}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-1024}" \
    --output "${OUT_COMBO_HIT:-capsule/efficiency/config_00_combination_full_hit.json}"
}

resource_wise_full_hit() {
  python capsule/analysis/benchmark_full_hit.py \
    --mode full-hit \
    --data "$DATA" \
    --checkpoint "${CKPT_RESOURCE:-$CKPT_4B/config_11/checkpoint-1542}" \
    --capsule-config "${CFG_RESOURCE:-capsule/configs/models/config_11.json}" \
    --manifest "${MANIFEST_RESOURCE:-capsule/kv_cache/config_11_resource_kv/manifest.json}" \
    --compact-masked-attention \
    --max-requests "$MAX_REQUESTS" \
    --warmup-requests "${WARMUP_REQUESTS:-0}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-1024}" \
    --output "${OUT_RESOURCE_HIT:-capsule/efficiency/config_11/config_11_resource_wise_full_hit.json}"
}

[[ $# -gt 0 ]] || {
  echo "usage: $0 <step> [step...]"
  echo "steps: resource_kv | combination_kv | combination_full_hit | resource_wise_full_hit"
  exit 1
}

for step in "$@"; do
  echo "=== [$step] ==="
  case "$step" in
    resource_kv) resource_kv ;;
    combination_kv) combination_kv ;;
    combination_full_hit) combination_full_hit ;;
    resource_wise_full_hit) resource_wise_full_hit ;;
    *) echo "unknown step: $step"; exit 1 ;;
  esac
done

echo "=== done ==="
