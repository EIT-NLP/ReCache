#!/usr/bin/env python3
"""Compute ReRoute efficiency quantities that require no model inference.

The script reuses the ShareGPT preprocessing path used by training.  It reports
logical resource-cache storage, semantic token retention, structural-route
retention, and their joint resource-KV visibility retention.  It deliberately
does not report latency: TTFT and TPOT are measured by
``benchmark_full_hit.py``.

python capsule/analysis/compute_efficiency_metrics.py \
  --data dataset/dataset_v1/test_seen/test_1000.json \
  --tokenizer tmp/qwen3_tokenizer \
  --backbone-config tmp/qwen3_tokenizer \
  --output capsule/analysis/efficiency_metrics_test_1000.json

python capsule/analysis/compute_efficiency_metrics.py \
  --data dataset/dataset_v1/test_unseen/unseen_1000.json \
  --tokenizer tmp/qwen3_tokenizer \
  --backbone-config tmp/qwen3_tokenizer \
  --output capsule/analysis/efficiency_metrics_unseen_1000.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


CAPSULE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CAPSULE_ROOT.parent
for root in (CAPSULE_ROOT, REPO_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


DEFAULT_DATA = REPO_ROOT / "dataset/dataset_v1/test_seen/test_1000.json"
DEFAULT_CONFIGS = (
    CAPSULE_ROOT / "configs/models/config_00.json",
    CAPSULE_ROOT / "configs/models/config_10.json",
    CAPSULE_ROOT / "configs/models/config_11.json",
    CAPSULE_ROOT / "configs/models/config_11_layer20_headgroup3_4b.json",
    CAPSULE_ROOT / "configs/models/config_11_cped_des_arg.json",
    CAPSULE_ROOT / "configs/models/config_2121.json",
    CAPSULE_ROOT / "configs/models/baseline/base_beacon_config.json",
    CAPSULE_ROOT / "configs/models/baseline/base_gist_config.json",
)


def kv_bytes_per_token(
    num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int
) -> int:
    """Bytes for K and V of one token across all transformer layers."""
    return 2 * int(num_layers) * int(num_kv_heads) * int(head_dim) * int(dtype_bytes)


def route_retention(
    kept_layers: int, total_layers: int, kept_kv_groups: int, total_kv_groups: int
) -> float:
    return (int(kept_layers) * int(kept_kv_groups)) / (
        int(total_layers) * int(total_kv_groups)
    )


def visibility_retention(route_ratio: float, token_ratio: float) -> float:
    return float(route_ratio) * float(token_ratio)


def _resolve_file(path: str | Path) -> Path:
    path = Path(path).expanduser()
    for candidate in (path, REPO_ROOT / path, CAPSULE_ROOT / path):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(path)


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def _first_user(conversations: list[dict[str, Any]]) -> dict[str, Any] | None:
    for message in conversations:
        if message.get("from", message.get("role")) in {"human", "user"}:
            return message
    return conversations[0] if conversations else None


def _hash_ids(ids: Iterable[int]) -> str:
    raw = ",".join(str(int(x)) for x in ids).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _span_positions(spans: Iterable[tuple[int, int]]) -> set[int]:
    out: set[int] = set()
    for start, end in spans:
        start, end = int(start), int(end)
        if start >= 0 and end > start:
            out.update(range(start, end))
    return out


def _nested_span_positions(spans: Iterable[Iterable[tuple[int, int]]]) -> set[int]:
    out: set[int] = set()
    for row in spans:
        out.update(_span_positions(row))
    return out


def load_sparse_config(path: str | Path):
    from configs.base.base_model import SparseSummaryConfig

    resolved = _resolve_file(path)
    return resolved, SparseSummaryConfig(**json.loads(resolved.read_text(encoding="utf-8")))


def formatter_kwargs(config) -> dict[str, Any]:
    """Translate a SparseSummaryConfig into ShareGPT span-construction flags."""
    designated = config.designated
    args_cfg = getattr(config, "args", None)
    args_enabled = bool(args_cfg is not None and getattr(args_cfg, "saliency", False))
    return {
        "compress_tool_names": bool(getattr(designated, "compress_tool_names", True)),
        "compress_arg_names": bool(getattr(designated, "compress_arg_names", True)),
        "compress_sl_tokens": bool(getattr(designated, "compress_sl_tokens", True)),
        "salient_tokens_json_path": getattr(designated, "salient_tokens_json_path", None),
        "salient_positions_json_path": getattr(designated, "salient_positions_json_path", None),
        "salient_position_window_frac": float(
            getattr(designated, "salient_position_window_frac", None) or 0.02
        ),
        "salient_position_random_seed": getattr(
            designated, "salient_position_random_seed", None
        ),
        "args_saliency": args_enabled,
        "args_saliency_path": getattr(args_cfg, "saliency_path", None) if args_enabled else None,
        "args_salience_window_frac": float(
            (getattr(args_cfg, "salience_window_frac", None) if args_enabled else None)
            or 0.02
        ),
        "args_salience_window_n": (
            getattr(args_cfg, "salience_window_n", None) if args_enabled else None
        ),
        "content_tool_name": bool(getattr(designated, "content_tool_name", False)),
        "compress_tool_description": bool(
            getattr(designated, "compress_tool_description", False)
        ),
        "compress_arg_description": bool(
            getattr(designated, "compress_arg_description", False)
        ),
        "compress_tool_arg_types": bool(
            getattr(designated, "compress_tool_arg_types", False)
        ),
        "compress_tool_arg_required": bool(
            getattr(designated, "compress_tool_arg_required", False)
        ),
        "compress_tool_arg_constraints": bool(
            getattr(designated, "compress_tool_arg_constraints", False)
        ),
        "compress_tool_arg_extra_fields": bool(
            getattr(designated, "compress_tool_arg_extra_fields", False)
        ),
        "existing_token_position": str(_enum_value(config.existing_token_position)),
    }


def semantic_pruning_enabled(config) -> bool:
    position = getattr(config, "position", None)
    compression = bool(position is not None and getattr(position, "enable_compression", False))
    source = str(_enum_value(getattr(config, "capsule_token_source", "none")))
    return compression and source not in {"none", "None", ""}


def supports_independent_resource_cache(config) -> bool:
    """Whether a resource entry is positionally reusable across combinations."""
    position = getattr(config, "position", None)
    return bool(
        position
        and getattr(position, "per_tool_local_positions", False)
        and getattr(position, "per_tool_self_attention", False)
    )


def _new_capsule_count(config, token_length: int) -> int:
    """Count inserted surrogate tokens without running the model expansion."""
    source = str(_enum_value(getattr(config, "capsule_token_source", "none")))
    if source != "new_token" or token_length <= 0:
        return 0
    insert = getattr(config, "insert", None)
    count = max(1, int(getattr(insert, "count", 1) or 1))
    rule = str(_enum_value(getattr(insert, "rule", "end")))
    if rule != "interleave":
        return count
    interval = getattr(config, "interval", None)
    sizes = getattr(interval, "size", None)
    if isinstance(sizes, list):
        ratio = int(sizes[0]) if sizes else 1
    else:
        ratio = int(sizes or 1)
    return (int(token_length) // max(1, ratio)) * count


def _selected_layers(config, total_layers: int) -> int:
    for name in (
        "layerwise_keep_layers",
        "layerwise_retained_token_keep_layers",
        "layerwise_uncompressed_layers",
        "layerwise_name_arg_keep_layers",
    ):
        value = getattr(config, name, None)
        if value == "all":
            return total_layers
        if isinstance(value, list) and value:
            return len(set(int(x) for x in value))
    return total_layers


def _selected_groups(config, total_groups: int) -> int:
    groups = getattr(config, "head_keep_groups", None)
    if isinstance(groups, list) and groups:
        return len(set(int(x) for x in groups))
    return total_groups


@dataclass
class StorageStats:
    resource_occurrences: int
    unique_resource_entries: int
    distinct_combinations: int
    occurrence_tokens: int
    combination_cache_tokens: int
    resource_cache_tokens: int


def _format_first_turn(row, tokenizer, config):
    from utils.data_conversion.sharegpt import apply_chat_template_sharegpt

    first = _first_user(row.get("conversations") or [])
    if first is None or not row.get("tools"):
        return None
    return apply_chat_template_sharegpt(
        tokenizer,
        [first],
        system=row.get("system") or "",
        tools=row.get("tools") or "",
        **formatter_kwargs(config),
    )


def parse_resource_objects(tools: Any) -> list[dict[str, Any]]:
    if isinstance(tools, str):
        tools = json.loads(tools)
    if isinstance(tools, dict):
        tools = [tools]
    if not isinstance(tools, list):
        return []
    return [item for item in tools if isinstance(item, dict)]


def format_single_resource(row, resource, tokenizer, config):
    """Format one resource independently, matching resource-wise cache construction."""
    from utils.data_conversion.sharegpt import apply_chat_template_sharegpt

    first = _first_user(row.get("conversations") or [])
    if first is None:
        return None
    return apply_chat_template_sharegpt(
        tokenizer,
        [first],
        system=row.get("system") or "",
        tools=[resource],
        **formatter_kwargs(config),
    )


def compute_storage(rows, tokenizer, reference_config) -> tuple[StorageStats, list[dict[str, Any]]]:
    unique_resources: dict[str, int] = {}
    combinations: dict[tuple[str, ...], int] = {}
    occurrence_tokens = 0
    occurrence_count = 0
    sample_layouts: list[dict[str, Any]] = []
    canonical_cache: dict[tuple[str, str], tuple[str, int]] = {}

    for sample_index, row in enumerate(rows):
        resources = parse_resource_objects(row.get("tools") or "")
        if not resources:
            continue
        keys: list[str] = []
        lengths: list[int] = []
        for resource in resources:
            canonical = json.dumps(
                resource, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
            identity = (row.get("system") or "", canonical)
            cached = canonical_cache.get(identity)
            if cached is None:
                formatted = format_single_resource(row, resource, tokenizer, reference_config)
                if formatted is None:
                    continue
                text, tools_start, _tools_end, per_resource, _unmask, _subspans = formatted
                ids = tokenizer(text, add_special_tokens=True)["input_ids"]
                valid = [
                    (int(start), int(end))
                    for start, end in per_resource
                    if int(start) >= 0 and int(end) > int(start)
                ]
                if tools_start < 0 or len(valid) != 1:
                    continue
                start, end = valid[0]
                system_hash = _hash_ids(ids[: int(tools_start)])
                key = f"{system_hash}:{_hash_ids(ids[start:end])}"
                cached = (key, end - start)
                canonical_cache[identity] = cached
            key, length = cached
            if length <= 0:
                continue
            unique_resources.setdefault(key, length)
            keys.append(key)
            lengths.append(length)
            occurrence_count += 1
            occurrence_tokens += length
        if keys:
            formatted_combination = _format_first_turn(row, tokenizer, reference_config)
            combination_length = sum(lengths)
            if formatted_combination is not None:
                _text, tools_start, tools_end, _per_tool, _unmask, _subspans = (
                    formatted_combination
                )
                tools_start, tools_end = int(tools_start), int(tools_end)
                if tools_start >= 0 and tools_end > tools_start:
                    # Match build_resource_kv_cache.py: system KV is stored once,
                    # while the exact ordered tools region is the combination entry.
                    combination_length = tools_end - tools_start
            combinations.setdefault(tuple(keys), combination_length)
            sample_layouts.append(
                {"sample_index": sample_index, "resource_keys": keys, "resource_lengths": lengths}
            )

    stats = StorageStats(
        resource_occurrences=occurrence_count,
        unique_resource_entries=len(unique_resources),
        distinct_combinations=len(combinations),
        occurrence_tokens=occurrence_tokens,
        combination_cache_tokens=sum(combinations.values()),
        resource_cache_tokens=sum(unique_resources.values()),
    )
    return stats, sample_layouts


def compute_case(rows, tokenizer, config, backbone) -> dict[str, Any]:
    total_schema = 0
    total_kept = 0
    semantic_enabled = semantic_pruning_enabled(config)
    existing_position = str(_enum_value(getattr(config, "existing_token_position", "none")))
    existing_n = max(0, int(getattr(config, "existing_token_n", 0) or 0))
    source = str(_enum_value(getattr(config, "capsule_token_source", "none")))

    for row in rows:
        formatted = _format_first_turn(row, tokenizer, config)
        if formatted is None:
            continue
        _text, _start, _end, resources, unmask, _subspans = formatted
        valid = [(int(a), int(b)) for a, b in resources if int(a) >= 0 and int(b) > int(a)]
        schema_positions = _span_positions(valid)
        inserted = sum(_new_capsule_count(config, end - start) for start, end in valid)
        total_schema += len(schema_positions) + inserted
        if source == "new_token":
            total_kept += inserted
            continue
        if not semantic_enabled:
            total_kept += len(schema_positions)
            continue
        kept = _nested_span_positions(unmask) & schema_positions
        if existing_position in {"last_token", "last_n_tokens"} and existing_n:
            for start, end in valid:
                kept.update(range(max(start, end - existing_n), end))
        total_kept += len(kept & schema_positions)

    total_layers = int(backbone.num_hidden_layers)
    total_groups = int(backbone.num_key_value_heads)
    kept_layers = _selected_layers(config, total_layers)
    kept_groups = _selected_groups(config, total_groups)
    token_ratio = total_kept / total_schema if total_schema else 0.0
    route_ratio = route_retention(kept_layers, total_layers, kept_groups, total_groups)
    return {
        "semantic_pruning_enabled": semantic_enabled,
        "schema_tokens": total_schema,
        "active_schema_tokens": total_kept,
        "active_schema_token_retention": token_ratio,
        "kept_layers": kept_layers,
        "total_layers": total_layers,
        "kept_kv_groups": kept_groups,
        "total_kv_groups": total_groups,
        "structural_route_retention": route_ratio,
        "active_resource_kv_visibility_retention": visibility_retention(
            route_ratio, token_ratio
        ),
    }


def compute_unique_cache_case(
    rows,
    tokenizer,
    config,
    backbone,
    *,
    head_dim: int,
    dtype_bytes: int,
) -> dict[str, Any]:
    """Estimate the active resource-KV payload over unique cache entries.

    ``compute_case`` is occurrence weighted and characterizes the evaluation
    workload.  HBM cache accounting instead has to count each independently
    cached system-resource entry once.  The returned byte counts exclude model
    weights, system KV, conversational KV, allocator metadata, and padding.
    """
    semantic_enabled = semantic_pruning_enabled(config)
    existing_position = str(
        _enum_value(getattr(config, "existing_token_position", "none"))
    )
    existing_n = max(0, int(getattr(config, "existing_token_n", 0) or 0))
    source = str(_enum_value(getattr(config, "capsule_token_source", "none")))
    seen: set[tuple[str, str]] = set()
    full_tokens = 0
    active_tokens = 0

    for row in rows:
        system = row.get("system") or ""
        for resource in parse_resource_objects(row.get("tools") or ""):
            canonical = json.dumps(
                resource, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
            identity = (system, canonical)
            if identity in seen:
                continue
            seen.add(identity)
            formatted = format_single_resource(row, resource, tokenizer, config)
            if formatted is None:
                continue
            _text, _start, _end, resources, unmask, _subspans = formatted
            valid = [
                (int(a), int(b))
                for a, b in resources
                if int(a) >= 0 and int(b) > int(a)
            ]
            schema_positions = _span_positions(valid)
            inserted = sum(
                _new_capsule_count(config, end - start) for start, end in valid
            )
            full_tokens += len(schema_positions) + inserted
            if source == "new_token":
                active_tokens += inserted
                continue
            if not semantic_enabled:
                active_tokens += len(schema_positions)
                continue
            kept = _nested_span_positions(unmask) & schema_positions
            if existing_position in {"last_token", "last_n_tokens"} and existing_n:
                for start, end in valid:
                    kept.update(range(max(start, end - existing_n), end))
            active_tokens += len(kept & schema_positions)

    total_layers = int(backbone.num_hidden_layers)
    total_groups = int(backbone.num_key_value_heads)
    kept_layers = _selected_layers(config, total_layers)
    kept_groups = _selected_groups(config, total_groups)
    full_bytes = (
        2
        * total_layers
        * total_groups
        * full_tokens
        * int(head_dim)
        * int(dtype_bytes)
    )
    active_bytes = (
        2
        * kept_layers
        * kept_groups
        * active_tokens
        * int(head_dim)
        * int(dtype_bytes)
    )
    retention = float(active_bytes / full_bytes) if full_bytes else 0.0
    return {
        "unique_cache_entries": len(seen),
        "unique_resource_schema_tokens": full_tokens,
        "unique_active_resource_tokens": active_tokens,
        "logical_full_resource_kv_bytes": full_bytes,
        "logical_active_resource_kv_bytes": active_bytes,
        "logical_active_resource_kv_retention": retention,
        "logical_active_resource_kv_reduction": 1.0 - retention if full_bytes else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--tokenizer", required=True, help="Tokenizer or checkpoint path.")
    parser.add_argument(
        "--backbone-config",
        required=True,
        help="HF model/config path used for layer, KV-head, and head-dimension values.",
    )
    parser.add_argument(
        "--capsule-config",
        action="append",
        default=None,
        help="Capsule JSON to evaluate; repeatable. Defaults to the paper and baseline configurations listed in DEFAULT_CONFIGS.",
    )
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument(
        "--output", default="capsule/analysis/efficiency_metrics_test_1000.json"
    )
    return parser.parse_args()


def main() -> None:
    from transformers import AutoConfig, AutoTokenizer

    args = parse_args()
    data_path = _resolve_file(args.data)
    rows = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSON array: {data_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=Path(args.tokenizer).exists(),
    )
    backbone = AutoConfig.from_pretrained(
        args.backbone_config,
        trust_remote_code=True,
        local_files_only=Path(args.backbone_config).exists(),
    )
    config_paths = args.capsule_config or [str(path) for path in DEFAULT_CONFIGS]
    configs = [load_sparse_config(path) for path in config_paths]

    reference = next(
        (cfg for path, cfg in configs if path.name == "config_11.json"), configs[0][1]
    )
    storage, _layouts = compute_storage(rows, tokenizer, reference)
    head_dim = int(
        getattr(backbone, "head_dim", 0)
        or (int(backbone.hidden_size) // int(backbone.num_attention_heads))
    )
    bytes_per_token = kv_bytes_per_token(
        backbone.num_hidden_layers,
        backbone.num_key_value_heads,
        head_dim,
        args.dtype_bytes,
    )
    combination_bytes = storage.combination_cache_tokens * bytes_per_token
    resource_bytes = storage.resource_cache_tokens * bytes_per_token
    cases: dict[str, dict[str, Any]] = {}
    for path, cfg in configs:
        case = {
            "config": str(path),
            **compute_case(rows, tokenizer, cfg, backbone),
            **compute_unique_cache_case(
                rows,
                tokenizer,
                cfg,
                backbone,
                head_dim=head_dim,
                dtype_bytes=args.dtype_bytes,
            ),
        }
        resource_granularity = supports_independent_resource_cache(cfg)
        preserved_bytes = (
            int(case["logical_active_resource_kv_bytes"])
            if resource_granularity
            else int(combination_bytes)
        )
        case.update(
            {
                "cache_granularity": (
                    "independent_resource" if resource_granularity else "combination"
                ),
                "logical_preserved_kv_bytes": preserved_bytes,
                "logical_preserved_kv_retention_vs_combination": (
                    preserved_bytes / combination_bytes if combination_bytes else 0.0
                ),
                "logical_preserved_kv_reduction_vs_combination": (
                    1.0 - preserved_bytes / combination_bytes
                    if combination_bytes
                    else 0.0
                ),
            }
        )
        cases[path.stem] = case
        # ShareGPT formatting can create sizeable temporary span/token lists.
        # Release them between configurations so the default multi-config run
        # remains bounded on a laptop.
        gc.collect()

    payload = {
        "schema_version": "reroute_efficiency_offline_v1",
        "data": str(data_path),
        "tokenizer": args.tokenizer,
        "backbone_config": args.backbone_config,
        "definitions": {
            "resource_cache_hbm": "Logical full-depth K/V tensor bytes; excludes allocator and composition overhead.",
            "active_schema_token_retention": "Schema-token KV positions exposed to online conversational queries after semantic pruning.",
            "structural_route_retention": "Fraction of layer--KV-group routes retaining online resource visibility.",
            "active_resource_kv_visibility_retention": "Occurrence-weighted product of token and route retention for the evaluation workload.",
            "logical_active_resource_kv_bytes": "Unique-cache-weighted resource K/V payload if masked layer, KV-group, and token states are not materialized in active HBM; excludes system/conversation/decode KV and allocator overhead.",
            "logical_preserved_kv_bytes": "Unified cache quantity: exact combination-cache bytes when independent reuse is unavailable, otherwise active independent-resource-cache bytes after structural/semantic pruning.",
            "logical_preserved_kv_retention_vs_combination": "Logical preserved KV divided by the dense exact-combination cache; this is the common cross-configuration comparison.",
        },
        "backbone": {
            "num_hidden_layers": int(backbone.num_hidden_layers),
            "num_attention_heads": int(backbone.num_attention_heads),
            "num_key_value_heads": int(backbone.num_key_value_heads),
            "head_dim": head_dim,
            "dtype_bytes": int(args.dtype_bytes),
            "kv_bytes_per_schema_token": bytes_per_token,
        },
        "resource_cache": {
            **asdict(storage),
            "combination_cache_bytes": combination_bytes,
            "resource_wise_cache_bytes": resource_bytes,
            "hbm_storage_retention": resource_bytes / combination_bytes
            if combination_bytes
            else 0.0,
            "hbm_storage_reduction": 1.0 - resource_bytes / combination_bytes
            if combination_bytes
            else 0.0,
        },
        "cases": cases,
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = REPO_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {output}")
    print(
        f"Resource-wise cache: {storage.unique_resource_entries} entries, "
        f"{resource_bytes / 2**30:.3f} GiB logical KV; "
        f"retention={100 * payload['resource_cache']['hbm_storage_retention']:.2f}%"
    )
    for name, case in payload["cases"].items():
        print(
            f"{name}: token={100 * case['active_schema_token_retention']:.2f}% "
            f"route={100 * case['structural_route_retention']:.2f}% "
            f"visibility={100 * case['active_resource_kv_visibility_retention']:.2f}% "
            f"cache={case['cache_granularity']} "
            f"logical_kv_vs_combo={100 * case['logical_preserved_kv_retention_vs_combination']:.2f}%"
        )


if __name__ == "__main__":
    main()
