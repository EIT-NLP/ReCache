#!/usr/bin/env python3
"""Compute per-sample resource pre-encode and Table 4 logical KV statistics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


CONFIG_NAMES = {
    "structural": ["omega_20_g", "speed", "omega_20_3", "self_attn"],
    "semantic": ["gist", "beacon", "semantic_pruning"],
    "base": ["omega_full", "reroute"],
}

OUTPUT_FILENAMES = {
    "common": "detailed_statistics.json",
    "structural": "configs_structural_samples.json",
    "semantic": "configs_semantic_samples.json",
    "base": "configs_reroute_samples.json",
}

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelGeometry:
    layers: int
    kv_groups: int
    head_dim: int
    dtype_bytes: int


def geometry_from_backbone(
    backbone: Any, *, dtype_bytes: int
) -> ModelGeometry:
    """Read the logical KV tensor geometry from a Hugging Face config."""
    head_dim = int(
        getattr(backbone, "head_dim", 0)
        or (
            int(backbone.hidden_size)
            // int(backbone.num_attention_heads)
        )
    )
    geometry = ModelGeometry(
        layers=int(backbone.num_hidden_layers),
        kv_groups=int(backbone.num_key_value_heads),
        head_dim=head_dim,
        dtype_bytes=int(dtype_bytes),
    )
    if min(asdict(geometry).values()) <= 0:
        raise ValueError("model geometry values must be positive")
    return geometry


def causal_pairs(length: int) -> int:
    """Return the number of pairs in a causal attention triangle."""
    length = int(length)
    if length < 0:
        raise ValueError("length must be non-negative")
    return length * (length + 1) // 2


def _token_lengths(values: Sequence[int]) -> list[int]:
    lengths = list(values)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in lengths):
        raise ValueError("token lengths must be non-negative integers")
    return lengths


def build_common_record(
    sample_index: int,
    system_tokens: int,
    resource_tokens: int,
    query_tokens: int,
    preencode_lengths: Sequence[int],
) -> dict[str, Any]:
    """Build the configuration-independent statistics for one sample."""
    scalars = _token_lengths([system_tokens, resource_tokens, query_tokens])
    system_tokens, resource_tokens, query_tokens = scalars
    lengths = _token_lengths(preencode_lengths)
    retained_resources = sum(lengths)
    original_pairs = causal_pairs(system_tokens + resource_tokens)
    preencode_pairs = (
        causal_pairs(system_tokens)
        + system_tokens * retained_resources
        + sum(causal_pairs(length) for length in lengths)
    )
    cross_pairs = sum(
        lengths[i] * lengths[j]
        for i in range(len(lengths))
        for j in range(i)
    )
    removed_pairs = original_pairs - preencode_pairs
    original_kv_length = system_tokens + query_tokens + retained_resources
    return {
        "sample_index": int(sample_index),
        "system_tokens": system_tokens,
        "resource_nums": len(lengths),
        "resource_tokens": resource_tokens,
        "query_tokens": query_tokens,
        "total_tokens": system_tokens + resource_tokens + query_tokens,
        "original_prefill_length": resource_tokens,
        "original_prefill_length_with_system": system_tokens + resource_tokens,
        "preencode_lengths": lengths,
        "preencode_kv_lengths_with_system": [
            system_tokens + length for length in lengths
        ],
        "original_kv_length": original_kv_length,
        "retained_resource_kv_lengths": lengths,
        "original_prefill_attention_pairs": original_pairs,
        "preencode_attention_pairs": preencode_pairs,
        "cross_resource_attention_pairs": cross_pairs,
        "total_attention_pairs_removed": removed_pairs,
        "attention_pair_reduction": (
            removed_pairs / original_pairs if original_pairs else 0.0
        ),
    }


def build_config_record(
    common: dict[str, Any],
    retained_resource_lengths: Sequence[int],
    kept_layers: int,
    kept_groups: int,
    geometry: ModelGeometry,
) -> dict[str, Any]:
    """Compute logical KV storage for one retention policy and sample."""
    retained_lengths = _token_lengths(retained_resource_lengths)
    if len(retained_lengths) != int(common["resource_nums"]):
        raise ValueError("retained resource lengths must align with resources")
    if not 0 <= kept_layers <= geometry.layers:
        raise ValueError("kept_layers is outside the model")
    if not 0 <= kept_groups <= geometry.kv_groups:
        raise ValueError("kept_groups is outside the model")

    context = int(common["system_tokens"]) + int(common["query_tokens"])
    baseline_resource = sum(common["retained_resource_kv_lengths"])
    retained_resource = sum(retained_lengths)
    total_routes = geometry.layers * geometry.kv_groups
    visible_routes = int(kept_layers) * int(kept_groups)
    original_slots = (context + baseline_resource) * total_routes
    context_slots = context * total_routes
    resource_slots = retained_resource * visible_routes
    retained_slots = context_slots + resource_slots
    retention = retained_slots / original_slots if original_slots else 0.0
    record: dict[str, Any] = {
        "retained_layers": int(kept_layers),
        "retained_kv_head_groups": int(kept_groups),
        "retained_resource_token_lengths": retained_lengths,
        "retained_resource_tokens": retained_resource,
        "original_kv_length": context + baseline_resource,
    }
    # Only defined when every route is resource-visible (no context-only routes).
    if visible_routes == total_routes:
        record["retained_kv_length"] = context + retained_resource
    record.update(
        {
            "retained_kv_length_dense_equivalent": retained_slots / total_routes,
            "original_kv_token_slots": original_slots,
            "retained_context_kv_token_slots": context_slots,
            "retained_resource_kv_token_slots": resource_slots,
            "retained_kv_token_slots": retained_slots,
            "logical_kv_bytes": (
                retained_slots * 2 * geometry.head_dim * geometry.dtype_bytes
            ),
            "kv_retention": retention,
            "kv_reduction": 1.0 - retention,
            "retained_kv_route_lengths": {
                "resource_visible": {
                    "routes": visible_routes,
                    "length": context + retained_resource,
                },
                "context_only": {
                    "routes": total_routes - visible_routes,
                    "length": context,
                },
            },
        }
    )
    return record


def gist_lengths(resource_lengths: Sequence[int]) -> list[int]:
    """Return one retained Gist summary position for every resource."""
    lengths = _token_lengths(resource_lengths)
    return [1 for _ in lengths]


def beacon_lengths(
    resource_lengths: Sequence[int], interval: int = 4
) -> list[int]:
    """Return one retained Beacon position for each complete token interval."""
    lengths = _token_lengths(resource_lengths)
    interval = int(interval)
    if interval <= 0:
        raise ValueError("Beacon interval must be positive")
    return [length // interval for length in lengths]


def build_config_groups(
    common: dict[str, Any],
    semantic_lengths: Sequence[int],
    geometry: ModelGeometry,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Build the structural, semantic, and base Table 4 config groups."""
    full_lengths = list(common["retained_resource_kv_lengths"])
    semantic_lengths = _token_lengths(semantic_lengths)
    if len(semantic_lengths) != len(full_lengths):
        raise ValueError("semantic lengths must align with resources")
    return {
        "structural": {
            "omega_20_g": build_config_record(
                common, full_lengths, 20, 8, geometry
            ),
            "speed": build_config_record(
                common, full_lengths, 20, 8, geometry
            ),
            "omega_20_3": build_config_record(
                common, full_lengths, 20, 3, geometry
            ),
            "self_attn": build_config_record(
                common, full_lengths, 20, 3, geometry
            ),
        },
        "semantic": {
            "gist": build_config_record(
                common, gist_lengths(full_lengths), 36, 8, geometry
            ),
            "beacon": build_config_record(
                common, beacon_lengths(full_lengths), 36, 8, geometry
            ),
            "semantic_pruning": build_config_record(
                common, semantic_lengths, 36, 8, geometry
            ),
        },
        "base": {
            "omega_full": build_config_record(
                common, full_lengths, 36, 8, geometry
            ),
            "reroute": build_config_record(
                common, semantic_lengths, 20, 3, geometry
            ),
        },
    }


def percentile(values: Sequence[float], quantile: float) -> float:
    """Return a deterministic linearly interpolated percentile."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    position = (len(ordered) - 1) * float(quantile)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


def summarize_config_records(
    samples: Sequence[dict[str, Any]], config_names: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Aggregate logical KV statistics without averaging retention ratios."""
    output: dict[str, dict[str, Any]] = {}
    for name in config_names:
        rows = [sample["configs"][name] for sample in samples]
        original_slots = sum(row["original_kv_token_slots"] for row in rows)
        retained_slots = sum(row["retained_kv_token_slots"] for row in rows)
        logical_bytes = sum(row["logical_kv_bytes"] for row in rows)
        reductions = [row["kv_reduction"] for row in rows]
        retention = retained_slots / original_slots if original_slots else 0.0
        output[name] = {
            "sample_count": len(rows),
            "retained_resource_tokens_total": sum(
                row["retained_resource_tokens"] for row in rows
            ),
            "retained_resource_tokens_mean": (
                statistics.fmean(
                    row["retained_resource_tokens"] for row in rows
                )
                if rows
                else 0.0
            ),
            "original_kv_token_slots_total": original_slots,
            "original_kv_token_slots_mean": (
                statistics.fmean(
                    row["original_kv_token_slots"] for row in rows
                )
                if rows
                else 0.0
            ),
            "retained_kv_token_slots_total": retained_slots,
            "retained_kv_token_slots_mean": (
                statistics.fmean(
                    row["retained_kv_token_slots"] for row in rows
                )
                if rows
                else 0.0
            ),
            "logical_kv_bytes_total": logical_bytes,
            "logical_kv_gib_total": logical_bytes / (1024**3),
            "corpus_kv_retention": retention,
            "corpus_kv_reduction": 1.0 - retention,
            "sample_kv_reduction": {
                "mean": statistics.fmean(reductions) if reductions else 0.0,
                "p5": percentile(reductions, 0.05),
                "p25": percentile(reductions, 0.25),
                "median": percentile(reductions, 0.50),
                "p75": percentile(reductions, 0.75),
                "p95": percentile(reductions, 0.95),
            },
        }
    return output


def semantic_retained_count(
    token_length: int,
    spans: Sequence[tuple[int, int]],
    keep_last: int = 1,
) -> int:
    """Count the union of semantic spans and a final-token suffix."""
    token_length = int(token_length)
    keep_last = int(keep_last)
    if token_length < 0 or keep_last < 0:
        raise ValueError("semantic token lengths must be non-negative")
    kept: set[int] = set()
    for start, end in spans:
        start, end = int(start), int(end)
        if start < 0 or end < start or end > token_length:
            raise ValueError("semantic span is outside its resource")
        kept.update(range(start, end))
    kept.update(range(max(0, token_length - keep_last), token_length))
    return len(kept)


def first_human_value(conversations: Sequence[dict[str, Any]]) -> str:
    """Return the raw value/content of the first human/user message."""
    for message in conversations:
        role = message.get("from", message.get("role"))
        if role in {"human", "user"}:
            value = message.get("value", message.get("content", ""))
            if not isinstance(value, str):
                raise ValueError("human query must be a string")
            return value
    raise ValueError("sample has no human query")


def measure_single_resource(
    formatted: tuple[Any, ...],
    tokenizer: Any,
    *,
    keep_semantic: bool,
) -> dict[str, int]:
    """Measure one independently formatted resource and optional semantic KV."""
    text, _tools_start, _tools_end, per_tool, unmask, _subspans = formatted
    tokenizer(text, add_special_tokens=True)["input_ids"]
    valid = [
        (int(start), int(end))
        for start, end in per_tool
        if int(start) >= 0 and int(end) > int(start)
    ]
    if len(valid) != 1:
        raise ValueError("independent resource must have exactly one valid span")
    start, end = valid[0]
    token_length = end - start
    result = {"token_length": token_length}
    if keep_semantic:
        spans = unmask[0] if unmask else []
        relative: list[tuple[int, int]] = []
        for span_start, span_end in spans:
            clipped_start = max(start, int(span_start))
            clipped_end = min(end, int(span_end))
            if clipped_end > clipped_start:
                relative.append(
                    (clipped_start - start, clipped_end - start)
                )
        result["semantic_token_length"] = semantic_retained_count(
            token_length,
            relative,
            keep_last=1,
        )
    return result


def _default_formatter_api() -> dict[str, Any]:
    from capsule.analysis.compute_efficiency_metrics import (
        _format_first_turn,
        format_single_resource,
        parse_resource_objects,
    )

    return {
        "parse_resources": parse_resource_objects,
        "format_dense": _format_first_turn,
        "format_resource": format_single_resource,
    }


def extract_sample_records(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    omega_config: Any,
    semantic_config: Any,
    geometry: ModelGeometry,
    *,
    formatter_api: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Extract common measurements once and build all configuration records."""
    api = formatter_api or _default_formatter_api()
    common_records: list[dict[str, Any]] = []
    grouped_records: dict[str, list[dict[str, Any]]] = {
        "structural": [],
        "semantic": [],
        "base": [],
    }
    for sample_index, row in enumerate(rows):
        try:
            query = first_human_value(row.get("conversations") or [])
            query_tokens = len(
                tokenizer(query, add_special_tokens=False)["input_ids"]
            )
            resources = api["parse_resources"](row.get("tools") or "")
            if not resources:
                raise ValueError("sample has no resources")
            dense = api["format_dense"](row, tokenizer, omega_config)
            if dense is None:
                raise ValueError("dense formatter returned no prompt")
            _text, tools_start, tools_end, _per_tool, _unmask, _subspans = dense
            tools_start, tools_end = int(tools_start), int(tools_end)
            if tools_start < 0 or tools_end <= tools_start:
                raise ValueError("dense resource boundary is invalid")

            preencode_lengths: list[int] = []
            semantic_lengths: list[int] = []
            for resource in resources:
                omega_formatted = api["format_resource"](
                    row, resource, tokenizer, omega_config
                )
                semantic_formatted = api["format_resource"](
                    row, resource, tokenizer, semantic_config
                )
                omega_measure = measure_single_resource(
                    omega_formatted,
                    tokenizer,
                    keep_semantic=False,
                )
                semantic_measure = measure_single_resource(
                    semantic_formatted,
                    tokenizer,
                    keep_semantic=True,
                )
                if omega_measure["token_length"] != semantic_measure["token_length"]:
                    raise ValueError(
                        "semantic formatter changed the complete resource length"
                    )
                preencode_lengths.append(omega_measure["token_length"])
                semantic_lengths.append(
                    semantic_measure["semantic_token_length"]
                )

            common = build_common_record(
                sample_index,
                tools_start,
                tools_end - tools_start,
                query_tokens,
                preencode_lengths,
            )
            groups = build_config_groups(common, semantic_lengths, geometry)
        except Exception as error:
            raise ValueError(f"sample {sample_index}: {error}") from error

        common_records.append(common)
        for group in grouped_records:
            grouped_records[group].append(
                {"sample_index": sample_index, "configs": groups[group]}
            )
    validate_payload_alignment(common_records, grouped_records)
    return common_records, grouped_records


def validate_payload_alignment(
    common_records: Sequence[dict[str, Any]],
    grouped_records: dict[str, Sequence[dict[str, Any]]],
) -> None:
    """Require identical, contiguous sample indices in every output group."""
    expected = [int(row["sample_index"]) for row in common_records]
    if expected != list(range(len(common_records))):
        raise ValueError("common sample indices are not contiguous")
    for group, rows in grouped_records.items():
        actual = [int(row["sample_index"]) for row in rows]
        if actual != expected:
            raise ValueError(f"sample indices are misaligned for {group}")


def _numeric_summary(
    records: Sequence[dict[str, Any]], fields: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for field in fields:
        values = [record[field] for record in records]
        summary[field] = {
            "total": sum(values),
            "mean": statistics.fmean(values) if values else 0.0,
            "p5": percentile(values, 0.05),
            "p25": percentile(values, 0.25),
            "median": percentile(values, 0.50),
            "p75": percentile(values, 0.75),
            "p95": percentile(values, 0.95),
        }
    return summary


def _repo_relative_path(path: str | Path) -> str:
    """Return a repository-relative path for output metadata."""
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    return resolved.resolve().relative_to(REPO_ROOT).as_posix()


def build_payloads(
    common_records: list[dict[str, Any]],
    grouped_records: dict[str, list[dict[str, Any]]],
    metadata: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Create the four final payloads with selected common sample data."""
    validate_payload_alignment(common_records, grouped_records)
    geometry = metadata["geometry"]
    geometry_payload = asdict(geometry) if isinstance(geometry, ModelGeometry) else dict(geometry)
    base = {
        "data": str(metadata["data"]),
        "tokenizer": str(metadata["tokenizer"]),
        "model_geometry": geometry_payload,
        "num_samples": len(common_records),
    }
    if metadata.get("config_sources"):
        base["config_sources"] = {
            name: _repo_relative_path(source)
            for name, source in metadata["config_sources"].items()
        }
    common_payload = {
        "schema_version": "reroute_resource_preencode_samples_v1",
        **base,
        "definitions": {
            "kv_token_slot": "One token position in one layer and one KV head group.",
            "attention_pair": "One allowed causal query-key token pair before head/layer multiplication.",
            "original_kv_length": "System plus raw query plus independently pre-encoded resource positions in omega_full.",
        },
        "samples": common_records,
        "summary": _numeric_summary(
            common_records,
            [
                "system_tokens",
                "resource_nums",
                "resource_tokens",
                "query_tokens",
                "total_tokens",
                "original_prefill_attention_pairs",
                "preencode_attention_pairs",
                "cross_resource_attention_pairs",
                "total_attention_pairs_removed",
                "attention_pair_reduction",
            ],
        ),
    }
    payloads: dict[str, dict[str, Any]] = {"common": common_payload}
    prefill_fields = (
        "system_tokens",
        "resource_tokens",
        "query_tokens",
        "total_tokens",
        "original_prefill_length",
        "original_prefill_length_with_system",
        "preencode_lengths",
        "preencode_kv_lengths_with_system",
    )
    for group in ("structural", "semantic", "base"):
        names = CONFIG_NAMES[group]
        records = grouped_records[group]
        samples = [
            {
                "sample_index": record["sample_index"],
                **{field: common[field] for field in prefill_fields},
                "configs": record["configs"],
            }
            for common, record in zip(common_records, records, strict=True)
        ]
        payloads[group] = {
            "schema_version": f"reroute_table4_{group}_samples_v1",
            **base,
            "shared_sample_statistics": OUTPUT_FILENAMES["common"],
            "config_names": names,
            "samples": samples,
            "summary": summarize_config_records(records, names),
        }
    return payloads


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON through a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_payloads(
    payloads: dict[str, dict[str, Any]], output_dir: Path
) -> list[Path]:
    """Write the four payloads using stable requested filenames."""
    output_dir = Path(output_dir)
    paths: list[Path] = []
    for group in ("common", "structural", "semantic", "base"):
        path = output_dir / OUTPUT_FILENAMES[group]
        write_json_atomic(path, payloads[group])
        paths.append(path)
    return paths


def _resolve_file(path: str | Path) -> Path:
    path = Path(path).expanduser()
    for candidate in (path, REPO_ROOT / path):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="dataset/dataset_v1/test_seen/test_1000.json",
    )
    parser.add_argument("--tokenizer", default="tmp/qwen3_tokenizer")
    parser.add_argument("--backbone-config", default="tmp/qwen3_tokenizer")
    parser.add_argument(
        "--omega-config",
        default="capsule/configs/models/config_11.json",
    )
    parser.add_argument(
        "--semantic-config",
        default="capsule/configs/models/config_2121.json",
    )
    parser.add_argument(
        "--reroute-config",
        default="capsule/configs/models/config_11_cped_des_arg.json",
    )
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--expected-samples", type=int, default=1000)
    parser.add_argument(
        "--output-dir",
        default="capsule/analysis/efficiency_stats",
    )
    return parser.parse_args()


def main() -> None:
    for path in (REPO_ROOT, REPO_ROOT / "capsule"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from transformers import AutoConfig, AutoTokenizer

    from capsule.analysis.compute_efficiency_metrics import (
        _selected_groups,
        _selected_layers,
        load_sparse_config,
        semantic_pruning_enabled,
        supports_independent_resource_cache,
    )

    args = parse_args()
    data_path = _resolve_file(args.data)
    tokenizer_path = Path(args.tokenizer).expanduser()
    if tokenizer_path.exists():
        tokenizer_path = tokenizer_path.resolve()
    backbone_path = Path(args.backbone_config).expanduser()
    if backbone_path.exists():
        backbone_path = backbone_path.resolve()

    rows = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("dataset must be a JSON array")
    if len(rows) != args.expected_samples:
        raise ValueError(
            f"expected {args.expected_samples} samples, found {len(rows)}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        trust_remote_code=True,
        local_files_only=tokenizer_path.exists(),
    )
    backbone = AutoConfig.from_pretrained(
        str(backbone_path),
        trust_remote_code=True,
        local_files_only=backbone_path.exists(),
    )
    geometry = geometry_from_backbone(
        backbone,
        dtype_bytes=args.dtype_bytes,
    )
    omega_path, omega_config = load_sparse_config(args.omega_config)
    semantic_path, semantic_config = load_sparse_config(args.semantic_config)
    reroute_path, reroute_config = load_sparse_config(args.reroute_config)

    if not supports_independent_resource_cache(omega_config):
        raise ValueError("omega config must enable independent resource encoding")
    if not semantic_pruning_enabled(semantic_config):
        raise ValueError("semantic config must enable semantic pruning")
    if _selected_layers(reroute_config, geometry.layers) != 20:
        raise ValueError("reroute config must retain exactly 20 resource layers")
    if _selected_groups(reroute_config, geometry.kv_groups) != 3:
        raise ValueError("reroute config must retain exactly 3 KV groups")

    common_records, grouped_records = extract_sample_records(
        rows,
        tokenizer,
        omega_config,
        semantic_config,
        geometry,
    )
    payloads = build_payloads(
        common_records,
        grouped_records,
        {
            "data": str(data_path),
            "tokenizer": str(tokenizer_path),
            "geometry": geometry,
            "config_sources": {
                "omega_full": str(omega_path),
                "semantic_pruning": str(semantic_path),
                "reroute": str(reroute_path),
                "gist": str(
                    _resolve_file(
                        "capsule/configs/models/baseline/base_gist_config.json"
                    )
                ),
                "beacon": str(
                    _resolve_file(
                        "capsule/configs/models/baseline/base_beacon_config.json"
                    )
                ),
            },
        },
    )
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    paths = write_payloads(payloads, output_dir.resolve())
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
