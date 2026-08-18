#!/usr/bin/env python3
"""Build a strict layer/head selection config from LOO result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_config", required=True)
    parser.add_argument("--output_config", required=True)
    parser.add_argument("--output_name", default=None)
    parser.add_argument("--layer_loo_json", default=None)
    parser.add_argument("--topk_layers", type=int, default=None)
    parser.add_argument("--head_loo_json", default=None)
    parser.add_argument("--topk_groups", type=int, default=None)
    parser.add_argument(
        "--uncompressed_layers",
        default=None,
        help="Override layers with 'all', 'none', or comma-separated ids.",
    )
    parser.add_argument(
        "--keep_heads",
        default=None,
        help="Override kept heads with 'all', 'none', or comma-separated ids.",
    )
    return parser.parse_args()


def parse_override(value: str | None) -> list[int] | str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized == "all":
        return "all"
    if normalized in {"none", ""}:
        return []
    return sorted({int(item) for item in value.split(",") if item.strip()})


def read_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    config = read_json(args.base_config)
    summary: dict[str, Any] = {"base_config": args.base_config}

    if args.layer_loo_json:
        layer_result = read_json(args.layer_loo_json)
        ranked = layer_result["ranked_layers"]
        topk = args.topk_layers or int(layer_result.get("topk_layers", len(ranked)))
        layers = sorted(int(row["layer"]) for row in ranked[:topk])
        config["layerwise_uncompressed_layers"] = layers
        summary.update({"layer_loo_json": args.layer_loo_json, "selected_layers": layers})

    layer_override = parse_override(args.uncompressed_layers)
    if layer_override is not None:
        config["layerwise_uncompressed_layers"] = layer_override
        summary["selected_layers"] = layer_override

    if args.head_loo_json:
        head_result = read_json(args.head_loo_json)
        ranked = head_result["ranked_groups"]
        topk = args.topk_groups or int(head_result.get("topk_groups", len(ranked)))
        selected = ranked[:topk]
        groups = [int(row["group"]) for row in selected]
        heads = sorted({int(head) for row in selected for head in row["heads"]})
        config["layerwise_head_keep_heads"] = heads
        config["head_keep_groups"] = groups
        config["head_keep_group_size"] = head_result.get("group_size")
        summary.update(
            {
                "head_loo_json": args.head_loo_json,
                "selected_groups": groups,
                "selected_heads": heads,
            }
        )

    head_override = parse_override(args.keep_heads)
    if head_override is not None:
        config["layerwise_head_keep_heads"] = head_override
        summary["selected_heads"] = head_override

    if args.output_name:
        config["output_name"] = args.output_name

    output = Path(args.output_config)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary["output_config"] = str(output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
