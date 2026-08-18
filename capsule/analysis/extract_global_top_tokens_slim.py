#!/usr/bin/env python3
"""
Read capsule/masks/topk_tokens_all.json (large) and write a small JSON file
with only global_top_tokens (from source key global_top_tokens_all_samples),
keeping per-entry fields: rank, token_id, token, appearanceCount, score_sum.

Output is pretty-printed (indent=2).

Run from repository root (recommended):
  conda activate beacon
  python capsule/analysis/extract_global_top_tokens_slim.py capsule/masks/topk_tokens_all.json

Explicit output path:
  conda activate beacon
  python capsule/analysis/extract_global_top_tokens_slim.py capsule/masks/topk_tokens_all.json \\
    -o capsule/configs/topk/topk_tokens_17b_backbone.json

From this file's directory:
  conda activate beacon
  cd capsule/analysis && python extract_global_top_tokens_slim.py ../masks/topk_tokens_all.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from decimal import Decimal

_CAPSULE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEFAULT_INPUT = os.path.join(_CAPSULE_DIR, "masks", "topk_tokens_all.json")

SOURCE_ARRAY_KEY = "global_top_tokens_all_samples"
OUTPUT_ROOT_KEY = "global_top_tokens"

JSON_INDENT = 2


def _json_scalar(x):
    if isinstance(x, Decimal):
        return float(x)
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return x
    return x


def slim_entry(rec: dict) -> dict:
    out: dict = {}
    if "rank" in rec:
        out["rank"] = _json_scalar(rec["rank"])
    if "token_id" in rec:
        out["token_id"] = _json_scalar(rec["token_id"])
    if "token" in rec:
        out["token"] = rec["token"]
    if "appearance_count" in rec:
        out["appearanceCount"] = _json_scalar(rec["appearance_count"])
    if "score_sum" in rec:
        out["score_sum"] = _json_scalar(rec["score_sum"])
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "input_path",
        nargs="?",
        default=_DEFAULT_INPUT,
    )
    p.add_argument(
        "-o",
        "--output",
        default="",
        help="Output JSON path (default: <input_dir>/topk_tokens_all_global_top_tokens.json)",
    )
    args = p.parse_args()

    inp = os.path.abspath(args.input_path)
    if not os.path.isfile(inp):
        print(f"Error: not a file: {inp}", file=sys.stderr)
        return 1

    out = args.output or os.path.join(
        os.path.dirname(inp), "topk_tokens_all_global_top_tokens.json"
    )
    out = os.path.abspath(out)

    try:
        import ijson
    except ImportError:
        print("ijson required: pip install ijson", file=sys.stderr)
        return 1

    path = f"{SOURCE_ARRAY_KEY}.item"
    rows: list[dict] = []
    with open(inp, "rb") as fin:
        for item in ijson.items(fin, path):
            if not isinstance(item, dict):
                continue
            rows.append(slim_entry(item))
            if len(rows) % 100 == 0:
                print(f"  {len(rows)} global entries...", flush=True)

    payload = {OUTPUT_ROOT_KEY: rows}
    with open(out, "w", encoding="utf-8") as fout:
        json.dump(payload, fout, indent=JSON_INDENT, ensure_ascii=False)
        fout.write("\n")

    print(f"Done: {len(rows)} entries -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
