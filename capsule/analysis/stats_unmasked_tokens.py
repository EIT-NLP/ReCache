#!/usr/bin/env python3
"""Report total/average unmasked tool tokens for capsule configs on ShareGPT data.

Run from ``capsule/``::

    python analysis/stats_unmasked_tokens.py \\
      --train-json ../dataset/dataset_v1/train/train_5000.json \\
      --model-path /home/fangyichu/compression/models/Qwen3-1.7B
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

_CAPSULE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CAPSULE_ROOT.parent
if str(_CAPSULE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CAPSULE_ROOT))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configs.base.base_model import SparseSummaryConfig  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from utils.data_conversion.sharegpt import apply_chat_template_sharegpt  # noqa: E402


DEFAULT_CONFIGS = (
    "configs/models/config_214.json",
    "configs/models/config_215.json",
    "configs/models/config_217.json",
)


@dataclass
class UnmaskFlags:
    compress_tool_names: bool
    compress_arg_names: bool
    compress_sl_tokens: bool
    salient_tokens_json_path: str | None
    salient_positions_json_path: str | None
    salient_position_window_frac: float
    salient_position_random_seed: int | None
    args_saliency: bool
    args_saliency_path: str | None
    args_salience_window_frac: float
    args_salience_window_n: int | None
    content_tool_name: bool
    existing_token_position: str | None


@dataclass
class ConfigStats:
    config_path: str
    n_samples: int
    n_samples_with_tools: int
    n_tools: int
    total_unmasked_tokens: int
    avg_unmasked_per_sample: float
    avg_unmasked_per_tool: float

    def as_dict(self) -> dict:
        return {
            "config": self.config_path,
            "n_samples": self.n_samples,
            "n_samples_with_tools": self.n_samples_with_tools,
            "n_tools": self.n_tools,
            "total_unmasked_tokens": self.total_unmasked_tokens,
            "avg_unmasked_per_sample": round(self.avg_unmasked_per_sample, 2),
            "avg_unmasked_per_tool": round(self.avg_unmasked_per_tool, 2),
        }


def _resolve_config_path(path: str) -> str:
    p = Path(path)
    if p.is_file():
        return str(p.resolve())
    for base in (_CAPSULE_ROOT, _REPO_ROOT, Path.cwd()):
        candidate = base / path
        if candidate.is_file():
            return str(candidate.resolve())
    raise FileNotFoundError(path)


def _flags_from_config(config_path: str) -> UnmaskFlags:
    with open(config_path, encoding="utf-8") as f:
        cfg = SparseSummaryConfig(**json.load(f))
    des = cfg.designated
    flags = UnmaskFlags(
        compress_tool_names=des.compress_tool_names,
        compress_arg_names=des.compress_arg_names,
        compress_sl_tokens=getattr(des, "compress_sl_tokens", True),
        salient_tokens_json_path=getattr(des, "salient_tokens_json_path", None),
        salient_positions_json_path=getattr(des, "salient_positions_json_path", None),
        salient_position_window_frac=(
            0.02 if getattr(des, "salient_position_window_frac", None) is None
            else float(des.salient_position_window_frac)
        ),
        salient_position_random_seed=(
            None if getattr(des, "salient_position_random_seed", None) is None
            else int(des.salient_position_random_seed)
        ),
        args_saliency=False,
        args_saliency_path=None,
        args_salience_window_frac=0.02,
        args_salience_window_n=None,
        content_tool_name=bool(getattr(des, "content_tool_name", False)),
        existing_token_position=(
            cfg.existing_token_position.value
            if getattr(cfg, "existing_token_position", None) is not None
            and hasattr(cfg.existing_token_position, "value")
            else (
                str(cfg.existing_token_position)
                if getattr(cfg, "existing_token_position", None) is not None
                else None
            )
        ),
    )
    arg_cfg = getattr(cfg, "args", None)
    if arg_cfg is not None and bool(getattr(arg_cfg, "saliency", False)):
        flags.args_saliency = True
        flags.args_saliency_path = getattr(arg_cfg, "saliency_path", None)
        _aw = getattr(arg_cfg, "salience_window_frac", None)
        flags.args_salience_window_frac = 0.02 if _aw is None else float(_aw)
        _an = getattr(arg_cfg, "salience_window_n", None)
        flags.args_salience_window_n = None if _an is None else int(_an)
    return flags


def _count_unmasked_tokens(unmask_spans: list[list[tuple[int, int]]]) -> int:
    seen: set[int] = set()
    for spans in unmask_spans:
        for lo, hi in spans:
            seen.update(range(int(lo), int(hi)))
    return len(seen)


def _first_user_message(conversations: list[dict]) -> dict | None:
    for msg in conversations:
        if msg.get("from") in ("human", "user"):
            return msg
    return conversations[0] if conversations else None


def stats_for_config(
    *,
    rows: list[dict],
    tokenizer,
    config_path: str,
    flags: UnmaskFlags,
) -> ConfigStats:
    total_unmasked = 0
    n_tools = 0
    n_with_tools = 0

    for row in rows:
        conversations = row.get("conversations") or []
        msg = _first_user_message(conversations)
        if msg is None:
            continue
        tools = row.get("tools") or ""
        if not tools:
            continue

        _, _, _, _, unmask_spans, _ = apply_chat_template_sharegpt(
            tokenizer,
            [msg],
            system=row.get("system") or "",
            tools=tools,
            compress_tool_names=flags.compress_tool_names,
            compress_arg_names=flags.compress_arg_names,
            compress_sl_tokens=flags.compress_sl_tokens,
            salient_tokens_json_path=flags.salient_tokens_json_path,
            salient_positions_json_path=flags.salient_positions_json_path,
            salient_position_window_frac=flags.salient_position_window_frac,
            salient_position_random_seed=flags.salient_position_random_seed,
            args_saliency=flags.args_saliency,
            args_saliency_path=flags.args_saliency_path,
            args_salience_window_frac=flags.args_salience_window_frac,
            args_salience_window_n=flags.args_salience_window_n,
            content_tool_name=flags.content_tool_name,
            existing_token_position=flags.existing_token_position,
        )
        if not unmask_spans:
            continue

        n_with_tools += 1
        n_tools += len(unmask_spans)
        total_unmasked += _count_unmasked_tokens(unmask_spans)

    n_samples = len(rows)
    return ConfigStats(
        config_path=config_path,
        n_samples=n_samples,
        n_samples_with_tools=n_with_tools,
        n_tools=n_tools,
        total_unmasked_tokens=total_unmasked,
        avg_unmasked_per_sample=total_unmasked / n_samples if n_samples else 0.0,
        avg_unmasked_per_tool=total_unmasked / n_tools if n_tools else 0.0,
    )


def _print_table(stats: list[ConfigStats]) -> None:
    headers = (
        "config",
        "samples",
        "w/tools",
        "tools",
        "total_unmasked",
        "avg/sample",
        "avg/tool",
    )
    rows = [
        (
            Path(s.config_path).name,
            str(s.n_samples),
            str(s.n_samples_with_tools),
            str(s.n_tools),
            str(s.total_unmasked_tokens),
            f"{s.avg_unmasked_per_sample:.2f}",
            f"{s.avg_unmasked_per_tool:.2f}",
        )
        for s in stats
    ]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-json",
        default="../dataset/dataset_v1/train/train_5000.json",
        help="ShareGPT JSON array (default: train_5000.json)",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("MODEL_PATH", "/home/fangyichu/compression/models/Qwen3-1.7B"),
        help="Tokenizer directory",
    )
    parser.add_argument(
        "--config",
        action="append",
        dest="configs",
        help="Capsule config JSON (repeatable; default: config_214/215/217)",
    )
    args = parser.parse_args()

    train_path = Path(args.train_json)
    if not train_path.is_file():
        train_path = _CAPSULE_ROOT / args.train_json
    if not train_path.is_file():
        train_path = _REPO_ROOT / args.train_json.lstrip("../")
    if not train_path.is_file():
        raise FileNotFoundError(args.train_json)

    config_paths = [_resolve_config_path(p) for p in (args.configs or DEFAULT_CONFIGS)]

    with open(train_path, encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSON array in {train_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    all_stats: list[ConfigStats] = []
    for config_path in config_paths:
        flags = _flags_from_config(config_path)
        all_stats.append(
            stats_for_config(
                rows=rows,
                tokenizer=tokenizer,
                config_path=config_path,
                flags=flags,
            )
        )

    print(f"train_json: {train_path.resolve()}")
    print(f"model_path: {args.model_path}")
    print()
    _print_table(all_stats)
    print()
    print(json.dumps([s.as_dict() for s in all_stats], indent=2))


if __name__ == "__main__":
    main()
