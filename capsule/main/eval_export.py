"""
Export the held-out eval split used during training (``--eval_split_size`` on ``train_data``).

Training (``main/train.py``) builds a processed dataset via ``Data.prepare_train_data``,
then ``train_test_split(test_size=eval_split_size, seed=seed)``. This script repeats that
pipeline and writes the matching raw ShareGPT JSON rows for use with ``evaluation/eval.py``.

Run from ``capsule/`` (same split as ``train_config_poc.sh``: ``--eval_split_size 100``, ``--seed 42``)::

    python -m main.eval_export \\
        --train_data ../dataset/dataset_v1/train/train_5000.json \\
        --eval_split_size 100 \\
        --seed 42 \\
        --max_length 4096 \\
        --min_length 1 \\
        --enable_capsule True \\
        --capsule_config_path configs/models/config_241.json \\
        --chat_template qwen3 \\
        --output ../dataset/dataset_temp/train_5000_global_unique_tools_eval_split_100_seed42.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import HfArgumentParser

from configs.args import ModelArgs, TrainingArgs
from src import Data, get_model_and_tokenizer

logger = logging.getLogger(__name__)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _strip_script_only_args(argv: list[str]) -> tuple[list[str], str | None]:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path for exported eval split (required).",
    )
    script_args, rest = pre.parse_known_args(argv)
    return rest, script_args.output


def _resolve_train_data_path(model_args: ModelArgs) -> str:
    train_data = model_args.train_data
    if train_data is None:
        raise ValueError("--train_data is required (ModelArgs.train_data).")
    if isinstance(train_data, (list, tuple)):
        if len(train_data) != 1:
            raise ValueError("eval_export supports a single train_data file only.")
        train_data = train_data[0]
    path = str(train_data)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"train_data not found: {path}")
    return path


def _capsule_compression_flags(model_args: ModelArgs):
    token_config = None
    enable_compression = True
    compress_tool_names = True
    compress_arg_names = True
    compress_sl_tokens = True
    salient_tokens_json_path = None
    salient_positions_json_path = None
    salient_position_window_frac = 0.02
    salient_position_random_seed = None
    content_tool_name = False
    compress_tool_description = False
    compress_arg_description = False
    compress_tool_arg_types = False
    compress_tool_arg_required = False
    compress_tool_arg_constraints = False
    compress_tool_arg_extra_fields = False
    args_saliency = False
    args_saliency_path = None
    args_salience_window_frac = 0.02
    args_salience_window_n = None
    existing_token_position_str = None

    if model_args.capsule_config is not None and getattr(model_args.capsule_config, "position", None) is not None:
        pos = model_args.capsule_config.position
        enable_compression = getattr(pos, "enable_compression", True)
        des = model_args.capsule_config.designated
        compress_tool_names = des.compress_tool_names
        compress_arg_names = des.compress_arg_names
        compress_sl_tokens = getattr(des, "compress_sl_tokens", True)
        salient_tokens_json_path = getattr(des, "salient_tokens_json_path", None)
        salient_positions_json_path = getattr(des, "salient_positions_json_path", None)
        _sw = getattr(des, "salient_position_window_frac", None)
        salient_position_window_frac = 0.02 if _sw is None else float(_sw)
        _rs = getattr(des, "salient_position_random_seed", None)
        salient_position_random_seed = None if _rs is None else int(_rs)
        content_tool_name = bool(des.content_tool_name)
        compress_tool_description = bool(getattr(des, "compress_tool_description", False))
        if "compress_arg_description" in getattr(des, "model_fields_set", set()):
            compress_arg_description = bool(des.compress_arg_description)
        else:
            compress_arg_description = compress_tool_description
        compress_tool_arg_types = bool(getattr(des, "compress_tool_arg_types", False))
        compress_tool_arg_required = bool(getattr(des, "compress_tool_arg_required", False))
        compress_tool_arg_constraints = bool(getattr(des, "compress_tool_arg_constraints", False))
        compress_tool_arg_extra_fields = bool(getattr(des, "compress_tool_arg_extra_fields", False))

    if model_args.capsule_config is not None:
        arg_cfg = getattr(model_args.capsule_config, "args", None)
        if arg_cfg is not None and bool(getattr(arg_cfg, "saliency", False)):
            args_saliency = True
            args_saliency_path = getattr(arg_cfg, "saliency_path", None)
            _aw = getattr(arg_cfg, "salience_window_frac", None)
            args_salience_window_frac = 0.02 if _aw is None else float(_aw)
            _an = getattr(arg_cfg, "salience_window_n", None)
            args_salience_window_n = None if _an is None else int(_an)

    if model_args.enable_capsule and model_args.capsule_config is not None and enable_compression:
        token_config = model_args.capsule_config.token

    if model_args.capsule_config is not None:
        etp = getattr(model_args.capsule_config, "existing_token_position", None)
        if etp is not None:
            existing_token_position_str = etp.value if hasattr(etp, "value") else str(etp)

    return (
        token_config,
        compress_tool_names,
        compress_arg_names,
        compress_sl_tokens,
        salient_tokens_json_path,
        salient_positions_json_path,
        salient_position_window_frac,
        salient_position_random_seed,
        args_saliency,
        args_saliency_path,
        args_salience_window_frac,
        args_salience_window_n,
        content_tool_name,
        compress_tool_description,
        compress_arg_description,
        compress_tool_arg_types,
        compress_tool_arg_required,
        compress_tool_arg_constraints,
        compress_tool_arg_extra_fields,
        existing_token_position_str,
    )


def export_split(
    model_args: ModelArgs,
    training_args: TrainingArgs,
    output_path: str,
) -> dict:
    eval_size_arg = getattr(training_args, "eval_split_size", None)
    if eval_size_arg is None or eval_size_arg <= 0:
        raise ValueError("--eval_split_size must be set to a positive integer.")

    train_data_path = _resolve_train_data_path(model_args)
    (
        token_config,
        compress_tool_names,
        compress_arg_names,
        compress_sl_tokens,
        salient_tokens_json_path,
        salient_positions_json_path,
        salient_position_window_frac,
        salient_position_random_seed,
        args_saliency,
        args_saliency_path,
        args_salience_window_frac,
        args_salience_window_n,
        content_tool_name,
        compress_tool_description,
        compress_arg_description,
        compress_tool_arg_types,
        compress_tool_arg_required,
        compress_tool_arg_constraints,
        compress_tool_arg_extra_fields,
        existing_token_position_str,
    ) = _capsule_compression_flags(model_args)

    tokenizer = get_model_and_tokenizer(model_args, return_tokenizer_only=True)

    train_dataset = Data.prepare_train_data(
        model_args.train_data,
        tokenizer=tokenizer,
        max_length=model_args.max_length,
        min_length=training_args.min_length,
        chat_template=model_args.chat_template,
        seed=training_args.seed,
        cache_dir=model_args.dataset_cache_dir,
        token_config=token_config,
        print_example=training_args.print_example,
        compress_tool_names=compress_tool_names,
        compress_arg_names=compress_arg_names,
        compress_sl_tokens=compress_sl_tokens,
        salient_tokens_json_path=salient_tokens_json_path,
        salient_positions_json_path=salient_positions_json_path,
        salient_position_window_frac=salient_position_window_frac,
        salient_position_random_seed=salient_position_random_seed,
        args_saliency=args_saliency,
        args_saliency_path=args_saliency_path,
        args_salience_window_frac=args_salience_window_frac,
        args_salience_window_n=args_salience_window_n,
        content_tool_name=content_tool_name,
        compress_tool_description=compress_tool_description,
        compress_arg_description=compress_arg_description,
        compress_tool_arg_types=compress_tool_arg_types,
        compress_tool_arg_required=compress_tool_arg_required,
        compress_tool_arg_constraints=compress_tool_arg_constraints,
        compress_tool_arg_extra_fields=compress_tool_arg_extra_fields,
        existing_token_position=existing_token_position_str,
    )
    if train_dataset is None or len(train_dataset) == 0:
        raise RuntimeError("prepare_train_data returned an empty dataset.")

    test_size = min(int(eval_size_arg), len(train_dataset) - 1)
    split = train_dataset.train_test_split(test_size=test_size, seed=training_args.seed)
    eval_dataset = split["test"]
    logger.info(
        "Split eval from train: eval_split_size=%s, train_size=%s, eval_size=%s",
        test_size,
        len(split["train"]),
        len(eval_dataset),
    )

    if "index" not in eval_dataset.column_names:
        raise RuntimeError("Processed eval dataset has no 'index' column; cannot map to raw JSON.")

    with open(train_data_path, encoding="utf-8") as f:
        raw_records = json.load(f)
    if not isinstance(raw_records, list):
        raise ValueError(f"Expected a JSON array in {train_data_path}")

    indices = [int(i) for i in eval_dataset["index"]]
    exported = [raw_records[i] for i in indices]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(exported, f, indent=2, ensure_ascii=False)

    meta = {
        "train_data": train_data_path,
        "output": str(out.resolve()),
        "eval_split_size": test_size,
        "seed": training_args.seed,
        "max_length": model_args.max_length,
        "min_length": training_args.min_length,
        "chat_template": model_args.chat_template,
        "num_raw_records": len(raw_records),
        "num_processed_train": len(split["train"]),
        "num_processed_eval": len(eval_dataset),
        "indices": indices,
    }
    meta_path = out.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Wrote %d eval samples to %s (meta: %s)", len(exported), out, meta_path)
    return meta


def main() -> None:
    argv = list(sys.argv)
    sys.argv, output_path = _strip_script_only_args(argv)
    if not output_path:
        logger.error("--output is required.")
        sys.exit(2)

    parser = HfArgumentParser([ModelArgs, TrainingArgs])
    model_args, training_args = parser.parse_args_into_dataclasses()

    random.seed(training_args.seed)
    np.random.seed(training_args.seed)
    torch.manual_seed(training_args.seed)

    meta = export_split(model_args, training_args, output_path)
    print(json.dumps({"output": meta["output"], "num_eval": meta["num_processed_eval"]}, indent=2))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )
    main()
