"""
Evaluate a saved CapsuleTrainer checkpoint on an OOD JSON dataset using
:class:`src.trainer.CapsuleTrainer.evaluate` (same loss / perplexity / tool_call
metrics as ``trainer_state.json`` ``log_history`` entries).

Run from the ``capsule`` directory::

    python -m main.eval_ood \\
        --checkpoint path/to/checkpoint-700 \\
        --model_name_or_path path/to/Qwen3-1.7B \\
        --capsule_config_path configs/models/config_23.json \\
        --enable_capsule true \\
        ...

Optional: ``--ood_eval_data`` (defaults to repo ``dataset/cp_test_poc.json``).

Do not launch this entrypoint with the ``deepspeed`` CLI or ``--deepspeed`` ZeRO configs:
sharded embedding weights are not valid 2-D tensors for ``torch.embedding`` during a plain
``Trainer.evaluate``-style forward (see ``eval_ood.sh``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import HfArgumentParser

from configs.base.insertion_rules import VocabMode
from configs.args import ModelArgs, TrainingArgs
from src import Data, DefaultDataCollator, get_model_and_tokenizer, resize_model_vocab_for_tokenizer
from src.trainer import CapsuleTrainer, EvalGenerationMetricsCallback

logger = logging.getLogger(__name__)


def _strip_launcher_argv_tokens(argv: list[str]) -> list[str]:
    """Drop tokens distributed launchers add that are not always registered on dataclasses.

    ``HfArgumentParser`` raises if anything remains after parse when
    ``return_remaining_strings`` is false. We parse with leftovers allowed, then drop
    only well-known launcher noise and treat anything else as a user typo.
    """
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--local_rank") or tok.startswith("--local-rank"):
            if "=" not in tok and i + 1 < len(argv) and not str(argv[i + 1]).startswith("-"):
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    return out


for _name in (
    "filelock",
    "fsspec",
    "urllib3",
    "transformers",
    "datasets",
    "accelerate",
    "deepspeed",
):
    logging.getLogger(_name).setLevel(logging.WARNING)


def _repo_root() -> Path:
    # capsule/main/eval_ood.py -> parents[2] == compression repo root
    return Path(__file__).resolve().parents[2]


def _strip_script_only_args(argv: list[str]) -> tuple[list[str], str, str]:
    """Remove --checkpoint and --ood_eval_data before HfArgumentParser runs."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--checkpoint", type=str, required=True)
    default_ood = _repo_root() / "dataset" / "cp_test_poc.json"
    pre.add_argument("--ood_eval_data", type=str, default=str(default_ood))
    script_args, rest = pre.parse_known_args(argv)
    return rest, script_args.checkpoint, script_args.ood_eval_data


def _unwrap_model(model):
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def _normalize_layerwise_keep_config(config_dict: dict) -> dict:
    # Keep in sync with capsule/src/__init__.py and evaluation/objs/api_client.py.
    config_dict = dict(config_dict)
    keep_layers = config_dict.pop("layerwise_keep_layers", None)
    keep_mode = config_dict.pop("layerwise_keep_mode", None)
    if keep_layers is not None or keep_mode is not None:
        if keep_layers is None:
            raise ValueError("layerwise_keep_mode requires layerwise_keep_layers.")
        mode = str(keep_mode or "retained_token").lower()
        mode_to_field = {
            "config_11": "layerwise_uncompressed_layers",
            "config11": "layerwise_uncompressed_layers",
            "uncompressed": "layerwise_uncompressed_layers",
            "config_212": "layerwise_retained_token_keep_layers",
            "config212": "layerwise_retained_token_keep_layers",
            "2.1.2": "layerwise_retained_token_keep_layers",
            "config_214": "layerwise_retained_token_keep_layers",
            "config214": "layerwise_retained_token_keep_layers",
            "2.1.4": "layerwise_retained_token_keep_layers",
            "retained_token": "layerwise_retained_token_keep_layers",
            "retained_mask": "layerwise_retained_token_keep_layers",
            "existing_token": "layerwise_retained_token_keep_layers",
            "capsule_token": "layerwise_retained_token_keep_layers",
            "name_arg": "layerwise_name_arg_keep_layers",
        }
        if mode not in mode_to_field:
            raise ValueError(
                f"Unsupported layerwise_keep_mode={keep_mode!r}; expected one of {sorted(mode_to_field)}"
            )
        target = mode_to_field[mode]
        existing = config_dict.get(target)
        if existing is not None and existing != keep_layers:
            raise ValueError(
                f"Both layerwise_keep_layers and {target} are set with different values. Use only one spelling."
            )
        config_dict[target] = keep_layers

    groups = config_dict.get("head_keep_groups")
    keep_heads = config_dict.get("layerwise_head_keep_heads")
    if groups is not None and keep_heads is None and len(groups) > 0:
        group_size = int(config_dict.get("head_keep_group_size") or 4)
        heads = []
        for group in groups:
            start = int(group) * group_size
            heads.extend(range(start, start + group_size))
        config_dict["layerwise_head_keep_heads"] = sorted(set(heads))

    config_dict.pop("head_keep_groups", None)
    config_dict.pop("head_keep_group_size", None)
    return config_dict


def _apply_capsule_config_to_model(model, model_args: ModelArgs) -> None:
    """Overlay capsule JSON on model.config (training-free eval vs checkpoint weights)."""
    if not model_args.enable_capsule or model_args.capsule_config is None:
        return
    base = _unwrap_model(model)
    capsule_config = model_args.capsule_config
    if hasattr(capsule_config, "model_dump"):
        config_dict = capsule_config.model_dump(mode="python")
    elif hasattr(capsule_config, "dict"):
        config_dict = capsule_config.dict()
    else:
        config_dict = dict(capsule_config)
    config_dict = _normalize_layerwise_keep_config(config_dict)

    def _flatten_dict(d: dict, parent_key: str = "capsule", sep: str = "_") -> dict:
        items: dict = {}
        for key, value in d.items():
            new_key = f"{parent_key}{sep}{key}" if parent_key else key
            if isinstance(value, dict):
                items.update(_flatten_dict(value, parent_key=new_key, sep=sep))
            else:
                items[new_key] = value
        return items

    flattened_config = _flatten_dict(config_dict, parent_key="capsule")
    flattened_config["enable_capsule"] = bool(model_args.enable_capsule)
    for key, value in flattened_config.items():
        setattr(base.config, key, value)
    logger.info("Applied %d capsule config overrides to model.config", len(flattened_config))


def _rebuild_mask_generator(model) -> None:
    base = _unwrap_model(model)
    inner = getattr(base, "model", None)
    if inner is not None and getattr(inner, "mask_generator", None) is not None:
        mask_owner = inner
    elif getattr(base, "mask_generator", None) is not None:
        mask_owner = base
    else:
        return
    config = getattr(base, "config", None)
    if config is None:
        return
    mask_owner.mask_generator = type(mask_owner.mask_generator)(config)
    logger.info(
        "Rebuilt attention mask_generator from updated capsule config "
        f"(enable_compression={getattr(mask_owner.mask_generator, 'enable_compression', None)})"
    )


def _load_step_epoch_from_trainer_state(checkpoint_dir: str) -> tuple[int | None, float | None]:
    path = os.path.join(checkpoint_dir, "trainer_state.json")
    if not os.path.isfile(path):
        return None, None
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
    return state.get("global_step"), state.get("epoch")


def main() -> None:
    argv = list(sys.argv)
    sys.argv, checkpoint, ood_eval_data = _strip_script_only_args(argv)

    parser = HfArgumentParser([ModelArgs, TrainingArgs])
    for attr in ("_parser", "parser"):
        if hasattr(parser, attr):
            arg_parser = getattr(parser, attr)
            if isinstance(arg_parser, argparse.ArgumentParser):

                def error_no_usage(message: str) -> None:
                    sys.stderr.write(f"{arg_parser.prog}: error: {message}\n")
                    sys.exit(2)

                arg_parser.error = error_no_usage
                break

    parsed = parser.parse_args_into_dataclasses(return_remaining_strings=True)
    model_args, training_args = parsed[0], parsed[1]
    # Last entry is always remaining argv strings; middle entries may include a non-dataclass namespace.
    remaining = list(parsed[-1]) if len(parsed) > 2 else []
    remaining = _strip_launcher_argv_tokens(remaining)
    if remaining:
        raise ValueError(
            "Unknown or unused CLI arguments (HfArgumentParser would reject these): "
            f"{remaining!r}. Check for typos; only ModelArgs and TrainingArgs fields are accepted."
        )

    if not os.path.isdir(checkpoint):
        logger.error("Checkpoint is not a directory: %s", checkpoint)
        sys.exit(2)
    if not os.path.isfile(ood_eval_data):
        logger.error("OOD eval data file not found: %s", ood_eval_data)
        sys.exit(2)

    random.seed(training_args.seed)
    np.random.seed(training_args.seed)
    torch.manual_seed(training_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Using device %s", device)

    is_peft_ckpt = os.path.isfile(os.path.join(checkpoint, "adapter_config.json"))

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

    # Load like train, but evaluation_mode=True: no DeepSpeed ZeRO sharding here — that path
    # leaves embed weights non–2-D for plain F.embedding inside evaluate().
    model, tokenizer = get_model_and_tokenizer(
        model_args,
        device=device,
        evaluation_mode=True,
        resume_from_checkpoint=checkpoint,
    )

    if model_args.enable_capsule and model_args.capsule_config is not None and enable_compression and token_config is not None:
        vocab_mode = getattr(token_config, "vocab_mode", "virtual")
        token_name = getattr(token_config, "name", "<c>")
        if vocab_mode == VocabMode.NEW.value and token_name is not None:
            tokens_to_add = [token_name] if isinstance(token_name, str) else list(token_name)
            if tokens_to_add:
                num_added = tokenizer.add_special_tokens({"additional_special_tokens": tokens_to_add})
                if num_added > 0:
                    tokenizer_vocab_size = len(tokenizer)
                    if hasattr(model, "model"):
                        model.model.config._tokenizer_vocab_size = tokenizer_vocab_size
                    model.config._tokenizer_vocab_size = tokenizer_vocab_size
                    if hasattr(model, "model") and hasattr(model.model, "_init_embed"):
                        model.model.capsule_initialized = False
                        model._reinitialize_embeddings()
        resize_model_vocab_for_tokenizer(model, tokenizer, vocab_mode=vocab_mode, logger=logger)

    if is_peft_ckpt:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, checkpoint)
        logger.info("Loaded LoRA adapter from %s", checkpoint)
    elif training_args.lora_tune:
        logger.warning(
            "--lora_tune is set but %s has no adapter_config.json; "
            "loading full weights from checkpoint if present.",
            checkpoint,
        )

    if hasattr(model, "eval"):
        model.eval()
    if hasattr(model, "requires_grad_"):
        model.requires_grad_(False)

    logger.info(
        "OOD prepare_eval_data: eval_min_length=%s eval_max_length=%s (TrainingArgs; not --min_length)",
        training_args.eval_min_length,
        training_args.eval_max_length,
    )
    existing_token_position_str = None
    if model_args.capsule_config is not None:
        etp = getattr(model_args.capsule_config, "existing_token_position", None)
        if etp is not None:
            existing_token_position_str = etp.value if hasattr(etp, "value") else str(etp)

    eval_dataset = Data.prepare_eval_data(
        ood_eval_data,
        tokenizer=tokenizer,
        max_length=training_args.eval_max_length,
        min_length=training_args.eval_min_length,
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
    logger.info("OOD eval dataset (%s): %s", ood_eval_data, eval_dataset)

    # OOD eval must not use DeepSpeed ZeRO (sharded embeddings → RuntimeError: weight must be 2-D).
    max_steps = training_args.max_steps if training_args.max_steps > 0 else -1
    training_args_hf = replace(
        training_args,
        deepspeed=None,
        max_steps=max_steps,
    )

    extra_callbacks = []
    if os.path.isfile(ood_eval_data):
        compute_eval_gen_metrics = os.environ.get("CAPSULE_EVAL_GEN_COMPUTE_METRICS", "").lower() in (
            "1",
            "true",
            "yes",
            "y",
        )
        gen_cb = EvalGenerationMetricsCallback(
            eval_data_path=ood_eval_data,
            output_dir=training_args_hf.output_dir,
            processing_class=tokenizer,
            max_eval_gen_samples=50,
            max_new_tokens=4096,
            compute_metrics=compute_eval_gen_metrics,
        )
        extra_callbacks.append(gen_cb)

    trainer = CapsuleTrainer(
        model=model,
        args=training_args_hf,
        train_dataset=None,
        eval_dataset=eval_dataset,
        data_collator=DefaultDataCollator(tokenizer),
        processing_class=tokenizer,
        callbacks=extra_callbacks if extra_callbacks else None,
    )

    if not is_peft_ckpt:
        load_fn = getattr(trainer, "_load_from_checkpoint", None)
        if callable(load_fn):
            try:
                load_fn(checkpoint)
                logger.info("Loaded non-PEFT weights via Trainer._load_from_checkpoint(%s)", checkpoint)
            except Exception as exc:
                logger.warning(
                    "Could not load checkpoint via _load_from_checkpoint (%s). "
                    "If weights are already correct (e.g. loaded from checkpoint dir as base), ignore.",
                    exc,
                )
        else:
            logger.warning("Trainer._load_from_checkpoint not available; ensure weights match the checkpoint.")

    ################ training-free eval: capsule_config_path may differ from the checkpoint's train config ################
    # (e.g. config_11_layerall_headgroup4_17b.json + config_11/checkpoint-1541).
    _apply_capsule_config_to_model(model, model_args)
    _rebuild_mask_generator(model)
     ################ training-free eval ################

    metrics = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix="eval")

    step, epoch = _load_step_epoch_from_trainer_state(checkpoint)
    log_like = {**metrics}
    if epoch is not None:
        log_like["epoch"] = epoch
    if step is not None:
        log_like["step"] = step

    print(json.dumps(log_like, indent=2))

    metrics_path = os.path.join(training_args_hf.output_dir, "ood_eval_metrics.json")
    os.makedirs(training_args_hf.output_dir, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(log_like, f, indent=2)
    logger.info("Wrote metrics to %s", metrics_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )
    main()
