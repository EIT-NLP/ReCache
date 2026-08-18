import os
import sys
import argparse
import torch
import torch.distributed as dist
import logging
import random
import numpy as np
from dataclasses import replace
from transformers import HfArgumentParser
from transformers.integrations import is_deepspeed_zero3_enabled
from transformers.trainer_utils import get_last_checkpoint
from src import ( 
    Data,
    DefaultDataCollator,
    FileLogger,
    get_model_and_tokenizer,
    makedirs,
    format_numel_str,
    resize_model_vocab_for_tokenizer
)
from configs.base.insertion_rules import VocabMode
from configs.args import ModelArgs, TrainingArgs
from src.metrics import Metric
from src.trainer import CapsuleTrainer, EvalGenerationMetricsCallback


logger = logging.getLogger(__name__)


def _get_decoder_layers(model: torch.nn.Module):
    """HF CausalLM decoder blocks (`model.model.layers`), with or without PEFT wrap."""
    base = model
    if hasattr(base, "base_model") and base.base_model is not None:
        inner = getattr(base.base_model, "model", None)
        if inner is not None:
            base = inner
    backbone = getattr(base, "model", None)
    if backbone is None:
        return None
    return getattr(backbone, "layers", None)


def _freeze_decoder_layer_range(model: torch.nn.Module, layer_lo: int, layer_hi: int) -> bool:
    """
    Set requires_grad=False on all parameters in decoder layers [layer_lo, layer_hi] inclusive.
    Indices are clamped to valid range. Returns True if any layer was frozen.
    """
    layers = _get_decoder_layers(model)
    if layers is None or len(layers) == 0:
        logger.warning(
            "freeze_decoder_layers: could not find base model.model.layers; skipping layer freeze"
        )
        return False
    n = len(layers)
    lo = max(0, int(layer_lo))
    hi = min(int(layer_hi), n - 1)
    if lo > hi:
        logger.warning(
            "freeze_decoder_layers: empty range after clamp "
            f"(requested [{layer_lo}, {layer_hi}], n_layers={n})"
        )
        return False
    for i in range(lo, hi + 1):
        for p in layers[i].parameters():
            p.requires_grad_(False)
    logger.info(f"Frozen decoder layers [{lo}, {hi}] inclusive (n_layers={n})")
    return True


def _apply_decoder_layer_freeze(training_args, model: torch.nn.Module, after_lora: bool) -> None:
    """Full FT: freeze before LoRA. LoRA: freeze after get_peft_model (base + adapters in range)."""
    lo = getattr(training_args, "freeze_decoder_layers_lo", None)
    hi = getattr(training_args, "freeze_decoder_layers_hi", None)
    if lo is None and hi is None:
        return
    if lo is None or hi is None:
        logger.warning(
            "freeze_decoder_layers: set both --freeze_decoder_layers_lo and "
            "--freeze_decoder_layers_hi; ignoring partial range."
        )
        return
    if bool(training_args.lora_tune) != after_lora:
        return
    _freeze_decoder_layer_range(model, lo, hi)


# Suppress DEBUG messages from third-party libraries
logging.getLogger("filelock").setLevel(logging.WARNING)
logging.getLogger("fsspec").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("datasets").setLevel(logging.WARNING)
logging.getLogger("accelerate").setLevel(logging.WARNING)
logging.getLogger("deepspeed").setLevel(logging.WARNING)


def main():
    parser = HfArgumentParser([ModelArgs, TrainingArgs])
    # suppress usage output
    for attr in ['_parser', 'parser']:
        if hasattr(parser, attr):
            arg_parser = getattr(parser, attr)
            if isinstance(arg_parser, argparse.ArgumentParser):
                def error_no_usage(message):
                    sys.stderr.write(f'{arg_parser.prog}: error: {message}\n')
                    sys.exit(2)
                arg_parser.error = error_no_usage
                break
    
    model_args, training_args = parser.parse_args_into_dataclasses()
    if getattr(training_args, "debug_loss_correction", False):
        os.environ["CAPSULE_DEBUG_LOSS_CORRECTION"] = "1"
    random.seed(training_args.seed)
    np.random.seed(training_args.seed)
    torch.manual_seed(training_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_args.seed)
    # Reproducibility: use deterministic cuDNN algorithms (may reduce throughput)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

    # deepspeed support
    is_deepspeed_enabled = training_args.deepspeed is not None
    is_zero3 = is_deepspeed_zero3_enabled()
    has_dist_env = ("RANK" in os.environ or "LOCAL_RANK" in os.environ) and "MASTER_PORT" in os.environ
    if is_deepspeed_enabled and has_dist_env:
        local_rank = int(os.environ.get("LOCAL_RANK", training_args.local_rank))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        rank = int(os.environ.get("RANK", 0))

        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(device)
            dist_backend = "nccl"
        else:
            device = torch.device("cpu")
            dist_backend = "gloo"

        # initialize process group for deepspeed
        if not dist.is_initialized():
            # Set default MASTER_ADDR if not set
            if "MASTER_ADDR" not in os.environ:
                os.environ["MASTER_ADDR"] = "localhost"
            dist.init_process_group(backend=dist_backend)
        
        logger.info(f"Distributed training: rank={rank}, world_size={world_size}, local_rank={local_rank}")
    else:
        local_rank = -1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        logger.info(f"Single-GPU training: Using device {device}")
    
    # Resolve checkpoint for resuming: explicit path, or last checkpoint in output_dir
    checkpoint = None
    if getattr(training_args, "resume_from_checkpoint", None) not in (None, False, ""):
        checkpoint = training_args.resume_from_checkpoint
        if checkpoint is True:
            checkpoint = get_last_checkpoint(training_args.output_dir) if os.path.isdir(training_args.output_dir) else None
        logger.info(f"Resuming from checkpoint: {checkpoint}")
    elif os.path.isdir(training_args.output_dir):
        checkpoint = get_last_checkpoint(training_args.output_dir)
        if checkpoint:
            logger.info(f"Auto-detected last checkpoint, resuming from: {checkpoint}")

    # model initialization (when resuming, tokenizer is loaded from checkpoint if present so added tokens are preserved)
    model, tokenizer = get_model_and_tokenizer(
        model_args, device=device, evaluation_mode=False, resume_from_checkpoint=checkpoint
    )

    if not training_args.lora_tune:
        for p in model.parameters():
            p.requires_grad_(True)

    # Extract TokenConfig from capsule_config if available (for tokenizer management).
    # When position.enable_compression is False, no capsule tokens are used; skip token/insert/visibility logic.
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
            args_salience_window_frac = 0.005 if _aw is None else float(_aw)
            _an = getattr(arg_cfg, "salience_window_n", None)
            args_salience_window_n = None if _an is None else int(_an)
    # Position-only compression configs do not allocate a learned capsule token.
    uses_capsule_tokens = (
        model_args.capsule_config is not None
        and getattr(model_args.capsule_config, "capsule_token_source", "new_token") != "none"
    )
    if (
        model_args.enable_capsule
        and model_args.capsule_config is not None
        and enable_compression
        and uses_capsule_tokens
    ):
        token_config = model_args.capsule_config.token
        vocab_mode = getattr(token_config, 'vocab_mode', 'virtual')
        token_name = getattr(token_config, 'name', '<c>')
        org_tokenizer_vocab_size = len(tokenizer)
        logger.info(f"TokenConfig: vocab mode={vocab_mode}, init_from={token_config.init_from}, name={token_name}, org_tokenizer_vocab_size={org_tokenizer_vocab_size}")

        # Qwen3 vocab size mismatch resolution
        resize_model_vocab_for_tokenizer(model, tokenizer, vocab_mode=vocab_mode, logger=logger)
        
        if vocab_mode == VocabMode.NEW.value and token_name is not None:
            if isinstance(token_name, str):
                tokens_to_add = [token_name]
            elif isinstance(token_name, list):
                tokens_to_add = token_name
            else:
                tokens_to_add = []          
            if tokens_to_add:
                num_added = tokenizer.add_special_tokens(
                    {"additional_special_tokens": tokens_to_add}
                )
                if num_added > 0:
                    logger.info(
                        f"Added {num_added} new special token(s) to tokenizer: {tokens_to_add}"
                    )
                    # Store tokenizer vocab_size in config for _init_capsule_embed to use
                    tokenizer_vocab_size = len(tokenizer)
                    if hasattr(model, 'model'):
                        model.model.config._tokenizer_vocab_size = tokenizer_vocab_size
                    model.config._tokenizer_vocab_size = tokenizer_vocab_size
                    logger.info(f"Set config._tokenizer_vocab_size to {tokenizer_vocab_size}")
                    
                    # Re-initialize embeddings to resize and update capsule_token_ids
                    if hasattr(model, 'model') and hasattr(model.model, '_init_embed'):
                        # Reset capsule_initialized flag so _init_embed will run again
                        model.model.capsule_initialized = False
                        model._reinitialize_embeddings()
                        logger.info(f"Re-initialized embeddings with new vocab size: {model.config.vocab_size}")
                logger.debug(f"line 158 model.config.vocab_size: {model.config.vocab_size}, tokenizer vocab_size: {len(tokenizer)}")
        elif vocab_mode in [VocabMode.VIRTUAL.value, VocabMode.REUSE.value, VocabMode.NONE.value]:
            if vocab_mode in (VocabMode.REUSE.value, VocabMode.NONE.value):
                pass
                # if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
                #     model.model.embed_tokens.weight.requires_grad_(False)
                #     logger.info(f"Frozen embed_tokens (vocab_mode={vocab_mode})")
                # if hasattr(model, 'lm_head'):
                #     model.lm_head.weight.requires_grad_(False)
                #     logger.info(f"Frozen lm_head (vocab_mode={vocab_mode})")
        # vocab_mode == "virtual" requires no action here (default behavior)
        # Sanity check: verify embedding initialization
        if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens') and hasattr(model.model, 'capsule_embed_tokens') and model.model.capsule_embed_tokens != None:
            with torch.no_grad():
                e_tok = model.model.embed_tokens.weight
                e_caps = model.model.capsule_embed_tokens.weight
                
                logger.debug(f"[SANITY CHECK] Embedding sanity check:")
                logger.debug(f"[SANITY CHECK] token emb std: {e_tok.std().item():.6f}")
                logger.debug(f"[SANITY CHECK] capsule emb std: {e_caps.std().item():.6f}")
                logger.debug(f"[SANITY CHECK] ratio (beacon/token): {e_caps.std().item() / e_tok.std().item():.6f}")

    # train_config_test.sh sets APPLY_DECODER_LAYER_FREEZE=1 only for Qwen3-8B.
    _apply_decoder_freeze_env = os.environ.get("APPLY_DECODER_LAYER_FREEZE", "").strip() in (
        "1",
        "true",
        "True",
        "yes",
    )
    if _apply_decoder_freeze_env and not training_args.lora_tune:
        logger.info("Applying decoder layer freeze")
        _apply_decoder_layer_freeze(training_args, model, after_lora=False)

    if training_args.lora_tune:
        logger.info("Applying LoRA tuning")
        from peft import (
            LoraConfig,
            TaskType,
            get_peft_model,
        )
        _modules_to_save = training_args.lora_extra_params or None
        config = LoraConfig(
            r=training_args.lora_rank,
            lora_alpha=training_args.lora_alpha,
            target_modules=training_args.lora_targets,
            modules_to_save=_modules_to_save,
            lora_dropout=training_args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
        )
        model = get_peft_model(model, config)
        for param in filter(lambda p: p.requires_grad, model.parameters()):
            param.data = param.data.to(torch.float32)
        # if _apply_decoder_freeze_env:
        #     _apply_decoder_layer_freeze(training_args, model, after_lora=True)

    if is_deepspeed_zero3_enabled():
        logger.info("DeepSpeed Zero3 enabled - parameter counts will be logged after Trainer initialization")
    else:
        total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Trainable: {format_numel_str(total_trainable)} / Total: {format_numel_str(total_params)} ({100.0 * total_trainable / total_params:.2f}%)")

    existing_token_position_str = None
    if model_args.capsule_config is not None:
        etp = getattr(model_args.capsule_config, "existing_token_position", None)
        if etp is not None:
            existing_token_position_str = etp.value if hasattr(etp, "value") else str(etp)

    with training_args.main_process_first():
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

    eval_dataset = None
    eval_size_arg = getattr(training_args, "eval_split_size", None)
    eval_ratio_arg = getattr(training_args, "eval_split_ratio", None)
    if train_dataset is not None and model_args.eval_data is None and (eval_size_arg is not None or (eval_ratio_arg is not None and eval_ratio_arg > 0)):
        # Split eval from train_dataset: prefer fixed size (eval_split_size), else ratio (eval_split_ratio)
        if eval_size_arg is not None and eval_size_arg > 0:
            test_size = min(eval_size_arg, len(train_dataset) - 1)  # ensure train non-empty
            split = train_dataset.train_test_split(test_size=test_size, seed=training_args.seed)
            logger.info(f"Split eval from train: eval_split_size={test_size}, train_size={len(split['train'])}, eval_size={len(split['test'])}")
        else:
            split = train_dataset.train_test_split(test_size=eval_ratio_arg, seed=training_args.seed)
            logger.info(f"Split eval from train: eval_split_ratio={eval_ratio_arg}, train_size={len(split['train'])}, eval_size={len(split['test'])}")
        train_dataset = split["train"]
        eval_dataset = split["test"]
    else:
        with training_args.main_process_first():
            if is_deepspeed_zero3_enabled() and training_args.eval_method != "perplexity":
                logger.warning(f"In deepspeed zero3, evaluation with generation is may lead to hang because of the unequal number of forward passes across different devices.")
            eval_dataset = Data.prepare_eval_data(
                model_args.eval_data, 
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
    # record tokenizer vocab_size in config after ShareGPTDataCollator may have added tokens
    # TODO: wrong
    if token_config and token_config.vocab_mode == "new" and hasattr(model, 'model'):
        model.model.config._tokenizer_vocab_size = len(tokenizer)
    
    logger.info(f"Train dataset: {train_dataset}")
    logger.info(f"Eval dataset: {eval_dataset}")
    if is_deepspeed_zero3_enabled() and dist.is_initialized() and dist.get_world_size() == 2:
        logger.warning(
            "ZeRO-3 with 2 GPUs can cause NCCL reduce_scatter timeout. Use ZeRO-2 (e.g. stage2-offload.json) or eval_strategy='no' if you see timeouts."
        )

    if training_args.max_steps <= 0:
        training_args = replace(training_args, max_steps=-1)
    # Attach generation-based metrics callback when a dedicated eval file is available.
    # (Not available when eval is split from train_data, since no raw JSON path exists.)
    extra_callbacks = []

    def _pick_existing_json_path(path_or_paths):
        """Return the first existing file path from str/path-like or a list/tuple of them."""
        if path_or_paths is None:
            return None
        candidates = (
            list(path_or_paths)
            if isinstance(path_or_paths, (list, tuple))
            else [path_or_paths]
        )
        for p in candidates:
            if isinstance(p, (str, bytes, os.PathLike)) and os.path.isfile(p):
                return p
        return None

    _eval_data_for_gen = None
    eval_data_path = _pick_existing_json_path(model_args.eval_data)
    train_data_path = _pick_existing_json_path(model_args.train_data)

    if eval_data_path is not None:
        _eval_data_for_gen = eval_data_path
    elif model_args.eval_data is None and train_data_path is not None:
        _eval_data_for_gen = train_data_path
        logger.warning(
            "EvalGenerationMetricsCallback fallback enabled with train_data=%s because eval is split from train "
            "(--eval_split_size/--eval_split_ratio). Generation metrics may not match the exact held-out split.",
            _eval_data_for_gen,
        )

    if _eval_data_for_gen is not None:
        compute_eval_gen_metrics = os.environ.get("CAPSULE_EVAL_GEN_COMPUTE_METRICS", "").lower() in (
            "1",
            "true",
            "yes",
            "y",
        )
        logger.info(f"compute_eval_gen_metrics: {compute_eval_gen_metrics}")
        gen_cb = EvalGenerationMetricsCallback(
            eval_data_path=_eval_data_for_gen,
            output_dir=training_args.output_dir,
            processing_class=tokenizer,
            max_eval_gen_samples=50,
            max_new_tokens=4096,
            compute_metrics=compute_eval_gen_metrics,
        )
        extra_callbacks.append(gen_cb)
        logger.info(
            f"EvalGenerationMetricsCallback enabled: eval_data={_eval_data_for_gen}, "
            f"max_samples=50, results → {training_args.output_dir}/eval_gen_results/"
        )
    else:
        logger.warning(
            "EvalGenerationMetricsCallback disabled: neither eval_data nor train_data points to a readable file."
        )

    trainer = CapsuleTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DefaultDataCollator(tokenizer),
        processing_class=tokenizer,
        callbacks=extra_callbacks if extra_callbacks else None,
    )
    if train_dataset is not None:
        trainer.train(resume_from_checkpoint=checkpoint)
    elif eval_dataset is not None:
        trainer.evaluate()
    
    # save model
    output_dir = training_args.output_dir
    if training_args.lora_tune:
        # PEFT models: Trainer.save_model correctly saves only adapter weights + tokenizer.
        trainer.save_model(output_dir)
        logger.info(f"✓ LoRA adapter saved to {output_dir}")
    elif is_deepspeed_enabled and is_zero3:
        if hasattr(trainer.model, 'save_checkpoint'):
            trainer.model.save_checkpoint(output_dir)
            logger.info(f"✓ DeepSpeed checkpoint saved to {output_dir}")
        else:
            logger.warning("DeepSpeed model does not have save_checkpoint method. Checkpoint should already be saved by DeepSpeed.")
    else:
        # Trainer.save_model handles DeepSpeed ZeRO-2 and non-DeepSpeed (unwraps and saves correctly).
        trainer.save_model(output_dir)
        logger.info(f"✓ Model saved to {output_dir}")

if __name__ == "__main__":
    main()
