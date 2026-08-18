from .utils import FileLogger, DefaultDataCollator, makedirs, split_file_dir_name_ext, clear_dir, get_max_length_in_nested_lists, pad_nested_lists, mask_nested_lists, normalize_text, wrap_text, load_json, save_json, load_pickle, save_pickle, add_eos, remove_eos, format_numel_str, resize_model_vocab_for_tokenizer
from configs.args import ModelArgs
from .data import Data
from .chat import apply_chat_template
from .modeling_utils import evaluate_perplexity, evaluate_generation, evaluate_nll, move_to_device, get_shifted_labels

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
)


def get_model_and_tokenizer(model_args, device="cpu", evaluation_mode=True, return_tokenizer_only=False, **kwargs):    
    import torch
    import transformers
    from dataclasses import asdict
    from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
    from transformers.utils import logging
    from transformers.integrations import is_deepspeed_zero3_enabled
    from packaging import version

    from configs.args import ModelArgs

    logger = logging.get_logger(__name__)

    model_args: ModelArgs

    model_args_dict = asdict(model_args)
    model_args_dict.update(**kwargs)
    
    model_name_or_path = model_args_dict["model_name_or_path"]
    cache_dir = model_args_dict["model_cache_dir"]
    access_token = model_args_dict["access_token"]
    resume_from_checkpoint = model_args_dict.get("resume_from_checkpoint")

    # When resuming, load tokenizer from checkpoint if it has one (preserves added tokens e.g. capsule).
    tokenizer_path = model_name_or_path
    if resume_from_checkpoint:
        import os
        tok_config = os.path.join(resume_from_checkpoint, "tokenizer_config.json")
        if os.path.isfile(tok_config):
            tokenizer_path = resume_from_checkpoint
            logger.info(f"Resuming: loading tokenizer from checkpoint {resume_from_checkpoint}")
        logger.info(f"Loading model from {model_name_or_path} (weights will be restored from checkpoint by Trainer).")
    else:
        logger.info(f"Loading model and tokenizer from {model_name_or_path}...")

    tokenizer_kwargs = {}
    if model_args_dict["no_use_fast"]:
        tokenizer_kwargs = {"use_fast": False}

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        cache_dir=cache_dir,
        padding_side=model_args_dict["padding_side"],
        token=access_token,
        trust_remote_code=True,
        **tokenizer_kwargs
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    if return_tokenizer_only:
        return tokenizer

    dtype = model_args_dict["dtype"]
    _dtype_map = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    dtype = _dtype_map.get(str(dtype).lower(), torch.float32)
        
    device_map = model_args_dict["device_map"]
    if device_map is None and not is_deepspeed_zero3_enabled():
        device_map = {"": device}
    
    rope_kwargs = {}
    rope_theta = model_args_dict["rope_theta"]
    if rope_theta is not None:
        rope_kwargs["rope_theta"] = rope_theta
    rope_method = model_args_dict["rope_method"]
    if rope_method is not None:
        rope_factor = model_args_dict["rope_factor"]
        rope_scaling = {
            "type": rope_method,
            "factor": rope_factor
        }
        # NOTE: do not destroy the default rope_scaling of the model
        rope_kwargs["rope_scaling"] = rope_scaling

    attn_kwargs = {}
    attn_impl = model_args_dict["attn_impl"]
    if attn_impl is not None:
        # Check if flash_attn is available when flash_attention_2 is requested
        if attn_impl == "flash_attention_2":
            from transformers.utils import is_flash_attn_2_available
            if not is_flash_attn_2_available() or (dtype != "fp16" and dtype != "bf16"):
                logger.warning("flash_attention_2 requested but flash_attn is not installed. Falling back to sparse attention.")
                attn_impl = "sdpa"
        
        if version.parse(transformers.__version__) <= version.parse("4.36"):
            if attn_impl == "flash_attention_2":
                attn_kwargs["use_flash_attention_2"] = True
        else:
            attn_kwargs["attn_implementation"] = attn_impl

    # from_pretrained_kwargs = {}
    # if attn_impl == "flash_attention_2" and version.parse(transformers.__version__) <= version.parse("4.36"):
    #     from_pretrained_kwargs["use_flash_attention_2"] = True

    capsule_kwargs = {}
    
    # Add all parameters from capsule_config if it exists
    if "capsule_config" in model_args_dict and model_args_dict["capsule_config"] is not None:
        from enum import Enum
        
        capsule_config = model_args_dict["capsule_config"]
        # Convert Pydantic model to dict (works for both v1 and v2)
        if hasattr(capsule_config, "model_dump"):
            # Pydantic v2: use mode='python' to get native Python types, or 'json' for JSON-serializable
            config_dict = capsule_config.model_dump(mode='python')
        elif hasattr(capsule_config, "dict"):
            # Pydantic v1: dict() already converts Enums to their values
            config_dict = capsule_config.dict()
        else:
            # If it's already a dict
            config_dict = capsule_config
        
        def normalize_layerwise_keep_config(config_dict):
            keep_layers = config_dict.pop("layerwise_keep_layers", None)
            keep_mode = config_dict.pop("layerwise_keep_mode", None)
            if keep_layers is not None or keep_mode is not None:
                if keep_layers is None:
                    raise ValueError(
                        "layerwise_keep_mode requires layerwise_keep_layers."
                    )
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
                        "Unsupported layerwise_keep_mode="
                        f"{keep_mode!r}; expected one of {sorted(mode_to_field)}"
                    )
                target = mode_to_field[mode]
                existing = config_dict.get(target)
                if existing is not None and existing != keep_layers:
                    raise ValueError(
                        f"Both layerwise_keep_layers and {target} are set with "
                        "different values. Use only one spelling."
                    )
                config_dict[target] = keep_layers

            groups = config_dict.get("head_keep_groups")
            keep_heads = config_dict.get("layerwise_head_keep_heads")
            if groups is not None and keep_heads is None:
                group_size = int(config_dict.get("head_keep_group_size") or 4)
                heads = []
                for group in groups:
                    start = int(group) * group_size
                    heads.extend(range(start, start + group_size))
                config_dict["layerwise_head_keep_heads"] = sorted(set(heads))

            # Keep bookkeeping fields out of the HF config; only the expanded
            # layerwise_* fields affect masking.
            config_dict.pop("head_keep_groups", None)
            config_dict.pop("head_keep_group_size", None)
            return config_dict

        config_dict = normalize_layerwise_keep_config(config_dict)

        # Flatten nested structures with prefixes and convert Enum to string
        def flatten_dict(d, parent_key="", sep="_"):
            items = []
            for k, v in d.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, dict):
                    items.extend(flatten_dict(v, new_key, sep=sep).items())
                elif isinstance(v, Enum):
                    # Convert Enum to its string value
                    items.append((new_key, v.value))
                else:
                    items.append((new_key, v))
            return dict(items)
        
        flattened_config = flatten_dict(config_dict, parent_key="capsule")
        flattened_config["enable_capsule"] = model_args_dict["enable_capsule"]
        capsule_kwargs.update(flattened_config)
        logger.debug(f"Capsule kwargs: {capsule_kwargs}")

    # use architecture attribute to distinguish different models
    probe_config = AutoConfig.from_pretrained(
        model_name_or_path, 
        cache_dir=cache_dir, 
        token=access_token, 
        trust_remote_code=True
    )
    architecture = probe_config.architectures[0]

    extra_kwargs = {}
    if model_args_dict["max_position_embeddings"] is not None:
        extra_kwargs["max_position_embeddings"] = model_args_dict["max_position_embeddings"]
    if architecture == "MistralForCausalLM" and model_args_dict["mistral_sliding_window"] is not None:
        extra_kwargs["sliding_window"] = model_args_dict["mistral_sliding_window"]
    if model_args_dict["load_in_4_bit"]:
        extra_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        device_map = None

    if model_args_dict["enable_capsule"]:
        from .qwen3 import Qwen3ForCausalLM, Qwen3Config
        ARCHITECTURE_TO_CLASS = {
            'Qwen3ForCausalLM': (Qwen3Config, Qwen3ForCausalLM),
        }

        config_class, model_class = ARCHITECTURE_TO_CLASS[architecture]

        config = config_class.from_pretrained(
            model_name_or_path, 
            cache_dir=cache_dir,
            token=access_token,
            # NOTE: keep the torch_dtype in config consistent with that in model
            torch_dtype=dtype,
            **capsule_kwargs,
            **rope_kwargs,
            **attn_kwargs,
            **extra_kwargs,
        )

        logger.debug(f"line 183 config: {config}")
        
        model = model_class.from_pretrained(
            model_name_or_path, 
            config=config,
            cache_dir=cache_dir, 
            torch_dtype=dtype,
            device_map=device_map, 
            token=access_token,
        )

        # if len(tokenizer) != model.config.vocab_size:
        #     model.resize_token_embeddings(len(tokenizer))

    else:
        if model_args_dict["enable_vllm"]:
            from .vllm_utils import HFStyleVllmModel
            if model_args_dict["dtype"] == "fp32":
                vllm_dtype = "float32"
            elif model_args_dict["dtype"] == "fp16":
                vllm_dtype = "float16"
            elif model_args_dict["dtype"] == "bf16":
                vllm_dtype = "bfloat16"

            vllm_kwargs = {}
            if model_args_dict["vllm_len"] is not None:
                vllm_kwargs["max_model_len"] = model_args_dict["vllm_len"]

            model = HFStyleVllmModel(
                model=model_name_or_path,
                dtype=vllm_dtype,
                gpu_memory_utilization=model_args_dict["vllm_mem"],
                tensor_parallel_size=model_args_dict["vllm_tp"],
                disable_custom_all_reduce=model_args_dict["vllm_disable_ar"],
                enforce_eager=False,
                trust_remote_code=True,
                **rope_kwargs,
                **vllm_kwargs,
            )

        else:
            from .qwen3 import Qwen3ForCausalLM, Qwen3Config
            ARCHITECTURE_TO_CLASS = {
                'Qwen3ForCausalLM': (Qwen3Config, Qwen3ForCausalLM),
            }

            config_class, model_class = ARCHITECTURE_TO_CLASS[architecture]

            config = config_class.from_pretrained(
                model_name_or_path, 
                cache_dir=cache_dir,
                token=access_token,
                # NOTE: keep the torch_dtype in config consistent with that in model
                torch_dtype=dtype,
                **capsule_kwargs,
                **rope_kwargs,
                **attn_kwargs,
                **extra_kwargs,
            )
    
            model = model_class.from_pretrained(
                model_name_or_path, 
                config=config,
                cache_dir=cache_dir, 
                torch_dtype=dtype,
                device_map=device_map, 
                token=access_token,
            )

    # load lora
    if model_args_dict["lora"] is not None:
        logger.info(f"loading lora from {model_args_dict['lora']}...")

        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, 
            model_args_dict["lora"],
            torch_dtype=dtype,
            device_map=device_map,
        )
        if model_args_dict["lora_unload"]:
            model = model.merge_and_unload()

    if model_args_dict["enable_tp"]:
        import tensor_parallel as tp
        logger.info("enabling tensor parallelism...")
        
        # model = tp.tensor_parallel(model, device_ids=list(range(8)), distributed=False, sharded=False)
        model = tp.tensor_parallel(model, sharded=True)

        if model.generation_config.eos_token_id == 128001:
            model.generation_config.eos_token_id = [128001, 128009]

    if isinstance(model, transformers.modeling_utils.PreTrainedModel):
        if evaluation_mode:
            logger.info("setting model to eval mode")
            # Only set to eval mode when actually evaluating
            model = model.eval()
            # NOTE: essential to disable all gradient in-place, so that when calling accelerator.prepare, the forward function will not be wrapped that may consume extra GPU memory
            model.requires_grad_(False)
        else:
            # For training, ensure model is in train mode
            logger.info("setting model to train mode")
            model = model.train()
        logger.info(model.config)

    # override the default generation config
    generation_config = model_args.get_generation_config()
    if len(generation_config):
        model.generation_config.update(**generation_config)
    logger.info(f"Specified generation config: {generation_config}")

    return model, tokenizer
