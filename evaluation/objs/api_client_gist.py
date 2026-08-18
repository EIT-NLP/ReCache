#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API client for calling local model API and local model client for loading trained checkpoints.
"""

import sys
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import torch
from openai import OpenAI
from transformers import AutoTokenizer, AutoConfig
from loguru import logger
from transformers import StoppingCriteria, StoppingCriteriaList

from utils.data_conversion.sharegpt import find_tool_boundaries, apply_chat_template_sharegpt, REASONING_PART, _format_assistant_message

# Add directories to path for importing model classes (must be before imports)
gisting_dir = Path(__file__).parent.parent.parent / "gisting"
if str(gisting_dir) not in sys.path:
    sys.path.insert(0, str(gisting_dir))

capsule_dir = Path(__file__).parent.parent.parent / "capsule"
if str(capsule_dir) not in sys.path:
    sys.path.insert(0, str(capsule_dir))

import argparse
from transformers import HfArgumentParser
from capsule.src import get_model_and_tokenizer
from capsule.configs.args import ModelArgs, TrainingArgs

# Conditionally import model classes (will be imported when needed)
_GistQwen3ForCausalLM = None
_Qwen3ForCausalLM = None
_make_gist_mask = None
_get_gist_index = None

def _import_gisting():
    """Lazy import gisting modules."""
    global _GistQwen3ForCausalLM, _make_gist_mask, _get_gist_index
    if _GistQwen3ForCausalLM is None:
        from gisting.src.gist_qwen3 import GistQwen3ForCausalLM
        from gisting.src.data.gist import make_gist_mask, get_gist_index
        _GistQwen3ForCausalLM = GistQwen3ForCausalLM
        _make_gist_mask = make_gist_mask
        _get_gist_index = get_gist_index
    return _GistQwen3ForCausalLM, _make_gist_mask, _get_gist_index

def _import_capsule():
    """Lazy import capsule modules."""
    global _Qwen3ForCausalLM
    if _Qwen3ForCausalLM is None:
        from capsule.src.qwen3 import Qwen3ForCausalLM
        _Qwen3ForCausalLM = Qwen3ForCausalLM
    return _Qwen3ForCausalLM

def check_overfitting(model, tokenizer, prompt, golden_answer):
    full_text = prompt + golden_answer
    logger.debug(f"line 62 full_text: {full_text}")
    inputs = tokenizer(full_text, return_tensors="pt").to(model.device)
    input_ids = inputs.input_ids
    logger.debug(f"line 65 input_ids: {input_ids}")
    # Run forward
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits # [1, seq_len, vocab_size]
    
    # Shift so that we predict the NEXT token
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = input_ids[..., 1:].contiguous()
    
    # Get the predicted tokens
    preds = torch.argmax(shift_logits, dim=-1)
    
    # Only look at the "Answer" part
    prompt_len = tokenizer(prompt, return_tensors="pt").input_ids.shape[1]
    answer_preds = preds[0, prompt_len-1:]
    
    logger.debug(f"Golden: {repr(golden_answer)}")
    logger.debug(f"Pred:   {repr(tokenizer.decode(answer_preds))}")

class ModelAPIClient:
    """Client for calling local model API."""
    
    def __init__(self,
            base_url: str = "", 
            api_key: str = "", 
            model_name: str = "",
            model_type: str = "chat",
            model_config: Optional[dict] = None
            ):
        """Initialize API client."""
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model_name = model_name
        self.model_type = model_type
        self.model_config = model_config
        self._tokenizer = None
    
    def _get_tokenizer(self):
        """Lazy load tokenizer for token counting."""
        if self._tokenizer is None and self.model_name:
            try:
                from transformers import AutoTokenizer
                # Try to load tokenizer from model_name (could be path or HF model ID)
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
                logger.info(f"[API] Loaded tokenizer from {self.model_name} for token counting")
            except Exception as e:
                try: 
                    self._tokenizer = AutoTokenizer.from_pretrained("/data/models/Qwen3-1.7B", trust_remote_code=True)
                    logger.info(f"[API] Loaded tokenizer from /data/models/Qwen3-1.7B for token counting")
                except Exception as e:
                    logger.warning(f"[API] Could not load tokenizer: {e}, will use character-based estimation")
        return self._tokenizer
    
    def chat(self, messages: List[Dict[str, str]], 
             tools: Optional[List[Dict[str, Any]]] = None,
             return_metrics: bool = False,
             enable_ttft=True,
             **kwargs) -> Union[str, Dict[str, Any]]:
        """
        Call model API for chat completion.
        
        Args:
            messages: List of messages in OpenAI format
            tools: Optional list of tool definitions
            return_metrics: If True, return dict with 'content' and 'performance_metrics'
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
        
        Returns:
            Content string from the model response, or dict with 'content' and 'performance_metrics' if return_metrics=True
        """
        extra_body = {}
        if self.model_config and self.model_config.get("enable_thinking", False)==False:
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        
        model_config = self.model_config or {}
        # logger.debug(f"extra_body: {extra_body}")
        
        try:
            ttft = -1.0
            input_tokens = -1
            output_tokens = -1
            client_wall_time = -1.0
            
            if enable_ttft:
                logger.info(f"[API] using streaming mode for TTFT")
                start_time = time.time()
                content_chunks = []

                stream = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_completion_tokens=model_config.get("max_tokens", 4096),
                    temperature=model_config.get("temperature", 0.0),
                    top_p=model_config.get("top_p", 1),
                    stream=True,
                    extra_body=extra_body if extra_body else None
                )

                for event in stream:
                    delta = event.choices[0].delta
                    if delta.content:
                        if ttft < 0:
                            ttft = time.time() - start_time
                        content_chunks.append(delta.content)
                    
                    # Check for usage info in stream events
                    if hasattr(event, 'usage') and event.usage:
                        if input_tokens < 0:
                            input_tokens = getattr(event.usage, 'prompt_tokens', None)
                        completion_tokens = getattr(event.usage, 'completion_tokens', None)
                        if completion_tokens is not None:
                            # For streaming, accumulate output tokens if provided incrementally
                            # Most APIs send total at the end, but we handle both cases
                            if output_tokens >= 0:
                                # If we already have a value, take the maximum (in case of incremental updates)
                                output_tokens = max(output_tokens, completion_tokens)
                            else:
                                # First time we see completion_tokens
                                output_tokens = completion_tokens
                        
                content = "".join(content_chunks)
                end_time = time.time()
                client_wall_time = end_time - start_time
                
                # If usage info wasn't provided, estimate tokens using tokenizer
                if input_tokens < 0 or output_tokens < 0:
                    logger.info(f"[API] Estimating tokens using tokenizer")
                    tokenizer = self._get_tokenizer()
                    if tokenizer:
                        # Estimate input tokens from messages
                        if input_tokens < 0:
                            try:
                                if self.model_type == "capsule":
                                    _etp = None
                                    if getattr(self, "model", None) is not None:
                                        _etp = getattr(
                                            self.model.config,
                                            "capsule_existing_token_position",
                                            None,
                                        )
                                    prompt, _, _, _, _, _ = apply_chat_template_sharegpt(
                                        tokenizer=tokenizer,
                                        conversations=messages,
                                        existing_token_position=_etp,
                                    )
                                else:
                                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                                input_ids = tokenizer.encode(prompt, add_special_tokens=False)
                                input_tokens = len(input_ids)
                            except Exception as e:
                                logger.warning(f"[API] Failed to estimate input tokens: {e}")
                                input_tokens = max(1, sum(len(msg.get("content", "")) for msg in messages) // 4)
                        
                        # Estimate output tokens from content
                        if output_tokens < 0 and content:
                            try:
                                output_ids = tokenizer.encode(content, add_special_tokens=False)
                                output_tokens = len(output_ids)
                            except Exception as e:
                                logger.warning(f"[API] Failed to estimate output tokens: {e}")
                                output_tokens = max(1, len(content) // 4)
                    else:
                        logger.warning(f"[API] Fallback to character-based estimation")
                        if input_tokens < 0:
                            input_tokens = max(1, sum(len(msg.get("content", "")) for msg in messages) // 4)
                        if output_tokens < 0 and content:
                            output_tokens = max(1, len(content) // 4)
            
            else:
                logger.info(f"[API] using non-streaming mode")
                start_time = time.time()
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_completion_tokens=model_config.get("max_tokens", 10000),
                    temperature=model_config.get("temperature", 0.0),   # greedy decode
                    top_p=model_config.get("top_p", 1),
                    extra_body= extra_body if extra_body else None
                )
                end_time = time.time()
                message = response.choices[0].message
                content = message.content or ""
                client_wall_time = end_time - start_time
                
                # Extract token usage from response if available
                if hasattr(response, 'usage') and response.usage:
                    input_tokens = getattr(response.usage, 'prompt_tokens', -1)
                    output_tokens = getattr(response.usage, 'completion_tokens', -1)
            
            logger.info(f"API returned content: {content}")
            
            if return_metrics:
                # For API calls, we can only measure wall time
                # TTFT and FLOPS are not available from API
                performance_metrics = {
                    "client_wall_time": client_wall_time,
                    "ttft": ttft,
                    "flops": -1.0,  # Not available from API
                    "cuda_wall_time": -1.0,  # Not available from API
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens
                }
                return {
                    "content": content,
                    "performance_metrics": performance_metrics
                }
            
            return content
            
        except Exception as e:
            logger.error(f"API call failed: {e}")
            raise


class LocalModelClient:
    """Client for local model inference using trained checkpoints.
    
    Based on load_checkpoint_example.py - supports both regular checkpoints
    and DeepSpeed ZeRO Stage 3 checkpoints. The model is not necessarily a LoRA adapter.
    """
    
    def __init__(self,
                 checkpoint_path: str,
                 device: str = "cuda",
                 dtype: str = "bfloat16",
                 num_gist_tokens: int = 3,
                 enable_gisting: bool = True,
                 capsule_config_path: Optional[str] = None,
                 **kwargs):
        """
        Initialize local model client.
        
        Args:
            checkpoint_path: Path to checkpoint directory
            device: Device to use (cuda or cpu)
            dtype: Data type (float32, float16, bfloat16)
            num_gist_tokens: Number of gist tokens to add after tools (only for gisting models)
            enable_gisting: Whether to enable gisting strategy (only for gisting models)
            capsule_config_path: Optional path to capsule/beacon config JSON file (for capsule models)
            **kwargs: Additional arguments (ignored for compatibility)
        """
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.device = device
        self.num_gist_tokens = num_gist_tokens
        self.enable_gisting = enable_gisting
        self.capsule_config_path = capsule_config_path
        
        # Convert dtype string to torch dtype
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        self.dtype = dtype_map.get(dtype, torch.bfloat16)
        
        # Detect model type (gisting vs capsule)
        self.model_type = None  # Will be set in _load_model
        
        # Load model
        self.tokenizer = None
        self._load_model()
        
        # Get gist token ID only for gisting models
        if self.model_type == "gisting":
            self._get_gist_token_id()
        else:
            self.gist_token_id = None
    
    def _detect_model_type(self):
        """Detect model type from config (gisting vs capsule)."""
        try:
            config = AutoConfig.from_pretrained(self.checkpoint_path, trust_remote_code=True)

            logger.debug(f"config.vocab_size: {config.vocab_size}")
            logger.debug(f"config.pad_token_id: {config.pad_token_id}")
            # Check for capsule indicators
            if hasattr(config, 'enable_capsule') and config.enable_capsule:
                logger.info("Detected capsule model (enable_capsule=True)")
                return "capsule"
            # Check architecture
            if hasattr(config, 'architectures') and config.architectures:
                arch = config.architectures[0]
                if arch == "Qwen3ForCausalLM":
                    # Could be either, check for capsule-specific attributes
                    if hasattr(config, 'capsule_interval_size') or hasattr(config, 'capsule_window_size'):
                        logger.info("Detected capsule model (Qwen3ForCausalLM with capsule config)")
                        return "capsule"
            # Default to gisting for backward compatibility
            logger.info("Detected gisting model (default)")
            return "capsule"
        except Exception as e:
            logger.warning(f"Could not detect model type from config: {e}, defaulting to gisting")
            return "gisting"
    
    def _load_model(self):
        """Load model from checkpoint."""
        logger.info(f"Loading model from {self.checkpoint_path}...")
        
        # Detect model type first
        self.model_type = self._detect_model_type()
        
        # Check GPU availability for multi-GPU support
        num_gpus = 0
        if self.device == "cuda" and torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            logger.info(f"CUDA available with {num_gpus} GPU(s)")
            for i in range(num_gpus):
                logger.info(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        
        # Determine device_map strategy
        # Use "auto" for CUDA to allow automatic multi-GPU distribution when available
        if self.device == "cuda" and torch.cuda.is_available():
            device_map = "auto"  # Auto-distribute across available GPUs
            if num_gpus > 1:
                logger.info(f"Using device_map='auto' to distribute model across {num_gpus} GPUs")
            else:
                logger.info(f"Using device_map='auto' for single GPU")
        else:
            device_map = "cpu"
            logger.info("Using CPU")
        
        # Check if this is a ZeRO checkpoint or regular HuggingFace checkpoint
        zero_to_fp32_script = os.path.join(self.checkpoint_path, "zero_to_fp32.py")
        model_safetensors_path = os.path.join(self.checkpoint_path, "model.safetensors")
        config_path = os.path.join(self.checkpoint_path, "config.json")
        
        # DeepSpeed ZeRO checkpoint (has zero_to_fp32.py)
        if os.path.exists(zero_to_fp32_script):
            # DeepSpeed ZeRO Stage 3 checkpoint - load directly
            logger.info("Detected DeepSpeed ZeRO checkpoint, loading directly...")
            self._load_zero_checkpoint(device_map=device_map)
        # regular HuggingFace checkpoint
        elif os.path.exists(model_safetensors_path) and os.path.exists(config_path):
            # Regular HuggingFace checkpoint (pytorch_model.bin or model.safetensors)
            model_file = "model.safetensors"
            logger.info(f"Detected regular HuggingFace checkpoint ({model_file}), loading...")
            if self.model_type == "capsule":
                from capsule.src.qwen3 import Qwen3Config
                Qwen3ForCausalLM = _import_capsule()
                parser = HfArgumentParser([ModelArgs, TrainingArgs])
                model_args, _ = parser.parse_args_into_dataclasses()
                self.model, self.tokenizer = get_model_and_tokenizer(model_args, device="cpu", evaluation_mode=True)
                logger.debug(f"Capsule model loaded successfully!")
            else:
                GistQwen3ForCausalLM, _, _ = _import_gisting()
                self.model = GistQwen3ForCausalLM.from_pretrained(
                    self.checkpoint_path,
                    trust_remote_code=True,
                    torch_dtype=self.dtype,
                    device_map=device_map,
                )
                # Load tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.checkpoint_path, 
                    trust_remote_code=True
                )
        else:
            raise FileNotFoundError(
                f"Neither pytorch_model.bin nor zero_to_fp32.py found in {self.checkpoint_path}.\n"
                f"Please ensure the checkpoint directory contains a valid model file."
            )
        
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model.eval()
        logger.info("✓ Model loaded successfully!")
        
        # Log device placement if using auto device_map
        if device_map == "auto" and self.device == "cuda" and torch.cuda.is_available():
            try:
                device_map_dict = self.model.hf_device_map
                logger.info(f"Model device map: {device_map_dict}")
            except AttributeError:
                logger.debug("Could not retrieve device map from model")
    
    def _prepare_capsule_config_and_classes(self):
        """Prepare capsule config kwargs and model classes (shared logic from capsule/src/__init__.py)"""
        import json
        from enum import Enum
        from transformers import AutoConfig
        from capsule.src.qwen3 import Qwen3Config
        
        Qwen3ForCausalLM = _import_capsule()
        
        # Load capsule config from JSON if provided
        capsule_kwargs = {}
        logger.debug(f"capsule_config_path: {self.capsule_config_path}")
        if self.capsule_config_path:
            config_path = os.path.abspath(self.capsule_config_path)
            if not os.path.exists(config_path):
                logger.warning(f"Capsule config file not found: {config_path}, loading without config")
            else:
                logger.debug(f"Loading capsule config from {config_path}")
                with open(config_path, 'r', encoding='utf-8') as f:
                    config_dict = json.load(f)
                # Flatten nested structures with prefixes (same logic as capsule/src/__init__.py)
                def flatten_dict(d, parent_key="", sep="_"):
                    items = []
                    for k, v in d.items():
                        new_key = f"{parent_key}{sep}{k}" if parent_key else k
                        if isinstance(v, dict):
                            items.extend(flatten_dict(v, new_key, sep=sep).items())
                        elif isinstance(v, Enum):
                            items.append((new_key, v.value))
                        else:
                            items.append((new_key, v))
                    return dict(items)
                
                flattened_config = flatten_dict(config_dict, parent_key="capsule")
                flattened_config["enable_capsule"] = True
                capsule_kwargs.update(flattened_config)
                logger.debug(f"Capsule kwargs: {capsule_kwargs}")
        
        # Get architecture from checkpoint config
        probe_config = AutoConfig.from_pretrained(
            self.checkpoint_path,
            trust_remote_code=True
        )
        architecture = probe_config.architectures[0]
        
        # Use the same architecture mapping as capsule/src/__init__.py
        ARCHITECTURE_TO_CLASS = {
            'Qwen3ForCausalLM': (Qwen3Config, Qwen3ForCausalLM),
        }
        
        if architecture not in ARCHITECTURE_TO_CLASS:
            raise ValueError(f"Unsupported architecture for capsule model: {architecture}")
        
        config_class, model_class = ARCHITECTURE_TO_CLASS[architecture]
        
        return config_class, model_class, capsule_kwargs
    
    def _load_capsule_model(self, device_map="auto"):
        """Load capsule model using the same logic as capsule/src/__init__.py"""
        config_class, model_class, capsule_kwargs = self._prepare_capsule_config_and_classes()
        # Load config with capsule kwargs (same as capsule/src/__init__.py)
        config = config_class.from_pretrained(
            self.checkpoint_path,
            torch_dtype=self.dtype,
            **capsule_kwargs,
            trust_remote_code=True,
        )

        logger.debug(f"config: {config}")
        
        # Load model with config (same as capsule/src/__init__.py)
        self.model = model_class.from_pretrained(
            self.checkpoint_path,
            config=config,
            torch_dtype=self.dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
    
    def _get_gist_token_id(self):
        """Get gist token ID from tokenizer or config."""
        # Try to get from tokenizer's additional special tokens
        if hasattr(self.tokenizer, 'additional_special_tokens_ids') and self.tokenizer.additional_special_tokens_ids:
            self.gist_token_id = self.tokenizer.additional_special_tokens_ids[-1]
            logger.info(f"[GISTING] Found gist token ID from tokenizer: {self.gist_token_id}")
        # Try to get from config
        elif hasattr(self.model.config, 'gist_token'):
            self.gist_token_id = self.model.config.gist_token
            logger.info(f"[GISTING] Found gist token ID from config: {self.gist_token_id}")
        # Try to encode "<GIST>" token
        else:
            gist_token_str = "<GIST>"
            gist_ids = self.tokenizer.encode(gist_token_str, add_special_tokens=False)
            if gist_ids:
                self.gist_token_id = gist_ids[0]
                logger.info(f"[GISTING] Found gist token ID by encoding '<GIST>': {self.gist_token_id}")
            else:
                # Fallback to default (from collator)
                self.gist_token_id = 50257
                logger.warning(f"[GISTING] Could not find gist token ID, using default: {self.gist_token_id}")
        
        # Verify token can be decoded
        try:
            decoded = self.tokenizer.decode([self.gist_token_id], skip_special_tokens=False)
            logger.info(f"[GISTING] Gist token ID {self.gist_token_id} decodes to: {repr(decoded)}")
        except Exception as e:
            logger.warning(f"[GISTING] Could not decode gist token ID {self.gist_token_id}: {e}")
    
    def _extract_tools_from_messages(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """Extract tools JSON string from messages (system message or tools parameter)."""
        # Check system message for tools
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content", "")
                # Look for <tools>...</tools> tags
                pattern = r"<tools>(.*?)</tools>"
                match = re.search(pattern, content, flags=re.DOTALL)
                if match:
                    tools_content = match.group(1).strip()
                    logger.debug(f"[GISTING] Extracted tools from system message: {len(tools_content)} chars")
                    return tools_content
        return None
    
    def _add_gist_tokens_to_prompt(self, prompt: str, tools: Optional[str] = None) -> str:
        """Add gist tokens after tools section in prompt."""
        if not self.enable_gisting or not tools:
            return prompt
        
        gist_str = " ".join(["<GIST>"] * self.num_gist_tokens)
        
        # Check if prompt already has <tools>...</tools> tags
        pattern = r"<tools>(.*?)</tools>"
        matches = list(re.finditer(pattern, prompt, flags=re.DOTALL))
        
        if matches:
            # Replace the last occurrence, adding gist tokens after </tools>
            last_match = matches[-1]
            replacement = f"<tools>{tools}</tools>{gist_str}"
            prompt = prompt[:last_match.start()] + replacement + prompt[last_match.end():]
            logger.debug(f"[GISTING] Added {self.num_gist_tokens} gist tokens after tools section")
        else:
            # Add tools section with gist tokens at the end
            tools_section = f"\n<tools>\n{tools}\n</tools>{gist_str}"
            prompt = prompt + tools_section
            logger.debug(f"[GISTING] Added tools section with {self.num_gist_tokens} gist tokens")
        
        return prompt


    
    def _load_zero_checkpoint(self, device_map="auto"):
        """Load DeepSpeed ZeRO checkpoint directly (method 2 from load_checkpoint_example.py)."""
        # Clear GPU memory before loading to ensure clean state
        if self.device == "cuda" and torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            logger.info(f"Clearing GPU memory on {num_gpus} GPU(s) before model loading...")
            for i in range(num_gpus):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            # Also clear default device cache
            torch.cuda.empty_cache()
        
        # Add checkpoint directory to path to import zero_to_fp32
        sys.path.insert(0, self.checkpoint_path)
        
        # Import the conversion function
        from zero_to_fp32 import load_state_dict_from_zero_checkpoint
        
        # Load config and create model based on model type
        if self.model_type == "capsule":
            # Use the same logic as capsule/src/__init__.py for capsule models
            config_class, model_class, capsule_kwargs = self._prepare_capsule_config_and_classes()

            logger.debug(f"capsule_kwargs: {capsule_kwargs}")
            
            # Load config with capsule kwargs
            config = config_class.from_pretrained(
                self.checkpoint_path,
                torch_dtype=self.dtype,
                **capsule_kwargs,
                trust_remote_code=True,
            )
            self.model = model_class(config)
        else:
            config = AutoConfig.from_pretrained(self.checkpoint_path, trust_remote_code=True)
            GistQwen3ForCausalLM, _, _ = _import_gisting()
            self.model = GistQwen3ForCausalLM(config)
        
        # Load state dict from ZeRO checkpoint
        # Note: load_state_dict_from_zero_checkpoint loads the state_dict into the model
        # and returns the modified model (already on CPU)
        logger.info("Loading state dict from ZeRO checkpoint (this may take a while)...")
        self.model = load_state_dict_from_zero_checkpoint(self.model, self.checkpoint_path)
        
        # Convert to target dtype first (device_map needs dtype conversion)
        logger.info(f"Converting model to {self.dtype}...")
        self.model = self.model.to(self.dtype)
        
        # Clear CPU cache and GPU cache again before dispatching
        import gc
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
        
        # Move to device(s) using device_map for multi-GPU support
        logger.info(f"Moving model to device(s) with device_map='{device_map}'...")
        if device_map == "cpu":
            self.model = self.model.cpu()
            self.device = "cpu"
        elif device_map == "auto":
            # Use accelerate library's dispatch_model for multi-GPU distribution
            try:
                from accelerate import dispatch_model
                from accelerate.utils import infer_auto_device_map
                
                # Get number of GPUs
                if self.device == "cuda" and torch.cuda.is_available():
                    num_gpus = torch.cuda.device_count()
                else:
                    num_gpus = 0
                
                # For multi-GPU, directly use manual splitting to ensure proper distribution
                # Automatic inference often fails to split when model can fit on one GPU
                if num_gpus > 1:
                    logger.info(f"Using manual layer-wise splitting for {num_gpus} GPUs (skipping automatic inference)")
                    inferred_device_map = None  # Will be set below
                else:
                    # For single GPU, try automatic inference
                    max_memory = None
                    inferred_device_map = infer_auto_device_map(
                        self.model,
                        max_memory=max_memory,
                        no_split_module_classes=getattr(self.model, '_no_split_modules', None),
                        dtype=self.dtype,
                    )
                    logger.info(f"Inferred device map: {inferred_device_map}")
                
                # Perform manual splitting for multi-GPU or if automatic failed
                if num_gpus > 1 and (inferred_device_map is None or not isinstance(inferred_device_map, dict) or len(set(inferred_device_map.values())) == 1):
                    if inferred_device_map is None:
                        logger.info("Performing manual layer-wise splitting across GPUs...")
                    else:
                        logger.warning(f"⚠ Automatic device map failed to split (result: {inferred_device_map}), using manual splitting")
                    
                    # Try manual splitting
                    try:
                        # Detect layer structure (try different common patterns)
                        layers_attr = None
                        layers_prefix = None
                        
                        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
                            layers_attr = self.model.model.layers
                            layers_prefix = 'model.layers'
                        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
                            layers_attr = self.model.transformer.h
                            layers_prefix = 'transformer.h'
                        elif hasattr(self.model, 'layers'):
                            layers_attr = self.model.layers
                            layers_prefix = 'layers'
                        
                        if layers_attr is not None:
                            num_layers = len(layers_attr)
                            logger.info(f"Found {num_layers} transformer layers at '{layers_prefix}', splitting across {num_gpus} GPUs")
                            
                            # Create manual device map
                            manual_device_map = {}
                            
                            # Place embedding layer on first GPU (handle different names)
                            embed_names = ['model.embed_tokens', 'transformer.wte', 'embed_tokens']
                            for embed_name in embed_names:
                                parts = embed_name.split('.')
                                obj = self.model
                                try:
                                    for part in parts:
                                        obj = getattr(obj, part)
                                    manual_device_map[embed_name] = 0
                                    logger.info(f"Placed {embed_name} on GPU 0")
                                    break
                                except AttributeError:
                                    continue
                            
                            # Split transformer layers across GPUs
                            # For better memory balance with long sequences, put fewer layers on GPU 0
                            # This reduces KV cache accumulation on the first GPU (which also has embedding)
                            layers_per_gpu = num_layers // num_gpus
                            remainder = num_layers % num_gpus
                            
                            # Adjust distribution: put fewer layers on GPU 0 to reduce memory pressure
                            # GPU 0 already has embedding layer, so give it fewer transformer layers
                            if num_gpus == 2 and num_layers >= 32:
                                # For 2 GPUs, split more evenly (slightly fewer on GPU 0)
                                gpu0_layers = layers_per_gpu - 1 if layers_per_gpu >= 16 else layers_per_gpu
                                gpu1_layers = num_layers - gpu0_layers
                                layers_distribution = [gpu0_layers, gpu1_layers]
                                logger.info(f"Optimized layer distribution for long sequences: GPU 0: {gpu0_layers} layers, GPU 1: {gpu1_layers} layers")
                            else:
                                # Standard distribution
                                layers_distribution = []
                                layer_idx = 0
                                for gpu_id in range(num_gpus):
                                    layers_for_this_gpu = layers_per_gpu + (1 if gpu_id < remainder else 0)
                                    layers_distribution.append(layers_for_this_gpu)
                            
                            layer_idx = 0
                            for gpu_id in range(num_gpus):
                                layers_for_this_gpu = layers_distribution[gpu_id]
                                logger.info(f"GPU {gpu_id}: layers {layer_idx} to {layer_idx + layers_for_this_gpu - 1} ({layers_for_this_gpu} layers)")
                                for _ in range(layers_for_this_gpu):
                                    manual_device_map[f'{layers_prefix}.{layer_idx}'] = gpu_id
                                    layer_idx += 1
                            
                            # Place norm and lm_head on last GPU (handle different names)
                            norm_names = ['model.norm', 'transformer.ln_f', 'norm']
                            for norm_name in norm_names:
                                parts = norm_name.split('.')
                                try:
                                    obj = self.model
                                    for part in parts:
                                        obj = getattr(obj, part)
                                    manual_device_map[norm_name] = num_gpus - 1
                                    logger.info(f"Placed {norm_name} on GPU {num_gpus - 1}")
                                    break
                                except AttributeError:
                                    continue
                            
                            head_names = ['lm_head', 'score']
                            for head_name in head_names:
                                if hasattr(self.model, head_name):
                                    manual_device_map[head_name] = num_gpus - 1
                                    logger.info(f"Placed {head_name} on GPU {num_gpus - 1}")
                                    break
                            
                            logger.info(f"✓ Created manual device map: {len(manual_device_map)} modules distributed across {num_gpus} GPUs")
                            # Note: For long sequences, KV cache and activations can use significant memory
                            # The model weights are split, but activations during generation accumulate
                            # on each GPU. For sequences >4000 tokens, consider reducing max sequence length
                            # or using gradient checkpointing during inference.
                            inferred_device_map = manual_device_map
                        else:
                            logger.warning("Could not find transformer layers structure, cannot manually split")
                            if inferred_device_map is None:
                                # Fallback to single GPU if manual split fails and no automatic map
                                inferred_device_map = {"": 0}
                    except Exception as e:
                        logger.warning(f"Manual splitting failed: {e}, falling back")
                        import traceback
                        logger.debug(traceback.format_exc())
                        if inferred_device_map is None:
                            # Fallback to single GPU
                            inferred_device_map = {"": 0}
                elif num_gpus > 1 and isinstance(inferred_device_map, dict) and len(set(inferred_device_map.values())) > 1:
                    logger.info(f"✓ Automatic device map successfully split model across {len(set(inferred_device_map.values()))} GPUs")
                
                # Clear GPU memory before dispatching to ensure clean state
                if self.device == "cuda" and torch.cuda.is_available():
                    logger.info("Clearing GPU memory before dispatching model...")
                    torch.cuda.empty_cache()
                    for i in range(torch.cuda.device_count()):
                        with torch.cuda.device(i):
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                    
                    # Check GPU memory availability
                    for i in range(torch.cuda.device_count()):
                        props = torch.cuda.get_device_properties(i)
                        allocated = torch.cuda.memory_allocated(i) / 1024**3
                        reserved = torch.cuda.memory_reserved(i) / 1024**3
                        total = props.total_memory / 1024**3
                        free = total - reserved
                        logger.info(f"GPU {i}: {free:.2f}GB free / {total:.2f}GB total "
                                  f"(allocated: {allocated:.2f}GB, reserved: {reserved:.2f}GB)")
                        if free < 5.0:  # Less than 5GB free
                            logger.warning(f"⚠ GPU {i} has only {free:.2f}GB free - may cause OOM during dispatch")
                
                self.model = dispatch_model(self.model, device_map=inferred_device_map)
            except ImportError:
                logger.warning("accelerate library not available, falling back to single GPU")
                self.model = self.model.cuda() if self.device == "cuda" and torch.cuda.is_available() else self.model.cpu()
            except Exception as e:
                error_msg = str(e)
                logger.error(f"❌ FAILED to use accelerate for multi-GPU distribution: {error_msg}")
                logger.error("This will cause OOM during inference. Possible causes:")
                logger.error("  1. GPU memory already in use by another process")
                logger.error("  2. Not enough free GPU memory")
                logger.error("  3. Memory fragmentation")
                logger.error("Solutions:")
                logger.error("  - Kill other processes using GPUs: nvidia-smi")
                logger.error("  - Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
                logger.error("  - Restart Python process to clear GPU memory")
                import traceback
                logger.debug(traceback.format_exc())
                raise RuntimeError(f"Model loading failed: {error_msg}. Cannot proceed with single GPU as it will OOM.") from e
        elif device_map.startswith("cuda:"):
            # Single GPU specified
            self.model = self.model.to(device_map)
        else:
            # Fallback for other device_map values
            if self.device == "cuda" and torch.cuda.is_available():
                self.model = self.model.cuda()
            else:
                self.model = self.model.cpu()
                self.device = "cpu"
    
    def chat(self, messages: List[Dict[str, str]], 
             tools: Optional[List[Dict[str, Any]]] = None,
             return_metrics: bool = False,
             enable_ttft=True,
             **kwargs) -> Union[str, Dict[str, Any]]:
        """
        Generate response from messages with optional gisting support.
        
        Args:
            messages: List of messages in OpenAI format
            tools: Optional list of tool definitions (will be converted to JSON string)
            return_metrics: If True, return dict with 'content' and 'performance_metrics'
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
        
        Returns:
            Content string from the model response, or dict with 'content' and 'performance_metrics' if return_metrics=True
        """
        # Extract tools from messages or convert tools parameter to JSON string
        tools_str = None
        if tools:
            import json
            tools_str = json.dumps(tools, indent=2)
            logger.debug(f"[GISTING] Tools provided as parameter: {len(tools)} tools")
        else:
            tools_str = self._extract_tools_from_messages(messages)
        

        if self.model_type == "capsule":
            _etp = None
            if getattr(self, "model", None) is not None:
                _etp = getattr(
                    self.model.config, "capsule_existing_token_position", None
                )
            prompt, _, _, _, _, _ = apply_chat_template_sharegpt(
                tokenizer=self.tokenizer,
                conversations=messages,
                existing_token_position=_etp,
            )
            prompt+=f"<|im_start|>assistant\n{REASONING_PART}I'm fine, thank "
            logger.debug(f"line 852 prompt: {prompt}")
        else:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        
        # Append <|redacted_reasoning|> after <|im_start|>assistant
        # Replace the last occurrence of <|im_start|>assistant with <|im_start|>assistant<|redacted_reasoning|>
        if not self.model_type == "capsule":
            if "<|im_start|>assistant" in prompt:
                reasoning_part = f"<|im_start|>assistant\n{REASONING_PART}"
                prompt = prompt.rsplit("<|im_start|>assistant", 1)[0] + reasoning_part
        
        # Add gist tokens after tools if gisting is enabled (only for gisting models)
        logger.debug(f"line 303 prompt: {prompt}")
        if self.model_type == "gisting" and self.enable_gisting and tools_str:
            prompt = self._add_gist_tokens_to_prompt(prompt, tools_str)
            logger.info(f"[GISTING] Added {self.num_gist_tokens} gist tokens to prompt")
        elif self.model_type == "capsule":
            logger.debug("[CAPSULE] Capsule tokens will be inserted automatically by model")
        
        # Tokenize
        
        # For multi-GPU models with device_map="auto", get the device of the first layer
        try:
            # Try to get device from model's device_map if available (multi-GPU)
            if hasattr(self.model, 'hf_device_map') and self.model.hf_device_map:
                # Get the first device from the device map
                first_layer_device = list(self.model.hf_device_map.values())[0]
                if isinstance(first_layer_device, int):
                    device = torch.device(f"cuda:{first_layer_device}")
                else:
                    device = torch.device(first_layer_device)
            else:
                # Fallback: use device of first parameter
                device = next(self.model.parameters()).device
        except Exception:
            # Fallback: use device of first parameter
            device = next(self.model.parameters()).device
        inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        
        # assert (inputs.input_ids < self.model.embed_tokens.num_embeddings).all()
        tool_boundaries = None
        if self.model_type == "capsule" and tools_str:
            tools_start_idx, tools_end_idx = find_tool_boundaries(
                tokenizer=self.tokenizer,
                full_text=prompt,
                tools=tools_str
            )
            tool_boundaries = torch.tensor([[tools_start_idx, tools_end_idx]], dtype=torch.long, device=device)
            logger.debug(f"[CAPSULE] Tool boundaries: {tool_boundaries}")
        
        # Get generation parameters
        max_new_tokens = kwargs.get("max_tokens", kwargs.get("max_new_tokens", 4096))
        temperature = kwargs.get("temperature", 0.0)
        top_p = kwargs.get("top_p", 1.0)

        if self.model_type == "capsule" and tool_boundaries is not None:
            # Ensure tool_boundaries is a tensor with shape [batch_size, 2]
            batch_size = inputs["input_ids"].shape[0]
            
            # If tool_boundaries is already a tensor, ensure it has correct shape
            if isinstance(tool_boundaries, torch.Tensor):
                # Ensure it's on the correct device and has correct dtype
                tool_boundaries = tool_boundaries.to(device=device, dtype=torch.long)
                # Pad to match batch size if needed (same logic as sharegpt.py lines 624-627)
                if tool_boundaries.shape[0] < batch_size:
                    logger.error(f"Tool boundaries shape: {tool_boundaries.shape}, batch size: {batch_size}")
                    # Pad with [-1, -1] for missing samples
                    padding = torch.full((batch_size - tool_boundaries.shape[0], 2), -1, dtype=torch.long, device=device)
                    tool_boundaries = torch.cat([tool_boundaries, padding], dim=0)
                # Truncate if larger than batch size
                tool_boundaries = tool_boundaries[:batch_size]
            else:
                # Convert list to tensor (shouldn't happen, but handle it)
                tool_boundaries_list = tool_boundaries if isinstance(tool_boundaries, list) else [tool_boundaries]
                # Pad to match batch size if needed
                while len(tool_boundaries_list) < batch_size:
                    tool_boundaries_list.append([-1, -1])
                tool_boundaries = torch.tensor(tool_boundaries_list[:batch_size], dtype=torch.long, device=device)
            
            # Pass tool boundaries as tensor (not list) - matches sharegpt.py format
            inputs["tool_boundaries"] = tool_boundaries
            logger.debug(f"[CAPSULE] Passing tool_boundaries in inputs: shape={tool_boundaries.shape}, values={tool_boundaries.tolist()}")

        # -------------------------
        # Debug / diagnosis mode
        # -------------------------
        debug = True
        if debug and self.model_type == "capsule":
            try:
                self._debug_compare_forward_vs_generate(prompt=prompt, inputs=inputs, tool_boundaries=tool_boundaries, device=device)
            except Exception as e:
                logger.warning(f"[CAPSULE][DEBUG] debug_compare failed (continuing with generate): {e}")
        
        # Prepare model-specific inputs
        model_kwargs = {}
        if self.model_type == "gisting" and self.enable_gisting:
            # Import gisting utilities
            _, make_gist_mask, get_gist_index = _import_gisting()
            
            # Create gist mask
            attention_mask_gist = make_gist_mask(
                inputs.input_ids,
                self.gist_token_id,
                pad_token=self.tokenizer.pad_token_id,
                dtype=torch.bool
            )
            model_kwargs["attention_mask_gist"] = attention_mask_gist
            
            # Get gist offset (position of first gist token)
            gist_start, gist_end = get_gist_index(
                inputs.input_ids[0], 
                self.gist_token_id, 
                raise_if_no_tokens=False
            )
            if gist_start is not None:
                gist_offset = torch.tensor([gist_start], dtype=torch.long, device=device)
                model_kwargs["gist_offset"] = gist_offset
                logger.info(f"[GISTING] Gist tokens found at positions {gist_start}-{gist_end}, offset: {gist_start}")
            else:
                logger.warning(f"[GISTING] No gist tokens found in input_ids (gist_token_id={self.gist_token_id})")
                # Don't pass gist_offset if no gist tokens found
            
            # Pass gist_token to model for logging and verification
            model_kwargs["gist_token"] = self.gist_token_id
            logger.debug(f"[GISTING] Passing gist_token={self.gist_token_id} to model for verification")
            
            # Log gisting strategy status
            logger.info(f"[GISTING] Gisting strategy enabled: num_gist_tokens={self.num_gist_tokens}, "
                       f"gist_token_id={self.gist_token_id}, "
                       f"has_attention_mask_gist={'attention_mask_gist' in model_kwargs}")
        elif self.model_type == "capsule":
            logger.debug("[CAPSULE] Model will handle capsule tokens internally based on config")
        
        # Generate with performance measurement
        performance_metrics = {}
        
        if return_metrics:
            if enable_ttft:
                start_wall_time = time.time()
                ttft_recorder = TTFTStoppingCriteria(time.time())
                stopping_criteria = StoppingCriteriaList([ttft_recorder])
            else:
                start_wall_time = time.time()
                stopping_criteria = None
            
            # Measure CUDA time if available
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
                start_cuda_time = torch.cuda.Event(enable_timing=True)
                end_cuda_time = torch.cuda.Event(enable_timing=True)
                start_cuda_time.record()
            else:
                start_cuda_time = None
                end_cuda_time = None
            
        with torch.no_grad():
            logger.debug(f"Generating with temperature: {temperature}")
            
            # For multi-GPU models with long sequences, use memory-efficient settings
            generation_kwargs = {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature if temperature > 0 else 0,
                "top_p": top_p if temperature > 0 else 1,
                "do_sample": temperature > 0,
                "pad_token_id": self.tokenizer.pad_token_id,
                "use_cache": False,
            }
            if stopping_criteria is not None:
                generation_kwargs["stopping_criteria"] = stopping_criteria
            
            # Option to disable KV cache for very long sequences to reduce memory
            # This trades speed for memory - generation will be slower but use less memory
            disable_kv_cache = kwargs.get("disable_kv_cache", False)
            if disable_kv_cache:
                generation_kwargs["use_cache"] = False
                logger.info("⚠ KV cache disabled - generation will be slower but use less memory")
            
            # Option to use gradient checkpointing during inference (recompute activations)
            # This reduces memory at the cost of computation time
            use_gradient_checkpointing = kwargs.get("use_gradient_checkpointing", False)
            if use_gradient_checkpointing:
                if hasattr(self.model, 'gradient_checkpointing_enable'):
                    self.model.gradient_checkpointing_enable()
                    logger.info("⚠ Gradient checkpointing enabled for inference - reduces memory, increases compute")
                else:
                    logger.warning("Model does not support gradient checkpointing")
            
            # Memory management for multi-GPU models with long sequences
            if hasattr(self.model, 'hf_device_map') and self.model.hf_device_map:
                num_devices = len(set(self.model.hf_device_map.values()))
                input_length = inputs.input_ids.shape[1]
                
                # For long sequences, apply aggressive memory optimizations
                if num_devices > 1 and input_length > 4096:
                    logger.warning(f"⚠ LONG SEQUENCE DETECTED: {input_length} tokens with multi-GPU model")
                    logger.warning(f"⚠ Attention matrix size: {input_length}² × 4 bytes × 32 heads ≈ {input_length**2 * 4 * 32 / 1024**3:.2f}GB")
                    logger.warning(f"⚠ KV cache will be ~{input_length * num_devices * 2 // 1024:.1f}MB per layer")
            
                    # Auto-enable gradient checkpointing for very long sequences
                    if input_length > 5000 and not use_gradient_checkpointing:
                        if hasattr(self.model, 'gradient_checkpointing_enable'):
                            self.model.gradient_checkpointing_enable()
                            use_gradient_checkpointing = True
                            logger.info("⚠ Auto-enabled gradient checkpointing for long sequence")
                    
                    logger.info(f"Applying memory optimizations...")
                    
                    # Clear CUDA cache before generation to reduce fragmentation
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        # Clear cache on all GPUs
                        for i in range(num_devices):
                            with torch.cuda.device(i):
                                torch.cuda.empty_cache()
                        logger.debug(f"Cleared CUDA cache on {num_devices} GPUs")
                        
                    # Check if PYTORCH_CUDA_ALLOC_CONF is set
                    pytorch_alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
                    if "expandable_segments" not in pytorch_alloc_conf.lower():
                        logger.warning(f"⚠ PYTORCH_CUDA_ALLOC_CONF not set with expandable_segments=True")
                        logger.warning(f"⚠ This can cause memory fragmentation. Run with:")
                        logger.warning(f"⚠   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python eval.py")
            
            generation_kwargs.update(model_kwargs)
            outputs = self.model.generate(**inputs, **generation_kwargs)
            
            # Clear cache after generation to free memory
            if hasattr(self.model, 'hf_device_map') and self.model.hf_device_map:
                num_devices = len(set(self.model.hf_device_map.values()))
                input_length = inputs.input_ids.shape[1]
                if num_devices > 1 and input_length > 4096:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        for i in range(num_devices):
                            with torch.cuda.device(i):
                                torch.cuda.empty_cache()
        end_wall_time = time.time()
        
        # Measure end times
        if return_metrics:
            total_wall_time = end_wall_time - start_wall_time
            
            if start_cuda_time is not None:
                end_cuda_time.record()
                torch.cuda.synchronize()
                cuda_wall_time = start_cuda_time.elapsed_time(end_cuda_time) / 1000.0  # Convert ms to seconds
            else:
                cuda_wall_time = -1.0
            
            if ttft_recorder is not None and ttft_recorder.first_token_time is not None:
                ttft = ttft_recorder.first_token_time - start_wall_time
            else:
                ttft = -1.0
            
            # Estimate FLOPS (this is approximate)
            # FLOPS = 2 * num_params * num_tokens (rough estimate for forward pass)
            # We don't have easy access to num_params, so we'll use a placeholder
            # In practice, you'd use a profiler like fvcore or thop
            flops = -1.0  # Placeholder - would need model profiling to calculate accurately
            
            performance_metrics = {
                "total_wall_time": total_wall_time,
                "ttft": ttft,
                "flops": flops,
                "cuda_wall_time": cuda_wall_time
            }
        
        # Decode (skip prompt)
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        logger.info(f"Generated text: {generated_text}")
        
        if self.model_type == "gisting" and self.enable_gisting:
            logger.debug(f"[GISTING] Generated {len(generated_ids)} tokens")
        elif self.model_type == "capsule":
            logger.debug(f"[CAPSULE] Generated {len(generated_ids)} tokens")
        
        if return_metrics:
            # Count input and output tokens
            input_tokens = inputs.input_ids.shape[1]  # Number of input tokens
            output_tokens = len(generated_ids)  # Number of generated tokens
            
            # Add token statistics to performance metrics
            performance_metrics["input_tokens"] = input_tokens
            performance_metrics["output_tokens"] = output_tokens
            
            return {
                "content": generated_text,
                "performance_metrics": performance_metrics
            }
        
        return generated_text

    def _debug_compare_forward_vs_generate(self, prompt: str, inputs, tool_boundaries: Optional[torch.Tensor], device: torch.device):
        """
        Diagnostic helper to locate train/infer mismatch:
        - Logs prompt/tokenization summary
        - Runs a single teacher-forced forward pass and inspects next-token logits
        - Runs a 1-step greedy generate and compares the first generated token
        - Logs capsule/tool-boundary internal state if available
        """
        # Keep logs small + deterministic
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)

        input_ids = inputs["input_ids"]
        attn_mask = inputs.get("attention_mask", None)
        tb = inputs.get("tool_boundaries", None)
        
        answer = "I'm fine, thank you! How about you?<|im_end|>\n"
        check_overfitting(self.model, self.tokenizer, prompt, answer)

        logger.info("[CAPSULE][DEBUG] ========= DEBUG COMPARE START =========")
        logger.info(f"[CAPSULE][DEBUG] prompt_len_chars={len(prompt)} input_ids_shape={tuple(input_ids.shape)}")
        logger.info(f"[CAPSULE][DEBUG] tool_boundaries={tb.tolist() if isinstance(tb, torch.Tensor) else tb}")
        logger.info(f"[CAPSULE][DEBUG] prompt_tail={repr(prompt[-300:])}")
        # Token ids head/tail
        ids = input_ids[0].tolist()
        logger.info(f"[CAPSULE][DEBUG] input_ids{ids}")

        # Log internal capsule state before forward
        try:
            model = self.model
            qwen_model = getattr(model, "model", None)  # Qwen3ForCausalLM.model
            if qwen_model is not None and hasattr(qwen_model, "_last_capsule_indices"):
                lci = getattr(qwen_model, "_last_capsule_indices")
                if isinstance(lci, torch.Tensor):
                    logger.info(f"[CAPSULE][DEBUG] pre_forward _last_capsule_indices shape={tuple(lci.shape)} sum={(lci>0).sum().item()}")
                else:
                    logger.info(f"[CAPSULE][DEBUG] pre_forward _last_capsule_indices={lci}")
        except Exception as e:
            logger.debug(f"[CAPSULE][DEBUG] Could not read pre_forward capsule state: {e}")

        # 1) Teacher-forced forward (no cache)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
            tool_boundaries=tb if isinstance(tb, torch.Tensor) else None,
        )
        logits = out.logits  # [1, seq, vocab]
        last_logits = logits[0, -1]  # next-token distribution
        topk = torch.topk(last_logits.float(), k=5)
        topk_ids = topk.indices.tolist()
        topk_scores = topk.values.tolist()
        topk_tokens = [self.tokenizer.decode([tid], skip_special_tokens=False) for tid in topk_ids]
        logger.info(f"[CAPSULE][DEBUG] forward_next_top5={list(zip(topk_ids, topk_tokens, topk_scores))}")

        # 2) One-step greedy generate
        num_tokens_to_decode = 10
        gen = self.model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=num_tokens_to_decode,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            pad_token_id=self.tokenizer.pad_token_id,
            tool_boundaries=tb if isinstance(tb, torch.Tensor) else None,
        )
        input_len = input_ids.shape[1]
        new_tokens = gen[0, input_len:]
        first_new_ids = new_tokens.tolist()
        first_new_toks = self.tokenizer.decode(first_new_ids, skip_special_tokens=False)
        logger.info(f"[CAPSULE][DEBUG] generated_tokens={first_new_ids} {repr(first_new_toks)}")

        # Log internal capsule state after forward/generate
        try:
            model = self.model
            qwen_model = getattr(model, "model", None)
            if qwen_model is not None and hasattr(qwen_model, "_last_capsule_indices"):
                lci = getattr(qwen_model, "_last_capsule_indices")
                if isinstance(lci, torch.Tensor):
                    logger.info(f"[CAPSULE][DEBUG] post_call _last_capsule_indices shape={tuple(lci.shape)} sum={(lci>0).sum().item()}")
        except Exception as e:
            logger.debug(f"[CAPSULE][DEBUG] Could not read post_call capsule state: {e}")

        logger.info("[CAPSULE][DEBUG] ========= DEBUG COMPARE END =========")

# support class
class TTFTStoppingCriteria(StoppingCriteria):
    def __init__(self, start_time):
        self.start_time = start_time
        self.first_token_time = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.first_token_time is None:
            # first decode step
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.first_token_time = time.time()
        return False  # not stop generation
