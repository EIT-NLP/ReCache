#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API client for calling local model API and local model client for loading trained checkpoints.
"""

import sys
import os
import re
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import torch
from openai import OpenAI
from transformers import AutoTokenizer, AutoConfig
from transformers.tokenization_utils import PreTrainedTokenizer
from loguru import logger
from transformers import StoppingCriteria, StoppingCriteriaList


from utils.data_conversion.sharegpt import (
    apply_chat_template_sharegpt,
    REASONING_PART,
    ASSISTANT_PROMPT,
    assistant_infix_before_reasoning,
    incorporate_tools,
    mask_len_tokens_before_reasoning,
    normalize_tools_for_sharegpt,
)

# Add directories to path for importing model classes (must be before imports)
gisting_dir = Path(__file__).parent.parent.parent / "gisting"
if str(gisting_dir) not in sys.path:
    sys.path.insert(0, str(gisting_dir))

capsule_dir = Path(__file__).parent.parent.parent / "capsule"
if str(capsule_dir) not in sys.path:
    sys.path.insert(0, str(capsule_dir))

import argparse
from transformers import HfArgumentParser
from capsule.src import get_model_and_tokenizer, resize_model_vocab_for_tokenizer
from capsule.configs.args import ModelArgs, TrainingArgs
from capsule.configs.base.base_model import SparseSummaryConfig
from capsule.src.qwen3 import Qwen3ForCausalLM
from capsule.src.utils import (
    estimate_flops,
    estimate_flops_with_cache,
    estimate_prefill_flops_effective_attention,
)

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


def _diag_normalize_gt_tool_json(raw: str) -> str:
    """Normalize function_call value like evaluator._get_valid_json (minimal)."""
    if not raw or not str(raw).strip():
        return raw
    try:
        import json as _json

        data = _json.loads(raw)
        return _json.dumps(data, ensure_ascii=False, indent=2)
    except Exception:
        return raw


def iter_eval_generation_points(sample: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Yield each point where evaluator calls ``chat`` (same message list as production)."""
    from .parser import ShareGPTParser

    parser = ShareGPTParser()
    conversation = sample.get("conversations", [])
    system = sample.get("system", "")
    tools = sample.get("tools", "")
    if system and tools:
        system = incorporate_tools(system, tools)

    messages: List[Dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})

    i = 0
    hop_id = 0
    seq = 0
    while i < len(conversation):
        msg = conversation[i]
        role = msg.get("from", "")

        if role == "human":
            messages.append({"role": "user", "content": msg.get("value", "")})
            i += 1

        elif role == "function_call":
            yield {
                "seq": seq,
                "tag": "tool_call_step1",
                "conv_idx": i,
                "hop_id": hop_id,
                "messages": [dict(m) for m in messages],
                "tools": tools,
            }
            seq += 1

            temp_value = _diag_normalize_gt_tool_json(msg.get("value", ""))
            gt_tool_call_msg = {"from": "function_call", "value": temp_value}
            formatted_gt = parser.convert_to_user_assistant_only([gt_tool_call_msg])
            if formatted_gt:
                messages.append(formatted_gt[0])
            i += 1

            if i < len(conversation) and conversation[i].get("from") == "observation":
                obs = conversation[i]
                fo = parser.convert_to_user_assistant_only([obs])
                if fo:
                    messages.append(fo[0])
                i += 1

            if i < len(conversation) and conversation[i].get("from") == "gpt":
                hop_messages = [dict(m) for m in messages]
                yield {
                    "seq": seq,
                    "tag": "gpt_after_tools",
                    "conv_idx": i,
                    "hop_id": hop_id + 0.5,
                    "messages": hop_messages,
                    "tools": tools,
                }
                seq += 1
                messages.append(
                    {"role": "assistant", "content": conversation[i].get("value", "")}
                )
                i += 1

            hop_id += 1

        elif role == "gpt":
            yield {
                "seq": seq,
                "tag": "standalone_gpt",
                "conv_idx": i,
                "hop_id": hop_id,
                "messages": [dict(m) for m in messages],
                "tools": tools,
            }
            seq += 1
            messages.append({"role": "assistant", "content": msg.get("value", "")})
            i += 1

        else:
            i += 1


def _diag_max_new_tokens() -> int:
    raw = os.environ.get("DIAG_MAX_NEW_TOKENS", "128")
    try:
        return max(1, int(str(raw).strip()))
    except ValueError:
        return 128


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _ground_truth_for_gen_point(sample: dict, gp: Dict[str, Any]) -> str:
    conversations = sample.get("conversations", [])
    conv_idx = gp.get("conv_idx")
    if conv_idx is None or conv_idx >= len(conversations):
        return ""
    msg = conversations[conv_idx]
    value = msg.get("value", "") or ""
    if msg.get("from") == "function_call":
        return _diag_normalize_gt_tool_json(value)
    return value


def _eos_token_ids_for_diag(tokenizer: PreTrainedTokenizer) -> set[int]:
    eos = tokenizer.eos_token_id
    ids: set[int] = {int(eos)} if isinstance(eos, int) else {int(x) for x in (eos or [])}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None:
        ids.add(int(im_end))
    return ids


_DIAG_METRIC_NAMES = (
    "format_accuracy",
    "tool_call_name_precision",
    "tool_call_name_recall",
    "tool_call_name_f1",
    "tool_call_name_hallucination",
    "tool_call_args_accuracy",
    "tool_call_object_precision",
    "tool_call_object_recall",
    "tool_call_object_f1",
    "rouge",
)

_diag_metrics_calc = None
_diag_tool_extractor_inst = None


def _diag_metrics_calculator():
    global _diag_metrics_calc
    if _diag_metrics_calc is None:
        from metrics import DefaultMetrics, MetricsCalculator

        mc = MetricsCalculator()
        mc.register_metric("format_accuracy", DefaultMetrics.calculate_format_accuracy)
        mc.register_metric("tool_call_name_precision", DefaultMetrics.calculate_tool_call_name_precision)
        mc.register_metric("tool_call_name_recall", DefaultMetrics.calculate_tool_call_name_recall)
        mc.register_metric("tool_call_name_f1", DefaultMetrics.calculate_tool_call_name_f1)
        mc.register_metric("tool_call_name_hallucination", DefaultMetrics.calculate_tool_call_name_hallucination)
        mc.register_metric("tool_call_args_accuracy", DefaultMetrics.calculate_tool_call_args_accuracy)
        mc.register_metric("tool_call_object_precision", DefaultMetrics.calculate_tool_call_object_precision)
        mc.register_metric("tool_call_object_recall", DefaultMetrics.calculate_tool_call_object_recall)
        mc.register_metric("tool_call_object_f1", DefaultMetrics.calculate_tool_call_object_f1)
        mc.register_metric("rouge", DefaultMetrics.calculate_rouge)
        _diag_metrics_calc = mc
    return _diag_metrics_calc


def _get_diag_tool_extractor():
    global _diag_tool_extractor_inst
    if _diag_tool_extractor_inst is None:
        from .tool_extractor import QwenToolExtractor

        _diag_tool_extractor_inst = QwenToolExtractor()
    return _diag_tool_extractor_inst


def _parse_gt_tool_calls(raw: str) -> List["ToolCall"]:
    from .data_models import ToolCall

    if not raw or not str(raw).strip():
        return []
    try:
        func_calls = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(func_calls, list):
        func_calls = [func_calls]
    out: List[ToolCall] = []
    for func_call in func_calls:
        try:
            if isinstance(func_call, str):
                func_call = json.loads(func_call)
            name = func_call.get("name", "")
            args_str = func_call.get("arguments", "{}")
            if isinstance(args_str, str):
                try:
                    args = json.loads(args_str)
                except json.JSONDecodeError:
                    args = json.loads(args_str.replace("'", '"'))
            else:
                args = args_str
            out.append(ToolCall(name=name, arguments=args))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return out


def _extract_predicted_from_text(content: str) -> tuple[List["ToolCall"], str]:
    tool_calls = _get_diag_tool_extractor().extract_tool_calls(content)
    remaining = re.sub(r"^(?:" + re.escape(REASONING_PART) + r")+", "", content)
    remaining = re.sub(r"<\|im_end\|>", "", remaining).strip()
    return tool_calls, remaining


def _eval_result_for_turn(
    sample: dict,
    gp: Dict[str, Any],
    generated_text: str,
    ground_truth: str,
) -> "EvaluationResult":
    from .data_models import EvaluationResult
    from .parser import ShareGPTParser

    pred_tools, pred_answer = _extract_predicted_from_text(generated_text)
    tag = gp.get("tag", "")
    if tag == "tool_call_step1":
        return EvaluationResult(
            sample_id=0,
            ground_truth_answer="",
            predicted_answer=pred_answer or "",
            ground_truth_tool_calls=_parse_gt_tool_calls(ground_truth),
            predicted_tool_calls=pred_tools,
            tool_list=ShareGPTParser().get_tools_from_sample(sample),
        )
    return EvaluationResult(
        sample_id=0,
        ground_truth_answer=ground_truth,
        predicted_answer=pred_answer or generated_text,
        ground_truth_tool_calls=[],
        predicted_tool_calls=pred_tools,
    )


def _compute_turn_metrics(sample: dict, gp: Dict[str, Any], generated_text: str, ground_truth: str) -> Dict[str, float]:
    result = _eval_result_for_turn(sample, gp, generated_text, ground_truth)
    return _diag_metrics_calculator().calculate_all(result)


def _format_turn_metrics(metrics: Dict[str, float]) -> str:
    parts = []
    for name in _DIAG_METRIC_NAMES:
        v = metrics.get(name, -1.0)
        parts.append(f"{name}={'n/a' if v < 0 else f'{v:.4f}'}")
    return ", ".join(parts)


def log_diag_metrics_aggregate(all_turn_metrics: List[Dict[str, float]]) -> None:
    """Log mean per metric over turns where that metric is valid (score >= 0)."""
    if not all_turn_metrics:
        logger.info(f"[DIAG] Aggregate metrics: no valid turns.")
        return
    logger.info(
        f"[DIAG] ===== aggregate metrics ({len(all_turn_metrics)} turn(s); "
        f"means over applicable turns only) ====="
    )
    for name in _DIAG_METRIC_NAMES:
        vals = [float(m[name]) for m in all_turn_metrics if name in m and m[name] >= 0]
        if not vals:
            logger.info(f"[DIAG] {name}: n/a (n=0)")
        else:
            mean = sum(vals) / len(vals)
            logger.info(f"[DIAG] {name}: mean={mean:.4f} (n={len(vals)})")


def _topk_token_probs(logits_1d: torch.Tensor, k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-k token ids and probabilities from next-token logits."""
    probs = torch.softmax(logits_1d.float(), dim=-1)
    topk = torch.topk(probs, k=min(k, int(probs.numel())))
    return topk.indices, topk.values


def _log_top5_and_greedy(
    sample_idx: int,
    gi: int,
    gp: Dict[str, Any],
    step: int,
    logits_1d: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
) -> int:
    topk_ids, topk_probs = _topk_token_probs(logits_1d, k=5)
    top5 = [
        (int(i), repr(tokenizer.decode([int(i)])), float(p))
        for i, p in zip(topk_ids.tolist(), topk_probs.tolist())
    ]
    token_id = int(logits_1d.argmax().item())
    logger.info(
        f"[DIAG] sample={sample_idx} turn={gi} seq={gp.get('seq')} tag={gp.get('tag')} step={step} "
        f"decoded_id={token_id} decoded_tok={repr(tokenizer.decode([token_id]))} top5={top5}"
    )
    return token_id


def diagnose_train_vs_inference(
    client: "LocalModelClient",
    sample: dict,
    *,
    sample_idx: int = 0,
) -> Tuple[bool, List[Dict[str, float]]]:
    """Greedy-generate at each eval point; log top-5 per token, GT, metrics, and generated text.

    Returns (ok, turn_metrics). ``ok`` is False if the sample was skipped due to OOM.
    """
    try:
        return True, _diagnose_train_vs_inference_impl(client, sample, sample_idx=sample_idx)
    except Exception as exc:
        if not _is_oom_error(exc):
            raise
        logger.warning(f"[DIAG] sample={sample_idx} skipped (OOM): {exc}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return False, []


def _diagnose_train_vs_inference_impl(
    client: "LocalModelClient",
    sample: dict,
    *,
    sample_idx: int = 0,
) -> List[Dict[str, float]]:
    tokenizer = client.tokenizer
    model = client.model
    device = next(model.parameters()).device
    eos_ids = _eos_token_ids_for_diag(tokenizer)
    max_new_tokens = _diag_max_new_tokens()
    gen_points = list(iter_eval_generation_points(sample))
    turn_metrics_all: List[Dict[str, float]] = []

    logger.info(
        f"[DIAG] sample={sample_idx} top-5 per decoded token "
        f"({len(gen_points)} generation point(s), max_new_tokens={max_new_tokens})"
    )
    for gi, gp in enumerate(gen_points):
        _, inputs = client.prepare_capsule_chat_inputs(gp["messages"], gp["tools"])
        fwd = {
            "attention_mask": inputs.get("attention_mask"),
            "tool_boundaries": inputs.get("tool_boundaries"),
            "per_tool_boundaries": inputs.get("per_tool_boundaries"),
            "per_tool_unmask_spans": inputs.get("per_tool_unmask_spans"),
        }

        with torch.no_grad():
            out = model(input_ids=inputs["input_ids"], use_cache=True, **fwd)
        kv_cache = out.past_key_values
        generated_ids: List[int] = []

        token_id = _log_top5_and_greedy(sample_idx, gi, gp, 0, out.logits[0, -1], tokenizer)
        generated_ids.append(token_id)

        step = 1
        while step < max_new_tokens and token_id not in eos_ids:
            next_token = torch.tensor([[token_id]], device=device, dtype=inputs["input_ids"].dtype)
            with torch.no_grad():
                out = model(
                    input_ids=next_token,
                    past_key_values=kv_cache,
                    use_cache=True,
                    **fwd,
                )
            kv_cache = out.past_key_values
            token_id = _log_top5_and_greedy(sample_idx, gi, gp, step, out.logits[0, -1], tokenizer)
            generated_ids.append(token_id)
            step += 1

        text_ids = generated_ids
        if text_ids and text_ids[-1] in eos_ids:
            text_ids = text_ids[:-1]
        generated_text = tokenizer.decode(text_ids, skip_special_tokens=False)

        if token_id in eos_ids:
            logger.info(
                f"[DIAG] sample={sample_idx} turn={gi} seq={gp.get('seq')} tag={gp.get('tag')} "
                f"finished after {len(generated_ids)} token(s) (eos id={token_id})"
            )
        else:
            logger.info(
                f"[DIAG] sample={sample_idx} turn={gi} seq={gp.get('seq')} tag={gp.get('tag')} "
                f"stopped at max_new_tokens={max_new_tokens}"
            )
        ground_truth = _ground_truth_for_gen_point(sample, gp)
        turn_metrics = _compute_turn_metrics(sample, gp, generated_text, ground_truth)
        logger.info(
            f"[DIAG] sample={sample_idx} turn={gi} seq={gp.get('seq')} tag={gp.get('tag')} "
            f"ground_truth={ground_truth!r} generated_text={generated_text!r}"
        )
        logger.info(
            f"[DIAG] sample={sample_idx} turn={gi} seq={gp.get('seq')} tag={gp.get('tag')} "
            f"metrics: {_format_turn_metrics(turn_metrics)}"
        )
        turn_metrics_all.append(turn_metrics)
    return turn_metrics_all


def debug_cache_parity(inputs, model, tokenizer, prompt):
    # 1. Forward WITHOUT cache
    with torch.no_grad():
        out_no_cache = model(**inputs, use_cache=False)
        logits_no_cache = out_no_cache.logits[:, -1, :]
    # 2. Forward WITH cache
    with torch.no_grad():
        # prefill
        out_prefill = model(**inputs, use_cache=True)
        # Check if logits match at prefill stage
        diff_prefill = torch.abs(out_no_cache.logits - out_prefill.logits).max()
        logger.debug(f"Prefill Parity Diff: {diff_prefill.item()}")
        if diff_prefill > 1e-3:
            logger.error("❌ CRITICAL: Cache and No-Cache diverged during prefill!")
        # decode
        next_input = {"input_ids": torch.tensor([[tokenizer.bos_token_id]], device=model.device)}
        # You'll need to manually pass the cache from out_prefill
        out_decode = model(
            input_ids=next_input["input_ids"], 
            past_key_values=out_prefill.past_key_values,
            use_cache=True
        )
        logger.debug("Logits successfully generated with cache.")
    
    

class ModelAPIClient:
    """Client for calling local model API."""
    
    def __init__(self,
            base_url: str = "", 
            api_key: str = "", 
            model_name: str = "",
            model_type: str = "chat",
            tokenizer: PreTrainedTokenizer = None,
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
        self.tokenizer = tokenizer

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
                    if self.tokenizer:
                        # Estimate input tokens from messages
                        if input_tokens < 0:
                            try:
                                prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                                input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
                                input_tokens = len(input_ids)
                            except Exception as e:
                                logger.warning(f"[API] Failed to estimate input tokens: {e}")
                                input_tokens = max(1, sum(len(msg.get("content", "")) for msg in messages) // 4)
                        
                        # Estimate output tokens from content
                        if output_tokens < 0 and content:
                            try:
                                output_ids = self.tokenizer.encode(content, add_special_tokens=False)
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
    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        tokenizer: PreTrainedTokenizer = None,
        capsule_config_path: Optional[str] = None,
        visualize_kv_cache: bool = False,
        disable_kv_pruning: bool = False,
        kv_cache_dir: Optional[str] = None,
        lora: Optional[str] = None,
        lora_unload: bool = True,
    ):
        """Load capsule model from checkpoint.

        If ``visualize_kv_cache`` is True, each ``generate_capsule_completion`` run may write
        KV pruning figures under ``./masks/`` (see ``visualize_kv_cache_keep_mask`` in
        ``capsule.src.model_utils.visualization_utils``). Override per call with
        ``chat(..., visualize_kv_cache=True)``.

        If ``disable_kv_pruning`` is True, the KV cache is kept intact after prefill
        (no raw-tool positions are removed).  Useful for A/B testing whether accuracy
        loss is caused by the pruning step itself.

        **LoRA (PEFT):** set ``lora`` to the adapter directory (same layout as Hugging Face
        training output: ``adapter_config.json`` + weights). Base weights still come from
        ``checkpoint_path`` (original hub id or full finetune dir). By default
        ``lora_unload=True`` calls ``merge_and_unload()`` so inference uses a plain causal
        LM (recommended for this client). Set ``lora_unload=False`` only if you need a
        ``PeftModel`` wrapper; some code paths assume ``self.model`` is the raw causal LM.
        """
        capsule_dir = Path(__file__).parent.parent.parent / "capsule"
        if str(capsule_dir) not in sys.path:
            sys.path.insert(0, str(capsule_dir))
        import random
        import numpy as np
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        
        
        Qwen3ForCausalLM = _import_capsule()

        _dtype_map = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        torch_dtype = _dtype_map.get(str(dtype).lower(), torch.bfloat16)

        # ── Resolve base-model vs adapter paths ─────────────────────────
        # Auto-detect: if checkpoint_path is a LoRA adapter directory
        # (has adapter_config.json but is not a full model), resolve the
        # base model from adapter_config.json and use checkpoint_path as
        # the adapter.
        _resolved_base_model_path = checkpoint_path
        _resolved_lora_path = lora
        adapter_cfg_file = os.path.join(checkpoint_path, "adapter_config.json")
        _has_adapter_config = os.path.isfile(adapter_cfg_file)
        _has_full_model_weights = any(
            os.path.isfile(os.path.join(checkpoint_path, f))
            for f in ("model.safetensors", "pytorch_model.bin",
                       "model-00001-of-00002.safetensors",
                       "pytorch_model-00001-of-00002.bin")
        )
        if _has_adapter_config and not _has_full_model_weights and lora is None:
            with open(adapter_cfg_file, "r", encoding="utf-8") as f:
                _adapter_meta = json.load(f)
            _base = _adapter_meta.get("base_model_name_or_path")
            if _base:
                logger.info(
                    f"[LoRA] checkpoint_path is a LoRA adapter directory; "
                    f"resolved base model: {_base}, adapter: {checkpoint_path}"
                )
                _resolved_base_model_path = _base
                _resolved_lora_path = checkpoint_path
            else:
                raise ValueError(
                    f"{checkpoint_path} looks like a LoRA adapter directory "
                    "(has adapter_config.json but no model weights) yet "
                    "adapter_config.json has no base_model_name_or_path."
                )

        # Handle DeepSpeed ZeRO checkpoint
        zero_to_fp32_script = os.path.join(checkpoint_path, "zero_to_fp32.py")
        if os.path.exists(zero_to_fp32_script):
            logger.debug(f"zero_to_fp32_script: {zero_to_fp32_script}")
            sys.path.insert(0, checkpoint_path)
            from zero_to_fp32 import load_state_dict_from_zero_checkpoint

            # Determine config source -- prefer base model path for LoRA runs.
            config_root = checkpoint_path
            lora_dir = _resolved_lora_path
            is_lora_zero_run = _has_adapter_config

            if not os.path.isfile(os.path.join(checkpoint_path, "config.json")):
                if _has_adapter_config:
                    with open(adapter_cfg_file, "r", encoding="utf-8") as f:
                        base_model = json.load(f).get("base_model_name_or_path")
                    if base_model:
                        config_root = base_model
                        logger.info(
                            "ZeRO checkpoint has no config.json; loading AutoConfig from "
                            f"adapter base_model_name_or_path: {config_root}"
                        )
                    else:
                        raise ValueError(
                            f"{checkpoint_path} has no config.json and adapter_config.json "
                            "has no base_model_name_or_path."
                        )
                else:
                    raise ValueError(
                        f"{checkpoint_path} has zero_to_fp32.py but no config.json. "
                        "Copy config.json from the base model, or save adapter_config.json with "
                        "base_model_name_or_path next to the ZeRO checkpoint."
                    )
            config = AutoConfig.from_pretrained(config_root, trust_remote_code=True)

            if is_lora_zero_run:
                # LoRA+ZeRO: load base model from pretrained weights, then
                # apply LoRA adapter separately.  Do NOT load the ZeRO
                # checkpoint directly -- it contains PEFT-prefixed state dict
                # keys that won't match a plain model.
                logger.info(
                    "[LoRA+ZeRO] Loading base model from pretrained weights, "
                    "then applying LoRA adapter."
                )
                self.model = Qwen3ForCausalLM.from_pretrained(
                    config_root,
                    config=config,
                    torch_dtype=torch_dtype,
                    device_map={"": device},
                    trust_remote_code=True,
                )
            else:
                self.model = Qwen3ForCausalLM(config)
                self.model = load_state_dict_from_zero_checkpoint(
                    self.model, checkpoint_path
                )
            self.tokenizer = tokenizer
            self.model = self.model.to(device=device, dtype=torch_dtype).eval()

            if lora_dir is None:
                if isinstance(lora, str) and lora.strip():
                    lora_dir = lora.strip()
                elif _has_adapter_config:
                    lora_dir = checkpoint_path
            if lora_dir is not None:
                from peft import PeftModel

                logger.info(
                    f"Loading LoRA adapter from {lora_dir}"
                )
                self.model = PeftModel.from_pretrained(
                    self.model, lora_dir, torch_dtype=torch_dtype
                )
                if lora_unload:
                    self.model = self.model.merge_and_unload()
                    self.model.eval()
                    self.model = self.model.to(dtype=torch_dtype)

        else:
            logger.debug(f"checkpoint_path: {checkpoint_path}")
            # Normalise dtype string: LocalModelClient uses "bfloat16" but
            # get_model_and_tokenizer historically only accepts "bf16".
            _dtype_norm = {
                "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
            }
            _dtype_for_args = _dtype_norm.get(str(dtype).lower(), str(dtype).lower())
            model_args = ModelArgs(
                model_name_or_path=_resolved_base_model_path,
                dtype=_dtype_for_args,
                lora=_resolved_lora_path,
                lora_unload=lora_unload,
            )
            self.model, self.tokenizer = get_model_and_tokenizer(
                model_args, device=device, evaluation_mode=True
            )
        
        # Load capsule config and handle vocab resizing if needed
        if capsule_config_path is not None:
            self._load_capsule_config_and_resize(capsule_config_path)
        
        self.device = device
        self.model_type = "capsule"
        self.visualize_kv_cache = bool(visualize_kv_cache)
        self.disable_kv_pruning = bool(disable_kv_pruning)
        if self.disable_kv_pruning:
            self.model.model.config.capsule_disable_kv_pruning = True
            logger.warning("[CAPSULE] KV cache pruning DISABLED for A/B testing")

        # Cross-session KV cache (disk). Stores legacy tuple caches.
        self._kv_cache_dir = os.path.abspath(
            kv_cache_dir
            if kv_cache_dir is not None
            else os.path.join(os.path.dirname(__file__), "..", "kv_cache")
        )
        os.makedirs(self._kv_cache_dir, exist_ok=True)
        # In-memory tool KV cache for per_tool_local_positions.
        self._per_tool_kv_cache: dict[str, dict] = {}
        self._load_persistent_tool_kv_index()
    
    def _compression_enabled(self) -> bool:
        """Whether capsule KV pruning/compression is enabled for this model."""
        try:
            inner = getattr(self.model, "model", None)
            cfg = getattr(inner, "config", None) if inner is not None else getattr(self.model, "config", None)
            return bool(getattr(cfg, "capsule_position_enable_compression", False))
        except Exception:
            return False

    def _load_capsule_config_and_resize(self, capsule_config_path: str):
        """Load capsule config from JSON and align live model config with training-time capsule settings."""
        import json
        
        config_path = os.path.abspath(capsule_config_path)
        if not os.path.exists(config_path):
            logger.warning(f"Capsule config file not found: {config_path}, skipping")
            return
        
        logger.debug(f"Loading capsule config from {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)

        def _normalize_layerwise_keep_config(config_dict):
            # Keep this in sync with capsule/src/__init__.py. Evaluation loads
            # capsule configs directly, so semantic shorthand fields must be
            # expanded before flattening into model.config.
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
                        f"Unsupported layerwise_keep_mode={keep_mode!r}; "
                        f"expected one of {sorted(mode_to_field)}"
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

            config_dict.pop("head_keep_groups", None)
            config_dict.pop("head_keep_group_size", None)
            return config_dict

        config_dict = _normalize_layerwise_keep_config(config_dict)

        def _flatten_dict(d, parent_key="capsule", sep="_"):
            items = {}
            for k, v in d.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, dict):
                    items.update(_flatten_dict(v, parent_key=new_key, sep=sep))
                else:
                    items[new_key] = v
            return items

        # Match training-time config ingestion in capsule/src/__init__.py:
        # flatten nested config keys under "capsule_*" and force enable_capsule.
        flattened_config = _flatten_dict(config_dict, parent_key="capsule")
        flattened_config["enable_capsule"] = bool(config_dict.get("enable_capsule", True))
        for key, value in flattened_config.items():
            setattr(self.model.config, key, value)
        logger.info(f"Applied {len(flattened_config)} capsule config overrides to model.config")

        ######################### training-free config #########################
        # inner = getattr(self.model, "model", None)
        # if inner is not None and getattr(inner, "mask_generator", None) is not None:
        #     mask_owner = inner
        # elif getattr(self.model, "mask_generator", None) is not None:
        #     mask_owner = self.model
        # else:
        #     mask_owner = None
        # if mask_owner is not None:
        #     mask_owner.mask_generator = type(mask_owner.mask_generator)(self.model.config)
        #     logger.info(
        #         "Rebuilt attention mask_generator from updated capsule config "
        #         f"(enable_compression={getattr(mask_owner.mask_generator, 'enable_compression', None)})"
        #     )
        ######################### training-free config #########################
        
        # Resize model vocab to match tokenizer if vocab_mode is "new"
        vocab_mode = config_dict.get("token", {}).get("vocab_mode", "virtual")
        logger.info(f"Loaded capsule config with vocab_mode={vocab_mode}")
        if vocab_mode == "new":
            resize_model_vocab_for_tokenizer(
                self.model, 
                self.tokenizer, 
                vocab_mode=vocab_mode, 
                logger=logger
            )
        
        # Keep explicit log for a key diagnostic switch used in masking behavior.
        logger.info(
            f"capsule_position_per_tool_self_attention={getattr(self.model.config, 'capsule_position_per_tool_self_attention', None)}, "
            f"capsule_position_enable_compression={getattr(self.model.config, 'capsule_position_enable_compression', None)}"
        )

    # ───────────────────────── persistent KV cache helpers ─────────────────────────
    def _persistent_index_path(self) -> str:
        return os.path.join(self._kv_cache_dir, "per_tool_kv_index.json")

    def _load_persistent_tool_kv_index(self) -> None:
        """Load per-tool KV file index (metadata only)."""
        import json as _json

        self._per_tool_kv_index: dict[str, dict] = {}
        path = self._persistent_index_path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = _json.load(f)
            if isinstance(data, dict):
                self._per_tool_kv_index = data
        except Exception as e:
            logger.error(f"[kv_cache] failed to load index: {e}")

    def _save_persistent_tool_kv_index(self) -> None:
        import json as _json

        path = self._persistent_index_path()
        try:
            with open(path, "w", encoding="utf-8") as f:
                _json.dump(self._per_tool_kv_index, f)
        except Exception as e:
            logger.error(f"[kv_cache] failed to save index: {e}")

    @staticmethod
    def _pkv_to_legacy(pkv):
        """Convert a HF Cache object to a legacy tuple if needed."""
        if pkv is None:
            return None
        if isinstance(pkv, (tuple, list)):
            return tuple((k, v) for (k, v) in pkv)
        # HF Cache API commonly supports to_legacy_cache()
        if hasattr(pkv, "to_legacy_cache"):
            return pkv.to_legacy_cache()
        return pkv

    @staticmethod
    def _pkv_to_cpu(pkv):
        """Ensure legacy past_key_values tensors are on CPU for persistence."""
        if pkv is None:
            return None
        if not isinstance(pkv, (tuple, list)):
            return pkv
        out = []
        for layer in pkv:
            if not isinstance(layer, (tuple, list)) or len(layer) < 2:
                out.append(layer)
                continue
            k, v = layer[0], layer[1]
            if isinstance(k, torch.Tensor):
                k = k.detach().cpu()
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu()
            out.append((k, v))
        return tuple(out)

    @staticmethod
    def _pkv_to_device(pkv, device: torch.device):
        """Move legacy past_key_values tensors to `device`."""
        if pkv is None:
            return None
        if not isinstance(pkv, (tuple, list)):
            return pkv
        out = []
        for layer in pkv:
            if not isinstance(layer, (tuple, list)) or len(layer) < 2:
                out.append(layer)
                continue
            k, v = layer[0], layer[1]
            if isinstance(k, torch.Tensor):
                k = k.to(device)
            if isinstance(v, torch.Tensor):
                v = v.to(device)
            out.append((k, v))
        return tuple(out)

    def _system_cache_path(self, cache_key: str) -> str:
        return os.path.join(self._kv_cache_dir, f"system_{cache_key}.pt")

    def _tools_cache_path(self, cache_key: str) -> str:
        return os.path.join(self._kv_cache_dir, f"tools_{cache_key}.pt")

    def _tool_cache_path(self, tool_key: str) -> str:
        return os.path.join(self._kv_cache_dir, f"tool_{tool_key}.pt")

    @staticmethod
    def _hash_ids(ids_1d: list[int]) -> str:
        import hashlib

        b = (",".join(map(str, ids_1d))).encode("utf-8")
        return hashlib.sha1(b).hexdigest()
    
    def _capsule_kv_expansion_fingerprint(self) -> str:
        """Stable tag for cache keys when capsule insertion changes sequence length (NEW_TOKEN, etc.)."""
        cfg = self.model.config
        interval = getattr(cfg, "capsule_interval_size", None)
        if isinstance(interval, (list, tuple)):
            interval_s = ",".join(str(int(x)) for x in interval)
        else:
            interval_s = str(interval)
        parts = (
            str(getattr(cfg, "capsule_capsule_token_source", "")),
            str(getattr(cfg, "capsule_interval_strategy", "")),
            str(getattr(cfg, "capsule_insert_rule", "")),
            str(getattr(cfg, "capsule_insert_count", "")),
            str(getattr(cfg, "capsule_insert_window_stride", "")),
            str(getattr(cfg, "capsule_interval_mix", "")),
            interval_s,
        )
        return "|".join(parts)

    @staticmethod
    def _stable_str_key(s: str) -> str:
        import hashlib

        s = s or ""
        return hashlib.sha1(s.encode("utf-8")).hexdigest()

    def _resolve_generation_device(self) -> torch.device:
        try:
            if hasattr(self.model, "hf_device_map") and self.model.hf_device_map:
                first_layer_device = list(self.model.hf_device_map.values())[0]
                if isinstance(first_layer_device, int):
                    return torch.device(f"cuda:{first_layer_device}")
                return torch.device(first_layer_device)
            return next(self.model.parameters()).device
        except Exception:
            return next(self.model.parameters()).device

    @staticmethod
    def _input_ids_from_batch(inputs: Any) -> Optional[torch.Tensor]:
        if inputs is None:
            return None
        if isinstance(inputs, dict):
            return inputs.get("input_ids")
        return getattr(inputs, "input_ids", None)

    def _log_decoded_input_ids(
        self,
        tag: str,
        input_ids: Optional[torch.Tensor],
        *,
        max_chars: int = 12000,
    ) -> None:
        """Log tokenizer.decode of ``input_ids`` for debugging prompt vs suffix correctness."""
        if input_ids is None:
            logger.info("[CAPSULE][input_text] %s: input_ids is missing", tag)
            return
        row = input_ids[0] if input_ids.dim() == 2 else input_ids.reshape(-1)
        ids_list = row.detach().cpu().tolist()
        text = self.tokenizer.decode(ids_list, skip_special_tokens=False)
        n_tok = len(ids_list)
        preview = text
        logger.info(
            f"[CAPSULE][input_text] {tag} n_tokens={n_tok} n_chars={len(text)}\n{preview}")

    def prepare_capsule_chat_inputs(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[Union[List[Dict[str, Any]], str]] = None,
    ) -> tuple[str, Dict[str, Any]]:
        """Build ``input_text`` and tokenizer batch (tool tensors on device) for one capsule ``generate`` call."""
        device = self._resolve_generation_device()
        tools_str = normalize_tools_for_sharegpt(tools)

        system = ""
        if messages and (messages[0].get("role") == "system" or messages[0].get("from") == "system"):
            system = messages[0].get("content", "") or messages[0].get("value", "") or ""

        (
            sharegpt_prompt,
            tools_start_idx,
            tools_end_idx,
            per_tool_boundaries,
            unmask_spans,
            per_tool_subspans,
        ) = apply_chat_template_sharegpt(
            self.tokenizer,
            messages,
            system=system,
            tools=tools_str,
            compress_tool_names=getattr(
                self.model.config, "capsule_designated_compress_tool_names", False
            ),
            compress_arg_names=getattr(
                self.model.config, "capsule_designated_compress_arg_names", False
            ),
            compress_sl_tokens=getattr(
                self.model.config, "capsule_designated_compress_sl_tokens", True
            ),
            salient_tokens_json_path=getattr(
                self.model.config, "capsule_designated_salient_tokens_json_path", None
            ),
            salient_positions_json_path=getattr(
                self.model.config, "capsule_designated_salient_positions_json_path", None
            ),
            salient_position_window_frac=(
                0.02
                if getattr(
                    self.model.config, "capsule_designated_salient_position_window_frac", None
                )
                is None
                else float(
                    getattr(self.model.config, "capsule_designated_salient_position_window_frac")
                )
            ),
            salient_position_random_seed=(
                None
                if getattr(
                    self.model.config, "capsule_designated_salient_position_random_seed", None
                )
                is None
                else int(
                    getattr(self.model.config, "capsule_designated_salient_position_random_seed")
                )
            ),
            content_tool_name=getattr(
                self.model.config,
                "capsule_designated_content_tool_name",
                False,
            ),
            compress_tool_description=bool(getattr(
                self.model.config, "capsule_designated_compress_tool_description", False
            )),
            compress_arg_description=bool(getattr(
                self.model.config,
                "capsule_designated_compress_arg_description",
                getattr(self.model.config, "capsule_designated_compress_tool_description", False),
            )),
            compress_tool_arg_types=bool(getattr(
                self.model.config, "capsule_designated_compress_tool_arg_types", False
            )),
            compress_tool_arg_required=bool(getattr(
                self.model.config, "capsule_designated_compress_tool_arg_required", False
            )),
            compress_tool_arg_constraints=bool(getattr(
                self.model.config, "capsule_designated_compress_tool_arg_constraints", False
            )),
            compress_tool_arg_extra_fields=bool(getattr(
                self.model.config, "capsule_designated_compress_tool_arg_extra_fields", False
            )),
            args_saliency=bool(getattr(self.model.config, "capsule_args_saliency", False)),
            args_saliency_path=getattr(self.model.config, "capsule_args_saliency_path", None),
            args_salience_window_frac=(
                0.02
                if getattr(self.model.config, "capsule_args_salience_window_frac", None) is None
                else float(getattr(self.model.config, "capsule_args_salience_window_frac"))
            ),
            args_salience_window_n=(
                None
                if getattr(self.model.config, "capsule_args_salience_window_n", None) is None
                else int(getattr(self.model.config, "capsule_args_salience_window_n"))
            ),
            existing_token_position=getattr(
                self.model.config, "capsule_existing_token_position", None
            ),
            include_reasoning=True,
        )
        assistant_infix = assistant_infix_before_reasoning(self.tokenizer)
        input_text = sharegpt_prompt + assistant_infix + REASONING_PART
        logger.debug(f"tools_start_idx: {tools_start_idx}, tools_end_idx: {tools_end_idx}")
        logger.debug(f"per_tool_boundaries: {per_tool_boundaries}")

        inputs = self.tokenizer(input_text, return_tensors="pt").to(device)
        batch_size = inputs["input_ids"].shape[0]

        tool_boundaries = torch.tensor([[tools_start_idx, tools_end_idx]], dtype=torch.long, device=device)
        if tool_boundaries.shape[0] < batch_size:
            padding = torch.full((batch_size - tool_boundaries.shape[0], 2), -1, dtype=torch.long, device=device)
            tool_boundaries = torch.cat([tool_boundaries, padding], dim=0)
        tool_boundaries = tool_boundaries[:batch_size]
        inputs["tool_boundaries"] = tool_boundaries
        # logger.debug(f"[CAPSULE] tool_boundaries: shape={tool_boundaries.shape}, values={tool_boundaries.tolist()}")

        if per_tool_boundaries:
            max_tools = len(per_tool_boundaries)
            per_tool_tensor = torch.full((batch_size, max_tools, 2), -1, dtype=torch.long, device=device)
            for t_idx, (t_start, t_end) in enumerate(per_tool_boundaries):
                per_tool_tensor[0, t_idx, 0] = t_start
                per_tool_tensor[0, t_idx, 1] = t_end
            inputs["per_tool_boundaries"] = per_tool_tensor
            # logger.debug(f"[CAPSULE] per_tool_boundaries: shape={per_tool_tensor.shape}")
            max_spans = max((len(row) for row in unmask_spans), default=1)
            max_spans = max(1, max_spans)
            unmask_tensor = torch.full(
                (batch_size, max_tools, max_spans, 2), -1, dtype=torch.long, device=device
            )
            for t_idx, spans in enumerate(unmask_spans):
                for s_idx, span in enumerate((spans or [])[:max_spans]):
                    if len(span) >= 2:
                        unmask_tensor[0, t_idx, s_idx, 0] = int(span[0])
                        unmask_tensor[0, t_idx, s_idx, 1] = int(span[1])
            inputs["per_tool_unmask_spans"] = unmask_tensor
        else:
            logger.debug("[CAPSULE] no per_tool_boundaries (no tools or parsing failed)")

        debug = False
        if debug and self.model_type == "capsule":
            try:
                debug_cache_parity(
                    inputs=inputs,
                    model=self.model,
                    tokenizer=self.tokenizer,
                    prompt=sharegpt_prompt,
                )
            except Exception as e:
                logger.warning(f"[CAPSULE][DEBUG] debug_compare failed (continuing with generate): {e}")

        return input_text, inputs

    def _reset_capsule_runtime_state_for_prefill(self) -> None:
        """Reset per-run capsule state on the inner Qwen model (safe before KV cache builds)."""
        inner = getattr(self.model, "model", None)
        if inner is None:
            return
        inner._last_capsule_indices = None
        inner._last_per_tool_boundaries = None
        inner.__dict__["_cached_position_ids"] = None

    @staticmethod
    def _tool_token_ids_cache_key(tool_ids_1d: list[int]) -> str:
        """Stable key for caching per-tool KV by token ids."""
        # Using sha1 for compactness; collisions are extremely unlikely.
        import hashlib

        b = (",".join(map(str, tool_ids_1d))).encode("utf-8")
        return hashlib.sha1(b).hexdigest()

    def cache_system_kv(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[Union[List[Dict[str, Any]], str]] = None,
    ) -> None:
        """Cache KV for the invariant system prefix (everything before tools)."""
        device = self._resolve_generation_device()
        _text, inputs = self.prepare_capsule_chat_inputs(messages, tools)
        input_ids = inputs["input_ids"].to(device)
        tb = inputs.get("tool_boundaries", None)
        if not isinstance(tb, torch.Tensor) or tb.numel() < 2:
            tools_start_idx = int(input_ids.shape[1])
        else:
            tools_start_idx = int(tb[0, 0].item())
            if tools_start_idx < 0:
                tools_start_idx = int(input_ids.shape[1])

        system_input_ids = input_ids[:, :tools_start_idx]
        # Cross-session hit: cache by exact system token ids.
        system_ids_1d = system_input_ids[0].detach().cpu().tolist()
        sys_key = self._hash_ids(system_ids_1d)
        sys_path = self._system_cache_path(sys_key)
        if os.path.exists(sys_path):
            try:
                loaded = torch.load(sys_path, map_location="cpu", weights_only=True)
                pkv = loaded.get("past_key_values", None) if isinstance(loaded, dict) else loaded
                meta = loaded.get("meta", None) if isinstance(loaded, dict) else None
                self._system_kv_cache = self._pkv_to_device(pkv, device)
                self._system_cache_meta = meta or {"seq_len": int(system_input_ids.shape[1]), "tools_start_idx": int(tools_start_idx), "cache_key": sys_key}
                logger.info(f"[cache_system_kv] disk cache hit key={sys_key} len={system_input_ids.shape[1]}")
                return
            except Exception as e:
                logger.error(f"[cache_system_kv] disk cache load failed, recomputing: {e}")

        logger.info(
            f"[cache_system_kv] caching system prefix: {system_input_ids.shape[1]} tokens "
            f"(up to tools_start_idx={tools_start_idx})"
        )

        self._reset_capsule_runtime_state_for_prefill()
        with torch.no_grad():
            # pure causal attention
            bsz = int(system_input_ids.shape[0])
            no_tools_tb = torch.full((bsz, 2), -1, dtype=torch.long, device=system_input_ids.device)
            outputs = self.model(
                input_ids=system_input_ids,
                use_cache=True,
                tool_boundaries=no_tools_tb,
                per_tool_boundaries=None,
                per_tool_unmask_spans=None,
            )

        self._system_kv_cache = self._pkv_to_legacy(outputs.past_key_values)
        self._system_cache_meta = {
            "seq_len": int(system_input_ids.shape[1]),
            "tools_start_idx": int(tools_start_idx),
            "cache_key": sys_key,
        }
        # Persist
        try:
            torch.save(
                {
                    "past_key_values": self._pkv_to_cpu(self._system_kv_cache),
                    "meta": dict(self._system_cache_meta),
                },
                sys_path,
            )
        except Exception as e:
            logger.warning(f"[cache_system_kv] failed to persist cache: {e}")

    def cache_tools_kv(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[Union[List[Dict[str, Any]], str]] = None,
    ) -> None:
        """Cache KV for the tools region.

        Two supported caching modes (both can use per-tool self-attention masks):

        1) ``capsule_position_per_tool_local_positions=False`` (e.g. config_10):
           **No position re-encoding**. Cache the contiguous `[system + tools]` prefix
           (possibly building on the cached system KV).

        2) ``capsule_position_per_tool_local_positions=True`` (e.g. config_11):
           **Per-tool local RoPE positions**. Cache each tool span independently as
           *tool-only* KV (conditioned on the cached system KV) so we can stitch tool KVs
           together later.
        """
        tools_str, device, inputs, input_ids, tools_start_idx, tools_end_idx = (
            self._cache_tools_kv_prepare(messages, tools)
        )
        if tools_str is None:
            return

        # If _cache_tools_kv_prepare loaded a contiguous tools cache from disk, it already
        # populated _tools_kv_cache/_tools_cache_meta and we can skip recomputation.
        if (
            getattr(self, "_tools_kv_cache", None) is not None
            and getattr(self, "_tools_cache_meta", None) is not None
            and isinstance(self._tools_kv_cache, (tuple, list))
            and self._tools_cache_meta.get("cache_key", None) is not None
            and not bool(getattr(self.model.config, "capsule_position_per_tool_local_positions", False))
        ):
            return

        per_tool = inputs.get("per_tool_boundaries", None)
        unmask = inputs.get("per_tool_unmask_spans", None)

        per_tool_local_positions = bool(
            getattr(self.model.config, "capsule_position_per_tool_local_positions", False)
        )
        per_tool_self_attention = bool(
            getattr(self.model.config, "capsule_position_per_tool_self_attention", False)
        )

        if per_tool_local_positions:
            logger.info("[cache_tools_kv] using per_tool_local_positions")
            self._cache_tools_kv_per_tool_local_positions(
                tools_str, device, input_ids, tools_start_idx, tools_end_idx, per_tool, unmask
            )
            return

        logger.info(
            "[cache_tools_kv] using contiguous tools cache "
            f"(per_tool_local_positions={per_tool_local_positions}, "
            f"per_tool_self_attention={per_tool_self_attention})"
        )
        if self._cache_tools_kv_system_accelerated(
            tools_str, device, input_ids, tools_start_idx, tools_end_idx, per_tool, unmask
        ):
            logger.info("[cache_tools_kv] using system_accelerated")
            return
        
        logger.info("[cache_tools_kv] using full_prefix")
        self._cache_tools_kv_full_prefix(
            tools_str, device, input_ids, tools_start_idx, tools_end_idx, per_tool, unmask
        )

    def _cache_tools_kv_prepare(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[Union[List[Dict[str, Any]], str]],
    ) -> tuple[
        str | None,
        torch.device | None,
        Dict[str, Any] | None,
        torch.Tensor | None,
        int | None,
        int | None,
    ]:
        tools_str = normalize_tools_for_sharegpt(tools)
        if not tools_str:
            self._tools_kv_cache = None
            self._tools_cache_meta = None
            return None, None, None, None, None, None

        tools_key = self._stable_str_key(tools_str)

        device = self._resolve_generation_device()
        _text, inputs = self.prepare_capsule_chat_inputs(messages, tools)
        input_ids = inputs["input_ids"].to(device)
        tb = inputs.get("tool_boundaries", None)
        if not isinstance(tb, torch.Tensor) or tb.numel() < 2:
            raise ValueError(
                "cache_tools_kv requires tool_boundaries from prepare_capsule_chat_inputs"
            )
        tools_start_idx = int(tb[0, 0].item())
        tools_end_idx = int(tb[0, 1].item())
        if tools_start_idx < 0 or tools_end_idx <= tools_start_idx:
            self._tools_kv_cache = None
            self._tools_cache_meta = None
            return None, None, None, None, None, None

        # Cross-session hit for contiguous tools cache (full prefix up to tools_end_idx).
        # This path is used when per_tool_local_positions is OFF.
        if not bool(getattr(self.model.config, "capsule_position_per_tool_local_positions", False)):
            try:
                import hashlib

                prefix_ids = input_ids[:, :tools_end_idx]
                prefix_ids_1d = prefix_ids[0].detach().cpu().tolist()
                fp = self._capsule_kv_expansion_fingerprint()
                cache_key = hashlib.sha1(
                    (",".join(map(str, prefix_ids_1d)) + "|" + fp).encode("utf-8")
                ).hexdigest()
                path = self._tools_cache_path(cache_key)
                if os.path.exists(path):
                    loaded = torch.load(path, map_location="cpu", weights_only=True)
                    pkv = loaded.get("past_key_values", None) if isinstance(loaded, dict) else loaded
                    meta = loaded.get("meta", None) if isinstance(loaded, dict) else None
                    if pkv is not None:
                        loaded_fp = meta.get("expansion_fingerprint", None) if isinstance(meta, dict) else None
                        if loaded_fp is not None and loaded_fp != fp:
                            logger.info(
                                "[cache_tools_kv] disk cache skipped: expansion_fingerprint mismatch"
                            )
                        else:
                            self._tools_kv_cache = self._pkv_to_device(pkv, device)
                            self._tools_cache_meta = meta if isinstance(meta, dict) else {}
                            self._tools_cache_meta.setdefault("tools_str_key", tools_key)
                            self._tools_cache_meta.setdefault("tools_start_idx", tools_start_idx)
                            self._tools_cache_meta.setdefault("tools_end_idx", tools_end_idx)
                            self._tools_cache_meta["cache_key"] = cache_key
                            self._tools_cache_meta.setdefault("expansion_fingerprint", fp)
                            logger.info(
                                f"[cache_tools_kv] disk cache hit key={cache_key} tools_end_idx={tools_end_idx}"
                            )
                            return tools_str, device, inputs, input_ids, tools_start_idx, tools_end_idx
            except Exception as e:
                logger.error(f"[cache_tools_kv] disk cache load failed (continuing): {e}")

        return tools_str, device, inputs, input_ids, tools_start_idx, tools_end_idx

    def _cache_tools_kv_per_tool_local_positions(
        self,
        tools_str: str,
        device: torch.device,
        input_ids: torch.Tensor,
        tools_start_idx: int,
        tools_end_idx: int,
        per_tool: torch.Tensor | None,
        unmask: torch.Tensor | None,
    ) -> None:
        if not bool(getattr(self.model.config, "capsule_position_per_tool_local_positions", False)):
            raise ValueError(
                "_cache_tools_kv_per_tool_local_positions called but "
                "capsule_position_per_tool_local_positions=False"
            )
        if not isinstance(per_tool, torch.Tensor) or per_tool.dim() != 3:
            raise ValueError(
                "per-tool local positions require per_tool_boundaries tensor from prepare_capsule_chat_inputs"
            )
        spans: list[tuple[int, int]] = []
        max_tools = per_tool.shape[1]
        for t_idx in range(max_tools):
            s = int(per_tool[0, t_idx, 0].item())
            e = int(per_tool[0, t_idx, 1].item())
            if s >= 0 and e > s:
                spans.append((s, e))
        if not spans:
            self._tools_kv_cache = None
            self._tools_cache_meta = None
            return

        kv_list = []
        meta_list: list[dict] = []
        hits = 0
        misses = 0
        mem_hits = 0
        disk_hits = 0
        hit_decoded_snippets: list[str] = []
        # [system] + [tool]
        system_kv = getattr(self, "_system_kv_cache", None)
        sys_meta = getattr(self, "_system_cache_meta", None) or {}
        system_cache_key = sys_meta.get("cache_key", None)
        if system_kv is None or system_cache_key is None:
            raise ValueError(
                "per_tool_local_positions caching requires system KV; call cache_system_kv first"
            )
        try:
            system_len = int(system_kv[0][0].shape[-2])
        except Exception as e:
            raise ValueError(f"could not infer system_len from system_kv: {e}")

        cur_tools = 0
        for t_idx, (s, e) in enumerate(spans):
            tool_span_ids = input_ids[:, s:e]
            tool_len = int(e - s)
            tool_ids_1d = tool_span_ids[0].detach().cpu().tolist()

            def _decode_tool_hit_snippet() -> str:
                try:
                    t = self.tokenizer.decode(tool_ids_1d, skip_special_tokens=False)
                except Exception:
                    return "<decode failed>"
                return t if len(t) <= 480 else t[:480] + "..."

            capsule_idx_tool = None
            # Two coordinate systems:
            # - orig_*: training / tokenizer indices on the full prompt ([system] + [tools] + ...)
            # - packed_*: indices in the stitched cached KV layout ([system_kv] + concat(tools))
            orig_start = int(s)
            orig_end = int(e)
            packed_start = int(system_len + cur_tools)
            unmask_spans_orig = None
            if isinstance(unmask, torch.Tensor) and unmask.dim() == 4:
                # Store original spans as-is (orig coordinates).
                unmask_spans_orig = unmask[0, t_idx].detach().to("cpu")
            # Key by (system_cache_key, tool_token_ids) to avoid cross-system reuse
            # while still allowing one system message to pair with many tools.
            tool_key = self._tool_token_ids_cache_key(tool_ids_1d)
            import hashlib

            fp = self._capsule_kv_expansion_fingerprint()
            cache_key = hashlib.sha1(
                f"{system_cache_key}|{tool_key}|{fp}".encode("utf-8")
            ).hexdigest()

            # Defensive: external evaluators may set this attribute to None during cleanup.
            if not isinstance(getattr(self, "_per_tool_kv_cache", None), dict):
                self._per_tool_kv_cache = {}
            cached = self._per_tool_kv_cache.get(cache_key, None)
            kv_tool_len: int
            if cached is not None and isinstance(cached, dict) and "pkv" in cached:
                logger.info(f"[cache_tools_kv] per_tool_local_positions mem hit key={cache_key}")
                hits += 1
                mem_hits += 1
                hit_decoded_snippets.append(_decode_tool_hit_snippet())
                kv_list.append(cached["pkv"])
                capsule_idx_tool = cached.get("capsule_indices_tool", None)
                if unmask_spans_orig is None:
                    unmask_spans_orig = cached.get("unmask_spans_orig", None)
                kv_tool_len = int(cached.get("kv_tool_len", cached.get("tool_len", tool_len)))
            else:
                # Try disk cache first
                disk_hit = False
                disk_kv_len = tool_len
                tool_path = self._tool_cache_path(cache_key)
                if os.path.exists(tool_path):
                    try:
                        loaded = torch.load(tool_path, map_location="cpu", weights_only=True)
                        pkv = loaded.get("past_key_values", None) if isinstance(loaded, dict) else loaded
                        if isinstance(loaded, dict):
                            loaded_sys_key = loaded.get("system_cache_key", None)
                            loaded_tool_len = int(loaded.get("tool_len", tool_len))
                            loaded_kv_len = int(loaded.get("kv_tool_len", loaded_tool_len))
                            if loaded_sys_key == system_cache_key and loaded_tool_len == tool_len:
                                capsule_idx_tool = loaded.get("capsule_indices_tool", None)
                                if unmask_spans_orig is None:
                                    unmask_spans_orig = loaded.get("unmask_spans_orig", None)
                                self._per_tool_kv_cache[cache_key] = {
                                    "pkv": pkv,
                                    "tool_len": loaded_tool_len,
                                    "kv_tool_len": loaded_kv_len,
                                    "system_cache_key": loaded_sys_key,
                                    "capsule_indices_tool": capsule_idx_tool,
                                    "unmask_spans_orig": unmask_spans_orig,
                                }
                                kv_list.append(pkv)
                                hits += 1
                                disk_hits += 1
                                hit_decoded_snippets.append(_decode_tool_hit_snippet())
                                disk_hit = True
                                disk_kv_len = loaded_kv_len
                                logger.info(
                                    f"[cache_tools_kv] per_tool_local_positions disk hit key={cache_key}"
                                )
                            else:
                                logger.info(
                                    "[cache_tools_kv] per_tool_local_positions disk cache mismatch "
                                    f"key={cache_key} loaded_sys_key={loaded_sys_key} "
                                    f"loaded_tool_len={loaded_tool_len} system_cache_key={system_cache_key} tool_len={tool_len}"
                                )
                        else:
                            # Backward compatibility: older cache blobs without metadata.
                            # Treat as a miss to avoid incorrect reuse across prefixes.
                            logger.info(
                                f"[cache_tools_kv] per_tool_local_positions legacy disk blob ignored key={cache_key}"
                            )
                    except Exception as e:
                        logger.warning(f"[kv_cache] tool disk load failed key={cache_key}: {e}")
                if disk_hit:
                    _p1 = int(packed_start + disk_kv_len)
                    meta_list.append(
                        {
                            "tool_idx": t_idx,
                            "orig_start": orig_start,
                            "orig_end": orig_end,
                            "tool_len": tool_len,
                            "kv_tool_len": disk_kv_len,
                            "packed_start": packed_start,
                            "packed_end": _p1,
                            "system_cache_key": system_cache_key,
                            "cache_key": cache_key,
                            "capsule_indices_tool": capsule_idx_tool,
                            "unmask_spans_orig": unmask_spans_orig,
                        }
                    )
                    cur_tools += disk_kv_len
                    continue

                misses += 1
                # With past_key_values=system_kv, the input_ids we pass are tool-only,
                # but boundaries must be expressed in global indices of the full
                # (past_kv + current) sequence so the model can remap positions.
                tool_ids = tool_span_ids
                local_tb = torch.tensor(
                    [[system_len, system_len + tool_len]], dtype=torch.long, device=device
                )
                local_ptb = torch.tensor(
                    [[[system_len, system_len + tool_len]]], dtype=torch.long, device=device
                )
                # Unmask endpoints use the same fused half-open range as ``local_tb`` /
                # ``local_ptb``: token `i` in the tool maps to global index `system_len + (i - s)`.
                # ``_expand_capsule_tokens`` applies the ``- past_kv_len`` segment-local shift;
                # ``_get_position_ids`` (compression path) keeps **global** ``per_tool_unmask_spans``.
                local_unmask = None
                if isinstance(unmask, torch.Tensor) and unmask.dim() == 4:
                    local_unmask = unmask[:, t_idx : t_idx + 1, :, :].to(device=device).clone()
                    reb = system_len - s
                    m = local_unmask >= 0
                    local_unmask[m] = local_unmask[m] + reb

                self._reset_capsule_runtime_state_for_prefill()
                with torch.no_grad():
                    out = self.model(
                        input_ids=tool_ids,
                        past_key_values=system_kv,
                        tool_boundaries=local_tb,
                        per_tool_boundaries=local_ptb,
                        per_tool_unmask_spans=local_unmask,
                        use_cache=True,
                        force_capsule_expansion=True,
                    )
                full_pkv = self._pkv_to_legacy(out.past_key_values)
                kv_tool_len = int(full_pkv[0][0].shape[-2]) - system_len
                inner = getattr(self.model, "model", None)
                try:
                    seg_caps = (
                        inner._last_capsule_indices
                        if inner is not None
                        and getattr(inner, "_last_capsule_indices", None) is not None
                        else None
                    )
                    if isinstance(seg_caps, torch.Tensor) and seg_caps.dim() == 2:
                        if int(seg_caps.shape[1]) >= system_len + kv_tool_len:
                            capsule_idx_tool = seg_caps[:, system_len : system_len + kv_tool_len].detach().to(
                                "cpu"
                            )
                        else:
                            capsule_idx_tool = seg_caps[:, -kv_tool_len:].detach().to("cpu")
                except Exception:
                    capsule_idx_tool = None
                # full_pkv contains system+tool; keep only tool slice along seq dim (dim=2)
                pkv_layers = []
                for layer in full_pkv:
                    if not isinstance(layer, (tuple, list)) or len(layer) < 2:
                        pkv_layers.append(layer)
                        continue
                    k, v = layer[0], layer[1]
                    if isinstance(k, torch.Tensor) and k.dim() >= 3:
                        k = k[:, :, -kv_tool_len:, :]
                    if isinstance(v, torch.Tensor) and v.dim() >= 3:
                        v = v[:, :, -kv_tool_len:, :]
                    pkv_layers.append((k, v))
                pkv = tuple(pkv_layers)

                self._per_tool_kv_cache[cache_key] = {
                    "pkv": pkv,
                    "tool_len": tool_len,
                    "kv_tool_len": kv_tool_len,
                    "system_cache_key": system_cache_key,
                    "capsule_indices_tool": capsule_idx_tool,
                    "unmask_spans_orig": unmask_spans_orig,
                }
                kv_list.append(pkv)
                # Persist per-tool pkv
                try:
                    torch.save(
                        {
                            "past_key_values": self._pkv_to_cpu(pkv),
                            "tool_len": tool_len,
                            "kv_tool_len": kv_tool_len,
                            "system_cache_key": system_cache_key,
                            "capsule_indices_tool": capsule_idx_tool,
                            "unmask_spans_orig": unmask_spans_orig,
                            "expansion_fingerprint": fp,
                        },
                        tool_path,
                    )
                    self._per_tool_kv_index[cache_key] = {"tool_len": tool_len, "kv_tool_len": kv_tool_len}
                    self._save_persistent_tool_kv_index()
                except Exception as e:
                    logger.warning(f"[kv_cache] failed to persist tool cache key={cache_key}: {e}")

            packed_end = int(packed_start + kv_tool_len)
            meta_list.append(
                {
                    "tool_idx": t_idx,
                    "orig_start": orig_start,
                    "orig_end": orig_end,
                    "tool_len": tool_len,
                    "kv_tool_len": kv_tool_len,
                    "packed_start": packed_start,
                    "packed_end": packed_end,
                    "system_cache_key": system_cache_key,
                    "cache_key": cache_key,
                    # Optional; used to reconstruct capsule pruning/masks during cached generation.
                    "capsule_indices_tool": capsule_idx_tool,
                    # Optional; used to reconstruct unmask spans during cached generation.
                    "unmask_spans_orig": unmask_spans_orig,
                }
            )
            cur_tools += kv_tool_len

        self._tools_kv_cache = kv_list
        self._tools_cache_meta = {
            "mode": "per_tool_local_positions",
            "tools_str_key": self._stable_str_key(tools_str),
            "tools_start_idx": tools_start_idx,
            "tools_end_idx": tools_end_idx,
            "per_tool_spans": spans,
            "per_tool": meta_list,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_mem_hits": mem_hits,
            "cache_disk_hits": disk_hits,
        }
        _summary = (
            f"[cache_tools_kv] per_tool_local_positions: tools={len(kv_list)} hits={hits} "
            f"(mem={mem_hits} disk={disk_hits}) misses={misses}"
        )
        if hit_decoded_snippets:
            _joined = " | ".join(hit_decoded_snippets)
            if len(_joined) > 3000:
                _joined = _joined[:3000] + "..."
            _summary += f" hit_decoded={_joined!r}"
        logger.info(_summary)

    def _cache_tools_kv_system_accelerated(
        self,
        tools_str: str,
        device: torch.device,
        input_ids: torch.Tensor,
        tools_start_idx: int,
        tools_end_idx: int,
        per_tool: torch.Tensor | None,
        unmask: torch.Tensor | None,
    ) -> bool:
        system_cached = (
            getattr(self, "_system_kv_cache", None) is not None
            and getattr(self, "_system_cache_meta", None) is not None
            and int(self._system_cache_meta.get("seq_len", -1)) == tools_start_idx
        )
        if not system_cached:
            return False

        per_tool_local_positions = bool(
            getattr(self.model.config, "capsule_position_per_tool_local_positions", False)
        )
        tools_input_ids = input_ids[:, tools_start_idx:tools_end_idx]
        tools_len = int(tools_end_idx - tools_start_idx)
        adj_per_tool = None
        adj_unmask = None
        if per_tool_local_positions:
            adj_tool_boundaries = torch.tensor([[0, tools_len]], dtype=torch.long, device=device)
            if isinstance(per_tool, torch.Tensor):
                adj_per_tool = per_tool.clone()
                valid = adj_per_tool >= 0
                adj_per_tool[valid] -= tools_start_idx
            if isinstance(unmask, torch.Tensor):
                adj_unmask = unmask.clone()
                valid = adj_unmask >= 0
                adj_unmask[valid] -= tools_start_idx
        else:
            adj_tool_boundaries = torch.tensor([[tools_start_idx, tools_end_idx]], dtype=torch.long, device=device)
            if isinstance(per_tool, torch.Tensor):
                adj_per_tool = per_tool.clone()
            if isinstance(unmask, torch.Tensor):
                adj_unmask = unmask.clone()

        logger.info(
            f"[cache_tools_kv] building on system cache ({tools_start_idx} tokens), "
            f"processing {tools_len} tools tokens"
        )

        # NOTE: Do not deepcopy past_key_values.
        # A deepcopy will duplicate *all* KV tensors on GPU and can immediately OOM.
        # The model treats past_key_values as read-only input; reuse the cached object.
        system_kv = self._system_kv_cache
        self._reset_capsule_runtime_state_for_prefill()
        with torch.no_grad():
            outputs = self.model(
                input_ids=tools_input_ids,
                past_key_values=system_kv,
                tool_boundaries=adj_tool_boundaries,
                per_tool_boundaries=adj_per_tool,
                per_tool_unmask_spans=adj_unmask,
                use_cache=True,
                force_capsule_expansion=True,
            )

        inner = getattr(self.model, "model", None)
        expanded_capsule_indices = (
            inner._last_capsule_indices.detach().to("cpu").clone()
            if inner is not None and getattr(inner, "_last_capsule_indices", None) is not None
            else None
        )
        expanded_seq_len = (
            int(expanded_capsule_indices.shape[1])
            if isinstance(expanded_capsule_indices, torch.Tensor)
            else tools_start_idx + tools_len
        )
        expanded_per_tool = (
            getattr(inner, "_last_per_tool_boundaries", None) if inner is not None else None
        )
        if isinstance(expanded_per_tool, torch.Tensor):
            expanded_per_tool = expanded_per_tool.detach().to("cpu").clone()

        expanded_tool_boundaries = torch.tensor(
            [[tools_start_idx, expanded_seq_len]], dtype=torch.long, device=device
        )
        fp = self._capsule_kv_expansion_fingerprint()

        self._tools_kv_cache = self._pkv_to_legacy(outputs.past_key_values)
        logger.info(f"line 1915 expanded_per_tool: {expanded_per_tool}")
        logger.info(f"line 1915 expanded_tool_boundaries:{expanded_tool_boundaries}")
        self._tools_cache_meta = {
            "expanded_seq_len": expanded_seq_len,
            "capsule_indices": expanded_capsule_indices,
            "tool_boundaries": expanded_tool_boundaries,
            "per_tool_boundaries": expanded_per_tool,
            "per_tool_unmask_spans": unmask.detach().to("cpu").clone() if isinstance(unmask, torch.Tensor) else None,
            "tools_start_idx": tools_start_idx,
            "tools_end_idx": tools_end_idx,
            "tools_str_key": self._stable_str_key(tools_str),
            "expansion_fingerprint": fp,
        }
        # Persist contiguous tools cache for cross-session reuse.
        try:
            import hashlib

            prefix_ids_1d = input_ids[0, :tools_end_idx].detach().cpu().tolist()
            cache_key = hashlib.sha1(
                (",".join(map(str, prefix_ids_1d)) + "|" + fp).encode("utf-8")
            ).hexdigest()
            torch.save(
                {"past_key_values": self._tools_kv_cache, "meta": dict(self._tools_cache_meta)},
                self._tools_cache_path(cache_key),
            )
            self._tools_cache_meta["cache_key"] = cache_key
        except Exception as e:
            logger.warning(f"[cache_tools_kv] failed to persist tools cache: {e}")
        ############ DEBUG ############
        _ci = self._tools_cache_meta.get("capsule_indices")
        _pt = self._tools_cache_meta.get("per_tool_boundaries")
        _um = self._tools_cache_meta.get("per_tool_unmask_spans")

        def _dec_slice(row: torch.Tensor, start: int, end: int, *, max_chars: int) -> str:
            if end <= start or start < 0:
                return ""
            try:
                t = self.tokenizer.decode(
                    row[start:end].detach().cpu().tolist(), skip_special_tokens=False
                )
                return (t[:max_chars] + "...") if len(t) > max_chars else t
            except Exception as ex:
                return f"<decode failed: {ex}>"

        row0 = input_ids[0]
        seq_len = int(row0.shape[0])
        te = int(tools_end_idx)
        _max_preview = 2400
        # ids[0:tools_end_idx) == system prefix + tools JSON (same span as disk cache_key hash).
        cached_prefix_txt = _dec_slice(row0, 0, te, max_chars=_max_preview)
        tools_only_txt = _dec_slice(row0, int(tools_start_idx), te, max_chars=_max_preview)
        suffix_txt = _dec_slice(row0, te, seq_len, max_chars=_max_preview) if te < seq_len else ""
        lo_s, lo_e = -1, -1
        if isinstance(per_tool, torch.Tensor) and per_tool.dim() >= 2:
            pr = per_tool[0].detach().cpu()
            for t_i in range(pr.shape[0]):
                s_i, e_i = int(pr[t_i, 0].item()), int(pr[t_i, 1].item())
                if s_i >= 0 and e_i > s_i:
                    lo_s, lo_e = s_i, e_i
        last_tool_orig_txt = _dec_slice(row0, lo_s, lo_e, max_chars=1200) if lo_s >= 0 else ""
        lx_s, lx_e = -1, -1
        if isinstance(_pt, torch.Tensor) and _pt.dim() >= 2:
            xr = _pt[0].detach().cpu()
            for t_i in range(xr.shape[0]):
                s_i, e_i = int(xr[t_i, 0].item()), int(xr[t_i, 1].item())
                if s_i >= 0 and e_i > s_i:
                    lx_s, lx_e = s_i, e_i

        logger.info(
            "[cache_tools_kv] system_accelerated cached parts: "
            f"tools_span=[{tools_start_idx},{tools_end_idx}) expanded_seq_len={self._tools_cache_meta['expanded_seq_len']} "
            f"capsule_indices={None if _ci is None else tuple(_ci.shape)} "
            f"per_tool_boundaries={None if _pt is None else tuple(_pt.shape)} "
            f"per_tool_unmask_spans={None if _um is None else tuple(_um.shape)} "
            f"last_tool_boundary_orig=[{lo_s},{lo_e}) last_tool_boundary_expanded_kv=[{lx_s},{lx_e}) "
            f"cache_key={self._tools_cache_meta.get('cache_key')!r} fp={self._tools_cache_meta.get('expansion_fingerprint')!r}\n"
            f"cached_prefix_decoded (system+tools, [0,{te}))={cached_prefix_txt!r}\n"
            f"tools_region_decoded ([{int(tools_start_idx)},{te}))={tools_only_txt!r}\n"
            f"suffix_decoded ([{te},{seq_len}))={suffix_txt!r}\n"
            f"last_tool_orig_decoded={last_tool_orig_txt!r}"
        )
        return True

    def _cache_tools_kv_full_prefix(
        self,
        tools_str: str,
        device: torch.device,
        input_ids: torch.Tensor,
        tools_start_idx: int,
        tools_end_idx: int,
        per_tool: torch.Tensor | None,
        unmask: torch.Tensor | None,
    ) -> None:
        prefix_input_ids = input_ids[:, :tools_end_idx]
        tool_boundaries = torch.tensor([[tools_start_idx, tools_end_idx]], dtype=torch.long, device=device)
        self._reset_capsule_runtime_state_for_prefill()
        with torch.no_grad():
            outputs = self.model(
                input_ids=prefix_input_ids,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=per_tool,
                per_tool_unmask_spans=unmask,
                use_cache=True,
                force_capsule_expansion=True,
            )
        inner = getattr(self.model, "model", None)
        expanded_capsule_indices = (
            inner._last_capsule_indices.detach().to("cpu").clone()
            if inner is not None and getattr(inner, "_last_capsule_indices", None) is not None
            else None
        )
        expanded_seq_len = (
            int(expanded_capsule_indices.shape[1])
            if isinstance(expanded_capsule_indices, torch.Tensor)
            else int(prefix_input_ids.shape[1])
        )
        expanded_per_tool = getattr(inner, "_last_per_tool_boundaries", None) if inner is not None else None
        if isinstance(expanded_per_tool, torch.Tensor):
            expanded_per_tool = expanded_per_tool.detach().to("cpu").clone()
        expanded_tool_boundaries = torch.tensor(
            [[tools_start_idx, expanded_seq_len]], dtype=torch.long, device=device
        )
        fp = self._capsule_kv_expansion_fingerprint()
        self._tools_kv_cache = self._pkv_to_legacy(outputs.past_key_values)
        self._tools_cache_meta = {
            "expanded_seq_len": expanded_seq_len,
            "capsule_indices": expanded_capsule_indices,
            "tool_boundaries": expanded_tool_boundaries,
            "per_tool_boundaries": expanded_per_tool,
            "per_tool_unmask_spans": unmask.detach().to("cpu").clone() if isinstance(unmask, torch.Tensor) else None,
            "tools_start_idx": tools_start_idx,
            "tools_end_idx": tools_end_idx,
            "tools_str_key": self._stable_str_key(tools_str),
            "expansion_fingerprint": fp,
        }
        try:
            import hashlib

            prefix_ids_1d = prefix_input_ids[0].detach().cpu().tolist()
            cache_key = hashlib.sha1(
                (",".join(map(str, prefix_ids_1d)) + "|" + fp).encode("utf-8")
            ).hexdigest()
            torch.save(
                {"past_key_values": self._tools_kv_cache, "meta": dict(self._tools_cache_meta)},
                self._tools_cache_path(cache_key),
            )
            self._tools_cache_meta["cache_key"] = cache_key
        except Exception as e:
            logger.warning(f"[cache_tools_kv] failed to persist tools cache: {e}")

    def generate_capsule_completion(
        self,
        inputs: Dict[str, Any],
        use_cached_kv: bool = False,
        *,
        return_metrics: bool = False,
        enable_ttft: bool = True,
        **kwargs,
    ) -> Union[str, Dict[str, Any]]:
        """Run ``model.generate`` on a batch from :meth:`prepare_capsule_chat_inputs`.

        For capsule models with ``capsule_position_per_tool_local_positions=True``, prefer
        ``use_cached_kv=True`` after :meth:`cache_tools_kv` so decode matches the stitched
        per-tool KV path (see :meth:`chat`).
        """
        do_viz_kv = bool(kwargs.pop("visualize_kv_cache", getattr(self, "visualize_kv_cache", False)))
        model_kwargs: Dict[str, Any] = {}


        def _default_max_new_tokens() -> int:
            import os as _os

            for _key in ("EVAL_MAX_NEW_TOKENS", "CAPSULE_MAX_NEW_TOKENS"):
                _v = _os.environ.get(_key)
                if _v is not None and str(_v).strip() != "":
                    try:
                        return int(str(_v).strip())
                    except ValueError:
                        pass
            return 512

        max_new_tokens = kwargs.get(
            "max_tokens",
            kwargs.get("max_new_tokens", _default_max_new_tokens()),
        )
        logger.info(
            f"[CAPSULE] decode budget max_new_tokens={max_new_tokens} (override via chat max_tokens / max_new_tokens or env EVAL_MAX_NEW_TOKENS)"
        )
        temperature = kwargs.get("temperature", 0.0)
        top_p = kwargs.get("top_p", 1.0)

        gen_in = dict(inputs)
        stopping_criteria = None
        ttft_recorder = None
        start_wall_time = 0.0
        start_cuda_time = None
        end_cuda_time = None
        if return_metrics:
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            start_wall_time = time.time()
            if enable_ttft:
                ttft_recorder = TTFTStoppingCriteria(start_wall_time)
                stopping_criteria = StoppingCriteriaList([ttft_recorder])

            if self.device == "cuda" and torch.cuda.is_available():
                start_cuda_time = torch.cuda.Event(enable_timing=True)
                end_cuda_time = torch.cuda.Event(enable_timing=True)
                start_cuda_time.record()

        with torch.no_grad():
            if use_cached_kv:
                logger.info(f"[CAPSULE] generate_capsule_completion_cached use_cached_kv")
                return self._generate_capsule_completion_cached(
                    inputs=inputs,
                    max_new_tokens=max_new_tokens,
                    stopping_criteria=stopping_criteria,
                    start_wall_time=start_wall_time,
                    start_cuda_time=start_cuda_time,
                    end_cuda_time=end_cuda_time,
                    return_metrics=return_metrics,
                    visualize_kv_cache=do_viz_kv,
                )

            logger.info(f"[CAPSULE] generate_capsule_completion_full_prefill")
            return self._generate_capsule_completion_full_prefill(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                model_kwargs=model_kwargs,
                stopping_criteria=stopping_criteria,
                start_wall_time=start_wall_time,
                start_cuda_time=start_cuda_time,
                end_cuda_time=end_cuda_time,
                return_metrics=return_metrics,
            )

    def _maybe_visualize_kv_keep_mask(self, *, enabled: bool) -> None:
        """Debug-only: visualize the most recently computed KV keep mask (if any)."""
        if not enabled:
            return
        try:
            from capsule.src.model_utils.visualization_utils import (
                log_kv_cache_pruning_diagnostics,
            )

            log_kv_cache_pruning_diagnostics(
                self.model.model,
                save_path=None,
                tokenizer=self.tokenizer,
            )
        except Exception as e:
            logger.warning("[CAPSULE] KV cache pruning visualization failed: %s", e)

    def _generate_capsule_completion_cached(
        self,
        *,
        inputs: Dict[str, Any],
        max_new_tokens: int,
        stopping_criteria,
        start_wall_time: float,
        start_cuda_time,
        end_cuda_time,
        return_metrics: bool,
        visualize_kv_cache: bool,
    ) -> Union[str, Dict[str, Any]]:
        # Cached path: only process suffix (non-tools) tokens.
        meta = self._tools_cache_meta
        if meta is None:
            raise ValueError("use_cached_kv=True but no _tools_cache_meta present")

        mode = meta.get("mode", "contiguous")
        if mode == "per_tool_local_positions":
            return self._generate_capsule_completion_cached_per_tool_local_positions(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                stopping_criteria=stopping_criteria,
                start_wall_time=start_wall_time,
                start_cuda_time=start_cuda_time,
                end_cuda_time=end_cuda_time,
                return_metrics=return_metrics,
                visualize_kv_cache=visualize_kv_cache,
            )

        cached_tools_end = int(meta["tools_end_idx"])
        suffix_input_ids = inputs["input_ids"][:, cached_tools_end:]
        suffix_seq_len = int(suffix_input_ids.shape[1])
        device = suffix_input_ids.device
        logical_expanded_len = int(meta["expanded_seq_len"])
        
        if self._compression_enabled():
            cached_kv, decode_meta = self._prune_cached_kv_with_inference_keep_mask(
                cached_kv=self._tools_kv_cache,
                capsule_indices=meta.get("capsule_indices"),
                tool_boundaries=meta.get("tool_boundaries"),
                per_tool_boundaries=meta.get("per_tool_boundaries"),
                per_tool_unmask_spans=meta.get("per_tool_unmask_spans"),
                device=device,
                expanded_seq_len=logical_expanded_len,
                visualize_kv_cache=visualize_kv_cache,
            )
            decode_meta = {**meta, **decode_meta}
        else:
            cached_kv = self._tools_kv_cache
            decode_meta = meta
        decode_meta = {**meta, **decode_meta}
        cached_kv_len = int(cached_kv[0][0].shape[2])

        logger.info(
            f"[CAPSULE][cached] using pre-cached tools KV "
            f"(cached_kv_tokens={cached_kv_len}, logical_expanded_len={logical_expanded_len}, "
            f"suffix={suffix_seq_len})"
        )

        generated_ids, decode_cuda_wall_time = self._generate_with_cached_kv(
            suffix_input_ids=suffix_input_ids,
            cached_kv=cached_kv,
            meta=decode_meta,
            max_new_tokens=max_new_tokens,
            stopping_criteria=stopping_criteria,
            query_position_start=logical_expanded_len,
        )
        end_wall_time = time.time()

        total_kv_len = cached_kv_len + suffix_seq_len
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        logger.info(f"[CAPSULE][cached] Generated text: {generated_text}")
        logger.debug(f"[CAPSULE][cached] Generated {len(generated_ids)} tokens")

        if not return_metrics:
            return generated_text

        total_wall_time = end_wall_time - start_wall_time
        # CUDA wall time is decode-only for cached generation.
        cuda_wall_time = float(decode_cuda_wall_time)

        ttft = -1.0
        if (
            stopping_criteria is not None
            and hasattr(stopping_criteria[0], "first_token_time")
            and stopping_criteria[0].first_token_time is not None
        ):
            ttft = stopping_criteria[0].first_token_time - start_wall_time

        output_seq_len = int(len(generated_ids))
        prefill_flops = estimate_flops_with_cache(
            self.model.config,
            query_seq_len=suffix_seq_len,
            kv_seq_len=total_kv_len,
            prefill=True,
        )
        decode_flops = sum(
            estimate_flops(self.model.config, total_kv_len + i)
            for i in range(1, output_seq_len + 1)
        )
        total_flops = prefill_flops + decode_flops
        performance_metrics = {
            "total_wall_time": total_wall_time,
            "ttft": ttft,
            "prefill_flops": prefill_flops,
            "decode_flops": decode_flops,
            "flops": total_flops,
            "cuda_wall_time": cuda_wall_time,
            "input_tokens": suffix_seq_len,
            "output_tokens": output_seq_len,
            "cached_kv_tokens": cached_kv_len,
        }
        return {"content": generated_text, "performance_metrics": performance_metrics}

    def _generate_capsule_completion_cached_per_tool_local_positions(
        self,
        *,
        inputs: Dict[str, Any],
        max_new_tokens: int,
        stopping_criteria,
        start_wall_time: float,
        start_cuda_time,
        end_cuda_time,
        return_metrics: bool,
        visualize_kv_cache: bool,
    ) -> Union[str, Dict[str, Any]]:
        """Cached generation for per-tool local positions (experimental).

        Uses a per-tool KV cache keyed by tool token ids. For the current request,
        we stitch the per-tool KVs (in tool-list order) into one contiguous KV cache
        and construct matching local tool boundaries for mask generation.
        """
        meta = self._tools_cache_meta
        kv_list = self._tools_kv_cache
        if not isinstance(kv_list, list) or not kv_list:
            raise ValueError("per_tool_local_positions requires _tools_kv_cache as a non-empty list")
        per_tool_meta = meta.get("per_tool", [])
        if not per_tool_meta:
            raise ValueError("per_tool_local_positions meta missing per_tool list")

        # Diagnostics: show tool spans, cache keys, and readable tool text.
        if os.environ.get("CAPSULE_DEBUG_PERTOOL_CACHE", "0") == "1":
            try:
                flag_iso = bool(getattr(self.model.config, "capsule_position_per_tool_self_attention", False))
                logger.warning(
                    f"[pertool_cache_debug] per_tool_local_positions=True per_tool_self_attention={flag_iso} "
                    "(stitched-KV is only meaningful if cross-tool attention is blocked)",
                )
                ids = inputs["input_ids"][0].detach().cpu().tolist()
                cached_tools_end = int(meta["tools_end_idx"])
                logger.warning(
                    f"[pertool_cache_debug] tools_end_idx={cached_tools_end} total_input_len={len(ids)}"
                )
                for i, m in enumerate(per_tool_meta[:16]):
                    span = (
                        (m.get("orig_start", None), m.get("orig_end", None))
                        if m.get("orig_start", None) is not None and m.get("orig_end", None) is not None
                        else None
                    )
                    ck = m.get("cache_key", None)
                    tl = m.get("tool_len", None)
                    if isinstance(span, (tuple, list)) and len(span) >= 2:
                        s, e = int(span[0]), int(span[1])
                        tok = ids[s:e]
                        txt = self.tokenizer.decode(tok, skip_special_tokens=False)
                        logger.warning(
                            f"[pertool_cache_debug] tool[{i}] span=[{s},{e}) len={tl} key={ck} text={txt}"
                        )
            except Exception as e:
                logger.warning(f"[pertool_cache_debug] failed: {e}")

        # Stitch per-tool caches into a single past_key_values by concatenating seq dim.
        stitched_tools = self._stitch_past_key_values_list(kv_list)
        total_tools_len = int(sum(int(m.get("tool_len", 0)) for m in per_tool_meta))
        if total_tools_len <= 0:
            raise ValueError("per_tool_local_positions total_tools_len invalid")

        # Prepend system KV so cached run matches full prompt KV layout.
        system_kv = getattr(self, "_system_kv_cache", None)
        if system_kv is None:
            raise ValueError(
                "per_tool_local_positions cached generation requires system KV; call cache_system_kv first"
            )
        try:
            system_len = int(system_kv[0][0].shape[-2])
        except Exception as e:
            raise ValueError(f"could not infer system_len from system_kv: {e}")

        stitched = self._concat_past_key_values(system_kv, stitched_tools)

        # Build per-tool boundaries on the full (system + tools) sequence.
        bsz = int(inputs["input_ids"].shape[0])
        device = inputs["input_ids"].device
        spans = []
        cur = 0
        for m in per_tool_meta:
            tl = int(m.get("tool_len", 0))
            if tl <= 0:
                continue
            spans.append((cur, cur + tl))
            cur += tl
        max_tools = max(1, len(spans))
        ptb = torch.full((bsz, max_tools, 2), -1, dtype=torch.long, device=device)
        for i, (s, e) in enumerate(spans):
            ptb[:, i, 0] = int(system_len + s)
            ptb[:, i, 1] = int(system_len + e)

        tool_boundaries = torch.tensor(
            [[system_len, system_len + total_tools_len]], dtype=torch.long, device=device
        )
        if tool_boundaries.shape[0] < bsz:
            pad = torch.full((bsz - tool_boundaries.shape[0], 2), -1, dtype=torch.long, device=device)
            tool_boundaries = torch.cat([tool_boundaries, pad], dim=0)
        tool_boundaries = tool_boundaries[:bsz]

        # Suffix tokens: everything after the original tools_end_idx.
        cached_tools_end = int(meta["tools_end_idx"])
        suffix_input_ids = inputs["input_ids"][:, cached_tools_end:]
        suffix_seq_len = int(suffix_input_ids.shape[1])

        if os.environ.get("CAPSULE_DEBUG_PERTOOL_CACHE", "0") == "1":
            try:
                ids = inputs["input_ids"][0].detach().cpu().tolist()
                tool_tok_concat: list[int] = []
                for m in per_tool_meta:
                    s0 = m.get("orig_start", None)
                    e0 = m.get("orig_end", None)
                    if s0 is not None and e0 is not None:
                        tool_tok_concat.extend(ids[int(s0) : int(e0)])
                stitched_txt = self.tokenizer.decode(tool_tok_concat, skip_special_tokens=False)
                logger.warning(
                    f"[pertool_cache_debug] stitched_tools_text={stitched_txt}"
                )
                logger.warning(
                    f"[pertool_cache_debug] system_len={system_len} tools_len={total_tools_len} tb={tool_boundaries[0].detach().cpu().tolist() if bsz > 0 else None} ptb0(first8)={ptb[0].detach().cpu().tolist()[:8] if bsz > 0 else None}",
                )
            except Exception as e:
                logger.warning(f"[pertool_cache_debug] stitched text log failed: {e}")

        logger.info(
            f"[CAPSULE][cached][pertool] using stitched per-tool KV "
            f"(system_len={system_len}, tools_len={total_tools_len}, suffix={suffix_seq_len})"
        )

        per_tool_unmask_spans = self._pertool_unmask_spans_packed_from_meta(
            per_tool_meta=per_tool_meta,
            batch_size=bsz,
            device=device,
            system_len=system_len,
        )
        capsule_indices = self._capsule_indices_packed_from_meta(
            per_tool_meta=per_tool_meta,
            batch_size=bsz,
            device=device,
            system_len=system_len,
            total_tools_len=total_tools_len,
        )

        # Apply inference KV pruning (on cached KV) when compression is enabled.
        if self._compression_enabled():
            stitched, meta_for_decode = self._prune_cached_kv_with_inference_keep_mask(
                cached_kv=stitched,
                capsule_indices=capsule_indices,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=ptb,
                per_tool_unmask_spans=per_tool_unmask_spans,
                device=device,
                visualize_kv_cache=visualize_kv_cache,
            )
        else:
            meta_for_decode = {
                "capsule_indices": capsule_indices,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": ptb,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }
        generated_ids, decode_cuda_wall_time = self._generate_with_cached_kv(
            suffix_input_ids=suffix_input_ids,
            cached_kv=stitched,
            meta=meta_for_decode,
            max_new_tokens=max_new_tokens,
            stopping_criteria=stopping_criteria,
            query_position_start=int(system_len),
        )
        end_wall_time = time.time()

        cached_kv_len = int(stitched[0][0].shape[2])
        total_kv_len = cached_kv_len + suffix_seq_len
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        logger.info(f"[CAPSULE][cached][pertool] Generated text: {generated_text}")

        if not return_metrics:
            return generated_text

        total_wall_time = end_wall_time - start_wall_time
        # CUDA wall time is decode-only for cached generation.
        cuda_wall_time = float(decode_cuda_wall_time)

        ttft = -1.0
        if (
            stopping_criteria is not None
            and hasattr(stopping_criteria[0], "first_token_time")
            and stopping_criteria[0].first_token_time is not None
        ):
            ttft = stopping_criteria[0].first_token_time - start_wall_time

        output_seq_len = int(len(generated_ids))
        prefill_flops = estimate_flops_with_cache(
            self.model.config,
            query_seq_len=suffix_seq_len,
            kv_seq_len=total_kv_len,
            prefill=True,
        )
        decode_flops = sum(
            estimate_flops(self.model.config, total_kv_len + i)
            for i in range(1, output_seq_len + 1)
        )
        total_flops = prefill_flops + decode_flops
        performance_metrics = {
            "total_wall_time": total_wall_time,
            "ttft": ttft,
            "prefill_flops": prefill_flops,
            "decode_flops": decode_flops,
            "flops": total_flops,
            "cuda_wall_time": cuda_wall_time,
            "input_tokens": suffix_seq_len,
            "output_tokens": output_seq_len,
            "cached_kv_tokens": cached_kv_len,
        }
        return {"content": generated_text, "performance_metrics": performance_metrics}

    @staticmethod
    def _move_pkv_tensor_like(x, ref):
        """Move cached KV tensors loaded from CPU/disk to the active KV device."""
        if not isinstance(x, torch.Tensor) or not isinstance(ref, torch.Tensor):
            return x
        if x.device == ref.device and x.dtype == ref.dtype:
            return x
        return x.to(device=ref.device, dtype=ref.dtype, non_blocking=True)

    @staticmethod
    def _stitch_past_key_values_list(pkv_list: list):
        """Concatenate a list of (layer-wise) past_key_values along seq dim (dim=2)."""
        if not pkv_list:
            raise ValueError("pkv_list is empty")
        first = pkv_list[0]
        if not isinstance(first, (tuple, list)):
            raise TypeError("Unsupported past_key_values type for stitching")
        n_layers = len(first)
        out_layers = []
        for li in range(n_layers):
            ref_k, ref_v = first[li]
            ks = []
            vs = []
            for pkv in pkv_list:
                k, v = pkv[li]
                ks.append(LocalModelClient._move_pkv_tensor_like(k, ref_k))
                vs.append(LocalModelClient._move_pkv_tensor_like(v, ref_v))
            out_layers.append((torch.cat(ks, dim=2), torch.cat(vs, dim=2)))
        return tuple(out_layers)

    @staticmethod
    def _concat_past_key_values(pkv_a, pkv_b):
        """Concatenate two legacy past_key_values along seq dim (dim=2)."""
        if pkv_a is None:
            return pkv_b
        if pkv_b is None:
            return pkv_a
        if not isinstance(pkv_a, (tuple, list)) or not isinstance(pkv_b, (tuple, list)):
            raise TypeError("past_key_values must be legacy tuple/list to concat")
        if len(pkv_a) != len(pkv_b):
            raise ValueError("past_key_values layer count mismatch")
        out = []
        for (ka, va), (kb, vb) in zip(pkv_a, pkv_b):
            kb = LocalModelClient._move_pkv_tensor_like(kb, ka)
            vb = LocalModelClient._move_pkv_tensor_like(vb, va)
            out.append((torch.cat([ka, kb], dim=2), torch.cat([va, vb], dim=2)))
        return tuple(out)

    @staticmethod
    def _pertool_unmask_spans_packed_from_meta(
        *,
        per_tool_meta: list[dict],
        batch_size: int,
        device: torch.device,
        system_len: int,
    ) -> torch.Tensor | None:
        """Build per_tool_unmask_spans tensor in packed KV coordinates (system+packed_tools)."""
        spans_per_tool: list[list[tuple[int, int]]] = []
        max_spans = 0
        for m in per_tool_meta:
            orig = m.get("unmask_spans_orig", None) # unmask spans
            orig_start = m.get("orig_start", None) # tool start
            packed_start = m.get("packed_start", None)
            tool_spans: list[tuple[int, int]] = []
            if (
                isinstance(orig, torch.Tensor)
                and orig.dim() == 2
                and orig.shape[1] == 2
                and orig_start is not None
                and packed_start is not None
            ):
                o0 = int(orig_start)
                p0 = int(packed_start)
                for i in range(int(orig.shape[0])):
                    a = int(orig[i, 0].item())
                    b = int(orig[i, 1].item())
                    if a >= 0 and b > a:
                        # orig -> packed (tool-local -> packed global)
                        tool_spans.append((a - o0 + p0, b - o0 + p0))
            spans_per_tool.append(tool_spans)
            max_spans = max(max_spans, len(tool_spans))

        if max_spans <= 0:
            return None

        max_tools = max(1, len(per_tool_meta))
        out = torch.full((batch_size, max_tools, max_spans, 2), -1, dtype=torch.long, device=device)
        for t, spans in enumerate(spans_per_tool):
            for s_idx, (a, b) in enumerate(spans):
                out[:, t, s_idx, 0] = int(a)
                out[:, t, s_idx, 1] = int(b)
        return out

    @staticmethod
    def _capsule_indices_packed_from_meta(
        *,
        per_tool_meta: list[dict],
        batch_size: int,
        device: torch.device,
        system_len: int,
        total_tools_len: int,
    ) -> torch.Tensor | None:
        """Build capsule_indices for packed KV layout (system+packed_tools) if available."""
        # If none of the tools have capsule indices, return None.
        any_caps = any(
            isinstance(m.get("capsule_indices_tool", None), torch.Tensor) for m in per_tool_meta
        )
        if not any_caps:
            return None

        caps = torch.zeros(
            (batch_size, system_len + total_tools_len), dtype=torch.long, device=device
        )
        for m in per_tool_meta:
            p0 = m.get("packed_start", None)
            p1 = m.get("packed_end", None)
            if p0 is None or p1 is None:
                continue
            p0 = int(p0)
            p1 = int(p1)
            if p0 < system_len or p1 <= p0:
                continue
            t_caps = m.get("capsule_indices_tool", None)
            if isinstance(t_caps, torch.Tensor) and t_caps.dim() == 2:
                t_caps = t_caps.to(device=device, dtype=torch.long)
                take = min(int(p1 - p0), int(t_caps.shape[1]))
                caps[:, p1 - take : p1] = t_caps[:, -take:]
        return caps

    def _generate_capsule_completion_full_prefill(
        self,
        *,
        inputs: Dict[str, Any],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        model_kwargs: Dict[str, Any],
        stopping_criteria,
        start_wall_time: float,
        start_cuda_time,
        end_cuda_time,
        return_metrics: bool,
    ) -> Union[str, Dict[str, Any]]:
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "top_p": top_p if temperature > 0 else 1,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }
        if stopping_criteria is not None:
            generation_kwargs["stopping_criteria"] = stopping_criteria
        generation_kwargs.update(model_kwargs)

        # Let HF `generate` allocate and grow KV internally; an empty `DynamicCache` here
        # bypasses the same paths as a normal prefill and can desync capsule state vs decode.
        inputs.pop("past_key_values", None)
        cuda_wall_time = -1.0
        if start_cuda_time is not None:
            # For full-prefill path (HF `generate`), time the whole generate call.
            # Start right before `generate` so any earlier setup isn't included.
            try:
                torch.cuda.synchronize()
                start_cuda_time.record()
            except Exception:
                pass
        self._log_decoded_input_ids(
            "full_prefill_before_generate(input_ids only; tool tensors separate)",
            self._input_ids_from_batch(inputs),
        )
        outputs = self.model.generate(**inputs, **generation_kwargs)
        if start_cuda_time is not None and end_cuda_time is not None:
            try:
                end_cuda_time.record()
                torch.cuda.synchronize()
                cuda_wall_time = start_cuda_time.elapsed_time(end_cuda_time) / 1000.0
            except Exception:
                cuda_wall_time = -1.0
        end_wall_time = time.time()

        capsule_indices = getattr(self.model.model, "_last_capsule_indices", None)
        if capsule_indices is not None:
            expanded_seq_len = int(capsule_indices.shape[1])
        else:
            logger.warning(
                f"[CAPSULE] No capsule indices found, using input sequence length: {inputs['input_ids'].shape[1]}"
            )
            expanded_seq_len = int(inputs["input_ids"].shape[1])

        generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
        n_prompt = int(inputs["input_ids"].shape[1])
        n_new = int(len(generated_ids))
        logger.info(
            f"[CAPSULE] decoded new_tokens={n_new} (budget max_new_tokens={max_new_tokens}), prompt_tokens={n_prompt} — "
            "AttentionMask past_kv_len grows as prompt+decode_step; values >> budget do not mean the cap failed.",
        )
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        logger.info(f"[CAPSULE] Generated text: {generated_text}")
        logger.debug(f"[CAPSULE] Generated {len(generated_ids)} tokens")

        # clear cache after generation to free memory
        if hasattr(self.model, "hf_device_map") and self.model.hf_device_map:
            num_devices = len(set(self.model.hf_device_map.values()))
            input_length = inputs["input_ids"].shape[1]
            if num_devices > 1 and input_length > 4096 and torch.cuda.is_available():
                torch.cuda.empty_cache()
                for i in range(num_devices):
                    with torch.cuda.device(i):
                        torch.cuda.empty_cache()

        if not return_metrics:
            return generated_text

        total_wall_time = end_wall_time - start_wall_time

        ttft = -1.0
        if stopping_criteria is not None and hasattr(stopping_criteria[0], "first_token_time"):
            ft = stopping_criteria[0].first_token_time
            if ft is not None:
                ttft = ft - start_wall_time

        input_seq_len = int(inputs["input_ids"].shape[1])
        output_seq_len = int(len(generated_ids))
        prefill_flops = estimate_flops(self.model.config, expanded_seq_len, prefill=True)
        decode_flops = sum(
            estimate_flops(self.model.config, expanded_seq_len + i)
            for i in range(1, output_seq_len + 1)
        )
        total_flops = prefill_flops + decode_flops
        performance_metrics = {
            "total_wall_time": total_wall_time,
            "ttft": ttft,
            "prefill_flops": prefill_flops,
            "decode_flops": decode_flops,
            "flops": total_flops,
            "cuda_wall_time": cuda_wall_time,
            "input_tokens": input_seq_len,
            "output_tokens": output_seq_len,
        }
        return {"content": generated_text, "performance_metrics": performance_metrics}

    def _generate_with_cached_kv(
        self,
        *,
        suffix_input_ids: torch.Tensor,
        cached_kv,
        meta: dict,
        max_new_tokens: int,
        stopping_criteria=None,
        query_position_start: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Custom generation loop that uses pre-cached tools KV (contiguous tools mode only)."""
        device = suffix_input_ids.device
        decode_cuda_wall_time = -1.0
        cuda_start = None
        cuda_end = None
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                cuda_start = torch.cuda.Event(enable_timing=True)
                cuda_end = torch.cuda.Event(enable_timing=True)
                cuda_start.record()
            except Exception:
                cuda_start = None
                cuda_end = None
        eos_token_ids = self.tokenizer.eos_token_id
        if isinstance(eos_token_ids, int):
            eos_token_ids = {eos_token_ids}
        else:
            eos_token_ids = set(eos_token_ids) if eos_token_ids else set()
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end_id is not None:
            eos_token_ids.add(im_end_id)

        inner = self.model.model
        inner._last_capsule_indices = meta["capsule_indices"].clone().to(device) if meta.get("capsule_indices") is not None else None
        inner._last_per_tool_boundaries = (
            meta["per_tool_boundaries"].clone().to(device)
            if meta.get("per_tool_boundaries") is not None
            else None
        )
        self._log_decoded_input_ids(
            "cached_kv_suffix_prefill(suffix_input_ids after tools; continues from cached_kv)",
            suffix_input_ids,
        )
        bsz, suf_len = int(suffix_input_ids.shape[0]), int(suffix_input_ids.shape[1])
        pos_kw: dict = {}
        rope_next: int | None = None
        if query_position_start is not None:
            r0 = int(query_position_start)
            pos_kw["position_ids"] = torch.arange(
                r0, r0 + suf_len, device=device, dtype=torch.long
            ).unsqueeze(0).expand(bsz, -1)
            # Decode must keep the same logical line as prefill; _get_position_ids() uses
            # physical past length and would desync (e.g. 260 -> 278) after explicit suffix RoPE.
            rope_next = r0 + suf_len

        outputs = self.model(
            input_ids=suffix_input_ids,
            past_key_values=cached_kv,
            tool_boundaries=meta["tool_boundaries"].to(device),
            per_tool_boundaries=(
                meta["per_tool_boundaries"].to(device)
                if meta.get("per_tool_boundaries") is not None
                else None
            ),
            per_tool_unmask_spans=(
                meta["per_tool_unmask_spans"].to(device)
                if meta.get("per_tool_unmask_spans") is not None
                else None
            ),
            use_cache=True,
            **pos_kw,
        )

        kv_cache = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]

        if cuda_start is not None and cuda_end is not None:
            try:
                cuda_end.record()
                torch.cuda.synchronize()
                cuda_wall_time = cuda_start.elapsed_time(cuda_end) / 1000.0
            except Exception:
                cuda_wall_time = -1.0

        generated_ids: List[int] = []
        all_input_ids = suffix_input_ids
        for _step in range(int(max_new_tokens)):
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            token_id = int(next_token.item())
            generated_ids.append(token_id)

            if stopping_criteria is not None:
                combined = torch.cat(
                    [all_input_ids, torch.tensor([generated_ids], device=device)], dim=-1
                )
                stopping_criteria(combined, next_token_logits)

            if token_id in eos_token_ids:
                break
                
            # CUDA timing: measure decode only (token-by-token loop), excluding KV stitching/pruning
            decode_cuda_wall_time = -1.0
            cuda_start = None
            cuda_end = None
            if device.type == "cuda" and torch.cuda.is_available():
                try:
                    cuda_start = torch.cuda.Event(enable_timing=True)
                    cuda_end = torch.cuda.Event(enable_timing=True)
                    cuda_start.record()
                except Exception:
                    cuda_start = None
                    cuda_end = None

            dec_kw: dict = {}
            if rope_next is not None:
                dec_kw["position_ids"] = torch.full(
                    (bsz, 1), int(rope_next), device=device, dtype=torch.long
                )
                rope_next += 1

            outputs = self.model(
                input_ids=next_token,
                past_key_values=kv_cache,
                tool_boundaries=meta["tool_boundaries"].to(device),
                per_tool_boundaries=(
                    meta["per_tool_boundaries"].to(device)
                    if meta.get("per_tool_boundaries") is not None
                    else None
                ),
                per_tool_unmask_spans=(
                    meta["per_tool_unmask_spans"].to(device)
                    if meta.get("per_tool_unmask_spans") is not None
                    else None
                ),
                use_cache=True,
                **dec_kw,
            )
            kv_cache = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]

        if cuda_start is not None and cuda_end is not None:
            try:
                cuda_end.record()
                torch.cuda.synchronize()
                cuda_wall_time = cuda_start.elapsed_time(cuda_end) / 1000.0
            except Exception:
                cuda_wall_time = -1.0

        return torch.tensor(generated_ids, device=device, dtype=torch.long), float(cuda_wall_time)

    def _prune_cached_kv_with_inference_keep_mask(
        self,
        *,
        cached_kv,
        capsule_indices: torch.Tensor | None,
        tool_boundaries: torch.Tensor | None,
        per_tool_boundaries: torch.Tensor | None,
        per_tool_unmask_spans: torch.Tensor | None,
        device: torch.device,
        expanded_seq_len: int | None = None,
        visualize_kv_cache: bool = False,
    ) -> tuple[object, dict]:
        """Prune a precomputed KV cache using Qwen3's inference keep-mask.

        This mirrors `Qwen3Model._compute_inference_keep_mask(...)` behavior, but is usable
        when we start decoding from an existing `past_key_values` (i.e. `past_kv_len > 0`),
        where model-side pruning would not trigger.

        Returns:
          (pruned_cached_kv, updated_meta_dict)
        """
        inner = getattr(self.model, "model", None)
        if inner is None:
            return cached_kv, {
                "capsule_indices": capsule_indices,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": per_tool_boundaries,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }
        if not bool(getattr(inner.config, "capsule_position_enable_compression", False)):
            return cached_kv, {
                "capsule_indices": capsule_indices,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": per_tool_boundaries,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }
        if bool(getattr(inner.config, "capsule_disable_kv_pruning", False)):
            return cached_kv, {
                "capsule_indices": capsule_indices,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": per_tool_boundaries,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }
        if tool_boundaries is None:
            return cached_kv, {
                "capsule_indices": capsule_indices,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": per_tool_boundaries,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }

        # KV length is seq dim (dim=2) on the first layer key.
        try:
            kv_len = int(cached_kv[0][0].shape[2])
        except Exception:
            return cached_kv, {
                "capsule_indices": capsule_indices,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": per_tool_boundaries,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }
        kv_len_for_mask = int(expanded_seq_len) if isinstance(expanded_seq_len, int) and expanded_seq_len > 0 else kv_len

        logger.debug(f"line 2596 kv_len_for_mask: {kv_len_for_mask}")
        keep_mask = inner._compute_inference_keep_mask(
            capsule_indices=capsule_indices.to(device) if isinstance(capsule_indices, torch.Tensor) else None,
            tool_boundaries=tool_boundaries.to(device) if isinstance(tool_boundaries, torch.Tensor) else None,
            per_tool_boundaries=per_tool_boundaries.to(device) if isinstance(per_tool_boundaries, torch.Tensor) else None,
            per_tool_unmask_spans=per_tool_unmask_spans.to(device) if isinstance(per_tool_unmask_spans, torch.Tensor) else None,
            expanded_seq_len=kv_len_for_mask,
        )
        # Avoid logging the full mask tensor (can be huge and slow).
        if isinstance(keep_mask, torch.Tensor):
            try:
                # logger.debug(
                #     f"keep_mask: shape={tuple(keep_mask.shape)} dtype={keep_mask.dtype} device={keep_mask.device}"
                # )
                pass
            except Exception:
                pass
        if keep_mask is None:
            return cached_kv, {
                "capsule_indices": capsule_indices,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": per_tool_boundaries,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }
        
        logger.info("[kv_cache_pruning] pruning")
        keep_mask = keep_mask.to(device=device, non_blocking=True)
        if isinstance(keep_mask, torch.Tensor) and keep_mask.dtype is not torch.bool:
            keep_mask = keep_mask > 0

        # Prune KV tensors.
        #
        # Using boolean advanced indexing (k[:, :, keep_mask, :]) can be slow and cause large
        # temporary allocations. Converting to an explicit index and using index_select is
        # typically faster and more memory stable.
        keep_idx = torch.nonzero(keep_mask, as_tuple=False).flatten()
        pruned = []
        for layer in cached_kv:
            k, v = layer[0], layer[1]
            pruned.append((k.index_select(2, keep_idx), v.index_select(2, keep_idx)))
        pruned = tuple(pruned)

        # Remap indices (tool boundaries / per-tool boundaries / unmask spans) into pruned coordinates.
        # new_idx[i] = new position of old i (for kept positions). For removed positions, value unused.
        new_pos = torch.full((kv_len_for_mask,), -1, dtype=torch.long, device=device)
        keep_count = int(keep_idx.numel())
        new_pos[keep_mask] = torch.arange(keep_count, device=device, dtype=torch.long)

        def _remap_span_tensor(x: torch.Tensor) -> torch.Tensor:
            x = x.clone().to(device=device)
            valid = x >= 0
            if not bool(valid.any().item()):
                return x
            flat = x[valid].to(torch.long)
            flat = torch.clamp(flat, 0, kv_len_for_mask - 1)
            x[valid] = new_pos[flat]
            return x

        def _remap_half_open_spans(x2: torch.Tensor) -> torch.Tensor:
            """
            Remap half-open spans [...,2] from old -> pruned coordinates.

            Important: validity must be row-wise. If we remap element-wise, padding like [-1,-1]
            would become [-1,1] because (end-1) gets clamped to 0 and remapped.
            """
            x2 = x2.clone().to(device=device, dtype=torch.long)
            if x2.shape[-1] != 2:
                return x2
            st = x2[..., 0]
            en = x2[..., 1]
            valid_rows = (st >= 0) & (en > st)
            if not bool(valid_rows.any().item()):
                x2[...] = -1
                return x2
            # Remap starts.
            st_new = _remap_span_tensor(st.masked_fill(~valid_rows, -1))
            # Remap ends: map (end-1) then +1 (still half-open).
            enm1 = (en - 1).masked_fill(~valid_rows, -1)
            enm1 = torch.clamp(enm1, min=0, max=kv_len_for_mask - 1)
            en_new = _remap_span_tensor(enm1) + 1
            # Write back, forcing invalid rows to [-1,-1].
            x2[...] = -1
            x2[..., 0] = torch.where(valid_rows, st_new, x2[..., 0])
            x2[..., 1] = torch.where(valid_rows, en_new, x2[..., 1])
            return x2

        def _sanitize_half_open_spans(x2: torch.Tensor) -> torch.Tensor:
            """Force invariant: either both endpoints valid, or both == -1."""
            if not isinstance(x2, torch.Tensor):
                return x2
            if x2.shape[-1] != 2:
                return x2
            x2 = x2.clone().to(device=device, dtype=torch.long)
            st = x2[..., 0]
            en = x2[..., 1]
            any_neg = (st < 0) | (en < 0)
            # If either endpoint is negative, force both to -1.
            st = torch.where(any_neg, st.new_full((), -1), st)
            en = torch.where(any_neg, en.new_full((), -1), en)
            # If both are non-negative but invalid ordering, also drop span.
            bad_order = (st >= 0) & (en <= st)
            st = torch.where(bad_order, st.new_full((), -1), st)
            en = torch.where(bad_order, en.new_full((), -1), en)
            x2[..., 0] = st
            x2[..., 1] = en
            return x2

        # tool_boundaries is [B,2] as [start,end) half-open intervals.
        # Remap with row-wise validity to avoid turning padding [-1,-1] into [-1,1].
        if (
            isinstance(tool_boundaries, torch.Tensor)
            and tool_boundaries.dim() == 2
            and tool_boundaries.shape[1] == 2
        ):
            tool_boundaries = _sanitize_half_open_spans(_remap_half_open_spans(tool_boundaries))

        if isinstance(per_tool_boundaries, torch.Tensor):
            per_tool_boundaries = _sanitize_half_open_spans(_remap_half_open_spans(per_tool_boundaries))

        if isinstance(per_tool_unmask_spans, torch.Tensor):
            per_tool_unmask_spans = _sanitize_half_open_spans(_remap_half_open_spans(per_tool_unmask_spans))

        if isinstance(capsule_indices, torch.Tensor):
            ci = capsule_indices.to(device=device)
            if ci.dim() == 2 and ci.shape[1] == kv_len_for_mask:
                capsule_indices = ci[:, keep_mask].clone()
            else:
                capsule_indices = None

        # Updated meta + inner model state to match pruned cache.
        meta = {
            "tool_boundaries": tool_boundaries,
            "per_tool_boundaries": per_tool_boundaries,
            "per_tool_unmask_spans": per_tool_unmask_spans,
            "capsule_indices": capsule_indices,
        }

        inner._kv_cache_pruned = True
        inner._effective_kv_len = int(keep_mask.sum().item())
        inner._original_expanded_seq_len = int(kv_len_for_mask)
        # Keep debug state on CPU so it doesn't pin GPU memory across turns.
        inner._last_capsule_indices = (
            capsule_indices.detach().to("cpu").clone()
            if isinstance(capsule_indices, torch.Tensor)
            else None
        )
        inner._last_inference_keep_mask = keep_mask.detach().to("cpu").clone()

        # Visualization must happen AFTER the keep mask exists (i.e. after pruning decision),
        # otherwise the diagnostics function has nothing to plot.
        self._maybe_visualize_kv_keep_mask(enabled=visualize_kv_cache)

        return pruned, meta

    def chat(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        return_metrics: bool = False,
        enable_ttft=True,
        **kwargs):
        """Generate response from messages.

        Extra kwargs are passed to ``generate_capsule_completion`` (e.g. ``visualize_kv_cache=True``
        to save KV pruning figures for that call).
        """
        input_text, inputs = self.prepare_capsule_chat_inputs(messages, tools)

        # ── Cache chain (cross-data & cross-session) ────────────────────
        # 1) Always attempt to load/hit system cache from disk (cheap on hit).
        # 2) Attempt exact tools-cache hit (system+tools prefix) from disk.
        # 3) If per_tool_local_positions is enabled, also try per-tool hits (partial tool list reuse).
        tools_str = normalize_tools_for_sharegpt(tools)
        tools_key = self._stable_str_key(tools_str) if tools_str else ""

        # if self.model_type == "capsule" and tools_str:
        #     self.cache_system_kv(messages, tools=tools_str)
        #     self.cache_tools_kv(messages, tools=tools_str)

        # # ── Decide whether to use pre-cached tools KV ──────────────────
        # use_cached_kv = (
        #     getattr(self, "_tools_kv_cache", None) is not None
        #     and getattr(self, "_tools_cache_meta", None) is not None
        #     and tools_str
        #     and self._tools_cache_meta.get("tools_str_key") == tools_key
        # )
        use_cached_kv = False
        if use_cached_kv:
            logger.info("[CAPSULE] Using pre-cached tools KV")
        else:
            logger.info("[CAPSULE] Not using pre-cached tools KV")
        return self.generate_capsule_completion(
            inputs,
            use_cached_kv=use_cached_kv,
            return_metrics=return_metrics,
            enable_ttft=enable_ttft,
            **kwargs,
        )
    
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
        topk_ids, topk_probs = _topk_token_probs(last_logits, k=5)
        topk_ids_list = topk_ids.tolist()
        topk_probs_list = topk_probs.tolist()
        topk_tokens = [self.tokenizer.decode([tid], skip_special_tokens=False) for tid in topk_ids_list]
        logger.info(
            f"[CAPSULE][DEBUG] forward_next_top5="
            f"{list(zip(topk_ids_list, topk_tokens, topk_probs_list))}"
        )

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
