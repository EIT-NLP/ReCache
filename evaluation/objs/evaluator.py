#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main evaluator class.
"""

import gc
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, TYPE_CHECKING
from loguru import logger
from .data_models import EvaluationResult, ToolCall, TurnResult
from .parser import ShareGPTParser
from .api_client import ModelAPIClient, LocalModelClient
from .tool_extractor import QwenToolExtractor

if TYPE_CHECKING:
    from metrics import MetricsCalculator
else:
    # Lazy import to avoid circular dependency
    MetricsCalculator = None

from utils.data_conversion.sharegpt import incorporate_tools, REASONING_PART

class Evaluator:
    """Main evaluation class."""
    
    def __init__(
        self,
        api_client: ModelAPIClient | LocalModelClient,
        metrics_calculator,
        *,
        max_new_tokens: Optional[int] = None,
    ):
        """Initialize evaluator.

        ``max_new_tokens`` is forwarded as ``max_tokens`` to ``chat`` / ``generate_capsule_completion``
        when set (limits decode length on the local KV / full-prefill path).
        """
        self.api_client = api_client
        self.metrics_calculator = metrics_calculator
        self.max_new_tokens = max_new_tokens
        self.parser = ShareGPTParser()
        self.tool_extractor = QwenToolExtractor()
        self._samples_seen = 0

        def _env_int(name: str, default: int) -> int:
            v = os.getenv(name)
            if v is None or str(v).strip() == "":
                return int(default)
            try:
                return int(str(v).strip())
            except ValueError:
                logger.warning(f"Invalid ${name}={v!r}; using default {default}")
                return int(default)

        # Clear every N samples (N<=0 disables). Controlled by evaluation/eval_config.sh.
        self.release_kv_cache_every_samples = _env_int("RELEASE_KV_CACHE_EVERY_SAMPLES", 10)
        self.empty_cuda_cache_on_release = True
    
    def _clear_gpu_kv_cache(self, *, empty_cuda_cache: bool = True) -> None:
        """Release in-memory KV caches held by the api_client after each sample.

        Works directly on the client's attributes and uses torch/gc without calling
        any subclass method, so it's safe for any client type. For API-only clients
        (no GPU tensors) this is a harmless no-op.
        """
        import torch

        client = self.api_client

        def _device_ids_from_client() -> list[int] | None:
            try:
                dm = getattr(getattr(client, "model", None), "hf_device_map", None)
                if not dm:
                    return None
                ids: set[int] = set()
                for v in dm.values():
                    if isinstance(v, int):
                        ids.add(int(v))
                    elif isinstance(v, str) and v.startswith("cuda:"):
                        try:
                            ids.add(int(v.split(":", 1)[1]))
                        except Exception:
                            pass
                return sorted(ids) if ids else None
            except Exception as e:
                logger.error(f"[clear_gpu_kv_cache] failed to get device ids: {e}")
                return None

        for attr in (
            "_system_kv_cache",
            "_system_cache_meta",
            "_tools_kv_cache",
            "_tools_cache_meta",
            "_per_tool_kv_cache",
        ):
            try:
                v = getattr(client, attr, None)
                if isinstance(v, dict):
                    v.clear()
                if attr == "_per_tool_kv_cache":
                    setattr(client, attr, {})
                else:
                    setattr(client, attr, None)
            except Exception as e:
                logger.error(f"[clear_gpu_kv_cache] failed clearing {attr}: {e}")

        inner = getattr(getattr(client, "model", None), "model", None)
        if inner is not None:
            for attr in (
                "_last_capsule_indices",
                "_last_per_tool_boundaries",
                "_last_inference_keep_mask",
            ):
                try:
                    setattr(inner, attr, None)
                except Exception as e:
                    logger.error(f"[clear_gpu_kv_cache] failed to delete attribute {attr}: {e}")

        gc.collect()

        if empty_cuda_cache and torch.cuda.is_available():
            device_ids = _device_ids_from_client()
            if not device_ids:
                device_ids = list(range(int(torch.cuda.device_count())))

            # Log allocated vs reserved to distinguish real leaks from allocator caching.
            try:
                before = [
                    (i, int(torch.cuda.memory_allocated(i)), int(torch.cuda.memory_reserved(i)))
                    for i in device_ids
                ]
                logger.info(f"[clear_gpu_kv_cache] cuda_mem_before={before}")
            except Exception as e:
                logger.error(f"[clear_gpu_kv_cache] failed to get memory allocated and reserved: {e}")
            try:
                torch.cuda.synchronize()
            except Exception as e:
                logger.error(f"[clear_gpu_kv_cache] failed to synchronize CUDA cache: {e}")
            try:
                for i in device_ids:
                    with torch.cuda.device(i):
                        torch.cuda.empty_cache()
            except Exception as e:
                logger.error(f"[clear_gpu_kv_cache] failed to empty CUDA cache: {e}")
            try:
                torch.cuda.ipc_collect()
            except Exception as e:
                logger.error(f"[clear_gpu_kv_cache] failed to collect CUDA IPC: {e}")
            try:
                after = [
                    (i, int(torch.cuda.memory_allocated(i)), int(torch.cuda.memory_reserved(i)))
                    for i in device_ids
                ]
                logger.info(f"[clear_gpu_kv_cache] cuda_mem_after={after}")
            except Exception:
                pass
            logger.info("[clear_gpu_kv_cache] cleared GPU KV cache")

    def _extract_content_and_metrics(self, result: Any) -> Tuple[str, Dict[str, float]]:
        """
        Extract content and performance metrics from chat result.
        
        Args:
            result: Result from api_client.chat() - can be str or dict with 'content' and 'performance_metrics'
            
        Returns:
            Tuple of (content, performance_metrics)
        """
        if isinstance(result, dict):
            content = result["content"]
            performance_metrics = result.get("performance_metrics", {})
        else:
            content = result
            performance_metrics = {}
        return content, performance_metrics
    
    def _chat_with_metrics(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **chat_kwargs: Any,
    ) -> Tuple[str, Dict[str, float]]:
        """
        Call API client chat with metrics enabled and extract content and performance metrics.
        
        Args:
            messages: List of messages in OpenAI format
            tools: Optional list of tool definitions
            chat_kwargs: Forwarded to ``chat``.
            
        Returns:
            Tuple of (content, performance_metrics)
        """
        if self.max_new_tokens is not None:
            chat_kwargs.setdefault("max_tokens", self.max_new_tokens)
        result = self.api_client.chat(
            messages,
            tools=tools if tools else None,
            return_metrics=True,
            **chat_kwargs,
        )
        return self._extract_content_and_metrics(result)
    
    def _extract_tool_calls_and_content(self, content: str) -> Tuple[List[ToolCall], str]:
        """
        Extract tool calls from content and return remaining content.
        
        Args:
            content: Response content string from API
            
        Returns:
            Tuple of (tool_calls, remaining_content)
            - Leading ``<think>...</think>`` blocks (possibly repeated) are removed
            - If no tool calls found, remaining_content is otherwise the original content
            - If tool calls found, remaining_content is content with <tool_call></tool_call> tags removed
        """
        tool_calls = self.tool_extractor.extract_tool_calls(content)
        logger.info(f"Tool calls: {tool_calls}")
        
        # If no tool calls found, keep the original content
        remaining_content = content

        # Drop leading thinking wrapper(s) before the visible response (may repeat).
        remaining_content = re.sub(
            r"^(?:" + re.escape(REASONING_PART) + r")+",
            "",
            remaining_content,
        )
        
        # Remove potential |im_end| tags
        remaining_content = re.sub(r'<\|im_end\|>', '', remaining_content).strip()
        
        return tool_calls, remaining_content
    
    def _get_valid_json(self, content: str):
        if not isinstance(content, str) or not content.strip():
            return None
        try:
            cleaned_content = content.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
            # Remove any other control characters (ASCII 0-31 except space)
            cleaned_content = re.sub(r'[\x00-\x1f]', ' ', cleaned_content)
            # Collapse multiple spaces into single space
            cleaned_content = re.sub(r' +', ' ', cleaned_content)
        
            # Step 2: Try to parse as JSON
            try:
                data = json.loads(cleaned_content)
            except json.JSONDecodeError:
                # If parsing fails, try to fix the arguments field specifically
                # Find the arguments field and escape quotes within its value
                args_match = re.search(r'"arguments"\s*:\s*"', cleaned_content)
                if args_match:
                    value_start = args_match.end()
                    # Find where the arguments value ends (quote followed by } or ,)
                    i = value_start
                    in_escape = False
                    value_end = None
                
                    while i < len(cleaned_content):
                        char = cleaned_content[i]
                        if in_escape:
                            in_escape = False
                        elif char == '\\':
                            in_escape = True
                        elif char == '"':
                            # Check if this is the end of the arguments value
                            peek = i + 1
                            while peek < len(cleaned_content) and cleaned_content[peek] == ' ':
                                peek += 1
                            if peek < len(cleaned_content) and cleaned_content[peek] in [',', '}']:
                                value_end = i
                                break
                        i += 1
                
                    if value_end:
                        # Extract the arguments value (without the closing quote)
                        args_value = cleaned_content[value_start:value_end]
                        # Escape unescaped quotes in the value (but preserve already escaped ones)
                        # Walk through and escape quotes that aren't already escaped
                        fixed_args = []
                        i = 0
                        while i < len(args_value):
                            if i < len(args_value) - 1 and args_value[i] == '\\' and args_value[i+1] == '"':
                                # Already escaped quote, keep it
                                fixed_args.append('\\"')
                                i += 2
                            elif args_value[i] == '"':
                                # Unescaped quote, escape it
                                fixed_args.append('\\"')
                                i += 1
                            else:
                                fixed_args.append(args_value[i])
                                i += 1
                    
                        fixed_args_str = ''.join(fixed_args)
                        # Reconstruct the JSON
                        cleaned_content = (cleaned_content[:value_start] + 
                                        fixed_args_str + 
                                        cleaned_content[value_end:])
            
                data = json.loads(cleaned_content)
        
            # Step 3: If arguments is a string, try to parse it as JSON too
            if "arguments" in data and isinstance(data["arguments"], str):
                try:
                    # Clean the arguments string as well
                    cleaned_args = data["arguments"].replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
                    cleaned_args = re.sub(r'[\x00-\x1f]', ' ', cleaned_args)
                    cleaned_args = re.sub(r' +', ' ', cleaned_args)
                    data["arguments"] = json.loads(cleaned_args)
                except (json.JSONDecodeError, TypeError, ValueError) as e:
                    # Keep arguments as raw string if parsing fails
                    logger.debug(f"Could not parse arguments as JSON, keeping as string: {e}")
                    pass
            content = json.dumps(data, ensure_ascii=False, indent=2)
            return content
        
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            # If parsing fails, return a dict with the raw content
            logger.warning(f"Error parsing JSON after cleaning, returning raw content: {e}")
            return content

    
    def evaluate_sample(self, sample: Dict[str, Any], sample_id: int = 0) -> EvaluationResult:
        """Evaluate a single sample with multi-hop support."""
        try:
            conversation = sample.get("conversations", [])
            system = sample.get("system", "")
            tools = sample.get("tools", "")
            tool_list = self.parser.get_tools_from_sample(sample)
            
            # Insert tools into system message's <tools></tools> section
            if system and tools:
                system = incorporate_tools(system, tools)
            
            
            # Track turn results
            turn_results = []
            
            # Build messages incrementally using GROUND TRUTH for context
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            
            # Iteratively evaluate each hop in the conversation
            hop_id = 0
            i = 0
            while i < len(conversation):
                msg = conversation[i]
                role = msg.get("from", "")
                
                if role == "human":
                    # Add human message to context
                    messages.append({"role": "user", "content": msg.get("value", "")})
                    i += 1
                
                elif role == "function_call":
                    # This is a hop - evaluate tool call prediction (Step 1)
                    # Extract ground truth tool call
                    gt_tool_calls = []
                    try:
                        func_calls = json.loads(msg.get("value", "[]"))
                        if not isinstance(func_calls, list):
                            func_calls = [func_calls]
                        
                        for func_call in func_calls:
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
                            gt_tool_calls.append(ToolCall(name=name, arguments=args))
                    except (json.JSONDecodeError, KeyError) as e:
                        logger.warning(f"Failed to parse ground truth tool call: {e}")
                    
                    # Step 1: Predict tool call given current context
                    logger.info(f"Hop {hop_id} - Step 1: Calling model for tool call prediction")
                    logger.debug(f"Messages before tool call and potential latent token compression: {messages}")
                    
                    content_hop1, performance_metrics_hop1 = self._chat_with_metrics(messages, tools)
                    predicted_tool_calls, predicted_response_hop1 = self._extract_tool_calls_and_content(content_hop1)
                    
                    # Create turn result for Step 1 (tool call prediction)
                    turn_result_hop1 = TurnResult(
                        turn_id=hop_id,
                        ground_truth_tool_calls=gt_tool_calls,
                        predicted_tool_calls=predicted_tool_calls,
                        predicted_response=predicted_response_hop1,
                        performance_metrics=performance_metrics_hop1
                    )
                    
                    # Calculate metrics for Step 1
                    temp_result = EvaluationResult(
                        sample_id=sample_id,
                        ground_truth_answer="",
                        predicted_answer=predicted_response_hop1 or "",
                        ground_truth_tool_calls=gt_tool_calls,
                        predicted_tool_calls=predicted_tool_calls,
                        tool_list=tool_list if tool_list else None
                    )
                    turn_result_hop1.metrics = self.metrics_calculator.calculate_all(temp_result)
                    turn_results.append(turn_result_hop1)
                    
                    # Add GROUND TRUTH tool call to messages for next evaluation
                    temp_value = self._get_valid_json(msg.get("value", ""))
                    gt_tool_call_msg = {"from": "function_call", "value": temp_value}
                    formatted_gt_tool_calls = self.parser.convert_to_user_assistant_only([gt_tool_call_msg])
                    if formatted_gt_tool_calls:
                        messages.append(formatted_gt_tool_calls[0])
                    
                    # Move to next message
                    i += 1
                    
                    # Check for observation
                    observation_msg = None
                    if i < len(conversation) and conversation[i].get("from") == "observation":
                        observation_msg = conversation[i]
                        # Add observation to messages
                        observation_conversation = [observation_msg]
                        formatted_observation = self.parser.convert_to_user_assistant_only(observation_conversation)
                        if formatted_observation:
                            messages.append(formatted_observation[0])
                        i += 1
                    
                    # Step 2: If there's a GPT response after observation, evaluate it
                    if i < len(conversation) and conversation[i].get("from") == "gpt":
                        gt_gpt_response = conversation[i].get("value", "")
                        
                        # Build context with GROUND TRUTH tool call + observation
                        hop_messages = messages.copy()  # Already has tool call and observation
                        
                        logger.info(f"Hop {hop_id} - Step 2: Calling model for GPT response prediction")
                        logger.debug(f"Messages before GPT prediction: {hop_messages}")
                        
                        content_hop2, performance_metrics_hop2 = self._chat_with_metrics(hop_messages, tools)
                        # Ignore tool calls in Step 2 - only evaluate GPT response
                        # Tool calls will be evaluated in the next hop's Step 1
                        _, predicted_gpt_response = self._extract_tool_calls_and_content(content_hop2)
                        
                        # Create turn result for Step 2 (GPT response prediction)
                        turn_result_hop2 = TurnResult(
                            turn_id=hop_id + 0.5,  # Use fractional ID to distinguish from Step 1
                            ground_truth_tool_calls=[],
                            predicted_tool_calls=[],  # Don't evaluate tool calls in Step 2
                            ground_truth_response=gt_gpt_response,
                            predicted_response=predicted_gpt_response,
                            performance_metrics=performance_metrics_hop2
                        )
                        
                        # Calculate metrics for Step 2
                        temp_result_hop2 = EvaluationResult(
                            sample_id=sample_id,
                            ground_truth_answer=gt_gpt_response,
                            predicted_answer=predicted_gpt_response,
                            ground_truth_tool_calls=[],
                            predicted_tool_calls=[]  # Don't evaluate tool calls in Step 2
                        )
                        turn_result_hop2.metrics = self.metrics_calculator.calculate_all(temp_result_hop2)
                        turn_results.append(turn_result_hop2)
                        
                        # Add GROUND TRUTH GPT response to messages for next hop
                        messages.append({"role": "assistant", "content": gt_gpt_response})
                        i += 1
                    
                    hop_id += 1
                
                elif role == "gpt":
                    # This is a standalone GPT message (not after a function call)
                    is_final = (i == len(conversation) - 1)
                    
                    # Always evaluate GPT messages (both intermediate and final)
                    logger.info(f"Evaluating GPT message (final: {is_final})")
                    logger.debug(f"Messages before GPT prediction: {messages}")
                    
                    content, performance_metrics = self._chat_with_metrics(messages, tools)
                    predicted_tool_calls, predicted_gpt_response = self._extract_tool_calls_and_content(content)
                    
                    # Create turn result for GPT response
                    turn_result = TurnResult(
                        turn_id=hop_id,
                        ground_truth_tool_calls=[],
                        predicted_tool_calls=predicted_tool_calls,
                        ground_truth_response=msg.get("value", ""),
                        predicted_response=predicted_gpt_response,
                        performance_metrics=performance_metrics
                    )
                    
                    # Calculate metrics
                    temp_result = EvaluationResult(
                        sample_id=sample_id,
                        ground_truth_answer=msg.get("value", ""),
                        predicted_answer=predicted_gpt_response,
                        ground_truth_tool_calls=[],
                        predicted_tool_calls=predicted_tool_calls
                    )
                    turn_result.metrics = self.metrics_calculator.calculate_all(temp_result)
                    turn_results.append(turn_result)
                    
                    if is_final:
                        break
                    else:
                        # This is an intermediate response - add GROUND TRUTH to messages for context
                        messages.append({"role": "assistant", "content": msg.get("value", "")})
                        i += 1
                
                else:
                    # Unknown role, skip
                    i += 1
            
            # Create final result
            # Note: Metrics are computed at turn-level only, not at sample-level
            # The summary will aggregate metrics from turn_results
            result = EvaluationResult(
                sample_id=sample_id,
                ground_truth_answer="",
                predicted_answer="",
                ground_truth_tool_calls=[],
                predicted_tool_calls=[],
                turn_results=turn_results
            )
            return result
            
        except Exception as e:
            logger.error(f"Error evaluating sample {sample_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth_answer="",
                predicted_answer="",
                ground_truth_tool_calls=[],
                predicted_tool_calls=[],
                turn_results=[],
                error=str(e)
            )
        finally:
            # Sample-level release policy: clear every N samples (N<=0 disables).
            self._samples_seen = int(getattr(self, "_samples_seen", 0)) + 1
            n = int(getattr(self, "release_kv_cache_every_samples", 1) or 0)
            if n > 0 and (self._samples_seen % n == 0):
                self._clear_gpu_kv_cache(
                    empty_cuda_cache=bool(getattr(self, "empty_cuda_cache_on_release", False))
                )
    
    def evaluate_dataset(self, dataset_path: str) -> List[EvaluationResult]:
        """Evaluate entire dataset."""
        logger.info(f"Loading dataset from {dataset_path}")
        dataset = self.parser.load_dataset(dataset_path)
        
        results = []
        for i, sample in enumerate(dataset):
            logger.info(f"Evaluating sample {i+1}/{len(dataset)}")
            result = self.evaluate_sample(sample, sample_id=i)
            results.append(result)
        
        return results
    
    def aggregate_results(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """
        Aggregate evaluation results from turn-level metrics only.
        
        Metrics are aggregated from all turn_results across all samples,
        not from sample-level metrics.
        """
        if not results:
            return {}
        
        # Filter out errors
        valid_results = [r for r in results if r.error is None]
        
        if not valid_results:
            return {"error": "No valid results"}
        
        # Aggregate metrics from turn-level results
        all_metrics = defaultdict(list)
        total_turns = 0
        
        for result in valid_results:
            for turn_result in result.turn_results:
                # Count turn if it has either metrics or performance_metrics
                has_metrics = bool(turn_result.metrics)
                has_perf_metrics = bool(turn_result.performance_metrics)
                
                if not has_metrics and not has_perf_metrics:
                    continue
                
                total_turns += 1
                
                # Collect all metric values from this turn
                # Filter out metrics with value -1.0
                turn_metrics = turn_result.metrics
                if turn_metrics:
                    for metric_name, value in turn_metrics.items():
                        if value == -1.0:
                            continue
                        all_metrics[metric_name].append(value)
                
                # Collect performance metrics
                perf_metrics = turn_result.performance_metrics
                if perf_metrics:
                    for perf_name, perf_value in perf_metrics.items():
                        if perf_value == -1.0:
                            continue
                        all_metrics[perf_name].append(perf_value)
        
        # Compute statistics
        aggregated = {
            "total_samples": len(results),
            "valid_samples": len(valid_results),
            "total_turns": total_turns,
            "metrics": {}
        }
        
        # Threshold above which to add mean_standard (scientific notation)
        _LARGE_METRIC_THRESHOLD = 1e6

        for metric_name, values in all_metrics.items():
            if not values:
                continue
            
            mean = sum(values) / len(values)
            variance = sum((x - mean) ** 2 for x in values) / len(values)
            std = variance ** 0.5
            
            entry = {
                "mean": mean,
                "std": std,
                "min": min(values),
                "max": max(values)
            }
            if abs(mean) >= _LARGE_METRIC_THRESHOLD:
                s = f"{mean:.2e}"
                entry["mean_standard"] = s.replace("e+", "e").replace("e-0", "e-")
            aggregated["metrics"][metric_name] = entry
        
        return aggregated
    
    def evaluate_result(self, input_file: str, output_file: str, dataset_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Re-compute all updated metrics from a result file.
        
        Args:
            input_file: Path to input JSON file with evaluation results (format from eval.py)
            output_file: Path to output JSON file for aggregated summary
            dataset_path: Optional path to original dataset to extract tool_list for each sample
            
        Returns:
            Aggregated metrics dictionary
        """
        # Load input file
        with open(input_file, 'r', encoding='utf-8') as f:
            results_data = json.load(f)
        
        # Load dataset to extract tool_list if provided
        tool_list_map = {}
        if dataset_path:
            try:
                dataset = self.parser.load_dataset(dataset_path)
                # Create mapping from sample index to tool_list
                for idx, sample in enumerate(dataset):
                    tools = self.parser.get_tools_from_sample(sample)
                    tool_list_map[idx] = tools
                logger.info(f"Loaded tool_list for {len(tool_list_map)} samples from {dataset_path}")
            except Exception as e:
                logger.warning(f"Failed to load dataset for tool_list extraction: {e}")
        
        # Convert to EvaluationResult objects and recompute metrics
        results = []
        for sample_data in results_data:
            logger.info(f"Recomputing metrics for sample {sample_data.get('sample_id', 0)}/{len(results_data)}")
            sample_id = sample_data.get("sample_id", 0)
            error = sample_data.get("error")
            
            if error:
                # Create error result
                result = EvaluationResult(
                    sample_id=sample_id,
                    ground_truth_answer="",
                    predicted_answer="",
                    ground_truth_tool_calls=[],
                    predicted_tool_calls=[],
                    turn_results=[],
                    error=error
                )
                results.append(result)
                continue
            
            # Convert turn_results
            turn_results = []
            for tr_data in sample_data.get("turn_results", []):
                # Convert tool calls
                gt_tool_calls = [ToolCall.from_dict(tc) for tc in tr_data.get("ground_truth_tool_calls", [])]
                pred_tool_calls = [ToolCall.from_dict(tc) for tc in tr_data.get("predicted_tool_calls", [])]
                
                # Create TurnResult
                turn_result = TurnResult(
                    turn_id=tr_data.get("turn_id", 0),
                    ground_truth_tool_calls=gt_tool_calls,
                    predicted_tool_calls=pred_tool_calls,
                    ground_truth_response=tr_data.get("ground_truth_response"),
                    predicted_response=tr_data.get("predicted_response"),
                    performance_metrics=tr_data.get("performance_metrics", {})
                )
                
                # Get tool_list for this sample
                tool_list = tool_list_map.get(sample_id)
                
                # Recompute metrics for this turn
                temp_result = EvaluationResult(
                    sample_id=sample_id,
                    ground_truth_answer=turn_result.ground_truth_response or "",
                    predicted_answer=turn_result.predicted_response or "",
                    ground_truth_tool_calls=gt_tool_calls,
                    predicted_tool_calls=pred_tool_calls,
                    tool_list=tool_list
                )
                turn_result.metrics = self.metrics_calculator.calculate_all(temp_result)
                turn_results.append(turn_result)
            
            # Create EvaluationResult
            result = EvaluationResult(
                sample_id=sample_id,
                ground_truth_answer=sample_data.get("ground_truth_answer", ""),
                predicted_answer=sample_data.get("predicted_answer", ""),
                ground_truth_tool_calls=[ToolCall.from_dict(tc) for tc in sample_data.get("ground_truth_tool_calls", [])],
                predicted_tool_calls=[ToolCall.from_dict(tc) for tc in sample_data.get("predicted_tool_calls", [])],
                turn_results=turn_results,
                error=error
            )
            results.append(result)
        
        # Aggregate results using existing method
        aggregated = self.aggregate_results(results)
        
        # Save to output file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(aggregated, f, ensure_ascii=False, indent=2)
        
        return aggregated

