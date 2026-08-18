# Copyright 2020 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import json
import math
import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Union, Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.utils.data import Dataset

from transformers.generation.configuration_utils import GenerationConfig
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.integrations.fsdp import is_fsdp_managed_module
from transformers.trainer import Trainer
from transformers.trainer_callback import TrainerCallback, TrainerState
from transformers.trainer_utils import TrainOutput
from transformers.training_args import TrainingArguments
from transformers.utils import is_datasets_available, logging
from transformers.utils.deprecation import deprecate_kwarg


if is_datasets_available():
    import datasets

if TYPE_CHECKING:
    from torch.utils.data import IterableDataset

    from .data.data_collator import DataCollator
    from .feature_extraction_utils import FeatureExtractionMixin
    from .image_processing_utils import BaseImageProcessor
    from .modeling_utils import PreTrainedModel
    from .processing_utils import ProcessorMixin
    from .tokenization_utils_base import PreTrainedTokenizerBase
    from .trainer_callback import TrainerCallback
    from .trainer_utils import EvalPrediction, PredictionOutput
    from .training_args import TrainingArguments


logger = logging.get_logger(__name__)

# Threshold to treat a micro-batch as "no valid labels" (zero loss from model)
_VALID_LOSS_THRESHOLD = 1e-8

# Set CAPSULE_DEBUG_LOSS_CORRECTION=1 or pass --debug_loss_correction to log correction stats at each logging step.


class ValidLossCorrectionCallback(TrainerCallback):
    """
    When using gradient accumulation, micro-batches with no valid labels return 0 loss.
    The Trainer then averages (0 + 0 + ... + real_loss) / grad_accum_steps, which
    under-reports the actual loss. This callback corrects the *logged* loss so it
    is the average only over micro-batches that had valid labels (via on_log),
    and scales the loss for backward so the gradient is averaged over valid micro-batches only.

    How to verify the update is correct:
      1. Logging: With grad_accum>1, pass --debug_loss_correction (or CAPSULE_DEBUG_LOSS_CORRECTION=1)
         and check logs for [CapsuleLossCorrection] lines. corrected_loss should be in a sensible range (e.g. 1-4 for LM).
      2. Consistency: Final train_loss in the summary should match the order of the per-step
         logged loss (not ~16x larger). Check trainer_state.json log_history for the same.
      3. Sanity: With gradient_accumulation_steps=1 the callback is inactive; loss should match
         a run without the callback. With grad_accum=16, compare a short run to grad_accum=1
         (similar loss curve and final metric).
    """

    def __init__(self):
        self._accum_raw_sum = 0.0
        self._accum_valid_count = 0
        self._corrected_loss_sum = 0.0
        self._corrected_loss_steps = 0
        self._total_corrected_loss_sum = 0.0
        self._total_corrected_loss_steps = 0
        # Number of micro-batches with valid labels in the last completed optimizer step (for backward scaling).
        # First step uses grad_accum so scale=1 until we have a real count.
        self._last_num_valid_micro_batches: Optional[int] = None

    def _accumulate(self, trainer: "Trainer") -> None:
        raw_loss = getattr(trainer, "_last_raw_loss", 0.0)
        has_valid = getattr(trainer, "_last_has_valid", True)
        if has_valid:
            self._accum_raw_sum += float(raw_loss)
            self._accum_valid_count += 1

    def on_substep_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: "Any",
        **kwargs,
    ) -> None:
        if getattr(self, "trainer", None) is None or args.gradient_accumulation_steps <= 1:
            return
        self._accumulate(self.trainer)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: "Any",
        **kwargs,
    ) -> None:
        if getattr(self, "trainer", None) is None or args.gradient_accumulation_steps <= 1:
            return
        self._accumulate(self.trainer)
        step_loss = self._accum_raw_sum / max(1, self._accum_valid_count)
        self._corrected_loss_sum += step_loss
        self._corrected_loss_steps += 1
        # Record how many micro-batches had valid labels this optimizer step (for next step's backward scaling).
        self._last_num_valid_micro_batches = self._accum_valid_count
        self._accum_raw_sum = 0.0
        self._accum_valid_count = 0

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: "Any",
        logs: Optional[dict[str, float]] = None,
        **kwargs,
    ) -> None:
        if logs is None or self._corrected_loss_steps == 0:
            return
        corrected = self._corrected_loss_sum / self._corrected_loss_steps
        if "loss" in logs:
            logs["loss"] = round(corrected, 4)
        if os.environ.get("CAPSULE_DEBUG_LOSS_CORRECTION", "") == "1" and state.is_world_process_zero:
            gas = getattr(args, "gradient_accumulation_steps", 1)
            n_valid = self._last_num_valid_micro_batches
            scale = (gas / max(1, n_valid)) if n_valid is not None else None
            logger.info(
                "[CapsuleLossCorrection] step=%s valid_micro_batches=%s corrected_loss=%.4f backward_scale=%s",
                state.global_step,
                n_valid,
                corrected,
                f"{gas}/{max(1, n_valid)}" if scale is not None else "default",
            )
        self._total_corrected_loss_sum += self._corrected_loss_sum
        self._total_corrected_loss_steps += self._corrected_loss_steps
        self._corrected_loss_sum = 0.0
        self._corrected_loss_steps = 0

    def get_corrected_loss_for_log(self) -> Optional[float]:
        """Return corrected loss for current period if available; used by CapsuleTrainer.log() before append."""
        if self._corrected_loss_steps == 0:
            return None
        return round(self._corrected_loss_sum / self._corrected_loss_steps, 4)

    def get_total_corrected_train_loss(self) -> Optional[float]:
        """Return overall corrected train loss (for final summary)."""
        if self._total_corrected_loss_steps == 0:
            return None
        return self._total_corrected_loss_sum / self._total_corrected_loss_steps


class EvalGenerationMetricsCallback(TrainerCallback):
    """
    Callback that runs generation-based evaluation at every eval step, computing
    quality metrics (format accuracy, tool call name/args accuracy, etc.) via
    DefaultMetrics from evaluation/metrics/default_metrics.py.  Results are saved
    as per-step JSON files under ``output_dir/eval_gen_results/``.

    How to use:
        Instantiate and pass in the ``callbacks`` list of CapsuleTrainer::

            cb = EvalGenerationMetricsCallback(
                eval_data_path="path/to/eval.json",
                output_dir=training_args.output_dir,
                processing_class=tokenizer,
            )
            trainer = CapsuleTrainer(..., callbacks=[cb])

    The callback sets ``self.trainer`` lazily from ``CapsuleTrainer.evaluate()``
    so it always has access to the live model and accelerator.
    """

    def __init__(
        self,
        eval_data_path: str,
        output_dir: str,
        processing_class,
        max_eval_gen_samples: int = 50,
        max_new_tokens: int = 256,
        metric_key_prefix: str = "eval_gen",
        compute_metrics: bool = False,
    ):
        self.eval_data_path = eval_data_path
        self.output_dir = output_dir
        self.processing_class = processing_class
        self.max_eval_gen_samples = max_eval_gen_samples
        self.max_new_tokens = max_new_tokens
        self.metric_key_prefix = metric_key_prefix
        self.compute_metrics = compute_metrics
        self.trainer = None          # set by CapsuleTrainer.evaluate()
        self._eval_data = None       # lazy-loaded from file
        self._metrics_calculator = None  # lazy-loaded

    # ------------------------------------------------------------------
    # Data / metrics helpers
    # ------------------------------------------------------------------

    def _load_eval_data(self):
        if self._eval_data is None:
            if not os.path.exists(self.eval_data_path):
                logger.warning(f"[EvalGen] eval_data_path not found: {self.eval_data_path}")
                return []
            with open(self.eval_data_path, "r", encoding="utf-8") as f:
                self._eval_data = json.load(f)
        return self._eval_data

    def _get_metrics_calculator(self):
        if self._metrics_calculator is not None:
            return self._metrics_calculator
        try:
            _eval_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../evaluation")
            )
            if _eval_dir not in sys.path:
                sys.path.insert(0, _eval_dir)
            from evaluation.metrics.default_metrics import MetricsCalculator, DefaultMetrics

            calc = MetricsCalculator()
            calc.register_metric("rouge", DefaultMetrics.calculate_rouge)
            calc.register_metric("format_accuracy", DefaultMetrics.calculate_format_accuracy)
            calc.register_metric("tool_call_name_precision", DefaultMetrics.calculate_tool_call_name_precision)
            calc.register_metric("tool_call_name_recall", DefaultMetrics.calculate_tool_call_name_recall)
            calc.register_metric("tool_call_name_f1", DefaultMetrics.calculate_tool_call_name_f1)
            calc.register_metric("tool_call_name_hallucination", DefaultMetrics.calculate_tool_call_name_hallucination)
            calc.register_metric("tool_call_args_accuracy", DefaultMetrics.calculate_tool_call_args_accuracy)
            calc.register_metric("tool_call_object_precision", DefaultMetrics.calculate_tool_call_object_precision)
            calc.register_metric("tool_call_object_recall", DefaultMetrics.calculate_tool_call_object_recall)
            calc.register_metric("tool_call_object_f1", DefaultMetrics.calculate_tool_call_object_f1)
            self._metrics_calculator = calc
        except Exception as e:
            logger.warning(f"[EvalGen] Could not load DefaultMetrics: {e}")
            return None
        return self._metrics_calculator

    @staticmethod
    def _debug_enabled() -> bool:
        return os.environ.get("CAPSULE_EVAL_GEN_DEBUG", "").lower() in ("1", "true", "yes", "y", "on")

    @staticmethod
    def _debug_max_tasks() -> int:
        raw = os.environ.get("CAPSULE_EVAL_GEN_DEBUG_MAX_TASKS", "5")
        try:
            return max(0, int(raw))
        except Exception:
            return 5

    @staticmethod
    def _tool_call_dicts_equal(a: list[dict], b: list[dict]) -> bool:
        if len(a) != len(b):
            return False
        for left, right in zip(a, b):
            if left.get("name") != right.get("name"):
                return False
            if left.get("arguments", {}) != right.get("arguments", {}):
                return False
        return True

    def _extract_tool_calls_with_evaluator(self, content: str):
        try:
            _eval_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../evaluation")
            )
            if _eval_dir not in sys.path:
                sys.path.insert(0, _eval_dir)
            from evaluation.objs.tool_extractor import QwenToolExtractor

            extractor = QwenToolExtractor()
            tool_calls = [
                {"name": tc.name, "arguments": tc.arguments}
                for tc in extractor.extract_tool_calls(content)
            ]
            answer = extractor.extract_final_answer(content)
            return tool_calls, answer
        except Exception as e:
            logger.warning(f"[EvalGen][Debug] Evaluator parser unavailable: {e}")
            return [], content.strip()

    def _maybe_log_generation_diagnostics(
        self,
        *,
        task: dict,
        tokenizer,
        model,
        enc,
        tool_boundaries: torch.Tensor | None,
        per_tool_boundaries: torch.Tensor | None,
        per_tool_unmask_spans: torch.Tensor | None,
        pred_text: str,
        debug_idx: int,
    ) -> None:
        if not self._debug_enabled() or debug_idx >= self._debug_max_tasks():
            return
        try:
            input_len = enc["input_ids"].shape[1]
            forward_inputs = dict(enc)
            if tool_boundaries is not None:
                forward_inputs["tool_boundaries"] = tool_boundaries
            if per_tool_boundaries is not None:
                forward_inputs["per_tool_boundaries"] = per_tool_boundaries
            if per_tool_unmask_spans is not None:
                forward_inputs["per_tool_unmask_spans"] = per_tool_unmask_spans

            out = model(**forward_inputs, use_cache=False)
            next_logits = out.logits[0, -1].float()
            topk_k = min(5, int(next_logits.shape[-1]))
            topk = torch.topk(next_logits, k=topk_k)
            top_probs = torch.softmax(topk.values, dim=0)
            top_tokens = [
                {
                    "rank": rank + 1,
                    "token_id": int(tok_id),
                    "token": repr(tokenizer.decode([int(tok_id)])),
                    "prob": round(float(prob), 6),
                    "logit": round(float(logit), 6),
                }
                for rank, (tok_id, prob, logit) in enumerate(
                    zip(topk.indices.tolist(), top_probs.tolist(), topk.values.tolist())
                )
            ]
            top12_margin = (
                round(top_tokens[0]["prob"] - top_tokens[1]["prob"], 6)
                if len(top_tokens) >= 2
                else None
            )

            pad_token_id = (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
            generated = model.generate(
                **forward_inputs,
                max_new_tokens=1,
                do_sample=False,
                top_p=1.0,
                use_cache=True,
                pad_token_id=pad_token_id,
            )
            greedy_first_token_id = None
            greedy_first_token = ""
            if generated.shape[1] > input_len:
                greedy_first_token_id = int(generated[0, input_len].item())
                greedy_first_token = tokenizer.decode([greedy_first_token_id])

            inline_tcs, inline_answer = self._extract_tool_calls_inline(pred_text)
            eval_tcs, eval_answer = self._extract_tool_calls_with_evaluator(pred_text)
            parser_mismatch = (
                (not self._tool_call_dicts_equal(inline_tcs, eval_tcs))
                or (inline_answer != eval_answer)
            )

            logger.info(
                "[EvalGen][Debug] sample=%s turn=%s greedy_decode=%s teacher_argmax_id=%s "
                "teacher_argmax_token=%s greedy_first_token_id=%s greedy_first_token=%s "
                "top12_margin=%s parser_mismatch=%s",
                task.get("sample_id"),
                task.get("turn_id"),
                "do_sample=False,temperature=0.0,top_p=1.0",
                top_tokens[0]["token_id"] if top_tokens else None,
                top_tokens[0]["token"] if top_tokens else "",
                greedy_first_token_id,
                repr(greedy_first_token),
                top12_margin,
                parser_mismatch,
            )
            logger.info(
                "[EvalGen][Debug] sample=%s turn=%s top_tokens=%s",
                task.get("sample_id"),
                task.get("turn_id"),
                top_tokens,
            )
            if parser_mismatch:
                logger.warning(
                    "[EvalGen][Debug] sample=%s turn=%s inline_parser=%s eval_parser=%s "
                    "inline_answer=%r eval_answer=%r",
                    task.get("sample_id"),
                    task.get("turn_id"),
                    inline_tcs,
                    eval_tcs,
                    inline_answer,
                    eval_answer,
                )
        except Exception as e:
            logger.warning(
                "[EvalGen][Debug] Diagnostics failed for sample %s turn %s: %s",
                task.get("sample_id"),
                task.get("turn_id"),
                e,
            )

    # ------------------------------------------------------------------
    # Conversation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_gt_tool_calls(value: str) -> list:
        """Parse ground-truth tool call JSON string → list of {name, arguments} dicts."""
        out = []
        try:
            fc_list = json.loads(value)
            if not isinstance(fc_list, list):
                fc_list = [fc_list]
            for fc in fc_list:
                if isinstance(fc, str):
                    fc = json.loads(fc)
                name = fc.get("name", "")
                args = fc.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                out.append({"name": name, "arguments": args})
        except Exception:
            pass
        return out

    @staticmethod
    def _tool_call_context_msg(value: str) -> str:
        """Format a ground-truth function_call value into an assistant content string."""
        try:
            fc_list = json.loads(value)
            if not isinstance(fc_list, list):
                fc_list = [fc_list]
            return f"<tool_call>{json.dumps(fc_list, ensure_ascii=False, indent=2)}</tool_call>"
        except Exception:
            return f"<tool_call>{value}</tool_call>"

    def _collect_all_turns(self, sample: dict, sample_id: int) -> list:
        """
        Walk the full conversation and return a flat list of TurnTask dicts, one per
        model turn that requires a generation call.  All context messages use
        ground-truth prior turns so prompts are fully determined upfront.

        TurnTask keys
        -------------
        messages          list[dict]   – prompt (ground-truth context up to this turn)
        gt_tool_calls     list[dict]   – ground-truth tool calls (function_call turn)
        gt_answer         str          – ground-truth answer (gpt turn)
        tool_list         list|None    – available tools (for hallucination metric)
        sample_id         int
        turn_id           float        – matches Evaluator convention:
                                         hop N tool-call → N
                                         gpt after tool-call obs → N + 0.5
                                         standalone gpt → float(hop_id at that point)
        """
        conversation = sample.get("conversations", [])
        system = sample.get("system", "")
        tools_str = sample.get("tools", "")

        if system and tools_str:
            try:
                _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
                if _root not in sys.path:
                    sys.path.insert(0, _root)
                from utils.data_conversion.sharegpt import incorporate_tools
                system = incorporate_tools(system, tools_str)
            except Exception:
                pass

        tool_list = None
        if tools_str:
            try:
                tl = json.loads(tools_str) if isinstance(tools_str, str) else tools_str
                tool_list = tl if isinstance(tl, list) else None
            except Exception:
                pass

        tasks: list = []
        messages: list = []
        if system:
            messages.append({"role": "system", "content": system})

        hop_id = 0
        i = 0
        while i < len(conversation):
            msg = conversation[i]
            role = msg.get("from", "")
            value = msg.get("value", "")

            if role == "human":
                messages.append({"role": "user", "content": value})
                i += 1

            elif role == "function_call":
                # --- Step 1: tool-call prediction task ---
                tasks.append({
                    "messages": list(messages),
                    "gt_tool_calls": self._parse_gt_tool_calls(value),
                    "gt_answer": "",
                    "tool_list": tool_list,
                    "sample_id": sample_id,
                    "turn_id": float(hop_id),
                })
                # Add GT tool call to context for subsequent turns
                messages.append({"role": "assistant", "content": self._tool_call_context_msg(value)})
                i += 1

                # Consume observation if present
                if i < len(conversation) and conversation[i].get("from") == "observation":
                    obs = conversation[i].get("value", "")
                    messages.append({"role": "user", "content": f"<tool_response>\n{obs}\n</tool_response>"})
                    i += 1

                # --- Step 2: gpt-after-observation prediction task ---
                if i < len(conversation) and conversation[i].get("from") == "gpt":
                    gt_gpt = conversation[i].get("value", "")
                    tasks.append({
                        "messages": list(messages),
                        "gt_tool_calls": [],
                        "gt_answer": gt_gpt,
                        "tool_list": tool_list,
                        "sample_id": sample_id,
                        "turn_id": hop_id + 0.5,
                    })
                    messages.append({"role": "assistant", "content": gt_gpt})
                    i += 1

                hop_id += 1

            elif role == "gpt":
                is_final = (i == len(conversation) - 1)
                tasks.append({
                    "messages": list(messages),
                    "gt_tool_calls": [],
                    "gt_answer": value,
                    "tool_list": tool_list,
                    "sample_id": sample_id,
                    "turn_id": float(hop_id),
                })
                if is_final:
                    break
                messages.append({"role": "assistant", "content": value})
                i += 1

            elif role == "observation":
                messages.append({"role": "user", "content": f"<tool_response>\n{value}\n</tool_response>"})
                i += 1

            else:
                i += 1

        return tasks

    def _extract_tool_calls_inline(self, content: str):
        """Extract tool calls and remaining answer text from a generation string."""
        tool_calls = []
        # Normalize: drop anything after <|im_end|> early to help JSON parsing.
        if "<|im_end|>" in content:
            content = content.split("<|im_end|>", 1)[0]

        for m in re.finditer(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL):
            json_str = m.group(1).strip()
            try:
                parsed = json.loads(json_str)
                items = parsed if isinstance(parsed, list) else [parsed]
                for item in items:
                    if isinstance(item, dict) and "name" in item:
                        args = item.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {}
                        tool_calls.append({"name": item["name"], "arguments": args})
            except Exception:
                pass

        # If the model emitted a raw JSON tool call without <tool_call> wrapper, parse it.
        if not tool_calls:
            candidate = content.strip()
            # strip any leading think blocks
            candidate = re.sub(r"^<think>.*?</think>\s*", "", candidate, flags=re.DOTALL).strip()
            # try parse a full JSON object or array
            try:
                parsed = json.loads(candidate)
                items = parsed if isinstance(parsed, list) else [parsed]
                for item in items:
                    if isinstance(item, dict) and "name" in item:
                        args = item.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {}
                        tool_calls.append({"name": item["name"], "arguments": args})
            except Exception:
                pass

        remaining = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL)
        remaining = re.sub(r"<think>.*?</think>", "", remaining, flags=re.DOTALL)
        return tool_calls, remaining.strip()

    def _compute_turn_metrics(self, task: dict, metrics_calculator) -> dict:
        """Compute quality metrics for a single completed TurnTask (no model needed)."""
        if metrics_calculator is None:
            return {}
        try:
            _eval_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../evaluation")
            )
            if _eval_dir not in sys.path:
                sys.path.insert(0, _eval_dir)
            from evaluation.objs.data_models import EvaluationResult, ToolCall

            pred_tcs = [
                ToolCall(name=tc["name"], arguments=tc.get("arguments", {}))
                for tc in task.get("pred_tool_calls", [])
            ]
            gt_tcs = [
                ToolCall(name=tc["name"], arguments=tc.get("arguments", {}))
                for tc in task.get("gt_tool_calls", [])
            ]
            eval_result = EvaluationResult(
                sample_id=task["sample_id"],
                ground_truth_answer=task.get("gt_answer", ""),
                predicted_answer=task.get("pred_answer", ""),
                ground_truth_tool_calls=gt_tcs,
                predicted_tool_calls=pred_tcs,
                tool_list=task.get("tool_list"),
            )
            return metrics_calculator.calculate_all(eval_result)
        except Exception as e:
            logger.warning(f"[EvalGen] Metrics computation error: {e}")
            return {}

    # ------------------------------------------------------------------
    # Callback entry point
    # ------------------------------------------------------------------

    def on_evaluate(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        if self.trainer is None:
            return
        if not self.compute_metrics:
            return
        try:
            self._run_generation_eval(state)
        except Exception as e:
            logger.warning(f"[EvalGen] Generation eval failed at step {state.global_step}: {e}")
            import traceback
            logger.warning(traceback.format_exc())

    @torch.no_grad()
    def _run_generation_eval(self, state):
        tokenizer = self.processing_class
        if tokenizer is None:
            logger.warning("[EvalGen] No tokenizer, skipping generation eval")
            return

        # Prefer evaluating exactly the held-out eval split when available.
        # Note: trainer.eval_dataset is usually a processed/tokenized dataset (no raw "conversations"),
        # so we use its "index" column to select raw samples from eval_data_path.
        eval_data = None
        if self.trainer is not None:
            ds = getattr(self.trainer, "eval_dataset", None)
            if ds is not None:
                try:
                    n = len(ds)
                    # Case A: eval_dataset already contains raw conversations (rare)
                    try:
                        first = ds[0]
                    except Exception:
                        first = None
                    if isinstance(first, dict) and "conversations" in first:
                        eval_data = [ds[i] for i in range(n)]
                        logger.info(
                            "[EvalGen] Using trainer.eval_dataset raw samples (%d)", n
                        )
                    else:
                        # Case B (common): eval_dataset is processed features; use its index mapping
                        raw = self._load_eval_data()
                        idxs = []
                        for i in range(n):
                            ex = ds[i]
                            if isinstance(ex, dict) and "index" in ex:
                                try:
                                    idxs.append(int(ex["index"]))
                                except Exception:
                                    pass
                        idxs = [i for i in idxs if 0 <= i < len(raw)]
                        eval_data = [raw[i] for i in idxs]
                        logger.info(
                            "[EvalGen] Using trainer.eval_dataset indices (%d samples) → raw json (%d/%d)",
                            n,
                            len(eval_data),
                            len(raw),
                        )
                except Exception as e:
                    logger.warning(
                        "[EvalGen] Could not iterate trainer.eval_dataset; falling back to eval_data_path: %s",
                        e,
                    )

        if eval_data is None:
            eval_data = self._load_eval_data()
            logger.info("[EvalGen] Using eval_data_path=%s for generation eval", self.eval_data_path)

        if not eval_data:
            return

        metrics_calculator = self._get_metrics_calculator() if self.compute_metrics else None
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        model.eval()

        samples = eval_data[: self.max_eval_gen_samples]

        # ----------------------------------------------------------------
        # Phase 1: collect all turn tasks across all samples in one pass.
        # Every prompt is fully determined by ground-truth context, so all
        # tasks are independent and can be enumerated before any generation.
        # ----------------------------------------------------------------
        all_tasks: list = []
        for sample_id, sample in enumerate(samples):
            try:
                tasks = self._collect_all_turns(sample, sample_id)
                all_tasks.extend(tasks)
            except Exception as e:
                logger.warning(f"[EvalGen] _collect_all_turns failed for sample {sample_id}: {e}")

        logger.info(
            f"[EvalGen] step={state.global_step}: {len(samples)} samples → {len(all_tasks)} turn tasks"
        )

        # ----------------------------------------------------------------
        # Phase 2: generate for every task (sequential; single model loop).
        # ----------------------------------------------------------------
        step = state.global_step
        save_dir = os.path.join(self.output_dir, "eval_gen_results")
        os.makedirs(save_dir, exist_ok=True)

        # Use the exact same prompt-building + generation path as evaluation/objs/api_client.py
        # so evaluation stays consistent with the main evaluator/client.
        try:
            from evaluation.objs.api_client import LocalModelClient

            chat_client = LocalModelClient.__new__(LocalModelClient)  # bypass checkpoint-loading __init__
            chat_client.model = model
            chat_client.tokenizer = tokenizer
            chat_client.model_type = "capsule"
            try:
                chat_client.device = "cuda" if str(model.device).startswith("cuda") else "cpu"
            except Exception:
                chat_client.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception as e:
            chat_client = None
            logger.warning(f"[EvalGen] Could not init LocalModelClient-style chat: {e}")

        try:
            from utils.data_conversion.sharegpt import REASONING_PART, apply_chat_template_sharegpt
        except Exception:
            apply_chat_template_sharegpt = None
            REASONING_PART = ""

        if self._debug_enabled():
            logger.info(
                "[EvalGen][Debug] Enabled with max_tasks=%s",
                self._debug_max_tasks(),
            )

        for debug_idx, task in enumerate(all_tasks):
            try:
                # Build prompt exactly like LocalModelClient.chat() does, so what we log
                # is identical to what generation sees.
                msgs = task["messages"]
                system = ""
                if msgs and msgs[0].get("role") == "system":
                    system = msgs[0].get("content", "") or ""
                tools_payload = ""
                try:
                    tl = task.get("tool_list")
                    if tl:
                        tools_payload = json.dumps(tl, ensure_ascii=False)
                except Exception:
                    tools_payload = ""

                tool_boundaries = None
                per_tool_tensor = None
                unmask_tensor = None
                if chat_client is not None:
                    tools_for_prepare = task.get("tool_list") or None
                    input_text, enc = chat_client.prepare_capsule_chat_inputs(
                        msgs, tools_for_prepare
                    )
                    tool_boundaries = enc.get("tool_boundaries")
                    per_tool_tensor = enc.get("per_tool_boundaries")
                    unmask_tensor = enc.get("per_tool_unmask_spans")
                elif apply_chat_template_sharegpt is not None:
                    (
                        prompt,
                        tools_start_idx,
                        tools_end_idx,
                        per_tool_boundaries,
                        unmask_spans,
                        per_tool_subspans,
                    ) = apply_chat_template_sharegpt(
                        tokenizer,
                        msgs,
                        system=system,
                        tools=tools_payload,
                        compress_tool_names=getattr(
                            model.config, "capsule_designated_compress_tool_names", False
                        ),
                        compress_arg_names=getattr(
                            model.config, "capsule_designated_compress_arg_names", False
                        ),
                        compress_sl_tokens=getattr(
                            model.config, "capsule_designated_compress_sl_tokens", True
                        ),
                        salient_tokens_json_path=getattr(
                            model.config, "capsule_designated_salient_tokens_json_path", None
                        ),
                        salient_positions_json_path=getattr(
                            model.config, "capsule_designated_salient_positions_json_path", None
                        ),
                        salient_position_window_frac=(
                            0.02
                            if getattr(
                                model.config, "capsule_designated_salient_position_window_frac", None
                            )
                            is None
                            else float(
                                getattr(
                                    model.config, "capsule_designated_salient_position_window_frac"
                                )
                            )
                        ),
                        salient_position_random_seed=(
                            None
                            if getattr(
                                model.config, "capsule_designated_salient_position_random_seed", None
                            )
                            is None
                            else int(
                                getattr(
                                    model.config, "capsule_designated_salient_position_random_seed"
                                )
                            )
                        ),
                        content_tool_name=getattr(
                            model.config,
                            "capsule_designated_content_tool_name",
                            False,
                        ),
                        compress_tool_description=bool(getattr(
                            model.config, "capsule_designated_compress_tool_description", False
                        )),
                        compress_arg_description=bool(getattr(
                            model.config,
                            "capsule_designated_compress_arg_description",
                            getattr(model.config, "capsule_designated_compress_tool_description", False),
                        )),
                        compress_tool_arg_types=bool(getattr(
                            model.config, "capsule_designated_compress_tool_arg_types", False
                        )),
                        compress_tool_arg_required=bool(getattr(
                            model.config, "capsule_designated_compress_tool_arg_required", False
                        )),
                        compress_tool_arg_constraints=bool(getattr(
                            model.config, "capsule_designated_compress_tool_arg_constraints", False
                        )),
                        compress_tool_arg_extra_fields=bool(getattr(
                            model.config, "capsule_designated_compress_tool_arg_extra_fields", False
                        )),
                        args_saliency=bool(getattr(model.config, "capsule_args_saliency", False)),
                        args_saliency_path=getattr(model.config, "capsule_args_saliency_path", None),
                        args_salience_window_frac=(
                            0.02
                            if getattr(model.config, "capsule_args_salience_window_frac", None)
                            is None
                            else float(getattr(model.config, "capsule_args_salience_window_frac"))
                        ),
                        args_salience_window_n=(
                            None
                            if getattr(model.config, "capsule_args_salience_window_n", None) is None
                            else int(getattr(model.config, "capsule_args_salience_window_n"))
                        ),
                        existing_token_position=getattr(
                            model.config, "capsule_existing_token_position", None
                        ),
                    )
                    input_text = prompt + f"<|im_start|>assistant\n{REASONING_PART}"
                    enc = tokenizer(input_text, return_tensors="pt").to(model.device)
                    if tools_payload and tools_start_idx >= 0 and tools_end_idx > tools_start_idx:
                        tool_boundaries = torch.tensor(
                            [[tools_start_idx, tools_end_idx]],
                            dtype=torch.long,
                            device=model.device,
                        )
                    if per_tool_boundaries:
                        per_tool_tensor = torch.full(
                            (1, len(per_tool_boundaries), 2),
                            -1,
                            dtype=torch.long,
                            device=model.device,
                        )
                        for t_idx, (t_start, t_end) in enumerate(per_tool_boundaries):
                            per_tool_tensor[0, t_idx, 0] = t_start
                            per_tool_tensor[0, t_idx, 1] = t_end
                        max_spans = max((len(row) for row in unmask_spans), default=1)
                        max_spans = max(1, max_spans)
                        unmask_tensor = torch.full(
                            (1, len(per_tool_boundaries), max_spans, 2),
                            -1,
                            dtype=torch.long,
                            device=model.device,
                        )
                        for t_idx, spans in enumerate(unmask_spans):
                            for s_idx, span in enumerate((spans or [])[:max_spans]):
                                if len(span) >= 2:
                                    unmask_tensor[0, t_idx, s_idx, 0] = int(span[0])
                                    unmask_tensor[0, t_idx, s_idx, 1] = int(span[1])
                        enc["per_tool_boundaries"] = per_tool_tensor
                        enc["per_tool_unmask_spans"] = unmask_tensor
                else:
                    # Fallback: best-effort template (may diverge from evaluator)
                    input_text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    enc = tokenizer(input_text, return_tensors="pt").to(model.device)
                task["input_text"] = input_text
                if state.is_world_process_zero:
                    preview = input_text.replace("\n", "\\n")
                    logger.info(
                        "[EvalGen] prompt step=%s sample=%s turn=%s chars=%d",
                        step,
                        task.get("sample_id"),
                        task.get("turn_id"),
                        len(input_text),
                    )

                # Same tensors as ``LocalModelClient.chat`` (prepare + generate, no duplicate tokenize).
                if chat_client is not None:
                    pred_text = chat_client.generate_capsule_completion(
                        enc,
                        max_new_tokens=self.max_new_tokens,
                        temperature=0.0,
                        top_p=1.0,
                    )
                else:
                    input_len = enc["input_ids"].shape[1]
                    output_ids = model.generate(
                        **enc,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    pred_text = tokenizer.decode(
                        output_ids[0][input_len:], skip_special_tokens=False
                    )
                self._maybe_log_generation_diagnostics(
                    task=task,
                    tokenizer=tokenizer,
                    model=model,
                    enc=enc,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_tensor,
                    per_tool_unmask_spans=unmask_tensor,
                    pred_text=pred_text,
                    debug_idx=debug_idx,
                )
                pred_tool_calls, pred_answer = self._extract_tool_calls_inline(pred_text)
                task["pred_tool_calls"] = pred_tool_calls
                task["pred_answer"] = pred_answer
                task["pred_text"] = pred_text
            except Exception as e:
                logger.warning(
                    f"[EvalGen] Generation failed for sample {task['sample_id']} "
                    f"turn {task['turn_id']}: {e}"
                )
                task["pred_tool_calls"] = []
                task["pred_answer"] = ""
                task["pred_text"] = ""
                task["input_text"] = task.get("input_text", "")

        # ----------------------------------------------------------------
        # Phase 3: compute metrics for all tasks (no model needed).
        # ----------------------------------------------------------------
        if self.compute_metrics:
            for task in all_tasks:
                task["metrics"] = self._compute_turn_metrics(task, metrics_calculator)
        else:
            for task in all_tasks:
                task["metrics"] = {}

        # ----------------------------------------------------------------
        # Phase 4: reassemble per-sample structure + aggregate.
        # ----------------------------------------------------------------
        # Group turns by sample_id, preserving insertion order
        sample_turns: dict = {}
        for task in all_tasks:
            sid = task["sample_id"]
            sample_turns.setdefault(sid, []).append(task)

        all_results = []
        metric_aggregator: dict = {}
        for sid in sorted(sample_turns.keys()):
            turn_results = []
            for task in sample_turns[sid]:
                gt_tcs = task.get("gt_tool_calls", [])
                turn_results.append({
                    "turn_id": task["turn_id"],
                    "metrics": task.get("metrics", {}),
                    "ground_truth_tool_calls": gt_tcs,
                    "predicted_tool_calls": task.get("pred_tool_calls", []),
                    "ground_truth_response": task.get("gt_answer") or None,
                    "predicted_response": task.get("pred_text", ""),
                })
                for k, v in task.get("metrics", {}).items():
                    if v != -1.0:
                        metric_aggregator.setdefault(k, []).append(v)
            all_results.append({"sample_id": sid, "turn_results": turn_results})

        agg_metrics: dict = {}
        for k, vals in metric_aggregator.items():
            if vals:
                mean = sum(vals) / len(vals)
                std = (sum((x - mean) ** 2 for x in vals) / len(vals)) ** 0.5
                agg_metrics[k] = {"mean": round(mean, 4), "std": round(std, 4), "n": len(vals)}

        detail_path = os.path.join(save_dir, f"eval_gen_results_step_{step}.json")
        with open(detail_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

        summary_path = os.path.join(save_dir, f"eval_gen_summary_step_{step}.json")
        n_turns = len(all_tasks)
        n_samples = len(all_results)
        summary = {
            "step": step,
            "num_samples": n_samples,
            "num_turns": n_turns,
            "metrics": agg_metrics,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        agg_flat = {k: round(v["mean"], 4) for k, v in agg_metrics.items()}
        logger.info(
            f"[EvalGen] step={step}: {n_samples} samples / {n_turns} turns evaluated, "
            f"metrics={agg_flat}"
        )
        logger.info(f"[EvalGen] Results saved to {detail_path}")


class CapsuleTrainer(Trainer):
    @deprecate_kwarg("tokenizer", new_name="processing_class", version="5.0.0", raise_if_both_names=True)
    def __init__(
        self,
        model: Optional[Union["PreTrainedModel", nn.Module]] = None,
        args: Optional["TrainingArguments"] = None,
        data_collator: Optional["DataCollator"] = None,
        train_dataset: Optional[Union[Dataset, "IterableDataset", "datasets.Dataset"]] = None,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
        processing_class: Optional[
            Union["PreTrainedTokenizerBase", "BaseImageProcessor", "FeatureExtractionMixin", "ProcessorMixin"]
        ] = None,
        model_init: Optional[Callable[[], "PreTrainedModel"]] = None,
        compute_loss_func: Optional[Callable] = None,
        compute_metrics: Optional[Callable[["EvalPrediction"], dict]] = None,
        callbacks: Optional[list["TrainerCallback"]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        preprocess_logits_for_metrics: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ):
        valid_loss_callback = ValidLossCorrectionCallback()
        callbacks = list(callbacks or []) + [valid_loss_callback]
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            model_init=model_init,
            compute_loss_func=compute_loss_func,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )
        self._valid_loss_callback = valid_loss_callback

        # Override self.model.generation_config if a GenerationConfig is specified in args.
        # Priority: args.generation_config > model.generation_config > default GenerationConfig.
        if self.args.generation_config is not None:
            gen_config = self.load_generation_config(self.args.generation_config)
            self.model.generation_config = gen_config

    @staticmethod
    def load_generation_config(gen_config_arg: Union[str, GenerationConfig]) -> GenerationConfig:
        """
        Loads a `~generation.GenerationConfig` from the `Seq2SeqTrainingArguments.generation_config` arguments.

        Args:
            gen_config_arg (`str` or [`~generation.GenerationConfig]`):
                `Seq2SeqTrainingArguments.generation_config` argument.

        Returns:
            A `~generation.GenerationConfig`.
        """

        # GenerationConfig provided, nothing to do
        if isinstance(gen_config_arg, GenerationConfig):
            gen_config = deepcopy(gen_config_arg)
        else:
            # str or Path
            pretrained_model_name = Path(gen_config_arg) if isinstance(gen_config_arg, str) else gen_config_arg
            config_file_name = None

            # Figuring if it is path pointing to a file, pointing to a directory or else a model id or URL
            # This step is required in order to determine config_file_name
            if pretrained_model_name.is_file():
                config_file_name = pretrained_model_name.name
                pretrained_model_name = pretrained_model_name.parent
            # dir path
            elif pretrained_model_name.is_dir():
                pass
            # model id or URL
            else:
                pretrained_model_name = gen_config_arg

            gen_config = GenerationConfig.from_pretrained(pretrained_model_name, config_file_name)

        # Strict validation to fail early. `GenerationConfig.save_pretrained()`, run at the end of training, throws
        # an exception if there are warnings at validation time.
        try:
            gen_config.validate(strict=True)
        except ValueError as exc:
            raise ValueError(str(exc) + "\n\nFix these issues to train your model.")

        return gen_config

    def _get_tool_call_token_sequences(self) -> Tuple[list, list]:
        """Cache token-ID sequences for ``<tool_call>`` / ``</tool_call>`` (fallback only).

        Standalone ``encode("<tool_call>")`` can differ from how the same characters are
        tokenized inside a longer assistant span (BPE merges across the ``>`` boundary).
        Prefer :meth:`_get_tool_call_mask` which uses supervised spans + text/offsets.
        """
        if not hasattr(self, "_tool_call_start_ids"):
            tok = self.processing_class
            if tok is not None:
                self._tool_call_start_ids = tok.encode("<tool_call>", add_special_tokens=False)
                self._tool_call_end_ids = tok.encode("</tool_call>", add_special_tokens=False)
            else:
                self._tool_call_start_ids = []
                self._tool_call_end_ids = []
        return self._tool_call_start_ids, self._tool_call_end_ids

    _TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
    # String value of the JSON "name" field inside a tool_call block (content only, no surrounding quotes).
    _TOOL_NAME_JSON_RE = re.compile(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
    # String value of the JSON "arguments" field when arguments is a JSON-encoded string.
    _TOOL_ARGS_JSON_STRING_RE = re.compile(
        r'"arguments"\s*:\s*"((?:[^"\\]|\\.)*)"'
    )
    _TOOL_ARGS_KEY_RE = re.compile(r'"arguments"\s*:\s*')

    @staticmethod
    def _skip_ws_json(s: str, i: int) -> int:
        n = len(s)
        while i < n and s[i].isspace():
            i += 1
        return i

    @staticmethod
    def _skip_json_string_json(s: str, start: int) -> int:
        if start >= len(s) or s[start] != '"':
            return start
        i = start + 1
        n = len(s)
        while i < n:
            ch = s[i]
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                return i + 1
            i += 1
        return n

    @classmethod
    def _json_value_end_json(cls, s: str, i: int) -> int:
        """Return index immediately after the JSON value starting at ``i``."""
        i = cls._skip_ws_json(s, i)
        if i >= len(s):
            return i
        c = s[i]
        if c == '"':
            return cls._skip_json_string_json(s, i)
        if c == "{":
            depth = 0
            j = i
            n = len(s)
            while j < n:
                if s[j] == '"':
                    j = cls._skip_json_string_json(s, j)
                    continue
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return j + 1
                j += 1
            return n
        if c == "[":
            depth = 0
            j = i
            n = len(s)
            while j < n:
                if s[j] == '"':
                    j = cls._skip_json_string_json(s, j)
                    continue
                if s[j] == "[":
                    depth += 1
                elif s[j] == "]":
                    depth -= 1
                    if depth == 0:
                        return j + 1
                j += 1
            return n
        j = i
        n = len(s)
        while j < n and s[j] not in ",}]\r\n\t ":
            j += 1
        return j

    def _tool_arguments_value_char_spans(self, block: str) -> list[tuple[int, int]]:
        """Character spans for JSON ``arguments`` values inside one ``<tool_call>`` block."""
        spans: list[tuple[int, int]] = []
        for m in self._TOOL_ARGS_JSON_STRING_RE.finditer(block):
            c0, c1 = m.start(1), m.end(1)
            if c0 < c1:
                spans.append((c0, c1))
        for m in self._TOOL_ARGS_KEY_RE.finditer(block):
            i = self._skip_ws_json(block, m.end())
            if i >= len(block):
                continue
            if block[i] == '"':
                continue
            v0 = i
            v1 = self._json_value_end_json(block, i)
            if v1 > v0:
                spans.append((v0, v1))
        return spans

    def _get_tool_call_mask(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return ``mask[b, t] == True`` for tokens inside ``<tool_call>…</tool_call>`` in
        the **supervised** (``labels != -100``) regions.

        Matching standalone ``encode("<tool_call>")`` against full ``input_ids`` often
        fails because BPE merges tag boundaries with the JSON that follows. We therefore
        scan each **contiguous supervised span** (same segments as ``label_ids`` in the
        collator), decode to text, apply a regex, then map character spans back to token
        indices via ``offset_mapping`` or a sub-span id fallback.
        """
        B, T = input_ids.shape
        mask = torch.zeros(B, T, dtype=torch.bool, device=input_ids.device)
        tok = self.processing_class
        if tok is None or labels.shape != input_ids.shape:
            return mask

        for b in range(B):
            lb = labels[b]
            valid_idx = (lb != -100).nonzero(as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                continue
            v = valid_idx.tolist()
            runs: list[tuple[int, int]] = []
            rs = v[0]
            rp = v[0]
            for i in range(1, len(v)):
                if v[i] != rp + 1:
                    runs.append((rs, rp))
                    rs = v[i]
                rp = v[i]
            runs.append((rs, rp))

            for s, e in runs:
                sub_ids = input_ids[b, s : e + 1].detach().cpu().tolist()
                sub_text = tok.decode(sub_ids, skip_special_tokens=False)
                for m in self._TOOL_CALL_BLOCK_RE.finditer(sub_text):
                    c0, c1 = m.span()
                    marked = self._tool_call_token_indices_from_span(
                        tok, sub_text, sub_ids, c0, c1
                    )
                    for j in marked:
                        if 0 <= j < (e - s + 1):
                            mask[b, s + j] = True

        return mask

    def _get_tool_name_mask(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return ``mask[b, t] == True`` only for tokens that fall inside the **JSON string value**
        of each ``"name"`` field within ``<tool_call>…</tool_call>``, in supervised regions.

        This is a strict subset of :meth:`_get_tool_call_mask` and is meant to surface
        name-specific difficulty when overall ``<tool_call>`` loss stays flat.
        """
        B, T = input_ids.shape
        mask = torch.zeros(B, T, dtype=torch.bool, device=input_ids.device)
        tok = self.processing_class
        if tok is None or labels.shape != input_ids.shape:
            return mask

        for b in range(B):
            lb = labels[b]
            valid_idx = (lb != -100).nonzero(as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                continue
            v = valid_idx.tolist()
            runs: list[tuple[int, int]] = []
            rs = v[0]
            rp = v[0]
            for i in range(1, len(v)):
                if v[i] != rp + 1:
                    runs.append((rs, rp))
                    rs = v[i]
                rp = v[i]
            runs.append((rs, rp))

            for s, e in runs:
                sub_ids = input_ids[b, s : e + 1].detach().cpu().tolist()
                sub_text = tok.decode(sub_ids, skip_special_tokens=False)
                for m in self._TOOL_CALL_BLOCK_RE.finditer(sub_text):
                    block = m.group(0)
                    block_char0 = m.start()
                    for nm in self._TOOL_NAME_JSON_RE.finditer(block):
                        # Span of the unquoted tool name characters in sub_text.
                        c0 = block_char0 + nm.start(1)
                        c1 = block_char0 + nm.end(1)
                        if c0 >= c1:
                            continue
                        marked = self._tool_call_token_indices_from_span(
                            tok, sub_text, sub_ids, c0, c1
                        )
                        for j in marked:
                            if 0 <= j < (e - s + 1):
                                mask[b, s + j] = True

        return mask

    def _get_tool_arguments_mask(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return ``mask[b, t] == True`` only for tokens inside the JSON **value** of each
        ``"arguments"`` field within ``<tool_call>…</tool_call>``, in supervised regions.

        Handles string-encoded arguments (escaped JSON string) and object/array values
        after ``"arguments":``. Complements :meth:`_get_tool_name_mask`.
        """
        B, T = input_ids.shape
        mask = torch.zeros(B, T, dtype=torch.bool, device=input_ids.device)
        tok = self.processing_class
        if tok is None or labels.shape != input_ids.shape:
            return mask

        for b in range(B):
            lb = labels[b]
            valid_idx = (lb != -100).nonzero(as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                continue
            v = valid_idx.tolist()
            runs: list[tuple[int, int]] = []
            rs = v[0]
            rp = v[0]
            for i in range(1, len(v)):
                if v[i] != rp + 1:
                    runs.append((rs, rp))
                    rs = v[i]
                rp = v[i]
            runs.append((rs, rp))

            for s, e in runs:
                sub_ids = input_ids[b, s : e + 1].detach().cpu().tolist()
                sub_text = tok.decode(sub_ids, skip_special_tokens=False)
                for m in self._TOOL_CALL_BLOCK_RE.finditer(sub_text):
                    block = m.group(0)
                    block_char0 = m.start()
                    for c0, c1 in self._tool_arguments_value_char_spans(block):
                        marked = self._tool_call_token_indices_from_span(
                            tok, sub_text, sub_ids, block_char0 + c0, block_char0 + c1
                        )
                        for j in marked:
                            if 0 <= j < (e - s + 1):
                                mask[b, s + j] = True

        return mask

    def _get_tool_call_format_mask(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Tokens for **tool-call format** in supervised spans that contain
        ``<tool_call>…</tool_call>``: XML tags and JSON structure, excluding
        ``"name"`` / ``"arguments"`` value tokens (see :meth:`_get_tool_name_mask`,
        :meth:`_get_tool_arguments_mask`).
        """
        tc_mask = self._get_tool_call_mask(input_ids, labels)
        if not tc_mask.any():
            return tc_mask
        tn_mask = self._get_tool_name_mask(input_ids, labels)
        ta_mask = self._get_tool_arguments_mask(input_ids, labels)
        return tc_mask & ~tn_mask & ~ta_mask

    def _get_direct_answer_format_mask(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Tokens for **direct-answer format**: all supervised tokens in spans that
        do **not** contain a ``<tool_call>`` block (``gpt`` / plain-text turns).
        """
        B, T = input_ids.shape
        mask = torch.zeros(B, T, dtype=torch.bool, device=input_ids.device)
        tok = self.processing_class
        if tok is None or labels.shape != input_ids.shape:
            return mask

        for b in range(B):
            lb = labels[b]
            valid_idx = (lb != -100).nonzero(as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                continue
            v = valid_idx.tolist()
            runs: list[tuple[int, int]] = []
            rs = v[0]
            rp = v[0]
            for i in range(1, len(v)):
                if v[i] != rp + 1:
                    runs.append((rs, rp))
                    rs = v[i]
                rp = v[i]
            runs.append((rs, rp))

            for s, e in runs:
                sub_ids = input_ids[b, s : e + 1].detach().cpu().tolist()
                sub_text = tok.decode(sub_ids, skip_special_tokens=False)
                if self._TOOL_CALL_BLOCK_RE.search(sub_text):
                    continue
                for t in range(s, e + 1):
                    if labels[b, t].item() != -100:
                        mask[b, t] = True

        return mask

    def _tool_call_token_indices_from_span(
        self,
        tok: Any,
        sub_text: str,
        sub_ids: list,
        char_start: int,
        char_end: int,
    ) -> list[int]:
        """Map ``[char_start, char_end)`` in ``sub_text`` to token indices within ``sub_ids``."""
        out: list[int] = []
        try:
            enc = tok(
                sub_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            ids2 = enc["input_ids"]
            offsets = enc.get("offset_mapping")
            if offsets and len(ids2) == len(sub_ids):
                for j, (ts, te) in enumerate(offsets):
                    if te <= char_start or ts >= char_end:
                        continue
                    out.append(j)
                if out:
                    return out
        except Exception:
            pass

        # Fallback: contiguous id match for opening/closing tags inside this span
        start_ids, end_ids = self._get_tool_call_token_sequences()
        if not start_ids or not end_ids:
            return out
        L = len(sub_ids)
        i = 0
        s_len, e_len = len(start_ids), len(end_ids)
        while i < L:
            if i + s_len <= L and sub_ids[i : i + s_len] == start_ids:
                j = i + s_len
                found_end = False
                while j < L:
                    if j + e_len <= L and sub_ids[j : j + e_len] == end_ids:
                        out.extend(range(i, j + e_len))
                        i = j + e_len
                        found_end = True
                        break
                    j += 1
                if not found_end:
                    i += 1
            else:
                i += 1
        return out

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        # Do not gate on ``model.training``: DeepSpeed's engine wrapper often keeps
        # ``training=False`` even during ``training_step``, which would skip mask injection.
        unwrapped = self.accelerator.unwrap_model(model)
        cfg = getattr(unwrapped, "config", None) or getattr(model, "config", None)
        if cfg is not None:
            tool_field = str(
                getattr(cfg, "capsule_tool_field_loss", "name") or "name"
            ).lower()
            tool_field_only = bool(
                getattr(cfg, "capsule_tool_field_only_loss", False)
            )
            lambda_field = float(
                getattr(cfg, "capsule_tool_field_loss_weight", 0.0) or 0.0
            )
            if tool_field != "none" and (tool_field_only or lambda_field > 0.0):
                labels = inputs.get("labels")
                input_ids = inputs.get("input_ids")
                if labels is not None and input_ids is not None:
                    if tool_field == "name":
                        inputs["tool_target_loss_mask"] = self._get_tool_name_mask(
                            input_ids, labels
                        )
                    elif tool_field == "call":
                        inputs["tool_target_loss_mask"] = self._get_tool_call_mask(
                            input_ids, labels
                        )
                    else:
                        logger.warning(
                            "Unknown capsule_tool_field_loss=%r; expected name, call, or none",
                            tool_field,
                        )
        out = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        if return_outputs:
            loss, outputs = out
        else:
            loss = out
        if loss is not None and loss.numel() == 1:
            raw = loss.detach().float().item()
            self._last_raw_loss = raw
            self._last_has_valid = raw > _VALID_LOSS_THRESHOLD
        else:
            self._last_raw_loss = 0.0
            self._last_has_valid = False
        # Scale loss for backward so gradient is average over valid micro-batches only (uses previous step's count).
        if (
            getattr(self, "_scale_loss_for_backward", False)
            and loss is not None
            and self._last_has_valid
        ):
            n_valid = getattr(
                self._valid_loss_callback,
                "_last_num_valid_micro_batches",
                None,
            )
            if n_valid is not None and n_valid >= 1:
                gas = self.current_gradient_accumulation_steps
                scale = gas / n_valid
                loss = loss * scale
                if return_outputs:
                    out = (loss, outputs)
                else:
                    out = loss
        return out

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._valid_loss_callback.trainer = self
        # So that compute_loss can scale loss for backward (avg over valid micro-batches from previous step).
        self._scale_loss_for_backward = True
        try:
            loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        finally:
            self._scale_loss_for_backward = False
        self._last_tr_loss_step = loss
        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        # Apply corrected loss before parent appends to log_history (parent does append then on_log).
        corrected = self._valid_loss_callback.get_corrected_loss_for_log()
        if corrected is not None and "loss" in logs:
            logs["loss"] = corrected
        # Final summary uses "train_loss"; use total corrected average so trainer_state.json and return value are correct.
        total_corrected = self._valid_loss_callback.get_total_corrected_train_loss()
        if total_corrected is not None and "train_loss" in logs:
            logs["train_loss"] = total_corrected
        super().log(logs, start_time)

    def train(
        self,
        resume_from_checkpoint: Optional[Union[str, bool]] = None,
        trial: Any = None,
        ignore_keys_for_eval: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> TrainOutput:
        result = super().train(
            resume_from_checkpoint=resume_from_checkpoint,
            trial=trial,
            ignore_keys_for_eval=ignore_keys_for_eval,
            **kwargs,
        )
        total_corrected = self._valid_loss_callback.get_total_corrected_train_loss()
        if total_corrected is not None:
            return TrainOutput(
                result.global_step,
                total_corrected,
                {**result.metrics, "train_loss": total_corrected},
            )
        return result

    @torch.no_grad()
    def evaluate(
        self,
        eval_dataset: Optional[Dataset] = None,
        ignore_keys: Optional[list[str]] = None,
        metric_key_prefix: str = "eval",
        **gen_kwargs,
    ) -> dict[str, float]:
        """Evaluate by accumulating per-batch model losses and computing perplexity.

        In addition to the overall loss/perplexity, extra forward passes with
        labels masked to (1) all ``<tool_call>…</tool_call>`` tokens, (2) only
        tokens inside JSON ``"name": "…"`` string values, and (3) only tokens
        inside JSON ``"arguments"`` values, and (4) format tokens for tool-call
        vs direct-answer turns produce ``eval_tool_call_*``, ``eval_tool_name_*``,
        ``eval_tool_argument_*``, and ``eval_format_*`` metrics in
        ``trainer_state.json``.  Format metrics split tool-call structure/tags
        (``function_call`` turns) from plain-text spans (``gpt`` turns).

        The model's forward already expands labels with the exact capsule_indices
        and returns the correct loss. We just iterate eval batches, call model(**inputs),
        and accumulate output.loss. No logit gathering (no OOM), no label reconstruction.
        """
        self._memory_tracker.start()

        # Provide trainer reference to EvalGenerationMetricsCallback instances.
        for cb in self.callback_handler.callbacks:
            if isinstance(cb, EvalGenerationMetricsCallback) and cb.trainer is None:
                cb.trainer = self

        if eval_dataset is None and self.eval_dataset is None:
            return {}

        dataloader = self.get_eval_dataloader(eval_dataset)
        model = self._wrap_model(self.model, training=False, dataloader=dataloader)
        model.eval()

        # Accumulators for overall loss
        all_loss: list = []
        all_valid_tokens: list = []
        # Accumulators for <tool_call> region loss
        all_tc_loss: list = []
        all_tc_tokens: list = []
        # Accumulators for JSON tool "name" string value tokens only
        all_tn_loss: list = []
        all_tn_tokens: list = []
        # Accumulators for JSON tool "arguments" value tokens only
        all_ta_loss: list = []
        all_ta_tokens: list = []
        # Format: tool-call structure/tags (function_call turns)
        all_fc_loss: list = []
        all_fc_tokens: list = []
        # Format: plain-text supervised spans (direct-answer gpt turns)
        all_da_loss: list = []
        all_da_tokens: list = []

        for inputs in dataloader:
            inputs = self._prepare_inputs(inputs)
            inputs.pop("length", None)
            inputs.pop("index", None)

            outputs = model(**inputs)
            loss = outputs.loss

            # Reuse capsule placement from the main forward for masked-label breakdown
            # passes so attention_topk is not recomputed with subset-only label queries.
            capsule_override = None
            try:
                inner = model.model if hasattr(model, "model") else model
                capsule_override = getattr(inner, "_last_capsule_indices", None)
            except Exception:
                pass
            subset_extra = (
                {"capsule_indices_override": capsule_override}
                if capsule_override is not None
                else {}
            )

            if loss is not None:
                labels = inputs.get("labels")
                valid_token_num = (
                    (labels != -100).sum().item()
                    if labels is not None
                    else 0
                )
                all_loss.append(loss.item() * max(valid_token_num, 1))
                all_valid_tokens.append(max(valid_token_num, 1))

                # --- per-token loss for <tool_call> regions ---
                input_ids = inputs.get("input_ids")
                if (
                    input_ids is not None
                    and labels is not None
                    and labels.dim() == 2
                ):
                    try:
                        tc_mask = self._get_tool_call_mask(input_ids, labels)
                        # Keep only positions that are both inside a tool_call block
                        # AND have a valid (non-ignored) label.
                        tool_call_labels = labels.clone()
                        tool_call_labels[~tc_mask | (labels == -100)] = -100
                        tc_valid_num = (tool_call_labels != -100).sum().item()
                        logger.info(f"[CapsuleTrainer] tc_valid_num: {tc_valid_num}")
                        if tc_valid_num > 0:
                            tc_outputs = model(**{**inputs, "labels": tool_call_labels, **subset_extra})
                            tc_loss = tc_outputs.loss
                            if tc_loss is not None and not torch.isnan(tc_loss) and not torch.isinf(tc_loss):
                                all_tc_loss.append(tc_loss.item() * tc_valid_num)
                                all_tc_tokens.append(tc_valid_num)

                        tn_mask = self._get_tool_name_mask(input_ids, labels)
                        tool_name_labels = labels.clone()
                        tool_name_labels[~tn_mask | (labels == -100)] = -100
                        tn_valid_num = (tool_name_labels != -100).sum().item()
                        logger.debug("[CapsuleTrainer] tn_valid_num: %s", tn_valid_num)
                        if tn_valid_num > 0:
                            tn_outputs = model(**{**inputs, "labels": tool_name_labels, **subset_extra})
                            tn_loss = tn_outputs.loss
                            if tn_loss is not None and not torch.isnan(tn_loss) and not torch.isinf(tn_loss):
                                all_tn_loss.append(tn_loss.item() * tn_valid_num)
                                all_tn_tokens.append(tn_valid_num)

                        ta_mask = self._get_tool_arguments_mask(input_ids, labels)
                        tool_arg_labels = labels.clone()
                        tool_arg_labels[~ta_mask | (labels == -100)] = -100
                        ta_valid_num = (tool_arg_labels != -100).sum().item()
                        logger.debug("[CapsuleTrainer] ta_valid_num: %s", ta_valid_num)
                        if ta_valid_num > 0:
                            ta_outputs = model(**{**inputs, "labels": tool_arg_labels, **subset_extra})
                            ta_loss = ta_outputs.loss
                            if ta_loss is not None and not torch.isnan(ta_loss) and not torch.isinf(ta_loss):
                                all_ta_loss.append(ta_loss.item() * ta_valid_num)
                                all_ta_tokens.append(ta_valid_num)

                        tc_fmt_mask = tc_mask & ~tn_mask & ~ta_mask
                        tc_fmt_labels = labels.clone()
                        tc_fmt_labels[~tc_fmt_mask | (labels == -100)] = -100
                        fc_valid_num = (tc_fmt_labels != -100).sum().item()
                        logger.debug("[CapsuleTrainer] fc_valid_num: %s", fc_valid_num)
                        if fc_valid_num > 0:
                            fc_outputs = model(**{**inputs, "labels": tc_fmt_labels, **subset_extra})
                            fc_loss = fc_outputs.loss
                            if fc_loss is not None and not torch.isnan(fc_loss) and not torch.isinf(fc_loss):
                                all_fc_loss.append(fc_loss.item() * fc_valid_num)
                                all_fc_tokens.append(fc_valid_num)

                        da_fmt_mask = self._get_direct_answer_format_mask(input_ids, labels)
                        da_fmt_labels = labels.clone()
                        da_fmt_labels[~da_fmt_mask | (labels == -100)] = -100
                        da_valid_num = (da_fmt_labels != -100).sum().item()
                        logger.debug("[CapsuleTrainer] da_valid_num: %s", da_valid_num)
                        if da_valid_num > 0:
                            da_outputs = model(**{**inputs, "labels": da_fmt_labels, **subset_extra})
                            da_loss = da_outputs.loss
                            if da_loss is not None and not torch.isnan(da_loss) and not torch.isinf(da_loss):
                                all_da_loss.append(da_loss.item() * da_valid_num)
                                all_da_tokens.append(da_valid_num)
                    except Exception as e:
                        logger.warning(f"[CapsuleTrainer] tool_call mask/loss failed: {e}")

        if sum(all_valid_tokens) == 0:
            avg_loss = 0.0
        else:
            avg_loss = sum(all_loss) / sum(all_valid_tokens)

        ppl = math.exp(avg_loss) if avg_loss < 100 else float("inf")
        metrics = {
            f"{metric_key_prefix}_loss": round(avg_loss, 4),
            f"{metric_key_prefix}_perplexity": round(ppl, 4),
        }

        if all_tc_tokens:
            tc_avg_loss = sum(all_tc_loss) / sum(all_tc_tokens)
            tc_ppl = math.exp(tc_avg_loss) if tc_avg_loss < 100 else float("inf")
            total_valid = sum(all_valid_tokens)
            metrics[f"{metric_key_prefix}_tool_call_loss"] = round(tc_avg_loss, 4)
            metrics[f"{metric_key_prefix}_tool_call_perplexity"] = round(tc_ppl, 4)
            metrics[f"{metric_key_prefix}_tool_call_token_ratio"] = round(
                sum(all_tc_tokens) / max(total_valid, 1), 4
            )
            if self.state.is_world_process_zero:
                logger.info(
                    "[CapsuleTrainer] %s_tool_call_loss=%.4f %s_tool_call_token_ratio=%.4f (tokens=%d)",
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_tool_call_loss"],
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_tool_call_token_ratio"],
                    sum(all_tc_tokens),
                )

        if all_tn_tokens:
            tn_avg_loss = sum(all_tn_loss) / sum(all_tn_tokens)
            tn_ppl = math.exp(tn_avg_loss) if tn_avg_loss < 100 else float("inf")
            total_valid = sum(all_valid_tokens)
            metrics[f"{metric_key_prefix}_tool_name_loss"] = round(tn_avg_loss, 4)
            metrics[f"{metric_key_prefix}_tool_name_perplexity"] = round(tn_ppl, 4)
            metrics[f"{metric_key_prefix}_tool_name_token_ratio"] = round(
                sum(all_tn_tokens) / max(total_valid, 1), 4
            )
            if self.state.is_world_process_zero:
                logger.info(
                    "[CapsuleTrainer] %s_tool_name_loss=%.4f %s_tool_name_token_ratio=%.4f (tokens=%d)",
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_tool_name_loss"],
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_tool_name_token_ratio"],
                    sum(all_tn_tokens),
                )
        elif sum(all_valid_tokens) > 0 and self.state.is_world_process_zero and all_tc_tokens:
            logger.warning(
                "[CapsuleTrainer] No eval_tool_name_* metrics: no JSON \"name\" string tokens "
                "found inside <tool_call> blocks (regex mismatch or offset mapping)."
            )

        if all_ta_tokens:
            ta_avg_loss = sum(all_ta_loss) / sum(all_ta_tokens)
            ta_ppl = math.exp(ta_avg_loss) if ta_avg_loss < 100 else float("inf")
            total_valid = sum(all_valid_tokens)
            metrics[f"{metric_key_prefix}_tool_argument_loss"] = round(ta_avg_loss, 4)
            metrics[f"{metric_key_prefix}_tool_argument_perplexity"] = round(ta_ppl, 4)
            metrics[f"{metric_key_prefix}_tool_argument_token_ratio"] = round(
                sum(all_ta_tokens) / max(total_valid, 1), 4
            )
            if self.state.is_world_process_zero:
                logger.info(
                    "[CapsuleTrainer] %s_tool_argument_loss=%.4f %s_tool_argument_token_ratio=%.4f (tokens=%d)",
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_tool_argument_loss"],
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_tool_argument_token_ratio"],
                    sum(all_ta_tokens),
                )
        elif sum(all_valid_tokens) > 0 and self.state.is_world_process_zero and all_tc_tokens:
            logger.warning(
                "[CapsuleTrainer] No eval_tool_argument_* metrics: no JSON \"arguments\" value "
                "tokens found inside <tool_call> blocks (regex mismatch or offset mapping)."
            )

        total_valid = sum(all_valid_tokens)
        if all_fc_tokens:
            fc_avg_loss = sum(all_fc_loss) / sum(all_fc_tokens)
            fc_ppl = math.exp(fc_avg_loss) if fc_avg_loss < 100 else float("inf")
            metrics[f"{metric_key_prefix}_format_tool_call_loss"] = round(fc_avg_loss, 4)
            metrics[f"{metric_key_prefix}_format_tool_call_perplexity"] = round(fc_ppl, 4)
            metrics[f"{metric_key_prefix}_format_tool_call_token_ratio"] = round(
                sum(all_fc_tokens) / max(total_valid, 1), 4
            )
            if self.state.is_world_process_zero:
                logger.info(
                    "[CapsuleTrainer] %s_format_tool_call_loss=%.4f %s_format_tool_call_token_ratio=%.4f (tokens=%d)",
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_format_tool_call_loss"],
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_format_tool_call_token_ratio"],
                    sum(all_fc_tokens),
                )

        if all_da_tokens:
            da_avg_loss = sum(all_da_loss) / sum(all_da_tokens)
            da_ppl = math.exp(da_avg_loss) if da_avg_loss < 100 else float("inf")
            metrics[f"{metric_key_prefix}_format_direct_answer_loss"] = round(da_avg_loss, 4)
            metrics[f"{metric_key_prefix}_format_direct_answer_perplexity"] = round(da_ppl, 4)
            metrics[f"{metric_key_prefix}_format_direct_answer_token_ratio"] = round(
                sum(all_da_tokens) / max(total_valid, 1), 4
            )
            if self.state.is_world_process_zero:
                logger.info(
                    "[CapsuleTrainer] %s_format_direct_answer_loss=%.4f %s_format_direct_answer_token_ratio=%.4f (tokens=%d)",
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_format_direct_answer_loss"],
                    metric_key_prefix,
                    metrics[f"{metric_key_prefix}_format_direct_answer_token_ratio"],
                    sum(all_da_tokens),
                )

        fmt_tokens = sum(all_fc_tokens) + sum(all_da_tokens)
        if fmt_tokens:
            fmt_avg_loss = (sum(all_fc_loss) + sum(all_da_loss)) / fmt_tokens
            fmt_ppl = math.exp(fmt_avg_loss) if fmt_avg_loss < 100 else float("inf")
            metrics[f"{metric_key_prefix}_format_loss"] = round(fmt_avg_loss, 4)
            metrics[f"{metric_key_prefix}_format_perplexity"] = round(fmt_ppl, 4)
            metrics[f"{metric_key_prefix}_format_token_ratio"] = round(
                fmt_tokens / max(total_valid, 1), 4
            )

        if not all_tc_tokens and sum(all_valid_tokens) > 0 and self.state.is_world_process_zero:
            logger.warning(
                "[CapsuleTrainer] No eval_tool_call_* metrics: no <tool_call>…</tool_call> "
                "tokens in supervised spans (or offset mapping mismatch). "
                "Overall eval_loss still uses all supervised tokens."
            )

        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        self._memory_tracker.stop_and_update_metrics(metrics)

        return metrics

    def predict(
        self,
        test_dataset: Dataset,
        ignore_keys: Optional[list[str]] = None,
        metric_key_prefix: str = "test",
        **gen_kwargs,
    ) -> "PredictionOutput":

        gen_kwargs = gen_kwargs.copy()

        # Use legacy argument setting if a) the option is not explicitly passed; and b) the argument is set in the
        # training args
        if (
            gen_kwargs.get("max_length") is None
            and gen_kwargs.get("max_new_tokens") is None
            and self.args.generation_max_length is not None
        ):
            gen_kwargs["max_length"] = self.args.generation_max_length
        if gen_kwargs.get("num_beams") is None and self.args.generation_num_beams is not None:
            gen_kwargs["num_beams"] = self.args.generation_num_beams
        self.gather_function = self.accelerator.gather
        self._gen_kwargs = gen_kwargs

        return super().predict(test_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Perform an evaluation step on `model` using `inputs`.

        Subclass and override to inject custom behavior.

        Args:
            model (`nn.Module`):
                The model to evaluate.
            inputs (`dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument `labels`. Check your model's documentation for all accepted arguments.
            prediction_loss_only (`bool`):
                Whether or not to return the loss only.
            gen_kwargs:
                Additional `generate` specific kwargs.

        Return:
            tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]: A tuple with the loss, logits and
            labels (each being optional).
        """

        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys
            )

        has_labels = "labels" in inputs
        inputs = self._prepare_inputs(inputs)

        # Priority (handled in generate):
        # non-`None` gen_kwargs > model.generation_config > default GenerationConfig()
        if len(gen_kwargs) == 0 and hasattr(self, "_gen_kwargs"):
            gen_kwargs = self._gen_kwargs.copy()
        if "num_beams" in gen_kwargs and gen_kwargs["num_beams"] is None:
            gen_kwargs.pop("num_beams")
        if "max_length" in gen_kwargs and gen_kwargs["max_length"] is None:
            gen_kwargs.pop("max_length")

        default_synced_gpus = is_deepspeed_zero3_enabled() or is_fsdp_managed_module(self.model)
        gen_kwargs["synced_gpus"] = gen_kwargs.get("synced_gpus", default_synced_gpus)

        generation_inputs = inputs.copy()
        # If the `decoder_input_ids` was created from `labels`, evict the former, so that the model can freely generate
        # (otherwise, it would continue generating from the padded `decoder_input_ids`)
        if (
            "labels" in generation_inputs
            and "decoder_input_ids" in generation_inputs
            and generation_inputs["labels"].shape == generation_inputs["decoder_input_ids"].shape
        ):
            generation_inputs = {
                k: v for k, v in inputs.items() if k not in ("decoder_input_ids", "decoder_attention_mask")
            }

        summon_full_params_context = (
            FullyShardedDataParallel.summon_full_params(self.model)
            if isinstance(self.model, FullyShardedDataParallel)
            else contextlib.nullcontext()
        )

        with summon_full_params_context:
            generated_tokens = self.model.generate(**generation_inputs, **gen_kwargs)

        # Temporary hack to ensure the generation config is not initialized for each iteration of the evaluation loop
        # TODO: remove this hack when the legacy code that initializes generation_config from a model config is
        # removed in https://github.com/huggingface/transformers/blob/98d88b23f54e5a23e741833f1e973fdf600cc2c5/src/transformers/generation/utils.py#L1183
        if self.model.generation_config._from_model_config:
            self.model.generation_config._from_model_config = False

        # Retrieves GenerationConfig from model.generation_config
        gen_config = self.model.generation_config
        # in case the batch is shorter than max length, the output should be padded
        if generated_tokens.shape[-1] < gen_config.max_length:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_config.max_length)
        elif gen_config.max_new_tokens is not None and generated_tokens.shape[-1] < gen_config.max_new_tokens + 1:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_config.max_new_tokens + 1)

        with torch.no_grad():
            if has_labels:
                with self.compute_loss_context_manager():
                    outputs = model(**inputs)
                if self.label_smoother is not None:
                    loss = self.label_smoother(outputs, inputs["labels"]).detach().mean()
                else:
                    loss = (outputs["loss"] if isinstance(outputs, dict) else outputs[0]).detach().mean()
            else:
                loss = None

        if self.args.prediction_loss_only:
            return loss, None, None

        if has_labels:
            labels = inputs["labels"]
            if labels.shape[-1] < gen_config.max_length:
                labels = self._pad_tensors_to_max_len(labels, gen_config.max_length)
            elif gen_config.max_new_tokens is not None and labels.shape[-1] < gen_config.max_new_tokens + 1:
                labels = self._pad_tensors_to_max_len(labels, gen_config.max_new_tokens + 1)
        else:
            labels = None

        return loss, generated_tokens, labels

    def _pad_tensors_to_max_len(self, tensor, max_length):
        if self.processing_class is not None and hasattr(self.processing_class, "pad_token_id"):
            # If PAD token is not defined at least EOS token has to be defined
            pad_token_id = (
                self.processing_class.pad_token_id
                if self.processing_class.pad_token_id is not None
                else self.processing_class.eos_token_id
            )
        else:
            if self.model.config.pad_token_id is not None:
                pad_token_id = self.model.config.pad_token_id
            else:
                raise ValueError("Pad_token_id must be set in the configuration of the model, in order to pad tensors")

        padded_tensor = pad_token_id * torch.ones(
            (tensor.shape[0], max_length), dtype=tensor.dtype, device=tensor.device
        )
        padded_tensor[:, : tensor.shape[-1]] = tensor
        return padded_tensor
