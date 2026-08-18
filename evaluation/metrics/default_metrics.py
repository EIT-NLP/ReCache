#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Default metrics calculation for evaluation.
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Callable, TYPE_CHECKING, Any, Tuple, Optional
from collections import Counter
from loguru import logger
from rouge import Rouge
if TYPE_CHECKING:
    from objs.data_models import EvaluationResult
else:
    # Add parent directory to path to import from objs
    current_dir = Path(__file__).parent.parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from objs.data_models import EvaluationResult


class MetricsCalculator:
    """Base class for metrics calculation. Easy to extend."""
    
    def __init__(self):
        self.metrics = {}
    
    def calculate_all(self, result: EvaluationResult) -> Dict[str, float]:
        """Calculate all registered metrics."""
        scores = {}
        for metric_name, metric_func in self.metrics.items():
            try:
                scores[metric_name] = metric_func(result)
            except Exception as e:
                logger.warning(f"Error calculating {metric_name}: {e}")
                scores[metric_name] = 0.0
        return scores
    
    def register_metric(self, name: str, func: Callable[[EvaluationResult], float]):
        """Register a new metric function."""
        self.metrics[name] = func
    
    def unregister_metric(self, name: str):
        """Unregister a metric."""
        if name in self.metrics:
            del self.metrics[name]
    
    def list_metrics(self) -> List[str]:
        """List all registered metrics."""
        return list(self.metrics.keys())


class DefaultMetrics:
    """Default metric implementations."""
    
    @staticmethod
    def _normalize_args(args: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize arguments for comparison (e.g., convert 2400.0 to 2400)."""
        normalized = {}
        for key, value in args.items():
            if isinstance(value, float) and value.is_integer():
                normalized[key] = int(value)
            else:
                normalized[key] = value
        return normalized

    @staticmethod
    def _tool_call_name_multiset(result: "EvaluationResult") -> tuple[Counter, Counter]:
        """Return (pred_names, gt_names) as multisets (order-insensitive)."""
        pred = Counter([tc.name for tc in (result.predicted_tool_calls or [])])
        gt = Counter([tc.name for tc in (result.ground_truth_tool_calls or [])])
        return pred, gt

    @staticmethod
    def _tool_call_object_multiset(result: "EvaluationResult") -> tuple[Counter, Counter]:
        """Return (pred_objs, gt_objs) as multisets of (name, normalized_args_json)."""
        def _canon(tc) -> Tuple[str, str]:
            args = DefaultMetrics._normalize_args(getattr(tc, "arguments", {}) or {})
            # JSON string is a stable hashable representation (sorted keys).
            return (str(getattr(tc, "name", "")), json.dumps(args, sort_keys=True, ensure_ascii=False))

        pred = Counter([_canon(tc) for tc in (result.predicted_tool_calls or [])])
        gt = Counter([_canon(tc) for tc in (result.ground_truth_tool_calls or [])])
        return pred, gt
    
    
    @staticmethod
    def calculate_rouge(result: EvaluationResult) -> float:
        """Calculate ROUGE-L score for answer."""
        if not result.ground_truth_answer.strip():
            return -1.0
        if not DefaultMetrics._format_match(result):
            return -1.0
        
        pred_text = result.predicted_answer.strip()
        gt_text = result.ground_truth_answer.strip()
        
        # Validate inputs
        if not pred_text or not gt_text:
            return 0.0
        
        # Limit text length to avoid recursion issues in ROUGE
        # ROUGE can have recursion issues with very long strings
        MAX_LENGTH = 100000  # Reasonable limit to prevent recursion errors
        if len(pred_text) > MAX_LENGTH or len(gt_text) > MAX_LENGTH:
            logger.warning(f"Text too long for ROUGE calculation, truncating (pred: {len(pred_text)}, gt: {len(gt_text)})")
            pred_text = pred_text[:MAX_LENGTH]
            gt_text = gt_text[:MAX_LENGTH]
        
        try:
            rouge = Rouge()
            scores = rouge.get_scores(pred_text, gt_text, avg=True)
            return scores["rouge-l"]["f"] if scores["rouge-l"]["f"] else 0.0
        except RecursionError:
            logger.warning(f"Recursion error in ROUGE calculation, returning 0.0 (pred length: {len(pred_text)}, gt length: {len(gt_text)})")
            return 0.0
        except Exception as e:
            logger.warning(f"Error in ROUGE calculation: {e}, returning 0.0")
            return 0.0
    
    #################################### Task Specific Metrics ####################################
    @staticmethod
    def _format_match(result: EvaluationResult) -> bool:
       # case I: expected a tool call, but got a response
        if result.ground_truth_tool_calls:
            return True if result.predicted_tool_calls else False # not include the answer justification in case there are parsing errors
    
        # case II: expected a response, but got a tool call
        if result.ground_truth_answer.strip():
            res = result.predicted_answer.strip()
            return True if res and (not result.predicted_tool_calls) and (not "<tool_call>" in result.predicted_answer.strip()) else False
        return False
    
    @staticmethod
    def _metric_applicable(result: EvaluationResult) -> bool:
        return True if DefaultMetrics._format_match(result) and result.ground_truth_tool_calls else False
    
    @staticmethod
    def calculate_format_accuracy(result: EvaluationResult) -> float:
        return 1.0 if DefaultMetrics._format_match(result) else 0.0

    ########################## Tool call name metrics ##########################
    @staticmethod
    def calculate_tool_call_name_precision(result: EvaluationResult) -> float:
        # if not metric applicable, return -1.0
        if not DefaultMetrics._metric_applicable(result):
            return -1.0

        pred, gt = DefaultMetrics._tool_call_name_multiset(result)
        matched = sum((pred & gt).values())
        total_pred = sum(pred.values())
        return matched / total_pred if total_pred else 0.0
    
    @staticmethod
    def calculate_tool_call_name_recall(result: EvaluationResult) -> float:
        if not DefaultMetrics._metric_applicable(result):
            return -1.0

        pred, gt = DefaultMetrics._tool_call_name_multiset(result)
        matched = sum((pred & gt).values())
        total_gt = sum(gt.values())
        return matched / total_gt if total_gt else 0.0
    
    @staticmethod
    def calculate_tool_call_name_f1(result: EvaluationResult) -> float:
        """Calculate F1 score for tool call names only."""
        if not DefaultMetrics._metric_applicable(result):
            return -1.0
        precision = DefaultMetrics.calculate_tool_call_name_precision(result)
        recall = DefaultMetrics.calculate_tool_call_name_recall(result)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * precision * recall / (precision + recall)
    
    @staticmethod
    def _extract_tool_name_from_definition(tool: Any) -> Optional[str]:
        """Extract tool name from a tool definition entry."""
        if not isinstance(tool, dict):
            return None
        # OpenAI format: {'type': 'function', 'function': {'name': '...', ...}}
        fn = tool.get("function")
        if isinstance(fn, dict):
            name = fn.get("name", "")
            if name:
                return str(name)
        # Dataset eval format: {'id': '...', 'doc': {'name': '...', ...}, 'relevance': 1}
        doc = tool.get("doc")
        if isinstance(doc, dict):
            name = doc.get("name", "")
            if name:
                return str(name)
        # Plain schema: {'name': '...', 'description': '...', ...}
        name = tool.get("name", "")
        if isinstance(name, str) and name:
            return name
        return None

    @staticmethod
    def _parse_tool_list_entry(tool: Any) -> Any:
        """Parse a tool_list entry that may be a JSON string."""
        if not isinstance(tool, str):
            return tool
        tool_str = tool.strip()
        if (tool_str.startswith("'") and tool_str.endswith("'")) or (
            tool_str.startswith('"') and tool_str.endswith('"')
        ):
            tool_str = tool_str[1:-1]
        try:
            return json.loads(tool_str)
        except (json.JSONDecodeError, ValueError):
            try:
                return json.loads(json.loads(tool_str))
            except (json.JSONDecodeError, ValueError):
                try:
                    return json.loads(tool_str.replace('\\"', '"').replace("\\'", "'"))
                except (json.JSONDecodeError, ValueError) as e:
                    logger.error(f"json.JSONDecodeError or ValueError: {e}")
                    return tool

    @staticmethod
    def calculate_tool_call_name_hallucination(result: EvaluationResult) -> float:
        if not DefaultMetrics._metric_applicable(result):
            return -1.0
        if not result.tool_list:
            return -1.0
            
        # Extract tool names from tool_list (which contains dicts, not ToolCall objects)
        ground_tool_names = []
        logger.debug(f"tool_list: {result.tool_list}")
        for tool in result.tool_list:
            tool = DefaultMetrics._parse_tool_list_entry(tool)
            entries = tool if isinstance(tool, list) else [tool]
            for entry in entries:
                tool_name = DefaultMetrics._extract_tool_name_from_definition(entry)
                if tool_name:
                    ground_tool_names.append(tool_name)
                elif hasattr(entry, "name"):
                    ground_tool_names.append(entry.name)
        unmatched = 0
        hallucinated = 0
        pred, gt = DefaultMetrics._tool_call_name_multiset(result)
        matched = pred & gt
        # A prediction is considered hallucinated only if its tool name never appears
        # in the ground-truth tool calls for this sample.
        for name, cnt in pred.items():
            extra = cnt - matched.get(name, 0)
            if extra <= 0:
                continue
            unmatched += float(extra)
            if name not in ground_tool_names:
                logger.info(f"name: {name} not in gt_call_names: {ground_tool_names}")
                hallucinated += float(extra)
        return hallucinated / unmatched if unmatched else 0.0
    
    ########################## Tool call args metrics ##########################
    # only consider when the tool call name is matched
    @staticmethod
    def calculate_tool_call_args_accuracy(result: EvaluationResult) -> float:
        if not DefaultMetrics._metric_applicable(result):
            return -1.0

        # Order-insensitive: for each tool name, match arguments as a multiset.
        pred_names, gt_names = DefaultMetrics._tool_call_name_multiset(result)
        name_matches = pred_names & gt_names
        denom = sum(name_matches.values())
        if denom <= 0:
            return 0.0

        def _args_key(tc) -> str:
            a = DefaultMetrics._normalize_args(getattr(tc, "arguments", {}) or {})
            return json.dumps(a, sort_keys=True, ensure_ascii=False)

        pred_by_name: Dict[str, Counter] = {}
        for tc in (result.predicted_tool_calls or []):
            pred_by_name.setdefault(tc.name, Counter())[_args_key(tc)] += 1
        gt_by_name: Dict[str, Counter] = {}
        for tc in (result.ground_truth_tool_calls or []):
            gt_by_name.setdefault(tc.name, Counter())[_args_key(tc)] += 1

        matched_args = 0
        for name, cnt in name_matches.items():
            if cnt <= 0:
                continue
            inter = pred_by_name.get(name, Counter()) & gt_by_name.get(name, Counter())
            # Limit to the number of name-level matches for this tool (in case args overlap weirdly).
            matched_args += min(int(sum(inter.values())), int(cnt))
        return matched_args / float(denom) if denom else 0.0

    ########################## Tool call object exact match metrics ##########################
    @staticmethod
    def calculate_tool_call_object_precision(result: EvaluationResult) -> float:
        if not DefaultMetrics._metric_applicable(result):
            return -1.0

        pred, gt = DefaultMetrics._tool_call_object_multiset(result)
        matched = sum((pred & gt).values())
        total_pred = sum(pred.values())
        return matched / total_pred if total_pred else 0.0
    
    @staticmethod
    def calculate_tool_call_object_recall(result: EvaluationResult) -> float:
        if not DefaultMetrics._metric_applicable(result):
            return -1.0

        pred, gt = DefaultMetrics._tool_call_object_multiset(result)
        matched = sum((pred & gt).values())
        total_gt = sum(gt.values())
        return matched / total_gt if total_gt else 0.0
    
    @staticmethod
    def calculate_tool_call_object_f1(result: EvaluationResult) -> float:
        if not DefaultMetrics._metric_applicable(result):
            return -1.0
        
        """Calculate F1 score for tool calls (name + parameters combined)."""
        precision = DefaultMetrics.calculate_tool_call_object_precision(result)
        recall = DefaultMetrics.calculate_tool_call_object_recall(result)
        
        if precision + recall == 0:
            return 0.0        
        return 2 * precision * recall / (precision + recall)

