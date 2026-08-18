#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utility functions for reading and processing large JSON files efficiently.
"""

import json
import ijson
from pathlib import Path
from typing import Dict, List, Any, Iterator, Optional, Tuple
from loguru import logger


def load_json_streaming(file_path: str) -> Iterator[Dict[str, Any]]:
    """
    Load large JSON files efficiently using streaming parser.
    Assumes the JSON file is an array of objects.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    logger.info(f"Loading JSON file: {file_path} (streaming mode)")
    
    with open(file_path, 'rb') as f:
        # Parse JSON array items one by one
        parser = ijson.items(f, 'item')
        for item in parser:
            yield item


def load_json_chunked(file_path: str, chunk_size: int = 1000) -> Iterator[List[Dict[str, Any]]]:
    """
    Load JSON file in chunks for memory efficiency.
    """
    items = []
    for item in load_json_streaming(file_path):
        items.append(item)
        if len(items) >= chunk_size:
            yield items
            items = []
    if items:
        yield items


def load_json_full(file_path: str) -> List[Dict[str, Any]]:
    """
    Load entire JSON file into memory (use only for smaller files).
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    logger.info(f"Loading JSON file: {file_path} (full load)")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def aggregate_tool_calls_from_turns(turn_results: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Aggregate ground truth and predicted tool calls from all turn_results.
    
    Args:
        turn_results: List of turn result dictionaries
    
    Returns:
        Tuple of (all_gt_tool_calls, all_pred_tool_calls)
    """
    all_gt_tool_calls = []
    all_pred_tool_calls = []
    
    for turn_result in turn_results:
        # Extract tool calls from this turn
        gt_tools = turn_result.get('ground_truth_tool_calls', [])
        pred_tools = turn_result.get('predicted_tool_calls', [])
        
        all_gt_tool_calls.extend(gt_tools)
        all_pred_tool_calls.extend(pred_tools)
    
    return all_gt_tool_calls, all_pred_tool_calls


def convert_metrics_to_float(metrics: Dict[str, Any]) -> Dict[str, float]:
    """
    Convert all metric values to float, handling Decimal and other types.
    
    Args:
        metrics: Dictionary of metrics (may contain Decimal values)
    
    Returns:
        Dictionary with all values converted to float
    """
    converted = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            converted[key] = float(value)
        else:
            try:
                # Handle Decimal and other numeric types
                converted[key] = float(value)
            except (TypeError, ValueError):
                # If conversion fails, keep original value or set to 0.0
                converted[key] = 0.0
    return converted


def aggregate_metrics_from_turns(turn_results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Aggregate metrics from all turn_results.
    Computes mean of each metric across all turns.
    
    Args:
        turn_results: List of turn result dictionaries
    
    Returns:
        Dictionary of aggregated metrics (mean values)
    """
    if not turn_results:
        return {}
    
    # Collect all metric values
    all_metrics = {}
    metric_counts = {}
    
    def to_float(value):
        """Convert value to float, handling Decimal and other types."""
        if isinstance(value, (int, float)):
            return float(value)
        try:
            # Handle Decimal and other numeric types
            return float(value)
        except (TypeError, ValueError):
            return 0.0
    
    for turn_result in turn_results:
        turn_metrics = turn_result.get('metrics', {})
        for metric_name, value in turn_metrics.items():
            if metric_name not in all_metrics:
                all_metrics[metric_name] = 0.0
                metric_counts[metric_name] = 0
            # Convert to float to handle Decimal types
            float_value = to_float(value)
            all_metrics[metric_name] += float_value
            metric_counts[metric_name] += 1
    
    # Compute means
    aggregated = {}
    for metric_name, total in all_metrics.items():
        count = metric_counts[metric_name]
        aggregated[metric_name] = total / count if count > 0 else 0.0
    
    return aggregated


def is_wrong_answer(sample: Dict[str, Any], 
                    bleu_threshold: float = 0.5,
                    tool_call_f1_threshold: float = 0.5) -> bool:
    """
    Determine if a sample is a wrong answer based on metrics.
    For each turn, if ground_truth_response has a value, use BLEU score.
    Otherwise, use tool_call_f1.
    
    Args:
        sample: Evaluation result sample
        bleu_threshold: BLEU score threshold (below this is wrong)
        tool_call_f1_threshold: Tool call F1 threshold (below this is wrong)
    
    Returns:
        True if answer is considered wrong (any turn fails)
    """
    turn_results = sample.get('turn_results', [])
    
    # If no turn_results, fall back to sample-level metrics
    if not turn_results:
        metrics = sample.get('metrics', {})
        if not metrics:
            return False  # No metrics available
        
        # Check both BLEU and tool_call_f1 at sample level
        bleu = metrics.get('answer_bleu', 0.0)
        if bleu < bleu_threshold:
            return True
        
        tool_f1 = metrics.get('tool_call_f1', 1.0)
        if tool_f1 < tool_call_f1_threshold:
            return True
        
        return False
    
    # Check each turn individually
    for turn_result in turn_results:
        ground_truth_response = turn_result.get('ground_truth_response')
        turn_metrics = turn_result.get('metrics', {})
        
        # Check if ground_truth_response has a value (not None and not empty string)
        has_ground_truth_response = (
            ground_truth_response is not None and 
            str(ground_truth_response).strip() != ''
        )
        
        if has_ground_truth_response:
            # Use BLEU score for this turn
            bleu = turn_metrics.get('answer_bleu', 0.0)
            if bleu < bleu_threshold:
                return True
        else:
            # Use tool_call_f1 for this turn
            tool_f1 = turn_metrics.get('tool_call_f1', 1.0)
            if tool_f1 < tool_call_f1_threshold:
                return True
    
    return False


def is_turn_wrong(turn_result: Dict[str, Any],
                  bleu_threshold: float = 0.5,
                  tool_call_f1_threshold: float = 0.5) -> bool:
    """
    Determine if a specific turn is wrong based on metrics.
    If ground_truth_response has a value, use BLEU score.
    Otherwise, use tool_call_f1.
    
    Args:
        turn_result: Turn result dictionary
        bleu_threshold: BLEU score threshold (below this is wrong)
        tool_call_f1_threshold: Tool call F1 threshold (below this is wrong)
    
    Returns:
        True if turn is considered wrong
    """
    ground_truth_response = turn_result.get('ground_truth_response')
    turn_metrics = turn_result.get('metrics', {})
    
    # Check if ground_truth_response has a value (not None and not empty string)
    has_ground_truth_response = (
        ground_truth_response is not None and 
        str(ground_truth_response).strip() != ''
    )
    
    if has_ground_truth_response:
        # Use BLEU score for this turn
        bleu = turn_metrics.get('answer_bleu', 0.0)
        return bleu < bleu_threshold
    else:
        # Use tool_call_f1 for this turn
        tool_f1 = turn_metrics.get('tool_call_f1', 0.0)
        return tool_f1 < tool_call_f1_threshold


def extract_tool_call_info(tool_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract structured information from tool calls.
    
    Returns:
        {
            'names': [list of tool names],
            'name_counts': {name: count},
            'arguments': [list of argument dicts],
            'total_count': int
        }
    """
    names = []
    name_counts = {}
    arguments = []
    
    for tc in tool_calls:
        name = tc.get('name', '')
        args = tc.get('arguments', {})
        
        names.append(name)
        name_counts[name] = name_counts.get(name, 0) + 1
        arguments.append(args)
    
    return {
        'names': names,
        'name_counts': name_counts,
        'arguments': arguments,
        'total_count': len(tool_calls)
    }


def are_tool_calls_exactly_matched(gt_tool_calls: List[Dict[str, Any]], 
                                   pred_tool_calls: List[Dict[str, Any]]) -> bool:
    """
    Check if tool calls are exactly matched (both name AND arguments).
    
    Args:
        gt_tool_calls: Ground truth tool calls
        pred_tool_calls: Predicted tool calls
    
    Returns:
        True if all tool calls match exactly (name and arguments), False otherwise
    """
    if len(gt_tool_calls) != len(pred_tool_calls):
        return False
    
    # Normalize arguments for comparison
    def normalize_args(args: Dict[str, Any]) -> Dict[str, Any]:
        normalized = {}
        for k, v in args.items():
            if isinstance(v, float) and v.is_integer():
                normalized[k] = int(v)
            else:
                normalized[k] = v
        return normalized
    
    # Create sets of normalized tool calls for comparison
    gt_normalized = set()
    for tc in gt_tool_calls:
        name = tc.get('name', '')
        args = normalize_args(tc.get('arguments', {}))
        # Use tuple of (name, frozenset of sorted items) for hashing
        gt_normalized.add((name, tuple(sorted(args.items()))))
    
    pred_normalized = set()
    for tc in pred_tool_calls:
        name = tc.get('name', '')
        args = normalize_args(tc.get('arguments', {}))
        pred_normalized.add((name, tuple(sorted(args.items()))))
    
    return gt_normalized == pred_normalized


def compare_tool_calls(gt_tool_calls: List[Dict[str, Any]], 
                       pred_tool_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare ground truth and predicted tool calls.
    
    Returns:
        {
            'name_matches': int,
            'name_mismatches': int,
            'arg_matches': int,
            'arg_mismatches': int,
            'missing_tools': [list of missing tool names],
            'extra_tools': [list of extra tool names],
            'name_precision': float,
            'name_recall': float,
            'arg_precision': float,
            'arg_recall': float
        }
    """
    gt_info = extract_tool_call_info(gt_tool_calls)
    pred_info = extract_tool_call_info(pred_tool_calls)
    
    # Name matching
    gt_names = set(gt_info['names'])
    pred_names = set(pred_info['names'])
    
    name_matches = len(gt_names & pred_names)
    name_mismatches = len(pred_names - gt_names)
    missing_tools = list(gt_names - pred_names)
    extra_tools = list(pred_names - gt_names)
    
    # Argument matching (exact match)
    arg_matches = 0
    arg_mismatches = 0
    
    # Create normalized argument sets for comparison
    def normalize_args(args: Dict[str, Any]) -> Dict[str, Any]:
        normalized = {}
        for k, v in args.items():
            if isinstance(v, float) and v.is_integer():
                normalized[k] = int(v)
            else:
                normalized[k] = v
        return normalized
    
    # Match tool calls by name first, then check arguments
    gt_used = set()
    for pred_tc in pred_tool_calls:
        pred_name = pred_tc.get('name', '')
        pred_args = normalize_args(pred_tc.get('arguments', {}))
        
        matched = False
        for i, gt_tc in enumerate(gt_tool_calls):
            if i in gt_used:
                continue
            
            gt_name = gt_tc.get('name', '')
            gt_args = normalize_args(gt_tc.get('arguments', {}))
            
            if pred_name == gt_name:
                if pred_args == gt_args:
                    arg_matches += 1
                    matched = True
                    gt_used.add(i)
                    break
                else:
                    arg_mismatches += 1
                    matched = True
                    gt_used.add(i)
                    break
        
        if not matched and pred_name in gt_names:
            arg_mismatches += 1
    
    # Calculate precision and recall
    name_precision = name_matches / len(pred_names) if pred_names else 0.0
    name_recall = name_matches / len(gt_names) if gt_names else 0.0
    
    arg_precision = arg_matches / len(pred_tool_calls) if pred_tool_calls else 0.0
    arg_recall = arg_matches / len(gt_tool_calls) if gt_tool_calls else 0.0
    
    return {
        'name_matches': name_matches,
        'name_mismatches': name_mismatches,
        'arg_matches': arg_matches,
        'arg_mismatches': arg_mismatches,
        'missing_tools': missing_tools,
        'extra_tools': extra_tools,
        'name_precision': name_precision,
        'name_recall': name_recall,
        'arg_precision': arg_precision,
        'arg_recall': arg_recall,
        'gt_tool_count': len(gt_tool_calls),
        'pred_tool_count': len(pred_tool_calls)
    }

