#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Recompute metrics from existing evaluation results using updated metric logic.
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

# Add parent directory to path
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from objs.data_models import ToolCall, EvaluationResult
from metrics import MetricsCalculator, DefaultMetrics


def load_results(file_path: str):
    """Load evaluation results from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def dict_to_tool_call(tc_dict: dict) -> ToolCall:
    """Convert dictionary to ToolCall object."""
    return ToolCall(
        name=tc_dict.get("name", ""),
        arguments=tc_dict.get("arguments", {})
    )


def recompute_metrics(results_data: list) -> dict:
    """
    Recompute metrics from turn-level results only.
    
    Aggregates metrics from all turn_results across all samples.
    This ensures metrics are computed consistently at the turn level.
    """
    # Collect all metric values from turn-level results
    all_metrics = defaultdict(list)
    valid_samples = 0
    total_turns = 0
    
    for result_data in results_data:
        if result_data.get("error"):
            continue
        
        valid_samples += 1
        turn_results = result_data.get("turn_results", [])
        
        # Aggregate metrics from all turn_results for this sample
        for turn_result in turn_results:
            turn_metrics = turn_result.get("metrics", {})
            if not turn_metrics:
                continue
            
            total_turns += 1
            # Collect all metric values from this turn
            # Filter out tool_call_params metrics (removed from codebase)
            for metric_name, value in turn_metrics.items():
                if metric_name.startswith("tool_call_params"):
                    continue  # Skip deprecated metrics
                all_metrics[metric_name].append(value)
    
    # Compute statistics
    aggregated = {
        "total_samples": len(results_data),
        "valid_samples": valid_samples,
        "total_turns": total_turns,
        "metrics": {}
    }
    
    for metric_name, values in all_metrics.items():
        if not values:
            continue
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        std = variance ** 0.5
        
        aggregated["metrics"][metric_name] = {
            "mean": mean,
            "std": std,
            "min": min(values),
            "max": max(values)
        }
    
    return aggregated


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Recompute metrics from evaluation results")
    parser.add_argument("--input", type=str, 
                       default="results/evaluation_results_org.json",
                       help="Input evaluation results file")
    parser.add_argument("--output", type=str,
                       default="results/evaluation_summary_org.json",
                       help="Output summary file")
    
    args = parser.parse_args()
    
    # Load results
    print(f"Loading results from {args.input}...")
    results_data = load_results(args.input)
    print(f"Loaded {len(results_data)} results")
    
    # Recompute metrics
    print("Recomputing metrics with updated logic...")
    aggregated = recompute_metrics(results_data)
    
    # Save results
    print(f"Saving aggregated metrics to {args.output}...")
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(aggregated, f, ensure_ascii=False, indent=2)
    
    print("\nMetrics summary:")
    for metric_name, stats in aggregated.get("metrics", {}).items():
        print(f"  {metric_name}: {stats['mean']:.6f} ± {stats['std']:.6f}")
    
    print(f"\n✓ Metrics recomputed and saved to {args.output}")


if __name__ == "__main__":
    main()

