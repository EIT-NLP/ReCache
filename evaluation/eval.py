#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation script for function calling/agent evaluation.
Evaluates tool call parameters and final answers given conversation contexts.

Usage:
    # Evaluate dataset (default mode):
    python eval.py --dataset <dataset_path>
    
    # Using local checkpoint:
    conda activate my_llama
    python eval.py --dataset <dataset_path> --checkpoint_path <checkpoint_dir>
    
    # Recompute metrics from existing results:
    python eval.py --mode result --input_file <results_file.json> --output <output_summary.json>
"""

import json
import sys
import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger
from transformers import AutoTokenizer
from transformers.tokenization_utils import PreTrainedTokenizer

# Add parent directory to path to import utils
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from configs.config import Settings
from utils.custom_logging import setup_logging
from objs import (
    ModelAPIClient,
    LocalModelClient,
    Evaluator,
)
from metrics import MetricsCalculator, DefaultMetrics

settings = Settings()
setup_logging()


def _output_subdir_from_model_path(model_path: str) -> str:
    """Match capsule/train_config_poc.sh: 8b / 17b / lowercased basename for checkpoints and results."""
    base = Path(model_path.rstrip("/")).name
    if base == "Qwen3-8B":
        return "8b"
    if base == "Qwen3-1.7B":
        return "17b"
    return base.lower()


def _get_tokenizer(tokenizer: PreTrainedTokenizer, model_name: str):
    if tokenizer is None and model_name:
        try:
            # Try to load tokenizer from model_name (could be path or HF model ID)
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            logger.info(f"Loaded tokenizer from {model_name} for token counting")
        except Exception as e:
            try: 
                tokenizer = AutoTokenizer.from_pretrained("/code/models/Qwen3-1.7B", trust_remote_code=True)
                logger.info(f"Loaded tokenizer from /code/models/Qwen3-1.7B for token counting")
            except Exception as e:
                logger.warning(f"Could not load tokenizer: {e}, will use character-based estimation")
        return tokenizer


def main():
    """Main function for demo."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate function calling model")
    parser.add_argument("--mode", type=str, default="dataset",
                       choices=["dataset", "result"],
                       help="Evaluation mode: 'dataset' to evaluate a dataset, 'result' to recompute metrics from existing results")
    parser.add_argument("--dataset", type=str, 
                       default="../LLaMA-Factory/data/cp_test_poc.json",
                       help="Path to ShareGPT format dataset (required for 'dataset' mode)")
    # for result mode
    parser.add_argument("--input_file", type=str, default="results/evaluation_results_gisting_full.json",
                       help="Path to input results file (required for 'result' mode)")
    parser.add_argument("--dataset_path", type=str, default="../LLaMA-Factory/data/cp_test_poc.json",
                       help="Path to original dataset file (optional, needed for tool_list extraction in 'result' mode)")
    parser.add_argument("--api_url", type=str, default=settings.QWEN_URL,
                       help="API base URL")
    parser.add_argument("--api_key", type=str, default=settings.QWEN_KEY,
                       help="API key")
    parser.add_argument("--model", type=str, default=settings.QWEN_MODEL,
                       help="Model name")
    parser.add_argument("--output", type=str, default=None,
                       help="Output file path (if not provided, will use timestamp)")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for evaluation JSON outputs. Default: results/v0_<8b|17b|...> from MODEL_PATH "
        "(same basename rules as capsule/train_config_poc.sh).",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Resume dataset evaluation from an existing detailed results JSON "
             "(e.g., results/v0/evaluation_results_YYYY-MM-DD_HH-MM-SS.json). "
             "Continues from missing sample_id(s) and appends to the same results/summary files.",
    )
    parser.add_argument("--checkpoint_path", type=str, default="",
                       help="Path to local checkpoint directory (if using local model instead of API)")
    parser.add_argument(
        "--lora",
        type=str,
        default=None,
        help="Local model only: PEFT adapter directory (adapter_config.json + weights). "
        "Base is still --checkpoint_path; adapters are merged into the base by default. "
        "Omit to auto-load adapters from --checkpoint_path when adapter_config.json is present.",
    )
    parser.add_argument(
        "--lora_keep_adapter",
        action="store_true",
        help="Local model only: keep PeftModel instead of merge_and_unload (default: merge). "
        "Prefer merge unless you know the client supports wrapped models.",
    )
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                       choices=["float32", "float16", "bfloat16"],
                       help="Data type for model weights")
    parser.add_argument("--capsule_config_path", type=str, default=None,
                       help="Path to capsule/beacon config JSON file (e.g., ../capsule/configs/models/beacon_config.json). "
                            "Only needed if checkpoint doesn't contain config or to override checkpoint config.")
    parser.add_argument("--kv_cache_dir", type=str, default=None,
                       help="Path to directory to save KV cache")
    parser.add_argument(
        "--visualize_kv_cache",
        default=False,
        help="Local model only: save KV pruning mask PNGs/logs (capsule/src/model_utils/visualization_utils.py).",
    )
    parser.add_argument(
        "--disable_kv_pruning",
        default=False,
        help="Local model only: skip KV cache pruning after prefill (A/B accuracy testing).",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Local model only: run top-5 logits diagnostic on all samples then exit.",
    )
    parser.add_argument("--print_example", type=bool, default=False,
                       help="Print example data")
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Local model: max new tokens per generate (passed as max_tokens to chat). "
        "eval_config.sh sets this via MAX_NEW_TOKENS (default 512).",
    )
    args = parser.parse_args()
    load_dotenv(current_dir / ".env", override=False)
    logger.info(f"Evaluation Dataset: {args.dataset}")
    
    # Generate timestamp for filenames
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Default KV cache dir: evaluation/../kv_cache_{config_xx}_{timestamp}
    if args.kv_cache_dir is None:
        cfg_tag = "no_config"
        if args.capsule_config_path:
            try:
                cfg_tag = Path(args.capsule_config_path).stem
            except Exception:
                cfg_tag = "config"
        args.kv_cache_dir = os.path.join(os.path.dirname(__file__), "..", "kv_cache", f"kv_cache_{cfg_tag}_{timestamp}")
    
    # Results directory: explicit --output_dir, else MODEL_PATH -> results/v0_8b | v0_17b | ... (train_config_poc.sh)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        mp = (os.environ.get("MODEL_PATH") or "").strip()
        sub = _output_subdir_from_model_path(mp) if mp else "17b"
        output_dir = Path("results") / f"v0_{sub}"
    logger.info(f"Evaluation output_dir: {output_dir}")
    
    # Initialize metrics calculator (needed for both modes)
    metrics_calculator = MetricsCalculator()
    
    # Register default metrics
    metrics_calculator.register_metric("rouge", DefaultMetrics.calculate_rouge)
    
    # Register separated tool call metrics
    # format accuracy
    metrics_calculator.register_metric("format_accuracy", DefaultMetrics.calculate_format_accuracy)
    # Tool call name metrics
    metrics_calculator.register_metric("tool_call_name_precision", DefaultMetrics.calculate_tool_call_name_precision)
    metrics_calculator.register_metric("tool_call_name_recall", DefaultMetrics.calculate_tool_call_name_recall)
    metrics_calculator.register_metric("tool_call_name_f1", DefaultMetrics.calculate_tool_call_name_f1)
    metrics_calculator.register_metric("tool_call_name_hallucination", DefaultMetrics.calculate_tool_call_name_hallucination)

    # Tool call args metrics
    metrics_calculator.register_metric("tool_call_args_accuracy", DefaultMetrics.calculate_tool_call_args_accuracy)

    # Tool call object metrics
    metrics_calculator.register_metric("tool_call_object_precision", DefaultMetrics.calculate_tool_call_object_precision)
    metrics_calculator.register_metric("tool_call_object_recall", DefaultMetrics.calculate_tool_call_object_recall)
    metrics_calculator.register_metric("tool_call_object_f1", DefaultMetrics.calculate_tool_call_object_f1)
    
    if args.mode == "result":
        # Mode: Recompute metrics from existing results
        if not args.input_file:
            logger.error("--input_file is required for 'result' mode")
            return
        
        # Determine output file
        if args.output:
            summary_output = Path(args.output)
        else:
            input_path = Path(args.input_file)
            base_name = input_path.stem[19:] # remove "evaluation_results_"
            summary_output = output_dir / f"evaluation_summary_{base_name}_{timestamp}.json"
        
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a dummy API client (not used in result mode)
        # We need it for Evaluator initialization, but it won't be used
        api_client = ModelAPIClient(
            base_url=settings.QWEN_URL,
            api_key=settings.QWEN_KEY,
            model_name=settings.QWEN_MODEL,
            model_config=settings.ORG_CONFIG
        )
        
        # Create evaluator
        evaluator = Evaluator(api_client, metrics_calculator, max_new_tokens=args.max_new_tokens)
        
        # Recompute metrics
        logger.info(f"Recomputing metrics from {args.input_file}...")
        dataset_path = args.dataset_path
        if not dataset_path:
            raise ValueError("No dataset_path provided")
        
        
        aggregated = evaluator.evaluate_result(args.input_file, str(summary_output), dataset_path=dataset_path)
        
        logger.info(f"Metrics recomputation complete.")
        logger.info(f"Summary statistics saved to {summary_output}")
        logger.info(f"Metrics summary:")
        for metric_name, stats in aggregated.get("metrics", {}).items():
            logger.info(f"  {metric_name}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    else:
        # Mode: Evaluate dataset (default)
        if args.resume_from:
            resume_path = Path(args.resume_from)
            # Always write/read resume artifacts under the evaluation output_dir (e.g. results/v0_8b)
            # unless user provided an absolute path.
            if not resume_path.is_absolute():
                # Treat bare filenames and relative paths as relative to output_dir.
                resume_path = output_dir / resume_path.name
            detailed_output = resume_path
            if detailed_output.name.startswith("evaluation_results_"):
                summary_output = detailed_output.with_name(
                    detailed_output.name.replace("evaluation_results_", "evaluation_summary_", 1)
                )
            else:
                summary_output = detailed_output.with_name(detailed_output.stem + "_summary.json")
        elif args.output:
            # If user provided output, use it as base name
            output_path = Path(args.output)
            base_name = output_path.stem
            detailed_output = output_dir / f"{base_name}_{timestamp}.json"
            summary_output = output_dir / f"{base_name}_summary_{timestamp}.json"
        else:
            # Default: use timestamp in filename
            detailed_output = output_dir / f"evaluation_results_{timestamp}.json"
            summary_output = output_dir / f"evaluation_summary_{timestamp}.json"
        
        
        tokenizer = None
        model_name = args.checkpoint_path if args.checkpoint_path else args.model
        logger.debug(f"model name: {model_name}")
        tokenizer = _get_tokenizer(tokenizer, model_name)
        # Initialize API client
        if args.checkpoint_path:
            # Use local model
            logger.info(f"Using local model from checkpoint: {args.checkpoint_path}")
            logger.info(f"lora: {args.lora}, lora_keep_adapter: {args.lora_keep_adapter}")
            api_client = LocalModelClient(
                tokenizer=tokenizer,
                checkpoint_path=model_name,
                device=args.device,
                dtype=args.dtype,
                capsule_config_path=args.capsule_config_path,
                visualize_kv_cache=args.visualize_kv_cache,
                disable_kv_pruning=args.disable_kv_pruning,
                kv_cache_dir=args.kv_cache_dir,
                lora=args.lora,
                lora_unload=not args.lora_keep_adapter,
            )
        else:
            # Use API client
            logger.info(f"Using API client for model: {args.model}")
            api_client = ModelAPIClient(
                tokenizer=tokenizer,
                base_url=args.api_url,
                api_key=args.api_key,
                model_name=args.model,
                model_config=settings.ORG_CONFIG
            )
        
        # Create evaluator
        evaluator = Evaluator(api_client, metrics_calculator, max_new_tokens=args.max_new_tokens)
        
        # Helper to serialize results into JSON-friendly format
        def _serialize_results(results):
            return [
                {
                    "sample_id": r.sample_id,
                    "turn_results": [
                        {
                            "turn_id": tr.turn_id,
                            "metrics": tr.metrics,
                            "performance_metrics": tr.performance_metrics,
                            "ground_truth_tool_calls": [tc.to_dict() for tc in tr.ground_truth_tool_calls],
                            "predicted_tool_calls": [tc.to_dict() for tc in tr.predicted_tool_calls],
                            "ground_truth_response": tr.ground_truth_response,
                            "predicted_response": tr.predicted_response
                        }
                        for tr in r.turn_results
                    ],
                    "error": r.error
                }
                for r in results
            ]

        def _deserialize_results(results_data):
            # Convert on-disk JSON (eval.py format) back into EvaluationResult objects
            from objs import ToolCall, TurnResult
            from objs.data_models import EvaluationResult

            results = []
            for sample_data in results_data:
                sample_id = sample_data.get("sample_id", 0)
                error = sample_data.get("error")
                turn_results = []
                for tr_data in sample_data.get("turn_results", []):
                    gt_tool_calls = [ToolCall.from_dict(tc) for tc in tr_data.get("ground_truth_tool_calls", [])]
                    pred_tool_calls = [ToolCall.from_dict(tc) for tc in tr_data.get("predicted_tool_calls", [])]
                    tr = TurnResult(
                        turn_id=tr_data.get("turn_id", 0),
                        ground_truth_tool_calls=gt_tool_calls,
                        predicted_tool_calls=pred_tool_calls,
                        ground_truth_response=tr_data.get("ground_truth_response"),
                        predicted_response=tr_data.get("predicted_response"),
                        metrics=tr_data.get("metrics", {}) or {},
                        performance_metrics=tr_data.get("performance_metrics", {}) or {},
                    )
                    turn_results.append(tr)

                results.append(
                    EvaluationResult(
                        sample_id=sample_id,
                        ground_truth_answer=sample_data.get("ground_truth_answer", "") or "",
                        predicted_answer=sample_data.get("predicted_answer", "") or "",
                        ground_truth_tool_calls=[ToolCall.from_dict(tc) for tc in sample_data.get("ground_truth_tool_calls", [])],
                        predicted_tool_calls=[ToolCall.from_dict(tc) for tc in sample_data.get("predicted_tool_calls", [])],
                        turn_results=turn_results,
                        error=error,
                    )
                )
            return results
        
        # Run evaluation with per-sample checkpointing
        logger.info("Starting evaluation...")
        dataset = evaluator.parser.load_dataset(args.dataset)

        if getattr(args, "diagnose", False) and isinstance(api_client, LocalModelClient) and dataset:
            from objs.api_client import diagnose_train_vs_inference, log_diag_metrics_aggregate
            logger.info(f"[DIAG] Running diagnostic on all {len(dataset)} sample(s)...")
            skipped_oom = 0
            all_turn_metrics: list = []
            for sample_idx, sample in enumerate(dataset):
                ok, turn_metrics = diagnose_train_vs_inference(
                    api_client, sample, sample_idx=sample_idx
                )
                if ok:
                    all_turn_metrics.extend(turn_metrics)
                else:
                    skipped_oom += 1
            log_diag_metrics_aggregate(all_turn_metrics)
            logger.info(
                f"[DIAG] Diagnostic complete ({len(dataset) - skipped_oom}/{len(dataset)} ok, "
                f"{skipped_oom} skipped OOM). Exiting (remove --diagnose to run full eval)."
            )
            return

        results = []
        completed_count = 0
        
        # Ensure output directory exists before we start writing checkpoints
        output_dir.mkdir(parents=True, exist_ok=True)

        if args.resume_from:
            # Prefer using summary's total_samples as the authoritative completed count.
            if summary_output.exists():
                try:
                    with open(summary_output, "r", encoding="utf-8") as f:
                        summary_data = json.load(f)
                    ts = summary_data.get("total_samples")
                    if isinstance(ts, int) and ts >= 0:
                        completed_count = ts
                except Exception as e:
                    logger.error(f"Failed to read summary for resume count {summary_output}: {e}")

            if detailed_output.exists():
                try:
                    with open(detailed_output, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)
                    if isinstance(existing_data, list):
                        results = _deserialize_results(existing_data)
                        # Fallback if summary missing/invalid
                        if completed_count == 0 and results:
                            completed_count = len(results)
                        logger.info(
                            f"Resuming from {detailed_output} with {completed_count} completed sample(s)."
                        )
                    else:
                        logger.warning(
                            f"--resume_from file did not contain a list; starting fresh: {detailed_output}"
                        )
                except Exception as e:
                    logger.warning(f"Failed to load resume file {detailed_output}: {e}. Starting fresh.")
            else:
                logger.error(f"--resume_from file not found: {detailed_output}. Starting fresh.")
        
        for i, sample in enumerate(dataset):
            if i < completed_count:
                continue
            logger.info(f"Evaluating sample {i+1}/{len(dataset)}")
            result = evaluator.evaluate_sample(sample, sample_id=i)
            results.append(result)
            
            # Prepare and save detailed results checkpoint
            detailed_results = _serialize_results(results)
            with open(detailed_output, 'w', encoding='utf-8') as f:
                json.dump(detailed_results, f, ensure_ascii=False, indent=2)
            
            # Aggregate and save summary checkpoint
            aggregated_partial = evaluator.aggregate_results(results)
            with open(summary_output, 'w', encoding='utf-8') as f:
                json.dump(aggregated_partial, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Checkpoint saved after sample {i+1}/{len(dataset)}")
        
        # Final aggregation (equivalent to last checkpoint, but logged separately)
        aggregated = evaluator.aggregate_results(results)
        
        logger.info(f"Evaluation complete.")
        logger.info(f"Detailed results saved to {detailed_output}")
        logger.info(f"Summary statistics saved to {summary_output}")
        logger.info(f"Metrics summary:")
        for metric_name, stats in aggregated.get("metrics", {}).items():
            logger.info(f"  {metric_name}: {stats['mean']:.4f} ± {stats['std']:.4f}")


if __name__ == "__main__":
    main()
