# Function Calling Evaluation Script

This evaluation script evaluates function calling/agent models by comparing tool call parameters and final answers against ground truth.

## Features

- **ShareGPT Format Support**: Reads datasets in ShareGPT format
- **Context-Aware Evaluation**: Evaluates responses given full conversation context
- **Qwen Format Handling**: Automatically handles Qwen model format with `<|im_start|>` tags
- **Extensible Metrics**: Easy to add/remove custom metrics
- **OOP Design**: Clean, object-oriented architecture

## Usage

### Basic Usage

```bash
python evaluation.py \
    --dataset dataset/dataset_small_sharegpt/test_sample_5_filtered.json \
    --api_url http://localhost:8000/v1 \
    --api_key 0 \
    --model test \
    --output evaluation_results.json
```

### Arguments

- `--dataset`: Path to ShareGPT format dataset (required)
- `--api_url`: API base URL (default: `http://localhost:8000/v1`)
- `--api_key`: API key (default: `0`)
- `--model`: Model name (default: `test`)
- `--output`: Output file path (default: `evaluation_results.json`)

## Adding Custom Metrics

The script uses a flexible metrics system. To add a custom metric:

```python
from evaluation import Evaluator, MetricsCalculator, DefaultMetrics, EvaluationResult

# Create metrics calculator
metrics_calculator = MetricsCalculator()

# Register default metrics
metrics_calculator.register_metric("answer_bleu", DefaultMetrics.calculate_bleu)
metrics_calculator.register_metric("tool_call_precision", DefaultMetrics.calculate_tool_call_precision)

# Add custom metric
def my_custom_metric(result: EvaluationResult) -> float:
    # Your metric calculation here
    return score

metrics_calculator.register_metric("my_metric", my_custom_metric)

# Use in evaluator
evaluator = Evaluator(api_client, metrics_calculator)
```

## Default Metrics

- **answer_bleu**: BLEU score for final answers
- **tool_call_precision**: Precision for tool call parameters
- **tool_call_recall**: Recall for tool call parameters
- **tool_call_f1**: F1 score for tool calls

## Output Format

The output JSON file contains:

```json
{
  "aggregated": {
    "total_samples": 5,
    "valid_samples": 5,
    "metrics": {
      "answer_bleu": {
        "mean": 0.85,
        "std": 0.10,
        "min": 0.70,
        "max": 0.95
      },
      "tool_call_precision": {
        "mean": 0.90,
        "std": 0.05,
        "min": 0.85,
        "max": 0.95
      }
    }
  },
  "detailed_results": [
    {
      "sample_id": 0,
      "ground_truth_answer": "...",
      "predicted_answer": "...",
      "ground_truth_tool_calls": [...],
      "predicted_tool_calls": [...],
      "metrics": {...},
      "error": null
    }
  ]
}
```

## Architecture

- **ShareGPTParser**: Parses ShareGPT format datasets
- **QwenToolExtractor**: Extracts tool calls from Qwen format responses
- **ModelAPIClient**: Handles API calls to local model
- **MetricsCalculator**: Manages metric registration and calculation
- **Evaluator**: Main evaluation orchestrator

## Requirements

- `openai>=1.5.0`: For API client
- `nltk` or `sacrebleu`: For BLEU calculation (optional)
- `loguru`: For logging

