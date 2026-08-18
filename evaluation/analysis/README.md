# Wrong Answers Analysis

This directory contains scripts and results for analyzing wrong answers across three models:
- **baseline**: Baseline model evaluation results
- **cped_system**: CPED system model evaluation results  
- **org**: Original/organic model evaluation results

## Files

### Scripts

1. **`compare_wrong_answers.py`**: Main script to compare wrong answers across three models
   - Identifies wrong answers based on BLEU score and tool call F1 thresholds
   - Analyzes which models fail on which samples
   - Generates summary statistics and structured JSON output

2. **`detailed_tool_analysis.py`**: Detailed tool call analysis
   - Analyzes specific tool call name and argument differences
   - Identifies missing tools, extra tools, and argument mismatches
   - Generates detailed reports on tool-specific errors

3. **`utils.py`**: Utility functions
   - Efficient JSON loading for large files (streaming support)
   - Tool call comparison functions
   - Answer correctness determination

4. **`generate_statistics.py`**: Statistics and CSV export
   - Generates CSV files for sample comparison and tool errors
   - Creates summary statistics text file
   - Exports data for further analysis in Excel/Python

### Output Files

After running the analysis scripts, you'll find:

- **`wrong_answers_analysis.json`**: Structured analysis results
  - Model performance statistics
  - Common vs unique wrong samples
  - Tool call error patterns

- **`wrong_answers_summary.md`**: Human-readable summary report
  - Overview of wrong answer counts
  - Model comparison
  - Tool error statistics

- **`non_exact_tool_call_analysis.json`**: Analysis of samples with non-exact tool call matches
  - All samples where tool names or arguments don't match exactly
  - Detailed metrics for each sample
  - Comparison across models

- **`non_exact_tool_call_summary.md`**: Summary of non-exact matches
  - Counts of non-exact matches per model
  - Average metrics for non-exact samples
  - Name vs argument mismatch statistics

- **`non_exact_tool_call_analysis.csv`**: CSV export of non-exact matches
  - Sample-by-sample comparison
  - Metrics for each model
  - Name/argument mismatch flags

- **`detailed_tool_analysis.json`**: Detailed tool call mismatches
  - Per-sample tool call differences
  - Tool-specific error statistics

- **`detailed_tool_analysis.md`**: Detailed tool analysis report
  - Tools with most errors
  - Error breakdown by model

- **`sample_comparison.csv`**: Sample-by-sample comparison
  - Which models got each sample wrong
  - Metrics for each model per sample
  - Tool call statistics per sample

- **`tool_errors.csv`**: Tool error statistics
  - Error counts per tool per model
  - Sample counts affected by each tool

- **`summary_statistics.txt`**: Text summary of key statistics

## Usage

### Prerequisites

Activate the conda environment:
```bash
conda activate my_qwen
```

Install required packages (if not already installed):
```bash
pip install ijson loguru
# pandas is optional but recommended for better CSV handling
pip install pandas  # Optional
```

### Running the Analysis

1. **Run main comparison analysis**:
```bash
cd /home/yichu_fang/compression/baseline/evaluation
conda activate my_qwen
python analysis/compare_wrong_answers.py
```

This will:
- Load all three evaluation result files
- Identify wrong answers (default: BLEU < 0.5 or tool_call_f1 < 0.5)
- Compare which models fail on which samples
- Generate `analysis/wrong_answers_analysis.json` and `analysis/wrong_answers_summary.md`

2. **Run detailed tool analysis** (after step 1):
```bash
python analysis/detailed_tool_analysis.py
```

This will:
- Load the wrong answers analysis from step 1
- Analyze detailed tool call differences for wrong samples
- Generate `analysis/detailed_tool_analysis.json` and `analysis/detailed_tool_analysis.md`

3. **Generate statistics and CSV exports** (after step 1):
```bash
python analysis/generate_statistics.py
```

This will:
- Generate CSV files for easy analysis
- Create summary statistics text file
- Export sample comparison and tool error data

**Or run all steps at once:**
```bash
bash analysis/run_analysis.sh
```

### Customizing Thresholds

You can adjust the thresholds for determining wrong answers:

```bash
python analysis/compare_wrong_answers.py \
    --bleu_threshold 0.3 \
    --tool_f1_threshold 0.7
```

### Analyzing Non-Exact Tool Call Matches

To analyze all samples where tool call names or arguments are not exactly matched:

```bash
python analysis/compare_wrong_answers.py --analyze_non_exact
```

This will:
- Find all samples where tool calls don't match exactly (name or arguments)
- Extract metrics for these samples
- Generate `non_exact_tool_call_analysis.json` and `non_exact_tool_call_summary.md`
- Export CSV file `non_exact_tool_call_analysis.csv` with detailed metrics

The analysis identifies:
- Samples with name mismatches
- Samples with argument mismatches
- Average metrics for non-exact matches per model
- Common vs unique non-exact samples across models

### Command Line Options

**compare_wrong_answers.py**:
- `--baseline`: Path to baseline results (default: `results/evaluation_results_baseline.json`)
- `--cped`: Path to cped_system results (default: `results/evaluation_results_cped_system.json`)
- `--org`: Path to org results (default: `results/evaluation_results_org.json`)
- `--output_dir`: Output directory (default: `analysis`)
- `--bleu_threshold`: BLEU threshold for wrong answers (default: 0.5)
- `--tool_f1_threshold`: Tool call F1 threshold (default: 0.5)

**detailed_tool_analysis.py**:
- `--wrong_samples`: Path to wrong answers analysis JSON (default: `analysis/wrong_answers_analysis.json`)
- `--max_samples`: Maximum samples to analyze in detail (default: 100)
- Other options same as above

## Key Findings

The analysis answers the following questions:

1. **Which models perform worse on certain examples?**
   - See `wrong_answers_summary.md` for model-specific wrong answer counts
   - Check `unique_wrong_samples` in the JSON for samples where only one model fails

2. **How do tool calls differ in wrong answers?**
   - See `detailed_tool_analysis.md` for tool-specific error breakdowns
   - Check `tool_call_analysis` section in the JSON for error patterns

3. **What are the common failure patterns?**
   - Common wrong samples: All three models fail
   - Tool-specific errors: Which tools cause most problems
   - Argument mismatches: Common argument errors

## Data Structure

### Wrong Answers Analysis JSON Structure

```json
{
  "total_wrong_samples": 123,
  "model_performance": {
    "baseline": {"wrong_count": 100, "wrong_ids": [...]},
    "cped_system": {"wrong_count": 95, "wrong_ids": [...]},
    "org": {"wrong_count": 110, "wrong_ids": [...]}
  },
  "common_wrong_samples": [...],
  "unique_wrong_samples": {
    "baseline_only": [...],
    "cped_only": [...],
    "org_only": [...]
  },
  "tool_call_analysis": {
    "missing_tools": {...},
    "tool_specific_errors": {...}
  },
  "detailed_comparisons": [...]
}
```

### Sample Comparison Structure

Each sample in `detailed_comparisons` contains:
- `sample_id`: Sample identifier
- `baseline`/`cped_system`/`org`: Model-specific data
  - `metrics`: Evaluation metrics (BLEU, tool_call_f1, etc.)
  - `tool_comparison`: Tool call comparison statistics
  - `gt_tool_names`: Ground truth tool names
  - `pred_tool_names`: Predicted tool names

## Notes

- The scripts use streaming JSON parsing for large files to avoid memory issues
- Analysis is limited to first 100 samples for detailed comparison (configurable)
- Tool call comparison uses exact matching for arguments (normalized for float/int differences)
- **Predictions are extracted from `turn_results`**: The analysis scripts correctly extract predicted tool calls and responses from the `turn_results` array in each sample, not from the sample-level summaries. This matches how the evaluator stores predictions (one per turn).

