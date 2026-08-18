# Quick Start Guide

## Quick Run

To run the complete analysis pipeline:

```bash
cd /home/yichu_fang/compression/baseline/evaluation
conda activate my_qwen
bash analysis/run_analysis.sh
```

This will:
1. Compare wrong answers across three models
2. Analyze detailed tool call differences
3. Generate statistics and CSV exports

## Output Files

After running, check the `analysis/` directory for:

### Main Results
- **wrong_answers_analysis.json** - Complete structured analysis
- **wrong_answers_summary.md** - Human-readable summary
- **sample_comparison.csv** - Sample-by-sample comparison (Excel-friendly)
- **tool_errors.csv** - Tool error statistics (Excel-friendly)
- **summary_statistics.txt** - Quick statistics overview

### Detailed Analysis
- **detailed_tool_analysis.json** - Detailed tool call mismatches
- **detailed_tool_analysis.md** - Tool error breakdown report

## Key Questions Answered

### 1. Which models perform worse on certain examples?

Check `wrong_answers_summary.md`:
- Model performance section shows wrong answer counts
- Unique wrong samples section shows model-specific failures

Or check `sample_comparison.csv`:
- Filter by `baseline_wrong`, `cped_system_wrong`, `org_wrong` columns
- Look at `wrong_type` column for common vs unique failures

### 2. How do tool calls differ in wrong answers?

Check `detailed_tool_analysis.md`:
- Tools with most errors
- Error breakdown by model

Or check `tool_errors.csv`:
- Sort by `total_errors` to find problematic tools
- Compare error counts across models

### 3. What are common failure patterns?

Check `wrong_answers_analysis.json`:
- `common_wrong_samples`: All three models fail
- `tool_call_analysis.tool_specific_errors`: Tool-specific patterns
- `detailed_comparisons`: Per-sample detailed analysis

## Customization

### Adjust Wrong Answer Thresholds

Edit `run_analysis.sh` or run manually:

```bash
python analysis/compare_wrong_answers.py \
    --bleu_threshold 0.3 \
    --tool_f1_threshold 0.7
```

### Analyze More Samples in Detail

```bash
python analysis/detailed_tool_analysis.py \
    --max_samples 200
```

## Troubleshooting

### Large Files

The scripts use streaming JSON parsing to handle large files efficiently. If you encounter memory issues:
- Reduce `--max_samples` in detailed analysis
- Process files in batches

### Missing Dependencies

```bash
pip install ijson loguru
# Optional but recommended:
pip install pandas
```

### Conda Environment

Make sure to activate the correct environment:
```bash
source /data/Anaconda3_new/bin/activate
conda activate my_qwen
```

