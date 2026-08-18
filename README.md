# ReCache

[Paper (draft)](https://www.overleaf.com/read/jwrbmcnyvxch#c02b65)

ReCache is a framework for efficient agentic language models with repeatedly
retrieved tool and skill schemas. It constructs reusable resource-level
key-value (KV) states, assigns resource-local positions for cache reuse, and
reduces resource visibility through structural and semantic pruning.

![ReCache method overview](assets/recache-method.png)

## Method

ReCache contains three components:

- **Resource-wise attention** encodes each resource independently and removes
  unnecessary attention between different resources.
- **Structural routing** exposes resource KV states only to selected
  layer--KV-head-group routes, chosen by their contribution to invocation
  loss.
- **Semantic pruning** retains invocation-critical schema fields, including
  resource names, argument names and descriptions, together with a suffix
  token for semantic aggregation.

## Results

The reported results on the unified tool/skill evaluation are:

| Configuration | Inv-F1 | Efficiency result |
| --- | ---: | --- |
| Resource-wise attention | 82.3 vs. 82.4 full visibility | 3.655x TTFT speedup |
| Full ReCache | -- | 55.24% less allocated KV-tensor memory; 1.423x faster attention |

Raw datasets and model checkpoints are not included. The repository contains
the implementation, configuration files, selection artifacts, and evaluation
utilities needed to reproduce the experiments after supplying those paths.

## Installation

```bash
git clone https://github.com/fyyc/ReCache.git
cd ReCache

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For supervised training and DeepSpeed execution, also install:

```bash
pip install -r requirements-training.txt
```

Install a CUDA-enabled PyTorch build compatible with the target machine. Set
the import paths once per shell:

```bash
export PYTHONPATH="$PWD/capsule:$PWD/evaluation:$PWD:$PYTHONPATH"
```

## Training

The main training entry point is `capsule/main/train.py`. The provided shell
wrapper configures DeepSpeed, gradient checkpointing, evaluation, checkpoint
saving, and the paper's capsule options. Run it from the `capsule` directory:

```bash
cd capsule

MODEL_PATH=/path/to/Qwen3-1.7B \
DATA_DIR=/path/to/train.json \
CUDA_VISIBLE_DEVICES=0,1 \
./train_config_poc.sh configs/models/config_11_layer20_headgroup5_17b.json
```

The training data should be in the ShareGPT-style format expected by the
collators in `utils/data_conversion/`. The wrapper defaults to full-parameter
training for Qwen3-1.7B and Qwen3-4B.

```bash
MODEL_PATH=/path/to/Qwen3-4B \
DATA_DIR=/path/to/train.json \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
./train_config_poc.sh configs/models/config_11_layer20_headgroup3_4b.json
```

Useful overrides include `NUM_TRAIN_EPOCHS`, `LEARNING_RATE`,
`PER_DEVICE_TRAIN_BATCH_SIZE`, `GRADIENT_ACCUMULATION_STEPS`,
`RESUME_FROM_CHECKPOINT`, and `TRAIN_BY_STEPS=1`. The script writes checkpoints
under `capsule/data/outputs/` by default. Use `config_00.json` for the
uncompressed baseline and the `config_11_*` files for resource compression
settings.

## Evaluation

Evaluate a local checkpoint on a ShareGPT-format tool-use dataset from the
repository root:

```bash
python evaluation/eval.py \
  --dataset /path/to/test.json \
  --checkpoint_path /path/to/checkpoint \
  --capsule_config_path capsule/configs/models/config_11_layer20_headgroup3_4b.json
```

For loss-based out-of-domain evaluation, use:

```bash
python capsule/main/eval_ood.py \
  --checkpoint /path/to/checkpoint \
  --model_name_or_path /path/to/Qwen3-1.7B \
  --capsule_config_path capsule/configs/models/config_11_layer20_headgroup5_17b.json \
  --ood_eval_data /path/to/ood.json
```

`evaluation/` provides tool-call parsing, local/API model clients, invocation
metrics, and multi-turn result aggregation. The structural contribution
artifacts are under `capsule/analysis/selection_runs/`.

## Repository structure

```text
capsule/
  src/                 ReCache attention, masking, Qwen3 model, and trainer
  configs/             Model, pruning, position, and DeepSpeed configurations
  main/                Training and out-of-domain evaluation entry points
  analysis/            Selection results, efficiency data, and plotting tools
evaluation/             Dataset evaluation, parsers, clients, and metrics
configs/                 Evaluation settings and logging helpers
utils/                   ShareGPT data conversion and collators
requirements*.txt        Runtime and training dependencies
```

The repository preserves the original v1.0.0 paths so existing launch scripts
remain usable. The external training framework, raw datasets, checkpoints,
and unrelated exploratory files are intentionally not vendored.

## Citation

```bibtex
@article{fang2026recache,
  title   = {ReCache: Resource Reuse and Compression for Efficient Agentic Language Models},
  author  = {Fang, Yichu and Wei, Sitong and Hu, Haozhe and Shen, Xiaoyu},
  year    = {2026},
  note    = {Manuscript},
  url     = {https://www.overleaf.com/read/jwrbmcnyvxch#c02b65}
}
```

The attention-mask and compact-attention components build on the project's
earlier Activation Beacon implementation.
