# ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents

Paper: [arXiv:2608.19662](http://arxiv.org/abs/2608.19662)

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
  layer--KV head group routes, chosen by their contribution to invocation
  loss.
- **Semantic pruning** retains invocation-critical schema fields, including
  resource names, argument names and descriptions, together with a suffix
  token for semantic aggregation.

## Results

Experiments are conducted on Qwen3-1.7B and Qwen3-4B with a unified benchmark
of tool- and skill-use data, including in-distribution and resource-disjoint
out-of-distribution tests.

| Configuration | Inv-F1 | Efficiency |
| --- | ---: | --- |
| Dense | 82.4 (in-domain) | Reference |
| Resource-wise attention ($\Omega_{\mathrm{full}}$) | 82.3 (in-domain) | 3.655x TTFT speedup |
| ReCache | 80.3 (in-domain), 60.8 (OOD) | 92.43% less allocated KV memory; 1.423x faster attention |

ReCache retains 97.5% of dense invocation performance in-domain and 91.8% on
unseen resources. Across increasing resource lengths, allocated resource KV
memory is capped at approximately 0.03 GiB.

## Installation

```bash
git clone https://github.com/EIT-NLP/ReCache.git
cd ReCache

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set the import paths from the repository root:

```bash
export PYTHONPATH="$PWD/capsule:$PWD/evaluation:$PWD:$PYTHONPATH"
```

The repository expects the model weights and datasets to be supplied
separately. The training dependencies include DeepSpeed and plotting support:

```bash
pip install -r requirements-training.txt
```

## Training

Training is launched only through `capsule/train_config.sh`. The two model
configurations are:

- `capsule/configs/models/config_00.json`: dense baseline without ReCache.
- `capsule/configs/models/config_recache.json`: final ReCache configuration.

Run from the `capsule` directory and provide the model and dataset paths:

```bash
cd capsule

MODEL_PATH=/path/to/Qwen3-1.7B \
DATA_DIR=/path/to/train.json \
CUDA_VISIBLE_DEVICES=0,1 \
./train_config.sh configs/models/config_recache.json
```

To train the dense baseline, replace the last argument with
`configs/models/config_00.json`. The wrapper configures DeepSpeed, gradient
checkpointing, evaluation, checkpoint saving, and the fixed training schedule
used in the paper. Common overrides include `NUM_TRAIN_EPOCHS`,
`LEARNING_RATE`, `RESUME_FROM_CHECKPOINT`, and `TRAIN_BY_STEPS=1`.

## Evaluation

Use `evaluation/eval.py` for tool-call and answer evaluation on a ShareGPT
format dataset:

```bash
python evaluation/eval.py \
  --dataset /path/to/test.json \
  --checkpoint_path /path/to/checkpoint \
  --capsule_config_path capsule/configs/models/config_recache.json
```

The evaluation package provides ShareGPT parsing, local/API model clients,
tool-call extraction, invocation metrics, and multi-turn result aggregation.

## Repository structure

```text
capsule/
  src/                 ReCache attention, masking, Qwen3 model, and trainer
  configs/models/      Dense and final ReCache configurations only
  data/deepspeed/      DeepSpeed runtime configurations
  main/train.py        Training entry point
  train_config.sh      The only training launcher
evaluation/             Dataset evaluation, parsers, clients, and metrics
configs/                 Evaluation settings and logging helpers
utils/                   ShareGPT data conversion and collators
requirements*.txt        Runtime and training dependencies
```

## Citation

```bibtex
@article{fang2026recache,
  title   = {ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents},
  author  = {Fang, Yichu and Wei, Sitong and Hu, Haozhe and Shen, Xiaoyu},
  journal = {arXiv preprint arXiv:2608.19662},
  year    = {2026},
  url     = {http://arxiv.org/abs/2608.19662}
}
```
