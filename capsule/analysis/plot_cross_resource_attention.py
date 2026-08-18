#!/usr/bin/env python3
"""Accumulate and plot causal cross-resource attention for ShareGPT tool data.

Two execution modes are supported:

1. Compute + plot: provide ``--input-json`` and ``--model-path``. The input is
   preprocessed through the same ``Data.prepare_train_data`` path used by
   ``main/train.py``. Standard dense causal attention is then requested from
   the backbone; ``per_tool_boundaries`` are deliberately *not* passed to the
   model, and the per-tool/block-wise attention switch is forced off.
2. Plot only: omit ``--input-json``. The script reads ``--artifact-json`` and
   reproduces the figure without loading a model or dataset.

The raw token maps are not resized wholesale. Each tool/resource span is split
into the same number of relative-position bins. For every query bin, attention
probabilities are summed inside each key bin and averaged over query tokens and
heads. Sample maps are then averaged with equal weight. This preserves tool
boundaries and prevents long schemas from dominating the aggregate.

In addition to the square resource→resource map, the script aggregates a
separate conversation→resource strip: tokens after the last resource act as
queries, and *exact* per-token attention onto each resource key is recorded.
Within each resource those attentions are L1-normalized and each token is
placed on a relative-position axis in ``[0, 1]`` (so variable-length resources
align across samples). The strip is drawn at a dense relative-position
resolution under each resource block. The average-C strip is drawn full-width
under the figure (map + colorbar) on its own relative-position axis—without
collapsing keys into the main map's bins or altering the map axes.

Example (run from the repository root)::

    python capsule/analysis/plot_cross_resource_attention.py \
      --input-json dataset/dataset_v1/train/selection_1000.json \
      --model-path /srv/models/qwen3-4b \
      --artifact-json capsule/analysis/cross_heatmap/4b_44.json \
      --output-figure capsule/analysis/cross_heatmap/4b_44.pdf \
      --num-samples 1000 --max-tools 4 --bins-per-tool 4

Replot from the saved artifact::

    python capsule/analysis/plot_cross_resource_attention.py \
      --artifact-json capsule/analysis/cross_resource_attention.json \
      --output-figure capsule/analysis/cross_resource_attention.pdf

When conversation data is present, the default is two width-aligned subfigure
PDFs for one-column stacking: ``{stem}_map.pdf`` (attention map + colorbar)
and ``{stem}_c.pdf`` (average conversation strip). Pass ``--no-split-subfigures``
to keep a single combined figure at ``--output-figure``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


LOGGER = logging.getLogger("cross_resource_attention")
SCHEMA_VERSION = "cross_resource_attention_v7"
SUPPORTED_SCHEMA_VERSIONS = {
    "cross_resource_attention_v1",
    "cross_resource_attention_v2",
    "cross_resource_attention_v3",
    "cross_resource_attention_v4",
    "cross_resource_attention_v5",
    "cross_resource_attention_v6",
    "cross_resource_attention_v7",
}

CAPSULE_ROOT = Path(__file__).resolve().parents[1]
torch: Any = None
Data: Any = None
DefaultDataCollator: Any = None


def _load_compute_dependencies() -> None:
    """Load model/data dependencies only when attention extraction is requested."""
    global torch, Data, DefaultDataCollator
    if torch is not None:
        return
    import torch as torch_module

    if str(CAPSULE_ROOT) not in sys.path:
        sys.path.insert(0, str(CAPSULE_ROOT))
    from src.data import Data as data_class
    from src.utils import DefaultDataCollator as data_collator_class

    torch = torch_module
    Data = data_class
    DefaultDataCollator = data_collator_class


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input-json",
        default=None,
        help=(
            "ShareGPT JSON/JSONL input. If omitted (or set to 'null'/'none'), "
            "plot-only mode loads --artifact-json."
        ),
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Backbone Hugging Face checkpoint; required in compute mode.",
    )
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        help="Optional tokenizer checkpoint. Default: --model-path.",
    )
    parser.add_argument("--artifact-json", required=True, help="Output/input reproducibility artifact.")
    parser.add_argument(
        "--output-figure",
        required=True,
        help=(
            "Figure path (.pdf, .png, or .svg). With conversation data and "
            "--split-subfigures (default), writes {stem}_map and {stem}_c beside it."
        ),
    )
    parser.add_argument(
        "--split-subfigures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When conversation data is present, write two width-aligned PDFs "
            "({stem}_map, {stem}_c) for one-column subfigure stacking. "
            "Disable with --no-split-subfigures for a single combined figure."
        ),
    )

    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--max-tools", type=int, default=8)
    parser.add_argument("--bins-per-tool", type=int, default=8)
    parser.add_argument(
        "--conversation-resolution",
        type=int,
        default=128,
        help=(
            "Dense relative-position slots per resource for the conversation strip "
            "(token positions normalized to [0, 1] within each resource)."
        ),
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="Layers to aggregate: all, last, last:N, or comma/range form (e.g. 20-35,35).",
    )
    parser.add_argument("--chat-template", default="qwen3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-cache-dir", default=None)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default=None, help="Default: cuda:0 when available, otherwise cpu.")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress-every", type=int, default=10)

    # Plot choices are intentionally CLI-overridable because the color set is not final.
    parser.add_argument("--cmap", default=None, help="Override the artifact/default colormap.")
    parser.add_argument("--cross-outline-color", default=None, help="Override cross-block outlines.")
    parser.add_argument(
        "--conversation-outline-color",
        default=None,
        help="Override the later-conversation strip outline color.",
    )
    parser.add_argument("--resource-label", default="Resource")
    parser.add_argument("--title", default=None, help="Override the artifact/default title.")
    parser.add_argument(
        "--vmax-percentile",
        type=float,
        default=None,
        help="Robust color maximum over finite positive cells; use 100 for the true maximum.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Mark the top-k peaks on the average conversation strip (1–10).",
    )
    return parser.parse_args()


def _is_null_path(value: str | None) -> bool:
    return value is None or str(value).strip().lower() in {"", "null", "none"}


def _dtype_from_name(name: str, device: torch.device) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    if name == "bf16":
        if device.type == "cpu":
            LOGGER.warning("bf16 on CPU is not consistently supported; using fp32.")
            return torch.float32
        return torch.bfloat16
    if name == "fp16":
        if device.type == "cpu":
            LOGGER.warning("fp16 on CPU is not consistently supported; using fp32.")
            return torch.float32
        return torch.float16
    return torch.float32


def _training_preprocessing_kwargs(config: Any) -> dict[str, Any]:
    """Recover the preprocessing fields flattened into a trained model config.

    These are the same arguments forwarded by ``main/train.py`` to
    ``Data.prepare_train_data``. Defaults match that file when no capsule
    configuration is attached to a plain backbone checkpoint.
    """

    def value(name: str, default: Any) -> Any:
        found = getattr(config, name, None)
        return default if found is None else found

    return {
        "token_config": None,
        "compress_tool_names": bool(value("capsule_designated_compress_tool_names", True)),
        "compress_arg_names": bool(value("capsule_designated_compress_arg_names", True)),
        "compress_sl_tokens": bool(value("capsule_designated_compress_sl_tokens", True)),
        "salient_tokens_json_path": value("capsule_designated_salient_tokens_json_path", None),
        "salient_positions_json_path": value("capsule_designated_salient_positions_json_path", None),
        "salient_position_window_frac": float(
            value("capsule_designated_salient_position_window_frac", 0.02)
        ),
        "salient_position_random_seed": value(
            "capsule_designated_salient_position_random_seed", None
        ),
        "args_saliency": bool(value("capsule_args_saliency", False)),
        "args_saliency_path": value("capsule_args_saliency_path", None),
        "args_salience_window_frac": float(value("capsule_args_salience_window_frac", 0.02)),
        "args_salience_window_n": value("capsule_args_salience_window_n", None),
        "content_tool_name": bool(value("capsule_designated_content_tool_name", False)),
        "existing_token_position": value("capsule_existing_token_position", None),
    }


def _prepare_dataset(args: argparse.Namespace, tokenizer: Any, config: Any) -> Any:
    kwargs = _training_preprocessing_kwargs(config)
    LOGGER.info("Preprocessing with Data.prepare_train_data and arguments: %s", kwargs)
    dataset = Data.prepare_train_data(
        args.input_json,
        tokenizer=tokenizer,
        max_length=args.max_length,
        min_length=args.min_length,
        chat_template=args.chat_template,
        seed=args.seed,
        cache_dir=args.dataset_cache_dir,
        print_example=False,
        **kwargs,
    )
    if dataset is None or len(dataset) == 0:
        raise RuntimeError(f"No usable examples after preprocessing {args.input_json!r}.")
    return dataset


def _load_backbone(args: argparse.Namespace, device: torch.device) -> tuple[Any, Any, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer_path = args.tokenizer_path or args.model_path
    config = AutoConfig.from_pretrained(
        args.model_path, trust_remote_code=args.trust_remote_code
    )

    # Explicitly disable custom block-wise/per-tool isolation. Compression is
    # also disabled because this figure measures the unmodified backbone.
    setattr(config, "capsule_position_per_tool_self_attention", False)
    setattr(config, "capsule_position_enable_compression", False)
    setattr(config, "enable_capsule", False)
    config.output_attentions = True
    config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        padding_side="left",  # ModelArgs/train.py default.
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs: dict[str, Any] = {
        "config": config,
        "trust_remote_code": args.trust_remote_code,
        "attn_implementation": "eager",  # Required for returned attention probabilities.
        "low_cpu_mem_usage": True,
    }
    dtype = _dtype_from_name(args.dtype, device)
    model_kwargs["dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)
    model = model.to(device)
    model.eval()
    return model, tokenizer, config


def _parse_layer_spec(spec: str, n_layers: int) -> list[int]:
    text = spec.strip().lower()
    if text == "all":
        return list(range(n_layers))
    if text == "last":
        return [n_layers - 1]
    if text.startswith("last:"):
        count = int(text.split(":", 1)[1])
        if count <= 0:
            raise ValueError("last:N requires N > 0.")
        return list(range(max(0, n_layers - count), n_layers))

    # Also accept a JSON/Python-like list for convenient explicit selection:
    # --layers "[10, 20, 21, 30]"
    if text.startswith("[") or text.endswith("]"):
        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError(
                f"Invalid bracketed --layers={spec!r}; expected forms such as "
                "'[10, 20, 21, 30]'."
            )
        text = text[1:-1].strip()

    selected: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_text, hi_text = part.split("-", 1)
            lo, hi = int(lo_text), int(hi_text)
            if hi < lo:
                lo, hi = hi, lo
            selected.update(range(lo, hi + 1))
        else:
            selected.add(int(part))
    bad = sorted(i for i in selected if i < 0 or i >= n_layers)
    if bad or not selected:
        raise ValueError(f"Invalid --layers={spec!r} for a {n_layers}-layer model: {bad}")
    return sorted(selected)


def _valid_tool_boundaries(raw: Any, seq_len: int, max_tools: int) -> list[tuple[int, int]]:
    if isinstance(raw, torch.Tensor):
        raw = raw.detach().cpu().tolist()
    out: list[tuple[int, int]] = []
    if not isinstance(raw, (list, tuple)):
        return out
    for span in raw:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            continue
        start, end = int(span[0]), int(span[1])
        if start < 0 or end <= start or start >= seq_len:
            continue
        end = min(end, seq_len)
        if out and start < out[-1][1]:
            LOGGER.warning("Skipping overlapping/non-monotonic tool span [%d, %d).", start, end)
            continue
        out.append((start, end))
        if len(out) == max_tools:
            break
    return out


def _relative_bins(
    boundaries: list[tuple[int, int]], bins_per_tool: int
) -> tuple[list[np.ndarray], list[int]]:
    bins: list[np.ndarray] = []
    owner: list[int] = []
    for tool_index, (start, end) in enumerate(boundaries):
        for token_group in np.array_split(np.arange(start, end, dtype=np.int64), bins_per_tool):
            bins.append(token_group)
            owner.append(tool_index)
    return bins, owner


def _conversation_query_positions(
    boundaries: list[tuple[int, int]], seq_len: int
) -> np.ndarray:
    """Token indices after the last resource span (later conversation / suffix)."""
    if not boundaries:
        return np.asarray([], dtype=np.int64)
    conversation_start = int(boundaries[-1][1])
    if conversation_start >= seq_len:
        return np.asarray([], dtype=np.int64)
    return np.arange(conversation_start, seq_len, dtype=np.int64)


def _token_to_key_bin_map(
    bins: list[np.ndarray],
    seq_len: int,
    device: Any,
) -> tuple[Any, np.ndarray]:
    token_to_key_bin = torch.full((seq_len,), -1, dtype=torch.long, device=device)
    nonempty = np.zeros(len(bins), dtype=bool)
    for bin_index, positions in enumerate(bins):
        if positions.size:
            idx = torch.as_tensor(positions, dtype=torch.long, device=device)
            token_to_key_bin[idx] = bin_index
            nonempty[bin_index] = True
    return token_to_key_bin, nonempty


def _layer_to_binned_map(
    layer_attention: torch.Tensor,
    bins: list[np.ndarray],
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return [bin, bin] attention mass and its causal/data-valid mask."""
    n_bins = len(bins)
    device = layer_attention.device
    # [heads, query, key] -> [query, key]
    mean_heads = layer_attention[0].to(torch.float32).mean(dim=0)
    token_to_key_bin, nonempty = _token_to_key_bin_map(bins, seq_len, device)

    values = np.full((n_bins, n_bins), np.nan, dtype=np.float64)
    valid_keys = token_to_key_bin >= 0
    for query_bin, positions in enumerate(bins):
        if not positions.size:
            continue
        qidx = torch.as_tensor(positions, dtype=torch.long, device=device)
        key_mass = mean_heads.index_select(0, qidx).mean(dim=0)
        row = torch.zeros(n_bins, dtype=torch.float32, device=device)
        row.scatter_add_(0, token_to_key_bin[valid_keys], key_mass[valid_keys])
        row_np = row.detach().cpu().numpy().astype(np.float64, copy=False)
        causal = np.arange(n_bins) <= query_bin
        allowed = causal & nonempty
        values[query_bin, allowed] = row_np[allowed]
    valid = np.isfinite(values)
    return values, valid


def _exact_tokens_to_unit_grid(
    token_atts: np.ndarray, resolution: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map exact token attentions onto a dense relative-position grid in ``[0, 1]``.

    Token ``i`` of ``n`` sits at relative position ``i / (n - 1)`` (or ``0`` when
    ``n == 1``). Values are L1-normalized, then linearly resampled onto
    ``resolution`` slots so every sample—regardless of resource length—contributes
    a full curve on the same axis (first token → 0, last token → 1). The resampled
    curve is re-normalized to sum to 1.
    """
    if resolution <= 0:
        raise ValueError("resolution must be positive.")
    values = np.full(resolution, np.nan, dtype=np.float64)
    valid = np.zeros(resolution, dtype=bool)
    if token_atts.size == 0:
        return values, valid
    total = float(token_atts.sum())
    if total <= 0.0:
        return values, valid
    normed = np.asarray(token_atts, dtype=np.float64) / total
    n = int(normed.size)
    if n == 1:
        values[:] = float(normed[0]) / resolution
        return values, np.ones(resolution, dtype=bool)
    x_src = np.linspace(0.0, 1.0, num=n)
    x_dst = np.linspace(0.0, 1.0, num=resolution)
    resampled = np.interp(x_dst, x_src, normed).astype(np.float64, copy=False)
    denom = float(resampled.sum())
    if denom <= 0.0:
        return values, valid
    values[:] = resampled / denom
    return values, np.ones(resolution, dtype=bool)


def _layer_to_conversation_key_row(
    layer_attention: torch.Tensor,
    boundaries: list[tuple[int, int]],
    query_positions: np.ndarray,
    max_resources: int,
    conversation_resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-token conversation→resource profile on a unit-interval grid.

    For each resource:
    1. Read exact softmax attention on every key token (mean over conversation
       queries / heads).
    2. L1-normalize within the resource for the relative-position profile.
    3. Place each token on relative position ``[0, 1]`` and deposit onto
       ``conversation_resolution`` slots (handles variable resource lengths).
    4. Also record the absolute mean attention over that resource's key tokens
       (comparable across resources; not L1-normalized).
    """
    total = max_resources * conversation_resolution
    values = np.full(total, np.nan, dtype=np.float64)
    valid = np.zeros(total, dtype=bool)
    resource_means = np.full(max_resources, np.nan, dtype=np.float64)
    resource_valid = np.zeros(max_resources, dtype=bool)
    if query_positions.size == 0 or not boundaries:
        return values, valid, resource_means, resource_valid

    device = layer_attention.device
    mean_heads = layer_attention[0].to(torch.float32).mean(dim=0)
    qidx = torch.as_tensor(query_positions, dtype=torch.long, device=device)
    key_mass = mean_heads.index_select(0, qidx).mean(dim=0)

    n = min(len(boundaries), max_resources)
    for resource_index, (start, end) in enumerate(boundaries[:n]):
        if end <= start:
            continue
        token_atts = key_mass[start:end].detach().cpu().numpy().astype(np.float64, copy=False)
        resource_means[resource_index] = float(token_atts.mean())
        resource_valid[resource_index] = True
        profile, profile_valid = _exact_tokens_to_unit_grid(
            token_atts, conversation_resolution
        )
        offset = resource_index * conversation_resolution
        values[offset : offset + conversation_resolution] = profile
        valid[offset : offset + conversation_resolution] = profile_valid
    return values, valid, resource_means, resource_valid


def _layer_mass_metrics(
    layer_attention: torch.Tensor, boundaries: list[tuple[int, int]]
) -> dict[str, float]:
    mean_heads = layer_attention[0].to(torch.float32).mean(dim=0)
    within_rows: list[torch.Tensor] = []
    cross_rows: list[torch.Tensor] = []
    for tool_index, (q_start, q_end) in enumerate(boundaries):
        query = mean_heads[q_start:q_end]
        if query.numel() == 0:
            continue
        within_rows.append(query[:, q_start:q_end].sum(dim=-1))
        if tool_index > 0:
            previous_parts = [query[:, s:e] for s, e in boundaries[:tool_index]]
            cross_rows.append(torch.cat(previous_parts, dim=-1).sum(dim=-1))
        else:
            cross_rows.append(torch.zeros(query.shape[0], device=query.device))
    if not within_rows:
        return {"within_mass": float("nan"), "cross_mass": float("nan"), "cross_share": float("nan")}
    within = torch.cat(within_rows).mean().item()
    cross = torch.cat(cross_rows).mean().item()
    denom = within + cross
    return {
        "within_mass": float(within),
        "cross_mass": float(cross),
        "cross_share": float(cross / denom) if denom > 0 else float("nan"),
    }


class MatrixAccumulator:
    def __init__(self, shape: tuple[int, int]) -> None:
        self.total = np.zeros(shape, dtype=np.float64)
        self.total_sq = np.zeros(shape, dtype=np.float64)
        self.count = np.zeros(shape, dtype=np.int64)

    def add(self, values: np.ndarray, valid: np.ndarray) -> None:
        self.total[valid] += values[valid]
        self.total_sq[valid] += np.square(values[valid])
        self.count[valid] += 1

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        mean = np.full_like(self.total, np.nan)
        std = np.full_like(self.total, np.nan)
        has = self.count > 0
        mean[has] = self.total[has] / self.count[has]
        variance = np.zeros_like(self.total)
        variance[has] = self.total_sq[has] / self.count[has] - np.square(mean[has])
        std[has] = np.sqrt(np.maximum(variance[has], 0.0))
        return mean, std


class VectorAccumulator:
    def __init__(self, size: int) -> None:
        self.total = np.zeros(size, dtype=np.float64)
        self.total_sq = np.zeros(size, dtype=np.float64)
        self.count = np.zeros(size, dtype=np.int64)

    def add(self, values: np.ndarray, valid: np.ndarray) -> None:
        self.total[valid] += values[valid]
        self.total_sq[valid] += np.square(values[valid])
        self.count[valid] += 1

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        mean = np.full_like(self.total, np.nan)
        std = np.full_like(self.total, np.nan)
        has = self.count > 0
        mean[has] = self.total[has] / self.count[has]
        variance = np.zeros_like(self.total)
        variance[has] = self.total_sq[has] / self.count[has] - np.square(mean[has])
        std[has] = np.sqrt(np.maximum(variance[has], 0.0))
        return mean, std


def _finite_json_vector(vector: np.ndarray) -> list[float | None]:
    return [float(value) if np.isfinite(value) else None for value in vector]


def _sample_indices(dataset_size: int, requested: int, seed: int) -> list[int]:
    if requested <= 0:
        raise ValueError("--num-samples must be positive.")
    count = min(dataset_size, requested)
    indices = list(range(dataset_size))
    random.Random(seed).shuffle(indices)
    return sorted(indices[:count])


def _finite_json_matrix(matrix: np.ndarray) -> list[list[float | None]]:
    return [
        [float(value) if np.isfinite(value) else None for value in row]
        for row in matrix
    ]


def _mean_metric(rows: Iterable[dict[str, float]], key: str) -> float:
    vals = [float(row[key]) for row in rows if np.isfinite(row.get(key, np.nan))]
    return float(np.mean(vals)) if vals else float("nan")


def compute_artifact(args: argparse.Namespace) -> dict[str, Any]:
    _load_compute_dependencies()
    if _is_null_path(args.model_path):
        raise ValueError("--model-path is required when --input-json is provided.")
    if args.max_tools <= 0 or args.bins_per_tool <= 0:
        raise ValueError("--max-tools and --bins-per-tool must be positive.")
    if args.conversation_resolution <= 0:
        raise ValueError("--conversation-resolution must be positive.")

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model, tokenizer, config = _load_backbone(args, device)
    dataset = _prepare_dataset(args, tokenizer, config)
    indices = _sample_indices(len(dataset), args.num_samples, args.seed)
    collator = DefaultDataCollator(tokenizer)

    total_bins = args.max_tools * args.bins_per_tool
    conversation_slots = args.max_tools * args.conversation_resolution
    accumulators: dict[int, MatrixAccumulator] = {}
    conversation_accumulators: dict[int, VectorAccumulator] = {}
    conversation_mean_accumulators: dict[int, VectorAccumulator] = {}
    metric_rows: dict[int, list[dict[str, float]]] = {}
    layer_indices: list[int] | None = None
    used_samples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    conversation_sample_count = 0

    for iteration, dataset_index in enumerate(indices, start=1):
        row = dataset[dataset_index]
        batch = collator([row])
        input_ids = batch["input_ids"].to(device)
        seq_len = int(input_ids.shape[1])
        attention_mask = batch.get("attention_mask")
        if isinstance(attention_mask, torch.Tensor):
            attention_mask = attention_mask.to(device)
        else:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        # A batch of one has the same unpadded coordinates as the processed
        # dataset row. Reading the row directly also avoids mistaking the
        # collator's [batch, tools, 2] tensor for [tools, 2].
        boundaries = _valid_tool_boundaries(
            row.get("per_tool_boundaries"), seq_len, args.max_tools
        )
        if len(boundaries) < 2:
            skipped.append({"dataset_index": dataset_index, "reason": "fewer_than_two_tools"})
            continue
        bins, _owners = _relative_bins(boundaries, args.bins_per_tool)
        # Pad absent tools with empty bins so all sample maps share one layout.
        bins += [np.asarray([], dtype=np.int64)] * (total_bins - len(bins))
        conversation_queries = _conversation_query_positions(boundaries, seq_len)

        with torch.inference_mode():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
        attentions = output.attentions
        if attentions is None:
            raise RuntimeError(
                "The model returned no attention probabilities. This script forces eager "
                "attention; verify that the checkpoint supports output_attentions=True."
            )
        if layer_indices is None:
            layer_indices = _parse_layer_spec(args.layers, len(attentions))
            accumulators = {i: MatrixAccumulator((total_bins, total_bins)) for i in layer_indices}
            conversation_accumulators = {
                i: VectorAccumulator(conversation_slots) for i in layer_indices
            }
            conversation_mean_accumulators = {
                i: VectorAccumulator(args.max_tools) for i in layer_indices
            }
            metric_rows = {i: [] for i in layer_indices}
            LOGGER.info("Accumulating layers: %s", layer_indices)

        for layer_index in layer_indices:
            values, valid = _layer_to_binned_map(attentions[layer_index], bins, seq_len)
            accumulators[layer_index].add(values, valid)
            metric_rows[layer_index].append(
                _layer_mass_metrics(attentions[layer_index], boundaries)
            )
            if conversation_queries.size:
                conv_values, conv_valid, conv_means, conv_means_valid = (
                    _layer_to_conversation_key_row(
                        attentions[layer_index],
                        boundaries,
                        conversation_queries,
                        args.max_tools,
                        args.conversation_resolution,
                    )
                )
                conversation_accumulators[layer_index].add(conv_values, conv_valid)
                conversation_mean_accumulators[layer_index].add(
                    conv_means, conv_means_valid
                )

        if conversation_queries.size:
            conversation_sample_count += 1

        used_samples.append(
            {
                "dataset_index": int(dataset_index),
                "sequence_length": seq_len,
                "num_resources": len(boundaries),
                "resource_boundaries": [[int(a), int(b)] for a, b in boundaries],
                "conversation_query_count": int(conversation_queries.size),
                "conversation_start": int(boundaries[-1][1]),
            }
        )
        del output, attentions
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if iteration == 1 or iteration % max(1, args.progress_every) == 0 or iteration == len(indices):
            LOGGER.info(
                "Processed %d/%d selected rows (%d used, %d skipped).",
                iteration,
                len(indices),
                len(used_samples),
                len(skipped),
            )

    if not used_samples or layer_indices is None:
        raise RuntimeError("No sample with at least two valid resource/tool spans was found.")

    per_layer: list[dict[str, Any]] = []
    layer_means: list[np.ndarray] = []
    conversation_layer_means: list[np.ndarray] = []
    conversation_resource_layer_means: list[np.ndarray] = []
    for layer_index in layer_indices:
        mean, std = accumulators[layer_index].finish()
        conversation_mean, conversation_std = conversation_accumulators[layer_index].finish()
        resource_key_mean, resource_key_std = conversation_mean_accumulators[
            layer_index
        ].finish()
        layer_means.append(mean)
        conversation_layer_means.append(conversation_mean)
        conversation_resource_layer_means.append(resource_key_mean)
        rows = metric_rows[layer_index]
        per_layer.append(
            {
                "layer": layer_index,
                "attention_mass_mean": _finite_json_matrix(mean),
                "attention_mass_std": _finite_json_matrix(std),
                "conversation_attention_mass_mean": _finite_json_vector(conversation_mean),
                "conversation_attention_mass_std": _finite_json_vector(conversation_std),
                "conversation_resource_key_mean": _finite_json_vector(resource_key_mean),
                "conversation_resource_key_std": _finite_json_vector(resource_key_std),
                "sample_count": accumulators[layer_index].count.tolist(),
                "conversation_sample_count": conversation_accumulators[layer_index].count.tolist(),
                "metrics": {
                    "within_mass": _mean_metric(rows, "within_mass"),
                    "cross_mass": _mean_metric(rows, "cross_mass"),
                    "cross_share": _mean_metric(rows, "cross_share"),
                },
            }
        )

    with np.errstate(invalid="ignore"):
        aggregate = np.nanmean(np.stack(layer_means, axis=0), axis=0)
        conversation_aggregate = np.nanmean(
            np.stack(conversation_layer_means, axis=0), axis=0
        )
        conversation_resource_aggregate = np.nanmean(
            np.stack(conversation_resource_layer_means, axis=0), axis=0
        )
    all_metrics = [row for layer in layer_indices for row in metric_rows[layer]]
    aggregate_metrics = {
        "within_mass": _mean_metric(all_metrics, "within_mass"),
        "cross_mass": _mean_metric(all_metrics, "cross_mass"),
        "cross_share": _mean_metric(all_metrics, "cross_share"),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "definition": (
            "Each cell is attention probability mass summed over keys in a relative "
            "resource bin, averaged over query tokens, heads, samples, and selected layers. "
            "The conversation strip uses exact per-token attention from later-conversation "
            "queries onto resource keys; within each resource attentions are L1-normalized "
            "and deposited on a relative-position axis in [0, 1] (dense resolution) so "
            "variable-length resources align across samples. The low resource-key row shows "
            "absolute mean attention over each resource's key tokens (not L1-normalized). "
            "The average-C strip spans the full figure width (map + colorbar)."
        ),
        "causal_attention": True,
        "block_wise_attention": False,
        "model": {
            "path": str(Path(args.model_path).expanduser().resolve()),
            "tokenizer_path": str(Path(args.tokenizer_path or args.model_path).expanduser().resolve()),
            "dtype": args.dtype,
            "attention_implementation": "eager",
        },
        "data": {
            "input_json": str(Path(args.input_json).expanduser().resolve()),
            "dataset_size_after_preprocessing": len(dataset),
            "selected_sample_count": len(indices),
            "used_sample_count": len(used_samples),
            "conversation_sample_count": conversation_sample_count,
            "skipped_sample_count": len(skipped),
            "used_samples": used_samples,
            "skipped_samples": skipped,
        },
        "preprocessing": {
            "entrypoint": "src.data.Data.prepare_train_data",
            "chat_template": args.chat_template,
            "max_length": args.max_length,
            "min_length": args.min_length,
            "seed": args.seed,
            "arguments": _training_preprocessing_kwargs(config),
        },
        "aggregation": {
            "sample_weighting": "equal",
            "head_reduction": "mean",
            "layer_reduction": "mean",
            "layers": layer_indices,
            "max_resources": args.max_tools,
            "bins_per_resource": args.bins_per_tool,
            "resource_labels": [f"{args.resource_label} {i + 1}" for i in range(args.max_tools)],
            "bin_boundaries": [i * args.bins_per_tool for i in range(args.max_tools + 1)],
            "conversation_query_definition": (
                "All tokens after the last resource span (later conversation / suffix)."
            ),
            "conversation_key_definition": (
                "Exact per-token attention on every resource key token."
            ),
            "conversation_resolution": args.conversation_resolution,
            "conversation_position_axis": (
                "Within each resource, token i of n maps to relative position "
                "i/(n-1) in [0, 1] (0 when n=1); the exact-token curve is linearly "
                "resampled onto conversation_resolution slots for cross-sample averaging."
            ),
            "conversation_normalization": (
                "Per sample and resource: L1-normalize exact token attentions, resample "
                "onto the unit-interval grid (endpoints preserved), re-normalize to sum "
                "to 1, then average across samples/layers. Separately, conversation_resource_"
                "key_mean stores the absolute mean softmax attention over key tokens in "
                "each resource (mean over conversation queries/heads), averaged across "
                "samples/layers."
            ),
        },
        "attention_mass_mean": _finite_json_matrix(aggregate),
        "conversation_attention_mass_mean": _finite_json_vector(conversation_aggregate),
        "conversation_resource_key_mean": _finite_json_vector(conversation_resource_aggregate),
        "metrics": aggregate_metrics,
        "per_layer": per_layer,
        "plot_defaults": {
            "title": args.title or "Causal attention across resource schemas",
            "cmap": args.cmap or "viridis",
            "cross_outline_color": args.cross_outline_color or "#D97706",
            "conversation_outline_color": "#38BDF8",
            "vmax_percentile": 99.0 if args.vmax_percentile is None else args.vmax_percentile,
        },
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def save_artifact(payload: dict[str, Any], path: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    LOGGER.info("Wrote reproducibility artifact: %s", output)


def load_artifact(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = payload.get("schema_version")
    if schema not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported artifact schema {schema!r}; "
            f"expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}."
        )
    return payload


def _as_float_matrix(raw: Any) -> np.ndarray:
    return np.asarray(
        [[np.nan if value is None else float(value) for value in row] for row in raw],
        dtype=np.float64,
    )


def _as_float_vector(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    return np.asarray(
        [np.nan if value is None else float(value) for value in raw],
        dtype=np.float64,
    )
def _apply_plot_rcparams(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.weight": "bold",
            "text.color": "black",
            "axes.labelweight": "bold",
            "axes.labelcolor": "black",
            "axes.titleweight": "bold",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "mathtext.default": "bf",
            "legend.labelcolor": "black",
        }
    )


def _average_conversation_profile(
    conversation: np.ndarray,
    n_resources: int,
    conversation_resolution: int,
) -> np.ndarray:
    res = (
        conversation_resolution
        if conversation_resolution > 0
        else max(1, conversation.shape[0] // max(n_resources, 1))
    )
    blocks: list[np.ndarray] = []
    for resource_index in range(n_resources):
        start = resource_index * res
        end = start + res
        if end > conversation.shape[0]:
            break
        blocks.append(conversation[start:end])
    if not blocks:
        return np.full(res, np.nan, dtype=np.float64)
    stacked = np.stack(blocks, axis=0)
    with np.errstate(all="ignore"):
        return np.nanmean(stacked, axis=0)


def _draw_attention_map(
    ax: Any,
    *,
    masked: Any,
    cmap_object: Any,
    vmax: float,
    boundaries: list[int],
    labels: list[str],
    outline: str,
    Rectangle: Any,
) -> Any:
    image = ax.imshow(
        masked,
        origin="upper",
        interpolation="nearest",
        cmap=cmap_object,
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )
    for boundary in boundaries[1:-1]:
        ax.axvline(boundary - 0.5, color="white", linewidth=1.25, alpha=0.95)
        ax.axhline(boundary - 0.5, color="white", linewidth=1.25, alpha=0.95)
    for query_resource in range(len(labels)):
        for key_resource in range(query_resource):
            x0, x1 = boundaries[key_resource], boundaries[key_resource + 1]
            y0, y1 = boundaries[query_resource], boundaries[query_resource + 1]
            ax.add_patch(
                Rectangle(
                    (x0 - 0.5, y0 - 0.5),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor=outline,
                    linewidth=1.5,
                    alpha=0.9,
                    zorder=3,
                )
            )
    centers = [(boundaries[i] + boundaries[i + 1] - 1) / 2 for i in range(len(labels))]
    short_labels = [rf"$\mathbf{{R}}_{{{i + 1}}}$" for i in range(len(labels))]
    ax.set_yticks(centers, short_labels)
    ax.set_xticks(centers, short_labels)
    ax.set_ylabel(
        r"$\mathbf{Query\ resource}\;/\;\mathbf{relative\ token\ position}$",
        fontsize=13,
    )
    ax.set_xlabel(
        r"$\mathbf{Key\ resource}\;/\;\mathbf{relative\ token\ position}$",
        fontsize=13,
        labelpad=10,
    )
    ax.tick_params(length=0, labelsize=11)
    for tick_label in list(ax.get_yticklabels()) + list(ax.get_xticklabels()):
        tick_label.set_color("black")
        tick_label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#334155")
    legend = ax.legend(
        handles=[
            Rectangle(
                (0, 0),
                1,
                1,
                fill=False,
                edgecolor=outline,
                linewidth=1.5,
                alpha=0.9,
                label="Cross-resource region",
            )
        ],
        loc="upper right",
        frameon=True,
        fancybox=False,
        edgecolor="#94A3B8",
        framealpha=0.92,
        prop={"weight": "bold", "size": 9},
    )
    legend.get_frame().set_linewidth(0.5)
    for text in legend.get_texts():
        text.set_color("black")
        text.set_fontweight("bold")
    ax.set_xlim(-0.5, masked.shape[1] - 0.5)
    ax.set_ylim(masked.shape[0] - 0.5, -0.5)
    return image


def _style_colorbar(colorbar: Any) -> None:
    colorbar.set_label("Mean attention mass", fontsize=12)
    colorbar.ax.tick_params(labelsize=10)
    colorbar.ax.yaxis.label.set_color("black")
    colorbar.ax.yaxis.label.set_fontweight("bold")
    for tick_label in colorbar.ax.get_yticklabels():
        tick_label.set_color("black")
        tick_label.set_fontweight("bold")


def _draw_conversation_strip(
    conversation_ax: Any,
    *,
    average_profile: np.ndarray,
    cmap_object: Any,
    top_k: int,
    Rectangle: Any,
) -> list[tuple[float, float, int]]:
    peak = (
        float(np.nanmax(average_profile)) if np.isfinite(average_profile).any() else 0.0
    )
    display = (
        average_profile / peak if peak > 0.0 else np.full_like(average_profile, np.nan)
    )
    panel_top, panel_bottom = 0.40, -0.40
    marker_color = "#C4B5FD"
    rank_labels: list[tuple[float, float, int]] = []

    conversation_ax.set_facecolor("#EEF2F7")
    conversation_ax.imshow(
        np.ma.masked_invalid(display.reshape(1, -1)),
        origin="upper",
        interpolation="nearest",
        cmap=cmap_object,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        extent=(0.0, 1.0, panel_top, panel_bottom),
        zorder=1,
    )
    conversation_ax.add_patch(
        Rectangle(
            (0.0, panel_bottom),
            1.0,
            panel_top - panel_bottom,
            fill=False,
            edgecolor="#94A3B8",
            linewidth=0.55,
            alpha=0.95,
            zorder=2,
        )
    )
    if peak > 0.0 and np.isfinite(average_profile).any():
        if average_profile.size == 1:
            xs = np.asarray([0.5], dtype=np.float64)
        else:
            xs = np.linspace(0.0, 1.0, num=average_profile.size)
        y_hi, y_lo = panel_top - 0.06, panel_bottom + 0.06
        ys = y_hi - (y_hi - y_lo) * (average_profile / peak)
        conversation_ax.plot(
            xs,
            ys,
            color="white",
            linewidth=1.7,
            solid_capstyle="round",
            zorder=4,
        )
        finite_idx = np.flatnonzero(np.isfinite(average_profile))
        scores = average_profile[finite_idx]
        order = np.argsort(-scores)
        k = max(1, min(int(top_k or 3), 10, order.size))
        for rank, order_pos in enumerate(order[:k], start=1):
            point_index = int(finite_idx[order_pos])
            x_point = float(xs[point_index])
            y_point = float(ys[point_index])
            conversation_ax.scatter(
                [x_point],
                [y_point],
                s=46,
                color=marker_color,
                edgecolors="white",
                linewidths=0.8,
                zorder=6,
                clip_on=False,
            )
            rank_labels.append((x_point, y_point, rank))

    conversation_ax.set_yticks(
        [0],
        [r"$\mathbf{Subsequent}$" + "\n" + r"$\mathbf{conversations}$"],
    )
    conversation_ax.set_ylabel("")
    conversation_ax.set_xlim(0.0, 1.0)
    conversation_ax.set_ylim(0.5, -0.5)
    conversation_ax.set_xticks(
        [0.0, 0.5, 1.0], [r"$\mathbf{0}$", r"$\mathbf{0.5}$", r"$\mathbf{1}$"]
    )
    conversation_ax.set_xlabel(
        r"$\mathbf{Relative\ token\ position}\ \mathrm{(avg.\ over\ resources)}$",
        fontsize=11,
        labelpad=6,
    )
    conversation_ax.tick_params(axis="x", length=0, labelsize=11)
    conversation_ax.tick_params(axis="y", length=0, labelsize=9)
    for tick_label in conversation_ax.get_yticklabels():
        tick_label.set_color("black")
        tick_label.set_fontweight("bold")
        tick_label.set_linespacing(0.95)
        tick_label.set_ha("right")
        tick_label.set_rotation(0)
    for tick_label in conversation_ax.get_xticklabels():
        tick_label.set_color("black")
        tick_label.set_fontweight("bold")
    for spine in conversation_ax.spines.values():
        spine.set_visible(False)
    return rank_labels


def _annotate_conversation_peaks(
    conversation_ax: Any, rank_labels: list[tuple[float, float, int]]
) -> None:
    callout_edge = "#64748B"
    for x_point, y_point, rank in rank_labels:
        if x_point >= 0.9:
            x_nudge = {1: -3.0, 2: 0.0, 3: -17.0}.get(rank, 0.0)
            y_nudge = {1: 16.0, 2: 10.0, 3: 7.0}.get(rank, 10.0)
            va = "bottom"
        elif x_point <= 0.1:
            x_nudge = {1: 14.0, 2: 0.0, 3: -8.0}.get(rank, 0.0)
            y_nudge = {1: 10.0, 2: -12.0, 3: 10.0}.get(rank, 10.0)
            va = "top" if rank == 2 else "bottom"
        else:
            x_nudge = {1: 12.0, 2: 0.0, 3: -12.0}.get(rank, 0.0)
            y_nudge = {1: 10.0, 2: -12.0, 3: 10.0}.get(rank, 10.0)
            va = "top" if rank == 2 else "bottom"
        conversation_ax.annotate(
            f"#{rank}",
            xy=(x_point, y_point),
            xytext=(x_nudge, y_nudge),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=7.5,
            fontweight="bold",
            color="#0F172A",
            zorder=8,
            clip_on=False,
            parse_math=False,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": (1.0, 1.0, 1.0, 0.78),
                "edgecolor": callout_edge,
                "linewidth": 0.45,
            },
            arrowprops={
                "arrowstyle": "-|>",
                "color": callout_edge,
                "lw": 0.45,
                "mutation_scale": 6,
                "shrinkA": 1,
                "shrinkB": 2,
                "connectionstyle": "arc3,rad=0.0",
            },
        )


def _split_subfigure_paths(output: Path) -> tuple[Path, Path]:
    return (
        output.with_name(f"{output.stem}_map{output.suffix}"),
        output.with_name(f"{output.stem}_c{output.suffix}"),
    )


def _savefig_aligned(fig: Any, path: Path, *, width_inches: float) -> None:
    """Save with a fixed canvas width so stacked one-column subfigures align.

    Avoid ``bbox_inches='tight'``: independent crops break width matching when both
    files are later scaled to ``\\columnwidth``.
    """
    height = float(fig.get_size_inches()[1])
    fig.set_size_inches(width_inches, height, forward=True)
    fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0.0)


def plot_artifact(payload: dict[str, Any], args: argparse.Namespace) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from mpl_toolkits.axes_grid1 import make_axes_locatable
    except ImportError as error:
        raise ImportError("matplotlib is required to generate the attention figure.") from error

    _apply_plot_rcparams(plt)

    matrix = _as_float_matrix(payload["attention_mass_mean"])
    conversation = _as_float_vector(payload.get("conversation_attention_mass_mean"))
    aggregation = payload["aggregation"]
    labels = aggregation["resource_labels"]
    boundaries = [int(x) for x in aggregation["bin_boundaries"]]
    conversation_resolution = int(aggregation.get("conversation_resolution") or 0)
    defaults = payload.get("plot_defaults", {})
    cmap = args.cmap or defaults.get("cmap", "viridis")
    outline = args.cross_outline_color or defaults.get("cross_outline_color", "#D97706")
    percentile = float(args.vmax_percentile or defaults.get("vmax_percentile", 99.0))
    expected_conversation_len = (
        len(labels) * conversation_resolution
        if conversation_resolution > 0
        else matrix.shape[1]
    )
    conversation_is_profile = (
        conversation is not None and conversation.shape[0] == expected_conversation_len
    )

    # Enforce a visually explicit causal layout even for artifacts whose
    # upper-triangular cells were serialized as finite zeros.
    matrix[np.triu_indices_from(matrix, k=1)] = np.nan

    if conversation is not None and not conversation_is_profile:
        LOGGER.warning(
            "Ignoring conversation strip with shape %s; expected length %d "
            "(exact tokens on relative-position [0,1] grid). Recompute with schema v6+.",
            getattr(conversation, "shape", None),
            expected_conversation_len,
        )
        conversation = None

    positive = matrix[np.isfinite(matrix) & (matrix > 0)]
    vmax = float(np.percentile(positive, percentile)) if positive.size else 1.0
    vmax = max(vmax, np.finfo(np.float64).eps)

    masked = np.ma.masked_invalid(matrix)
    cmap_object = plt.get_cmap(cmap).copy()
    cmap_object.set_bad("black")

    fig_width = max(6.0, min(9.0, 0.78 * len(labels) + 3.2))
    output = Path(args.output_figure)
    output.parent.mkdir(parents=True, exist_ok=True)
    split = bool(getattr(args, "split_subfigures", True)) and conversation is not None

    average_profile: np.ndarray | None = None
    if conversation is not None:
        average_profile = _average_conversation_profile(
            conversation, len(labels), conversation_resolution
        )

    if split:
        map_path, c_path = _split_subfigure_paths(output)

        # --- Subfigure (a): attention map + colorbar ---
        fig_map = plt.figure(figsize=(fig_width, fig_width * 0.92))
        grid = fig_map.add_gridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.05)
        ax = fig_map.add_subplot(grid[0, 0])
        cax = fig_map.add_subplot(grid[0, 1])
        image = _draw_attention_map(
            ax,
            masked=masked,
            cmap_object=cmap_object,
            vmax=vmax,
            boundaries=boundaries,
            labels=labels,
            outline=outline,
            Rectangle=Rectangle,
        )
        colorbar = fig_map.colorbar(image, cax=cax)
        _style_colorbar(colorbar)
        # Leave room for the long y-label / colorbar label so both canvases share
        # the same horizontal margins when stacked at \\columnwidth.
        fig_map.subplots_adjust(left=0.22, right=0.90, top=0.96, bottom=0.14)
        fig_map.canvas.draw()
        main_pos = ax.get_position()
        cbar_pos = cax.get_position()
        cax.set_position([cbar_pos.x0, main_pos.y0, cbar_pos.width, main_pos.height])
        fig_map.canvas.draw()
        main_pos = ax.get_position()
        cbar_pos = cax.get_position()
        panel_left = main_pos.x0
        panel_right = cbar_pos.x0 + cbar_pos.width
        _savefig_aligned(fig_map, map_path, width_inches=fig_width)
        plt.close(fig_map)
        LOGGER.info("Wrote subfigure (map): %s", map_path)

        # --- Subfigure (b): average-C strip; same panel left/right as map+colorbar ---
        assert average_profile is not None
        fig_c = plt.figure(figsize=(fig_width, 1.85))
        conversation_ax = fig_c.add_axes(
            [panel_left, 0.42, panel_right - panel_left, 0.36]
        )
        rank_labels = _draw_conversation_strip(
            conversation_ax,
            average_profile=average_profile,
            cmap_object=cmap_object,
            top_k=int(getattr(args, "top_k", 3) or 3),
            Rectangle=Rectangle,
        )
        if rank_labels:
            _annotate_conversation_peaks(conversation_ax, rank_labels)
        _savefig_aligned(fig_c, c_path, width_inches=fig_width)
        plt.close(fig_c)
        LOGGER.info("Wrote subfigure (C): %s", c_path)
        return

    # Combined single-figure path (no conversation, or --no-split-subfigures).
    fig_height = fig_width * (1.28 if conversation is not None else 1.0)
    if conversation is None:
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
        image = _draw_attention_map(
            ax,
            masked=masked,
            cmap_object=cmap_object,
            vmax=vmax,
            boundaries=boundaries,
            labels=labels,
            outline=outline,
            Rectangle=Rectangle,
        )
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.5%", pad=0.05)
        colorbar = fig.colorbar(image, cax=cax)
        _style_colorbar(colorbar)
        fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        LOGGER.info("Wrote figure: %s", output)
        return

    fig = plt.figure(figsize=(fig_width, fig_height * 1.06))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[max(8, matrix.shape[0]), 1.65],
        width_ratios=[1.0, 0.045],
        hspace=0.32,
        wspace=0.05,
    )
    ax = fig.add_subplot(grid[0, 0])
    conversation_ax = fig.add_subplot(grid[1, :])
    cax = fig.add_subplot(grid[0, 1])
    image = _draw_attention_map(
        ax,
        masked=masked,
        cmap_object=cmap_object,
        vmax=vmax,
        boundaries=boundaries,
        labels=labels,
        outline=outline,
        Rectangle=Rectangle,
    )
    colorbar = fig.colorbar(image, cax=cax)
    _style_colorbar(colorbar)
    assert average_profile is not None
    rank_labels = _draw_conversation_strip(
        conversation_ax,
        average_profile=average_profile,
        cmap_object=cmap_object,
        top_k=int(getattr(args, "top_k", 3) or 3),
        Rectangle=Rectangle,
    )
    if rank_labels:
        _annotate_conversation_peaks(conversation_ax, rank_labels)

    def _sync_sidebar_layout(renderer=None) -> None:
        main_pos = ax.get_position()
        cbar_pos = cax.get_position()
        cax.set_position([cbar_pos.x0, main_pos.y0, cbar_pos.width, main_pos.height])
        cbar_pos = cax.get_position()
        conv_pos = conversation_ax.get_position()
        if renderer is None:
            renderer = getattr(fig.canvas, "renderer", None)
        panel_gap = 0.030
        if renderer is not None:
            main_tight = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
            c_bottom = main_tight.y0 - panel_gap - conv_pos.height
        else:
            c_bottom = main_pos.y0 - 0.145 - conv_pos.height
        c_right = cbar_pos.x0 + cbar_pos.width
        conversation_ax.set_position(
            [main_pos.x0, c_bottom, c_right - main_pos.x0, conv_pos.height]
        )

    layout_state = {"busy": False}

    def _on_draw(event) -> None:
        if layout_state["busy"]:
            return
        layout_state["busy"] = True
        try:
            _sync_sidebar_layout(getattr(event, "renderer", None))
        finally:
            layout_state["busy"] = False

    fig.canvas.mpl_connect("draw_event", _on_draw)
    fig.canvas.draw()
    _sync_sidebar_layout(getattr(fig.canvas, "renderer", None))
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    LOGGER.info("Wrote figure: %s", output)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )
    args = parse_args()
    if _is_null_path(args.input_json):
        LOGGER.info("Plot-only mode: loading %s", args.artifact_json)
        payload = load_artifact(args.artifact_json)
    else:
        payload = compute_artifact(args)
        save_artifact(payload, args.artifact_json)
    plot_artifact(payload, args)


if __name__ == "__main__":
    main()
