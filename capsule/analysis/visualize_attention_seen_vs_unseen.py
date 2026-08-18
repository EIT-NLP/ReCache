#!/usr/bin/env python3
"""
Compare **standard** transformer self-attention (last layer, heads averaged) between a
base Qwen3 checkpoint and a finetuned checkpoint on small slices of seen vs unseen eval JSON.

Tokenization matches training via ``Data.prepare_train_data`` (same compress flags as config_211).

**Scope:** Uses HuggingFace ``AutoModelForCausalLM`` with ``attn_implementation='eager'`` and
``output_attentions=True``. This reflects backbone attention weights with the usual causal mask;
it does **not** inject capsule-specific attention biasing from the custom ``capsule`` modeling path.

Run from repo ``capsule`` directory with conda env (e.g. ``conda activate beacon``):

  cd capsule
  python scripts/visualize_attention_seen_vs_unseen.py \\
    --base-model /path/to/Qwen3-1.7B \\
    --finetuned-checkpoint /path/to/checkpoint-2729 \\
    --seen-json ../dataset/dataset_v1/test_seen/test_1000.json \\
    --unseen-json ../dataset/dataset_v1/test_unseen/unseen_1000.json \\
    --num-samples 3

Optional packages: if ``ImportError``, install ``matplotlib`` in that conda env.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from typing import Any

import numpy as np
import torch

_LOGGER = logging.getLogger(__name__)

_CAPSULE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _CAPSULE_ROOT not in sys.path:
    sys.path.insert(0, _CAPSULE_ROOT)

from src.data import Data  # noqa: E402
from src.utils import DefaultDataCollator  # noqa: E402


def _parse_tools_names(row: dict[str, Any]) -> list[str]:
    raw = row.get("tools")
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
    else:
        parsed = raw
    names: list[str] = []
    for item in parsed:
        fn = item.get("function") or {}
        n = fn.get("name")
        if isinstance(n, str) and n:
            names.append(n)
    return names


def _char_spans_for_needles(text: str, needles: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for needle in needles:
        if not needle:
            continue
        start = 0
        while True:
            i = text.find(needle, start)
            if i < 0:
                break
            spans.append((i, i + len(needle)))
            start = i + len(needle)
    return spans


def _spans_to_token_mask(
    full_text: str,
    tokenizer,
    spans: list[tuple[int, int]],
    seq_len: int,
) -> np.ndarray:
    """Map character spans to token indices [0, seq_len)."""
    mask = np.zeros(seq_len, dtype=bool)
    if not spans:
        return mask
    enc = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if len(ids) != seq_len:
        _LOGGER.warning(
            "Re-tokenized length %d != input_ids length %d; using prefix-length fallback for tool spans.",
            len(ids),
            seq_len,
        )
        return _fallback_tool_mask(tokenizer, full_text, spans, seq_len)

    for ti, (cs, ce) in enumerate(offsets):
        if ti >= seq_len:
            break
        for a, b in spans:
            if ce > a and cs < b:
                mask[ti] = True
                break
    return mask


def _fallback_tool_mask(tokenizer, full_text: str, spans: list[tuple[int, int]], seq_len: int) -> np.ndarray:
    mask = np.zeros(seq_len, dtype=bool)
    # Encode prefixes of full_text at span boundaries to token indices (cheap approximate).
    for a, b in spans:
        if a < 0 or b > len(full_text):
            continue
        try:
            t0 = len(tokenizer(full_text[:a], add_special_tokens=False).input_ids)
            t1 = len(tokenizer(full_text[:b], add_special_tokens=False).input_ids)
        except Exception:
            continue
        t0 = max(0, min(t0, seq_len))
        t1 = max(0, min(t1, seq_len))
        if t1 > t0:
            mask[t0:t1] = True
    return mask


def _prepare_slice_dataset(
    rows: list[dict[str, Any]],
    tokenizer,
    *,
    max_length: int,
    chat_template: str,
    seed: int,
    compress_tool_names: bool,
    compress_arg_names: bool,
    existing_token_position: str | None,
) -> Any:
    fd, path = tempfile.mkstemp(suffix=".json", prefix="attn_slice_")
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f)
        ds = Data.prepare_train_data(
            path,
            tokenizer=tokenizer,
            max_length=max_length,
            min_length=1,
            chat_template=chat_template,
            seed=seed,
            print_example=False,
            compress_tool_names=compress_tool_names,
            compress_arg_names=compress_arg_names,
            existing_token_position=existing_token_position,
        )
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return ds


def _load_causal_lm(path: str, device: torch.device, dtype: torch.dtype) -> torch.nn.Module:
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
    }
    if device.type == "cuda":
        kwargs["device_map"] = {"": device}
        kwargs["dtype"] = dtype
    else:
        kwargs["device_map"] = None
        kwargs["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if device.type == "cpu":
        model = model.to(device)
    model.eval()
    return model


def _forward_attentions(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            use_cache=False,
        )
    return out.attentions


def _plot_pair(
    base_map: np.ndarray,
    tuned_map: np.ndarray,
    tool_mask: np.ndarray,
    title: str,
    out_path: str,
    vmax: float | None = None,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for plots. In your conda env (e.g. beacon), run: "
            "conda install matplotlib  OR  pip install matplotlib"
        ) from e

    vm = vmax if vmax is not None else max(base_map.max(), tuned_map.max(), 1e-8)

    fig, axes = plt.subplots(2, 1, figsize=(10, 10), constrained_layout=True)
    for ax, arr, name in zip(
        axes,
        [base_map, tuned_map],
        ["base_model", "finetuned"],
        strict=True,
    ):
        im = ax.imshow(arr, aspect="auto", vmin=0.0, vmax=vm, cmap="viridis")
        ax.set_title(f"{name} (mean heads, last layer)")
        ax.set_xlabel("key position")
        ax.set_ylabel("query position")
        # shade columns that overlap tool-name tokens (project onto keys)
        if tool_mask.any():
            sel = np.where(tool_mask)[0]
            for k in sel:
                if k < arr.shape[1]:
                    ax.axvline(k, color="red", alpha=0.12, linewidth=0.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=11)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", type=str, default="/home/fangyichu/compression/models/Qwen3-1.7B")
    parser.add_argument(
        "--finetuned-checkpoint",
        type=str,
        default="/home/fangyichu/compression/compression/capsule/data/outputs/config_211/checkpoint-2729",
    )
    parser.add_argument(
        "--seen-json",
        type=str,
        default="/home/fangyichu/compression/compression/dataset/dataset_v1/test_seen/test_1000.json",
    )
    parser.add_argument(
        "--unseen-json",
        type=str,
        default="/home/fangyichu/compression/compression/dataset/dataset_v1/test_unseen/unseen_1000.json",
    )
    parser.add_argument("--num-samples", type=int, default=4, help="Per split (seen / unseen).")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--viz-tokens", type=int, default=320, help="Crop heatmaps to first N tokens.")
    parser.add_argument("--layer", type=int, default=-1, help="Layer index for heatmap (default: last).")
    parser.add_argument("--chat-template", type=str, default="qwen3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="./attention_seen_unseen_viz")
    parser.add_argument("--cpu", action="store_true", help="Force CPU (recommended if CUDA unavailable).")
    args = parser.parse_args()

    device = torch.device("cpu")
    dtype = torch.float32
    if not args.cpu and torch.cuda.is_available():
        device = torch.device("cuda:0")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    from transformers import AutoTokenizer

    tok_path = args.finetuned_checkpoint
    tok_kw: dict[str, Any] = {"trust_remote_code": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_path, fix_mistral_regex=True, **tok_kw)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(tok_path, **tok_kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    compress_tool_names = False
    compress_arg_names = True
    existing_token_position = "last_token"

    results: dict[str, Any] = {"meta": vars(args), "rows": []}

    base_model = _load_causal_lm(args.base_model, device, dtype)
    tuned_model = _load_causal_lm(args.finetuned_checkpoint, device, dtype)

    def run_split(split_name: str, json_path: str) -> None:
        with open(json_path, encoding="utf-8") as f:
            all_rows = json.load(f)
        rows = all_rows[: args.num_samples]
        ds = _prepare_slice_dataset(
            rows,
            tokenizer,
            max_length=args.max_length,
            chat_template=args.chat_template,
            seed=args.seed,
            compress_tool_names=compress_tool_names,
            compress_arg_names=compress_arg_names,
            existing_token_position=existing_token_position,
        )
        if ds is None or len(ds) == 0:
            _LOGGER.error("No examples after processing %s", json_path)
            return

        out_dir = os.path.abspath(args.output_dir)
        fig_dir = os.path.join(out_dir, "figures", split_name)
        os.makedirs(fig_dir, exist_ok=True)

        for i in range(len(ds)):
            row_ds = ds[i]
            raw_row = rows[i]
            batch = DefaultDataCollator(tokenizer)([row_ds])
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch.get("attention_mask")
            if isinstance(attn_mask, torch.Tensor):
                attn_mask = attn_mask.to(device)
            else:
                attn_mask = torch.ones_like(input_ids)

            seq_len = int(input_ids.shape[1])
            full_text = tokenizer.decode(batch["input_ids"][0].tolist(), skip_special_tokens=False)
            needles = _parse_tools_names(raw_row)
            spans = _char_spans_for_needles(full_text, needles)
            tool_mask = _spans_to_token_mask(full_text, tokenizer, spans, seq_len)

            att_b = _forward_attentions(base_model, input_ids, attn_mask)
            att_t = _forward_attentions(tuned_model, input_ids, attn_mask)
            layer_idx = args.layer if args.layer >= 0 else len(att_b) + args.layer
            Lb = att_b[layer_idx].float().mean(dim=1)[0].cpu().numpy()
            Lt = att_t[layer_idx].float().mean(dim=1)[0].cpu().numpy()

            nvis = min(args.viz_tokens, Lb.shape[0])
            Lb_crop = Lb[:nvis, :nvis]
            Lt_crop = Lt[:nvis, :nvis]
            tool_crop = tool_mask[:nvis]

            q = seq_len - 1
            row_b = Lb[q].astype(np.float64)
            row_t = Lt[q].astype(np.float64)
            nz = int(tool_mask.sum())

            def mass(row: np.ndarray, m: np.ndarray) -> float:
                s = row.sum() + 1e-12
                return float(row[m].sum() / s) if m.any() else float("nan")

            entry = {
                "split": split_name,
                "sample_index": i,
                "tool_names": needles,
                "seq_len": seq_len,
                "viz_tokens": nvis,
                "layer": layer_idx,
                "salient_mass_last_query_base": mass(row_b, tool_mask),
                "salient_mass_last_query_finetuned": mass(row_t, tool_mask),
                "uniform_baseline": float(nz / max(seq_len, 1)),
            }
            results["rows"].append(entry)
            _LOGGER.info("%s", entry)

            title = (
                f"{split_name} sample {i} | tools={needles} | "
                f"salient mass base={entry['salient_mass_last_query_base']:.4f} "
                f"ft={entry['salient_mass_last_query_finetuned']:.4f}"
            )
            png = os.path.join(fig_dir, f"sample_{i:02d}.png")
            vmax = max(Lb_crop.max(), Lt_crop.max(), 1e-8)
            _plot_pair(Lb_crop, Lt_crop, tool_crop, title, png, vmax=vmax)

    run_split("seen", os.path.abspath(os.path.expanduser(args.seen_json)))
    run_split("unseen", os.path.abspath(os.path.expanduser(args.unseen_json)))

    def _mean(vals: list[float]) -> float | None:
        v = [x for x in vals if x == x]  # drop nan
        return float(sum(v) / len(v)) if v else None

    seen_rows = [r for r in results["rows"] if r["split"] == "seen"]
    unseen_rows = [r for r in results["rows"] if r["split"] == "unseen"]
    results["aggregate"] = {
        "seen": {
            "n": len(seen_rows),
            "mean_salient_mass_base": _mean([r["salient_mass_last_query_base"] for r in seen_rows]),
            "mean_salient_mass_finetuned": _mean([r["salient_mass_last_query_finetuned"] for r in seen_rows]),
        },
        "unseen": {
            "n": len(unseen_rows),
            "mean_salient_mass_base": _mean([r["salient_mass_last_query_base"] for r in unseen_rows]),
            "mean_salient_mass_finetuned": _mean([r["salient_mass_last_query_finetuned"] for r in unseen_rows]),
        },
    }

    summary_path = os.path.join(os.path.abspath(args.output_dir), "attention_seen_unseen_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    _LOGGER.info("Wrote summary to %s", summary_path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
