#!/usr/bin/env python3
"""
Attention-topk token map: ``Data.prepare_train_data`` → ``_compute_attention_topk_capsule_indices``
→ PNG. Raw JSON like ``main.train``.

``--masked``: model selects top-k using per-tool ``sum_q (qk_acc[q,k] * allow[q,k])``; ``allow``
is built from the scorer's pertool ``AttentionMask`` (same forward as scoring).

Example::

    python -m analysis.visualize_attention_topk_token_map \
      --checkpoint /home/fangyichu/compression/models/Qwen3-1.7B \
      --capsule_config_path configs/models/config_241.json \
      --train_data ../dataset/dataset_v1/test_seen/test_seen_1.json \
      --sample_index 0 --output_png ./masks/token_map_ckpt_00_masked_unseen.png \
      --masked > ./masks/visualization_token_map.log 2>&1
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

import torch
import numpy as np
import matplotlib.pyplot as plt

from src.model_utils.label_cross_attention_utils import (
    compute_tool_span_key_scores_and_topk_mask,
    infer_label_positions,
    normalize_qk_allow_tensor,
)
from configs.args import ModelArgs
from src import get_model_and_tokenizer, resize_model_vocab_for_tokenizer
from src.data import Data
from src.model_utils.visualization_utils import visualize_attention_topk_token_score_map
from src.utils import DefaultDataCollator

logger = logging.getLogger(__name__)

_DEFAULT_CHECKPOINT = (
    "/home/fangyichu/compression/compression/capsule/data/outputs/config_212/checkpoint-2729"
)


def _decode_preview(tokenizer, token_ids: torch.Tensor, start: int, end: int, *, max_chars: int = 120) -> str:
    text = tokenizer.decode(token_ids[start:end].tolist(), skip_special_tokens=False)
    text = text.replace("\n", "\\n")
    if len(text) > max_chars:
        return text[:max_chars] + "…"
    return text


def _save_cross_attention_heatmap(
    *,
    qk_acc0: torch.Tensor,
    label_pos: torch.Tensor,
    per_tool_boundaries: torch.Tensor,
    token_ids: torch.Tensor,
    tokenizer,
    allow0: torch.Tensor | None,
    save_path: str,
    title: str,
) -> None:
    """
    Visualize cross-attention from label queries → tool spans as a compact heatmap.

    We aggregate keys within each tool span, producing a matrix:
      M[q, t] = sum_{k in tool_t} qk_acc[q,k]   (optionally × allow[q,k])
    where q ranges over label positions.
    """
    sp = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(sp) or ".", exist_ok=True)

    pts = per_tool_boundaries.detach().cpu().to(dtype=torch.long)
    tool_spans: list[tuple[int, int]] = []
    tool_labels: list[str] = []
    kv_len = int(qk_acc0.shape[1])
    for t in range(int(pts.shape[0])):
        ts = int(pts[t, 0].item())
        te = int(pts[t, 1].item())
        if ts < 0 or te <= ts:
            continue
        ts = max(0, min(ts, kv_len))
        te = max(0, min(te, kv_len))
        if te <= ts:
            continue
        tool_spans.append((ts, te))
        tool_labels.append(f"T{t}")

    if not tool_spans or label_pos.numel() == 0:
        logger.warning(f"Skip cross-attention heatmap (no tool spans or empty label positions). save_path={sp}")
        return

    # Build [n_label, n_tools] aggregated matrix.
    q_idx = label_pos.to(dtype=torch.long)
    qk = qk_acc0.index_select(0, q_idx)  # [n_label, kv_len]
    if allow0 is not None and allow0.shape == qk_acc0.shape:
        qk = qk * allow0.index_select(0, q_idx)

    cols: list[torch.Tensor] = []
    for (ts, te) in tool_spans:
        cols.append(qk[:, ts:te].sum(dim=1))
    mat = torch.stack(cols, dim=1).detach().cpu().numpy().astype(np.float64)  # [n_label, n_tools]

    # Log scaling for visibility; clamp zeros.
    mat = np.maximum(mat, np.finfo(np.float64).tiny)
    disp = np.log10(mat)

    # Subsample query rows for readability if very long.
    n_label = disp.shape[0]
    stride = max(1, n_label // 512)
    disp_s = disp[::stride]

    fig = plt.figure(figsize=(max(8, 0.8 * len(tool_spans)), 10), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(disp_s, aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_title(title + f"\nlog10(sum_k attn[q,k]) | q=labels (subsample stride={stride})", fontsize=10, loc="left")
    ax.set_xlabel("Tool span (aggregated keys)", fontsize=9)
    ax.set_ylabel("Label query index (subsampled)", fontsize=9)
    ax.set_xticks(np.arange(len(tool_labels)))
    ax.set_xticklabels(tool_labels, fontsize=8)

    # Add a tiny preview of each tool JSON at the top as x-axis secondary labels (optional but helpful).
    previews: list[str] = []
    for (ts, te) in tool_spans:
        previews.append(_decode_preview(tokenizer, token_ids, ts, min(te, ts + 24), max_chars=60))
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(np.arange(len(previews)))
    ax2.set_xticklabels(previews, fontsize=7, rotation=30, ha="left")
    ax2.tick_params(axis="x", pad=2)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("log10(score)", fontsize=8)
    plt.tight_layout()
    plt.savefig(sp, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Wrote cross-attention heatmap: {sp}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--checkpoint",
        type=str,
        default=_DEFAULT_CHECKPOINT,
        help="HF checkpoint directory (model weights + config.json). Capsule flags are read from config.json.",
    )
    p.add_argument(
        "--model_name_or_path",
        type=str,
        default=None,
        help="Alias for --checkpoint (for backward compatibility). If set, overrides --checkpoint.",
    )
    p.add_argument(
        "--capsule_config_path",
        type=str,
        default=None,
        help="Optional SparseSummaryConfig JSON. If omitted, capsule behavior matches the checkpoint's config.json.",
    )
    p.add_argument(
        "--train_data",
        type=str,
        required=True,
        help="Training JSON path (ShareGPT / conversations), same as main.train --train_data.",
    )
    p.add_argument("--sample_index", type=int, default=0, help="Row index in the *processed* dataset.")
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--min_length", type=int, default=1)
    p.add_argument("--chat_template", type=str, default="qwen3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset_cache_dir", type=str, default=None)
    p.add_argument("--print_example", action="store_true", help="Log decoded samples like training.")
    p.add_argument("--output_png", type=str, default="./masks/attention_topk_token_map_standalone.png")
    p.add_argument(
        "--output_cross_attn_png",
        type=str,
        default=None,
        help="If set, additionally save a heatmap of label-queries → tool-span cross-attention scores.",
    )
    p.add_argument(
        "--log_file",
        type=str,
        default=None,
        help="If set, write all logs to this file (in addition to stdout).",
    )
    p.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="If set, load tokenizer from here (e.g. training checkpoint with added tokens).",
    )
    p.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Passed through to get_model_and_tokenizer (tokenizer + optional weights).",
    )
    p.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--attn_impl", type=str, default="sdpa")
    p.add_argument(
        "--save_tensors_pt",
        type=str,
        default=None,
        help="Optional path to save score_acc / capsule_indices / per_tool_norm for the chosen sample.",
    )
    p.add_argument(
        "--masked",
        action="store_true",
        help=(
            "Masked pertool top-k: per-key scores sum_q (qk×allow) inside each tool; allow matches "
            "AttentionMask (isolation ∩ compression for config_212-style configs)."
        ),
    )
    return p.parse_args()


def _setup_logging(*, log_file: str | None) -> None:
    fmt = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    datefmt = "%m/%d/%Y %H:%M:%S"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)

    sh = logging.StreamHandler(stream=sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    root.addHandler(sh)

    if log_file:
        lf = os.path.abspath(log_file)
        os.makedirs(os.path.dirname(lf) or ".", exist_ok=True)
        fh = logging.FileHandler(lf, mode="w", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
        root.addHandler(fh)
        logger.info(f"Logging to file: {lf}")


def _pick_device(cpu: bool) -> torch.device:
    if cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:0")


def _maybe_resize_vocab(model, tokenizer, model_args: ModelArgs) -> None:
    """Match tokenizer vocab resize using flags stored on the loaded model config."""
    if not model_args.enable_capsule:
        return
    cfg = model.config
    enable_compression = getattr(cfg, "capsule_position_enable_compression", True)
    if not enable_compression:
        return
    vocab_mode = getattr(cfg, "capsule_token_vocab_mode", "virtual")
    resize_model_vocab_for_tokenizer(model, tokenizer, vocab_mode=vocab_mode, logger=logger)


def _prepare_instruction_kwargs_from_checkpoint_model(model) -> dict:
    """Mirror main.train flags from ``model.config`` (same source as training checkpoint)."""
    cfg = model.config
    return {
        "token_config": None,
        "compress_tool_names": getattr(cfg, "capsule_designated_compress_tool_names", True),
        "compress_arg_names": getattr(cfg, "capsule_designated_compress_arg_names", True),
        "content_tool_name": bool(getattr(cfg, "capsule_designated_content_tool_name", False)),
        "existing_token_position": getattr(cfg, "capsule_existing_token_position", None),
    }


def _prepare_instruction_kwargs(model_args: ModelArgs) -> dict:
    """Derive from SparseSummaryConfig when --capsule-config-path is set."""
    cc = model_args.capsule_config
    compress_tool_names = True
    compress_arg_names = True
    content_tool_name = False
    token_config = None
    existing_token_position_str = None
    if cc is not None:
        des = getattr(cc, "designated", None)
        if des is not None:
            compress_tool_names = getattr(des, "compress_tool_names", True)
            compress_arg_names = getattr(des, "compress_arg_names", True)
            content_tool_name = bool(getattr(des, "content_tool_name", False))
        token_config = getattr(cc, "token", None)
        etp = getattr(cc, "existing_token_position", None)
        if etp is not None:
            existing_token_position_str = etp.value if hasattr(etp, "value") else str(etp)
    return {
        "token_config": token_config,
        "compress_tool_names": compress_tool_names,
        "compress_arg_names": compress_arg_names,
        "content_tool_name": content_tool_name,
        "existing_token_position": existing_token_position_str,
    }


def main() -> None:
    args = _parse_args()
    _setup_logging(log_file=args.log_file)

    out_png_abs = os.path.abspath(args.output_png)
    logger.info(f"Will write token map PNG to: {out_png_abs}")

    ckpt = args.model_name_or_path or args.checkpoint

    if args.cpu and args.dtype == "bf16":
        logger.warning("CPU run: switching dtype to fp32 (bf16 is often unsupported on CPU).")
        args.dtype = "fp32"

    device = _pick_device(args.cpu)

    if args.capsule_config_path:
        logger.info(f"Loading model from {ckpt}; capsule YAML/JSON override: {args.capsule_config_path}")
    else:
        logger.info(
            f"Loading model from {ckpt}; capsule flags from checkpoint config.json "
            f"(no separate configs/models/*.json)."
        )

    model_args = ModelArgs(
        model_name_or_path=ckpt,
        capsule_config_path=args.capsule_config_path,
        dataset_cache_dir=args.dataset_cache_dir,
        enable_capsule=True,
        dtype=args.dtype,
        attn_impl=args.attn_impl,
        cpu=args.cpu,
        max_length=args.max_length,
        chat_template=args.chat_template,
    )

    extra = {}
    if args.resume_from_checkpoint:
        extra["resume_from_checkpoint"] = args.resume_from_checkpoint

    model, tokenizer = get_model_and_tokenizer(
        model_args,
        device=device,
        evaluation_mode=True,
        **extra,
    )

    if args.tokenizer_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_path,
            trust_remote_code=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info(f"Loaded tokenizer from --tokenizer_path={args.tokenizer_path}")

    _maybe_resize_vocab(model, tokenizer, model_args)

    if args.capsule_config_path is not None:
        inst_kw = _prepare_instruction_kwargs(model_args)
    else:
        inst_kw = _prepare_instruction_kwargs_from_checkpoint_model(model)
    dataset = Data.prepare_train_data(
        args.train_data,
        tokenizer=tokenizer,
        max_length=args.max_length,
        min_length=args.min_length,
        chat_template=args.chat_template,
        seed=args.seed,
        cache_dir=args.dataset_cache_dir,
        print_example=args.print_example,
        **inst_kw,
    )
    if dataset is None or len(dataset) == 0:
        raise RuntimeError(f"No usable rows after processing train_data={args.train_data!r}")

    si = int(args.sample_index)
    if si < 0 or si >= len(dataset):
        raise IndexError(f"sample_index={si} out of range for dataset len={len(dataset)}")

    row = dataset[si]
    batch = DefaultDataCollator(tokenizer)([row])

    row_ids = batch["input_ids"].to(device)
    row_mask = batch.get("attention_mask")
    if isinstance(row_mask, torch.Tensor):
        row_mask = row_mask.to(device)
    else:
        row_mask = None

    row_tb = batch.get("tool_boundaries")
    if isinstance(row_tb, torch.Tensor):
        row_tb = row_tb.to(device)
    else:
        row_tb = None

    row_ptb = batch.get("per_tool_boundaries")
    if isinstance(row_ptb, torch.Tensor):
        row_ptb = row_ptb.to(device)
    else:
        row_ptb = None

    inner = model.model if hasattr(model, "model") else model

    inner.config.capsule_attention_topk_cache_enabled = False
    # IMPORTANT: do NOT enable capsule_attention_topk_visualize_attn_scores here.
    # That path calls `visualize_attention_scores_topk(...)`, which ends in `sys.exit(0)`
    # and would terminate this script before we write our own PNG/logs.
    #
    # We still get `qk_acc` when `--masked` is enabled (because masked-topk computes it),
    # and otherwise we fall back to the exported selector scores.
    inner.config.capsule_attention_topk_visualize_attn_scores = False

    with torch.no_grad():
        _, _ = inner._compute_attention_topk_capsule_indices(
            input_ids=row_ids,
            attention_mask=row_mask,
            tool_boundaries=row_tb,
            per_tool_boundaries=row_ptb,
            index=None,
            masked_topk_selection=bool(args.masked),
        )

    export = getattr(inner, "_last_attention_topk_export", None)
    if export is None:
        raise RuntimeError(
            "Model did not set _last_attention_topk_export (unexpected cache short-circuit?). "
            "Ensure index=None and capsule_attention_topk_cache_enabled=False."
        )

    score_acc = export["score_acc"][0]
    capsule_indices = export["capsule_indices"][0]
    per_tool_norm = export["per_tool_norm"][0]
    k = int(export["k"])

    plot_title = "Attention top-k capsule selection (decoded tokens)"
    if args.masked:
        if export.get("masked_topk_selection"):
            plot_title += " — masked top-k (qk×allow, isolation∩compression)"
        else:
            logger.warning(
                f"--masked set but model did not apply masked top-k selection "
                f"(qk_acc/mask unavailable); plot uses collector scores."
            )

    token_cpu = batch["input_ids"][0].detach().cpu()

    # --- NEW: label-queries → tool-span keys scoring for visualization ---
    # We want queries to be the *label positions* (assistant target tokens), and keys to be
    # each tool span. So we derive a per-token key score:
    #   key_score[k] = sum_{q in label_positions} qk_acc[q,k]
    # restricted to keys within each tool span (others remain ~0).
    qk_acc = export.get("qk_acc")
    qk_allow = export.get("qk_allow")
    selection_scores = score_acc.detach().cpu().to(torch.float32).clone()
    capsule_indices_viz = capsule_indices.detach().cpu().to(torch.long).clone()
    if qk_acc is None:
        logger.warning("qk_acc not exported by model; cannot build label→tool key scores. Falling back to exported score_acc.")
    else:
        qk_acc0 = qk_acc[0].detach().cpu().to(torch.float32)  # [seq, seq]
        labels = batch.get("labels")
        label_pos = infer_label_positions(
            labels if isinstance(labels, torch.Tensor) else None,
            seq_len=int(qk_acc0.shape[1]),
        )
        if int(label_pos.numel()) == int(qk_acc0.shape[0]):
            logger.warning(
                "Label positions cover full sequence (labels missing?); using full query axis for scoring."
            )
        else:
            logger.info(
                f"Using label positions as queries: {int(label_pos.numel())} tokens "
                f"(first={int(label_pos[0].item())} last={int(label_pos[-1].item())})."
            )
            logger.info(
                f"Decoded label preview: "
                f"{_decode_preview(tokenizer, token_cpu, int(label_pos[0].item()), min(int(label_pos[0].item()) + 80, int(token_cpu.numel())), max_chars=280)}"
            )

        allow0 = normalize_qk_allow_tensor(qk_allow if isinstance(qk_allow, torch.Tensor) else None)
        per_tool_cpu = per_tool_norm.detach().cpu()
        key_scores, capsule_indices_viz = compute_tool_span_key_scores_and_topk_mask(
            qk_acc0,
            label_pos,
            per_tool_cpu,
            allow0,
            k,
        )
        selection_scores = key_scores
        if args.output_cross_attn_png:
            _save_cross_attention_heatmap(
                qk_acc0=qk_acc0,
                label_pos=label_pos,
                per_tool_boundaries=per_tool_norm,
                token_ids=token_cpu,
                tokenizer=tokenizer,
                allow0=allow0,
                save_path=args.output_cross_attn_png,
                title="Cross-attention: label queries → tool spans",
            )

    out_path = os.path.abspath(args.output_png)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    visualize_attention_topk_token_score_map(
        selection_scores=selection_scores,
        capsule_indices=capsule_indices_viz,
        token_ids=token_cpu,
        tokenizer=tokenizer,
        per_tool_boundaries=per_tool_norm,
        save_path=out_path,
        top_k=k,
        title=plot_title,
    )
    logger.info(f"Wrote {out_path}")

    if args.save_tensors_pt:
        payload = {
            "score_acc": score_acc,
            "capsule_indices": capsule_indices,
            "per_tool_norm": per_tool_norm,
            "k": k,
            "sample_index": si,
            "masked": bool(args.masked),
            "masked_topk_selection": bool(export.get("masked_topk_selection")),
        }
        if export.get("qk_acc") is not None:
            payload["qk_acc"] = export["qk_acc"]
        if export.get("qk_allow") is not None:
            payload["qk_allow"] = export["qk_allow"]
        torch.save(payload, args.save_tensors_pt)
        logger.info(f"Saved tensors to {os.path.abspath(args.save_tensors_pt)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
