#!/usr/bin/env python3
"""
Run one dataset row through attention-topk export, then write
``per_tool_and_global_label_attention_layout``.

Needs ``qk_acc`` on the export (use ``--masked`` if your run does not expose it).

Single row (default): one object with ``layout`` at the top level.

Multiple rows: ``--all_samples`` writes ``samples[]`` to ``--output_json``; cross-sample
``pooled_topk_rel_01`` (frequency over every tool's ``topk_rel_01``) is written to
``--pooled_topk_rel_01_json`` (default: ``<output_stem>_pooled_topk_rel_01.json``), together
with the same run metadata fields as the batch file header (``scoring`` through ``n_skip``).
Each pooled row includes ``pool_stage`` (``1`` = exact-bin stage, ``2`` = coarse-bin stage).

Progress: default ``<output_stem>_batch_checkpoint.json`` is updated every ``--checkpoint_every``
samples; re-run the same command to resume after an interruption (unless ``--no_resume``).
With ``--keep_checkpoint_snapshots``, each step is also written to a separate file
``<output_stem>_batch_checkpoint_<next_index>.json`` (e.g. ``..._000100.json``).

Example::

  python -m analysis.extract_label_top_attn_pos_to_json \
    --checkpoint /code/models/Qwen3-4B \
    --capsule_config_path configs/models/config_241.json \
    --train_data ../dataset/dataset_v1/train/train_23885.json \
    --all_samples \
    --output_json ./masks/label_full_batch.json \
    --masked \
    --top_k 20 \
    --checkpoint_every 100 \
    --dataset_cache_dir ../.hf_datasets_cache > ./masks/label_full_batch.log 2>&1

python -m analysis.extract_label_top_attn_pos_to_json \
    --checkpoint /home/fangyichu/compression/models/Qwen3-1.7B \
    --capsule_config_path configs/models/config_241.json \
    --train_data ../dataset/dataset_v1/train/selection_1000.json \
    --all_samples \
    --output_json ./masks/label_args_batch.json \
    --masked \
    --top_k 20 \
    --pool_rel_count_gt 300 \
    --checkpoint_every 100 \
    --keep_checkpoint_snapshots \
    --dataset_cache_dir ../.hf_datasets_cache  > ./masks/label_args_batch.log 2>&1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from typing import Any

import torch

from src.model_utils.label_cross_attention_utils import (
    infer_label_positions,
    normalize_qk_allow_tensor,
    per_argument_and_global_label_attention_layout,
    per_tool_and_global_label_attention_layout,
    pooled_topk_rel_01_frequency,
)
from configs.args import ModelArgs
from src import get_model_and_tokenizer, resize_model_vocab_for_tokenizer
from src.data import Data
from src.utils import DefaultDataCollator

try:
    from utils.data_conversion.sharegpt import resolve_argument_entry_token_spans
except ImportError:
    _repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from utils.data_conversion.sharegpt import resolve_argument_entry_token_spans

logger = logging.getLogger(__name__)
_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_BATCH_CKPT_VERSION = 1


def _default_batch_checkpoint_path(main_out: str) -> str:
    root, ext = os.path.splitext(main_out)
    return root + "_batch_checkpoint" + (ext if ext else ".json")


def _checkpoint_snapshot_path(resume_path: str, next_index: int) -> str:
    root, ext = os.path.splitext(resume_path)
    return f"{root}_{int(next_index):06d}{ext if ext else '.json'}"


def _batch_run_signature(
    *,
    train_data: str,
    n_run: int,
    tk: int,
    masked: bool,
    argument_only: bool,
    capsule_config_path: str | None,
    run_checkpoint: str,
    cg: int,
    ed: int,
    cd: int,
    include_span_mass_arrays: bool,
) -> dict[str, Any]:
    return {
        "train_data": os.path.abspath(train_data),
        "num_target_rows": int(n_run),
        "json_top_k": int(tk),
        "masked": bool(masked),
        "argument_only": bool(argument_only),
        "capsule_config_path": capsule_config_path,
        "run_checkpoint": run_checkpoint,
        "pool_rel_count_gt": int(cg),
        "pool_rel_exact_decimals": int(ed),
        "pool_rel_coarse_decimals": int(cd),
        "include_span_mass_arrays": bool(include_span_mass_arrays),
    }


def _checkpoint_matches_run(ck: dict[str, Any], sig: dict[str, Any]) -> bool:
    if int(ck.get("checkpoint_version", 0)) != _BATCH_CKPT_VERSION:
        return False
    for k, v in sig.items():
        if ck.get(k) != v:
            return False
    return True


def _write_batch_checkpoint_file(path: str, payload: dict[str, Any]) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def _save_batch_checkpoint(
    path: str,
    *,
    next_index: int,
    samples: list[Any],
    mega: list[float],
    n_ok: int,
    n_skip: int,
    sig: dict[str, Any],
    keep_snapshots: bool = False,
) -> None:
    payload: dict[str, Any] = {
        "checkpoint_version": _BATCH_CKPT_VERSION,
        **sig,
        "next_index": int(next_index),
        "samples": samples,
        "mega": mega,
        "n_ok": int(n_ok),
        "n_skip": int(n_skip),
    }
    _write_batch_checkpoint_file(path, payload)
    if keep_snapshots:
        snap_path = _checkpoint_snapshot_path(path, next_index)
        _write_batch_checkpoint_file(snap_path, payload)
        logger.info("Wrote checkpoint snapshot: %s", snap_path)


def _try_load_batch_checkpoint(
    path: str, sig: dict[str, Any]
) -> tuple[int, list[dict[str, Any]], list[float], int, int] | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            ck = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Could not read batch checkpoint %s: %s; starting fresh.", path, e)
        return None
    if not isinstance(ck, dict) or not _checkpoint_matches_run(ck, sig):
        logger.warning("Batch checkpoint %s does not match this run; starting fresh.", path)
        return None
    ni = int(ck["next_index"])
    samples = ck.get("samples") or []
    mega = ck.get("mega") or []
    n_ok = int(ck.get("n_ok", 0))
    n_skip = int(ck.get("n_skip", 0))
    n_run = int(sig["num_target_rows"])
    if ni < 0 or ni > n_run or not isinstance(samples, list) or not isinstance(mega, list):
        logger.warning("Batch checkpoint contents invalid; starting fresh.")
        return None
    if len(samples) != n_ok:
        logger.warning("Batch checkpoint samples length != n_ok; starting fresh.")
        return None
    logger.info(
        "Resuming batch from checkpoint: next_index=%s n_ok=%s n_skip=%s path=%s",
        ni,
        n_ok,
        n_skip,
        path,
    )
    return ni, samples, mega, n_ok, n_skip


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--model_name_or_path", type=str, default=None, help="Alias for --checkpoint.")
    p.add_argument("--capsule_config_path", type=str, default=None)
    p.add_argument("--train_data", type=str, required=True)
    p.add_argument("--sample_index", type=int, default=0, help="Ignored when --all_samples is set.")
    p.add_argument(
        "--all_samples",
        action="store_true",
        help="Process dataset rows 0..N-1 (after --max_samples cap); write samples[] list.",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="With --all_samples, stop after this many rows (default: full dataset).",
    )
    p.add_argument(
        "--progress_every",
        type=int,
        default=20,
        help="With --all_samples, log every N finished iterations (plus first). Use 1 for every row.",
    )
    p.add_argument("--output_json", type=str, required=True)
    p.add_argument(
        "--pooled_topk_rel_01_json",
        type=str,
        default=None,
        help="With --all_samples only: path for pooled_topk_rel_01 + run header fields. "
        "Default: same directory as --output_json, name <stem>_pooled_topk_rel_01.json.",
    )
    p.add_argument(
        "--batch_checkpoint_json",
        type=str,
        default=None,
        help="With --all_samples only: resume/save progress here (default: <output_stem>_batch_checkpoint.json).",
    )
    p.add_argument(
        "--checkpoint_every",
        type=int,
        default=1000,
        help="With --all_samples, write batch checkpoint every N finished sample indices (>=1).",
    )
    p.add_argument(
        "--keep_checkpoint_snapshots",
        action="store_true",
        help="With --all_samples, also write each checkpoint step to "
        "<batch_checkpoint_stem>_<next_index>.json (resume still uses the main checkpoint file).",
    )
    p.add_argument(
        "--no_resume",
        action="store_true",
        help="With --all_samples, ignore/delete existing batch checkpoint and start from sample 0.",
    )
    p.add_argument("--top_k", type=int, default=16, help="Top-k per tool, global mass pool, and pooled rel frequency.")
    p.add_argument(
        "--argument_only",
        action="store_true",
        help="Score each full tool argument entry (OpenAI: \"key\": value; Toolbench: whole "
        "parameter object) with local position 0 at the entry's first token.",
    )
    p.add_argument(
        "--pool_rel_count_gt",
        type=int,
        default=10000,
        help="Stage-1: only exact bins with count strictly greater than this enter the frequency ranking "
        "(default 1 → singleton bins excluded). Use 0 to allow all counts.",
    )
    p.add_argument(
        "--pool_rel_exact_decimals",
        type=int,
        default=8,
        help="Stage-1: round topk_rel_01 to this many decimals for exact bins.",
    )
    p.add_argument(
        "--pool_rel_coarse_decimals",
        type=int,
        default=2,
        help="Stage-2 binning on values not in any stage-1 selected exact bin.",
    )
    p.add_argument("--include_span_mass_arrays", action="store_true", help="Keep all_abs/all_rel_01/all_mass per tool.")
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--min_length", type=int, default=1)
    p.add_argument("--chat_template", type=str, default="qwen3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset_cache_dir", type=str, default=None)
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--attn_impl", type=str, default="sdpa")
    p.add_argument("--masked", action="store_true")
    p.add_argument("--log_file", type=str, default=None)
    return p.parse_args()


def _setup_logging(log_file: str | None) -> None:
    fmt = "%(asctime)s - %(levelname)s - %(message)s"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(logging.StreamHandler(stream=sys.stderr))
    root.handlers[0].setFormatter(logging.Formatter(fmt))
    if log_file:
        ap = os.path.abspath(log_file)
        os.makedirs(os.path.dirname(ap) or ".", exist_ok=True)
        fh = logging.FileHandler(ap, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter(fmt))
        root.addHandler(fh)


def _device(cpu: bool) -> torch.device:
    if cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:0")


def _inst_kw(model: Any) -> dict[str, Any]:
    cfg = model.config
    return {
        "token_config": None,
        "compress_tool_names": getattr(cfg, "capsule_designated_compress_tool_names", True),
        "compress_arg_names": getattr(cfg, "capsule_designated_compress_arg_names", True),
        "content_tool_name": bool(getattr(cfg, "capsule_designated_content_tool_name", False)),
        "existing_token_position": getattr(cfg, "capsule_existing_token_position", None),
    }


def _maybe_resize_vocab(model: Any, tokenizer: Any, model_args: ModelArgs) -> None:
    if not model_args.enable_capsule:
        return
    cfg = model.config
    if not getattr(cfg, "capsule_position_enable_compression", True):
        return
    vocab_mode = getattr(cfg, "capsule_token_vocab_mode", "virtual")
    resize_model_vocab_for_tokenizer(model, tokenizer, vocab_mode=vocab_mode, logger=logger)


def _decode_span(tokenizer: Any, token_ids: torch.Tensor, start: int, end: int, *, max_chars: int = 280) -> str:
    s = tokenizer.decode(token_ids[start:end].tolist(), skip_special_tokens=False)
    s = s.replace("\n", "\\n")
    return s if len(s) <= max_chars else s[:max_chars] + "…"


def _guess_tool_name(span_text: str) -> str | None:
    m = _TOOL_NAME_RE.search(span_text)
    return m.group(1) if m else None


def run_one(
    *,
    dataset: Any,
    sample_index: int,
    inner: Any,
    tokenizer: Any,
    device: torch.device,
    masked: bool,
    top_k: int,
    argument_only: bool,
    include_span_mass_arrays: bool,
    pool_rel_exact_decimals: int,
    pool_rel_coarse_decimals: int,
    pool_rel_count_gt: int,
) -> dict[str, Any]:
    row = dataset[int(sample_index)]
    batch = DefaultDataCollator(tokenizer)([row])
    row_ids = batch["input_ids"].to(device)
    row_mask = batch.get("attention_mask")
    row_mask = row_mask.to(device) if isinstance(row_mask, torch.Tensor) else None
    row_tb = batch.get("tool_boundaries")
    row_tb = row_tb.to(device) if isinstance(row_tb, torch.Tensor) else None
    row_ptb = batch.get("per_tool_boundaries")
    row_ptb = row_ptb.to(device) if isinstance(row_ptb, torch.Tensor) else None

    inner.config.capsule_attention_topk_cache_enabled = False
    inner.config.capsule_attention_topk_visualize_attn_scores = False

    with torch.no_grad():
        _, _ = inner._compute_attention_topk_capsule_indices(
            input_ids=row_ids,
            attention_mask=row_mask,
            tool_boundaries=row_tb,
            per_tool_boundaries=row_ptb,
            index=None,
            masked_topk_selection=bool(masked),
        )

    export = getattr(inner, "_last_attention_topk_export", None)
    if export is None:
        raise RuntimeError("Model did not set _last_attention_topk_export.")
    qk_acc = export.get("qk_acc")
    if qk_acc is None:
        raise RuntimeError("qk_acc missing from export; try --masked or enable qk_acc in config.")

    per_tool = export["per_tool_norm"][0].detach().cpu().to(torch.long)
    k_model = int(export["k"])
    token_ids = batch["input_ids"][0].detach().cpu().to(torch.long)
    seq_len = int(token_ids.numel())
    qk_acc0 = qk_acc[0].detach().cpu().to(torch.float32)
    allow0 = normalize_qk_allow_tensor(export.get("qk_allow"))
    labels = batch.get("labels")
    label_pos = infer_label_positions(labels if isinstance(labels, torch.Tensor) else None, seq_len=seq_len)

    layout_fn = (
        per_argument_and_global_label_attention_layout
        if argument_only
        else per_tool_and_global_label_attention_layout
    )
    layout_kw: dict[str, Any] = dict(
        qk_acc0=qk_acc0,
        label_pos=label_pos,
        allow0=allow0,
        topk=int(top_k),
        pool_rel_count_gt=int(pool_rel_count_gt),
        pool_rel_exact_decimals=int(pool_rel_exact_decimals),
        pool_rel_coarse_decimals=int(pool_rel_coarse_decimals),
    )
    if argument_only:
        if isinstance(row_ptb, torch.Tensor) and row_ptb.dim() >= 2:
            ptb_raw = row_ptb[0].detach().cpu().tolist()
        else:
            ptb_raw = row.get("per_tool_boundaries") or []
        resolved = resolve_argument_entry_token_spans(tokenizer, token_ids, ptb_raw)
        unmask = [[e["span"] for e in tool_entries] for tool_entries in resolved]
        arg_names = {
            (t, s): e["arg_name"]
            for t, tool_entries in enumerate(resolved)
            for s, e in enumerate(tool_entries)
        }
        span_chars = {
            (t, s): e.get("span_char")
            for t, tool_entries in enumerate(resolved)
            for s, e in enumerate(tool_entries)
        }
        layout = layout_fn(**layout_kw, per_tool_unmask_spans=unmask)
        entry_key = "arguments"
    else:
        layout = layout_fn(**layout_kw, per_tool_norm=per_tool)
        entry_key = "tools"

    entries = []
    preview_chars = 480 if argument_only else 280
    for te in layout[entry_key]:
        t_start, t_end = int(te["span"][0]), int(te["span"][1])
        preview = _decode_span(tokenizer, token_ids, t_start, t_end, max_chars=preview_chars)
        entry = {
            **te,
            "span_preview": preview,
        }
        if entry_key == "arguments":
            key = (int(te["tool_index"]), int(te["arg_index"]))
            name = arg_names.get(key)
            if name:
                entry["arg_name"] = name
            char_prev = span_chars.get(key)
            if char_prev:
                s = char_prev.replace("\n", "\\n")
                entry["span_preview"] = s if len(s) <= preview_chars else s[:preview_chars] + "…"
        if entry_key == "tools":
            entry["tool_name_guess"] = _guess_tool_name(preview)
        if not include_span_mass_arrays:
            entry.pop("all_abs", None)
            entry.pop("all_rel_01", None)
            entry.pop("all_mass", None)
        entries.append(entry)

    layout = {**layout, entry_key: entries}

    return {
        "sample_index": int(sample_index),
        "argument_only": bool(argument_only),
        "masked_topk_selection": bool(export.get("masked_topk_selection")),
        "seq_len": seq_len,
        "model_top_k": k_model,
        "json_top_k": int(top_k),
        "label_query_count": int(label_pos.numel()),
        "layout": layout,
    }


def main() -> None:
    args = _parse_args()
    _setup_logging(args.log_file)

    if args.cpu and args.dtype == "bf16":
        logger.warning("CPU: using fp32 instead of bf16.")
        args.dtype = "fp32"

    ckpt = args.model_name_or_path or args.checkpoint
    device = _device(args.cpu)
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
    extra: dict[str, Any] = {}
    if args.resume_from_checkpoint:
        extra["resume_from_checkpoint"] = args.resume_from_checkpoint

    model, tokenizer = get_model_and_tokenizer(model_args, device=device, evaluation_mode=True, **extra)
    if args.tokenizer_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

    _maybe_resize_vocab(model, tokenizer, model_args)
    dataset = Data.prepare_train_data(
        args.train_data,
        tokenizer=tokenizer,
        max_length=args.max_length,
        min_length=args.min_length,
        chat_template=args.chat_template,
        seed=args.seed,
        cache_dir=args.dataset_cache_dir,
        print_example=False,
        **_inst_kw(model),
    )
    if dataset is None or len(dataset) == 0:
        raise RuntimeError(f"No rows in train_data={args.train_data!r}")

    inner = model.model if hasattr(model, "model") else model
    n_ds = len(dataset)
    ed = int(args.pool_rel_exact_decimals)
    cd = int(args.pool_rel_coarse_decimals)
    cg = int(args.pool_rel_count_gt)
    tk = int(args.top_k)
    main_out = os.path.abspath(args.output_json)
    batch_ckpt_path: str | None = None

    if args.all_samples:
        n_run = n_ds if args.max_samples is None else min(int(args.max_samples), n_ds)
        pe = max(1, int(args.progress_every))
        ce = int(args.checkpoint_every)
        if ce < 1:
            raise ValueError("--checkpoint_every must be >= 1")

        batch_ckpt_path = os.path.abspath(
            args.batch_checkpoint_json or _default_batch_checkpoint_path(main_out)
        )
        sig = _batch_run_signature(
            train_data=args.train_data,
            n_run=n_run,
            tk=tk,
            masked=bool(args.masked),
            argument_only=bool(args.argument_only),
            capsule_config_path=args.capsule_config_path,
            run_checkpoint=ckpt,
            cg=cg,
            ed=ed,
            cd=cd,
            include_span_mass_arrays=bool(args.include_span_mass_arrays),
        )
        if args.no_resume and os.path.isfile(batch_ckpt_path):
            os.remove(batch_ckpt_path)
            logger.info("Removed batch checkpoint (--no_resume): %s", batch_ckpt_path)

        start = 0
        samples: list[dict[str, Any]] = []
        mega: list[float] = []
        n_ok = 0
        n_skip = 0
        if not args.no_resume:
            loaded = _try_load_batch_checkpoint(batch_ckpt_path, sig)
            if loaded is not None:
                start, samples, mega, n_ok, n_skip = loaded

        if start >= n_run:
            logger.info(
                "Batch checkpoint at end (next_index=%s == n_run=%s); rebuilding pooled summary only.",
                start,
                n_run,
            )
        else:
            logger.info(
                "--all_samples: sample_index %s..%s of n_run=%s (dataset len=%s, checkpoint=%s)",
                start,
                n_run - 1,
                n_run,
                n_ds,
                batch_ckpt_path,
            )
        for si in range(start, n_run):
            if si == start or si == n_run - 1 or (si + 1) % pe == 0:
                logger.info(f"Progress: {si + 1}/{n_run} (ok={n_ok}, skip={n_skip})")
            try:
                one = run_one(
                    dataset=dataset,
                    sample_index=si,
                    inner=inner,
                    tokenizer=tokenizer,
                    device=device,
                    masked=bool(args.masked),
                    top_k=tk,
                    argument_only=bool(args.argument_only),
                    include_span_mass_arrays=bool(args.include_span_mass_arrays),
                    pool_rel_exact_decimals=ed,
                    pool_rel_coarse_decimals=cd,
                    pool_rel_count_gt=cg,
                )
                pool_key = "arguments" if args.argument_only else "tools"
                for te in one["layout"][pool_key]:
                    mega.extend(float(x) for x in te["topk_rel_01"])
                samples.append(one)
                n_ok += 1
            except Exception as e:
                n_skip += 1
                logger.warning(f"sample_index={si} skipped: {e!r} (skip={n_skip})")
            if (si + 1) % ce == 0:
                _save_batch_checkpoint(
                    batch_ckpt_path,
                    next_index=si + 1,
                    samples=samples,
                    mega=mega,
                    n_ok=n_ok,
                    n_skip=n_skip,
                    sig=sig,
                    keep_snapshots=bool(args.keep_checkpoint_snapshots),
                )
        if n_run > 0:
            _save_batch_checkpoint(
                batch_ckpt_path,
                next_index=n_run,
                samples=samples,
                mega=mega,
                n_ok=n_ok,
                n_skip=n_skip,
                sig=sig,
                keep_snapshots=bool(args.keep_checkpoint_snapshots),
            )
        logger.info(f"Finished: ok={n_ok}, skip={n_skip}, written_records={len(samples)}")
        pooled_rows = pooled_topk_rel_01_frequency(
            mega, k=tk, count_gt=cg, exact_decimals=ed, coarse_decimals=cd
        )
        if args.pooled_topk_rel_01_json:
            pooled_out_path = os.path.abspath(args.pooled_topk_rel_01_json)
        else:
            root, ext = os.path.splitext(main_out)
            pooled_out_path = root + "_pooled_topk_rel_01" + (ext if ext else ".json")

        batch_header: dict[str, Any] = {
            "scoring": (
                "label_queries_sum_qk_to_argument_layout"
                if args.argument_only
                else "label_queries_sum_qk_to_key_layout"
            ),
            "train_data": os.path.abspath(args.train_data),
            "checkpoint": ckpt,
            "capsule_config_path": args.capsule_config_path,
            "masked": bool(args.masked),
            "json_top_k": tk,
            "all_samples": True,
            "num_dataset_rows": n_ds,
            "num_target_rows": n_run,
            "n_ok": n_ok,
            "n_skip": n_skip,
        }
        pooled_payload = {
            **batch_header,
            "pooled_topk_rel_01": {
                "count_gt": cg,
                "exact_decimals": ed,
                "coarse_decimals": cd,
                "num_source_values": len(mega),
                "rows": pooled_rows,
            },
        }
        payload = {
            **batch_header,
            "pooled_topk_rel_01_json": pooled_out_path,
            "batch_checkpoint_json": batch_ckpt_path,
            "samples": samples,
        }
    else:
        si = int(args.sample_index)
        if si < 0 or si >= n_ds:
            raise IndexError(f"sample_index={si} out of range (len={n_ds})")
        payload = {
            "scoring": (
                "label_queries_sum_qk_to_argument_layout"
                if args.argument_only
                else "label_queries_sum_qk_to_key_layout"
            ),
            "train_data": os.path.abspath(args.train_data),
            "checkpoint": ckpt,
            "capsule_config_path": args.capsule_config_path,
            "masked": bool(args.masked),
            **run_one(
                dataset=dataset,
                sample_index=si,
                inner=inner,
                tokenizer=tokenizer,
                device=device,
                masked=bool(args.masked),
                top_k=tk,
                argument_only=bool(args.argument_only),
                include_span_mass_arrays=bool(args.include_span_mass_arrays),
                pool_rel_exact_decimals=ed,
                pool_rel_coarse_decimals=cd,
                pool_rel_count_gt=cg,
            ),
        }

    out_path = main_out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"Wrote {out_path}")
    if args.all_samples:
        pooled_out_path = str(payload["pooled_topk_rel_01_json"])
        os.makedirs(os.path.dirname(pooled_out_path) or ".", exist_ok=True)
        with open(pooled_out_path, "w", encoding="utf-8") as f:
            json.dump(pooled_payload, f, ensure_ascii=False, indent=2)
        logger.info(f"Wrote {pooled_out_path}")
        if batch_ckpt_path and os.path.isfile(batch_ckpt_path):
            try:
                os.remove(batch_ckpt_path)
            except OSError as e:
                logger.warning("Could not remove batch checkpoint %s: %s", batch_ckpt_path, e)
            else:
                logger.info("Removed batch checkpoint after successful write: %s", batch_ckpt_path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
