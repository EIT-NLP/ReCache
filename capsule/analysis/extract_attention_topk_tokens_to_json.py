#!/usr/bin/env python3
"""
Extract top-k tokens from **label-query → key** cross-attention mass (same as
``model_utils.label_cross_attention_utils`` / ``visualize_attention_topk_token_map``).

Requires ``qk_acc`` from ``_compute_attention_topk_capsule_indices`` (use ``--masked``
if your config does not export ``qk_acc`` otherwise).

Single sample (default):
- ``tools[]``, ``global_top_tokens`` (within that sample's tools)

All samples (``--all_samples``):
- ``per_sample_compact[]``: one row per sample (index, seq_len, tool names, …)
- ``global_top_tokens_all_samples``: pool every ``top_tokens`` row across **all**
  samples and rank ``token_id`` by appearance (occurrences include ``sample_index``)
- ``global_by_tool_name``: aggregate masses + top token-id counts per parsed tool name

Checkpoints (``--checkpoint_every`` + optional ``--checkpoint_json``): every N loop
iterations write atomic JSON with ``checkpoint_format`` =
``extract_attention_topk_all_samples_v1`` (``pooled_topk_rows``, ``by_tool_name``,
``per_sample_compact``, ``next_sample_index``, …). Default checkpoint path:
``<output_json>.checkpoint.json``.

Resume (``--resume_topk_json``): load that v1 checkpoint and continue, **or** load a
single-sample file like ``topk_tokens_one.json`` (``tools`` + ``sample_index``) to
seed aggregates then continue from ``sample_index + 1``. ``train_data``, model
``checkpoint``, ``capsule_config_path``, ``masked``, and ``--top_k`` must match.

Example (single row)::

  python -m analysis.extract_attention_topk_tokens_to_json \
    --checkpoint /home/fangyichu/compression/models/Qwen3-1.7B \
    --capsule_config_path configs/models/config_241.json \
    --train_data ../dataset/dataset_v1/test_seen/test_seen_1.json \
    --sample_index 0 \
    --output_json ./masks/topk_tokens_one.json \
    --masked \
    --dataset_cache_dir ../.hf_datasets_cache > ./masks/topk_tokens_one_run.log 2>&1

Example (entire file, global comparison). Progress logs go to **stderr**; capture
everything with ``2>&1``, or use ``--log_file``::

python -m analysis.extract_attention_topk_tokens_to_json \
    --checkpoint /home/fangyichu/compression/models/Qwen3-1.7B \
    --capsule_config_path configs/models/config_241.json \
    --train_data ../dataset/dataset_v1/train/train_23885.json \
    --all_samples \
    --output_json ./masks/topk_tokens_all.json \
    --checkpoint_every 100 \
    --masked \
    --dataset_cache_dir ../.hf_datasets_cache > ./masks/topk_tokens_all_run.log 2>&1

# resume after interrupt
python -m analysis.extract_attention_topk_tokens_to_json ... --all_samples \
  --output_json ./masks/out.json --resume_topk_json ./masks/out.checkpoint.json --masked
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Any

import torch

from src.model_utils.label_cross_attention_utils import (
    compute_tool_span_key_scores_and_topk_mask,
    infer_label_positions,
    normalize_qk_allow_tensor,
)
from configs.args import ModelArgs
from src import get_model_and_tokenizer, resize_model_vocab_for_tokenizer
from src.data import Data
from src.utils import DefaultDataCollator

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=str, required=True, help="HF checkpoint directory.")
    p.add_argument("--model_name_or_path", type=str, default=None, help="Alias for --checkpoint.")
    p.add_argument("--capsule_config_path", type=str, default=None, help="Optional capsule config override JSON.")
    p.add_argument("--train_data", type=str, required=True, help="Training JSON path (ShareGPT / conversations).")
    p.add_argument("--sample_index", type=int, default=0, help="Row index when not using --all_samples.")
    p.add_argument(
        "--all_samples",
        action="store_true",
        help="Process every row in the dataset and write aggregate global tool/token stats.",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="With --all_samples, stop after this many rows (debug).",
    )
    p.add_argument(
        "--include_per_sample_tools",
        action="store_true",
        help="With --all_samples, also embed full tools[] per sample (large JSON). Default: off.",
    )
    p.add_argument(
        "--max_occurrences_per_token",
        type=int,
        default=80,
        help="Cap stored occurrences per token_id in global_top_tokens_all_samples (JSON size).",
    )
    p.add_argument(
        "--tool_name_top_token_ids",
        type=int,
        default=30,
        help="How many token_ids to keep per tool_name in global_by_tool_name.",
    )
    p.add_argument(
        "--progress_every",
        type=int,
        default=10,
        help="With --all_samples, log progress every N finished loop iterations (plus first and last). Use 1 for every sample.",
    )
    p.add_argument(
        "--checkpoint_every",
        type=int,
        default=0,
        help="With --all_samples, write a resume JSON every N completed loop iterations (0 = off).",
    )
    p.add_argument(
        "--checkpoint_json",
        type=str,
        default=None,
        help="Path for periodic checkpoints when --checkpoint_every > 0. Default: <output_json>.checkpoint.json",
    )
    p.add_argument(
        "--resume_topk_json",
        type=str,
        default=None,
        help=(
            "With --all_samples, restore aggregate state from this JSON: either a v1 checkpoint "
            "(checkpoint_format extract_attention_topk_all_samples_v1) or a single-sample file "
            "like topk_tokens_one.json (tools + sample_index) to seed one row."
        ),
    )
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
    p.add_argument("--masked", action="store_true", help="Use masked path so qk_acc / qk_allow are exported when applicable.")
    p.add_argument("--top_k", type=int, default=20, help="How many tokens per tool and for global ranking.")
    p.add_argument("--output_json", type=str, required=True, help="Where to write the JSON output.")
    p.add_argument("--log_file", type=str, default=None, help="If set, append logs to this file as well as stderr.")
    return p.parse_args()


def _setup_logging(log_file: str | None) -> None:
    fmt = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    datefmt = "%m/%d/%Y %H:%M:%S"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler(stream=sys.stderr)
    sh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    root.addHandler(sh)
    if log_file:
        lf = os.path.abspath(log_file)
        os.makedirs(os.path.dirname(lf) or ".", exist_ok=True)
        fh = logging.FileHandler(lf, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
        root.addHandler(fh)


def _pick_device(cpu: bool) -> torch.device:
    if cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:0")


def _maybe_resize_vocab(model, tokenizer, model_args: ModelArgs) -> None:
    if not model_args.enable_capsule:
        return
    cfg = model.config
    enable_compression = getattr(cfg, "capsule_position_enable_compression", True)
    if not enable_compression:
        return
    vocab_mode = getattr(cfg, "capsule_token_vocab_mode", "virtual")
    resize_model_vocab_for_tokenizer(model, tokenizer, vocab_mode=vocab_mode, logger=logger)


def _prepare_instruction_kwargs_from_checkpoint_model(model) -> dict:
    cfg = model.config
    return {
        "token_config": None,
        "compress_tool_names": getattr(cfg, "capsule_designated_compress_tool_names", True),
        "compress_arg_names": getattr(cfg, "capsule_designated_compress_arg_names", True),
        "content_tool_name": bool(getattr(cfg, "capsule_designated_content_tool_name", False)),
        "existing_token_position": getattr(cfg, "capsule_existing_token_position", None),
    }


def _decode_span(tokenizer: Any, token_ids: torch.Tensor, start: int, end: int, *, max_chars: int = 280) -> str:
    s = tokenizer.decode(token_ids[start:end].tolist(), skip_special_tokens=False)
    s = s.replace("\n", "\\n")
    if len(s) > max_chars:
        s = s[:max_chars] + "…"
    return s


_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')


def _guess_tool_name_from_span_text(span_text: str) -> str | None:
    m = _TOOL_NAME_RE.search(span_text)
    if not m:
        return None
    return m.group(1)


def _topk_positions(
    scores_1d: torch.Tensor,
    *,
    t_start: int,
    t_end: int,
    token_ids: torch.Tensor,
    tokenizer: Any,
    top_k: int,
) -> list[dict[str, Any]]:
    span = scores_1d[t_start:t_end].to(torch.float64)
    seg_len = int(span.numel())
    if seg_len == 0:
        return []
    k_eff = min(int(top_k), seg_len)
    eps = 1e-12
    pos = torch.arange(seg_len, dtype=span.dtype)
    tie = span - pos * eps
    _, idx = torch.topk(tie, k=k_eff, largest=True)
    idx = idx.to(torch.long)
    out: list[dict[str, Any]] = []
    for rank in range(k_eff):
        local = int(idx[rank].item())
        pos_g = t_start + local
        sc = float(span[local].item())
        tid = int(token_ids[pos_g].item())
        tok = tokenizer.decode([tid], skip_special_tokens=False).replace("\n", "\\n")
        out.append({"rank": rank + 1, "pos": pos_g, "score": sc, "token_id": tid, "token": tok})
    return out


def _global_most_appearing_across_tools(
    tool_entries: list[dict[str, Any]],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    by_tid: dict[int, dict[str, Any]] = {}
    for te in tool_entries:
        ti = int(te["tool_index"])
        for row in te.get("top_tokens") or []:
            tid = int(row["token_id"])
            pos = int(row["pos"])
            sc = float(row["score"])
            tok = str(row.get("token") or "")
            if tid not in by_tid:
                by_tid[tid] = {"token_id": tid, "token": tok, "occurrences": []}
            by_tid[tid]["occurrences"].append({"tool_index": ti, "pos": pos, "score": sc})
            if not by_tid[tid]["token"] and tok:
                by_tid[tid]["token"] = tok

    scored: list[tuple[int, float, int, dict[str, Any]]] = []
    for tid, d in by_tid.items():
        occ = d["occurrences"]
        cnt = len(occ)
        score_sum = float(sum(o["score"] for o in occ))
        scored.append((cnt, score_sum, tid, d))
    scored.sort(key=lambda x: (x[0], x[1], -x[2]), reverse=True)

    out: list[dict[str, Any]] = []
    for rank, (cnt, score_sum, tid, d) in enumerate(scored[: int(top_k)], start=1):
        occ = d["occurrences"]
        positions = sorted({int(o["pos"]) for o in occ})
        out.append(
            {
                "rank": rank,
                "token_id": int(tid),
                "token": d["token"],
                "appearance_count": int(cnt),
                "score_sum": score_sum,
                "positions": positions,
                "occurrences": occ,
            }
        )
    return out


def _rank_pooled_token_occurrences(
    pooled_rows: list[dict[str, Any]],
    *,
    top_k: int,
    max_occurrences_per_token: int,
) -> list[dict[str, Any]]:
    """Same ranking as _global_most_appearing_across_tools but rows already carry extra keys."""
    by_tid: dict[int, dict[str, Any]] = {}
    for row in pooled_rows:
        tid = int(row["token_id"])
        if tid not in by_tid:
            by_tid[tid] = {"token_id": tid, "token": str(row.get("token") or ""), "occurrences": []}
        by_tid[tid]["occurrences"].append({k: v for k, v in row.items() if k not in ("token_id", "token")})
        if not by_tid[tid]["token"] and row.get("token"):
            by_tid[tid]["token"] = str(row["token"])

    scored: list[tuple[int, float, int, dict[str, Any]]] = []
    for tid, d in by_tid.items():
        occ = d["occurrences"]
        cnt = len(occ)
        score_sum = float(sum(float(o.get("score", 0)) for o in occ))
        scored.append((cnt, score_sum, tid, d))
    scored.sort(key=lambda x: (x[0], x[1], -x[2]), reverse=True)

    out: list[dict[str, Any]] = []
    for rank, (cnt, score_sum, tid, d) in enumerate(scored[: int(top_k)], start=1):
        occ = d["occurrences"]
        occ_trim = occ[: int(max_occurrences_per_token)]
        positions = sorted({int(o["pos"]) for o in occ})
        out.append(
            {
                "rank": rank,
                "token_id": int(tid),
                "token": d["token"],
                "appearance_count": int(cnt),
                "score_sum": score_sum,
                "positions_sample_local": positions,
                "occurrences_stored": occ_trim,
                "occurrences_omitted": max(0, len(occ) - len(occ_trim)),
            }
        )
    return out


CHECKPOINT_FORMAT_V1 = "extract_attention_topk_all_samples_v1"


def _new_by_tool_aggregate() -> dict[str, dict[str, Any]]:
    return defaultdict(
        lambda: {
            "sample_indices": set(),
            "tool_instance_count": 0,
            "total_mass_sum": 0.0,
            "token_id_counter": Counter(),
        }
    )


def _accumulate_one_sample_into_aggregate(
    one: dict[str, Any],
    pooled: list[dict[str, Any]],
    by_tool_name: dict[str, dict[str, Any]],
) -> None:
    tools = one["tools"]
    for te in tools:
        tname = te.get("tool_name_guess") or "__unknown__"
        agg = by_tool_name[tname]
        agg["sample_indices"].add(int(one["sample_index"]))
        agg["tool_instance_count"] += 1
        agg["total_mass_sum"] += float(te["total_mass"])
        for row in te.get("top_tokens") or []:
            tid = int(row["token_id"])
            agg["token_id_counter"][tid] += 1
            pooled.append(
                {
                    "sample_index": int(one["sample_index"]),
                    "tool_index": int(te["tool_index"]),
                    "tool_name_guess": tname,
                    "pos": int(row["pos"]),
                    "score": float(row["score"]),
                    "token_id": tid,
                    "token": str(row.get("token") or ""),
                }
            )


def _per_sample_compact_row(one: dict[str, Any]) -> dict[str, Any]:
    tools = one["tools"]
    names = [t.get("tool_name_guess") for t in tools if t.get("tool_name_guess")]
    return {
        "sample_index": one["sample_index"],
        "seq_len": one["seq_len"],
        "n_tools": len(tools),
        "tool_names": names,
        "label_query_count": one["label_query_count"],
    }


def _sample_topk_one_compatible(one: dict[str, Any]) -> dict[str, Any]:
    """Same per-sample fields as a full single-file output (without run-level keys)."""
    return {
        "sample_index": int(one["sample_index"]),
        "masked_topk_selection": bool(one["masked_topk_selection"]),
        "seq_len": int(one["seq_len"]),
        "model_top_k": int(one["model_top_k"]),
        "label_query_count": int(one["label_query_count"]),
        "tools": one["tools"],
        "global_top_tokens": one["global_top_tokens"],
    }


def _serialize_by_tool_name(by_tool_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tname, v in by_tool_name.items():
        ctr = v["token_id_counter"]
        out[tname] = {
            "sample_indices": sorted(v["sample_indices"]),
            "tool_instance_count": int(v["tool_instance_count"]),
            "total_mass_sum": float(v["total_mass_sum"]),
            "token_id_counter": {str(int(k)): int(ctr[k]) for k in ctr.keys()},
        }
    return out


def _deserialize_by_tool_name(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    dd: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "sample_indices": set(),
            "tool_instance_count": 0,
            "total_mass_sum": 0.0,
            "token_id_counter": Counter(),
        }
    )
    for tname, v in data.items():
        agg = dd[tname]
        agg["sample_indices"] = set(int(x) for x in v.get("sample_indices") or [])
        agg["tool_instance_count"] = int(v.get("tool_instance_count", 0))
        agg["total_mass_sum"] = float(v.get("total_mass_sum", 0.0))
        ctr = Counter()
        for tid_s, c in (v.get("token_id_counter") or {}).items():
            ctr[int(tid_s)] = int(c)
        agg["token_id_counter"] = ctr
    return dd


def _default_checkpoint_json_path(output_json: str) -> str:
    base, ext = os.path.splitext(os.path.abspath(output_json))
    return f"{base}.checkpoint{ext or '.json'}"


def _atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    ap = os.path.abspath(path)
    os.makedirs(os.path.dirname(ap) or ".", exist_ok=True)
    tmp = f"{ap}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, ap)


def _load_resume_topk_json(
    path: str,
    *,
    train_data: str,
    checkpoint: str,
    capsule_config_path: str | None,
    masked: bool,
    json_top_k: int,
    n_run: int,
    include_per_sample_tools: bool,
) -> tuple[
    int,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]] | None,
    int,
    int,
]:
    """
    Returns:
        start_si, pooled, by_tool_name (mutable defaultdict-like dict), per_sample_compact,
        per_sample_full (list or None), n_ok, n_skip
    """
    ap = os.path.abspath(path)
    with open(ap, encoding="utf-8") as f:
        data = json.load(f)

    td_abs = os.path.abspath(train_data)
    if os.path.abspath(str(data.get("train_data", ""))) != td_abs:
        raise ValueError(f"resume JSON train_data does not match --train_data (expected {td_abs!r}).")
    ck_json = str(data.get("checkpoint", ""))
    if os.path.abspath(ck_json) != os.path.abspath(str(checkpoint)):
        raise ValueError("resume JSON checkpoint does not match --checkpoint / model path.")
    cfg_j = data.get("capsule_config_path")
    cap_arg = capsule_config_path or None
    cap_j = cfg_j if cfg_j in (None, "") else str(cfg_j)
    cap_a = cap_arg if cap_arg in (None, "") else os.path.abspath(str(cap_arg))
    cap_b = None if cap_j in (None, "") else os.path.abspath(cap_j)
    if cap_a != cap_b:
        raise ValueError("resume JSON capsule_config_path does not match current args.")
    if bool(data.get("masked")) != bool(masked):
        raise ValueError("resume JSON masked flag does not match --masked.")
    if int(data.get("json_top_k", data.get("model_top_k", -1))) != int(json_top_k):
        raise ValueError("resume JSON json_top_k / model_top_k does not match --top_k.")

    pooled: list[dict[str, Any]]
    by_tool_d: dict[str, dict[str, Any]]
    per_sample_compact: list[dict[str, Any]]
    per_sample_full: list[dict[str, Any]] | None
    n_ok: int
    n_skip: int

    if data.get("checkpoint_format") == CHECKPOINT_FORMAT_V1:
        ntr = int(data.get("num_target_rows", data.get("num_processed_rows", -1)))
        if ntr != int(n_run):
            raise ValueError(
                f"Resume checkpoint num_target_rows={ntr} does not match current n_run={n_run} "
                f"(adjust --max_samples / dataset or use matching run)."
            )
        if "next_sample_index" not in data:
            raise ValueError("Resume checkpoint v1 JSON missing required key next_sample_index.")
        start_si = int(data["next_sample_index"])
        pooled = list(data.get("pooled_topk_rows") or [])
        by_tool_d = _deserialize_by_tool_name(dict(data.get("by_tool_name") or {}))
        per_sample_compact = list(data.get("per_sample_compact") or [])
        n_ok = int(data.get("n_ok", len(per_sample_compact)))
        n_skip = int(data.get("n_skip", 0))
        if include_per_sample_tools:
            pst = data.get("per_sample_tools")
            if isinstance(pst, list):
                per_sample_full = list(pst)
            else:
                logger.warning("Resume checkpoint has no per_sample_tools; starting empty list.")
                per_sample_full = []
        else:
            per_sample_full = None
        logger.info(
            f"Resumed aggregate checkpoint: next_sample_index={start_si}, n_ok={n_ok}, n_skip={n_skip}, "
            f"pooled_rows={len(pooled)}, per_sample_compact={len(per_sample_compact)}"
        )
        return start_si, pooled, by_tool_d, per_sample_compact, per_sample_full, n_ok, n_skip

    # Single-sample file (topk_tokens_one.json shape)
    if data.get("all_samples") is True:
        raise ValueError(
            "resume JSON has all_samples=true but unknown checkpoint_format; "
            f"use checkpoint_format={CHECKPOINT_FORMAT_V1!r} for aggregate checkpoints."
        )
    if "tools" not in data or "sample_index" not in data:
        raise ValueError(
            "resume JSON must be either a v1 aggregate checkpoint or a single-sample file with "
            "tools[] and sample_index (topk_tokens_one.json shape)."
        )
    one = {
        "sample_index": int(data["sample_index"]),
        "masked_topk_selection": bool(data.get("masked_topk_selection", False)),
        "seq_len": int(data["seq_len"]),
        "model_top_k": int(data.get("model_top_k", json_top_k)),
        "label_query_count": int(data["label_query_count"]),
        "tools": data["tools"],
        "global_top_tokens": data.get("global_top_tokens") or [],
    }
    si0 = int(one["sample_index"])
    if si0 < 0 or si0 >= n_run:
        raise IndexError(f"resume sample_index={si0} out of range for n_run={n_run}")
    pooled = []
    by_tool_d = _new_by_tool_aggregate()
    per_sample_compact = []
    per_sample_full = [] if include_per_sample_tools else None
    n_skip = 0
    _accumulate_one_sample_into_aggregate(one, pooled, by_tool_d)
    per_sample_compact.append(_per_sample_compact_row(one))
    if per_sample_full is not None:
        per_sample_full.append(one)
    n_ok = 1
    start_si = si0 + 1
    logger.info(
        f"Resumed from single-sample JSON (topk_one shape): seeded sample_index={si0}; "
        f"continuing from sample_index={start_si}"
    )
    return start_si, pooled, by_tool_d, per_sample_compact, per_sample_full, n_ok, n_skip


def extract_one_sample(
    *,
    dataset,
    sample_index: int,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    inner: Any,
    masked: bool,
    top_k: int,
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
        raise RuntimeError(
            "qk_acc not in export; cannot compute label→key cross-attention scores. "
            "Try --masked, or enable qk_acc export in the model config."
        )

    per_tool = export["per_tool_norm"][0].detach().cpu().to(torch.long)
    k_model = int(export["k"])
    token_ids = batch["input_ids"][0].detach().cpu().to(torch.long)
    seq_len = int(token_ids.numel())
    qk_acc0 = qk_acc[0].detach().cpu().to(torch.float32)
    allow0 = normalize_qk_allow_tensor(export.get("qk_allow"))
    labels = batch.get("labels")
    label_pos = infer_label_positions(labels if isinstance(labels, torch.Tensor) else None, seq_len=seq_len)

    key_scores_tool, _ = compute_tool_span_key_scores_and_topk_mask(
        qk_acc0, label_pos, per_tool, allow0, k_model
    )

    tool_entries: list[dict[str, Any]] = []
    for t in range(int(per_tool.shape[0])):
        t_start = int(per_tool[t, 0].item())
        t_end = int(per_tool[t, 1].item())
        if t_start < 0 or t_end <= t_start:
            continue
        t_start = max(0, min(t_start, seq_len))
        t_end = max(0, min(t_end, seq_len))
        if t_end <= t_start:
            continue
        preview = _decode_span(tokenizer, token_ids, t_start, t_end, max_chars=360)
        tool_name_guess = _guess_tool_name_from_span_text(preview)
        span_scores = key_scores_tool[t_start:t_end]
        picked = _topk_positions(
            key_scores_tool,
            t_start=t_start,
            t_end=t_end,
            token_ids=token_ids,
            tokenizer=tokenizer,
            top_k=top_k,
        )
        tool_entries.append(
            {
                "tool_index": int(t),
                "tool_name_guess": tool_name_guess,
                "span": [t_start, t_end],
                "span_len": int(t_end - t_start),
                "total_mass": float(span_scores.sum().item()),
                "span_preview": preview,
                "top_tokens": picked,
            }
        )

    global_top_tokens = _global_most_appearing_across_tools(tool_entries, top_k=top_k)

    return {
        "sample_index": int(sample_index),
        "masked_topk_selection": bool(export.get("masked_topk_selection")),
        "seq_len": seq_len,
        "model_top_k": k_model,
        "label_query_count": int(label_pos.numel()),
        "tools": tool_entries,
        "global_top_tokens": global_top_tokens,
    }


def _v1_checkpoint_payload(
    *,
    train_data_abs: str,
    checkpoint: str,
    capsule_config_path: str | None,
    masked: bool,
    json_top_k: int,
    n_ds: int,
    n_run: int,
    next_sample_index: int,
    n_ok: int,
    n_skip: int,
    per_sample_compact: list[dict[str, Any]],
    per_sample_full: list[dict[str, Any]] | None,
    pooled: list[dict[str, Any]],
    by_tool_name: dict[str, dict[str, Any]],
    include_per_sample_tools: bool,
    last_topk_one_compatible: dict[str, Any] | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "checkpoint_format": CHECKPOINT_FORMAT_V1,
        "scoring": "label_queries_sum_qk_to_key",
        "train_data": train_data_abs,
        "checkpoint": checkpoint,
        "capsule_config_path": capsule_config_path,
        "masked": bool(masked),
        "json_top_k": int(json_top_k),
        "num_dataset_rows": int(n_ds),
        "num_target_rows": int(n_run),
        "next_sample_index": int(next_sample_index),
        "n_ok": int(n_ok),
        "n_skip": int(n_skip),
        "include_per_sample_tools": bool(include_per_sample_tools),
        "per_sample_compact": list(per_sample_compact),
        "pooled_topk_rows": list(pooled),
        "by_tool_name": _serialize_by_tool_name(by_tool_name),
    }
    if include_per_sample_tools and per_sample_full is not None:
        body["per_sample_tools"] = list(per_sample_full)
    if last_topk_one_compatible is not None:
        body["last_topk_one_compatible"] = last_topk_one_compatible
    return body


def main() -> None:
    args = _parse_args()
    _setup_logging(args.log_file)

    if args.resume_topk_json and not args.all_samples:
        raise ValueError("--resume_topk_json is only valid with --all_samples.")

    ckpt = args.model_name_or_path or args.checkpoint
    if args.cpu and args.dtype == "bf16":
        logger.warning("CPU run: switching dtype to fp32 (bf16 is often unsupported on CPU).")
        args.dtype = "fp32"

    device = _pick_device(args.cpu)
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

    model, tokenizer = get_model_and_tokenizer(model_args, device=device, evaluation_mode=True, **extra)
    if args.tokenizer_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info(f"Loaded tokenizer from --tokenizer_path={args.tokenizer_path}")

    _maybe_resize_vocab(model, tokenizer, model_args)
    inst_kw = _prepare_instruction_kwargs_from_checkpoint_model(model)
    dataset = Data.prepare_train_data(
        args.train_data,
        tokenizer=tokenizer,
        max_length=args.max_length,
        min_length=args.min_length,
        chat_template=args.chat_template,
        seed=args.seed,
        cache_dir=args.dataset_cache_dir,
        print_example=False,
        **inst_kw,
    )
    if dataset is None or len(dataset) == 0:
        raise RuntimeError(f"No usable rows after processing train_data={args.train_data!r}")

    inner = model.model if hasattr(model, "model") else model
    top_k = int(args.top_k)
    n_ds = len(dataset)

    if not args.all_samples:
        si = int(args.sample_index)
        if si < 0 or si >= n_ds:
            raise IndexError(f"sample_index={si} out of range for dataset len={n_ds}")
        logger.info(f"Single-sample mode: extracting sample_index={si} (dataset len={n_ds})")
        one = extract_one_sample(
            dataset=dataset,
            sample_index=si,
            model=model,
            tokenizer=tokenizer,
            device=device,
            inner=inner,
            masked=bool(args.masked),
            top_k=top_k,
        )
        payload = {
            "scoring": "label_queries_sum_qk_to_key",
            "train_data": os.path.abspath(args.train_data),
            "checkpoint": ckpt,
            "capsule_config_path": args.capsule_config_path,
            "masked": bool(args.masked),
            "all_samples": False,
            "json_top_k": top_k,
            "sample_index": one["sample_index"],
            "masked_topk_selection": one["masked_topk_selection"],
            "seq_len": one["seq_len"],
            "model_top_k": one["model_top_k"],
            "label_query_count": one["label_query_count"],
            "tools": one["tools"],
            "global_top_tokens": one["global_top_tokens"],
            "global_top_tokens_definition": "most_appearing_token_id_across_per_tool_topk_lists",
        }
    else:
        n_run = n_ds if args.max_samples is None else min(int(args.max_samples), n_ds)
        pe = max(1, int(args.progress_every))
        ce = int(args.checkpoint_every)
        if ce < 0:
            raise ValueError("--checkpoint_every must be >= 0.")
        ck_path: str | None = args.checkpoint_json
        if ce > 0:
            ck_path = ck_path or _default_checkpoint_json_path(args.output_json)
            logger.info(f"Checkpoints every {ce} iteration(s) -> {os.path.abspath(ck_path)}")
        elif ck_path:
            logger.warning("--checkpoint_json set but --checkpoint_every is 0; no periodic checkpoints will be written.")

        train_data_abs = os.path.abspath(args.train_data)
        if args.resume_topk_json:
            start_si, pooled, by_tool_name, per_sample_compact, per_sample_full, n_ok, n_skip = _load_resume_topk_json(
                args.resume_topk_json,
                train_data=args.train_data,
                checkpoint=ckpt,
                capsule_config_path=args.capsule_config_path,
                masked=bool(args.masked),
                json_top_k=top_k,
                n_run=n_run,
                include_per_sample_tools=bool(args.include_per_sample_tools),
            )
        else:
            start_si = 0
            per_sample_compact = []
            pooled = []
            by_tool_name = _new_by_tool_aggregate()
            per_sample_full = [] if args.include_per_sample_tools else None
            n_ok = 0
            n_skip = 0

        if start_si < 0 or start_si > n_run:
            raise ValueError(f"Invalid resume next index start_si={start_si} for n_run={n_run}.")
        if start_si == n_run:
            logger.info(f"Resume state already complete (next_sample_index={n_run}); skipping extraction loop.")
        elif start_si < n_run:
            logger.info(
                f"--all_samples: iterate sample_index {start_si}..{n_run - 1} of {n_run} (dataset len={n_ds}); "
                f"progress log every {pe} iteration(s) plus first and last"
            )

        last_topk_one: dict[str, Any] | None = None

        for si in range(start_si, n_run):
            if si == start_si:
                logger.info(
                    f"Progress: starting sample_index={si} ({si + 1}/{n_run} scheduled, "
                    f"{100.0 * si / max(n_run, 1):.1f}% offset)"
                )
            try:
                one = extract_one_sample(
                    dataset=dataset,
                    sample_index=si,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    inner=inner,
                    masked=bool(args.masked),
                    top_k=top_k,
                )
            except Exception as e:
                n_skip += 1
                logger.warning(f"sample_index={si} failed: {e!r}; skipping (skipped={n_skip}, ok={n_ok})")
                if si == start_si or si == n_run - 1 or (si + 1) % pe == 0:
                    pct = 100.0 * (si + 1) / n_run
                    logger.info(
                        f"Progress: completed iteration {si + 1}/{n_run} ({pct:.1f}%), "
                        f"extracted_ok={n_ok}, skipped={n_skip}"
                    )
                if ce > 0 and ck_path is not None and ((si + 1) % ce == 0 or si == n_run - 1):
                    ck = _v1_checkpoint_payload(
                        train_data_abs=train_data_abs,
                        checkpoint=ckpt,
                        capsule_config_path=args.capsule_config_path,
                        masked=bool(args.masked),
                        json_top_k=top_k,
                        n_ds=n_ds,
                        n_run=n_run,
                        next_sample_index=si + 1,
                        n_ok=n_ok,
                        n_skip=n_skip,
                        per_sample_compact=per_sample_compact,
                        per_sample_full=per_sample_full,
                        pooled=pooled,
                        by_tool_name=by_tool_name,
                        include_per_sample_tools=bool(args.include_per_sample_tools),
                        last_topk_one_compatible=last_topk_one,
                    )
                    _atomic_write_json(ck_path, ck)
                    logger.info(f"Wrote checkpoint next_sample_index={si + 1} -> {os.path.abspath(ck_path)}")
                continue

            n_ok += 1
            _accumulate_one_sample_into_aggregate(one, pooled, by_tool_name)
            per_sample_compact.append(_per_sample_compact_row(one))
            if per_sample_full is not None:
                per_sample_full.append(one)
            last_topk_one = _sample_topk_one_compatible(one)

            if si == start_si or si == n_run - 1 or (si + 1) % pe == 0:
                pct = 100.0 * (si + 1) / n_run
                logger.info(
                    f"Progress: completed iteration {si + 1}/{n_run} ({pct:.1f}%), "
                    f"extracted_ok={n_ok}, skipped={n_skip}"
                )

            if ce > 0 and ck_path is not None and ((si + 1) % ce == 0 or si == n_run - 1):
                ck = _v1_checkpoint_payload(
                    train_data_abs=train_data_abs,
                    checkpoint=ckpt,
                    capsule_config_path=args.capsule_config_path,
                    masked=bool(args.masked),
                    json_top_k=top_k,
                    n_ds=n_ds,
                    n_run=n_run,
                    next_sample_index=si + 1,
                    n_ok=n_ok,
                    n_skip=n_skip,
                    per_sample_compact=per_sample_compact,
                    per_sample_full=per_sample_full,
                    pooled=pooled,
                    by_tool_name=by_tool_name,
                    include_per_sample_tools=bool(args.include_per_sample_tools),
                    last_topk_one_compatible=last_topk_one,
                )
                _atomic_write_json(ck_path, ck)
                logger.info(f"Wrote checkpoint next_sample_index={si + 1} -> {os.path.abspath(ck_path)}")

        logger.info(
            f"--all_samples loop finished: scheduled_iterations={n_run - start_si}, "
            f"extracted_ok={n_ok}, skipped={n_skip}"
        )

        global_top_all = _rank_pooled_token_occurrences(
            pooled,
            top_k=top_k,
            max_occurrences_per_token=int(args.max_occurrences_per_token),
        )

        tool_name_top = int(args.tool_name_top_token_ids)
        global_by_tool_name_out: list[dict[str, Any]] = []
        for tname in sorted(by_tool_name.keys(), key=lambda k: (-by_tool_name[k]["tool_instance_count"], k)):
            agg = by_tool_name[tname]
            samples = sorted(agg["sample_indices"])
            inst = int(agg["tool_instance_count"])
            mass = float(agg["total_mass_sum"])
            ctr = agg["token_id_counter"]
            top_ids = ctr.most_common(tool_name_top)
            token_rows = []
            for tid, c in top_ids:
                token_rows.append({"token_id": int(tid), "count_in_tool_topk_lists": int(c)})
            global_by_tool_name_out.append(
                {
                    "tool_name": tname,
                    "num_samples_with_tool": len(samples),
                    "tool_topk_row_count": inst,
                    "mean_total_mass_per_tool_row": mass / inst if inst else 0.0,
                    "total_mass_sum": mass,
                    "top_token_ids_by_frequency": token_rows,
                }
            )

        payload = {
            "scoring": "label_queries_sum_qk_to_key",
            "train_data": os.path.abspath(args.train_data),
            "checkpoint": ckpt,
            "capsule_config_path": args.capsule_config_path,
            "masked": bool(args.masked),
            "all_samples": True,
            "num_dataset_rows": n_ds,
            "num_processed_rows": n_run,
            "json_top_k": top_k,
            "per_sample_compact": per_sample_compact,
            "global_top_tokens_all_samples": global_top_all,
            "global_top_tokens_all_samples_definition": (
                "most_appearing_token_id_in_pooled_topk_rows_across_all_samples_and_tools; "
                "occurrences include sample_index (positions are per-sample local)"
            ),
            "global_by_tool_name": global_by_tool_name_out,
            "global_by_tool_name_definition": (
                "parsed tool name from span JSON; frequencies count top-k picks pooled across samples"
            ),
        }
        if per_sample_full is not None:
            payload["per_sample_tools"] = per_sample_full

    out_path = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"Wrote {out_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
