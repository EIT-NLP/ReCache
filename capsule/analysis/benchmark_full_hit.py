#!/usr/bin/env python3
"""Measure dense, resource-cache, or combination-cache TTFT/TPOT.

For ``full-hit``, request-specific system/resource KV tensors are moved to the
GPU before timing; the timer includes in-HBM lookup, KV stitching, conversation
prefill, and generation. For ``combination-full-hit``, the shared system KV and
exact ordered-resource-combination KV are staged before timing; the timer
includes their lookup, stitching, conversation prefill, and generation.
Disk I/O and cache construction are excluded from both full-hit modes.

The full layout applies structural/semantic policies over a fully materialized
cache, optionally using exact masked-column compaction. The compact layout uses
a physically route/token-pruned resource cache and split SDPA. Both report
realized implementation latency rather than projected kernel speedups.

Dense recomputation example::

    python capsule/analysis/benchmark_full_hit.py \
      --mode dense \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_11/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_00.json \
      --max-requests 5 \
      --warmup-requests 1 \
      --max-new-tokens 8 \
      --output capsule/efficiency/smoke/config_00_dense.json
    
    python capsule/analysis/benchmark_full_hit.py \
      --mode dense \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_00/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_00.json \
      --max-requests 1000 \
      --output capsule/efficiency/config_00/config_00_dense.json

Resource-wise full-hit example::

    python capsule/analysis/benchmark_full_hit.py \
      --mode full-hit \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_11/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_11.json \
      --manifest capsule/kv_cache/config_11_resource_kv/manifest.json \
      --max-requests 5 \
      --warmup-requests 1 \
      --max-new-tokens 8 \
      --output capsule/efficiency/smoke/config_11_resource_wise_full_hit.json
    
    
    python capsule/analysis/benchmark_full_hit.py \
      --mode full-hit \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_11/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_11.json \
      --manifest capsule/kv_cache/config_11_resource_kv/manifest.json \
      --compact-masked-attention \
      --max-requests 1000 \
      --warmup-requests 0 \
      --max-new-tokens 1024 \
      --output capsule/efficiency/config_11/config_11_resource_wise_full_hit.json

Compact active-HBM full-hit example (Option B)::

    python capsule/analysis/benchmark_full_hit.py \
      --mode full-hit \
      --resource-cache-layout compact \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_11_cped_des_arg/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_11_cped_des_arg.json \
      --manifest capsule/kv_cache/config_reroute_resource_kv/manifest.json \
      --max-requests 5 \
      --warmup-requests 1 \
      --max-new-tokens 8 \
      --output capsule/efficiency/smoke/reroute/reroute_compact_full_hit.json
    
    
    python capsule/analysis/benchmark_full_hit.py \
      --mode full-hit \
      --resource-cache-layout compact \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_11_layer20_headgroup3/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_11_layer20_headgroup3.json \
      --manifest capsule/kv_cache/config_20_3_resource_kv/manifest.json \
      --max-requests 1000 \
      --warmup-requests 0 \
      --max-new-tokens 1024 \
      --output capsule/efficiency/structural/structural_compact_full_hit.json

Dense combination-cache full-hit example::

    python capsule/analysis/benchmark_full_hit.py \
      --mode combination-full-hit \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_00/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_00.json \
      --manifest capsule/cache/config_00_combinations/manifest.json \
      --warmup-requests 1 \
      --max-requests 5 \
      --max-new-tokens 8 \
      --output capsule/smoke/config_00_smoke.json

    python capsule/analysis/benchmark_full_hit.py \
      --mode combination-full-hit \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_00/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_00.json \
      --manifest capsule/cache/config_00_combinations/manifest.json \
      --max-requests 1000 \
      --warmup-requests 0 \
      --max-new-tokens 1024 \
      --output capsule/efficiency/config_00_combination_full_hit.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch


CAPSULE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CAPSULE_ROOT.parent
for root in (CAPSULE_ROOT, REPO_ROOT, Path(__file__).resolve().parent):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from build_resource_kv_cache import (  # noqa: E402
    DEFAULT_DATA,
    _active_token_indices,
    _selected_group_ids,
    _selected_layer_ids,
    active_cache_to,
    cache_to,
    config_fingerprint,
    file_sha256,
    legacy_cache,
    load_model,
    semantic_pruning_enabled,
    _resolve_file,
)


def stitch_caches(caches: list[tuple]) -> tuple:
    if not caches:
        raise ValueError("Cannot stitch an empty cache list.")
    n_layers = len(caches[0])
    if any(len(cache) != n_layers for cache in caches):
        raise ValueError("All caches must have the same number of layers.")
    return tuple(
        (
            torch.cat([cache[layer][0] for cache in caches], dim=2),
            torch.cat([cache[layer][1] for cache in caches], dim=2),
        )
        for layer in range(n_layers)
    )


def latency_metrics(token_times: list[float], request_start: float) -> dict[str, float | None]:
    if not token_times:
        raise ValueError("At least one token timestamp is required.")
    ttft = float(token_times[0] - request_start)
    tpot = None
    if len(token_times) > 1:
        tpot = float((token_times[-1] - token_times[0]) / (len(token_times) - 1))
    return {"ttft_s": ttft, "tpot_s": tpot}


def cache_nbytes(cache) -> int:
    return sum(
        int(tensor.numel() * tensor.element_size())
        for layer in cache
        for tensor in layer[:2]
        if isinstance(tensor, torch.Tensor)
    )


def active_resource_cache_nbytes(cache) -> int:
    return sum(
        int(tensor.numel() * tensor.element_size())
        for layer in cache
        for tensor in (layer.get("key"), layer.get("value"))
        if isinstance(tensor, torch.Tensor)
    )


def stitch_active_resource_caches(caches: list[tuple]) -> tuple:
    if not caches:
        raise ValueError("Cannot stitch an empty active resource-cache list.")
    n_layers = len(caches[0])
    if any(len(cache) != n_layers for cache in caches):
        raise ValueError("Active resource caches have inconsistent layer counts.")
    out = []
    for layer_index in range(n_layers):
        entries = [cache[layer_index] for cache in caches]
        group_ids = entries[0]["kv_group_ids"]
        if any(not torch.equal(entry["kv_group_ids"], group_ids) for entry in entries[1:]):
            raise ValueError("Active resource caches have inconsistent KV-group ids.")
        keys = [entry["key"] for entry in entries if isinstance(entry.get("key"), torch.Tensor)]
        values = [entry["value"] for entry in entries if isinstance(entry.get("value"), torch.Tensor)]
        out.append(
            {
                "key": torch.cat(keys, dim=2) if keys else None,
                "value": torch.cat(values, dim=2) if values else None,
                "kv_group_ids": group_ids,
                "full_resource_length": sum(
                    int(entry.get("full_resource_length", 0)) for entry in entries
                ),
            }
        )
    return tuple(out)


def logical_active_resource_nbytes(resource_blobs, config) -> int:
    if not resource_blobs:
        return 0
    first = resource_blobs[0]["past_key_values"]
    total_layers = len(first)
    total_groups = int(first[0][0].shape[1])
    head_dim = int(first[0][0].shape[-1])
    element_size = int(first[0][0].element_size())
    kept_layers = len(_selected_layer_ids(config, total_layers))
    kept_groups = len(_selected_group_ids(config, total_groups))
    kept_tokens = 0
    for blob in resource_blobs:
        token_length = int(blob["past_key_values"][0][0].shape[2])
        kept_tokens += int(
            _active_token_indices(
                config, blob, blob.get("capsule_indices"), token_length
            ).numel()
        )
    return 2 * kept_layers * kept_groups * kept_tokens * head_dim * element_size


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_compact_attention_stats(model) -> None:
    for module in model.modules():
        reset = getattr(module, "reset_compact_attention_stats", None)
        if callable(reset):
            reset()


def collect_compact_attention_stats(model) -> dict[str, int | float | None]:
    totals = {
        "prefill_dense_qk_elements": 0,
        "prefill_compact_qk_elements": 0,
        "prefill_sdpa_calls": 0,
        "prefill_split_attn_s": 0.0,
        "prefill_sdpa_kernel_s": 0.0,
        "decode_dense_qk_elements": 0,
        "decode_compact_qk_elements": 0,
        "decode_sdpa_calls": 0,
        "decode_split_attn_s": 0.0,
        "decode_sdpa_kernel_s": 0.0,
    }
    found = False
    for module in model.modules():
        getter = getattr(module, "compact_attention_stats", None)
        if not callable(getter):
            continue
        found = True
        for key, value in getter().items():
            if key not in totals:
                continue
            if key.endswith("_split_attn_s") or key.endswith("_sdpa_kernel_s"):
                totals[key] += float(value)
            else:
                totals[key] += int(value)
    if not found:
        return {}

    def retention(compact_key: str, dense_key: str) -> float | None:
        dense = totals[dense_key]
        return float(totals[compact_key] / dense) if dense else None

    return {
        **totals,
        "prefill_qk_retention": retention(
            "prefill_compact_qk_elements", "prefill_dense_qk_elements"
        ),
        "decode_qk_retention": retention(
            "decode_compact_qk_elements", "decode_dense_qk_elements"
        ),
    }


def attach_ttft_theory_metrics(
    metrics: dict[str, float | int | None],
    *,
    mode: str,
    compact_layout: bool = False,
    compact_masked_attention: bool = False,
) -> None:
    """Attach comparable TTFT/TPOT and split-attention overhead metrics.

    Dense uses realized latency. Cache-hit modes subtract stitch time from
    TTFT. Compact split-SDPA paths additionally subtract non-kernel split-path
    overhead so theory metrics estimate latency with fused compact attention.
    """
    ttft_s = float(metrics["ttft_s"])
    compose_s = float(metrics.get("cache_compose_s") or 0.0)
    uses_cache_compose = mode in {"full-hit", "combination-full-hit"}
    uses_split_attn = bool(
        compact_layout
        or compact_masked_attention
        or metrics.get("prefill_split_attn_s")
        or metrics.get("decode_split_attn_s")
    )

    split_overhead_s = None
    if uses_split_attn:
        split_s = metrics.get("prefill_split_attn_s")
        kernel_s = metrics.get("prefill_sdpa_kernel_s")
        if split_s is not None and kernel_s is not None:
            ideal_kernel_s = float(kernel_s)
            split_overhead_s = max(0.0, float(split_s) - ideal_kernel_s)
            metrics["prefill_ideal_compact_sdpa_s"] = ideal_kernel_s
    metrics["split_attn_overhead_s"] = split_overhead_s

    if mode == "dense":
        metrics["ttft_theory_s"] = ttft_s
    elif uses_split_attn and split_overhead_s is not None:
        metrics["ttft_theory_s"] = ttft_s - compose_s - split_overhead_s
    elif uses_cache_compose:
        metrics["ttft_theory_s"] = ttft_s - compose_s
    else:
        metrics["ttft_theory_s"] = ttft_s

    tpot_s = metrics.get("tpot_s")
    decode_steps = int(metrics.get("decode_steps") or 0)
    decode_overhead_total = None
    decode_overhead_per_token = None
    if uses_split_attn:
        decode_split_s = metrics.get("decode_split_attn_s")
        decode_kernel_s = metrics.get("decode_sdpa_kernel_s")
        if decode_split_s is not None and decode_kernel_s is not None:
            decode_ideal_kernel_s = float(decode_kernel_s)
            decode_overhead_total = max(0.0, float(decode_split_s) - decode_ideal_kernel_s)
            metrics["decode_ideal_compact_sdpa_s"] = decode_ideal_kernel_s
            if decode_steps > 0:
                decode_overhead_per_token = decode_overhead_total / decode_steps
    metrics["decode_split_attn_overhead_s"] = decode_overhead_total
    metrics["decode_split_attn_overhead_per_token_s"] = decode_overhead_per_token

    if tpot_s is None:
        metrics["tpot_theory_s"] = None
    elif uses_split_attn and decode_overhead_per_token is not None:
        metrics["tpot_theory_s"] = float(tpot_s) - decode_overhead_per_token
    else:
        metrics["tpot_theory_s"] = float(tpot_s)


def iter_generation_prefixes(conversations: list[dict[str, Any]]):
    """Yield each prompt prefix immediately before an assistant/function target."""
    history: list[dict[str, Any]] = []
    for index, message in enumerate(conversations):
        role = message.get("from", message.get("role"))
        if role in {"function_call", "gpt", "assistant"}:
            if history:
                yield index, list(history)
        history.append(dict(message))


def _packed_unmask(blobs: list[dict], system_len: int, device: torch.device):
    rows: list[list[list[int]]] = []
    cursor = system_len
    max_spans = 0
    for blob in blobs:
        current: list[list[int]] = []
        kv_len = int(blob["past_key_values"][0][0].shape[2])
        for lo, hi in blob.get("unmask_spans_relative", []):
            lo, hi = max(0, int(lo)), min(kv_len, int(hi))
            if hi > lo:
                current.append([cursor + lo, cursor + hi])
        rows.append(current)
        max_spans = max(max_spans, len(current))
        cursor += kv_len
    if not rows or max_spans == 0:
        return None
    out = torch.full((1, len(rows), max_spans, 2), -1, dtype=torch.long, device=device)
    for tool_index, spans in enumerate(rows):
        for span_index, (start, end) in enumerate(spans):
            out[0, tool_index, span_index] = torch.tensor([start, end], device=device)
    return out


def _packed_capsule_indices(system_len: int, blobs: list[dict], device: torch.device):
    parts = [torch.zeros((1, system_len), dtype=torch.long, device=device)]
    any_capsule = False
    for blob in blobs:
        kv_len = int(blob["past_key_values"][0][0].shape[2])
        indices = blob.get("capsule_indices")
        if isinstance(indices, torch.Tensor) and indices.numel() == kv_len:
            indices = indices.to(device=device, dtype=torch.long)
            any_capsule = any_capsule or bool((indices > 0).any().item())
        else:
            indices = torch.zeros((1, kv_len), dtype=torch.long, device=device)
        parts.append(indices)
    return torch.cat(parts, dim=1) if any_capsule else None


def _prepare_layout(row, history, tokenizer, config):
    from utils.data_conversion.sharegpt import (
        REASONING_PART,
        apply_chat_template_sharegpt,
        assistant_infix_before_reasoning,
    )
    from compute_efficiency_metrics import formatter_kwargs

    text, tools_start, tools_end, per_tool, unmask, _subspans = apply_chat_template_sharegpt(
        tokenizer,
        history,
        system=row.get("system") or "",
        tools=row.get("tools") or "",
        include_reasoning=True,
        **formatter_kwargs(config),
    )
    text = text + assistant_infix_before_reasoning(tokenizer) + REASONING_PART
    ids = tokenizer(text, add_special_tokens=True)["input_ids"]
    return {
        "input_ids": ids,
        "tools_start": int(tools_start),
        "tools_end": int(tools_end),
        "per_tool": [(int(start), int(end)) for start, end in per_tool],
        "unmask": unmask,
    }


def _original_mask_tensors(layout, device: torch.device):
    tb = torch.tensor(
        [[layout["tools_start"], layout["tools_end"]]],
        dtype=torch.long,
        device=device,
    )
    ptb = torch.tensor([layout["per_tool"]], dtype=torch.long, device=device)
    max_spans = max((len(spans) for spans in layout["unmask"]), default=0)
    unmask_tensor = None
    if max_spans > 0:
        unmask_tensor = torch.full(
            (1, len(layout["per_tool"]), max_spans, 2),
            -1,
            dtype=torch.long,
            device=device,
        )
        for tool_index, spans in enumerate(layout["unmask"]):
            for span_index, (start, end) in enumerate(spans):
                unmask_tensor[0, tool_index, span_index] = torch.tensor(
                    [int(start), int(end)], device=device
                )
    return tb, ptb, unmask_tensor


def _load_blob(cache_root: Path, relative: str, device: torch.device) -> dict:
    blob = torch.load(cache_root / relative, map_location="cpu", weights_only=True)
    if "past_key_values" in blob:
        cache = blob["past_key_values"]
        if not isinstance(cache, (tuple, list)) or not cache:
            raise ValueError(f"Malformed legacy KV cache: {relative}")
        for layer_index, layer in enumerate(cache):
            if not isinstance(layer, (tuple, list)) or len(layer) < 2:
                raise ValueError(f"Malformed KV layer {layer_index}: {relative}")
            key, value = layer[:2]
            if not isinstance(key, torch.Tensor) or key.dim() != 4 or key.shape != value.shape:
                raise ValueError(f"Invalid K/V shapes at layer {layer_index}: {relative}")
        blob["past_key_values"] = cache_to(blob["past_key_values"], device)
    if "active_resource_past_key_values" in blob:
        active = blob["active_resource_past_key_values"]
        if not isinstance(active, (tuple, list)) or not active:
            raise ValueError(f"Malformed compact resource cache: {relative}")
        for layer_index, layer in enumerate(active):
            if not isinstance(layer, dict) or "kv_group_ids" not in layer:
                raise ValueError(f"Malformed compact layer {layer_index}: {relative}")
            key, value = layer.get("key"), layer.get("value")
            if (key is None) != (value is None):
                raise ValueError(f"Only one of compact K/V exists at layer {layer_index}")
            if isinstance(key, torch.Tensor) and (key.dim() != 4 or key.shape != value.shape):
                raise ValueError(f"Invalid compact K/V shapes at layer {layer_index}")
        blob["active_resource_past_key_values"] = active_cache_to(
            active, device
        )
    if isinstance(blob.get("capsule_indices"), torch.Tensor):
        blob["capsule_indices"] = blob["capsule_indices"].to(device)
    return blob


def _reset_cached_state(model, capsule_indices, per_tool_boundaries) -> None:
    inner = getattr(model, "model", None)
    if inner is None:
        return
    inner._last_capsule_indices = capsule_indices
    inner._last_per_tool_boundaries = per_tool_boundaries
    inner.__dict__["_cached_position_ids"] = None


def greedy_timed_generation(
    model,
    *,
    first_input_ids: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    past_key_values=None,
    tool_boundaries=None,
    per_tool_boundaries=None,
    per_tool_unmask_spans=None,
    capsule_indices=None,
    compose_caches=None,
    active_resource_past_key_values=None,
    compose_active_resource_caches=None,
    logical_position_start: int | None = None,
    benchmark_mode: str | None = None,
    compact_layout: bool = False,
    compact_masked_attention: bool = False,
) -> tuple[list[int], dict[str, float | int | None]]:
    reset_compact_attention_stats(model)
    _sync(device)
    hbm_before = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        hbm_before = int(torch.cuda.memory_allocated(device))
    request_start = time.perf_counter()
    compose_start = request_start
    if compose_caches is not None:
        past_key_values = compose_caches()
    if compose_active_resource_caches is not None:
        active_resource_past_key_values = compose_active_resource_caches()
    if compose_caches is not None or compose_active_resource_caches is not None:
        _sync(device)
        cache_compose_s = float(time.perf_counter() - compose_start)
    else:
        cache_compose_s = 0.0
    _reset_cached_state(model, capsule_indices, per_tool_boundaries)

    token_times: list[float] = []
    generated: list[int] = []
    current = first_input_ids
    past = past_key_values
    current_position_ids = None
    next_logical_position = None
    if logical_position_start is not None:
        current_position_ids = torch.arange(
            int(logical_position_start),
            int(logical_position_start) + int(first_input_ids.shape[1]),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
        next_logical_position = int(logical_position_start) + int(first_input_ids.shape[1])
    with torch.inference_mode():
        for step in range(max_new_tokens):
            outputs = model(
                input_ids=current,
                past_key_values=past,
                use_cache=True,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=per_tool_boundaries,
                per_tool_unmask_spans=per_tool_unmask_spans,
                position_ids=current_position_ids,
                return_dict=True,
                active_resource_past_key_values=active_resource_past_key_values,
            )
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            past = legacy_cache(outputs.past_key_values)
            _sync(device)
            token_times.append(time.perf_counter())
            generated.append(int(next_token.item()))
            current = next_token
            if next_logical_position is not None:
                current_position_ids = torch.full(
                    (1, 1), next_logical_position, dtype=torch.long, device=device
                )
                next_logical_position += 1
    metrics: dict[str, float | int | None] = latency_metrics(token_times, request_start)
    metrics["cache_compose_s"] = cache_compose_s
    metrics["decode_steps"] = max(0, len(token_times) - 1)
    if device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(device))
        metrics.update(
            {
                "hbm_allocated_before_timing_bytes": hbm_before,
                "hbm_peak_allocated_bytes": peak,
                "hbm_peak_delta_bytes": peak - int(hbm_before or 0),
            }
        )
    else:
        metrics.update(
            {
                "hbm_allocated_before_timing_bytes": None,
                "hbm_peak_allocated_bytes": None,
                "hbm_peak_delta_bytes": None,
            }
        )
    metrics.update(collect_compact_attention_stats(model))
    if benchmark_mode is not None:
        attach_ttft_theory_metrics(
            metrics,
            mode=benchmark_mode,
            compact_layout=compact_layout,
            compact_masked_attention=compact_masked_attention,
        )
    return generated, metrics


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _base_payload(
    args: argparse.Namespace,
    config_path: Path,
    records: list[dict[str, Any]],
    *,
    completed: bool,
    interrupted: bool = False,
) -> dict[str, Any]:
    last = records[-1] if records else None
    return {
        "schema_version": "reroute_full_hit_benchmark_v1",
        "completed": bool(completed),
        "interrupted": bool(interrupted),
        "mode": args.mode,
        "data": getattr(
            args,
            "resolved_data_path",
            str(Path(args.data).expanduser().resolve()),
        ),
        "checkpoint": args.checkpoint,
        "capsule_config": str(config_path),
        "dtype": args.dtype,
        "device": args.device,
        "max_new_tokens": args.max_new_tokens,
        "warmup_requests": args.warmup_requests,
        "target_requests": getattr(args, "max_requests", None),
        "num_requests": len(records),
        "progress": {
            "last_sample_index": last.get("sample_index") if last else None,
            "last_turn_index": last.get("turn_index") if last else None,
        },
        "timing_boundary": (
            "Full-hit cache tensors are staged in HBM before timing; in-HBM lookup/stitching, "
            "conversation prefill, and generation are timed."
            if args.mode == "full-hit"
            else (
                "System and exact combination KV tensors are staged in HBM before "
                "timing; in-HBM lookup/stitching, conversation prefill, and generation "
                "are timed."
                if args.mode == "combination-full-hit"
                else "Dense timing includes complete prompt prefill and generation."
            )
        ),
        "implementation_note": (
            "The compact resource-cache layout stores resource K/V only for selected "
            "layers, KV groups, and semantic token positions. Context-only and "
            "context-plus-resource head patterns are evaluated separately."
            if getattr(args, "resolved_resource_cache_layout", None) == "compact"
            else (
                "The optional compact path removes KV columns blocked for every current "
                "query, but begins from a fully materialized resource cache."
                if getattr(args, "compact_masked_attention", False)
                else "Structural and semantic policies use additive attention masks over "
                "a fully materialized resource cache."
            )
        ),
        "compact_masked_attention": bool(
            getattr(args, "compact_masked_attention", False)
        ),
        "resource_cache_layout": getattr(args, "resolved_resource_cache_layout", None),
    }


def make_results_payload(
    args: argparse.Namespace,
    config_path: Path,
    records: list[dict[str, Any]],
    *,
    completed: bool,
    interrupted: bool = False,
) -> dict[str, Any]:
    return {
        **_base_payload(
            args,
            config_path,
            records,
            completed=completed,
            interrupted=interrupted,
        ),
        "requests": records,
    }


def make_summary_payload(
    args: argparse.Namespace,
    config_path: Path,
    records: list[dict[str, Any]],
    *,
    completed: bool,
    interrupted: bool = False,
) -> dict[str, Any]:
    ttft = [float(row["ttft_s"]) for row in records]
    tpot = [float(row["tpot_s"]) for row in records if row.get("tpot_s") is not None]
    ttft_theory = [
        float(row["ttft_theory_s"])
        for row in records
        if row.get("ttft_theory_s") is not None
    ]
    tpot_theory = [
        float(row["tpot_theory_s"])
        for row in records
        if row.get("tpot_theory_s") is not None
    ]
    summary = {
        "ttft_s": _summary(ttft),
        "tpot_s": _summary(tpot),
        "ttft_theory_s": _summary(ttft_theory),
        "tpot_theory_s": _summary(tpot_theory),
    }
    for metric in (
        "cache_compose_s",
        "split_attn_overhead_s",
        "decode_split_attn_overhead_s",
        "decode_split_attn_overhead_per_token_s",
        "prefill_split_attn_s",
        "prefill_sdpa_kernel_s",
        "prefill_ideal_compact_sdpa_s",
        "decode_split_attn_s",
        "decode_sdpa_kernel_s",
        "decode_ideal_compact_sdpa_s",
        "prefill_qk_retention",
        "decode_qk_retention",
        "logical_full_resource_kv_bytes",
        "logical_active_resource_kv_bytes",
        "logical_active_resource_kv_retention",
        "staged_resource_kv_bytes",
        "staged_combination_kv_bytes",
        "staged_system_kv_bytes",
        "staged_total_cache_kv_bytes",
        "hbm_allocated_before_timing_bytes",
        "hbm_peak_allocated_bytes",
        "hbm_peak_delta_bytes",
    ):
        values = [
            float(row[metric])
            for row in records
            if row.get(metric) is not None
        ]
        if values:
            summary[metric] = _summary(values)
    return {
        **_base_payload(
            args,
            config_path,
            records,
            completed=completed,
            interrupted=interrupted,
        ),
        "summary": summary,
    }


def default_summary_path(results_path: Path) -> Path:
    results_path = Path(results_path)
    suffix = results_path.suffix or ".json"
    stem = results_path.stem if results_path.suffix else results_path.name
    return results_path.with_name(f"{stem}_summary{suffix}")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Replace a result JSON atomically so interruption cannot leave partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_checkpoint(
    results_path: Path,
    summary_path: Path,
    args: argparse.Namespace,
    config_path: Path,
    records: list[dict[str, Any]],
    *,
    completed: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    results = make_results_payload(
        args, config_path, records, completed=completed, interrupted=False
    )
    summary = make_summary_payload(
        args, config_path, records, completed=completed, interrupted=False
    )
    results["summary_file"] = str(summary_path)
    summary["results_file"] = str(results_path)
    write_json_atomic(results_path, results)
    write_json_atomic(summary_path, summary)
    return results, summary


def run(args: argparse.Namespace) -> Path:
    if args.max_requests <= 0:
        raise ValueError("--max-requests must be positive")
    if args.warmup_requests < 0:
        raise ValueError("--warmup-requests cannot be negative")
    if args.max_new_tokens < 2:
        raise ValueError("--max-new-tokens must be at least 2 to measure TPOT")
    device = torch.device(args.device)
    model, tokenizer, config_path, config = load_model(
        args.checkpoint, args.capsule_config, args.dtype, args.device
    )
    if args.compact_masked_attention:
        if args.mode != "full-hit":
            raise ValueError(
                "--compact-masked-attention is supported only with --mode full-hit."
            )
        total_layers = int(model.config.num_hidden_layers)
        total_groups = int(model.config.num_key_value_heads)
        has_structural_reduction = (
            len(_selected_layer_ids(config, total_layers)) < total_layers
            or len(_selected_group_ids(config, total_groups)) < total_groups
        )
        if not has_structural_reduction and not semantic_pruning_enabled(config):
            raise ValueError(
                "--compact-masked-attention cannot remove any resource KV for this "
                "configuration. Omit the flag for the resource-wise full-cache "
                "baseline; use it only with structural routing or semantic pruning."
            )
        model.config.capsule_compact_masked_attention = True
    data_path = _resolve_file(args.data)
    args.resolved_data_path = str(data_path)
    rows = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array: {data_path}")
    fingerprint = config_fingerprint(args.checkpoint, config_path, args.dtype)
    manifest = None
    cache_root = None
    if args.mode in {"full-hit", "combination-full-hit"}:
        if not args.manifest:
            raise ValueError(f"--manifest is required in {args.mode} mode.")
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cache_root = manifest_path.parent
        expected_schema = (
            "reroute_resource_kv_cache_v3"
            if args.mode == "full-hit"
            else "reroute_combination_kv_cache_v2"
        )
        if manifest.get("schema_version") != expected_schema:
            raise ValueError(
                f"Expected manifest schema {expected_schema!r}; found "
                f"{manifest.get('schema_version')!r}. Rebuild the cache."
            )
        if manifest.get("data_sha256") != file_sha256(data_path):
            raise ValueError(
                "Cache manifest dataset hash does not match --data; rebuild or "
                "select the matching manifest."
            )
        if int(manifest.get("num_samples", -1)) != len(rows):
            raise ValueError("Cache manifest sample count does not match --data.")
        if manifest.get("fingerprint") != fingerprint:
            raise ValueError("Cache manifest fingerprint does not match checkpoint/config/dtype.")
        expected_unit = "resource" if args.mode == "full-hit" else "combination"
        if manifest.get("cache_unit") != expected_unit:
            raise ValueError(
                f"{args.mode} requires a {expected_unit!r} cache manifest; "
                f"found {manifest.get('cache_unit')!r}."
            )
        resolved_layout = (
            manifest.get("resource_cache_layout", "full")
            if expected_unit == "resource"
            else "full"
        )
        if (
            args.resource_cache_layout != "auto"
            and args.resource_cache_layout != resolved_layout
        ):
            raise ValueError(
                f"Requested resource-cache layout {args.resource_cache_layout!r}, "
                f"but manifest contains {resolved_layout!r}."
            )
        args.resolved_resource_cache_layout = resolved_layout
        if resolved_layout == "compact" and args.compact_masked_attention:
            raise ValueError(
                "A compact resource-cache manifest already enables split compact "
                "attention; do not also pass --compact-masked-attention."
            )
        if args.mode == "combination-full-hit" and not bool(
            manifest.get("system_cache_separated", False)
        ):
            raise ValueError(
                "combination-full-hit requires a v2 manifest with a separately "
                "stored system cache; rebuild the combination cache."
            )
        manifest_samples = {
            int(item["sample_index"]): item for item in manifest.get("samples", [])
        }
    else:
        manifest_samples = {}
        if bool(
            getattr(
                getattr(config, "position", None), "per_tool_local_positions", False
            )
        ):
            print(
                "Dense mode ignores resource cache even though local resource positions are enabled."
            )

    output = Path(args.output).expanduser().resolve()
    summary_output = (
        Path(args.summary_output).expanduser().resolve()
        if args.summary_output
        else default_summary_path(output)
    )
    records: list[dict[str, Any]] = []
    write_checkpoint(
        output,
        summary_output,
        args,
        config_path,
        records,
        completed=False,
    )
    target = args.warmup_requests + args.max_requests
    work_items: list[tuple[int, dict[str, Any], int, list[dict[str, Any]]]] = []
    for sample_index, row in enumerate(rows):
        for turn_index, history in iter_generation_prefixes(row.get("conversations") or []):
            work_items.append((sample_index, row, turn_index, history))
    if not work_items:
        raise ValueError("No assistant/function generation turns were found in --data.")

    scheduled_requests = (
        work_items[index % len(work_items)] for index in range(target)
    )
    for processed, (sample_index, row, turn_index, history) in enumerate(
        scheduled_requests
    ):
        with torch.inference_mode():
            layout = _prepare_layout(row, history, tokenizer, config)
            full_ids = torch.tensor([layout["input_ids"]], dtype=torch.long, device=device)
            if args.mode == "dense":
                tb, ptb, unmask = _original_mask_tensors(layout, device)
                generated, metrics = greedy_timed_generation(
                    model,
                    first_input_ids=full_ids,
                    max_new_tokens=args.max_new_tokens,
                    device=device,
                    tool_boundaries=tb,
                    per_tool_boundaries=ptb,
                    per_tool_unmask_spans=unmask,
                    benchmark_mode="dense",
                )
            elif args.mode == "full-hit":
                assert manifest is not None and cache_root is not None
                systems = manifest["systems"]
                resources = manifest["resources"]
                sample_meta = manifest_samples.get(sample_index)
                if sample_meta is None:
                    raise KeyError(f"No cache manifest entry for sample {sample_index}")
                sys_meta = systems.get(sample_meta["system_key"])
                if sys_meta is None:
                    raise KeyError(f"System cache miss for sample {sample_index}")
                resource_keys = sample_meta["resource_keys"]
                resource_meta = [resources.get(key) for key in resource_keys]
                if any(item is None for item in resource_meta):
                    missing = [
                        key for key, item in zip(resource_keys, resource_meta) if item is None
                    ]
                    raise KeyError(f"Resource cache miss in full-hit mode: {missing[:3]}")

                # HBM staging is deliberately outside the full-hit timer.
                system_blob = _load_blob(cache_root, sys_meta["file"], device)
                resource_blobs = [
                    _load_blob(cache_root, item["file"], device) for item in resource_meta
                ]
                system_cache = system_blob["past_key_values"]
                system_len = int(system_cache[0][0].shape[2])
                compact_layout = args.resolved_resource_cache_layout == "compact"
                resource_lengths = [
                    int(blob.get("kv_length", item.get("kv_length", 0)))
                    for blob, item in zip(resource_blobs, resource_meta)
                ]
                total_resources = sum(resource_lengths)
                ptb = torch.full(
                    (1, len(resource_lengths), 2), -1, dtype=torch.long, device=device
                )
                cursor = system_len
                for index, length in enumerate(resource_lengths):
                    ptb[0, index] = torch.tensor([cursor, cursor + length], device=device)
                    cursor += length
                tb = torch.tensor(
                    [[system_len, system_len + total_resources]],
                    dtype=torch.long,
                    device=device,
                )
                suffix = full_ids[:, layout["tools_end"] :]
                if compact_layout:
                    active_hbm = {
                        layout_key: blob["active_resource_past_key_values"]
                        for layout_key, blob in zip(resource_keys, resource_blobs)
                    }

                    def compose_active_from_hbm(
                        cache=active_hbm,
                        requested=tuple(resource_keys),
                    ):
                        return stitch_active_resource_caches(
                            [cache[key] for key in requested]
                        )

                    generated, metrics = greedy_timed_generation(
                        model,
                        first_input_ids=suffix,
                        max_new_tokens=args.max_new_tokens,
                        device=device,
                        past_key_values=system_cache,
                        compose_active_resource_caches=compose_active_from_hbm,
                        logical_position_start=system_len,
                        benchmark_mode="full-hit",
                        compact_layout=True,
                    )
                else:
                    packed_unmask = _packed_unmask(resource_blobs, system_len, device)
                    capsule_indices = _packed_capsule_indices(
                        system_len, resource_blobs, device
                    )
                    hbm_cache = {
                        layout_key: blob["past_key_values"]
                        for layout_key, blob in zip(resource_keys, resource_blobs)
                    }
                    hbm_cache[sample_meta["system_key"]] = system_cache

                    def compose_from_hbm(
                        cache=hbm_cache,
                        system_key=sample_meta["system_key"],
                        requested=tuple(resource_keys),
                    ):
                        return stitch_caches(
                            [cache[system_key]] + [cache[key] for key in requested]
                        )

                    generated, metrics = greedy_timed_generation(
                        model,
                        first_input_ids=suffix,
                        max_new_tokens=args.max_new_tokens,
                        device=device,
                        tool_boundaries=tb,
                        per_tool_boundaries=ptb,
                        per_tool_unmask_spans=packed_unmask,
                        capsule_indices=capsule_indices,
                        compose_caches=compose_from_hbm,
                        logical_position_start=system_len,
                        benchmark_mode="full-hit",
                        compact_masked_attention=bool(args.compact_masked_attention),
                    )
                metrics["staged_system_kv_bytes"] = cache_nbytes(system_cache)
                full_resource_kv_bytes = (
                    2
                    * len(system_cache)
                    * int(system_cache[0][0].shape[1])
                    * sum(resource_lengths)
                    * int(system_cache[0][0].shape[-1])
                    * int(system_cache[0][0].element_size())
                )
                metrics["logical_full_resource_kv_bytes"] = full_resource_kv_bytes
                if compact_layout:
                    metrics["staged_resource_kv_bytes"] = sum(
                        active_resource_cache_nbytes(
                            blob["active_resource_past_key_values"]
                        )
                        for blob in resource_blobs
                    )
                    metrics["logical_active_resource_kv_bytes"] = metrics[
                        "staged_resource_kv_bytes"
                    ]
                else:
                    metrics["staged_resource_kv_bytes"] = sum(
                        cache_nbytes(blob["past_key_values"]) for blob in resource_blobs
                    )
                    metrics["logical_active_resource_kv_bytes"] = (
                        logical_active_resource_nbytes(resource_blobs, config)
                    )
                metrics["staged_total_cache_kv_bytes"] = (
                    metrics["staged_system_kv_bytes"]
                    + metrics["staged_resource_kv_bytes"]
                )
                metrics["logical_active_resource_kv_retention"] = (
                    metrics["logical_active_resource_kv_bytes"]
                    / full_resource_kv_bytes
                    if full_resource_kv_bytes
                    else 0.0
                )
            else:
                assert manifest is not None and cache_root is not None
                sample_meta = manifest_samples.get(sample_index)
                if sample_meta is None:
                    raise KeyError(f"No cache manifest entry for sample {sample_index}")
                system_key = sample_meta["system_key"]
                system_meta = manifest["systems"].get(system_key)
                if system_meta is None:
                    raise KeyError(
                        f"System cache miss in combination-full-hit mode: {system_key}"
                    )
                combination_key = sample_meta["combination_key"]
                combination_meta = manifest["combinations"].get(combination_key)
                if combination_meta is None:
                    raise KeyError(
                        "Combination cache miss in combination-full-hit mode: "
                        f"{combination_key}"
                    )

                # System and exact combination KV are staged outside the timer.
                system_blob = _load_blob(cache_root, system_meta["file"], device)
                combination_blob = _load_blob(
                    cache_root, combination_meta["file"], device
                )
                system_cache = system_blob["past_key_values"]
                combination_cache = combination_blob["past_key_values"]
                prefix_len = int(system_cache[0][0].shape[2]) + int(
                    combination_cache[0][0].shape[2]
                )
                suffix = full_ids[:, layout["tools_end"] :]
                hbm_cache = {
                    system_key: system_cache,
                    combination_key: combination_cache,
                }

                def lookup_combination(
                    cache=hbm_cache,
                    sys_key=system_key,
                    combo_key=combination_key,
                ):
                    # Use the same in-timer two-part stitching boundary as the
                    # resource-wise baseline.
                    return stitch_caches([cache[sys_key], cache[combo_key]])

                generated, metrics = greedy_timed_generation(
                    model,
                    first_input_ids=suffix,
                    max_new_tokens=args.max_new_tokens,
                    device=device,
                    compose_caches=lookup_combination,
                    logical_position_start=prefix_len,
                    benchmark_mode="combination-full-hit",
                )
                metrics["staged_system_kv_bytes"] = cache_nbytes(system_cache)
                metrics["staged_combination_kv_bytes"] = cache_nbytes(
                    combination_cache
                )
                metrics["staged_total_cache_kv_bytes"] = (
                    metrics["staged_system_kv_bytes"]
                    + metrics["staged_combination_kv_bytes"]
                )

            if processed >= args.warmup_requests:
                records.append(
                    {
                        "sample_index": sample_index,
                        "turn_index": turn_index,
                        "input_tokens": len(layout["input_ids"]),
                        "generated_tokens": generated,
                        **metrics,
                    }
                )
                write_checkpoint(
                    output,
                    summary_output,
                    args,
                    config_path,
                    records,
                    completed=False,
                )

    if len(records) != args.max_requests:
        raise RuntimeError(
            f"Expected {args.max_requests} measured requests after warmup, "
            f"but collected {len(records)}."
        )

    _results, summary = write_checkpoint(
        output,
        summary_output,
        args,
        config_path,
        records,
        completed=True,
    )
    print(f"Wrote results: {output}")
    print(f"Wrote summary: {summary_output}")
    print(f"TTFT mean: {summary['summary']['ttft_s']['mean']}")
    print(f"TTFT theory mean: {summary['summary']['ttft_theory_s']['mean']}")
    print(f"TPOT mean: {summary['summary']['tpot_s']['mean']}")
    print(f"TPOT theory mean: {summary['summary']['tpot_theory_s']['mean']}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("dense", "full-hit", "combination-full-hit"),
        default="full-hit",
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--capsule-config", required=True)
    parser.add_argument("--manifest")
    parser.add_argument(
        "--resource-cache-layout",
        choices=("auto", "full", "compact"),
        default="full",
        help="Require a full (Option A) or compact (Option B) resource-cache manifest.",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-requests", type=int, default=100)
    parser.add_argument("--warmup-requests", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--compact-masked-attention",
        action="store_true",
        help=(
            "Physically omit KV columns blocked for every current query in each "
            "layer/head mask pattern. Intended for structural/semantic full-hit runs."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--summary-output",
        help="Summary JSON path; defaults to <output_stem>_summary.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
