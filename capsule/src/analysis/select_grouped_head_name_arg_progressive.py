#!/usr/bin/env python3
"""Grouped head selection using tool-name + tool-argument token NLL."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
CAPSULE_ROOT = REPO_ROOT / "capsule"
for p in (CAPSULE_ROOT, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from configs.args import ModelArgs
from src import get_model_and_tokenizer
from src.trainer import CapsuleTrainer
from utils.data_conversion.sharegpt import ShareGPTDataCollator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--capsule_config_path", required=True)
    p.add_argument("--data_path", default="dataset/dataset_v1/train/train_49424.json")
    p.add_argument("--output_path", default="capsule/analysis/selection_runs/qwen3_4b_name_arg_head_progressive_500/head_loo.json")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--group_size", type=int, default=None)
    p.add_argument("--candidate_groups", default=None)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attn_impl", default="sdpa")
    p.add_argument("--mode", choices=["leave_one_in", "leave_one_out"], default="leave_one_in")
    p.add_argument("--topk_groups", type=int, default=5)
    p.add_argument("--snapshot_every", type=int, default=100)
    p.add_argument("--progress_every", type=int, default=10)
    return p.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    data = json.loads(text) if stripped.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(data, list):
        raise ValueError(f"Expected list/jsonl from {path}")
    return [x for x in data if isinstance(x, dict)]


def parse_int_list(text: str | None) -> list[int] | None:
    if not text:
        return None
    return sorted({int(x) for x in text.split(",") if x.strip()})


def group_to_heads(group_id: int, group_size: int) -> list[int]:
    start = group_id * group_size
    return list(range(start, start + group_size))


def groups_to_heads(groups: list[int], group_size: int) -> list[int]:
    heads: list[int] = []
    for g in groups:
        heads.extend(group_to_heads(g, group_size))
    return sorted(heads)


def set_keep_heads(model: torch.nn.Module, heads: list[int] | str | None) -> None:
    seen = set()
    objects = [model, getattr(model, "model", None)]
    objects.extend(module for module in model.modules())
    for obj in objects:
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            setattr(cfg, "capsule_position_enable_compression", True)
            setattr(cfg, "capsule_compression_layers", "all")
            setattr(cfg, "capsule_compression_heads", "all")
            # Head keep only affects the layerwise keep path. Selected heads use
            # the config_11/uncompressed mask; the other heads stay strict.
            setattr(cfg, "capsule_layerwise_uncompressed_layers", "all")
            setattr(cfg, "capsule_layerwise_head_keep_heads", heads)
        mask_generator = getattr(obj, "mask_generator", None)
        if mask_generator is not None:
            mask_generator.enable_compression = True


def make_collator(tokenizer: Any, max_length: int) -> ShareGPTDataCollator:
    return ShareGPTDataCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        label_pad_token_id=-100,
        return_tensors="pt",
        print_examples=False,
        compress_tool_names=True,
        compress_arg_names=True,
        compress_sl_tokens=False,
        salient_tokens_json_path=None,
        salient_positions_json_path=None,
        salient_position_window_frac=0.0,
        existing_token_position="none",
    )


def keep_only_tool_name_arg_labels(inputs: dict[str, Any], tokenizer: Any) -> int:
    masker = object.__new__(CapsuleTrainer)
    masker.processing_class = tokenizer
    labels = inputs["labels"]
    name_mask = masker._get_tool_name_mask(inputs["input_ids"], labels)
    arg_mask = masker._get_tool_arguments_mask(inputs["input_ids"], labels)
    keep = (name_mask | arg_mask) & (labels != -100)
    new_labels = torch.full_like(labels, -100)
    new_labels[keep] = labels[keep]
    inputs["labels"] = new_labels
    return int(keep.sum().detach().cpu().item())


def batch_to_inputs(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return out


@torch.no_grad()
def forward_nll(model: torch.nn.Module, inputs: dict[str, Any]) -> tuple[float, int]:
    out = model(**inputs, use_cache=False, return_dict=True)
    logits = out.logits if hasattr(out, "logits") else out[0]
    labels = inputs["labels"]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    valid = shift_labels != -100
    n = int(valid.sum().detach().cpu().item())
    if n == 0:
        return float("nan"), 0
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_nll = -log_probs.gather(-1, shift_labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return float(token_nll[valid].mean().detach().float().item()), n


def build_scores(num_groups: int, group_size: int, delta_sum: torch.Tensor, token_sum: torch.Tensor, count: torch.Tensor, baseline_sum: torch.Tensor, probe_sum: torch.Tensor) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for g in range(num_groups):
        if token_sum[g].item() == 0:
            row = {"group": g, "heads": group_to_heads(g, group_size), "score": None, "delta_nll": None, "num_samples": 0, "num_target_tokens": 0}
        else:
            denom = float(token_sum[g].item())
            row = {
                "group": g,
                "heads": group_to_heads(g, group_size),
                "score": float(delta_sum[g].item() / denom),
                "delta_nll": float(delta_sum[g].item() / denom),
                "baseline_nll": float(baseline_sum[g].item() / denom),
                "probe_nll": float(probe_sum[g].item() / denom),
                "num_samples": int(count[g].item()),
                "num_target_tokens": int(token_sum[g].item()),
            }
        rows.append(row)
    ranked = sorted([r for r in rows if r["score"] is not None], key=lambda r: r["score"], reverse=True)
    return rows, ranked


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model_args = ModelArgs(model_name_or_path=args.checkpoint, enable_capsule=True, capsule_config_path=args.capsule_config_path, attn_impl=args.attn_impl, dtype=args.dtype)
    model, tokenizer = get_model_and_tokenizer(model_args, device=device, evaluation_mode=True)
    model.to(device)
    model.eval()

    num_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_heads))
    group_size = args.group_size or max(1, num_heads // num_kv_heads)
    num_groups = num_heads // group_size
    all_groups = list(range(num_groups))
    all_heads = groups_to_heads(all_groups, group_size)
    candidate_groups = parse_int_list(args.candidate_groups) or all_groups
    bad = [g for g in candidate_groups if g < 0 or g >= num_groups]
    if bad:
        raise ValueError(f"candidate group(s) out of range: {bad}; num_groups={num_groups}")

    records = load_records(Path(args.data_path))[: args.max_samples]
    collator = make_collator(tokenizer, args.max_length)
    delta_sum = torch.zeros(num_groups, dtype=torch.float64)
    token_sum = torch.zeros(num_groups, dtype=torch.float64)
    count = torch.zeros(num_groups, dtype=torch.long)
    baseline_sum = torch.zeros(num_groups, dtype=torch.float64)
    probe_sum = torch.zeros(num_groups, dtype=torch.float64)
    skipped: dict[str, int] = defaultdict(int)
    sample_rows: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def write_result(final: bool = False) -> None:
        group_scores, ranked = build_scores(num_groups, group_size, delta_sum, token_sum, count, baseline_sum, probe_sum)
        result = {
            "method": "progressive_name_arg_grouped_head_leave_one_in",
            "checkpoint": args.checkpoint,
            "capsule_config_path": args.capsule_config_path,
            "data_path": args.data_path,
            "target": "tool_name+tool_arg",
            "mode": args.mode,
            "max_samples": args.max_samples,
            "scored_samples": len(sample_rows),
            "skipped": dict(skipped),
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "group_size": group_size,
            "num_groups": num_groups,
            "candidate_groups": candidate_groups,
            "topk_groups": args.topk_groups,
            "ranked_groups": ranked,
            "topk_current": [int(r["group"]) for r in ranked[: args.topk_groups]],
            "group_scores": group_scores,
            "snapshots": snapshots,
            "sample_rows": sample_rows,
            "complete": final,
        }
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    with torch.no_grad():
        for sample_idx, record in enumerate(records):
            try:
                batch = collator([record], return_tensors="pt")
                inputs = batch_to_inputs(batch, device)
                n_labels = keep_only_tool_name_arg_labels(inputs, tokenizer)
            except Exception as exc:
                skipped[f"collator_or_mask_error:{type(exc).__name__}"] += 1
                continue
            if n_labels <= 0:
                skipped["no_name_arg_labels"] += 1
                continue

            baseline_heads = [] if args.mode == "leave_one_in" else all_heads
            set_keep_heads(model, baseline_heads)
            baseline, tokens = forward_nll(model, inputs)
            if tokens == 0 or baseline != baseline:
                skipped["bad_baseline"] += 1
                continue

            sample_deltas: dict[str, float] = {}
            for g in candidate_groups:
                keep_groups = [g] if args.mode == "leave_one_in" else [x for x in all_groups if x != g]
                set_keep_heads(model, groups_to_heads(keep_groups, group_size))
                probe, probe_tokens = forward_nll(model, inputs)
                if probe_tokens == 0 or probe != probe:
                    skipped[f"bad_group_{g}"] += 1
                    continue
                delta = baseline - probe if args.mode == "leave_one_in" else probe - baseline
                delta_sum[g] += delta * tokens
                token_sum[g] += tokens
                count[g] += 1
                baseline_sum[g] += baseline * tokens
                probe_sum[g] += probe * tokens
                sample_deltas[str(g)] = float(delta)

            sample_rows.append({"sample_index": sample_idx, "num_labels": n_labels, "seq_len": int(inputs["input_ids"].shape[1]), "baseline_nll": baseline, "deltas": sample_deltas})
            scored = len(sample_rows)
            if args.snapshot_every > 0 and scored % args.snapshot_every == 0:
                _, ranked = build_scores(num_groups, group_size, delta_sum, token_sum, count, baseline_sum, probe_sum)
                snap = {"scored_samples": scored, "sample_index": sample_idx, "topk_groups": [int(r["group"]) for r in ranked[: args.topk_groups]], "top_groups": ranked[: min(8, len(ranked))]}
                snapshots.append(snap)
                write_result(False)
                print(json.dumps({"snapshot": snap}, ensure_ascii=False), flush=True)
            elif args.progress_every > 0 and scored % args.progress_every == 0:
                _, ranked = build_scores(num_groups, group_size, delta_sum, token_sum, count, baseline_sum, probe_sum)
                print(f"[{sample_idx + 1}/{len(records)}] scored={scored} labels={n_labels} baseline={baseline:.6f} top={[(r['group'], round(r['score'], 6)) for r in ranked[:5]]}", flush=True)

    set_keep_heads(model, None)
    write_result(True)
    _, ranked = build_scores(num_groups, group_size, delta_sum, token_sum, count, baseline_sum, probe_sum)
    print(json.dumps({"output_path": str(output_path), "scored_samples": len(sample_rows), "skipped": dict(skipped), "top_groups": ranked[:8]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
