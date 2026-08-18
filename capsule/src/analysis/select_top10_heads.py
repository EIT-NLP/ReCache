#!/usr/bin/env python3
"""Select GQA-compatible head groups with the Top-10 layer set fixed."""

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
if str(CAPSULE_ROOT) not in sys.path:
    sys.path.insert(0, str(CAPSULE_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.args import ModelArgs  # noqa: E402
from src import get_model_and_tokenizer  # noqa: E402
from src.trainer import CapsuleTrainer  # noqa: E402
from utils.data_conversion.sharegpt import ShareGPTDataCollator  # noqa: E402

TOP10_UNCOMPRESSED_LAYERS = [33, 22, 34, 31, 24, 29, 27, 32, 26, 20]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--capsule_config_path", required=True)
    p.add_argument("--data_path", default="dataset/dataset_v1/test_seen/test_seen_360.json")
    p.add_argument("--output_path", default="capsule/analysis/grouped_head_loo.json")
    p.add_argument("--max_samples", type=int, default=120)
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--group_size", type=int, default=None)
    p.add_argument("--candidate_groups", default=None, help="comma-separated group ids")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attn_impl", default="sdpa")
    p.add_argument(
        "--target",
        choices=["supervised", "after_tools", "tool_name"],
        default="supervised",
    )
    p.add_argument(
        "--mode",
        choices=["leave_one_out", "leave_one_in"],
        default="leave_one_out",
        help=(
            "leave_one_out: baseline restores every head group and probes one "
            "strict group. leave_one_in: baseline keeps every head strict and "
            "probes one restored group."
        ),
    )
    p.add_argument("--progress_every", type=int, default=1)
    return p.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        data = json.loads(text)
    else:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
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
        if obj is None:
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            setattr(cfg, "capsule_position_enable_compression", True)
            setattr(cfg, "capsule_compression_layers", "all")
            setattr(cfg, "capsule_compression_heads", "all")
            # Restore selected heads only inside the trained Top-10 layer set.
            setattr(
                cfg,
                "capsule_layerwise_uncompressed_layers",
                TOP10_UNCOMPRESSED_LAYERS,
            )
            setattr(cfg, "capsule_layerwise_head_keep_heads", heads)
        mask_generator = getattr(obj, "mask_generator", None)
        if mask_generator is not None:
            mask_generator.enable_compression = True


def build_model_args(args: argparse.Namespace) -> ModelArgs:
    return ModelArgs(
        model_name_or_path=args.checkpoint,
        enable_capsule=True,
        capsule_config_path=args.capsule_config_path,
        attn_impl=args.attn_impl,
        dtype=args.dtype,
    )


def nll_from_outputs(outputs: Any, labels: torch.Tensor, target: str) -> tuple[torch.Tensor, int]:
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    valid = shift_labels != -100
    if target == "after_tools":
        # Keep the hook for compatibility; current default is supervised.
        valid = valid
    if not bool(valid.any().item()):
        return torch.tensor(0.0, device=logits.device), 0
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    gather_labels = shift_labels.clamp_min(0)
    token_nll = -log_probs.gather(-1, gather_labels.unsqueeze(-1)).squeeze(-1)
    return token_nll[valid].sum(), int(valid.sum().item())


def keep_only_tool_name_labels(
    inputs: dict[str, Any],
    tokenizer: Any,
) -> int:
    """Restrict the loss labels without changing model attention visibility."""
    masker = object.__new__(CapsuleTrainer)
    masker.processing_class = tokenizer
    labels = inputs["labels"]
    mask = masker._get_tool_name_mask(inputs["input_ids"], labels)
    labels = labels.clone()
    labels[~mask | (labels == -100)] = -100
    inputs["labels"] = labels
    return int((labels != -100).sum().item())


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model_args = build_model_args(args)
    model, tokenizer = get_model_and_tokenizer(model_args)
    model.to(device)
    model.eval()

    num_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_heads))
    group_size = args.group_size or max(1, num_heads // num_kv_heads)
    num_groups = num_heads // group_size
    candidate_groups = parse_int_list(args.candidate_groups) or list(range(num_groups))
    bad = [g for g in candidate_groups if g < 0 or g >= num_groups]
    if bad:
        raise ValueError(f"candidate group(s) out of range: {bad}; num_groups={num_groups}")

    records = load_records(Path(args.data_path))[: args.max_samples]
    collator = ShareGPTDataCollator(
        tokenizer=tokenizer,
        max_length=args.max_length,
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

    all_groups = list(range(num_groups))
    all_heads = groups_to_heads(all_groups, group_size)
    group_sum = torch.zeros(num_groups, dtype=torch.float64)
    group_count = torch.zeros(num_groups, dtype=torch.long)
    group_token_count = torch.zeros(num_groups, dtype=torch.float64)
    baseline_sum = torch.zeros(num_groups, dtype=torch.float64)
    ablated_sum = torch.zeros(num_groups, dtype=torch.float64)
    skipped: dict[str, int] = defaultdict(int)
    sample_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for idx, rec in enumerate(records):
            try:
                batch = collator([rec], return_tensors="pt")
            except Exception:
                skipped["collator_error"] += 1
                continue
            labels = batch.get("labels")
            if labels is None:
                skipped["no_labels"] += 1
                continue
            inputs = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    inputs[key] = value.to(device)
                else:
                    inputs[key] = value

            if args.target == "tool_name":
                target_tokens = keep_only_tool_name_labels(inputs, tokenizer)
                if target_tokens == 0:
                    skipped["no_tool_name_tokens"] += 1
                    continue

            baseline_heads = [] if args.mode == "leave_one_in" else all_heads
            set_keep_heads(model, baseline_heads)
            base_outputs = model(**inputs)
            base_nll, base_tokens = nll_from_outputs(base_outputs, inputs["labels"], args.target)
            if base_tokens == 0:
                skipped["no_valid_tokens"] += 1
                continue

            row = {"sample_index": idx, "baseline_nll": float(base_nll.item() / base_tokens)}
            for g in candidate_groups:
                if args.mode == "leave_one_in":
                    keep_groups = [g]
                else:
                    keep_groups = [x for x in all_groups if x != g]
                set_keep_heads(model, groups_to_heads(keep_groups, group_size))
                ab_outputs = model(**inputs)
                ab_nll, ab_tokens = nll_from_outputs(ab_outputs, inputs["labels"], args.target)
                if ab_tokens == 0:
                    continue
                if args.mode == "leave_one_in":
                    delta = (base_nll / base_tokens) - (ab_nll / ab_tokens)
                else:
                    delta = (ab_nll / ab_tokens) - (base_nll / base_tokens)
                group_sum[g] += float(delta.item()) * base_tokens
                group_count[g] += 1
                group_token_count[g] += base_tokens
                baseline_sum[g] += float((base_nll / base_tokens).item()) * base_tokens
                ablated_sum[g] += float((ab_nll / ab_tokens).item()) * base_tokens
                row[f"group_{g}_delta"] = float(delta.item())
            sample_rows.append(row)
            if args.progress_every > 0 and (len(sample_rows) % args.progress_every == 0):
                print(f"scored {len(sample_rows)} samples", flush=True)

    rows = []
    for g in candidate_groups:
        if group_count[g].item() == 0:
            continue
        rows.append(
            {
                "group": g,
                "heads": group_to_heads(g, group_size),
                "score": float(group_sum[g].item() / group_token_count[g].item()),
                "delta_nll": float(group_sum[g].item() / group_token_count[g].item()),
                "baseline_nll": float(baseline_sum[g].item() / group_token_count[g].item()),
                "ablated_nll": float(ablated_sum[g].item() / group_token_count[g].item()),
                "num_samples": int(group_count[g].item()),
                "num_target_tokens": int(group_token_count[g].item()),
            }
        )
    ranked = sorted(rows, key=lambda r: r["score"], reverse=True)
    result = {
        "method": "top10_layer_fixed_grouped_head_loss_ablation",
        "checkpoint": args.checkpoint,
        "capsule_config_path": args.capsule_config_path,
        "data_path": args.data_path,
        "target": args.target,
        "mode": args.mode,
        "max_samples": args.max_samples,
        "scored_samples": len(sample_rows),
        "skipped": dict(skipped),
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "group_size": group_size,
        "num_groups": num_groups,
        "candidate_groups": candidate_groups,
        "fixed_uncompressed_layers": TOP10_UNCOMPRESSED_LAYERS,
        "ranked_groups": ranked,
        "sample_rows": sample_rows,
    }
    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "output_path": str(out),
                "scored_samples": result["scored_samples"],
                "top_ranked": ranked[:5],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
