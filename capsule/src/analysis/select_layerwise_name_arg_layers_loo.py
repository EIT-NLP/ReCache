#!/usr/bin/env python3
"""Select layerwise name/argument keep layers with leave-one-out ablation."""

from __future__ import annotations

import argparse
import json
import math
import os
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
from utils.data_conversion.sharegpt import ShareGPTDataCollator  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="capsule/data/outputs/17b/config_214_last1_top20_17b/checkpoint-154")
    p.add_argument("--data_path", default="dataset/test_360.json")
    p.add_argument("--output_path", default="capsule/analysis/layerwise_name_arg_loo_checkpoint154_test360.json")
    p.add_argument("--max_samples", type=int, default=360)
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--topk_layers", type=int, default=1)
    p.add_argument("--candidate_layers", default=None)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attn_impl", default="sdpa")
    p.add_argument("--target", choices=["supervised", "after_tools"], default="supervised")
    p.add_argument("--progress_every", type=int, default=1)
    return p.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        data = json.loads(text)
    else:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(data, list):
        raise ValueError(f"Expected list/jsonl data from {path}, got {type(data)}")
    return [x for x in data if isinstance(x, dict)]


def parse_candidate_layers(text: str | None, num_layers: int) -> list[int]:
    if not text:
        return list(range(num_layers))
    values = sorted({int(x) for x in text.split(",") if x.strip()})
    bad = [x for x in values if x < 0 or x >= num_layers]
    if bad:
        raise ValueError(f"candidate layer(s) out of range 0..{num_layers - 1}: {bad}")
    return values


def set_name_arg_keep_layers(model: torch.nn.Module, layers: list[int] | str | None) -> None:
    for obj in (model, getattr(model, "model", None)):
        if obj is None:
            continue
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            setattr(cfg, "capsule_layerwise_name_arg_keep_layers", layers)


def make_collator(tokenizer, max_length: int) -> ShareGPTDataCollator:
    return ShareGPTDataCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        label_pad_token_id=-100,
        return_tensors="pt",
        print_examples=False,
        compress_tool_names=False,
        compress_arg_names=False,
        compress_sl_tokens=True,
        salient_tokens_json_path=None,
        salient_positions_json_path="capsule/configs/topk_pos/top20_pos_10000_17b.json",
        salient_position_window_frac=0.005,
        existing_token_position="last_token",
    )


def batch_to_inputs(batch: dict[str, Any], device: torch.device, target: str) -> dict[str, Any]:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    labels = batch["labels"].to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    if target == "after_tools":
        labels = input_ids.clone()
        tb = batch.get("tool_boundaries")
        if tb is not None:
            end = int(tb.reshape(-1)[1].item())
            labels[:, : min(end, labels.shape[1])] = -100

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "tool_boundaries": batch.get("tool_boundaries"),
        "per_tool_boundaries": batch.get("per_tool_boundaries"),
        "per_tool_unmask_spans": batch.get("per_tool_unmask_spans"),
    }
    for key in ("tool_boundaries", "per_tool_boundaries", "per_tool_unmask_spans"):
        if out[key] is not None:
            out[key] = out[key].to(device)
    return out


def valid_label_count(labels: torch.Tensor) -> int:
    return int((labels != -100).sum().detach().cpu().item())


@torch.no_grad()
def forward_loss(model: torch.nn.Module, inputs: dict[str, Any]) -> float:
    outputs = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        tool_boundaries=inputs["tool_boundaries"],
        per_tool_boundaries=inputs["per_tool_boundaries"],
        per_tool_unmask_spans=inputs["per_tool_unmask_spans"],
        labels=inputs["labels"],
        use_cache=False,
        return_dict=True,
    )
    loss = outputs.loss.detach().float()
    if not torch.isfinite(loss):
        return float("nan")
    return float(loss.item())


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model_args = ModelArgs(
        model_name_or_path=args.checkpoint,
        padding_side="right",
        dtype=args.dtype,
        attn_impl=args.attn_impl,
        enable_capsule=True,
    )
    model, tokenizer = get_model_and_tokenizer(model_args, device=device, evaluation_mode=True)
    model.to(device)
    model.eval()

    num_layers = int(model.config.num_hidden_layers)
    candidate_layers = parse_candidate_layers(args.candidate_layers, num_layers)
    all_layers = list(range(num_layers))
    collator = make_collator(tokenizer, args.max_length)
    records = load_records(Path(args.data_path))[: args.max_samples]

    layer_delta_sum = torch.zeros(num_layers, dtype=torch.float64)
    layer_count = torch.zeros(num_layers, dtype=torch.float64)
    baseline_sum = torch.zeros(num_layers, dtype=torch.float64)
    ablated_sum = torch.zeros(num_layers, dtype=torch.float64)
    skipped: dict[str, int] = defaultdict(int)
    sample_rows: list[dict[str, Any]] = []

    for sample_idx, record in enumerate(records):
        try:
            batch = collator([record], return_tensors="pt")
            inputs = batch_to_inputs(batch, device, args.target)
        except Exception as exc:
            skipped[f"collator_error:{type(exc).__name__}"] += 1
            continue

        n_labels = valid_label_count(inputs["labels"])
        if n_labels <= 0:
            skipped["no_target_labels"] += 1
            continue
        if inputs["per_tool_unmask_spans"] is None or int(inputs["per_tool_unmask_spans"].numel()) == 0:
            skipped["no_unmask_spans"] += 1
            continue

        set_name_arg_keep_layers(model, "all")
        baseline = forward_loss(model, inputs)
        if math.isnan(baseline):
            skipped["nan_baseline"] += 1
            continue

        sample_deltas: dict[str, float] = {}
        for layer_idx in candidate_layers:
            kept_layers = [x for x in all_layers if x != layer_idx]
            set_name_arg_keep_layers(model, kept_layers)
            ablated = forward_loss(model, inputs)
            if math.isnan(ablated):
                skipped[f"nan_layer_{layer_idx}"] += 1
                continue
            delta = ablated - baseline
            layer_delta_sum[layer_idx] += delta
            layer_count[layer_idx] += 1
            baseline_sum[layer_idx] += baseline
            ablated_sum[layer_idx] += ablated
            sample_deltas[str(layer_idx)] = delta

        sample_rows.append(
            {
                "sample_index": sample_idx,
                "num_labels": n_labels,
                "seq_len": int(inputs["input_ids"].shape[1]),
                "baseline_nll": baseline,
                "deltas": sample_deltas,
            }
        )
        if args.progress_every > 0 and (len(sample_rows) % args.progress_every == 0):
            best_so_far = sorted(
                [
                    (i, float((layer_delta_sum[i] / layer_count[i]).item()))
                    for i in candidate_layers
                    if layer_count[i].item() > 0
                ],
                key=lambda x: x[1],
                reverse=True,
            )[:5]
            print(
                f"[{sample_idx + 1}/{len(records)}] scored={len(sample_rows)} "
                f"baseline={baseline:.6f} top_so_far={best_so_far}",
                flush=True,
            )

    set_name_arg_keep_layers(model, None)

    layer_scores = []
    for i in range(num_layers):
        if layer_count[i].item() == 0:
            row = {
                "layer": i,
                "score": None,
                "delta_nll": None,
                "baseline_nll": None,
                "ablated_nll": None,
                "num_samples": 0,
            }
        else:
            score = float((layer_delta_sum[i] / layer_count[i]).item())
            row = {
                "layer": i,
                "score": score,
                "delta_nll": score,
                "baseline_nll": float((baseline_sum[i] / layer_count[i]).item()),
                "ablated_nll": float((ablated_sum[i] / layer_count[i]).item()),
                "num_samples": int(layer_count[i].item()),
            }
        layer_scores.append(row)

    ranked = sorted([r for r in layer_scores if r["score"] is not None], key=lambda r: r["score"], reverse=True)
    important_layers = sorted(int(r["layer"]) for r in ranked[: args.topk_layers])
    result = {
        "method": "leave_one_out_name_arg_keep_layers",
        "checkpoint": args.checkpoint,
        "data_path": args.data_path,
        "target": args.target,
        "max_samples": args.max_samples,
        "scored_samples": len(sample_rows),
        "skipped": dict(skipped),
        "num_layers": num_layers,
        "candidate_layers": candidate_layers,
        "topk_layers": args.topk_layers,
        "important_layers": important_layers,
        "ranked_layers": ranked,
        "layer_scores": layer_scores,
        "sample_rows": sample_rows,
        "config_patch": {"layerwise_name_arg_keep_layers": important_layers},
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output_path": str(output_path),
                "scored_samples": len(sample_rows),
                "skipped": dict(skipped),
                "important_layers": important_layers,
                "top_ranked": ranked[:10],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
