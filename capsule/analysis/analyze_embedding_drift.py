#!/usr/bin/env python3
"""
Per-token embedding drift: cosine similarity between `model.embed_tokens.weight`
in a finetuned checkpoint and a base model.

Run with the project environment, for example:
  conda activate beacon
  python capsule/scripts/analyze_embedding_drift.py \\
    --checkpoint /path/to/checkpoint-2729 \\
    --base-model /path/to/Qwen3-1.7B

If you see ImportError for torch, safetensors, or transformers, install them in
that conda env (e.g. conda install / pip install as appropriate) — this script
does not install packages automatically.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from typing import Any

try:
    import torch
except ImportError:
    print(
        "Missing package: torch. Activate your env (e.g. `conda activate beacon`) "
        "and install PyTorch, then retry.",
        file=sys.stderr,
    )
    raise SystemExit(1)

try:
    from safetensors import safe_open
except ImportError:
    print(
        "Missing package: safetensors. In `conda activate beacon`, run e.g. "
        "`pip install safetensors` (or conda-forge equivalent), then retry.",
        file=sys.stderr,
    )
    raise SystemExit(1)

try:
    from transformers import AutoTokenizer
except ImportError:
    print(
        "Missing package: transformers. In `conda activate beacon`, install "
        "transformers, then retry.",
        file=sys.stderr,
    )
    raise SystemExit(1)


EMBED_KEY = "model.embed_tokens.weight"


def _find_state_dict_files(model_dir: str) -> list[str]:
    """Prefer consolidated model.safetensors; else Hugging Face sharded names."""
    consolidated = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(consolidated):
        return [consolidated]
    shards = sorted(glob.glob(os.path.join(model_dir, "model-*-of-*.safetensors")))
    if shards:
        return shards
    legacy = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.isfile(legacy):
        return [legacy]
    raise FileNotFoundError(
        f"No model.safetensors, model-*-of-*.safetensors, or pytorch_model.bin under {model_dir!r}"
    )


def load_embed_tokens_weight(model_dir: str) -> torch.Tensor:
    """Load input embedding matrix only (float32), shape [vocab, hidden]."""
    files = _find_state_dict_files(model_dir)
    for path in files:
        if path.endswith(".safetensors"):
            with safe_open(path, framework="pt") as f:
                if EMBED_KEY not in f.keys():
                    continue
                w = f.get_tensor(EMBED_KEY)
                return w.detach().to(dtype=torch.float32).clone()
        else:
            blob = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(blob, dict) and EMBED_KEY in blob:
                return blob[EMBED_KEY].detach().to(dtype=torch.float32).clone()
            raise ValueError(f"Unexpected pytorch_model.bin format in {path}")

    raise KeyError(
        f"Could not find {EMBED_KEY!r} in any of: {[os.path.basename(p) for p in files]}"
    )


def pairwise_cosine_per_row(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity for matching rows (same vocab index)."""
    eps = 1e-8
    a_n = a / (a.norm(dim=1, keepdim=True).clamp_min(eps))
    b_n = b / (b.norm(dim=1, keepdim=True).clamp_min(eps))
    return (a_n * b_n).sum(dim=1)


def _percentiles(x: torch.Tensor, ps: list[float]) -> dict[str, float]:
    out: dict[str, float] = {}
    if x.numel() == 0:
        return out
    sx, _ = torch.sort(x)
    n = sx.numel()
    for p in ps:
        idx = min(max(int(math.ceil((p / 100.0) * n)) - 1, 0), n - 1)
        out[f"p{p:g}"] = float(sx[idx].item())
    return out


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    default_ckpt = os.path.join(
        repo_root,
        "capsule",
        "data",
        "outputs",
        "config_211",
        "checkpoint-2729",
    )
    default_base = "/home/fangyichu/compression/models/Qwen3-1.7B"

    parser = argparse.ArgumentParser(description="Embedding drift via per-token cosine similarity.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=default_ckpt,
        help="HF checkpoint dir (contains model.safetensors or shards).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=default_base,
        help="Base model dir (same embedding key).",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default=None,
        help="Tokenizer dir (default: checkpoint if tokenizer files exist, else base model).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for CSV/JSON (default: checkpoint dir).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="How many highest/lowest cosine tokens to print.",
    )
    parser.add_argument(
        "--max-csv-rows",
        type=int,
        default=None,
        help="Optional cap on CSV rows (default: all vocab rows).",
    )
    args = parser.parse_args()

    ckpt = os.path.abspath(os.path.expanduser(args.checkpoint))
    base = os.path.abspath(os.path.expanduser(args.base_model))
    out_dir = os.path.abspath(os.path.expanduser(args.output_dir or ckpt))
    os.makedirs(out_dir, exist_ok=True)

    tok_path = args.tokenizer_path
    if tok_path is None:
        tok_path = ckpt if os.path.isfile(os.path.join(ckpt, "tokenizer_config.json")) else base

    print(f"Loading embeddings from checkpoint: {ckpt}")
    w_ckpt = load_embed_tokens_weight(ckpt)
    print(f"Loading embeddings from base model: {base}")
    w_base = load_embed_tokens_weight(base)

    if w_ckpt.shape != w_base.shape:
        n = min(w_ckpt.shape[0], w_base.shape[0])
        h = min(w_ckpt.shape[1], w_base.shape[1])
        print(
            f"Warning: shape mismatch ckpt {tuple(w_ckpt.shape)} vs base {tuple(w_base.shape)}; "
            f"using first {n} tokens and {h} dims.",
            file=sys.stderr,
        )
        w_ckpt = w_ckpt[:n, :h]
        w_base = w_base[:n, :h]

    cos = pairwise_cosine_per_row(w_ckpt, w_base)
    drift = 1.0 - cos

    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)

    summary: dict[str, Any] = {
        "checkpoint": ckpt,
        "base_model": base,
        "tokenizer_path": tok_path,
        "tensor_key": EMBED_KEY,
        "shape": list(w_ckpt.shape),
        "dtype_compute": "float32",
        "cosine_similarity": {
            "mean": float(cos.mean().item()),
            "std": float(cos.std(unbiased=False).item()),
            "min": float(cos.min().item()),
            "max": float(cos.max().item()),
            **_percentiles(cos, [1, 5, 25, 50, 75, 95, 99]),
        },
        "drift_1_minus_cos": {
            "mean": float(drift.mean().item()),
            "std": float(drift.std(unbiased=False).item()),
            "min": float(drift.min().item()),
            "max": float(drift.max().item()),
            **_percentiles(drift, [1, 5, 25, 50, 75, 95, 99]),
        },
        "torch_version": torch.__version__,
    }

    summary_path = os.path.join(out_dir, "embedding_drift_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {summary_path}")

    # Detailed CSV
    n_vocab = w_ckpt.shape[0]
    limit = args.max_csv_rows if args.max_csv_rows is not None else n_vocab
    limit = min(limit, n_vocab)

    csv_path = os.path.join(out_dir, "embedding_drift_per_token.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "token_id",
                "token_piece",
                "cosine_similarity",
                "drift_1_minus_cosine",
                "l2_norm_checkpoint",
                "l2_norm_base",
                "l2_distance",
            ]
        )
        ck_norm = w_ckpt.norm(dim=1)
        ba_norm = w_base.norm(dim=1)
        diff = w_ckpt - w_base
        l2d = diff.norm(dim=1)
        for tid in range(limit):
            piece = tokenizer.convert_ids_to_tokens(tid)
            w.writerow(
                [
                    tid,
                    piece,
                    f"{float(cos[tid].item()):.8f}",
                    f"{float(drift[tid].item()):.8f}",
                    f"{float(ck_norm[tid].item()):.8f}",
                    f"{float(ba_norm[tid].item()):.8f}",
                    f"{float(l2d[tid].item()):.8f}",
                ]
            )
    print(f"Wrote {csv_path} ({limit} rows)")

    k = max(1, min(args.top_k, n_vocab))

    def row_for_print(idx: int) -> tuple[int, str, float, float]:
        tid = int(idx)
        piece = tokenizer.convert_ids_to_tokens(tid)
        return tid, piece, float(cos[tid].item()), float(drift[tid].item())

    lowest = torch.topk(cos, k=k, largest=False).indices
    highest = torch.topk(cos, k=k, largest=True).indices

    print("\n--- Lowest cosine similarity (most drift) ---")
    for idx in lowest:
        tid, piece, c, d = row_for_print(idx.item())
        print(f"  id={tid:6d}  cos={c:.6f}  drift={d:.6f}  piece={piece!r}")

    print("\n--- Highest cosine similarity (least drift) ---")
    for idx in highest:
        tid, piece, c, d = row_for_print(idx.item())
        print(f"  id={tid:6d}  cos={c:.6f}  drift={d:.6f}  piece={piece!r}")

    print("\nSummary:", json.dumps(summary["cosine_similarity"], indent=2))


if __name__ == "__main__":
    main()
