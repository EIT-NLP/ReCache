#!/usr/bin/env python3
"""Visualize the complete layer ranking from LOO importance scores.

This script is intentionally offline. It visualizes the LOO result produced
before training and reports several diagnostic cutoffs for human review; it
does not select the final top-k configuration.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="LOO result json")
    p.add_argument("--out_dir", default="capsule/analysis/layer_topk_selection")
    p.add_argument("--prefix", default="config11_layer_topk")
    p.add_argument("--formats", default="png,pdf,svg")
    p.add_argument("--min_k", type=int, default=1)
    p.add_argument("--max_k", type=int, default=None)
    p.add_argument("--cum_thresholds", default="0.80,0.90,0.95")
    p.add_argument("--score_floor_frac", type=float, default=0.10)
    return p.parse_args()


def knee_by_distance(scores: list[float], min_k: int, max_k: int) -> int:
    """Kneedle-style elbow: max distance to line from first to last point."""
    lo = max(1, min_k)
    hi = min(len(scores), max_k)
    if hi <= lo:
        return lo
    xs = [i for i in range(lo, hi + 1)]
    ys = [scores[i - 1] for i in xs]
    x1, y1 = xs[0], ys[0]
    x2, y2 = xs[-1], ys[-1]
    denom = math.hypot(x2 - x1, y2 - y1) or 1.0
    best_k, best_d = lo, -1.0
    for x, y in zip(xs, ys):
        d = abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / denom
        if d > best_d:
            best_k, best_d = x, d
    return best_k


def first_below_floor(scores: list[float], floor_frac: float) -> int:
    if not scores:
        return 0
    floor = scores[0] * floor_frac
    for i, s in enumerate(scores, start=1):
        if s < floor:
            return max(1, i - 1)
    return len(scores)


def largest_gap(scores: list[float], min_k: int, max_k: int) -> int:
    lo = max(1, min_k)
    hi = min(len(scores) - 1, max_k)
    if hi < lo:
        return lo
    gaps = [scores[i - 1] - scores[i] for i in range(lo, hi + 1)]
    return lo + max(range(len(gaps)), key=lambda i: gaps[i])


def main() -> None:
    args = parse_args()
    data = json.loads(Path(args.input).read_text())
    ranked = data["ranked_layers"]
    layers = [int(r["layer"]) for r in ranked]
    scores = [float(r["score"]) for r in ranked]
    max_k = args.max_k or len(scores)
    max_k = min(max_k, len(scores))
    thresholds = [float(x) for x in args.cum_thresholds.split(",") if x.strip()]

    total_pos = sum(max(0.0, s) for s in scores) or 1.0
    cumulative = []
    running = 0.0
    for s in scores:
        running += max(0.0, s)
        cumulative.append(running / total_pos)

    retained_loss = []
    removed_tail_loss = []
    total = sum(max(0.0, s) for s in scores)
    for k in range(1, len(scores) + 1):
        keep_sum = sum(max(0.0, s) for s in scores[:k])
        retained_loss.append(keep_sum)
        removed_tail_loss.append(total - keep_sum)

    suggestions = {
        "knee_distance": knee_by_distance(scores, args.min_k, max_k),
        "largest_adjacent_gap_after_k": largest_gap(scores, args.min_k, max_k),
        f"score_floor_{args.score_floor_frac:.2f}_of_top": first_below_floor(scores, args.score_floor_frac),
    }
    for t in thresholds:
        k = next((i for i, v in enumerate(cumulative, start=1) if v >= t), len(scores))
        suggestions[f"cumulative_{int(t * 100)}pct"] = k

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = [x.strip() for x in args.formats.split(",") if x.strip()]

    xs = list(range(1, len(scores) + 1))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0][0]
    ax.plot(xs, scores, marker="o", linewidth=1.8)
    ax.set_title("LOO Layer Importance")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Delta NLL when removed")
    ax.grid(True, alpha=0.3)

    ax = axes[0][1]
    gaps = [scores[i - 1] - scores[i] for i in range(1, len(scores))]
    ax.bar(xs[:-1], gaps)
    ax.set_title("Adjacent Importance Drop")
    ax.set_xlabel("k: gap between rank k and k+1")
    ax.set_ylabel("Score drop")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1][0]
    ax.plot(xs, cumulative, marker="o", linewidth=1.8)
    for t in thresholds:
        ax.axhline(t, linestyle="--", linewidth=1, alpha=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("Cumulative Positive Importance")
    ax.set_xlabel("Top-k retained layers")
    ax.set_ylabel("Cumulative fraction")
    ax.grid(True, alpha=0.3)

    ax = axes[1][1]
    ax.plot(xs, removed_tail_loss, marker="o", linewidth=1.8)
    ax.set_title("Tail Importance Removed by Keeping Top-k")
    ax.set_xlabel("Top-k retained layers")
    ax.set_ylabel("Remaining tail importance")
    ax.grid(True, alpha=0.3)

    for ax in axes.ravel():
        for _, k in suggestions.items():
            if 1 <= k <= len(scores):
                ax.axvline(k, color="tab:red", linestyle=":", linewidth=0.8, alpha=0.35)

    fig.suptitle(f"Layer Top-k Selection: {args.prefix}")
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(out_dir / f"{args.prefix}_diagnostics.{fmt}", dpi=220)
    plt.close(fig)

    rows = []
    for i, (layer, score, cum) in enumerate(zip(layers, scores, cumulative), start=1):
        rows.append(
            {
                "rank": i,
                "layer": layer,
                "score": score,
                "next_drop": (scores[i - 1] - scores[i]) if i < len(scores) else None,
                "cumulative_positive_fraction": cum,
            }
        )

    report = {
        "input": args.input,
        "checkpoint": data.get("checkpoint"),
        "data_path": data.get("data_path"),
        "target": data.get("target"),
        "max_samples": data.get("max_samples"),
        "ranked_layers": layers,
        "suggestions": suggestions,
        "rows": rows,
    }
    (out_dir / f"{args.prefix}_topk_report.json").write_text(json.dumps(report, indent=2))

    md = [
        f"# Layer Top-k Selection: {args.prefix}",
        "",
        f"- Input: `{args.input}`",
        f"- Checkpoint: `{data.get('checkpoint')}`",
        f"- Data: `{data.get('data_path')}`",
        f"- Target: `{data.get('target')}`",
        f"- Max samples: `{data.get('max_samples')}`",
        "",
        "## Suggested k",
        "",
    ]
    for name, k in suggestions.items():
        md.append(f"- `{name}`: `{k}` -> layers `{layers[:k]}`")
    md += [
        "",
        "## Ranked Layers",
        "",
        "| rank | layer | score | next drop | cumulative positive fraction |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        nd = "" if r["next_drop"] is None else f"{r['next_drop']:.6f}"
        md.append(
            f"| {r['rank']} | {r['layer']} | {r['score']:.6f} | {nd} | {r['cumulative_positive_fraction']:.4f} |"
        )
    (out_dir / f"{args.prefix}_topk_report.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"out_dir": str(out_dir), "suggestions": suggestions}, indent=2))


if __name__ == "__main__":
    main()
