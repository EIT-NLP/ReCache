#!/usr/bin/env python3
"""Plot grouped-head LOO importance and cumulative positive contribution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out_dir", default="capsule/analysis/head_selection")
    parser.add_argument("--prefix", default="grouped_head_loo")
    parser.add_argument("--formats", default="png,pdf")
    parser.add_argument("--mark_topk", default="")
    parser.add_argument("--title", default="Grouped-Head Selection")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    ranked = data["ranked_groups"]
    groups = [int(row["group"]) for row in ranked]
    heads = [row["heads"] for row in ranked]
    scores = [float(row["score"]) for row in ranked]
    ranks = list(range(1, len(ranked) + 1))

    positive_total = sum(max(0.0, score) for score in scores) or 1.0
    cumulative = []
    running = 0.0
    for score in scores:
        running += max(0.0, score)
        cumulative.append(running / positive_total)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    colors = ["#2B6CB0" if score >= 0 else "#C53030" for score in scores]
    axes[0].bar(ranks, scores, color=colors, width=0.72)
    axes[0].axhline(0.0, color="#444444", linewidth=0.8)
    axes[0].set_xticks(ranks)
    axes[0].set_xticklabels(
        [f"G{group}\n{head[0]}-{head[-1]}" for group, head in zip(groups, heads)]
    )
    axes[0].set_xlabel("GQA head group (query heads)")
    axes[0].set_ylabel("Delta NLL when compressed")
    axes[0].set_title("Grouped-Head LOO Importance")
    axes[0].grid(axis="y", alpha=0.22)

    axes[1].plot(ranks, cumulative, color="#2F855A", marker="o", linewidth=2)
    axes[1].set_xticks(ranks)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("Top-k retained head groups")
    axes[1].set_ylabel("Cumulative positive importance")
    axes[1].set_title("Contribution Captured by Top-k")
    axes[1].grid(alpha=0.22)

    for topk in [int(value) for value in args.mark_topk.split(",") if value.strip()]:
        if 1 <= topk <= len(ranks):
            for axis in axes:
                axis.axvline(topk, color="#805AD5", linestyle="--", linewidth=1, alpha=0.7)
            axes[1].annotate(
                f"top-{topk}: {cumulative[topk - 1]:.1%}",
                (topk, cumulative[topk - 1]),
                xytext=(5, -18 if topk == 2 else 8),
                textcoords="offset points",
                color="#553C9A",
            )

    fig.suptitle(args.title, fontsize=13)
    fig.tight_layout()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in [value.strip() for value in args.formats.split(",") if value.strip()]:
        fig.savefig(
            out_dir / f"{args.prefix}.{fmt}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)

    report = {
        "input": args.input,
        "checkpoint": data.get("checkpoint"),
        "capsule_config_path": data.get("capsule_config_path"),
        "data_path": data.get("data_path"),
        "max_samples": data.get("max_samples"),
        "group_size": data.get("group_size"),
        "ranked_groups": ranked,
        "marked_topk": [
            int(value) for value in args.mark_topk.split(",") if value.strip()
        ],
    }
    (out_dir / f"{args.prefix}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
