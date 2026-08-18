#!/usr/bin/env python3
"""Plot tool-name-loss leave-one-layer-in importance."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    rows = [row for row in data["ranked_layers"] if row["score"] is not None]
    by_layer = sorted(rows, key=lambda row: row["layer"])
    ranked = sorted(rows, key=lambda row: row["score"], reverse=True)

    layers = [row["layer"] for row in by_layer]
    scores = [row["score"] for row in by_layer]
    colors = ["tab:red" if score > 0 else "tab:blue" for score in scores]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].bar(layers, scores, color=colors)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(layers)
    axes[0].set_xlabel("Layer restored to full attention")
    axes[0].set_ylabel("Strict baseline loss - probe loss")
    axes[0].set_title("Tool-Name Loss Improvement by Layer")
    axes[0].grid(True, axis="y", alpha=0.25)

    ranks = list(range(1, len(ranked) + 1))
    axes[1].bar(ranks, [row["score"] for row in ranked], color="tab:orange")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(ranks)
    axes[1].set_xticklabels([str(row["layer"]) for row in ranked])
    axes[1].set_xlabel("Layers in descending importance order")
    axes[1].set_ylabel("Tool-name loss improvement")
    axes[1].set_title("Ranked Layer Importance")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
