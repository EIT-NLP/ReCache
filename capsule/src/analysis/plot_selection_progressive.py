#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    old_path = Path("capsule/analysis/selection_runs/qwen3_4b_layer_loo.json")
    old_top: list[int] = []
    if old_path.exists():
        old = json.loads(old_path.read_text())
        old_top = [r["layer"] for r in old.get("ranked_layers", [])[:25]]

    layer_path = Path("capsule/analysis/selection_runs/qwen3_4b_name_arg_progressive_500/layer_loo.json")
    if layer_path.exists():
        d = json.loads(layer_path.read_text())
        ranked = d.get("ranked_layers", [])
        snaps = d.get("snapshots", [])
        current_top = [r["layer"] for r in ranked[:25]]
        layers = sorted(set(old_top) | set(current_top) | {l for s in snaps for l in s.get("topk_layers", [])[:25]})
        xs = [s.get("scored_samples") for s in snaps]

        fig, axes = plt.subplots(2, 1, figsize=(13, 9), constrained_layout=True)
        ax = axes[0]
        for layer in layers:
            ys = []
            for snap in snaps:
                top = snap.get("topk_layers", [])
                ys.append((top.index(layer) + 1) if layer in top else 30)
            if ys:
                label = str(layer) if layer in current_top[:10] or layer in old_top[:10] else None
                ax.plot(xs, ys, marker="o", linewidth=1.2, alpha=0.75, label=label)
        ax.invert_yaxis()
        ax.set_ylim(30.5, 0.5)
        ax.set_xlabel("scored samples")
        ax.set_ylabel("rank (30 = outside top25)")
        ax.set_title("Layer rank stability: tool_name + tool_arg leave-one-in")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=5, fontsize=8, loc="upper right")

        ax = axes[1]
        top_show = ranked[:36]
        colors = ["#4c78a8" if r["layer"] in old_top else "#f58518" for r in top_show]
        ax.bar([str(r["layer"]) for r in top_show], [r.get("score") or 0 for r in top_show], color=colors)
        ax.set_xlabel("layer ranked by current score")
        ax.set_ylabel("delta NLL")
        ax.set_title(f"Current ranking at scored={d.get('scored_samples')} (blue=in old Top25, orange=new)")
        ax.tick_params(axis="x", rotation=90)
        out = layer_path.parent / "layer_name_arg_progressive_stability.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print("saved", out)

    head_path = Path("capsule/analysis/selection_runs/qwen3_4b_name_arg_head_progressive_500/head_loo.json")
    if head_path.exists():
        d = json.loads(head_path.read_text())
        ranked = d.get("ranked_groups", [])
        snaps = d.get("snapshots", [])
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
        ax = axes[0]
        ax.bar([str(r["group"]) for r in ranked], [r.get("score") or 0 for r in ranked], color="#54a24b")
        for i, row in enumerate(ranked):
            ax.text(i, row.get("score") or 0, ",".join(map(str, row.get("heads", []))), ha="center", va="bottom", fontsize=8, rotation=90)
        ax.set_xlabel("head group")
        ax.set_ylabel("delta NLL")
        ax.set_title(f"Head group ranking, scored={d.get('scored_samples')}")

        ax = axes[1]
        xs = [s.get("scored_samples") for s in snaps]
        groups = sorted({g for s in snaps for g in s.get("topk_groups", [])} | {r["group"] for r in ranked})
        for group in groups:
            ys = []
            for snap in snaps:
                top = snap.get("topk_groups", [])
                ys.append((top.index(group) + 1) if group in top else 9)
            ax.plot(xs, ys, marker="o", label=str(group))
        ax.invert_yaxis()
        ax.set_ylim(9.5, 0.5)
        ax.set_xlabel("scored samples")
        ax.set_ylabel("rank (9 = outside top5)")
        ax.set_title("Head top-k stability")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=4, fontsize=8)
        out = head_path.parent / "head_name_arg_progressive_stability.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
