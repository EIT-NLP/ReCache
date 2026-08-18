#!/usr/bin/env python3
"""Plot eval_gen summary metrics (mean) vs training step.

1. Finds all eval_gen_summary_step_*.json under the given directory.
2. Reads each metric's "mean" from the "metrics" object.
3. Saves a multi-panel line chart (one subplot per metric).

Run with the env that has matplotlib (e.g. beacon):

  conda activate beacon
  python plot_eval_gen_summary.py <path/to/eval_gen_results>
  python plot_eval_gen_summary.py 17b/config_00/eval_gen_results

Output:
  eval_gen_summary_trends.png in that directory.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def load_summaries(eval_gen_dir: Path) -> list[tuple[int, dict]]:
    paths = sorted(eval_gen_dir.glob("eval_gen_summary_step_*.json"))
    if not paths:
        raise SystemExit(f"No eval_gen_summary_step_*.json files in {eval_gen_dir}")
    rows: list[tuple[int, dict]] = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        step = int(data["step"])
        rows.append((step, data))
    rows.sort(key=lambda x: x[0])
    return rows


def collect_metric_names(rows: list[tuple[int, dict]]) -> list[str]:
    names: set[str] = set()
    for _, d in rows:
        metrics = d.get("metrics") or {}
        for k, v in metrics.items():
            if isinstance(v, dict) and "mean" in v:
                names.add(k)
    return sorted(names)


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "Usage: conda activate beacon && python plot_eval_gen_summary.py <path/to/eval_gen_results>",
            file=sys.stderr,
        )
        sys.exit(1)
    eval_gen_dir = Path(sys.argv[1]).resolve()
    if not eval_gen_dir.is_dir():
        print(f"Not a directory: {eval_gen_dir}", file=sys.stderr)
        sys.exit(1)

    rows = load_summaries(eval_gen_dir)
    metric_names = collect_metric_names(rows)
    if not metric_names:
        raise SystemExit("No metrics with 'mean' found in summary files.")

    n = len(metric_names)
    ncols = 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12, max(3.2 * nrows, 4)),
        dpi=96,
        facecolor="#fafafa",
        sharex=True,
    )
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    title_label = eval_gen_dir.parent.name + " / " + eval_gen_dir.name

    for i, name in enumerate(metric_names):
        ax = axes[i]
        ax.set_facecolor("#fafafa")
        xs: list[int] = []
        ys: list[float] = []
        for step, d in rows:
            m = (d.get("metrics") or {}).get(name)
            if isinstance(m, dict) and "mean" in m:
                xs.append(step)
                ys.append(float(m["mean"]))
        ax.plot(xs, ys, color="#1f77b4", linewidth=2.0, marker="o", markersize=4)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_ylabel("mean")
        ax.grid(True, color="#e0e0e0", linewidth=0.5)
        ax.tick_params(colors="#333")

    for j in range(len(metric_names), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        f"{title_label}: eval_gen metric means vs step",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.supxlabel("Step", fontsize=11)
    plt.tight_layout()

    out_path = eval_gen_dir / "eval_gen_summary_trends.png"
    fig.savefig(out_path, dpi=96, bbox_inches="tight", facecolor="#fafafa")
    plt.close(fig)
    print(f"Saved: {out_path} ({len(rows)} steps, {len(metric_names)} metrics)")


if __name__ == "__main__":
    main()
