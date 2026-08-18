#!/usr/bin/env python3
"""Plot LOO delta NLL: per-model index charts and combined 4B vs 17B rank curves."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PASTEL = {
    "bg": "#FAF8F5",
    "head": "#C4B5FD",
    "head_edge": "#8B7FD4",
    "layer": "#99D5C9",
    "layer_edge": "#5BA898",
    "4b": "#C4B5FD",
    "4b_edge": "#8B7FD4",
    "17b": "#FBC4AB",
    "17b_edge": "#D4896A",
    "text": "#3D3D4E",
    "grid": "#E8E4DF",
    "zero": "#C9C4BC",
}

MODELS = ("4b", "17b")
LOO_SUFFIX = "loo_1000.json"


@dataclass(frozen=True)
class ScoredUnit:
    index: int
    delta_nll: float


def load_series(path: Path, key_field: str, scores_key: str) -> tuple[list[int], list[float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(data[scores_key], key=lambda row: int(row[key_field]))
    xs = [int(row[key_field]) for row in rows]
    ys = [float(row["delta_nll"]) for row in rows]
    return xs, ys


def load_model_ranked(
    root: Path,
    *,
    kind: str,
    key_field: str,
    scores_key: str,
) -> dict[str, list[ScoredUnit]]:
    ranked: dict[str, list[ScoredUnit]] = {}
    for model in MODELS:
        path = root / model / f"{kind}_{LOO_SUFFIX}"
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = sorted(
            data[scores_key],
            key=lambda row: float(row["delta_nll"]),
            reverse=True,
        )
        ranked[model] = [
            ScoredUnit(index=int(row[key_field]), delta_nll=float(row["delta_nll"]))
            for row in rows
        ]
    return ranked


def apply_pastel_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PASTEL["bg"],
            "axes.facecolor": PASTEL["bg"],
            "axes.edgecolor": PASTEL["text"],
            "axes.labelcolor": PASTEL["text"],
            "xtick.color": PASTEL["text"],
            "ytick.color": PASTEL["text"],
            "text.color": PASTEL["text"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def model_color(model: str) -> tuple[str, str]:
    return PASTEL[model], PASTEL[f"{model}_edge"]


def annotate_points(
    ax: plt.Axes,
    ranks: list[int],
    values: list[float],
    units: list[ScoredUnit],
    *,
    unit_prefix: str,
    edge: str,
    fontsize: float,
    stagger: bool,
) -> None:
    for i, (rank, y, unit) in enumerate(zip(ranks, values, units)):
        dy = 8 if not stagger or i % 2 == 0 else -10
        ax.annotate(
            f"{unit_prefix}{unit.index}",
            (rank, y),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=fontsize,
            color=edge,
        )


def plot_ranked_panel(
    ax: plt.Axes,
    ranked_by_model: dict[str, list[ScoredUnit]],
    *,
    unit_prefix: str,
    title: str,
    annotate_fontsize: float,
    stagger_labels: bool,
) -> None:
    for model in MODELS:
        units = ranked_by_model[model]
        ranks = list(range(1, len(units) + 1))
        values = [unit.delta_nll for unit in units]
        fill, edge = model_color(model)

        ax.plot(
            ranks,
            values,
            color=edge,
            linewidth=1.8,
            marker="o",
            markersize=5.5,
            markerfacecolor=fill,
            markeredgecolor=edge,
            markeredgewidth=0.9,
            label=model.upper(),
            zorder=2,
        )
        annotate_points(
            ax,
            ranks,
            values,
            units,
            unit_prefix=unit_prefix,
            edge=edge,
            fontsize=annotate_fontsize,
            stagger=stagger_labels,
        )

    ax.axhline(0.0, color=PASTEL["zero"], linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xlabel("Importance rank (1 = highest)")
    ax.set_ylabel("Δ NLL")
    ax.set_title(title, fontsize=10)
    ax.grid(True, color=PASTEL["grid"], linewidth=0.8, alpha=0.9)


def plot_combined_figure(
    root: Path,
    out_path: Path,
    formats: list[str],
) -> None:
    head_ranked = load_model_ranked(root, kind="head", key_field="group", scores_key="group_scores")
    layer_ranked = load_model_ranked(root, kind="layer", key_field="layer", scores_key="layer_scores")

    apply_pastel_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), facecolor=PASTEL["bg"])

    plot_ranked_panel(
        axes[0],
        head_ranked,
        unit_prefix="G",
        title="Grouped-head LOO",
        annotate_fontsize=8.5,
        stagger_labels=False,
    )
    plot_ranked_panel(
        axes[1],
        layer_ranked,
        unit_prefix="L",
        title="Layer LOO",
        annotate_fontsize=6.0,
        stagger_labels=True,
    )

    handles = [
        Patch(facecolor=PASTEL[model], edgecolor=PASTEL[f"{model}_edge"], label=model.upper())
        for model in MODELS
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        "Leave-one-in importance · 4B vs 17B",
        fontsize=13,
        color=PASTEL["text"],
        y=1.08,
    )
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.with_suffix("")
    for fmt in formats:
        fig.savefig(f"{stem}.{fmt}", dpi=300, bbox_inches="tight", facecolor=PASTEL["bg"])
    plt.close(fig)
    print(f"saved {stem}.{{{','.join(formats)}}}")


def plot_line(
    ax: plt.Axes,
    xs: list[int],
    ys: list[float],
    *,
    color: str,
    edge: str,
    xlabel: str,
    title: str,
) -> None:
    ax.plot(xs, ys, color=edge, linewidth=1.8, zorder=2)
    ax.scatter(xs, ys, s=36, color=color, edgecolors=edge, linewidths=0.9, zorder=3)
    ax.axhline(0.0, color=PASTEL["zero"], linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Δ NLL")
    ax.set_title(title)
    ax.grid(True, color=PASTEL["grid"], linewidth=0.8, alpha=0.9)
    ax.set_xticks(xs)


def plot_model_lines(
    model_label: str,
    head_path: Path,
    layer_path: Path,
    out_path: Path,
    formats: list[str],
) -> None:
    group_x, group_y = load_series(head_path, "group", "group_scores")
    layer_x, layer_y = load_series(layer_path, "layer", "layer_scores")

    apply_pastel_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=PASTEL["bg"])

    plot_line(
        axes[0],
        group_x,
        group_y,
        color=PASTEL["head"],
        edge=PASTEL["head_edge"],
        xlabel="Head group",
        title="Grouped-head LOO",
    )
    plot_line(
        axes[1],
        layer_x,
        layer_y,
        color=PASTEL["layer"],
        edge=PASTEL["layer_edge"],
        xlabel="Layer",
        title="Layer LOO",
    )

    fig.suptitle(f"{model_label} · leave-one-in Δ NLL", fontsize=12, color=PASTEL["text"])
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.with_suffix("")
    for fmt in formats:
        fig.savefig(f"{stem}.{fmt}", dpi=300, bbox_inches="tight", facecolor=PASTEL["bg"])
    plt.close(fig)
    print(f"saved {stem}.{{{','.join(formats)}}}")


def parse_args() -> argparse.Namespace:
    root = Path("capsule/analysis/selection_runs")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formats", default="png,pdf")
    parser.add_argument("--out_dir", default=str(root))
    parser.add_argument(
        "--models",
        default="4b,17b",
        help="Comma-separated model sizes for per-model line charts",
    )
    parser.add_argument(
        "--skip_per_model",
        action="store_true",
        help="Only generate the combined 4B vs 17B figure",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path("capsule/analysis/selection_runs")
    out_dir = Path(args.out_dir)
    formats = [value.strip() for value in args.formats.split(",") if value.strip()]

    plot_combined_figure(root, out_dir / "delta_nll_combined", formats)

    if args.skip_per_model:
        return

    for model in [value.strip() for value in args.models.split(",") if value.strip()]:
        model_dir = root / model
        plot_model_lines(
            model_label=model.upper(),
            head_path=model_dir / f"head_{LOO_SUFFIX}",
            layer_path=model_dir / f"layer_{LOO_SUFFIX}",
            out_path=out_dir / model / "delta_nll_lines",
            formats=formats,
        )


if __name__ == "__main__":
    main()
