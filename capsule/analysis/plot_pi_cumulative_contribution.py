#!/usr/bin/env python3
"""Plot cumulative layer and head-group contribution from normalized p_i.

Style is aligned with ``capsule/analysis/plot_storyline_scores.py`` (pastel
palette, DejaVu Sans, soft spines). Vertical lines mark the selected budgets
used in the paper: K_L=20 for both models, K_G=3 (4B) and K_G=7 (1.7B).

Example:

  conda run -n my_qwen python evaluation/analysis/plot_pi_cumulative_contribution.py
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from itertools import accumulate
from pathlib import Path
from typing import Any

# Route the matplotlib cache to a writable dir before importing pyplot.
os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig_pi_cum")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


REPO_ROOT = Path(__file__).resolve().parents[2]

# Palette aligned with plot_storyline_scores.py
BLACK = "#000000"
GRID = "#D9E1EC"
AXIS = "#D9E1EC"

LAYER_17B = {"main": "#6FA8DC", "soft": "#D8E8F6", "deep": "#3F7FB8"}
LAYER_4B = {"main": "#C4B5FD", "soft": "#E8E0FD", "deep": "#8B7FD4"}

MODEL_STYLE = {
    "4b": {
        "label":  r"$Q_l$",
        "short_tex": r"$Q_l$",
        "colors": LAYER_4B,
        "linestyle": "-",
        "selected_layers": 20,
        "selected_groups": 3,
    },
    "17b": {
        "label":  r"$Q_s$",
        "short_tex": r"$Q_s$",
        "colors": LAYER_17B,
        "linestyle": "--",
        "selected_layers": 20,
        "selected_groups": 7,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="evaluation/results/paper/schema_route_pi.json",
        help="JSON file containing model-wise marginal p_i values.",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation/results/paper/figures",
        help="Directory for PDF and PNG outputs.",
    )
    return parser.parse_args()


def resolve_from_repo(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.default": "bf",
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.9,
            "axes.labelcolor": BLACK,
            "axes.titlecolor": BLACK,
            "text.color": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 120,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_models(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    models = {str(model["model"]): model for model in data.get("models", [])}
    missing = set(MODEL_STYLE) - set(models)
    if missing:
        raise ValueError(f"Missing required models in {path}: {sorted(missing)}")
    return models


def cumulative_pi(
    model: dict[str, Any], section: str
) -> tuple[list[int], list[float]]:
    units = model[section]["units"]
    values = sorted((float(unit["pi"]) for unit in units), reverse=True)
    if not values or any(value < 0 for value in values):
        raise ValueError(f"{model['model']}/{section} has missing or negative p_i")

    total = sum(values)
    if total <= 0:
        raise ValueError(f"{model['model']}/{section} has zero total p_i")
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"{model['model']}/{section} p_i values sum to {total:.8f}, not 1"
        )

    cumulative = [min(value / total, 1.0) for value in accumulate(values)]
    ranks = list(range(1, len(cumulative) + 1))
    return ranks, cumulative


def selected_budget(section: str, model_key: str) -> int:
    style = MODEL_STYLE[model_key]
    if section == "marginal_layers":
        return int(style["selected_layers"])
    return int(style["selected_groups"])


def budget_symbol(section: str) -> str:
    return r"K_L" if section == "marginal_layers" else r"K_G"


def draw_selection_vline(
    ax: Any,
    k: int,
    color: str,
    *,
    text: str,
    x_offset: float = 0.0,
) -> None:
    x = k + x_offset
    ax.axvline(
        x,
        color=color,
        linewidth=1.6,
        linestyle="-",
        zorder=2,
    )
    ax.text(
        x,
        1.015,
        text,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=BLACK,
        clip_on=False,
    )


def draw_figure(
    models: dict[str, dict[str, Any]],
    section: str,
    output_stem: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.5), constrained_layout=True)
    symbol = budget_symbol(section)

    series_handles: list[Any] = []

    selected_ks = {key: selected_budget(section, key) for key in ("4b", "17b")}
    unique_ks = sorted(set(selected_ks.values()))

    if section == "marginal_layers" and len(unique_ks) == 1:
        k = unique_ks[0]
        draw_selection_vline(
            ax,
            k,
            BLACK,
            text=rf"${symbol}={k}$",
        )
    else:
        for model_key in ("4b", "17b"):
            style = MODEL_STYLE[model_key]
            k = selected_ks[model_key]
            offset = -0.08 if model_key == "4b" else 0.08
            draw_selection_vline(
                ax,
                k,
                BLACK,
                text=rf"{style['short_tex']}: ${symbol}={k}$",
                x_offset=offset,
            )

    for model_key in ("4b", "17b"):
        model = models[model_key]
        ranks, cumulative = cumulative_pi(model, section)
        style = MODEL_STYLE[model_key]
        col = style["colors"]

        (line,) = ax.plot(
            ranks,
            cumulative,
            color=col["main"],
            linestyle=style["linestyle"],
            linewidth=2.2,
            marker=None,
            label=style["label"],
            zorder=3,
            clip_on=True,
        )
        series_handles.append(line)

    ax.axhline(0.90, color=GRID, linewidth=1.0, linestyle=(0, (4, 4)), zorder=1)

    max_units = max(len(model[section]["units"]) for model in models.values())
    tick_step = 5 if max_units > 12 else 1
    xticks = list(range(tick_step, max_units + 1, tick_step))
    if xticks and max_units - xticks[-1] >= tick_step / 2:
        xticks.append(max_units)
    if section == "marginal_head_groups":
        xticks = list(range(1, max_units + 1))

    ax.set_xlim(0.5, max_units + 0.5)
    ax.set_ylim(0.0, 1.005)
    ax.set_xticks(xticks)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    x_axis_title = (
        r"Top-K layers ($K_L$)"
        if section == "marginal_layers"
        else r"Top-K head groups ($K_G$)"
    )
    ax.set_xlabel(x_axis_title)
    ax.set_ylabel(r"Cumulative contribution")
    ax.tick_params(length=3, colors=BLACK, labelsize=8.5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_color(BLACK)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_color(BLACK)
    ax.yaxis.label.set_color(BLACK)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    legend = ax.legend(
        series_handles,
        [h.get_label() for h in series_handles],
        loc="lower right",
        frameon=True,
        framealpha=0.95,
        edgecolor=AXIS,
        fontsize=8.2,
        prop={"weight": "bold"},
    )
    for text in legend.get_texts():
        text.set_color(BLACK)
        text.set_fontweight("bold")

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        output = output_stem.with_suffix(f".{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Wrote {output}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_path = resolve_from_repo(args.input)
    output_dir = resolve_from_repo(args.output_dir)
    models = load_models(input_path)
    apply_style()

    draw_figure(
        models,
        section="marginal_layers",
        output_stem=output_dir / "cu_layer",
    )
    draw_figure(
        models,
        section="marginal_head_groups",
        output_stem=output_dir / "cu_head",
    )


if __name__ == "__main__":
    main()
