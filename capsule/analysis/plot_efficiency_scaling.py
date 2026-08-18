#!/usr/bin/env python3
"""Render the four resource-length efficiency panels from a static JSON snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = SCRIPT_DIR / "efficiency_scaling.json"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parents[1] / "imgs" / "analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate four standalone PDF panels for efficiency scaling."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"JSON data file (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"PDF output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.usetex": False,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.7,
            "lines.solid_capstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def load_data(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    required = {"bins", "methods", "metrics"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Missing top-level JSON fields: {sorted(missing)}")
    if len(data["metrics"]) != 4:
        raise ValueError(f"Expected four metrics, found {len(data['metrics'])}")
    if not data["bins"]:
        raise ValueError("At least one resource-length bin is required")
    return data


def numeric_series(
    raw_values: list[float | None] | None,
    *,
    method_id: str,
    metric_id: str,
    expected_length: int,
    log_scale: bool,
) -> np.ndarray:
    """Convert nullable JSON values to a plot-safe NumPy series."""
    if raw_values is None:
        raw_values = [None] * expected_length
    if len(raw_values) != expected_length:
        raise ValueError(
            f"{metric_id}/{method_id}: expected {expected_length} values, "
            f"found {len(raw_values)}"
        )

    values = np.asarray(
        [np.nan if value is None else float(value) for value in raw_values],
        dtype=float,
    )
    finite = values[np.isfinite(values)]
    if log_scale and finite.size and np.any(finite <= 0):
        raise ValueError(
            f"{metric_id}/{method_id}: log-scale values must be positive"
        )
    return values


def format_tick(value: float, _position: int) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:g}"
    return f"{value:.2g}"


def plot_metric(
    metric: dict[str, Any],
    bins: list[dict[str, Any]],
    methods: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    x = np.arange(len(bins), dtype=float)
    xlabels = [f"{item['label']}\n{item['range']}" for item in bins]
    is_log = metric.get("yscale", "linear") == "log"

    fig, ax = plt.subplots(figsize=(3.35, 2.45), constrained_layout=False)
    handles = []
    labels = []

    for method in methods:
        method_id = method["id"]
        values = numeric_series(
            metric.get("values", {}).get(method_id),
            method_id=method_id,
            metric_id=metric["id"],
            expected_length=len(bins),
            log_scale=is_log,
        )

        # Matplotlib treats NaN as a gap. An entirely empty series is skipped
        # without creating a misleading zero-valued line or legend entry.
        if not np.any(np.isfinite(values)):
            print(f"[skip] {metric['id']}/{method_id}: no finite values")
            continue

        (line,) = ax.plot(
            x,
            values,
            label=method["label"],
            color=method["color"],
            marker=method["marker"],
            linestyle=method["linestyle"],
            linewidth=method["linewidth"],
            markersize=method["markersize"],
            markeredgecolor="white",
            markeredgewidth=0.55,
            zorder=method["zorder"],
        )
        handles.append(line)
        labels.append(method["label"])

    if not handles:
        plt.close(fig)
        raise ValueError(f"{metric['id']}: no finite series to plot")

    if is_log:
        ax.set_yscale("log")
    if "ylim" in metric:
        ax.set_ylim(*metric["ylim"])
    if "yticks" in metric:
        ticks = [float(value) for value in metric["yticks"]]
        if is_log and any(value <= 0 for value in ticks):
            raise ValueError(f"{metric['id']}: log-scale ticks must be positive")
        ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda _value, _position: ""))

    ax.set_xticks(x, xlabels)
    ax.set_xlim(-0.12, len(bins) - 0.88)
    ax.set_xlabel(r"Resource length $D_{\mathcal{R}}$ (tokens)")
    ax.set_ylabel(metric["ylabel"])

    ax.grid(axis="y", which="major", color="#D9DEE7", linewidth=0.65, alpha=0.9)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4C4C4C")
    ax.spines["bottom"].set_color("#4C4C4C")
    ax.tick_params(axis="both", which="major", length=2.8, width=0.6)
    ax.tick_params(axis="y", which="minor", length=0)

    ax.legend(
        handles,
        labels,
        loc="best",
        frameon=False,
        ncol=2,
        handlelength=2.2,
        columnspacing=0.9,
        handletextpad=0.45,
        borderaxespad=0.25,
    )

    # Deliberately no title or panel subtitle: these belong in LaTeX subcaptions.
    output_path = output_dir / metric["output"]
    fig.subplots_adjust(left=0.18, right=0.985, top=0.98, bottom=0.22)
    fig.savefig(
        output_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.015,
        metadata={"Creator": Path(__file__).name},
    )
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(data_path)
    configure_matplotlib()

    outputs = [
        plot_metric(metric, data["bins"], data["methods"], output_dir)
        for metric in data["metrics"]
    ]
    for output in outputs:
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"Failed to generate {output}")
        print(output)


if __name__ == "__main__":
    main()
