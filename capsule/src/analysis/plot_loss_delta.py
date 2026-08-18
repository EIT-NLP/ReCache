#!/usr/bin/env python3
"""Plot Δ training loss: compressed vs dense Config 11.

Two figures (full · sampled), shared legend, two config families per model:
  • $K_L=20$, $K_G=[G]$  — layer 20, all head groups
  • $K_L=[L]$, $K_G=4$   — all layers, head group 4
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2] / "data" / "outputs"
FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"
DATA_JSON = FIGURES_DIR / "loss_delta_data.json"

C_BG = "#FFFFFF"
C_GRID = "#c9cbd1"
C_TEXT = "#000000"
C_PLACEHOLDER = "#AAAAAA"
FS_TICK = 8
FS_AXIS_LABEL = 9
FS_LEGEND = 7.5

CONFIG_LABELS = {
    "kl20_g": r"$K_L=20,\ K_G=[G]$",
    "kl_l_kg4": r"$K_L=[L],\ K_G=4$",
}

SHARED_LEGEND = [
    ("1.7B", "kl20_g"),
    ("1.7B", "kl_l_kg4"),
    ("4B", "kl20_g"),
    ("4B", "kl_l_kg4"),
]


def _rgba(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    h = hex_color.lstrip("#")
    return (
        int(h[0:2], 16) / 255,
        int(h[2:4], 16) / 255,
        int(h[4:6], 16) / 255,
        alpha,
    )


MACARON_WORSE_CMAP = LinearSegmentedColormap.from_list(
    "macaron_worse",
    [
        (0.0, (1.0, 1.0, 1.0, 0.0)),
        (0.35, _rgba("#FDF0F3", 0.30)),
        (0.70, _rgba("#F8DDE6", 0.50)),
        (1.0, _rgba("#EFC4D4", 0.62)),
    ],
)

SERIES_COLORS = ["#7EB8D4", "#9B8EC4", "#E8C090", "#D4A0B8"]
Y_LABEL = r"$\Delta_{\mathrm{train}}(\Omega)$"

PANELS = [
    {
        "id": "full",
        "series": [
            {
                "model": "1.7B",
                "config": "kl20_g",
                "baseline": ROOT / "17b/config_11/trainer_state.json",
                "path": ROOT / "17b/config_11_layer20_headgroup5_17b/checkpoint-400/trainer_state.json",
                "partial": True,
            },
            {
                "model": "1.7B",
                "config": "kl_l_kg4",
                "baseline": ROOT / "17b/config_11/trainer_state.json",
                "path": None,
                "placeholder": True,
            },
            {
                "model": "4B",
                "config": "kl20_g",
                "baseline": ROOT / "4b/config_11/checkpoint-1542/trainer_state.json",
                "path": ROOT / "4b/config_11_layer20_headgroup3/checkpoint-1542/trainer_state.json",
            },
            {
                "model": "4B",
                "config": "kl_l_kg4",
                "baseline": ROOT / "4b/config_11/checkpoint-1542/trainer_state.json",
                "path": None,
                "placeholder": True,
            },
        ],
    },
    {
        "id": "sampled",
        "series": [
            {
                "model": "1.7B",
                "config": "kl20_g",
                "baseline": ROOT / "17b_poc/config_11/trainer_state.json",
                "path": None,
                "placeholder": True,
            },
            {
                "model": "1.7B",
                "config": "kl_l_kg4",
                "baseline": ROOT / "17b_poc/config_11/trainer_state.json",
                "path": ROOT / "17b_poc/config_11_layerall_headgroup4_17b/checkpoint-154/trainer_state.json",
            },
            {
                "model": "4B",
                "config": "kl20_g",
                "baseline": ROOT / "4b_poc/config_11/checkpoint-154/trainer_state.json",
                "path": None,
                "placeholder": True,
            },
            {
                "model": "4B",
                "config": "kl_l_kg4",
                "baseline": ROOT / "4b_poc/config_11/checkpoint-154/trainer_state.json",
                "path": ROOT / "4b_poc/config_11_layerall_headgroup4/checkpoint-154/trainer_state.json",
            },
        ],
    },
]


def series_legend_label(model: str, config: str, *, placeholder: bool = False) -> str:
    suffix = r"$^\dagger$" if placeholder else ""
    return rf"{model}: {CONFIG_LABELS[config]}{suffix}"


def load_train_curve(path: Path) -> tuple[list[float], list[float]]:
    with open(path) as f:
        state = json.load(f)
    epochs, losses = [], []
    for entry in state["log_history"]:
        if "loss" in entry and "eval_loss" not in entry:
            epochs.append(entry["epoch"])
            losses.append(entry["loss"])
    return epochs, losses


def compute_delta(baseline_path: Path, compressed_path: Path) -> tuple[list[float], list[float]]:
    base_epochs, base_losses = load_train_curve(baseline_path)
    comp_epochs, comp_losses = load_train_curve(compressed_path)
    n = min(len(base_losses), len(comp_losses))
    return base_epochs[:n], [comp_losses[i] - base_losses[i] for i in range(n)]


def placeholder_curve(baseline_path: Path) -> tuple[list[float], list[float]]:
    epochs, _ = load_train_curve(baseline_path)
    return epochs, [0.0] * len(epochs)


def resolve_curve(item: dict) -> tuple[list[float], list[float], bool, bool]:
    baseline = item["baseline"]
    if item.get("placeholder") or item.get("path") is None:
        return placeholder_curve(baseline), True, False
    path = item["path"]
    if not path.exists():
        print(f"Warning: missing {path}, using placeholder")
        return placeholder_curve(baseline), True, False
    return compute_delta(baseline, path), False, item.get("partial", False)


def _rel_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(ROOT.parent.parent))
    except ValueError:
        return str(path)


def build_series_record(item: dict) -> dict:
    (epochs, deltas), is_ph, partial = resolve_curve(item)
    return {
        "model": item["model"],
        "config": item["config"],
        "baseline": _rel_path(item["baseline"]),
        "path": _rel_path(item.get("path")),
        "placeholder": is_ph,
        "partial": partial,
        "legend_label": series_legend_label(item["model"], item["config"], placeholder=is_ph),
        "epochs": [round(e, 6) for e in epochs],
        "deltas": [round(d, 6) for d in deltas],
        "final_delta": round(deltas[-1], 6) if deltas else 0.0,
    }


def export_plot_data(out_path: Path = DATA_JSON) -> Path:
    payload = {
        "description": "Δ_train(Ω) = L_compressed − L_Config11; combined 1.7B + 4B",
        "config_labels": CONFIG_LABELS,
        "panels": [],
    }
    for panel in PANELS:
        payload["panels"].append(
            {
                "id": panel["id"],
                "series": [build_series_record(item) for item in panel["series"]],
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return out_path


def auto_ylim(all_deltas: list[list[float]], pad_frac: float = 0.08) -> tuple[float, float]:
    vals = [d for deltas in all_deltas for d in deltas if deltas]
    if not vals:
        return (-0.05, 0.05)
    lo, hi = min(vals), max(vals)
    span = hi - lo or 0.01
    pad = span * pad_frac
    return lo - pad, hi + pad


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
            "axes.edgecolor": C_GRID,
            "axes.labelcolor": C_TEXT,
            "text.color": C_TEXT,
            "xtick.color": C_TEXT,
            "ytick.color": C_TEXT,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": FS_TICK,
            "font.weight": "bold",
            "axes.labelsize": FS_AXIS_LABEL,
            "axes.labelweight": "bold",
            "xtick.labelsize": FS_TICK,
            "ytick.labelsize": FS_TICK,
            "legend.fontsize": FS_LEGEND,
            "savefig.facecolor": C_BG,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _bold_text(obj) -> None:
    if hasattr(obj, "set_fontweight"):
        obj.set_fontweight("bold")
    if hasattr(obj, "set_color"):
        obj.set_color(C_TEXT)


def _bold_ticks(ax) -> None:
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        _bold_text(label)


def _shade_worse_gradient(ax, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    x0, x1 = xlim
    yhi = ylim[1]
    if yhi <= 0:
        return
    grad = np.linspace(0, 1, 128).reshape(-1, 1)
    grad = np.repeat(grad, 2, axis=1)
    ax.imshow(
        grad,
        extent=(x0, x1, 0, yhi),
        origin="lower",
        aspect="auto",
        cmap=MACARON_WORSE_CMAP,
        vmin=0,
        vmax=1,
        zorder=1,
        interpolation="bicubic",
    )


def _annotate_end_values(ax, entries: list[tuple[float, float, str]]) -> None:
    if not entries:
        return
    entries.sort(key=lambda e: e[1])
    n = len(entries)
    for i, (x, y, text) in enumerate(entries):
        dy_pts = (i - (n - 1) / 2) * 12
        ann = ax.annotate(
            text,
            xy=(x, y),
            xytext=(10, dy_pts),
            textcoords="offset points",
            fontsize=FS_TICK,
            fontweight="bold",
            color=C_TEXT,
            va="center",
            ha="left",
            clip_on=False,
        )
        _bold_text(ann)


def plot_delta_panel(
    ax,
    panel: dict,
    *,
    ylim: tuple[float, float],
    xlim: tuple[float, float],
) -> None:
    end_entries: list[tuple[float, float, str]] = []

    for i, item in enumerate(panel["series"]):
        (epochs, deltas), is_ph, partial = resolve_curve(item)
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        model_ls = "--" if item["model"] == "4B" else "-"
        ls = (0, (2, 2)) if is_ph else ((0, (4, 2.5)) if partial else model_ls)

        ax.plot(
            epochs,
            deltas,
            color=C_PLACEHOLDER if is_ph else color,
            linewidth=1.2 if is_ph else 1.4,
            linestyle=ls,
            marker="o" if not is_ph else None,
            markersize=3.0,
            markevery=1,
            alpha=0.55 if is_ph else (0.8 if partial else 0.95),
            markerfacecolor=color,
            markeredgecolor=C_BG,
            markeredgewidth=0.5,
            zorder=3,
        )
        if not is_ph:
            end_entries.append((epochs[-1], deltas[-1], f"{deltas[-1]:+.3f}"))

    ylab = ax.set_ylabel(Y_LABEL, fontweight="bold", color=C_TEXT)
    _bold_text(ylab)
    ax.set_xlabel("Epoch", fontweight="bold", color=C_TEXT)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axisbelow(True)
    _shade_worse_gradient(ax, xlim, ylim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(length=3, colors=C_TEXT)
    _bold_ticks(ax)
    _annotate_end_values(ax, end_entries)


def collect_panel_limits(panel: dict) -> tuple[list[list[float]], list[list[float]], float, float]:
    epochs_list, deltas_list = [], []
    x_start = float("inf")
    x_end = 0.0
    for item in panel["series"]:
        (epochs, deltas), is_ph, _ = resolve_curve(item)
        if is_ph:
            continue
        epochs_list.append(epochs)
        deltas_list.append(deltas)
        x_start = min(x_start, epochs[0])
        x_end = max(x_end, epochs[-1])
    if x_start == float("inf"):
        epochs, _ = load_train_curve(panel["series"][0]["baseline"])
        x_start, x_end = epochs[0], epochs[-1]
    x_pad = (x_end - x_start) * 0.22 if x_end > x_start else 0.08
    return epochs_list, deltas_list, x_start, x_end + x_pad


def build_shared_legend_handles() -> list[Line2D]:
    handles: list[Line2D] = []
    for i, (model, config) in enumerate(SHARED_LEGEND):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        model_ls = "--" if model == "4B" else "-"
        label = series_legend_label(model, config, placeholder=False)
        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=1.4,
                linestyle=model_ls,
                marker="o",
                markersize=3.0,
                markerfacecolor=color,
                markeredgecolor=C_BG,
                markeredgewidth=0.5,
                label=label,
            )
        )
    return handles


def _attach_shared_legend(fig, handles: list[Line2D]) -> None:
    legend = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.98),
        ncol=2,
        frameon=False,
        handlelength=2.0,
        columnspacing=1.4,
        borderpad=0.2,
    )
    for text in legend.get_texts():
        _bold_text(text)


def _attach_footnote(fig) -> None:
    fig.text(
        0.12,
        0.04,
        r"$^\dagger$ placeholder (data unavailable) · solid = 1.7B · dashed = 4B",
        fontsize=FS_TICK,
        fontweight="bold",
        color=C_TEXT,
    )


def plot_panel_figure(
    panel: dict,
    out_dir: Path,
    *,
    stem: str,
) -> tuple[Path, Path]:
    _setup_style()

    fig, ax = plt.subplots(1, 1, figsize=(4.0, 3.0))
    fig.subplots_adjust(left=0.14, right=0.88, top=0.78, bottom=0.24)

    _, del_list, x_start, x_end = collect_panel_limits(panel)
    ylim = auto_ylim(del_list)
    plot_delta_panel(ax, panel, ylim=ylim, xlim=(x_start, x_end))

    _attach_shared_legend(fig, build_shared_legend_handles())
    _attach_footnote(fig)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def plot_all(out_dir: Path) -> list[tuple[Path, Path]]:
    stems = [
        (PANELS[0], "loss_delta_full"),
        (PANELS[1], "loss_delta_sampled"),
    ]
    return [plot_panel_figure(panel, out_dir, stem=stem) for panel, stem in stems]


if __name__ == "__main__":
    data_path = export_plot_data()
    print(f"Saved: {data_path}")

    for png, pdf in plot_all(FIGURES_DIR):
        print(f"Saved: {png}")
        print(f"Saved: {pdf}")
