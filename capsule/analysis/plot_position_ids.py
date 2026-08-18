import matplotlib.pyplot as plt
import numpy as np


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#fbfbfc",
            "axes.facecolor": "#fbfbfc",
            "axes.edgecolor": "#c9cbd1",
            "axes.labelcolor": "#000000",
            "text.color": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "font.size": 8,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.handlelength": 1.6,
            "legend.labelspacing": 0.4,
            "font.weight": "bold",
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
        }
    )


def plot_position_ids_base_version() -> None:
    """
    Paper-ready schematic:
    - X axis: overall context order (system prompt → resources → conversations)
    - Y axis: position IDs (with indices)
    - Conversations continue right after system prompt (resources have their own local IDs)
    """

    # ---- Data setup (edit these lengths as needed) ----
    # Shortened to fit better in two-column paper layouts
    system_prompt = {"name": "[system prompt]", "len": 160}
    resources = [
        {"name": "[Resource 1]", "len": 120},
        {"name": "[Resource 2]", "len": 100},
        {"name": "[Resource 3]", "len": 200},
    ]
    conversations = {"name": "[conversations]", "len": 200}

    blocks = [system_prompt, *resources, conversations]

    # ---- Colors (pastel, cohesive + paper-ready) ----
    # Keep both lines in one harmonious family; differentiate by tint.
    c_linear = "#7FAAD9"  # soft denim
    c_segment = "#C7A6E2"  # lilac
    c_grid = "#e6e7eb"
    c_text_muted = "#000000"
    # Muted “wash” backgrounds: consistent lightness, low saturation.
    resource_spans = ["#F6EEF6", "#EEF4FF", "#EEF8F3", "#FFF4EA", "#F1F1FB", "#F7F3EA"]

    _setup_style()
    # Approximately square (two-column friendly)
    fig, ax = plt.subplots(figsize=(5.8, 5.8), constrained_layout=False)
    # extra room for 3 compact rows of x labels + title
    fig.subplots_adjust(bottom=0.38, top=0.90, left=0.14, right=0.98)

    # ---- Compute x-ranges for each block along the overall context ----
    starts = []
    ends = []
    current = 0
    for b in blocks:
        starts.append(current)
        current += b["len"]
        ends.append(current)
    total_tokens = current

    # ---- Background spans ----
    # Requirement: resources get colorful backgrounds; system prompt + conversations stay transparent
    sys_start, sys_end = starts[0], ends[0]
    convo_start, convo_end = starts[-1], ends[-1]

    for i, r in enumerate(resources, start=1):
        x0, x1 = starts[i], ends[i]
        ax.axvspan(
            x0,
            x1,
            color=resource_spans[(i - 1) % len(resource_spans)],
            alpha=0.95,
            zorder=0,
        )

    # ---- Linear position IDs (reference): y = overall token index ----
    x_vals = np.arange(total_tokens + 1)
    y_linear = x_vals.copy()
    ax.plot(
        x_vals,
        y_linear,
        color=c_linear,
        linewidth=1.4,
        marker="s",
        markersize=3.2,
        markerfacecolor="#fbfbfc",
        markeredgewidth=0.8,
        markeredgecolor=c_linear,
        solid_capstyle="round",
        label="Linear position IDs",
        zorder=2,
    )

    # ---- Segmented position IDs (actual schematic) ----
    # system prompt: local IDs 0..len-1
    # resources: each resource local IDs 0..len-1 (independent)
    # conversations: IDs continue from system prompt end (consecutive)
    arrow_props = dict(arrowstyle="-", color="#000000", lw=0.9)
    connector_props = dict(arrowstyle="-", color="#000000", lw=1.0, linestyle=(0, (3, 3)))

    def fmt_range(start: int, end: int) -> str:
        return f"[{start},{end})"

    def plot_segment(x0: int, x1: int, y0: int, y1: int, *, color: str, marker: str) -> None:
        xs = np.arange(x0, x1 + 1)
        ys = np.linspace(y0, y1, num=len(xs))
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=1.4,
            marker=marker,
            markersize=3.2,
            markerfacecolor="#fbfbfc",
            markeredgewidth=0.8,
            markeredgecolor=color,
            zorder=4,
        )

    # system prompt segment
    # Add label once for legend
    plot_segment(
        sys_start,
        sys_end,
        0,
        system_prompt["len"],
        color=c_segment,
        marker="s",
    )
    seg_handle = ax.lines[-1]
    seg_handle.set_label("position-independent IDs")

    # Requirement: under x-axis show Part → Linear IDs → Independent IDs,
    # with bold black text. Use light backgrounds to highlight ID categories.
    part_y = -0.045
    linear_y = -0.112
    indep_y = -0.175
    id_bbox_linear = dict(boxstyle="round,pad=0.14", fc="#EAF2FF", ec="none", alpha=1.0)
    id_bbox_indep = dict(boxstyle="round,pad=0.14", fc="#F3ECFF", ec="none", alpha=1.0)

    # resources segments (each starts at 0)
    for i, r in enumerate(resources, start=1):
        x0, x1 = starts[i], ends[i]
        plot_segment(x0, x1, 0, r["len"], color=c_segment, marker="s")

        # resource boundary line
        ax.axvline(x=x0, color=c_segment, linestyle=":", alpha=0.35, zorder=1)

        # range labels are handled below the x-axis (two-row x labeling)

    # conversations segment: consecutive to system prompt
    convo_y0 = system_prompt["len"]
    convo_y1 = system_prompt["len"] + conversations["len"]
    plot_segment(convo_start, convo_end, convo_y0, convo_y1, color=c_segment, marker="s")

    # ---- Clean continuity cue (system → conversations are consecutive IDs) ----
    # Even though resources appear between them in the context, conversation IDs pick up at sys_end_id.
    ax.annotate(
        "",
        xy=(convo_start, convo_y0),
        xytext=(sys_end, system_prompt["len"]),
        arrowprops=connector_props,
        zorder=10,
        annotation_clip=False,
    )
    ax.text(
        (sys_end + convo_start) / 2,
        system_prompt["len"] + max(10, 0.02 * max(total_tokens, convo_y1)),
        "continuous IDs",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color=c_text_muted,
        zorder=11,
    )

    # ---- X-axis labels (Part + Linear IDs + Independent IDs) ----
    xticks = []
    ref_range_labels = []
    pi_range_labels = []
    part_labels = []
    xticks.append((sys_start + sys_end) / 2)
    ref_range_labels.append(fmt_range(sys_start, sys_end))
    pi_range_labels.append(fmt_range(0, system_prompt["len"]))
    part_labels.append(system_prompt["name"])

    for i, r in enumerate(resources, start=1):
        xticks.append((starts[i] + ends[i]) / 2)
        ref_range_labels.append(fmt_range(starts[i], ends[i]))
        pi_range_labels.append(fmt_range(0, r["len"]))
        part_labels.append(r["name"])

    xticks.append((convo_start + convo_end) / 2)
    ref_range_labels.append(fmt_range(convo_start, convo_end))
    pi_range_labels.append(fmt_range(convo_y0, convo_y1))
    part_labels.append(conversations["name"])

    ax.set_xticks(xticks)
    # Row 1 (closest to axis): Part names
    ax.set_xticklabels([""] * len(xticks))
    ax.tick_params(axis="x", length=0, pad=0, labelsize=9.5)

    for x, label in zip(xticks, part_labels):
        ax.text(
            x,
            part_y,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color="#000000",
            clip_on=False,
        )

    # Full-row highlights for numeric IDs (clean category separation)
    for y, fc in [(linear_y, "#EAF2FF"), (indep_y, "#F3ECFF")]:
        ax.text(
            0.5,
            y,
            "",
            transform=ax.get_xaxis_transform(),
            bbox=dict(boxstyle="square,pad=0.42", fc=fc, ec="none", alpha=1.0),
            zorder=0,
            clip_on=False,
        )

    # Row 2: Linear IDs (reference ranges)
    for x, label in zip(xticks, ref_range_labels):
        ax.text(
            x,
            linear_y,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color="#000000",
            bbox=id_bbox_linear,
            clip_on=False,
        )

    # Row 3: Independent IDs (per-part ranges)
    for x, label in zip(xticks, pi_range_labels):
        ax.text(
            x,
            indep_y,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color="#000000",
            bbox=id_bbox_indep,
            clip_on=False,
        )

    # ---- Y-axis: Position IDs with indices ----
    ax.set_ylabel("Physical Token Indices")
    ax.yaxis.grid(True, color=c_grid, linewidth=1.0)
    ax.set_axisbelow(True)

    # Clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Title
    ax.set_title("Position IDs", pad=10)
    ax.set_xlabel("")

    # Limits and breathing room for below-axis annotations (avoid right overflow)
    ax.set_xlim(-2, total_tokens + 2)
    ax.set_ylim(-2, max(total_tokens, convo_y1) * 1.02)

    # Legend (minimal)
    leg = ax.legend(loc="upper left", frameon=False)
    for t in leg.get_texts():
        t.set_color("#000000")

    # Save assets (PNG + PDF)
    from pathlib import Path

    out_dir = Path(__file__).resolve().parent
    png_path = out_dir / "pos_ids_comparison.png"
    pdf_path = out_dir / "pos_ids_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    plot_position_ids_base_version()