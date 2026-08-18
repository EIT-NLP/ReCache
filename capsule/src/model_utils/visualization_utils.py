import sys
import os
import math
from pathlib import Path
import torch
import matplotlib

# Headless-safe defaults: pyplot must not bind a GUI backend before this runs.
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

import numpy as np
import matplotlib.pyplot as plt
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from transformers.utils import logging

logger = logging.get_logger(__name__)
from datetime import datetime
timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M')


def _default_kv_cache_keep_save_path() -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    return f"./masks/kv_cache_keep_{ts}.png"

COLOR_BLOCKED = '#FF6B6B'
COLOR_ALLOWED = '#69DB7C'
COLOR_CAPSULE = '#483D8B'
COLOR_TOOL = '#800080'
# Distinct colors for per-tool start/end lines (cycles for many tools).
PER_TOOL_BOUNDARY_COLORS = (
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
    "#f781bf",
    "#66c2a5",
    "#fc8d62",
    "#8da0cb",
)


def visualize_position_ids(position_ids: torch.Tensor, save_path: str = f"./masks/position_ids_{timestamp}.png"):
    # 直接可视化 position_ids 的值随物理索引的变化
    pos_data = position_ids.squeeze().detach().cpu().numpy()
    plt.figure(figsize=(10, 5))
    plt.plot(pos_data)
    plt.title("Position ID vs Physical Token Index")
    plt.xlabel("Physical Token Index")
    plt.ylabel("Position ID Value")
    plt.grid(True)
    plt.show()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    sys.exit(0)
    
def visualize_rope(
    cos: torch.Tensor,
    save_path: str = f"./masks/rope_{timestamp}.png"
):
    matplotlib.use('Agg')
    cos_f32 = cos.squeeze(0).to(torch.float32)
    similarity = torch.matmul(cos_f32, cos_f32.T)
    plt.figure(figsize=(10, 10))
    plt.imshow(similarity.detach().cpu().numpy(), cmap='magma')
    plt.colorbar(label="RoPE ID Alignment (1.0 = Same Logic Position)")
    plt.title("Visualizing Position ID Overlaps")
    plt.xlabel("Physical Token Index")
    plt.ylabel("Physical Token Index")
    # Save the file
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    sys.exit(0)

def visualize_attention_mask(
    attention_mask: torch.Tensor,
    capsule_indices: Optional[torch.Tensor] = None,
    tool_boundaries: Optional[torch.Tensor] = None,
    per_tool_boundaries: Optional[torch.Tensor] = None,
    save_path: str = f"./masks/attention_mask_{timestamp}.png",
    title: str = "ATTENTION MASK DEBUG: Q-K CELL MATRIX",
):
    mask = (attention_mask[0, 0] if attention_mask.dim() == 4
            else attention_mask[0]).detach().cpu().float().numpy()
    q_len, kv_len = mask.shape

    has_caps = capsule_indices is not None
    if has_caps:
        caps = capsule_indices[0].detach().cpu().numpy()
        q_caps, k_caps = caps[-q_len:], caps[:kv_len]
        q_cap_ix, k_cap_ix = np.where(q_caps > 0)[0], np.where(k_caps > 0)[0]
        logger.info(
            f"[visualization] capsule tokens: q={len(q_cap_ix)} (of {q_len}), "
            f"k={len(k_cap_ix)} (of {kv_len})"
        )
        for q in q_cap_ix:
            row = mask[int(q), :]
            logger.debug(
                f"Capsule query q={q}: min={row.min():.4g} max={row.max():.4g} "
                f"n_visible={(row > -1e4).sum()} "
                f"cap_keys={[round(mask[int(q), int(k)], 4) for k in k_cap_ix]}"
            )
        for k in k_cap_ix:
            col = mask[:, int(k)]
            logger.debug(
                f"Capsule key k={k}: min={col.min():.4g} max={col.max():.4g} "
                f"n_visible={(col > -1e4).sum()}"
            )

    fig, ax = plt.subplots(figsize=(15, 15), facecolor='white')
    ax.set_facecolor('white')

    binary_mask = np.clip((mask > -1e4).astype(float), 0.0, 1.0)
    visible_k_cap_ix: list[int] = []
    visible_q_cap_ix: list[int] = []
    ax.imshow(binary_mask, cmap=ListedColormap([COLOR_BLOCKED, COLOR_ALLOWED]),
              interpolation='nearest', aspect='equal', vmin=0.0, vmax=1.0)
    if has_caps:
        # Only highlight capsule positions that this mask actually allows.
        visible_k_cap_ix = [int(k) for k in k_cap_ix if binary_mask[:, int(k)].max() > 0.5]
        visible_q_cap_ix = [int(q) for q in q_cap_ix if binary_mask[int(q), :].max() > 0.5]
        for q in visible_q_cap_ix:
            for k in visible_k_cap_ix:
                if mask[q, k] > -1e4:
                    ax.add_patch(plt.Rectangle((k, q), 1, 1, facecolor=COLOR_ALLOWED,
                                 edgecolor='none', zorder=2))

    ax.set_xlabel('Key Positions (k)', fontsize=14, weight='bold', labelpad=15)
    y_labelpad = 60 if has_caps and (visible_k_cap_ix or visible_q_cap_ix) else 15
    ax.set_ylabel('Query Positions (q)', fontsize=14, weight='bold',
                  labelpad=y_labelpad)
    ax.tick_params(axis='y', colors='black', labelsize=12, width=2,
                   pad=45 if has_caps and visible_q_cap_ix else 10)
    ax.tick_params(axis='x', colors='black', labelsize=12, width=2, pad=10)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_weight('bold')

    if kv_len <= 128:
        ax.set_xticks(np.arange(-.5, kv_len, 1), minor=True)
        ax.set_yticks(np.arange(-.5, q_len, 1), minor=True)
        ax.grid(which='minor', color='black', linestyle='-', linewidth=0.7, alpha=0.4)

    if has_caps and (visible_k_cap_ix or visible_q_cap_ix):
        # for k in k_cap_ix:
        #     ax.axvline(x=k, color=COLOR_CAPSULE, linewidth=0.8, alpha=0.85)
        # for q in q_cap_ix:
        #     ax.axhline(y=q, color=COLOR_CAPSULE, linewidth=0.8, alpha=0.85)
        divider = make_axes_locatable(ax)
        span_hw = max(1, kv_len // 500)

        ax_top = divider.append_axes("top", size="3%", pad=0.2)
        ax_top.set_facecolor('white')
        ax_top.set_xlim(-0.5, kv_len - 0.5)
        ax_top.set_ylim(0, 1)
        for k in visible_k_cap_ix:
            ax_top.axvspan(k - span_hw, k + span_hw, color=COLOR_CAPSULE)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        ax_top.set_title('KEY TYPES: BOLD = CAPSULE, WHITE = RAW',
                         fontsize=14, weight='bold', pad=15)

        ax_left = divider.append_axes("left", size="3%", pad=0.1)
        ax_left.set_facecolor('white')
        ax_left.set_xlim(0, 1)
        ax_left.set_ylim(q_len - 0.5, -0.5)
        for q in visible_q_cap_ix:
            ax_left.axhspan(q - span_hw, q + span_hw, color=COLOR_CAPSULE)
        ax_left.set_xticks([])
        ax_left.set_yticks([])
        ax_left.set_ylabel('CAPSULE', fontsize=10, weight='bold', rotation=90,
                           labelpad=5)

    if tool_boundaries is not None:
        starts, ends = tool_boundaries[0, 0].item(), tool_boundaries[0, 1].item()
        ax.axvline(x=starts - 0.5, color=COLOR_TOOL, linewidth=4, linestyle='--')
        ax.axvline(x=ends - 0.5, color=COLOR_TOOL, linewidth=4, linestyle='--')

    per_tool_legend_lines: list[Line2D] = []
    if (
        per_tool_boundaries is not None
        and isinstance(per_tool_boundaries, torch.Tensor)
        and per_tool_boundaries.dim() == 3
        and per_tool_boundaries.shape[0] >= 1
    ):
        ptb0 = per_tool_boundaries[0].detach().cpu()
        n_tools = int(ptb0.shape[0])
        for t in range(n_tools):
            ts = int(ptb0[t, 0].item())
            te = int(ptb0[t, 1].item())
            if ts < 0 or te <= ts:
                continue
            color = PER_TOOL_BOUNDARY_COLORS[t % len(PER_TOOL_BOUNDARY_COLORS)]
            if ts < kv_len:
                ax.axvline(x=ts - 0.5, color=color, linewidth=2.2, linestyle="-", alpha=0.95, zorder=3)
            if te <= kv_len and te > 0:
                ax.axvline(x=te - 0.5, color=color, linewidth=2.2, linestyle=":", alpha=0.95, zorder=3)
            if len(per_tool_legend_lines) < 12:
                per_tool_legend_lines.append(
                    Line2D(
                        [0],
                        [0],
                        color=color,
                        linestyle="-",
                        linewidth=2.2,
                        label=f"Tool {t} start / end",
                    )
                )

    fig.suptitle(title,
                 fontsize=18, weight='bold', y=0.96)

    legend_elements = [
        Patch(facecolor=COLOR_BLOCKED, label='BLOCKED (0)'),
        Patch(facecolor=COLOR_ALLOWED, label='ALLOWED (1)'),
    ]
    if has_caps and (visible_k_cap_ix or visible_q_cap_ix):
        legend_elements += [
            Patch(facecolor='white', edgecolor='black', label='RAW TOKEN'),
            Patch(facecolor=COLOR_CAPSULE, label='CAPSULE TOKEN (visible in mask)'),
        ]
    if tool_boundaries is not None:
        legend_elements.append(
            Line2D([0], [0], color=COLOR_TOOL, linestyle='--', linewidth=4,
                   label='TOOL BOUNDARY'))
    legend_elements.extend(per_tool_legend_lines)

    leg = ax.legend(handles=legend_elements, loc='upper left',
                    bbox_to_anchor=(1.05, 1), framealpha=1.0,
                    facecolor='white', edgecolor='black', fontsize=12)
    for text in leg.get_texts():
        text.set_weight('bold')

    dpi = max(200, min(500, (kv_len + 9) // 10))
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    sys.exit(0)


def _grid_from_config(
    num_layers: int,
    num_heads: int,
    compression_layers: str | list,
    compression_heads: str | list,
) -> np.ndarray:
    """Build (num_layers, num_heads) grid: 1 = compression, 0 = causal-only."""
    comp_layers = set(range(num_layers)) if compression_layers == "all" else set(compression_layers or [])
    comp_heads = set(range(num_heads)) if compression_heads == "all" else set(compression_heads or [])
    grid = np.zeros((num_layers, num_heads), dtype=np.float32)
    for l in range(num_layers):
        for h in range(num_heads):
            grid[l, h] = 1.0 if (l in comp_layers and h in comp_heads) else 0.0
    return grid


def visualize_compression_dynamic_attn_assignment(
    num_layers: int,
    num_heads: int,
    compression_layers: str | list,
    compression_heads: str | list,
    assignment_grid: Optional[np.ndarray] = None,
    save_path: str = f"./masks/compression_layers_heads_{timestamp}.png",
    title: Optional[str] = None,
    zero_label: str = "Causal only",
    one_label: str = "Compression",
):
    """
    Plot layer x head grid for compression_dynamic.visualize_attn_scores:
    GREEN = compression mask, RED = causal-only.
    Use assignment_grid when provided (from forward), else derive from config.
    """
    matplotlib.use("Agg")
    if assignment_grid is not None:
        grid = np.asarray(assignment_grid, dtype=np.float32)
        num_layers, num_heads = grid.shape
        title = title or "Recorded in forward (matches effective layer/head overrides)"
    else:
        grid = _grid_from_config(num_layers, num_heads, compression_layers, compression_heads)
        title = title or f"From config (layers={compression_layers}, heads={compression_heads})"

    fig, ax = plt.subplots(figsize=(14, max(8, num_layers * 0.25)), facecolor="white")
    ax.set_facecolor("white")
    im = ax.imshow(grid, cmap=ListedColormap([COLOR_BLOCKED, COLOR_ALLOWED]), aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xlabel("Head index", fontsize=14, weight="bold")
    ax.set_ylabel("Layer index", fontsize=14, weight="bold")
    ax.set_title("Layer/head mask assignment\n" + title, fontsize=12, weight="bold")
    ax.set_xticks(np.arange(num_heads))
    ax.set_yticks(np.arange(num_layers))
    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_ticks([0.25, 0.75])
    cbar.set_ticklabels([zero_label, one_label])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"[visualize_compression_dynamic_attn_assignment] saved {save_path} ({title})")


def _binary_attention_mask_np(mask: np.ndarray) -> np.ndarray:
    return np.clip((mask > -1e4).astype(np.float32), 0.0, 1.0)


def _cluster_identical_head_masks(binary: np.ndarray) -> List[Tuple[List[int], np.ndarray]]:
    """Group heads that share the same (q, kv) visibility pattern."""
    num_heads = int(binary.shape[0])
    clusters: List[Tuple[List[int], np.ndarray]] = []
    for h in range(num_heads):
        for heads, rep in clusters:
            if np.array_equal(binary[h], rep):
                heads.append(h)
                break
        else:
            clusters.append(([h], binary[h]))
    return clusters


def _suffix_tools_crop_bounds(
    tool_boundaries: Optional[torch.Tensor],
    per_tool_boundaries: Optional[torch.Tensor],
    q_len: int,
    kv_len: int,
) -> Tuple[int, int, int, int]:
    """Crop for suffix queries attending into the tools key region: (q0, q1, k0, k1)."""
    k_start, k_end = 0, kv_len
    q_start = 0
    if (
        tool_boundaries is not None
        and isinstance(tool_boundaries, torch.Tensor)
        and tool_boundaries.dim() == 2
        and tool_boundaries.shape[1] == 2
    ):
        tb = tool_boundaries[0].detach().cpu()
        k_start = int(tb[0].item())
        k_end = int(tb[1].item())
        q_start = k_end
    elif (
        per_tool_boundaries is not None
        and isinstance(per_tool_boundaries, torch.Tensor)
        and per_tool_boundaries.dim() == 3
    ):
        ptb = per_tool_boundaries[0].detach().cpu()
        valid = ptb[:, 0] >= 0
        if bool(valid.any().item()):
            k_start = int(ptb[valid, 0].min().item())
            k_end = int(ptb[valid, 1].max().item())
            q_start = k_end
    q_start = max(0, min(q_start, q_len))
    k_start = max(0, min(k_start, kv_len))
    k_end = max(k_start, min(k_end, kv_len))
    return q_start, q_len, k_start, k_end


def _head_assignment_label(
    head_idx: int,
    layerwise_head_keep_heads: Optional[Sequence[int] | str],
    assignment_row: Optional[np.ndarray],
) -> str:
    kept = False
    if assignment_row is not None and head_idx < len(assignment_row):
        kept = float(assignment_row[head_idx]) == 0.0
    elif layerwise_head_keep_heads == "all":
        kept = True
    elif isinstance(layerwise_head_keep_heads, (list, tuple)):
        kept = head_idx in layerwise_head_keep_heads
    return "kept" if kept else "strict"


def _format_head_list(heads: List[int]) -> str:
    if len(heads) <= 10:
        return ",".join(str(h) for h in heads)
    return f"{heads[0]},{heads[1]},…,{heads[-1]} ({len(heads)} heads)"


def _highlight_visible_unmask_spans(
    ax: plt.Axes,
    binary_qk: np.ndarray,
    per_tool_unmask_spans: Optional[torch.Tensor],
    k_offset: int,
    full_kv_len: int,
) -> None:
    """Widen designated unmask spans: solid green when visible, dashed green when blocked."""
    if per_tool_unmask_spans is None or not isinstance(per_tool_unmask_spans, torch.Tensor):
        return
    span_hw = max(2, full_kv_len // 400)
    ums = per_tool_unmask_spans[0].detach().cpu()
    k_len = binary_qk.shape[1]
    for t in range(int(ums.shape[0])):
        for s in range(int(ums.shape[1])):
            us = int(ums[t, s, 0].item())
            ue = int(ums[t, s, 1].item())
            if us < 0 or ue <= us:
                continue
            k0 = us - k_offset
            k1 = ue - k_offset
            if k1 <= 0 or k0 >= k_len:
                continue
            k0c = max(0, k0)
            k1c = min(k_len, k1)
            if k1c <= k0c:
                continue
            visible = float(binary_qk[:, k0c:k1c].max()) > 0.5
            left = k0 - span_hw
            right = k1 + span_hw
            if visible:
                ax.axvspan(
                    left,
                    right,
                    facecolor=COLOR_ALLOWED,
                    edgecolor="black",
                    linewidth=0.8,
                    alpha=0.85,
                    zorder=5,
                )
            else:
                ax.axvspan(
                    left,
                    right,
                    facecolor="none",
                    edgecolor=COLOR_ALLOWED,
                    linewidth=1.2,
                    linestyle="--",
                    alpha=0.95,
                    zorder=5,
                )


def _highlight_visible_capsule_keys(
    ax: plt.Axes,
    binary_qk: np.ndarray,
    capsule_indices: Optional[torch.Tensor],
    k_offset: int,
    full_kv_len: int,
) -> None:
    """Widen capsule key columns that suffix queries can attend to (e.g. every_n_tokens)."""
    if capsule_indices is None or not isinstance(capsule_indices, torch.Tensor):
        return
    span_hw = max(1, full_kv_len // 800)
    caps = capsule_indices[0].detach().cpu().numpy()
    k_len = binary_qk.shape[1]
    for k in range(int(caps.shape[0])):
        if caps[k] <= 0:
            continue
        kd = k - k_offset
        if kd < 0 or kd >= k_len:
            continue
        if float(binary_qk[:, kd].max()) < 0.5:
            continue
        ax.axvspan(
            kd - span_hw + 0.5,
            kd + span_hw + 0.5,
            color=COLOR_ALLOWED,
            alpha=0.55,
            zorder=4,
        )


def _draw_mask_heatmap(
    ax: plt.Axes,
    binary_qk: np.ndarray,
    cmap: ListedColormap,
    *,
    title: str,
    per_tool_unmask_spans: Optional[torch.Tensor] = None,
    capsule_indices: Optional[torch.Tensor] = None,
    k_offset: int = 0,
    full_kv_len: int,
    xlabel: str = "Key pos",
    ylabel: str = "Query pos",
    show_keep_overlays: bool = True,
) -> None:
    ax.imshow(
        binary_qk,
        cmap=cmap,
        interpolation="nearest",
        aspect="equal",
        vmin=0.0,
        vmax=1.0,
    )
    if show_keep_overlays:
        _highlight_visible_capsule_keys(
            ax, binary_qk, capsule_indices, k_offset=k_offset, full_kv_len=full_kv_len
        )
        _highlight_visible_unmask_spans(
            ax, binary_qk, per_tool_unmask_spans, k_offset=k_offset, full_kv_len=full_kv_len
        )
    ax.set_title(title, fontsize=10, weight="bold")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)


def _mask_legend_elements(*, include_keep_overlays: bool = True) -> List:
    elements = [
        Patch(facecolor=COLOR_BLOCKED, label="Masked"),
        Patch(facecolor=COLOR_ALLOWED, label="Allowed (mask)"),
    ]
    if include_keep_overlays:
        elements.extend([
            Patch(facecolor=COLOR_ALLOWED, alpha=0.55, label="Capsule key (visible)"),
            Patch(facecolor=COLOR_ALLOWED, edgecolor="black", label="Unmask span (visible)"),
            Line2D([0], [0], color=COLOR_ALLOWED, linestyle="--", label="Unmask span (blocked)"),
        ])
    return elements


def visualize_attention_mask_per_head(
    attention_mask_4d: np.ndarray,
    layer_idx: int = 0,
    save_path: str = f"./masks/attention_mask_per_head_{timestamp}.png",
    tool_boundaries: Optional[torch.Tensor] = None,
    per_tool_boundaries: Optional[torch.Tensor] = None,
    per_tool_unmask_spans: Optional[torch.Tensor] = None,
    capsule_indices: Optional[torch.Tensor] = None,
    layerwise_head_keep_heads: Optional[Sequence[int] | str] = None,
    assignment_row: Optional[np.ndarray] = None,
    mask_kept_template: Optional[np.ndarray] = None,
    mask_strict_template: Optional[np.ndarray] = None,
):
    """
    Visualize per-head attention masks for one layer.

    - When ``mask_kept_template`` / ``mask_strict_template`` are provided, the top row
      compares the canonical kept vs strict masks. Strict panels omit green overlays so
      schema interiors stay visually blocked; kept panels overlay visible capsule keys
      and unmask spans.
    - When all heads match and no templates are passed: one full-resolution plot.
    - When heads differ: a grid of every head zoomed to suffix queries × tool keys.
    """
    matplotlib.use("Agg")
    mask = np.asarray(attention_mask_4d, dtype=np.float32)
    if mask.ndim == 4:
        mask = mask[0]
    num_heads, q_len, kv_len = mask.shape
    binary = _binary_attention_mask_np(mask)
    cmap = ListedColormap([COLOR_BLOCKED, COLOR_ALLOWED])
    heads_identical = num_heads == 1 or all(
        np.array_equal(binary[h], binary[0]) for h in range(1, num_heads)
    )
    q0, q1, k0, k1 = _suffix_tools_crop_bounds(
        tool_boundaries, per_tool_boundaries, q_len, kv_len
    )
    dpi = max(200, min(500, (kv_len + 9) // 10))

    has_templates = mask_kept_template is not None and mask_strict_template is not None
    kept_binary = (
        _binary_attention_mask_np(np.asarray(mask_kept_template, dtype=np.float32))
        if has_templates
        else None
    )
    strict_binary = (
        _binary_attention_mask_np(np.asarray(mask_strict_template, dtype=np.float32))
        if has_templates
        else None
    )

    if has_templates and heads_identical:
        fig, axes = plt.subplots(1, 2, figsize=(24, 12), facecolor="white")
        _draw_mask_heatmap(
            axes[0],
            strict_binary,
            cmap,
            title=f"Layer {layer_idx}: strict mask (no capsule / no unmask spans)",
            k_offset=0,
            full_kv_len=kv_len,
            xlabel="Key Positions (k)",
            ylabel="Query Positions (q)",
            show_keep_overlays=False,
        )
        _draw_mask_heatmap(
            axes[1],
            kept_binary,
            cmap,
            title=f"Layer {layer_idx}: kept-token mask",
            per_tool_unmask_spans=per_tool_unmask_spans,
            capsule_indices=capsule_indices,
            k_offset=0,
            full_kv_len=kv_len,
            xlabel="Key Positions (k)",
            ylabel="Query Positions (q)",
            show_keep_overlays=True,
        )
        fig.legend(
            handles=_mask_legend_elements(include_keep_overlays=True),
            loc="lower center",
            ncol=5,
            bbox_to_anchor=(0.5, 0.01),
            fontsize=9,
            framealpha=1.0,
        )
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close()
        logger.info(
            f"[visualize_attention_mask_per_head] saved {save_path} "
            f"(layer {layer_idx}, strict vs kept templates)"
        )
        return

    if heads_identical and not has_templates:
        fig, ax = plt.subplots(figsize=(15, 15), facecolor="white")
        ax.set_facecolor("white")
        _draw_mask_heatmap(
            ax,
            binary[0],
            cmap,
            title=(
                f"Layer {layer_idx}: identical across {num_heads} heads"
                if num_heads > 1
                else f"Layer {layer_idx}: head 0"
            ),
            per_tool_unmask_spans=per_tool_unmask_spans,
            capsule_indices=capsule_indices,
            k_offset=0,
            full_kv_len=kv_len,
            xlabel="Key Positions (k)",
            ylabel="Query Positions (q)",
        )
        ax.legend(
            handles=_mask_legend_elements(include_keep_overlays=True),
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            fontsize=9,
            framealpha=1.0,
        )
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close()
        logger.info(
            f"[visualize_attention_mask_per_head] saved {save_path} "
            f"(layer {layer_idx}, {num_heads} identical heads, full resolution)"
        )
        return

    ncols = min(num_heads, 8)
    nrows = (num_heads + ncols - 1) // ncols
    template_rows = 5 if has_templates else 0
    fig = plt.figure(
        figsize=(max(10, 5 * ncols), template_rows + 2.8 * nrows + (1 if has_templates else 0)),
        facecolor="white",
    )
    row_count = 2 if has_templates else 1
    height_ratios = ([template_rows, 2.8 * nrows] if has_templates else [2.8 * nrows])
    gs = GridSpec(row_count, 1, height_ratios=height_ratios, hspace=0.28)

    row_idx = 0
    if has_templates:
        tmpl_gs = gs[row_idx].subgridspec(1, 2, wspace=0.18)
        ax_strict = fig.add_subplot(tmpl_gs[0, 0])
        ax_kept = fig.add_subplot(tmpl_gs[0, 1])
        _draw_mask_heatmap(
            ax_strict,
            strict_binary,
            cmap,
            title="Strict mask template (schema blocked; no green overlays)",
            k_offset=0,
            full_kv_len=kv_len,
            show_keep_overlays=False,
        )
        _draw_mask_heatmap(
            ax_kept,
            kept_binary,
            cmap,
            title="Kept-token mask template",
            per_tool_unmask_spans=per_tool_unmask_spans,
            capsule_indices=capsule_indices,
            k_offset=0,
            full_kv_len=kv_len,
            show_keep_overlays=True,
        )
        row_idx += 1

    head_gs = gs[row_idx].subgridspec(nrows, ncols, hspace=0.45, wspace=0.3)
    for h in range(num_heads):
        ax = fig.add_subplot(head_gs[h // ncols, h % ncols])
        crop = binary[h, q0:q1, k0:k1]
        tag = _head_assignment_label(h, layerwise_head_keep_heads, assignment_row)
        _draw_mask_heatmap(
            ax,
            crop,
            cmap,
            title=f"H{h} ({tag})",
            per_tool_unmask_spans=per_tool_unmask_spans,
            capsule_indices=capsule_indices,
            k_offset=k0,
            full_kv_len=kv_len,
            xlabel="Tool key",
            ylabel="Suffix q",
            show_keep_overlays=(tag == "kept"),
        )

    title_suffix = (
        "top = strict vs kept templates | bottom = suffix×tools zoom per head"
        if has_templates
        else "suffix×tools zoom per head"
    )
    fig.suptitle(
        f"Layer {layer_idx}: per-head masks | {title_suffix}",
        fontsize=12,
        weight="bold",
    )
    fig.legend(
        handles=_mask_legend_elements(include_keep_overlays=True),
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=9,
        framealpha=1.0,
    )
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info(
        f"[visualize_attention_mask_per_head] saved {save_path} "
        f"(layer {layer_idx}, {num_heads} heads)"
    )
    sys.exit(0)


def save_attention_mask_to_file(
    attention_mask: torch.Tensor,
    capsule_indices: torch.Tensor,
    tool_boundaries: torch.Tensor = None,
    save_path: str = "attention_debug.pt"
):
    save_path = save_path if save_path is not None else f"attention_mask_data_{timestamp}.pt"
    torch.save({
        'attention_mask': attention_mask.cpu(),
        'capsule_indices': capsule_indices.cpu(),
        'tool_boundaries': tool_boundaries.cpu() if tool_boundaries is not None else None,
    }, save_path)


def _compression_lh_selection_grid(
    num_layers: int,
    num_heads: int,
    selected_layers: list | str,
    selected_heads: list | str,
) -> np.ndarray:
    """Binary (L,H): 1 iff this layer/head uses the compression mask after resolution."""
    sl = set(range(num_layers)) if selected_layers == "all" else set(int(x) for x in (selected_layers or []))
    sh = set(range(num_heads)) if selected_heads == "all" else set(int(x) for x in (selected_heads or []))
    g = np.zeros((num_layers, num_heads), dtype=np.float32)
    for li in range(num_layers):
        for hi in range(num_heads):
            if li in sl and hi in sh:
                g[li, hi] = 1.0
    return g


def visualize_compression_dynamic_lh_probe(
    probe_scores: Optional[torch.Tensor | np.ndarray],
    *,
    num_layers: int,
    num_heads: int,
    selected_layers: list | str,
    selected_heads: list | str,
    topk_layers: int,
    topk_heads: int,
    dynamic_mode: str,
    static_compression_layers: list | str,
    static_compression_heads: list | str,
    save_path: str = f"./masks/compression_dynamic_lh_probe_{timestamp}.png",
):
    """
    Visualize cross_attention dynamic selection: probe layer×head scores vs which
    layers/heads were chosen for top-k (and contrast with static config lists).

    ``probe_scores`` can be:
    - a (num_layers, num_heads) matrix (cross_attention: accumulated in-tool attention mass)
    - a dict payload produced by cosine_similarity mode with per-layer and per-head score vectors
    - None (no score payload available)
    """
    matplotlib.use("Agg")
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    sel_grid = _compression_lh_selection_grid(
        num_layers, num_heads, selected_layers, selected_heads
    )

    fig = plt.figure(figsize=(18, 12), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.28)

    ax_scores = fig.add_subplot(gs[0, 0])
    ax_sel = fig.add_subplot(gs[0, 1])
    ax_layer = fig.add_subplot(gs[1, 0])
    ax_head = fig.add_subplot(gs[1, 1])

    title_mode = (
        f"compression_dynamic.mode={dynamic_mode!r}  |  "
        f"topk_layers={topk_layers}  topk_heads={topk_heads}"
    )
    sub_static = (
        f"Static config reference: compression_layers={static_compression_layers!r}, "
        f"compression_heads={static_compression_heads!r}"
    )

    # --- Unpack score payloads ---
    score_kind = None
    s_mat: np.ndarray | None = None
    layer_vec: np.ndarray | None = None
    head_vec: np.ndarray | None = None

    if isinstance(probe_scores, dict):
        score_kind = str(probe_scores.get("kind") or "unknown")
        lv = probe_scores.get("layer_scores", None)
        hv = probe_scores.get("head_scores", None)
        layer_vec = (
            lv.detach().cpu().numpy() if torch.is_tensor(lv) else (np.asarray(lv) if lv is not None else None)
        )
        head_vec = (
            hv.detach().cpu().numpy() if torch.is_tensor(hv) else (np.asarray(hv) if hv is not None else None)
        )
    elif probe_scores is None:
        score_kind = None
    else:
        score_kind = "cross_attention"
        s_mat = probe_scores.detach().cpu().numpy() if torch.is_tensor(probe_scores) else np.asarray(probe_scores)
        if s_mat.shape != (num_layers, num_heads):
            s_mat = s_mat.reshape(num_layers, num_heads)

    # --- Panel: selection grid always shown ---
    im_m = ax_sel.imshow(
        sel_grid,
        aspect="auto",
        cmap=ListedColormap(["#fecaca", "#86efac"]),
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax_sel.set_title(
        "Selected for compression mask (after dynamic top-k)",
        fontsize=11,
        fontweight="bold",
    )
    ax_sel.set_xlabel("Head index", fontsize=10)
    ax_sel.set_ylabel("Layer index", fontsize=10)
    cbar_m = plt.colorbar(im_m, ax=ax_sel, fraction=0.046, pad=0.04, ticks=[0.25, 0.75])
    cbar_m.ax.set_yticklabels(["Causal only", "Compression"])

    # --- Panels: score heatmap + bars depend on mode ---
    x_layers = np.arange(num_layers)
    x_heads = np.arange(num_heads)
    sl_set = set(range(num_layers)) if selected_layers == "all" else set(int(x) for x in (selected_layers or []))
    sh_set = set(range(num_heads)) if selected_heads == "all" else set(int(x) for x in (selected_heads or []))

    if s_mat is not None:
        disp = np.log1p(np.maximum(s_mat.astype(np.float64), 0.0))
        im_s = ax_scores.imshow(
            disp,
            aspect="auto",
            cmap="magma",
            interpolation="nearest",
        )
        ax_scores.set_title(
            "Probe scores log(1+x): in-tool attention mass per (layer, head)",
            fontsize=11,
            fontweight="bold",
        )
        ax_scores.set_xlabel("Head index", fontsize=10)
        ax_scores.set_ylabel("Layer index", fontsize=10)
        plt.colorbar(im_s, ax=ax_scores, fraction=0.046, pad=0.04, label="log1p(score)")

        # Outline selected cells on score map
        for li in range(num_layers):
            for hi in range(num_heads):
                if sel_grid[li, hi] > 0.5:
                    ax_scores.add_patch(
                        Rectangle(
                            (hi - 0.5, li - 0.5),
                            1.0,
                            1.0,
                            fill=False,
                            edgecolor="#22c55e",
                            linewidth=2.0,
                        )
                    )

        layer_sum = s_mat.sum(axis=1)
        head_sum = s_mat.sum(axis=0)
        colors_l = ["#22c55e" if i in sl_set else "#94a3b8" for i in x_layers]
        ax_layer.bar(x_layers, layer_sum, color=colors_l, edgecolor="white", linewidth=0.3)
        ax_layer.set_title("Per-layer total probe mass (green = selected layer)", fontsize=10, fontweight="bold")
        ax_layer.set_xlabel("Layer", fontsize=9)
        ax_layer.set_ylabel("Σ_heads score", fontsize=9)
        ax_layer.set_xticks(x_layers[:: max(1, num_layers // 16)])

        colors_h = ["#22c55e" if i in sh_set else "#94a3b8" for i in x_heads]
        ax_head.bar(x_heads, head_sum, color=colors_h, edgecolor="white", linewidth=0.3)
        ax_head.set_title("Per-head total probe mass (green = selected head)", fontsize=10, fontweight="bold")
        ax_head.set_xlabel("Head", fontsize=9)
        ax_head.set_ylabel("Σ_layers score", fontsize=9)
        ax_head.set_xticks(x_heads[:: max(1, num_heads // 16)])
    elif layer_vec is not None or head_vec is not None:
        # ── Cosine mode: richer visualization ──

        # Top-left: synthetic layer×head heatmap built from outer product of the
        # two 1-D score vectors so viewers can see which (layer, head) combos
        # rank highest — analogous to the cross_attention matrix panel.
        if layer_vec is not None and layer_vec.size and head_vec is not None and head_vec.size:
            # Shift cosine scores to [0, 2] so the product is non-negative and
            # monotonically reflects "both dimensions scored high".
            lv_pos = layer_vec - layer_vec.min() + 1e-6
            hv_pos = head_vec - head_vec.min() + 1e-6
            synth = np.outer(lv_pos, hv_pos)
            im_s = ax_scores.imshow(synth, aspect="auto", cmap="magma", interpolation="nearest")
            ax_scores.set_title(
                "Synthetic layer×head score\n"
                "(outer product of shifted cosine scores)",
                fontsize=10, fontweight="bold",
            )
            ax_scores.set_xlabel("Head index", fontsize=9)
            ax_scores.set_ylabel("Layer index", fontsize=9)
            plt.colorbar(im_s, ax=ax_scores, fraction=0.046, pad=0.04, label="score")
            for li in range(num_layers):
                for hi in range(num_heads):
                    if sel_grid[li, hi] > 0.5:
                        ax_scores.add_patch(
                            Rectangle(
                                (hi - 0.5, li - 0.5), 1.0, 1.0,
                                fill=False, edgecolor="#22c55e", linewidth=2.0,
                            )
                        )
        else:
            ax_scores.axis("off")
            ax_scores.text(
                0.5, 0.5,
                f"Mode: {score_kind}\n(only one axis has scores;\n"
                "cannot build layer×head matrix)",
                transform=ax_scores.transAxes,
                ha="center", va="center", fontsize=10, color="#374151",
            )

        # Bottom-left: per-layer cosine bar chart
        if layer_vec is not None and layer_vec.size:
            sorted_idx = np.argsort(layer_vec)[::-1]
            threshold = layer_vec[sorted_idx[min(topk_layers, len(sorted_idx)) - 1]] if topk_layers < len(sorted_idx) else layer_vec.min()
            colors_l = ["#22c55e" if i in sl_set else "#94a3b8" for i in x_layers]
            ax_layer.bar(x_layers, layer_vec, color=colors_l, edgecolor="white", linewidth=0.3)
            ax_layer.axhline(0.0, color="#111827", linewidth=0.8, alpha=0.4)
            ax_layer.axhline(threshold, color="#ef4444", linewidth=1.2, linestyle="--", alpha=0.8, label=f"top-{topk_layers} cutoff")
            for i in sl_set:
                if 0 <= i < num_layers:
                    ax_layer.annotate(
                        f"{layer_vec[i]:.3f}",
                        xy=(i, layer_vec[i]),
                        xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=6, color="#15803d", fontweight="bold",
                    )
            ax_layer.set_title(
                "Per-layer cosine similarity to last layer\n"
                f"(green = selected top-{topk_layers}; dashed = cutoff)",
                fontsize=10, fontweight="bold",
            )
            ax_layer.set_xlabel("Layer index", fontsize=9)
            ax_layer.set_ylabel("cos(layer_hidden, last_layer_hidden)", fontsize=8)
            ax_layer.set_xticks(x_layers[:: max(1, num_layers // 16)])
            ax_layer.set_ylim(min(-0.1, layer_vec.min() - 0.1), max(1.05, layer_vec.max() + 0.1))
            ax_layer.legend(fontsize=7, loc="lower right")
        else:
            ax_layer.axis("off")
            ax_layer.text(0.5, 0.5, "Layer scores: all layers selected (skipped)", transform=ax_layer.transAxes,
                          ha="center", va="center", fontsize=10, color="#6b7280")

        # Bottom-right: per-head cosine bar chart
        if head_vec is not None and head_vec.size:
            sorted_idx_h = np.argsort(head_vec)[::-1]
            threshold_h = head_vec[sorted_idx_h[min(topk_heads, len(sorted_idx_h)) - 1]] if topk_heads < len(sorted_idx_h) else head_vec.min()
            colors_h = ["#22c55e" if i in sh_set else "#94a3b8" for i in x_heads]
            ax_head.bar(x_heads, head_vec, color=colors_h, edgecolor="white", linewidth=0.3)
            ax_head.axhline(0.0, color="#111827", linewidth=0.8, alpha=0.4)
            ax_head.axhline(threshold_h, color="#ef4444", linewidth=1.2, linestyle="--", alpha=0.8, label=f"top-{topk_heads} cutoff")
            for i in sh_set:
                if 0 <= i < num_heads:
                    ax_head.annotate(
                        f"{head_vec[i]:.3f}",
                        xy=(i, head_vec[i]),
                        xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=6, color="#15803d", fontweight="bold",
                    )
            ax_head.set_title(
                "Per-head cosine similarity to head centroid\n"
                f"(green = selected top-{topk_heads}; dashed = cutoff)",
                fontsize=10, fontweight="bold",
            )
            ax_head.set_xlabel("Head index", fontsize=9)
            ax_head.set_ylabel("cos(head_vec, centroid)", fontsize=8)
            ax_head.set_xticks(x_heads[:: max(1, num_heads // 16)])
            ax_head.set_ylim(min(-0.1, head_vec.min() - 0.1), max(1.05, head_vec.max() + 0.1))
            ax_head.legend(fontsize=7, loc="lower right")
        else:
            ax_head.axis("off")
            ax_head.text(0.5, 0.5, "Head scores: all heads selected (skipped)", transform=ax_head.transAxes,
                         ha="center", va="center", fontsize=10, color="#6b7280")
    else:
        # Nothing to plot besides the factual selection grid.
        ax_scores.axis("off")
        ax_layer.axis("off")
        ax_head.axis("off")
        fig.text(
            0.26,
            0.83,
            "No dynamic score payload recorded for this run.\n"
            "Selection grid (top-right) shows the effective chosen layers/heads.\n"
            "See compression_layers_heads_*.png for the factual assignment grid.",
            ha="center",
            va="center",
            fontsize=10,
            color="#374151",
        )

    fig.suptitle(
        "Compression dynamic: layer / head selection diagnostics\n" + title_mode,
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.02, sub_static, ha="center", fontsize=9, color="#4b5563")

    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close()
    logger.info(f"[visualize_compression_dynamic_lh_probe] saved {save_path}")
    sys.exit(0)


def visualize_attention_scores_topk(
    key_scores: torch.Tensor,
    capsule_indices: torch.Tensor,
    per_tool_boundaries: Optional[torch.Tensor] = None,
    save_path: str = "./masks/attention_analysis_final.png",
    tool_topk_annot: int = 20,
    selection_scores: Optional[torch.Tensor] = None,
):
    matplotlib.use("Agg")
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    # ── 1. Tensor preprocessing ──────────────────────────────────────────────
    scores_2d = key_scores.detach().cpu().to(torch.float32)
    if scores_2d.dim() == 1:
        scores_2d = scores_2d.unsqueeze(0).repeat(20, 1)

    scores_np = scores_2d.numpy()
    q_len, k_len = scores_np.shape
    accumulated = np.sum(scores_np, axis=0)
    if selection_scores is not None:
        selection_accum = selection_scores.detach().cpu().to(torch.float32).numpy()
    else:
        selection_accum = accumulated
    caps = (capsule_indices.detach().cpu().numpy() > 0).astype(np.float32)

    # ── 2. Causal masking ────────────────────────────────────────────────────
    # Build a boolean mask: True = valid (past/present), False = future (masked)
    if q_len == k_len:
        causal_mask = np.tril(np.ones((q_len, k_len), dtype=bool))
    else:
        # Decode phase: queries are new tokens, keys span the full KV cache.
        # Token at query row i can attend to key column j iff j <= (k_len - q_len + i)
        offset = k_len - q_len
        causal_mask = np.zeros((q_len, k_len), dtype=bool)
        for i in range(q_len):
            causal_mask[i, : offset + i + 1] = True

    # NaN-mask future positions so LogNorm ignores them and they render as
    # the axes' set_bad color rather than collapsing the color range.
    MASK_VAL = np.nan
    masked_scores = np.where(causal_mask, scores_np, MASK_VAL)

    # Separate the sink column (token 0) from the rest for independent scaling.
    sink_col   = masked_scores[:, 0:1]          # shape (q_len, 1)
    non_sink   = masked_scores[:, 1:]            # shape (q_len, k_len-1)

    # Safe global min/max over valid (non-NaN) values
    valid_all   = scores_np[causal_mask]
    vmin_global = max(float(valid_all.min()), 1e-9)
    vmax_global = float(np.nanpercentile(non_sink, 98.5))   # clip top 1.5% for contrast

    sink_vals_valid = sink_col[~np.isnan(sink_col)]
    vmin_sink = max(float(sink_vals_valid.min()), 1e-9) if len(sink_vals_valid) else 1e-9
    vmax_sink = float(sink_vals_valid.max())             if len(sink_vals_valid) else 1.0

    # ── 3. Figure / gridspec ─────────────────────────────────────────────────
    # Layout (5 rows):
    #   Row 0  [wide]: Sink heatmap (standalone, full-height, annotated)
    #   Row 1  [wide]: Global Q×K cell-wise heatmap  ← THE MAIN CELL-WISE VIEW
    #   Row 2  [wide]: Accumulated key importance (log scale)
    #   Row 3  [wide]: Tool-region zoom (cell-wise)  ← SECOND CELL-WISE VIEW
    #   Row 4  [wide]: Selected-key mask bar
    #
    # The sink heatmap is placed above and is clearly explained.

    fig = plt.figure(figsize=(20, 22), facecolor="white")
    gs = fig.add_gridspec(
        5, 1,
        height_ratios=[2, 6, 2.5, 5, 0.5],
        hspace=0.45,
    )

    ax_sink   = fig.add_subplot(gs[0])
    ax_heat   = fig.add_subplot(gs[1])
    ax_acc    = fig.add_subplot(gs[2])
    ax_tool   = fig.add_subplot(gs[3])
    ax_mask   = fig.add_subplot(gs[4])

    FUTURE_COLOR = "#c8c9ca"   # rendered for masked (future) positions

    # ── PANEL 0 — Attention Sink (token 0) ───────────────────────────────────────

    # FIX 1: Use a PERCENTILE-based vmin, not the raw minimum.
    # Near-zero outliers in log space span many decades and crush the color range.
    sink_vals_valid = sink_col[~np.isnan(sink_col)]
    vmin_sink = float(np.percentile(sink_vals_valid, 2))   # 2nd percentile, not min
    vmin_sink = max(vmin_sink, 1e-9)
    vmax_sink = float(np.percentile(sink_vals_valid, 99))  # 99th, not max

    norm_sink = LogNorm(vmin=vmin_sink, vmax=vmax_sink)

    cmap_sink = matplotlib.cm.get_cmap("YlOrRd").copy()
    cmap_sink.set_bad(color=FUTURE_COLOR)
    cmap_sink.set_under("navy")   # values BELOW vmin → distinct color, not black

    im_sink = ax_sink.imshow(sink_col, aspect="auto", cmap=cmap_sink, norm=norm_sink)

    ax_sink.set_xlabel("Key position 0  (sink token)", fontsize=8)
    ax_sink.set_ylabel("Query index", fontsize=8)
    ax_sink.set_xticks([0])
    ax_sink.set_xticklabels(["tok 0"])

    cb_sink = fig.colorbar(im_sink, ax=ax_sink, orientation="vertical",
                       fraction=0.3, pad=0.02,
                       label="Attn weight to token 0 (log scale)",
                       extend="min")   # shows the "under" color in the colorbar
    cb_sink.ax.tick_params(labelsize=7)

    # FIX 2: Annotate only a sparse sample of rows, not every single one.
    # With q_len=900, annotating every row creates a solid black overprint.
    annotation_stride = max(1, q_len // 20)   # at most ~20 labels
    for qi in range(0, q_len, annotation_stride):
        v = sink_col[qi, 0]
        if not np.isnan(v) and v >= vmin_sink:
            ax_sink.text(0, qi, f"{v:.1e}", color="black", fontsize=6,
                    ha="center", va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.5, pad=0.5))

    # ── PANEL 1 — Full Q×K cell-wise heatmap (non-sink keys) ─────────────────
    # This IS the cell-wise view.  Every pixel = attention weight from query q
    # to key k.  Future positions (upper triangle) are shown in FUTURE_COLOR so
    # they're clearly "masked / not computed", not zero.
    ax_heat.set_title(
        "Cell-wise Q×K attention scores — full context  [log scale, "
        f"keys 1–{k_len-1}, future positions in gray]\n"
        "Each cell (q, k) = softmax attention weight.  "
        "Bright diagonal = local recency; bright columns = globally important keys.",
        fontsize=9, loc="left", pad=6,
    )
    cmap_heat = matplotlib.cm.get_cmap("magma").copy()
    cmap_heat.set_bad(color=FUTURE_COLOR)
    norm_heat = LogNorm(vmin=vmin_global, vmax=vmax_global)
    im_heat   = ax_heat.imshow(
        non_sink, aspect="auto", cmap=cmap_heat, norm=norm_heat,
    )
    ax_heat.set_ylabel("Query index  →  time", fontsize=9)
    ax_heat.set_xlabel("Key index  →  time  (key 0 = sink, shown separately above)", fontsize=9)
    # X-ticks: show absolute key indices (offset by 1 because we removed col 0)
    n_xticks = min(10, k_len - 1)
    xtick_pos = np.linspace(0, k_len - 2, n_xticks, dtype=int)
    ax_heat.set_xticks(xtick_pos)
    ax_heat.set_xticklabels([str(p + 1) for p in xtick_pos], fontsize=7)
    cb_heat = fig.colorbar(im_heat, ax=ax_heat, label="Attn weight (log scale)")
    cb_heat.ax.tick_params(labelsize=7)

    # Draw tool-region boundaries on the heatmap (white dashed lines)
    valid_bounds = None
    if per_tool_boundaries is not None:
        pts = per_tool_boundaries.detach().cpu()
        valid_bounds = pts[(pts[:, 0] >= 0) & (pts[:, 1] > pts[:, 0])]
        if len(valid_bounds) > 0:
            for b_st, b_ed in valid_bounds.tolist():
                # Panel 1 shows keys starting from index 1, so shift by -1
                ax_heat.axvline(b_st - 1, color="white", linestyle="--",
                                alpha=0.6, linewidth=0.9)
                ax_heat.axvline(b_ed - 1, color="cyan",  linestyle="--",
                                alpha=0.4, linewidth=0.7)

    # ── PANEL 2 — Accumulated key importance (global + selector view) ─────────
    ax_acc.plot(
        accumulated,
        color="#6b7280",
        linewidth=1.0,
        alpha=0.75,
        label="Global Σ_q score(q,k) across all keys",
    )
    if selection_scores is not None:
        ax_acc.plot(
            selection_accum,
            color="#1d4ed8",
            linewidth=1.3,
            alpha=0.9,
            label="Selection score used for top-k (tool-local aggregation)",
        )
    ax_acc.set_yscale("log")
    ax_acc.set_title(
        "Accumulated key importance [log scale]\n"
        "Gray = global cross-key accumulation; Blue = exact score used by the top-k selector.",
        fontsize=9, loc="left",
    )
    ax_acc.set_xlim(0, k_len - 1)
    ax_acc.set_ylabel("Σ score  (log)", fontsize=8)
    ax_acc.set_xlabel("Key index", fontsize=8)
    ax_acc.grid(True, which="both", ls="-", alpha=0.08)

    # Mark token 0 (sink) explicitly on both curves when available
    ax_acc.axvline(0, color="red", linestyle=":", linewidth=1.0, alpha=0.7, label="Sink (tok 0)")
    ax_acc.scatter([0], [accumulated[0]], color="#6b7280", s=24, zorder=5)
    if selection_scores is not None:
        ax_acc.scatter([0], [selection_accum[0]], color="#1d4ed8", s=24, zorder=5)
        sink_y = max(accumulated[0], selection_accum[0])
    else:
        sink_y = accumulated[0]
    ax_acc.annotate(
        "sink",
        xy=(0, sink_y),
        xytext=(k_len * 0.02, sink_y),
        fontsize=7,
        color="red",
        arrowprops=dict(arrowstyle="->", color="red", lw=0.7),
    )

    # Mark top-k selected keys on the same scale as the selector score
    sel_idx = np.where(caps > 0)[0]
    sel_source = selection_accum if selection_scores is not None else accumulated
    if len(sel_idx):
        ax_acc.scatter(sel_idx, sel_source[sel_idx], color="orange", s=12, zorder=4, label="Selected (top-k)")
    ax_acc.legend(fontsize=7, loc="upper right")

    # Boundary lines on accumulation plot
    if valid_bounds is not None and len(valid_bounds) > 0:
        for b_st, b_ed in valid_bounds.tolist():
            ax_acc.axvspan(b_st, b_ed, color="green", alpha=0.06)
            ax_acc.axvline(b_st, color="gray",  linestyle="--",
                           alpha=0.5, linewidth=0.7)
            ax_acc.axvline(b_ed, color="green", linestyle="--",
                           alpha=0.5, linewidth=0.7)

    # ── PANEL 3 — Per-tool cell-wise zoom (one axes column per tool) ──────────
    if valid_bounds is not None and len(valid_bounds) > 0:
        n_tools = len(valid_bounds)

        # Replace the single ax_tool with a row of n_tools subplots.
        # We added ax_tool as gs[3] earlier — remove it and re-partition.
        ax_tool.remove()
        gs_tools = gs[3].subgridspec(1, n_tools, wspace=0.35)
        tool_axes = [fig.add_subplot(gs_tools[0, i]) for i in range(n_tools)]

        for t_idx, (b_st, b_ed) in enumerate(valid_bounds.tolist()):
            b_st, b_ed = int(b_st), int(b_ed)
            ax_t = tool_axes[t_idx]

            tool_slice = masked_scores[:, b_st:b_ed]   # shape (q_len, b_ed-b_st)
            tool_valid = tool_slice[~np.isnan(tool_slice)]

            if len(tool_valid) == 0 or tool_valid.max() <= 0:
                ax_t.text(0.5, 0.5, "no data", transform=ax_t.transAxes,
                          ha="center", va="center", fontsize=8, color="gray")
                ax_t.set_title(f"Tool {t_idx+1}\n({b_st}–{b_ed})", fontsize=8)
                continue

            # Percentile-clipped range so a single spike doesn't wash out the rest
            vmin_t = max(float(np.percentile(tool_valid, 2)),  1e-9)
            vmax_t = float(np.percentile(tool_valid, 99))

            cmap_t = matplotlib.cm.get_cmap("viridis").copy()
            cmap_t.set_bad(color=FUTURE_COLOR)
            cmap_t.set_under("navy")

            im_t = ax_t.imshow(
                tool_slice, aspect="auto", cmap=cmap_t,
                norm=LogNorm(vmin=vmin_t, vmax=vmax_t),
            )

            ax_t.set_title(
                f"Tool {t_idx+1}  (keys {b_st}–{b_ed})\n"
                f"width={b_ed-b_st} tokens",
                fontsize=8, pad=4,
            )
            ax_t.set_xlabel(f"Key index (+{b_st})", fontsize=7)
            if t_idx == 0:
                ax_t.set_ylabel("Query index", fontsize=7)
            else:
                ax_t.set_yticklabels([])

            # X-ticks: absolute key indices
            n_tx   = min(6, b_ed - b_st)
            tx_pos = np.linspace(0, b_ed - b_st - 1, n_tx, dtype=int)
            ax_t.set_xticks(tx_pos)
            ax_t.set_xticklabels([str(p + b_st) for p in tx_pos], fontsize=6)

            cb_t = fig.colorbar(im_t, ax=ax_t, label="Attn (log)",
                                fraction=0.046, pad=0.04, extend="min")
            cb_t.ax.tick_params(labelsize=6)

            # ── Annotate top-k cells within THIS tool slice ───────────────
            flat    = np.nan_to_num(tool_slice, nan=0.0)
            n_annot = min(tool_topk_annot, flat.size)
            top_idx = np.argsort(flat.ravel())[::-1][:n_annot]
            for idx in top_idx:
                r = idx // tool_slice.shape[1]
                c = idx  % tool_slice.shape[1]
                v = tool_slice[r, c]
                if not np.isnan(v) and v >= vmin_t:
                    ax_t.text(c, r, f"{v:.1e}", color="white",
                              fontsize=4, ha="center", va="center",
                              fontweight="bold",
                              bbox=dict(fc="none", ec="none", pad=0))

    else:
        ax_tool.text(0.5, 0.5,
                     "No per_tool_boundaries provided — tool zoom unavailable",
                     transform=ax_tool.transAxes,
                     ha="center", va="center", fontsize=10, color="gray")
        ax_tool.set_title("Cell-wise tool zoom — boundaries not specified", fontsize=9)

    # ── PANEL 4 — Selection mask + tool boundary markers ─────────────────────
    ax_mask.imshow(caps.reshape(1, -1), aspect="auto", cmap="Greens",
                   vmin=0, vmax=1)
    ax_mask.set_yticks([])
    ax_mask.set_xlabel(
        "Token position (key index) — green = selected by top-k capsule",
        fontsize=8,
    )
    ax_mask.set_title("Top-k capsule selection mask", fontsize=8, pad=3)

    # Draw one labeled bracket per tool directly on the mask bar
    if valid_bounds is not None and len(valid_bounds) > 0:
        for t_idx, (b_st, b_ed) in enumerate(valid_bounds.tolist()):
            b_st, b_ed = int(b_st), int(b_ed)
            mid = (b_st + b_ed) / 2.0

            # Solid boundary lines
            ax_mask.axvline(b_st, color="red",    linewidth=1.2, alpha=0.85)
            ax_mask.axvline(b_ed, color="red",    linewidth=1.2, alpha=0.85)

            # Shaded span so the tool region is unambiguous
            ax_mask.axvspan(b_st, b_ed, color="red", alpha=0.15)

            # Label above the bar: "T1", "T2", …
            ax_mask.text(
                mid, 1.0, f"T{t_idx+1}",
                transform=ax_mask.get_xaxis_transform(),   # x in data, y in axes
                ha="center", va="bottom",
                fontsize=7, color="red", fontweight="bold",
            )

    # ── Save ─────────────────────────────────────────────────────────────────
    fig.suptitle(
        "Attention score analysis\n"
        "Panel order: [0] sink isolation → [1] full Q×K heatmap → "
        "[2] key importance → [3] tool-region zoom → [4] selection mask",
        fontsize=11, y=1.005,
    )
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"[visualize_attention_scores_topk] saved {save_path}")
    sys.exit(0)


def _decode_token_id_for_figure(tokenizer: Any, tid: int, max_chars: int = 28) -> str:
    """Single-token decode for axis labels / tables (never raises)."""
    if tokenizer is not None and hasattr(tokenizer, "decode"):
        try:
            s = tokenizer.decode([int(tid)], skip_special_tokens=False)
        except Exception:
            s = f"<id {int(tid)}>"
    else:
        s = f"id {int(tid)}"
    s = s.replace("\n", "↵").replace("\r", "").replace("\t", "→")
    if len(s) > max_chars:
        s = s[: max_chars - 1] + "…"
    return s


def visualize_attention_topk_token_score_map(
    selection_scores: torch.Tensor,
    capsule_indices: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    tokenizer: Optional[Any] = None,
    per_tool_boundaries: Optional[torch.Tensor] = None,
    save_path: str = "./masks/attention_topk_token_map.png",
    top_k: Optional[int] = None,
    title: Optional[str] = None,
    dpi: int = 200,
) -> None:
    """
    Intro-friendly figure: full-sequence score curve (pastel tool bands + markers) and
    **one aligned table per tool** listing that tool's top-k capsule tokens (rank, global
    index, score, decode).

    Intended for ``existing_token_position="attention_topk_tokens"`` runs where
    ``selection_scores`` matches ``token_ids`` length (config e.g. ``existing_token_n``).
    """
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    scores = selection_scores.detach().cpu().to(torch.float64).numpy().reshape(-1)
    caps = (capsule_indices.detach().cpu().numpy().reshape(-1) > 0).astype(bool)
    tids = token_ids.detach().cpu().long().numpy().reshape(-1)
    n = min(len(scores), len(caps), len(tids))
    scores = scores[:n]
    caps = caps[:n]
    tids = tids[:n]

    x = np.arange(n, dtype=np.float64)
    scores_plot = np.maximum(scores, np.finfo(np.float64).tiny)

    pastel_bg = "#f7f4fb"
    pastel_axes = "#5c4d6b"
    line_color = "#7c6eae"
    sel_edge = "#c45c7a"
    sel_face = "#f2c2ce"
    band_colors = ("#dbeaf8", "#e4f3e8", "#fde9ef", "#ebe4f7")
    band_edge = ("#7ca8c8", "#6fa882", "#d08098", "#9b85c4")

    # Tool spans: from metadata, else whole sequence as a single logical "tool"
    tool_spans: list[tuple[int, int]] = []
    if per_tool_boundaries is not None:
        pts = per_tool_boundaries.detach().cpu().numpy()
        for b_st, b_ed in pts.tolist():
            b_st, b_ed = int(b_st), int(b_ed)
            b_st = max(0, min(b_st, n))
            b_ed = max(0, min(b_ed, n))
            if b_ed > b_st:
                tool_spans.append((b_st, b_ed))
    if not tool_spans:
        tool_spans = [(0, n)]

    n_tools = len(tool_spans)
    n_cols = min(3, max(1, n_tools))
    n_rows_tbl = max(1, math.ceil(n_tools / n_cols))
    fig_h = 5.0 + 3.1 * n_rows_tbl
    fig = plt.figure(figsize=(14, fig_h), facecolor=pastel_bg)

    height_ratios = [2.3] + [1.0] * n_rows_tbl
    gs = GridSpec(
        len(height_ratios),
        n_cols,
        figure=fig,
        height_ratios=height_ratios,
        hspace=0.52,
        wspace=0.28,
        left=0.06,
        right=0.98,
        top=0.93,
        bottom=0.06,
    )

    ax_curve = fig.add_subplot(gs[0, :])
    ax_curve.set_facecolor("#faf7fc")

    for ti, (b_st, b_ed) in enumerate(tool_spans):
        c = band_colors[ti % len(band_colors)]
        ec = band_edge[ti % len(band_edge)]
        ax_curve.axvspan(b_st, b_ed, color=c, alpha=0.55, zorder=0)
        ax_curve.axvline(b_st, color=ec, linestyle=(0, (4, 4)), linewidth=1.0, alpha=0.75, zorder=1)
        ax_curve.axvline(b_ed, color=ec, linestyle=(0, (4, 4)), linewidth=1.0, alpha=0.75, zorder=1)
        mid = 0.5 * (b_st + b_ed - 1)
        ax_curve.text(
            mid,
            0.98,
            f"T{ti + 1}",
            transform=ax_curve.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            color=ec,
            fontweight="bold",
            clip_on=False,
        )

    ax_curve.plot(
        x,
        scores_plot,
        color=line_color,
        linewidth=1.2,
        alpha=0.95,
        zorder=2,
        label="Aggregated attention score",
    )
    ax_curve.set_yscale("log")
    ax_curve.set_xlim(-0.5, max(n - 0.5, 0.5))
    ax_curve.set_xlabel("Token index (position in sequence)", fontsize=10, color=pastel_axes)
    ax_curve.set_ylabel("Selection score (log scale)", fontsize=10, color=pastel_axes)
    ax_curve.tick_params(colors=pastel_axes, labelsize=9)
    ax_curve.grid(True, which="major", linestyle="-", alpha=0.2, color="#b0a3c4")
    ax_curve.grid(True, which="minor", linestyle=":", alpha=0.08, color="#b0a3c4")

    sel_idx = np.where(caps)[0]
    if len(sel_idx):
        ax_curve.scatter(
            sel_idx,
            scores_plot[sel_idx],
            s=46,
            facecolors=sel_face,
            edgecolors=sel_edge,
            linewidths=1.0,
            zorder=4,
            label="Selected capsule token",
        )

    leg = ax_curve.legend(
        frameon=True,
        fontsize=9,
        loc="upper right",
        title="Legend",
        title_fontsize=9,
    )
    leg.get_frame().set_facecolor("#ffffff")
    leg.get_frame().set_alpha(0.92)
    leg.get_frame().set_edgecolor("#dcd0e8")

    sub = [
        f"{n_tools} tool segment(s)",
        f"length = {n}",
    ]
    if top_k is not None:
        sub.append(f"≤{int(top_k)} picks / tool")
    if tokenizer is None:
        sub.append("no tokenizer → raw ids")
    ax_curve.set_title(
        (title or "Per-tool top-k capsule tokens vs. selection score")
        + "\n"
        + " · ".join(sub),
        fontsize=11,
        fontweight="bold",
        color="#3d3448",
        pad=14,
    )

    def _table_rows_for_span(b_st: int, b_ed: int) -> list[list[str]]:
        """Rows for tokens selected (capsule_indices) inside [b_st, b_ed), by descending score."""
        seg_ix = np.arange(b_st, b_ed)
        picked = seg_ix[caps[seg_ix]]
        if picked.size == 0:
            return []
        order = np.argsort(-scores[picked])
        picked = picked[order]
        rows_out: list[list[str]] = []
        for r, pos in enumerate(picked):
            tok_s = _decode_token_id_for_figure(tokenizer, int(tids[pos]), max_chars=36)
            rows_out.append(
                [
                    str(r + 1),
                    str(int(pos)),
                    f"{float(scores[pos]):.6e}",
                    tok_s,
                ]
            )
        return rows_out

    # One axes + table per tool; empty grid slots stay blank
    for ti in range(n_cols * n_rows_tbl):
        r = 1 + ti // n_cols
        c = ti % n_cols
        ax_cell = fig.add_subplot(gs[r, c])
        ax_cell.set_facecolor("#fcfafd")
        if ti >= n_tools:
            ax_cell.axis("off")
            continue

        b_st, b_ed = tool_spans[ti]
        hdr_color = band_colors[ti % len(band_colors)]
        edge_c = band_edge[ti % len(band_edge)]

        ax_cell.set_title(
            f"Tool {ti + 1} — positions [{b_st}, {b_ed})",
            fontsize=10,
            fontweight="bold",
            color="#3d3448",
            loc="left",
            pad=8,
        )
        ax_cell.axis("off")
        ax_cell.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=ax_cell.transAxes,
                facecolor=hdr_color,
                alpha=0.35,
                zorder=-1,
                edgecolor=edge_c,
                linewidth=1.2,
            )
        )

        rows = _table_rows_for_span(b_st, b_ed)
        if not rows:
            ax_cell.text(
                0.5,
                0.45,
                "No capsule selection\nin this span.",
                ha="center",
                va="center",
                fontsize=9,
                color="#6b5f78",
            )
            continue

        col_labels = ["Rank", "Pos", "Score", "Token"]
        tbl = ax_cell.table(
            cellText=rows,
            colLabels=col_labels,
            cellLoc="left",
            colLoc="left",
            bbox=[0.03, 0.06, 0.94, 0.78],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1.0, 1.45)

        cells = tbl.get_celld()
        col_widths = [0.09, 0.11, 0.22, 0.58]
        for k, w in enumerate(col_widths):
            for row_idx in range(len(rows) + 1):
                cells[(row_idx, k)].set_width(w)

        for (row_idx, col_idx), cell in cells.items():
            cell.set_edgecolor("#d8cce6")
            cell.set_linewidth(0.6)
            if row_idx == 0:
                cell.set_facecolor(matplotlib.colors.to_rgba(hdr_color, alpha=0.85))
                cell.set_text_props(weight="bold", color="#3d3448", fontsize=8)
            else:
                cell.set_facecolor("#ffffff" if row_idx % 2 else "#faf7ff")
                txt = cell.get_text()
                if col_idx == 2:
                    txt.set_family("DejaVu Sans Mono")
                    txt.set_fontsize(7.5)
                if col_idx == 3:
                    txt.set_fontsize(7.5)

    fig.text(
        0.5,
        0.014,
        "Shaded bands = tool spans. Tables list only tokens marked as capsule (top-k) inside each span; "
        "scores are summed attention mass used by the selector.",
        ha="center",
        fontsize=8,
        color="#6e6278",
    )

    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=pastel_bg)
    plt.close()
    logger.info(f"[visualize_attention_topk_token_score_map] saved {save_path}")


# ── KV cache pruning (inference): keep mask vs expanded sequence ─────────────
def format_kv_cache_keep_mask_ascii(keep_mask: torch.Tensor, width: int = 128) -> str:
    """One character per position: '#' kept, '.' pruned (middle elided when long)."""
    m = keep_mask.detach().cpu().reshape(-1).bool()
    n = m.numel()
    if n == 0:
        return ""
    if n <= width:
        return "".join("#" if m[i].item() else "." for i in range(n))
    h = width // 2 - 2
    t = width // 2 - 2
    head = "".join("#" if m[i].item() else "." for i in range(h))
    tail = "".join("#" if m[i].item() else "." for i in range(n - t, n))
    return head + "…" + tail


def _decode_positions_for_xlabels(
    tokenizer: Any,
    token_ids: torch.Tensor,
    *,
    n_positions: int,
    token_display_max_len: int,
    max_labeled_positions: int,
) -> tuple[list[int], list[str]]:
    """Pick tick indices and short decoded labels ``idx:token`` (truncated)."""
    tid = token_ids.detach().cpu().view(-1).long()
    n = min(n_positions, int(tid.numel()))
    if n <= 0:
        return [], []
    if n <= max_labeled_positions:
        idxs = list(range(n))
    else:
        stride = max(1, (n + max_labeled_positions - 1) // max_labeled_positions)
        idxs = list(range(0, n, stride))
        if idxs[-1] != n - 1:
            idxs.append(n - 1)
    labels: list[str] = []
    for i in idxs:
        piece = tokenizer.decode([int(tid[i].item())], skip_special_tokens=False)
        piece = piece.replace("\n", "↵").replace("\r", "").replace("\t", "→")
        if len(piece) > token_display_max_len:
            piece = piece[: token_display_max_len - 1] + "…"
        labels.append(f"{i}:{piece}")
    return idxs, labels


def visualize_kv_cache_keep_mask(
    keep_mask: torch.Tensor,
    save_path: Optional[str] = None,
    *,
    title: Optional[str] = None,
    dpi: int = 120,
    tokenizer: Optional[Any] = None,
    token_ids: Optional[torch.Tensor] = None,
    token_display_max_len: int = 32,
    max_labeled_positions: int = 128,
) -> str:
    """
    Save a heatmap: 1 = KV slot kept after pruning, 0 = pruned (red/green).

    If ``save_path`` is None, uses ``./masks/kv_cache_keep_<timestamp>.png``.

    When ``tokenizer`` and ``token_ids`` are provided and lengths match ``keep_mask``,
    a second panel shows decoded tokens at a subset of positions (for long sequences,
    labels are subsampled to ``max_labeled_positions``).
    """
    matplotlib.use("Agg")
    if save_path is None:
        save_path = _default_kv_cache_keep_save_path()

    km = keep_mask.detach().cpu().float().reshape(1, -1)
    n = km.shape[1]
    tid = token_ids.detach().cpu().view(-1).long() if token_ids is not None else None
    show_tokens = (
        tokenizer is not None
        and tid is not None
        and tid.numel() == n
    )
    if token_ids is not None and tid is not None and tid.numel() != n:
        logger.warning(
            "[visualize_kv_cache_keep_mask] token_ids length %s != keep_mask %s; skip token row",
            tid.numel(),
            n,
        )
        show_tokens = False

    w_in = min(18.0, max(5.0, n / 48.0))
    h_in = 3.2 if show_tokens else 1.6

    fig = plt.figure(figsize=(w_in, h_in))
    if show_tokens:
        gs = GridSpec(2, 1, figure=fig, height_ratios=[1.1, 1.4], hspace=0.45)
        ax0 = fig.add_subplot(gs[0])
        ax1 = fig.add_subplot(gs[1], sharex=ax0)
    else:
        ax0 = fig.add_subplot(1, 1, 1)
        ax1 = None

    im = ax0.imshow(
        km.numpy(),
        aspect="auto",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax0.set_yticks([])
    ax0.set_xlabel("expanded sequence index (KV position)")
    if title:
        ax0.set_title(title)
    else:
        ax0.set_title("KV pruning: green = keep, red = prune")
    fig.colorbar(im, ax=ax0, fraction=0.04, pad=0.02)

    if show_tokens and ax1 is not None:
        idxs, labels = _decode_positions_for_xlabels(
            tokenizer,
            tid,
            n_positions=n,
            token_display_max_len=token_display_max_len,
            max_labeled_positions=max_labeled_positions,
        )
        ax1.set_xlim(-0.5, n - 0.5)
        ax1.set_ylim(0, 1)
        ax1.set_yticks([])
        ax1.set_xticks(idxs)
        ax1.set_xticklabels(labels, rotation=90, fontsize=5, ha="center")
        ax1.set_xlabel("decoded token (index: text, truncated)")
        ax0.tick_params(labelbottom=False)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("[visualize_kv_cache_keep_mask] saved %s", save_path)
    return save_path


def log_kv_cache_pruning_diagnostics(
    qwen_model: Any,
    *,
    save_path: Optional[str] = None,
    log_ascii: bool = True,
    ascii_width: int = 128,
    tokenizer: Optional[Any] = None,
    token_display_max_len: int = 32,
    max_labeled_positions: int = 128,
) -> Dict[str, Union[int, bool, str, None]]:
    """
    After a capsule forward with ``use_cache=True`` (e.g. end of prefill inside ``generate``),
    read ``Qwen3Model`` debug fields and optionally write the pruning mask PNG.

    If ``save_path`` is None and a keep mask exists, the figure is written to
    ``./masks/kv_cache_keep_<timestamp>.png``.

    When ``tokenizer`` is set, uses ``_last_expanded_input_ids_for_viz`` (if present and aligned)
    for decoded-token labels on the figure.

    Returns a small dict suitable for logging or JSON (``ascii_strip`` only if ``log_ascii``).
    """
    expanded = getattr(qwen_model, "_original_expanded_seq_len", None)
    if expanded is None:
        ci = getattr(qwen_model, "_last_capsule_indices", None)
        expanded = int(ci.shape[1]) if ci is not None else None

    effective = getattr(qwen_model, "_effective_kv_len", None)
    pruned = bool(getattr(qwen_model, "_kv_cache_pruned", False))
    keep_mask = getattr(qwen_model, "_last_inference_keep_mask", None)
    expanded_ids = getattr(qwen_model, "_last_expanded_input_ids_for_viz", None)

    out: Dict[str, Union[int, bool, str, None]] = {
        "expanded_seq_len": int(expanded) if expanded is not None else None,
        "effective_kv_len": int(effective) if effective is not None else None,
        "kv_cache_pruned": pruned,
        "keep_mask_len": int(keep_mask.numel()) if keep_mask is not None else None,
        "keep_mask_sum": int(keep_mask.sum().item()) if keep_mask is not None else None,
    }

    if keep_mask is not None and effective is not None and int(keep_mask.sum().item()) != int(effective):
        logger.warning(
            "[kv_cache_pruning] keep_mask.sum (%s) != effective_kv_len (%s)",
            int(keep_mask.sum().item()),
            int(effective),
        )

    if log_ascii and keep_mask is not None:
        strip = format_kv_cache_keep_mask_ascii(keep_mask, width=ascii_width)
        out["ascii_strip"] = strip
        logger.info("[kv_cache_pruning] mask strip (#=keep .=prune): %s", strip)

    resolved_save: Optional[str] = None
    if keep_mask is not None:
        resolved_save = visualize_kv_cache_keep_mask(
            keep_mask,
            save_path=save_path,
            title=f"KV keep mask | expanded={out.get('expanded_seq_len')} eff={out.get('effective_kv_len')}",
            tokenizer=tokenizer,
            token_ids=expanded_ids,
            token_display_max_len=token_display_max_len,
            max_labeled_positions=max_labeled_positions,
        )
        out["save_path"] = resolved_save
    elif save_path is not None and keep_mask is None:
        logger.info(
            f"[kv_cache_pruning] no mask to plot (no pruning or not applicable); skip {save_path}",
        )

    logger.info(
        f"[kv_cache_pruning] expanded={out.get('expanded_seq_len')} effective={out.get('effective_kv_len')} pruned={pruned}"
    )
    sys.exit(0)
