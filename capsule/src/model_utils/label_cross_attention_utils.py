"""
Shared logic: cross-attention mass from *label* query positions to each key index.

For each tool span [t_start, t_end):

    block = qk_acc[q, k] for q in label_pos, k in span
    (optionally multiplied by allow[q, k])
    seg_key[k_local] = sum_q block[q, k_local]

This matches ``visualize_attention_topk_token_map`` aggregation for per-tool top-k.

Layout: per-tool top-k by mass and ``topk_rel_01`` on [0,1]; global mass top-k over the
pooled span; ``pooled_topk_rel_01`` summarizes pooled ``topk_rel_01`` (see
``pooled_topk_rel_01_frequency``).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from transformers.utils import (
    TransformersKwargs,
    logging,
)

logger = logging.get_logger(__name__)
import torch


def normalize_qk_allow_tensor(qk_allow: torch.Tensor | None) -> torch.Tensor | None:
    """Return 2D [seq, seq] float allow matrix, or None."""
    if qk_allow is None or not isinstance(qk_allow, torch.Tensor):
        return None
    a = qk_allow.detach().cpu().to(torch.float32)
    if a.dim() == 2:
        return a
    if a.dim() == 3 and a.shape[0] == 1:
        return a[0]
    if a.dim() == 4 and a.shape[0] == 1:
        return a[0, 0]
    return None


def infer_label_positions(
    labels: torch.Tensor | None, *, seq_len: int, device_cpu: torch.device | None = None
) -> torch.Tensor:
    """
    Training convention: labels == -100 for non-target tokens; else supervised targets.
    Returns 1D long indices of label positions, or arange(seq_len) if unavailable.
    """
    dev = device_cpu or torch.device("cpu")
    if labels is None or not isinstance(labels, torch.Tensor):
        return torch.arange(seq_len, dtype=torch.long, device=dev)
    if labels.dim() != 2 or labels.shape[0] < 1:
        return torch.arange(seq_len, dtype=torch.long, device=dev)
    lab0 = labels[0].detach().cpu().to(dtype=torch.long)
    idx = (lab0 != -100).nonzero(as_tuple=False).view(-1)
    if idx.numel() == 0:
        return torch.arange(min(seq_len, int(lab0.numel())), dtype=torch.long, device=dev)
    return idx


def full_label_to_key_mass(
    qk_acc0: torch.Tensor,
    label_pos: torch.Tensor,
    allow0: torch.Tensor | None,
) -> torch.Tensor:
    """Per key j: sum_{q in label_pos} qk_acc[q,j] (× allow if provided). Shape [seq]."""
    qk = qk_acc0.index_select(0, label_pos.to(dtype=torch.long))
    if allow0 is not None and allow0.shape == qk_acc0.shape:
        qk = qk * allow0.index_select(0, label_pos.to(dtype=torch.long))
    return qk.sum(dim=0)


def segment_label_to_key_mass(
    qk_acc0: torch.Tensor,
    label_pos: torch.Tensor,
    allow0: torch.Tensor | None,
    t_start: int,
    t_end: int,
) -> torch.Tensor:
    """Per-key mass inside [t_start, t_end) from label rows only. Shape [t_end - t_start]."""
    label_pos = label_pos.to(dtype=torch.long)
    block = qk_acc0.index_select(0, label_pos)[:, t_start:t_end]
    if allow0 is not None and allow0.shape == qk_acc0.shape:
        block = block * allow0.index_select(0, label_pos)[:, t_start:t_end]
    return block.sum(dim=0).to(torch.float32)


def local_to_rel_01(local_idx: torch.Tensor, seg_len: int) -> torch.Tensor:
    """Map local indices in [0, seg_len) to [0, 1] along the tool (0 at first key)."""
    if seg_len <= 1:
        return torch.zeros_like(local_idx, dtype=torch.float32)
    return local_idx.to(torch.float32) / float(seg_len - 1)


def topk_local_indices(seg_key: torch.Tensor, k: int) -> torch.Tensor:
    """Largest-mass local positions, 0 .. seg_len-1. Sorted ascending by index."""
    seg_len = int(seg_key.numel())
    if seg_len == 0 or k <= 0:
        return torch.tensor([], dtype=torch.long)
    kk = min(k, seg_len)
    eps = 1e-9
    adjusted = seg_key.to(torch.float32) - torch.arange(
        seg_len, dtype=torch.float32, device=seg_key.device
    ) * eps
    top = torch.topk(adjusted, k=kk, largest=True)
    return torch.sort(top.indices).values


def iter_valid_half_open_spans(
    spans: Any,
    *,
    seq_len: int,
) -> list[tuple[int, int, int, int]]:
    """Yield ``(tool_index, span_index, start, end)`` for valid half-open token spans.

    ``spans`` is ``[T][S][2]`` (dataset / ``per_tool_unmask_spans`` layout).
    """
    out: list[tuple[int, int, int, int]] = []
    if not spans:
        return out
    for t, tool_spans in enumerate(spans):
        if not tool_spans:
            continue
        for s, span in enumerate(tool_spans):
            if not isinstance(span, (list, tuple)) or len(span) < 2:
                continue
            a0, a1 = int(span[0]), int(span[1])
            if a0 < 0 or a1 <= a0:
                continue
            a0 = max(0, min(a0, seq_len))
            a1 = max(0, min(a1, seq_len))
            if a1 <= a0:
                continue
            out.append((int(t), int(s), a0, a1))
    return out


def _segment_topk_entry(
    *,
    seg_key: torch.Tensor,
    abs_start: int,
    topk: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """One scored half-open span: local top-k with position 0 at ``abs_start``."""
    seg_len = int(seg_key.numel())
    local = torch.arange(seg_len, dtype=torch.long, device=seg_key.device)
    abs_idx = local + abs_start
    rel_01 = local_to_rel_01(local, seg_len)
    seg_cpu = seg_key.detach().cpu().to(torch.float32)
    tk = topk_local_indices(seg_cpu, topk)
    topk_rel = local_to_rel_01(tk, seg_len).detach().cpu().to(torch.float32).reshape(-1)
    return {
        **extra,
        "span": [abs_start, abs_start + seg_len],
        "seg_len": seg_len,
        "total_mass": float(seg_cpu.sum().item()),
        "topk_local": tk.tolist(),
        "topk_abs": (abs_start + tk).tolist(),
        "topk_rel_01": topk_rel.tolist(),
        "all_abs": abs_idx.tolist(),
        "all_rel_01": rel_01.tolist(),
        "all_mass": seg_cpu.tolist(),
    }


def pooled_topk_rel_01_frequency(
    values: list[float],
    *,
    k: int,
    count_gt: int,
    exact_decimals: int,
    coarse_decimals: int,
) -> list[dict[str, Any]]:
    """
    Pooled ``topk_rel_01`` scalars → up to ``k`` rows.

    1) Bin all values at ``exact_decimals``; keep only bins with ``count > count_gt``
       (e.g. ``count_gt=1`` drops singletons). Among those, take up to ``k`` bins by
       descending count (tie-break: larger ``rel_01``).
    2) Drop every value whose exact bin was **selected** in (1). On the rest, bin at
       ``coarse_decimals`` and append up to ``k`` rows total.

    Each row includes ``pool_stage``: ``1`` (exact-decimal bin from stage 1) or ``2``
    (coarse-decimal bin from stage 2).
    """
    if k <= 0 or not values:
        return []
    ed = max(0, int(exact_decimals))
    cd = max(0, int(coarse_decimals))
    cg = int(count_gt)
    vf = [float(x) for x in values]

    from decimal import Decimal, ROUND_HALF_UP
    def rq(x: float, d: int) -> float:
        s = f"1.{'0' * d}" if d > 0 else "1"
        return float(Decimal(str(x)).quantize(Decimal(s), rounding=ROUND_HALF_UP))

    c1 = Counter(rq(v, ed) for v in vf)
    eligible = [(a, b) for a, b in c1.items() if b > cg]
    r1 = sorted(eligible, key=lambda t: (-t[1], -t[0]))[:k]
    out: list[dict[str, Any]] = [
        {"rel_01": float(a), "count": int(b), "pool_stage": 1} for a, b in r1
    ]
    chosen_exact = {a for a, _ in r1}

    rem = [v for v in vf if rq(v, ed) not in chosen_exact]
    need = k - len(out)
    if need > 0 and rem:
        c2 = Counter(rq(v, cd) for v in rem)
        r2 = sorted(c2.items(), key=lambda t: (-t[1], -t[0]))[:need]
        out.extend({"rel_01": float(a), "count": int(b), "pool_stage": 2} for a, b in r2)

    return out[:k]


def compute_tool_span_key_scores_and_topk_mask(
    qk_acc0: torch.Tensor,
    label_pos: torch.Tensor,
    per_tool_norm: torch.Tensor,
    allow0: torch.Tensor | None,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fill key scores only inside each tool span (same as visualize script), and set top-k
    positions per span in a binary mask [seq].

    Returns (key_scores [seq], capsule_indices [seq] long 0/1).
    """
    seq = int(qk_acc0.shape[1])
    key_scores = torch.zeros((seq,), dtype=torch.float32)
    capsule = torch.zeros((seq,), dtype=torch.long)
    pts = per_tool_norm.detach().cpu().to(dtype=torch.long)
    label_pos = label_pos.to(dtype=torch.long)

    for t in range(int(pts.shape[0])):
        t_start = int(pts[t, 0].item())
        t_end = int(pts[t, 1].item())
        if t_start < 0 or t_end <= t_start:
            continue
        t_start = max(0, min(t_start, seq))
        t_end = max(0, min(t_end, seq))
        if t_end <= t_start:
            continue

        seg_key = segment_label_to_key_mass(qk_acc0, label_pos, allow0, t_start, t_end)
        key_scores[t_start:t_end] = seg_key

        seg_len = t_end - t_start
        if seg_len <= k:
            capsule[t_start:t_end] = 1
        else:
            topk = topk_local_indices(seg_key, k)
            capsule[t_start + topk] = 1

    return key_scores, capsule


def per_tool_and_global_label_attention_layout(
    qk_acc0: torch.Tensor,
    label_pos: torch.Tensor,
    per_tool_norm: torch.Tensor,
    allow0: torch.Tensor | None,
    *,
    topk: int,
    pool_rel_count_gt: int = 1,
    pool_rel_exact_decimals: int = 8,
    pool_rel_coarse_decimals: int = 2,
) -> dict[str, Any]:
    """
    Per tool: top-k by mass and ``topk_rel_01``. Global: mass top-k over pooled tools.

    ``pooled_topk_rel_01``: concatenated ``topk_rel_01`` from all tools, then
    ``pooled_topk_rel_01_frequency`` (count filter on exact bins + stage-2 coarse).
    """
    if topk < 0:
        raise ValueError("topk must be >= 0.")
    if pool_rel_count_gt < 0:
        raise ValueError("pool_rel_count_gt must be >= 0.")
    if pool_rel_exact_decimals < 0 or pool_rel_coarse_decimals < 0:
        raise ValueError("pool rel decimals must be >= 0.")

    seq = int(qk_acc0.shape[1])
    pts = per_tool_norm.detach().cpu().to(dtype=torch.long)
    label_pos = label_pos.to(dtype=torch.long)

    tools_out: list[dict[str, Any]] = []
    pooled_mass: list[torch.Tensor] = []
    pooled_rel: list[torch.Tensor] = []
    pooled_local: list[torch.Tensor] = []

    for t in range(int(pts.shape[0])):
        t_start = int(pts[t, 0].item())
        t_end = int(pts[t, 1].item())
        if t_start < 0 or t_end <= t_start:
            continue
        t_start = max(0, min(t_start, seq))
        t_end = max(0, min(t_end, seq))
        if t_end <= t_start:
            continue

        seg_key = segment_label_to_key_mass(qk_acc0, label_pos, allow0, t_start, t_end)
        seg_len = t_end - t_start
        local = torch.arange(seg_len, dtype=torch.long, device=seg_key.device)
        abs_idx = local + t_start
        rel_01 = local_to_rel_01(local, seg_len)

        seg_cpu = seg_key.detach().cpu().to(torch.float32)
        tk = topk_local_indices(seg_cpu, topk)
        topk_rel = local_to_rel_01(tk, seg_len).detach().cpu().to(torch.float32).reshape(-1)

        tools_out.append(
            {
                "tool_index": int(t),
                "span": [t_start, t_end],
                "seg_len": seg_len,
                "total_mass": float(seg_cpu.sum().item()),
                "topk_local": tk.tolist(),
                "topk_abs": (t_start + tk).tolist(),
                "topk_rel_01": topk_rel.tolist(),
                "all_abs": abs_idx.tolist(),
                "all_rel_01": rel_01.tolist(),
                "all_mass": seg_cpu.tolist(),
            }
        )

        pooled_mass.append(seg_cpu)
        pooled_rel.append(rel_01.detach().cpu())
        pooled_local.append(local.detach().cpu())

    return _finalize_pooled_layout(
        entries=tools_out,
        pooled_mass=pooled_mass,
        pooled_rel=pooled_rel,
        pooled_local=pooled_local,
        topk=topk,
        pool_rel_count_gt=pool_rel_count_gt,
        pool_rel_exact_decimals=pool_rel_exact_decimals,
        pool_rel_coarse_decimals=pool_rel_coarse_decimals,
        entry_key="tools",
    )


def _finalize_pooled_layout(
    *,
    entries: list[dict[str, Any]],
    pooled_mass: list[torch.Tensor],
    pooled_rel: list[torch.Tensor],
    pooled_local: list[torch.Tensor],
    topk: int,
    pool_rel_count_gt: int,
    pool_rel_exact_decimals: int,
    pool_rel_coarse_decimals: int,
    entry_key: str,
) -> dict[str, Any]:
    flat_topk_rel = [float(x) for row in entries for x in row["topk_rel_01"]]
    pooled_rows = pooled_topk_rel_01_frequency(
        flat_topk_rel,
        k=topk,
        count_gt=int(pool_rel_count_gt),
        exact_decimals=pool_rel_exact_decimals,
        coarse_decimals=pool_rel_coarse_decimals,
    )

    empty_global: dict[str, Any] = {
        "total_mass": 0.0,
        "mass_weighted_mean_rel_01": None,
        "global_num_tool_spans": 0,
        "global_topk_pool_index": [],
        "global_topk_local": [],
        "global_topk_rel_01": [],
        "global_topk_mass": [],
        "pooled_topk_rel_01": {
            "count_gt": int(pool_rel_count_gt),
            "exact_decimals": int(pool_rel_exact_decimals),
            "coarse_decimals": int(pool_rel_coarse_decimals),
            "num_source_values": len(flat_topk_rel),
            "rows": pooled_rows,
        },
    }
    if not pooled_mass:
        return {entry_key: [], "global": empty_global}

    mass_cat = torch.cat(pooled_mass)
    rel_cat = torch.cat(pooled_rel)
    local_cat = torch.cat(pooled_local)

    g_total = float(mass_cat.sum().item())
    if g_total <= 1e-30:
        return {
            entry_key: entries,
            "global": {
                **empty_global,
                "global_num_tool_spans": int(len(entries)),
            },
        }

    wmean = float((rel_cat * mass_cat).sum().item() / g_total)
    n_pool = int(mass_cat.numel())
    kk = min(max(topk, 0), n_pool)
    if kk == 0:
        sel = torch.tensor([], dtype=torch.long)
    else:
        eps = 1e-9
        adjusted = mass_cat.to(torch.float32) - local_cat.to(torch.float32) * eps
        sel = torch.topk(adjusted, k=kk, largest=True).indices
        sel = sel[torch.argsort(mass_cat[sel], descending=True)]

    return {
        entry_key: entries,
        "global": {
            "total_mass": g_total,
            "mass_weighted_mean_rel_01": wmean,
            "global_num_tool_spans": int(len(entries)),
            "global_topk_pool_index": sel.tolist(),
            "global_topk_local": local_cat[sel].tolist() if sel.numel() else [],
            "global_topk_rel_01": rel_cat[sel].tolist() if sel.numel() else [],
            "global_topk_mass": mass_cat[sel].tolist() if sel.numel() else [],
            "pooled_topk_rel_01": {
                "count_gt": int(pool_rel_count_gt),
                "exact_decimals": int(pool_rel_exact_decimals),
                "coarse_decimals": int(pool_rel_coarse_decimals),
                "num_source_values": len(flat_topk_rel),
                "rows": pooled_rows,
            },
        },
    }


def per_argument_and_global_label_attention_layout(
    qk_acc0: torch.Tensor,
    label_pos: torch.Tensor,
    per_tool_unmask_spans: Any,
    allow0: torch.Tensor | None,
    *,
    topk: int,
    pool_rel_count_gt: int = 1,
    pool_rel_exact_decimals: int = 8,
    pool_rel_coarse_decimals: int = 2,
) -> dict[str, Any]:
    """
    Per **argument entry** span: top-k by mass with local position 0 at the entry's first token.
    Spans are full ``\"key\": <value>`` (OpenAI) or whole Toolbench parameter objects
    (see ``resolve_argument_entry_token_spans`` in ``sharegpt.py``).
    """
    if topk < 0:
        raise ValueError("topk must be >= 0.")

    seq = int(qk_acc0.shape[1])
    args_out: list[dict[str, Any]] = []
    pooled_mass: list[torch.Tensor] = []
    pooled_rel: list[torch.Tensor] = []
    pooled_local: list[torch.Tensor] = []

    for t, s, a_start, a_end in iter_valid_half_open_spans(per_tool_unmask_spans, seq_len=seq):
        seg_key = segment_label_to_key_mass(qk_acc0, label_pos, allow0, a_start, a_end)
        seg_len = a_end - a_start
        local = torch.arange(seg_len, dtype=torch.long, device=seg_key.device)
        rel_01 = local_to_rel_01(local, seg_len)
        seg_cpu = seg_key.detach().cpu().to(torch.float32)

        args_out.append(
            _segment_topk_entry(
                seg_key=seg_cpu,
                abs_start=a_start,
                topk=topk,
                extra={"tool_index": t, "arg_index": s},
            )
        )
        pooled_mass.append(seg_cpu)
        pooled_rel.append(rel_01.detach().cpu())
        pooled_local.append(local.detach().cpu())

    return _finalize_pooled_layout(
        entries=args_out,
        pooled_mass=pooled_mass,
        pooled_rel=pooled_rel,
        pooled_local=pooled_local,
        topk=topk,
        pool_rel_count_gt=pool_rel_count_gt,
        pool_rel_exact_decimals=pool_rel_exact_decimals,
        pool_rel_coarse_decimals=pool_rel_coarse_decimals,
        entry_key="arguments",
    )
