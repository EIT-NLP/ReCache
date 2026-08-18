"""Exact inference-time compaction for additive masked GQA attention.

The helper removes only key/value columns that are blocked for every query in
the current batch item and query-head mask pattern. It then evaluates SDPA on
the remaining columns. This changes the amount of attention work, not the
mathematical attention result.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CompactAttentionStats:
    dense_qk_elements: int
    compact_qk_elements: int
    sdpa_calls: int
    wall_time_s: float = 0.0
    sdpa_kernel_time_s: float = 0.0


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _record_sdpa_kernel_time(
    device: torch.device,
    sdpa_events: list[tuple[torch.cuda.Event, torch.cuda.Event]],
) -> float:
    if device.type != "cuda":
        return 0.0
    _sync_device(device)
    return sum(start.elapsed_time(end) for start, end in sdpa_events) / 1000.0


def split_resource_sdpa(
    query_states: torch.Tensor,
    context_key_states_kv: torch.Tensor,
    context_value_states_kv: torch.Tensor,
    context_attention_mask: torch.Tensor,
    resource_key_states_kv: torch.Tensor | None,
    resource_value_states_kv: torch.Tensor | None,
    resource_kv_group_ids: torch.Tensor | None,
    *,
    num_key_value_groups: int,
    full_resource_length: int,
    dropout_p: float = 0.0,
    scale: float | None = None,
) -> tuple[torch.Tensor, CompactAttentionStats]:
    """Exact GQA over a full context cache and a compact resource cache.

    Context K/V are present for every KV group.  Resource K/V contain only the
    structurally selected KV groups and semantically retained token positions.
    Query heads mapped to a selected group attend to both components; all other
    query heads attend only to context.  Column concatenation order is
    immaterial because cached keys have already received their RoPE positions.
    """
    if query_states.dim() != 4 or context_key_states_kv.dim() != 4:
        raise ValueError("Q and context K/V must be rank-4 tensors")
    if context_key_states_kv.shape != context_value_states_kv.shape:
        raise ValueError("context K and V shapes must match")
    bsz, num_heads, q_len, head_dim = query_states.shape
    cb, num_kv_heads, context_len, cd = context_key_states_kv.shape
    if (cb, cd) != (bsz, head_dim):
        raise ValueError("Q and context K/V dimensions do not match")
    if num_kv_heads * num_key_value_groups != num_heads:
        raise ValueError("invalid GQA head configuration")

    context_mask = _expand_additive_mask(
        context_attention_mask,
        batch_size=bsz,
        num_query_heads=num_heads,
        query_length=q_len,
        key_length=context_len,
    )
    selected: dict[int, int] = {}
    retained_resource_len = 0
    if resource_key_states_kv is not None or resource_value_states_kv is not None:
        if resource_key_states_kv is None or resource_value_states_kv is None:
            raise ValueError("resource K and V must either both be present or absent")
        if resource_key_states_kv.shape != resource_value_states_kv.shape:
            raise ValueError("resource K and V shapes must match")
        rb, retained_groups, retained_resource_len, rd = resource_key_states_kv.shape
        if (rb, rd) != (bsz, head_dim):
            raise ValueError("Q and resource K/V dimensions do not match")
        if resource_kv_group_ids is None or resource_kv_group_ids.numel() != retained_groups:
            raise ValueError("resource_kv_group_ids must identify every compact KV group")
        for compact_index, group_id in enumerate(resource_kv_group_ids.tolist()):
            group_id = int(group_id)
            if group_id < 0 or group_id >= num_kv_heads or group_id in selected:
                raise ValueError("invalid or duplicate resource KV-group id")
            selected[group_id] = compact_index

    device = query_states.device
    wall_start = time.perf_counter()
    output = torch.empty_like(query_states)
    compact_elements = 0
    sdpa_calls = 0
    sdpa_kernel_time_s = 0.0
    sdpa_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def run_pattern(kv_groups: list[int], *, include_resource: bool) -> None:
        nonlocal compact_elements, sdpa_calls, sdpa_kernel_time_s
        if not kv_groups:
            return
        group_tensor = torch.tensor(
            kv_groups, dtype=torch.long, device=query_states.device
        )
        head_indices = torch.cat(
            [
                torch.arange(
                    group * num_key_value_groups,
                    (group + 1) * num_key_value_groups,
                    device=query_states.device,
                )
                for group in kv_groups
            ]
        )
        q = query_states.index_select(1, head_indices)
        k = context_key_states_kv.index_select(1, group_tensor)
        v = context_value_states_kv.index_select(1, group_tensor)
        # SDPA receives query-head-aligned K/V. This is the same GQA expansion
        # used by the dense implementation, performed once per visibility pattern.
        k = k.repeat_interleave(num_key_value_groups, dim=1)
        v = v.repeat_interleave(num_key_value_groups, dim=1)
        mask = context_mask.index_select(1, head_indices)
        if include_resource and retained_resource_len:
            compact_rows = torch.tensor(
                [selected[group] for group in kv_groups],
                dtype=torch.long,
                device=query_states.device,
            )
            rk = resource_key_states_kv.index_select(1, compact_rows)
            rv = resource_value_states_kv.index_select(1, compact_rows)
            rk = rk.repeat_interleave(num_key_value_groups, dim=1)
            rv = rv.repeat_interleave(num_key_value_groups, dim=1)
            k = torch.cat((k, rk), dim=2)
            v = torch.cat((v, rv), dim=2)
            mask = torch.cat(
                (
                    mask,
                    torch.zeros(
                        (bsz, head_indices.numel(), q_len, retained_resource_len),
                        dtype=mask.dtype,
                        device=mask.device,
                    ),
                ),
                dim=-1,
            )
        if device.type == "cuda":
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            kernel_start = time.perf_counter()
        pattern_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=dropout_p,
            is_causal=False,
            scale=scale,
        )
        if device.type == "cuda":
            end_event.record()
            sdpa_events.append((start_event, end_event))
        else:
            sdpa_kernel_time_s += time.perf_counter() - kernel_start
        output.index_copy_(1, head_indices, pattern_output)
        compact_elements += int(bsz * head_indices.numel() * q_len * k.shape[2])
        sdpa_calls += 1

    selected_groups = sorted(selected) if retained_resource_len else []
    selected_set = set(selected_groups)
    run_pattern(selected_groups, include_resource=True)
    run_pattern(
        [group for group in range(num_kv_heads) if group not in selected_set],
        include_resource=False,
    )

    dense_elements = int(
        bsz * num_heads * q_len * (context_len + max(0, int(full_resource_length)))
    )
    _sync_device(device)
    wall_time_s = time.perf_counter() - wall_start
    if device.type == "cuda":
        sdpa_kernel_time_s = _record_sdpa_kernel_time(device, sdpa_events)
    return output.transpose(1, 2).contiguous(), CompactAttentionStats(
        dense_qk_elements=dense_elements,
        compact_qk_elements=compact_elements,
        sdpa_calls=sdpa_calls,
        wall_time_s=wall_time_s,
        sdpa_kernel_time_s=sdpa_kernel_time_s,
    )


def _expand_additive_mask(
    attention_mask: torch.Tensor,
    *,
    batch_size: int,
    num_query_heads: int,
    query_length: int,
    key_length: int,
) -> torch.Tensor:
    if attention_mask.dim() != 4:
        raise ValueError("attention_mask must have shape [B, 1|H, Q, K]")
    if attention_mask.shape[0] != batch_size:
        raise ValueError("attention_mask batch dimension does not match queries")
    if attention_mask.shape[2:] != (query_length, key_length):
        raise ValueError("attention_mask query/key dimensions do not match Q/K")
    if attention_mask.shape[1] == 1:
        return attention_mask.expand(
            batch_size, num_query_heads, query_length, key_length
        )
    if attention_mask.shape[1] != num_query_heads:
        raise ValueError("attention_mask head dimension must be 1 or num_query_heads")
    return attention_mask


def compact_masked_sdpa(
    query_states: torch.Tensor,
    key_states_kv: torch.Tensor,
    value_states_kv: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    num_key_value_groups: int,
    dropout_p: float = 0.0,
    scale: float | None = None,
) -> tuple[torch.Tensor, CompactAttentionStats]:
    """Run SDPA after exactly removing globally blocked KV columns.

    Args use Hugging Face attention layout: Q is ``[B,H,Q,D]`` and unrepeated
    K/V are ``[B,G,K,D]``. The returned output is ``[B,Q,H,D]``.
    """
    if query_states.dim() != 4 or key_states_kv.dim() != 4:
        raise ValueError("Q/K/V must be rank-4 tensors")
    if key_states_kv.shape != value_states_kv.shape:
        raise ValueError("key_states_kv and value_states_kv must have equal shapes")
    bsz, num_heads, q_len, head_dim = query_states.shape
    kv_bsz, num_kv_heads, kv_len, kv_head_dim = key_states_kv.shape
    if (kv_bsz, kv_head_dim) != (bsz, head_dim):
        raise ValueError("Q/K/V batch or head dimensions do not match")
    if num_key_value_groups <= 0 or num_kv_heads * num_key_value_groups != num_heads:
        raise ValueError("invalid GQA head configuration")

    mask = _expand_additive_mask(
        attention_mask,
        batch_size=bsz,
        num_query_heads=num_heads,
        query_length=q_len,
        key_length=kv_len,
    )
    device = query_states.device
    wall_start = time.perf_counter()
    output = torch.empty_like(query_states)
    compact_elements = 0
    sdpa_calls = 0
    sdpa_kernel_time_s = 0.0
    sdpa_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    # Batch items may have different masks. Benchmark inference uses B=1, but
    # processing each item independently preserves correctness for general B.
    for batch_index in range(bsz):
        mask_b = mask[batch_index]
        if not mask_b.dtype.is_floating_point:
            raise TypeError("compact_masked_sdpa expects an additive floating-point mask")
        cutoff = torch.finfo(mask_b.dtype).min / 2
        # [H,K]: a key is retained iff at least one current query can access it.
        visible_by_head = (mask_b > cutoff).any(dim=1)
        patterns, inverse = torch.unique(
            visible_by_head, dim=0, return_inverse=True
        )
        for pattern_index in range(int(patterns.shape[0])):
            head_indices = torch.nonzero(
                inverse == pattern_index, as_tuple=False
            ).flatten()
            key_indices = torch.nonzero(
                patterns[pattern_index], as_tuple=False
            ).flatten()
            if key_indices.numel() == 0:
                raise ValueError("attention mask leaves a head pattern without visible keys")

            kv_head_indices = torch.div(
                head_indices, num_key_value_groups, rounding_mode="floor"
            )
            q = query_states[batch_index : batch_index + 1].index_select(
                1, head_indices
            )
            k = key_states_kv[batch_index : batch_index + 1].index_select(
                1, kv_head_indices
            ).index_select(2, key_indices)
            v = value_states_kv[batch_index : batch_index + 1].index_select(
                1, kv_head_indices
            ).index_select(2, key_indices)
            compact_mask = mask_b.index_select(0, head_indices).index_select(
                2, key_indices
            ).unsqueeze(0)

            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            else:
                kernel_start = time.perf_counter()
            group_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=compact_mask,
                dropout_p=dropout_p,
                is_causal=False,
                scale=scale,
            )
            if device.type == "cuda":
                end_event.record()
                sdpa_events.append((start_event, end_event))
            else:
                sdpa_kernel_time_s += time.perf_counter() - kernel_start
            output[batch_index].index_copy_(0, head_indices, group_output[0])
            compact_elements += int(
                head_indices.numel() * q_len * key_indices.numel()
            )
            sdpa_calls += 1

    dense_elements = int(bsz * num_heads * q_len * kv_len)
    _sync_device(device)
    wall_time_s = time.perf_counter() - wall_start
    if device.type == "cuda":
        sdpa_kernel_time_s = _record_sdpa_kernel_time(device, sdpa_events)
    return output.transpose(1, 2).contiguous(), CompactAttentionStats(
        dense_qk_elements=dense_elements,
        compact_qk_elements=compact_elements,
        sdpa_calls=sdpa_calls,
        wall_time_s=wall_time_s,
        sdpa_kernel_time_s=sdpa_kernel_time_s,
    )
