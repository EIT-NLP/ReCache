import torch
from typing import Tuple, Optional
import logging
logger = logging.getLogger(__name__)

class AttentionMask:
    def __init__(self, config):
        self.config = config
        prefix = "capsule_"
        
        # Determine mask type from capsule_unit if available
        capsule_unit = getattr(config, f"{prefix}capsule_unit", None)

        if capsule_unit is not None:
            self.mask_type = capsule_unit
        else:
            # Fallback to causal
            self.mask_type = "causal"
        
        self.window_size = getattr(config, f"{prefix}window_size", 512)

        # visibility configuration
        self.caps_to_raw = getattr(config, f"{prefix}visibility_caps_to_raw", "local")
        self.raw_to_caps = getattr(config, f"{prefix}visibility_raw_to_caps", True)
        self.caps_to_caps = getattr(config, f"{prefix}visibility_caps_to_caps", True)
        
        # sink tokens (streamingLLM)
        self.sink_size = getattr(config, f"{prefix}sink_size", 0)
        # per-tool sinks: keep first N keys of each tool span always visible (causally).
        self.per_tool_sink_size = getattr(config, f"{prefix}per_tool_sink_size", 0)
        # position/tool-segment: when False, no compression; only per-tool self-attention isolation
        self.enable_compression = getattr(config, f"{prefix}position_enable_compression", True)
        # when True, tool tokens can attend to previous system/instruction prefix
        self.tool_can_see_prefix = getattr(config, f"{prefix}position_tool_can_see_prefix", False)
        # when True, apply per-tool self-attention isolation even when compression is enabled
        self.per_tool_self_attention = getattr(config, f"{prefix}position_per_tool_self_attention", False)

    def __call__(
        self,
        attention_mask: torch.Tensor,          # [bsz, kv_len] or None
        input_shape: Tuple[int, int],           # (bsz, q_len)
        dtype: torch.dtype,
        device: torch.device,
        past_kv_length: int,
        capsule_indices: Optional[torch.Tensor] = None,
        tool_boundaries: Optional[torch.Tensor] = None,
        per_tool_boundaries: Optional[torch.Tensor] = None,
        per_tool_unmask_spans: Optional[torch.Tensor] = None,
    ):
        logger.debug(f"[AttentionMask] mask_type={self.mask_type}, input_shape={input_shape}, past_kv_len={past_kv_length}, has_capsule_indices={capsule_indices is not None}")
        bsz, q_len = input_shape
        kv_len = past_kv_length + q_len
        mask = self._base_causal_mask(attention_mask, input_shape, dtype, device, past_kv_length)
        
        # Sanity check the base causal mask
        self._base_causal_mask_sanity_check(mask, input_shape, dtype, device, past_kv_length, attention_mask)
        
        customized_mask = None
        # When set, per-tool sink unmask only fills positions isolation already allows.
        isolation_for_sink: Optional[torch.Tensor] = None

        # Tool-isolation only (no compression): each tool self-attends only within tool; prefix/suffix do not see tool content
        use_per_tool = (
            per_tool_boundaries is not None
            and isinstance(per_tool_boundaries, torch.Tensor)
            and per_tool_boundaries.dim() == 3
            and per_tool_boundaries.shape[2] == 2
        )
        if self.per_tool_self_attention and use_per_tool:
            # Always enforce per-tool isolation when enabled.
            isolation_mask = self._generate_tool_isolation_only_mask(
                shape=(bsz, 1, q_len, kv_len),
                dtype=dtype,
                device=device,
                past_kv_length=past_kv_length,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=per_tool_boundaries,
                per_tool_unmask_spans=per_tool_unmask_spans,
            )
            isolation_for_sink = isolation_mask
            if not self.enable_compression:
                customized_mask = isolation_mask
            else:
                compression_mask = self._compress_mask(
                    attention_mask=attention_mask,
                    input_shape=input_shape,
                    dtype=dtype,
                    device=device,
                    past_kv_length=past_kv_length,
                    capsule_indices=capsule_indices,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_boundaries,
                    per_tool_unmask_spans=per_tool_unmask_spans,
                )
                # Combine: isolation applies regardless of compression mode.
                customized_mask = torch.minimum(isolation_mask, compression_mask).to(dtype)
        
        # baseline
        if self.mask_type != "causal" and customized_mask is None:
            customized_mask = self._compress_mask(
                attention_mask=attention_mask,
                input_shape=input_shape,
                dtype=dtype,
                device=device,
                past_kv_length=past_kv_length,
                capsule_indices=capsule_indices,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=per_tool_boundaries,
                per_tool_unmask_spans=per_tool_unmask_spans,
            )
            logger.debug(f"[AttentionMask] customized_mask shape: {customized_mask.shape}")
            self._mask_sanity_check(customized_mask, capsule_indices, tool_boundaries)
        if customized_mask is not None:
            # Debug: check customized mask values
            custom_min = customized_mask.min().item()
            custom_max = customized_mask.max().item()
            
            # Ensure both masks have the same dtype before combining
            if customized_mask.dtype != mask.dtype:
                customized_mask = customized_mask.to(mask.dtype)
            mask = torch.minimum(mask, customized_mask).to(dtype)

        # Attention sinks (StreamingLLM): force the first ``sink_size`` key positions to be
        # always visible, overriding any prior masking (causal + isolation + compression).
        sink_size = int(getattr(self, "sink_size", 0) or 0)
        if sink_size > 0 and kv_len > 0:
            sk = min(sink_size, kv_len)
            mask[..., :sk] = 0.0

        # Per-tool sinks: unmask the first ``per_tool_sink_size`` keys of each tool span
        # for any causally-valid query. KV pruning in ``_compute_inference_keep_mask`` is
        # updated in lockstep so these positions also survive into the decode phase.
        mask = self._apply_per_tool_sink_unmask(
            mask=mask,
            bsz=bsz,
            q_len=q_len,
            kv_len=kv_len,
            past_kv_length=past_kv_length,
            per_tool_boundaries=per_tool_boundaries,
            isolation_for_sink=isolation_for_sink,
        )

        self._sanity_check(mask, input_shape[0], past_kv_length)
        return mask

    def _apply_per_tool_sink_unmask(
        self,
        mask: torch.Tensor,
        bsz: int,
        q_len: int,
        kv_len: int,
        past_kv_length: int,
        per_tool_boundaries: Optional[torch.Tensor],
        isolation_for_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unmask the first ``per_tool_sink_size`` keys of every tool span (causally).

        For each valid tool span ``[t_start, t_end)`` from ``per_tool_boundaries``, set
        ``mask[b, 0, q, k] = 0`` for every key ``k`` in ``[t_start, min(t_start + N, t_end))``
        whose **global** position is at most the query's global position
        (``q_idx + past_kv_length >= k``). The causal guard preserves the upper-triangle
        invariant checked by ``_sanity_check``.

        When ``isolation_for_sink`` is the per-tool isolation mask from
        ``_generate_tool_isolation_only_mask``, unmasking is restricted to positions that
        isolation already allows (value ``0``). That keeps tool↔tool and gap isolation intact
        while still letting queries that isolation permits (e.g. suffix / decode after tools)
        attend to each tool's opening. When ``isolation_for_sink`` is ``None``, sink unmask
        applies to every causally valid query–key pair (legacy behavior).

        Returns the (possibly updated) ``mask``. No-op when ``per_tool_sink_size <= 0``,
        when ``per_tool_boundaries`` is missing/malformed, or when no tool span is valid.
        """
        per_tool_sink_size = int(getattr(self, "per_tool_sink_size", 0) or 0)
        if (
            per_tool_sink_size <= 0
            or kv_len <= 0
            or per_tool_boundaries is None
            or not isinstance(per_tool_boundaries, torch.Tensor)
            or per_tool_boundaries.dim() != 3
            or per_tool_boundaries.shape[2] != 2
            or per_tool_boundaries.shape[0] != bsz
        ):
            return mask

        t_starts = per_tool_boundaries[..., 0]  # [B, max_tools]
        t_ends = per_tool_boundaries[..., 1]    # [B, max_tools]
        valid_t = (t_starts >= 0) & (t_ends > t_starts)
        if not bool(valid_t.any().item()):
            return mask

        # Clamp per-tool sink end by the tool's own end so we don't bleed into the next
        # segment when a tool is shorter than ``per_tool_sink_size``.
        sink_ends = torch.minimum(t_starts + per_tool_sink_size, t_ends)

        device = mask.device
        kv_idx = torch.arange(kv_len, device=device)                            # [kv_len]
        # in_sink_b[b, k] = True iff key k falls inside any valid tool's first-N region.
        in_sink_b = (
            (kv_idx[None, None, :] >= t_starts.unsqueeze(-1))
            & (kv_idx[None, None, :] < sink_ends.unsqueeze(-1))
            & valid_t.unsqueeze(-1)
        ).any(dim=1)                                                            # [B, kv_len]

        if not bool(in_sink_b.any().item()):
            return mask

        # Causal-respecting: query at global pos q can see key k only if q >= k.
        q_idx = torch.arange(q_len, device=device) + past_kv_length             # [q_len]
        causal_ok = q_idx[:, None] >= kv_idx[None, :]                           # [q_len, kv_len]

        allowed = (
            in_sink_b[:, None, None, :]
            & causal_ok[None, None, :, :]
        )                                                                       # [B, 1, q_len, kv_len]
        if isolation_for_sink is not None:
            if isolation_for_sink.shape != mask.shape:
                raise ValueError(
                    f"isolation_for_sink shape {tuple(isolation_for_sink.shape)} "
                    f"does not match mask shape {tuple(mask.shape)}"
                )
            iso = isolation_for_sink
            if iso.dtype != mask.dtype:
                iso = iso.to(dtype=mask.dtype)
            # Isolation uses 0 for allowed pairs and finfo.min for forbidden.
            allowed = allowed & (iso == 0)
        return mask.masked_fill(allowed, 0.0)

    def get_causal_only_mask(
        self,
        attention_mask: torch.Tensor,
        input_shape: Tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
        past_kv_length: int,
    ) -> torch.Tensor:
        """Return only the base causal mask (no compression). Used for layers/heads that do not use compression."""
        return self._base_causal_mask(attention_mask, input_shape, dtype, device, past_kv_length)

    
    def _base_causal_mask(
        self,
        attention_mask: torch.Tensor,          # [bsz, kv_len] or None
        input_shape: Tuple[int, int],           # (bsz, q_len)
        dtype: torch.dtype,
        device: torch.device,
        past_kv_len: int,
    ):
        """Generate base causal mask with optional sink token support (StreamingLLM)."""
        bsz, q_len = input_shape
        kv_len = past_kv_len + q_len
        
        if q_len <= 0:
            raise ValueError(f"Invalid q_len in input_shape: {input_shape}")
        if bsz <= 0:
            raise ValueError(f"Invalid bsz in input_shape: {input_shape}")
        
        # j <= i + past_kv_len
        rows = torch.arange(q_len, device=device).view(-1, 1)
        cols = torch.arange(kv_len, device=device).view(1, -1)
        causal_mask = cols <= (rows + past_kv_len)

        # sliding window mask
        if getattr(self, "sliding_window", None) is not None:
            window_mask = cols >= (rows + past_kv_len - self.sliding_window + 1)
            causal_mask = causal_mask & window_mask

        # 3. Padding Mask (attention_mask)
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                padding_mask = attention_mask[:, None, None, :].bool()
            else:
                padding_mask = attention_mask.bool()
            combined_mask = causal_mask & padding_mask
        else:
            combined_mask = causal_mask
        
        mask = torch.full(
            (bsz, 1, q_len, kv_len),
            fill_value=torch.finfo(dtype).min, 
            device=device, 
            dtype=dtype
        )
        mask.masked_fill_(combined_mask, 0.0)
        return mask
    
    def _base_causal_mask_sanity_check(
        self,
        mask: torch.Tensor,
        input_shape: Tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
        past_kv_len: int,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        # 1. define the area
        q_len, kv_len = mask.shape[-2], mask.shape[-1]
        finfo_min = torch.finfo(dtype).min
        
        # 2. upper_tri (Forbidden Zone: must be min)
        upper = torch.triu_indices(q_len, kv_len, offset=past_kv_len + 1, device=mask.device)
        upper_values = mask[..., upper[0], upper[1]]
        
        # 3. lower_tri (Allowed Zone: must be 0)
        lower = torch.tril_indices(q_len, kv_len, offset=past_kv_len, device=mask.device)
        lower_values = mask[..., lower[0], lower[1]]

        if not torch.all(upper_values == finfo_min):
            logger.error("[attention_mask] upper_tri not fully masked")
        else:
            logger.debug("[attention_mask] upper_tri fully masked")
        if not torch.all(lower_values == 0.0):
            logger.error("[attention_mask] lower_tri not fully masked")
        else:
            logger.debug("[attention_mask] lower_tri fully masked")

    def _build_per_tool_assignments(
        self,
        bsz: int,
        q_len: int,
        kv_len: int,
        offset: int,
        per_tool_boundaries: torch.Tensor,
        per_tool_unmask_spans: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map query/key positions to tool IDs. Returns (q_tool, k_tool, in_comp_k, self_attn_mask)."""
        q_idx = torch.arange(q_len, device=device) + offset
        k_idx = torch.arange(kv_len, device=device)
        max_tools = per_tool_boundaries.shape[1]
        # tool_id >= 0 means "in a tool".
        # tool_id == -1 means "prefix/suffix outside tools".
        # tool_id == -2 means "unmasked span inside tool" (globally visible, but still part of tool text).
        q_tool = torch.full((bsz, q_len), -1, device=device, dtype=torch.long)
        k_tool = torch.full((bsz, kv_len), -1, device=device, dtype=torch.long)
        for t in range(max_tools):
            t_starts = per_tool_boundaries[:, t, 0].view(bsz, 1)
            t_ends = per_tool_boundaries[:, t, 1].view(bsz, 1)
            q_tool.masked_fill_((q_idx >= t_starts) & (q_idx < t_ends), t)
            k_tool.masked_fill_((k_idx >= t_starts) & (k_idx < t_ends), t)
        if (
            per_tool_unmask_spans is not None
            and isinstance(per_tool_unmask_spans, torch.Tensor)
            and per_tool_unmask_spans.dim() == 4
            and per_tool_unmask_spans.shape[:2] == per_tool_boundaries.shape[:2]
            and per_tool_unmask_spans.shape[-1] == 2
        ):
            n_spans = per_tool_unmask_spans.shape[2]
            for t in range(max_tools):
                for s in range(n_spans):
                    u_starts = per_tool_unmask_spans[:, t, s, 0].view(bsz, 1)
                    u_ends = per_tool_unmask_spans[:, t, s, 1].view(bsz, 1)
                    k_tool.masked_fill_(
                        (u_starts >= 0) & (u_ends > u_starts) & (k_idx >= u_starts) & (k_idx < u_ends),
                        -2,
                    )
        self_attn_mask = q_idx.view(1, q_len, 1) == k_idx.view(1, 1, kv_len)
        in_comp_k = (k_tool >= 0)
        return q_tool, k_tool, in_comp_k, self_attn_mask

    def _apply_per_tool_isolation_rules(
        self,
        mask: torch.Tensor,
        q_tool: torch.Tensor,
        k_tool: torch.Tensor,
        in_comp_k: torch.Tensor,
        self_attn_mask: torch.Tensor,
        min_val: float,
        *,
        tool_can_see_prefix: Optional[bool] = None,
    ) -> None:
        """Apply only: tools cannot see each other; each tool can only see itself (and optionally prefix). Mutates mask."""
        if tool_can_see_prefix is None:
            tool_can_see_prefix = self.tool_can_see_prefix
        q_is_tool = (q_tool >= 0).unsqueeze(2)
        k_is_tool = (k_tool >= 0).unsqueeze(1)
        tool_mismatch = (q_tool.unsqueeze(2) != k_tool.unsqueeze(1))
        # self-attention
        mask.masked_fill_(q_is_tool & k_is_tool & tool_mismatch, min_val)
        if not tool_can_see_prefix:
            # Only *real* prefix/suffix is blocked; unmasked (-2) spans remain visible.
            k_is_prefix = (k_tool == -1).unsqueeze(1)
            mask.masked_fill_(q_is_tool & k_is_prefix, min_val)

    def _generate_tool_isolation_only_mask(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        past_kv_length: int,
        tool_boundaries: Optional[torch.Tensor],
        per_tool_boundaries: torch.Tensor,
        per_tool_unmask_spans: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Per-tool self-attention only (no capsules): tools cannot see each other, only themselves.

        Outside-tool tokens (prefix/suffix/assistant) may still attend to tool tokens; this matches
        the common "tool isolation" semantics where only tool↔tool cross-attention is blocked.
        """
        bsz, _, q_len, kv_len = shape
        min_val = torch.finfo(dtype).min
        mask = torch.zeros((bsz, q_len, kv_len), device=device, dtype=dtype)

        # Determine the full tools region from tool_boundaries (or infer from per_tool_boundaries).
        # Tokens in this region but not assigned to any tool (tags, brackets, whitespace)
        # must also be hidden — otherwise they show as thin green lines.
        q_idx = torch.arange(q_len, device=device) + past_kv_length
        k_idx = torch.arange(kv_len, device=device)
        if (
            tool_boundaries is not None
            and isinstance(tool_boundaries, torch.Tensor)
            and tool_boundaries.dim() == 2
            and tool_boundaries.shape[1] == 2
        ):
            tb_starts = tool_boundaries[:, 0].view(bsz, 1)
            tb_ends = tool_boundaries[:, 1].view(bsz, 1)
        else:
            # Infer from per_tool_boundaries: [first tool start, last tool end)
            valid = per_tool_boundaries[:, :, 0] !=-1
            tb_starts = per_tool_boundaries[:, :, 0].masked_fill(~valid, kv_len).min(dim=1).values.view(bsz, 1)
            tb_ends = per_tool_boundaries[:, :, 1].masked_fill(~valid, 0).max(dim=1).values.view(bsz, 1)

        # Build initial tool assignments.
        q_tool, k_tool, in_comp_k, self_attn_mask = self._build_per_tool_assignments(
            bsz, q_len, kv_len, past_kv_length, per_tool_boundaries, None, device
        )

        # Edge handling: treat boundary-adjacent "gap" tokens as belonging to first/last tool.
        #
        # In ShareGPT tool lists there are often structural tokens (e.g., '[' / ']' / separators)
        # that fall inside the overall tools region but outside the per-tool JSON element spans.
        # For visualization and masking, we want:
        # - the tools-region start token to behave like part of the first tool
        # - the tools-region end token to behave like part of the last tool
        #
        # Concretely: any positions in [tb_start, first_tool_start) (or [last_tool_end, tb_end))
        # that are currently unassigned (tool_id == -1) are assigned to first/last tool.
        max_tools = per_tool_boundaries.shape[1]
        valid_tools = per_tool_boundaries[:, :, 0] != -1
        if valid_tools.any():
            tool_ids = torch.arange(max_tools, device=device).view(1, -1).expand(bsz, -1)
            # first/last tool index per batch
            first_tool = torch.where(valid_tools, tool_ids, tool_ids.new_full((), max_tools)).min(dim=1).values
            last_tool = torch.where(valid_tools, tool_ids, tool_ids.new_zeros(())).max(dim=1).values
            for b in range(bsz):
                if not valid_tools[b].any():
                    continue
                ft = int(first_tool[b].item())
                lt = int(last_tool[b].item())
                tb_s = int(tb_starts[b, 0].item())
                tb_e = int(tb_ends[b, 0].item())
                if tb_s < 0 or tb_e <= tb_s:
                    continue
                first_start = int(per_tool_boundaries[b, ft, 0].item())
                last_end = int(per_tool_boundaries[b, lt, 1].item())
                # Clamp to region.
                first_start = max(tb_s, min(first_start, tb_e))
                last_end = max(tb_s, min(last_end, tb_e))

                # Keys: [tb_s, first_start) -> first tool; [last_end, tb_e) -> last tool
                if first_start > tb_s:
                    pre_k = (k_idx >= tb_s) & (k_idx < first_start) & (k_tool[b] == -1)
                    k_tool[b].masked_fill_(pre_k, ft)
                if tb_e > last_end:
                    post_k = (k_idx >= last_end) & (k_idx < tb_e) & (k_tool[b] == -1)
                    k_tool[b].masked_fill_(post_k, lt)

                # Queries (global q_idx): same logic within the tools region slice.
                if first_start > tb_s:
                    pre_q = (q_idx >= tb_s) & (q_idx < first_start) & (q_tool[b] == -1)
                    q_tool[b].masked_fill_(pre_q, ft)
                if tb_e > last_end:
                    post_q = (q_idx >= last_end) & (q_idx < tb_e) & (q_tool[b] == -1)
                    q_tool[b].masked_fill_(post_q, lt)

            # Update in_comp_k to reflect the adjusted assignments.
            in_comp_k = (k_tool >= 0)
        # Apply the core per-tool isolation rules on the (possibly adjusted) assignments.
        self._apply_per_tool_isolation_rules(mask, q_tool, k_tool, in_comp_k, self_attn_mask, min_val)

        k_in_tools_region = (k_idx >= tb_starts) & (k_idx < tb_ends)
        q_in_tools_region = (q_idx >= tb_starts) & (q_idx < tb_ends)

        # Boundary tokens at [tb_start, tb_end): first and last index behave like first/last tool
        # for gap masking — they stay visible to tool queries and can see tool keys (not "gap").
        valid_tb = (tb_starts >= 0) & (tb_ends > tb_starts)
        q_at_region_start = (q_idx.unsqueeze(0) == tb_starts) & valid_tb
        q_at_region_end = (q_idx.unsqueeze(0) == (tb_ends - 1)) & valid_tb
        k_at_region_start = (k_idx.unsqueeze(0) == tb_starts) & valid_tb
        k_at_region_end = (k_idx.unsqueeze(0) == (tb_ends - 1)) & valid_tb

        # 1. Prefix/suffix queries cannot see ANY key in the tools region (including gap tokens).
        # q_outside = (~q_in_tools_region).unsqueeze(2)
        # k_inside = k_in_tools_region.unsqueeze(1)
        # mask.masked_fill_(q_outside & k_inside, min_val)

        # 2. Gap tokens inside the tools region (not assigned to any tool) as queries
        #    cannot see tool content either — only other gap tokens and prefix (via causal).
        #    Exclude region start/end: they align with first/last tool for visibility.
        q_gap = (
            q_in_tools_region & (q_tool == -1) & ~(q_at_region_start | q_at_region_end)
        ).unsqueeze(2)
        k_in_tool = (k_tool != -1).unsqueeze(1)
        mask.masked_fill_(q_gap & k_in_tool & ~self_attn_mask, min_val)

        # 3. Any query token inside the tool boundary should not see gap tokens.
        #    Gap keys exclude region start/end (tags / delimiters treated like first/last tool).
        q_in_tools = q_in_tools_region.unsqueeze(2)
        k_gap = (
            k_in_tools_region & (k_tool == -1) & ~(k_at_region_start | k_at_region_end)
        ).unsqueeze(1)
        # Preserve causal requirement: every token must be able to attend to itself.
        mask.masked_fill_(q_in_tools & k_gap & ~self_attn_mask, min_val)
        return mask.unsqueeze(1)
     
    def _compress_mask(
        self,
        attention_mask: torch.Tensor,
        input_shape: Tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
        past_kv_length: int,
        capsule_indices: Optional[torch.Tensor] = None,
        tool_boundaries: Optional[torch.Tensor] = None,
        per_tool_boundaries: Optional[torch.Tensor] = None,
        per_tool_unmask_spans: Optional[torch.Tensor] = None,
    ):
        """Compression visibility from ``capsule_indices`` (capsule vs raw layout); optional per-tool isolation."""
        bsz, q_len = input_shape
        kv_len = past_kv_length + q_len
        shape = (bsz, 1, q_len, kv_len)
        return self._generate_block_mask(
            shape=shape,
            dtype=dtype,
            device=device,
            offset=past_kv_length,
            capsule_indices=capsule_indices,
            tool_boundaries=tool_boundaries,
            per_tool_boundaries=per_tool_boundaries,
            per_tool_unmask_spans=per_tool_unmask_spans,
        )
    
    def _generate_block_mask(self, shape, dtype, device, offset, capsule_indices=None, tool_boundaries=None, per_tool_boundaries=None, per_tool_unmask_spans=None):
        bsz, _, q_len, kv_len = shape
        min_val = torch.finfo(dtype).min

        q_idx = torch.arange(q_len, device=device) + offset
        k_idx = torch.arange(kv_len, device=device)
        
        mask = torch.zeros((bsz, q_len, kv_len), device=device, dtype=dtype)

        if capsule_indices is None:
            return mask.unsqueeze(1)
        if capsule_indices.dim() == 1:
            capsule_indices = capsule_indices.unsqueeze(0).expand(bsz, -1)
        
        # key side info
        is_k_capsule = (capsule_indices > 0) # [bsz, kv_len]
        is_k_raw = ~is_k_capsule
        # query side info
        current_capsule_info = capsule_indices[:, offset : offset + q_len]
        is_q_capsule = (current_capsule_info > 0)   
        is_q_raw = ~(current_capsule_info > 0)
        
        # test_key_capsule_size = is_k_capsule.sum().item()
        # logger.debug(f"[AttentionMask] test_key_capsule_size: {test_key_capsule_size}")
        # test_key_raw_size = is_k_raw.sum().item()
        # logger.debug(f"[AttentionMask] test_key_raw_size: {test_key_raw_size}")
        # test_query_raw_size = is_q_raw.sum().item()
        # logger.debug(f"[AttentionMask] test_query_raw_size: {test_query_raw_size}")
        
        # compression region: {tool boundaries} (where raw tokens must be hidden)
        in_comp_k = torch.ones((bsz, kv_len), dtype=torch.bool, device=device)
        in_comp_q = torch.zeros((bsz, q_len), dtype=torch.bool, device=device)
        if tool_boundaries is not None:
            starts = tool_boundaries[:, 0].view(bsz, 1)
            ends = tool_boundaries[:, 1].view(bsz, 1)
            in_comp_k = (k_idx >= starts) & (k_idx < ends)
            in_comp_q = (q_idx >= starts) & (q_idx < ends)

        use_per_tool = (
            per_tool_boundaries is not None
            and isinstance(per_tool_boundaries, torch.Tensor)
            and per_tool_boundaries.dim() == 3
            and per_tool_boundaries.shape[2] == 2
        )

        if self.per_tool_self_attention and use_per_tool:
            q_tool, k_tool, in_comp_k, self_attn_mask = self._build_per_tool_assignments(
                bsz, q_len, kv_len, offset, per_tool_boundaries, per_tool_unmask_spans, device
            )
            # When per-tool self-attention isolation is enabled, cross-tool attention should always
            # be masked for tool queries. Capsule indices affect *subsequent* (non-tool) queries via
            # compression rules, not cross-tool visibility inside the tools region.
            self._apply_per_tool_isolation_rules(
                mask,
                q_tool,
                k_tool,
                in_comp_k,
                self_attn_mask,
                min_val
            )
            # Compression-only: real prefix/suffix (tool_id == -1) cannot see raw tool content.
            # Unmasked-span tokens (tool_id == -2) are still part of the tool and CAN see it.
            q_not_in_tool = (q_tool == -1).unsqueeze(2)
            k_raw_in_tool = is_k_raw.unsqueeze(1) & in_comp_k.unsqueeze(1)
            mask.masked_fill_(q_not_in_tool & k_raw_in_tool & ~self_attn_mask, min_val)
            if logger.isEnabledFor(logging.DEBUG):
                for b in range(min(bsz, 1)):
                    for t in range(per_tool_boundaries.shape[1]):
                        ts = int(per_tool_boundaries[b, t, 0].item())
                        te = int(per_tool_boundaries[b, t, 1].item())
                        if ts < 0 or te <= ts:
                            continue
                        exposed = [int(k) for k in range(ts, min(te, kv_len))
                                   if not in_comp_k[b, k].item()]
                        capsules = [int(k) for k in range(ts, min(te, kv_len))
                                    if is_k_capsule[b, k].item()]
                        logger.debug(
                            "[mask] tool=%d [%d,%d) capsules=%s exposed_raw(in_comp=False)=%s",
                            t, ts, te, capsules, exposed,
                        )
        else:
            # fixed strategy
            should_hide_key = (is_k_raw & in_comp_k).unsqueeze(1)
            query_is_restricted = (is_q_raw & ~in_comp_q).unsqueeze(2)
            raw_to_raw_mask = query_is_restricted & should_hide_key
            self_attn_mask = q_idx.view(1, q_len, 1) == k_idx.view(1, 1, kv_len)
            mask.masked_fill_(raw_to_raw_mask & ~self_attn_mask, min_val)
            # Segment id = number of capsule slots strictly to the left (matches interleaved insert layout).
            cap = is_k_capsule.long()
            seg_kv = cap.cumsum(dim=1) - cap
            q_gather = q_idx.long().unsqueeze(0).expand(bsz, q_len)
            q_seg_b = seg_kv.gather(1, q_gather)
            is_cross_attn = q_seg_b.unsqueeze(2) != seg_kv.unsqueeze(1)
            cross_compression_mask = query_is_restricted & is_cross_attn & should_hide_key
            mask.masked_fill_(cross_compression_mask, min_val)

        return mask.unsqueeze(1)
    
    
    def _mask_sanity_check(self, mask, capsule_indices, tool_boundaries):
        if tool_boundaries is None or capsule_indices is None:
            return
        bsz, _, q_len, kv_len = mask.shape
        is_capsule = capsule_indices.bool()
        is_raw = ~is_capsule

        k_idx = torch.arange(kv_len, device=mask.device)
        starts = tool_boundaries[:, 0].view(bsz, 1)
        ends = tool_boundaries[:, 1].view(bsz, 1)
        is_compressed = (k_idx >= starts) & (k_idx < ends)
        
        for b in range(bsz):
            for q in range(q_len):
                kv_idx_of_q = (kv_len - q_len) + q
                # (i) query capsule see all previous raw tokens
                if is_capsule[b, kv_idx_of_q]:
                    prev_raw_indices = torch.where(is_raw[b, :kv_idx_of_q])[0]
                    if not torch.all(mask[b, 0, q, prev_raw_indices] == 0):
                        pass
                        # raise ValueError(f"[AttentionMask] ❌ Fail (i): Capsule at {kv_idx_of_q} BLOCKED from seeing some raw tokens.")
            
                # (ii) query raw token must NOT see raw keys in the compression zone
                else:
                    pass
        #             compressed_raw_prev = torch.where(
        #             is_raw[b, :kv_idx_of_q] & is_compressed[b, :kv_idx_of_q]
        #         )[0]
        #             # Check if any previous raw tokens are visible (0.0)
        #             if torch.any(mask[b, 0, q, compressed_raw_prev] == 0):
        #                 bad_indices = compressed_raw_prev[mask[b, 0, q, compressed_raw_prev] == 0]
        #                 raise ValueError(f"[AttentionMask] ❌ Fail (ii): Raw token at {kv_idx_of_q} can see raw tokens at {bad_indices.tolist()}.")
        # logger.debug(f"✅ [AttentionMask] mask sanity check passed")
                


    def _sanity_check(self, mask, bsz, offset):
        # No NaNs
        if torch.isnan(mask).any(): 
            raise ValueError("[AttentionMask] NaN detected in mask")

        q_len, kv_len = mask.shape[-2:]
        assert mask.shape == (bsz, 1, q_len, kv_len), f"Expected shape {(bsz, 1, q_len, kv_len)}, got {mask.shape}"

        # value correctness check
        max_val = mask.max().item()
        min_val = mask.min().item()
        dtype_min = torch.finfo(mask.dtype).min
        
        assert max_val == 0.0, f"mask max must be 0, got {max_val}"
        
        # During generation (q_len=1, past_kv_len>0), mask can be all zeros (query attends to all past)
        # This is valid: the new query token can attend to all cached keys
        if min_val == 0.0 and max_val == 0.0 and q_len == 1 and offset > 0:
            # All zeros during generation is valid - skip min_val check
            logger.debug(f"[Sanity Check] Mask is all zeros (valid during generation: q_len=1, past_kv_len={offset})")
        else:
            # Normal case: mask should have blocked positions (min_val should be -inf or dtype.min)
            is_min_val = (
                min_val == float("-inf") or 
                min_val == dtype_min or 
                abs(min_val - dtype_min) < abs(dtype_min) * 1e-5
            )
            assert is_min_val, \
                f"mask min must be -inf or dtype.min ({dtype_min}), got {min_val} (diff: {abs(min_val - dtype_min)})"

        # causal check: Upper triangle (shifted by offset) must be blocked
        # Exception: sink tokens (first sink_size positions) are always visible
        for i in range(q_len):
            query_global_pos = i + offset
            future_row = None
            # Check future tokens (after this query position), excluding sink tokens
            if query_global_pos + 1 < kv_len:
                # Get positions after current query
                future_start = query_global_pos + 1
                # Skip sink tokens in the check
                if future_start < self.sink_size:
                    future_start = self.sink_size
                if future_start < kv_len:
                    future_row = mask[0, 0, i, future_start:]
            if future_row is not None and (future_row == 0).any():
                raise ValueError(f"Causal Violation at row {i}: Future tokens are visible.")

        # diagonal check (within current window)
        if q_len > 1 and offset < kv_len:  # Only check during prefill
            diag_end = min(q_len, kv_len - offset)
            if diag_end > 0:
                diag = torch.diagonal(mask[0, 0, :diag_end, offset:offset+diag_end])
                if (diag < 0).any(): 
                    raise ValueError("Causal violation: Token should see itself")
        
        logger.debug(f"[Sanity Check] attention mask passed")
