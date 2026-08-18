# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Callable
from copy import deepcopy
import imp
import random
import os
import hashlib
import json
from typing import Dict, Optional, Tuple, Any, List, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from transformers.activations import ACT2FN
from transformers.generation.utils import GenerationMixin
from transformers.modeling_layers import (
    GradientCheckpointingLayer,
)
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RotaryEmbedding,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3MLP,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.utils import (
    TransformersKwargs,
    logging,
)

logger = logging.get_logger(__name__)

from transformers.integrations import is_deepspeed_zero3_enabled
import deepspeed
from deepspeed.runtime.zero import GatheredParameters
from torch.nn import CrossEntropyLoss

from .configuration_qwen3 import Qwen3Config
from ..attention_mask import AttentionMask
from ..compact_attention import compact_masked_sdpa, split_resource_sdpa
from ..model_utils.label_cross_attention_utils import (
    compute_tool_span_key_scores_and_topk_mask,
    infer_label_positions,
)
from ..model_utils.visualization_utils import (
    visualize_rope,
    visualize_position_ids,
    visualize_attention_mask,
    visualize_compression_dynamic_attn_assignment,
    visualize_compression_dynamic_lh_probe,
    visualize_attention_mask_per_head,
    save_attention_mask_to_file,
    visualize_attention_scores_topk,
    timestamp as visualization_timestamp,
)
from configs.base.insertion_rules import VocabMode, InsertRule, CapsuleTokenSource, ExistingTokenPosition, StrategyInterval

import contextlib

TEMP_VIS = True
@contextlib.contextmanager
def _null_context():
    """No-op context manager, used when ZeRO-3 is not active."""
    yield

def _build_scorer_model_from_state(
    config: "Qwen3Config",
    state_dict: dict,
    device: torch.device,
) -> "Qwen3Model":
    """
    Construct a fresh Qwen3Model from `config`, load plain-tensor weights from
    `state_dict`, freeze, and move to `device`.

    This is the only safe way to produce a standalone scorer under ZeRO-3:
    deepcopy of a ZeRO-3 model copies ds_status / ds_id / ds_numel metadata
    that still points into the original engine's partitioning state, causing
    the "Parameter and ds_status" error immediately on first use.
    """
    scorer = Qwen3Model(config)
    # state_dict values must be plain CPU tensors (gathered before this call)
    missing, unexpected = scorer.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(
            "[attention_topk] scorer missing keys (may be capsule-only params): %s",
            missing[:10],
        )
    if unexpected:
        logger.warning(
            "[attention_topk] scorer unexpected keys: %s", unexpected[:10]
        )
    scorer.eval()
    scorer.requires_grad_(False)
    # Detach every parameter from the autograd graph and make it contiguous.
    for p in scorer.parameters():
        p.data = p.data.detach().contiguous()
    scorer = scorer.to(device=device)
    return scorer



# Bump when attention_topk scoring semantics change (invalidates disk cache / in-memory memo).
_ATTENTION_TOPK_SCORE_CACHE_TAG = "lblxq"


class AttentionTopKScoreCollector:
    """
    Accumulates full-sequence attention mass for attention_topk selection:

      qk_acc[b, q, k] += sum_heads attn[b, head, q, k]   (each layer)

    Per-tool top-k keys are chosen later from label-query cross-attention into each span
    (same aggregation as ``model_utils.label_cross_attention_utils``).
    """

    def __init__(self, qk_acc: torch.Tensor):
        # qk_acc: [bsz, seq_len, seq_len] float32 — summed over heads per layer, across layers
        self.qk_acc = qk_acc

    @torch.no_grad()
    def accumulate(self, attn_weights: torch.Tensor) -> None:
        if attn_weights is None or attn_weights.dim() != 4:
            return
        bsz, _, q_len, kv_len = attn_weights.shape
        aw = attn_weights.sum(dim=1)  # [bsz, q_len, kv_len]
        q_max = min(q_len, self.qk_acc.shape[-2])
        k_max = min(kv_len, self.qk_acc.shape[-1])
        self.qk_acc[:, :q_max, :k_max] += aw[:, :q_max, :k_max].to(self.qk_acc.dtype)


class CompressionLHScoreCollector:
    """
    Per-layer, per-head accumulation of in-tool attention mass for compression_dynamic ranking.

    Optional ``qk_acc`` (shape [B, T, T]): summed over heads each layer, accumulated across
    layers — used for compression_dynamic attention visualizations (cross_attention probe).
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        per_tool_boundaries: torch.Tensor,
        device: torch.device,
        qk_acc: torch.Tensor | None = None,
    ):
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.per_tool_boundaries = per_tool_boundaries
        self.qk_acc = qk_acc
        self.acc = torch.zeros(
            (self.num_layers, self.num_heads),
            dtype=torch.float32,
            device=device,
        )

    @torch.no_grad()
    def accumulate(self, layer_idx: int, attn_weights: torch.Tensor) -> None:
        if attn_weights is None or attn_weights.dim() != 4:
            return
        bsz, nh, q_len, kv_len = attn_weights.shape
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return
        nh = min(nh, self.num_heads)
        if self.qk_acc is not None:
            aw = attn_weights.float().sum(dim=1)
            q_max = min(q_len, self.qk_acc.shape[-2])
            k_max = min(kv_len, self.qk_acc.shape[-1])
            self.qk_acc[:, :q_max, :k_max] += aw[:, :q_max, :k_max]
        max_tools = self.per_tool_boundaries.shape[1]
        for b in range(bsz):
            for t in range(max_tools):
                t_start = int(self.per_tool_boundaries[b, t, 0].item())
                t_end = int(self.per_tool_boundaries[b, t, 1].item())
                if t_start < 0 or t_end <= t_start:
                    continue
                t_end = min(t_end, kv_len)
                if t_start >= kv_len:
                    continue
                seg = attn_weights[b, :nh, t_start:t_end, t_start:t_end]
                seg_key = seg.sum(dim=1).sum(dim=-1)
                self.acc[layer_idx, :nh] += seg_key.to(self.acc.dtype)


def _topk_indices_largest(scores_1d: torch.Tensor, k: int) -> list[int]:
    n = int(scores_1d.numel())
    if n == 0 or k <= 0:
        return []
    k = min(k, n)
    if k >= n:
        return list(range(n))
    eps = 1e-9
    adj = scores_1d.float() - torch.arange(n, device=scores_1d.device, dtype=torch.float32) * eps
    return torch.topk(adj, k=k, largest=True).indices.cpu().tolist()


def _fallback_per_tool_boundaries(
    batch_size: int, seq_len: int, device: torch.device
) -> torch.Tensor:
    t = torch.zeros(batch_size, 1, 2, dtype=torch.long, device=device)
    t[:, 0, 1] = int(seq_len)
    return t


def _extract_shared_tool_spans_or_raise(
    per_tool_boundaries: torch.Tensor, *, seq_len: int
) -> list[tuple[int, int]]:
    """Parse per-tool spans and ensure all batch rows share identical spans."""
    if per_tool_boundaries.dim() != 3 or per_tool_boundaries.shape[-1] != 2:
        raise ValueError(
            f"per_tool_boundaries must be [B, max_tools, 2], got {tuple(per_tool_boundaries.shape)}"
        )
    bsz = per_tool_boundaries.shape[0]
    max_tools = per_tool_boundaries.shape[1]

    def _spans_for_row(b: int) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for t in range(max_tools):
            s = int(per_tool_boundaries[b, t, 0].item())
            e = int(per_tool_boundaries[b, t, 1].item())
            if s >= 0 and e > s:
                spans.append((s, min(e, seq_len)))
        if not spans:
            spans = [(0, seq_len)]
        return spans

    spans0 = _spans_for_row(0)
    for b in range(1, bsz):
        if _spans_for_row(b) != spans0:
            raise ValueError("per-tool attention requires identical tool spans across the batch")

    # Ensure the spans partition the full sequence contiguously; otherwise concatenation output
    # won't match q_len (and we'd be silently dropping positions).
    spans0 = [(s, e) for (s, e) in spans0 if 0 <= s < e]
    spans0.sort(key=lambda x: x[0])
    if not spans0:
        spans0 = [(0, seq_len)]
    if spans0[0][0] != 0 or spans0[-1][1] != seq_len:
        raise ValueError("per-tool spans must cover [0, seq_len) contiguously for concat")
    for (s0, e0), (s1, e1) in zip(spans0, spans0[1:]):
        if e0 != s1:
            raise ValueError("per-tool spans must be contiguous for concat")
        if e1 <= s1:
            raise ValueError("invalid per-tool span encountered")
    return spans0


def _per_tool_attention_concat_sdpa(
    module: "Qwen3Attention",
    query_states: torch.Tensor,
    key_states_kv: torch.Tensor,
    value_states_kv: torch.Tensor,
    per_tool_boundaries: torch.Tensor,
    *,
    dropout_p: float,
    scale: float | None,
) -> torch.Tensor:
    """
    Compute per-tool self-attention by running SDPA independently per tool segment
    and concatenating outputs along the sequence dimension.

    Shapes:
      query_states:    [B, n_heads,   T, D]
      key_states_kv:   [B, n_kv_heads,T, D]
      value_states_kv: [B, n_kv_heads,T, D]
      per_tool_boundaries: [B, max_tools, 2] (token spans in the *expanded* sequence)

    Returns:
      attn_output: [B, T, n_heads, D]
    """
    if per_tool_boundaries is None or not isinstance(per_tool_boundaries, torch.Tensor):
        raise TypeError("per_tool_boundaries must be a torch.Tensor")
    if query_states.dim() != 4 or key_states_kv.dim() != 4 or value_states_kv.dim() != 4:
        raise ValueError("q/k/v must be 4D tensors [B, H, T, D]")

    bsz, n_heads, q_len, hd = query_states.shape
    if q_len != key_states_kv.shape[-2] or q_len != value_states_kv.shape[-2]:
        raise ValueError(
            f"per-tool SDPA expects self-attention shapes with matching seq_len; "
            f"got q_len={q_len} k_len={key_states_kv.shape[-2]} v_len={value_states_kv.shape[-2]}"
        )

    # Repeat KV heads to match Q heads (same as HF eager path semantics).
    if key_states_kv.shape[1] != n_heads:
        key_states = key_states_kv.repeat_interleave(module.num_key_value_groups, dim=1)
        value_states = value_states_kv.repeat_interleave(module.num_key_value_groups, dim=1)
    else:
        key_states = key_states_kv
        value_states = value_states_kv

    spans0 = _extract_shared_tool_spans_or_raise(per_tool_boundaries, seq_len=q_len)

    outputs: list[torch.Tensor] = []
    for s, e in spans0:
        if s < 0 or e <= s or s >= q_len:
            continue
        e = min(e, q_len)
        q = query_states[:, :, s:e, :]
        k = key_states[:, :, s:e, :]
        v = value_states[:, :, s:e, :]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True,
            scale=scale,
        )
        outputs.append(out)

    if not outputs:
        # Degenerate: everything got filtered out; return empty-like output.
        out0 = query_states.new_zeros((bsz, n_heads, 0, hd))
        return out0.transpose(1, 2).contiguous()

    attn_output = torch.cat(outputs, dim=2)
    return attn_output.transpose(1, 2).contiguous()


def _per_tool_attention_concat_manual_weights(
    module: "Qwen3Attention",
    query_states: torch.Tensor,
    key_states_kv: torch.Tensor,
    value_states_kv: torch.Tensor,
    per_tool_boundaries: torch.Tensor,
    *,
    dropout_p: float,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Manual per-tool attention that also materializes global attn weights.

    Returns:
      attn_output:  [B, T, n_heads, D]
      attn_weights: [B, n_heads, T, T]  (block-diagonal; zeros outside tool blocks)
    """
    if per_tool_boundaries is None or not isinstance(per_tool_boundaries, torch.Tensor):
        raise TypeError("per_tool_boundaries must be a torch.Tensor")
    if query_states.dim() != 4 or key_states_kv.dim() != 4 or value_states_kv.dim() != 4:
        raise ValueError("q/k/v must be 4D tensors [B, H, T, D]")

    bsz, n_heads, q_len, hd = query_states.shape
    if q_len != key_states_kv.shape[-2] or q_len != value_states_kv.shape[-2]:
        raise ValueError("manual per-tool attention expects self-attention (matching seq_len)")

    if key_states_kv.shape[1] != n_heads:
        key_states = key_states_kv.repeat_interleave(module.num_key_value_groups, dim=1)
        value_states = value_states_kv.repeat_interleave(module.num_key_value_groups, dim=1)
    else:
        key_states = key_states_kv
        value_states = value_states_kv

    spans0 = _extract_shared_tool_spans_or_raise(per_tool_boundaries, seq_len=q_len)

    # Block-diagonal attention weights; keep dtype consistent with typical HF behavior (float32).
    attn_weights_global = torch.zeros(
        (bsz, n_heads, q_len, q_len), device=query_states.device, dtype=torch.float32
    )

    outputs: list[torch.Tensor] = []
    for s, e in spans0:
        q = query_states[:, :, s:e, :]  # [B, H, L, D]
        k = key_states[:, :, s:e, :]    # [B, H, L, D]
        v = value_states[:, :, s:e, :]  # [B, H, L, D]
        # scores: [B, H, L, L]
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1))
        if scale is not None:
            scores = scores * float(scale)
        else:
            scores = scores * (hd ** -0.5)

        # Causal mask within each tool block.
        L = e - s
        causal = torch.triu(
            torch.ones((L, L), device=scores.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        w = torch.softmax(scores, dim=-1)
        if dropout_p and dropout_p > 0:
            w = F.dropout(w, p=float(dropout_p), training=True)

        # Store into global weights and compute output.
        attn_weights_global[:, :, s:e, s:e] = w
        out = torch.matmul(w.to(v.dtype), v)  # [B, H, L, D]
        outputs.append(out)

    attn_output = torch.cat(outputs, dim=2)  # [B, H, T, D]
    return attn_output.transpose(1, 2).contiguous(), attn_weights_global


class Qwen3Attention(nn.Module):
    """Qwen3Attention with proper 4D attention mask support for gisting.
    
    The key: tokens after gist tokens can ONLY attend to gist tokens,
    enforced by the 4D attention mask.
    """
    
    def __init__(self, config: Qwen3Config, layer_idx: int):
        # Don't call super().__init__ to avoid initializing twice
        # Instead, manually initialize like LLaMA does
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.reset_compact_attention_stats()
        
        # Initialize projections
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=getattr(config, "attention_bias", False),
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=getattr(config, "attention_bias", False),
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=getattr(config, "attention_bias", False),
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=getattr(config, "attention_bias", False),
        )
        # Qwen3 applies RMSNorm on per-head q/k vectors.
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        
        # Use custom rotary embedding with gist support
        self.rotary_emb = Qwen3RotaryEmbedding(config)

    def reset_compact_attention_stats(self) -> None:
        self._compact_attention_stats = {
            "prefill_dense_qk_elements": 0,
            "prefill_compact_qk_elements": 0,
            "prefill_sdpa_calls": 0,
            "prefill_split_attn_s": 0.0,
            "prefill_sdpa_kernel_s": 0.0,
            "decode_dense_qk_elements": 0,
            "decode_compact_qk_elements": 0,
            "decode_sdpa_calls": 0,
            "decode_split_attn_s": 0.0,
            "decode_sdpa_kernel_s": 0.0,
        }

    def compact_attention_stats(self) -> dict[str, int]:
        return dict(self._compact_attention_stats)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass with 4D attention mask support.
        
        The attention_mask should be 4D: [batch, 1, seq_len, seq_len]
        where tokens after gist tokens can only attend to gist tokens.
        """
        bsz, q_len, _ = hidden_states.size()

        # Project to Q, K, V
        # Follow HF Qwen3: apply per-head RMSNorm on q/k.
        hidden_shape = (bsz, q_len, -1, self.head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # Rotary embeddings: must be applied ONLY to the *new* tokens' q/k.
        # Cached `past_key_values` are assumed already rotated.
        past_len = 0
        if position_embeddings is None:
            # Be robust to "initialized but empty" per-layer caches that can show up in
            # some `generate()` paths (e.g., (None, None) placeholders).
            if (
                past_key_values is not None
                and isinstance(past_key_values, (tuple, list))
                and len(past_key_values) > 0
                and isinstance(past_key_values[0], torch.Tensor)
                and past_key_values[0].dim() >= 3
            ):
                # Cache is kept in KV-head shape (B, num_kv_heads, T, head_dim).
                past_len = past_key_values[0].shape[-2]
            if cache_position is None:
                cache_position = torch.arange(
                    past_len, past_len + q_len, device=hidden_states.device, dtype=torch.long
                )
            # position_ids = cache_position.unsqueeze(0).expand(bsz, -1)
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        
        # visualize_rope(cos=cos)
        # visualize_position_ids(position_ids=position_ids)

        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids=None
        )

        # Handle past_key_values: concat after RoPE so cached keys are not re-rotated.
        if (
            past_key_values is not None
            and isinstance(past_key_values, (tuple, list))
            and len(past_key_values) >= 2
            and isinstance(past_key_values[0], torch.Tensor)
            and isinstance(past_key_values[1], torch.Tensor)
        ):
            key_states = torch.cat([past_key_values[0], key_states], dim=2)
            value_states = torch.cat([past_key_values[1], value_states], dim=2)

        # IMPORTANT: cache should store *unrepeated* KV heads (like HF).
        # Only repeat for the attention computation.
        key_states_kv = key_states
        value_states_kv = value_states
        kv_seq_len = key_states_kv.shape[-2]
        
        # Resolve mask by layer/head: compression_layers and compression_heads config
        causal_mask = kwargs.pop("causal_mask", None)
        assignment_collector = kwargs.pop("compression_assignment_collector", None)
        attention_mask_collector = kwargs.pop("attention_mask_collector", None)
        attention_mask_visual_layer_idx = kwargs.pop("attention_mask_visual_layer_idx", None)
        attention_score_collector = kwargs.pop("attention_score_collector", None)
        compression_layers_override = kwargs.pop("compression_layers_override", None)
        compression_heads_override = kwargs.pop("compression_heads_override", None)
        layerwise_name_arg_keep_layers = kwargs.pop("layerwise_name_arg_keep_layers", None)
        layerwise_retained_token_keep_layers = kwargs.pop(
            "layerwise_retained_token_keep_layers", None
        )
        layerwise_head_keep_heads = kwargs.pop("layerwise_head_keep_heads", None)
        layerwise_uncompressed_layers = kwargs.pop("layerwise_uncompressed_layers", None)
        attention_mask_without_layerwise_keep = kwargs.pop("attention_mask_without_layerwise_keep", None)
        attention_mask_uncompressed = kwargs.pop("attention_mask_uncompressed", None)
        compression_lh_collector = kwargs.pop("compression_lh_collector", None)
        compression_probe_collect_heads_layer = kwargs.pop(
            "compression_probe_collect_heads_layer", None
        )
        compression_probe_heads_storage = kwargs.pop("compression_probe_heads_storage", None)
        active_resource_past_key_value = kwargs.pop(
            "active_resource_past_key_value", None
        )
        # Collectors are only injected from Qwen3Model.forward when
        # capsule_compression_dynamic_visualize_attn_scores is on (non-static dynamic mode).
        record_compression_dynamic_attn_viz = assignment_collector is not None
        compression_layers = (
            compression_layers_override
            if compression_layers_override is not None
            else getattr(self.config, "capsule_compression_layers", "all")
        )
        compression_heads = (
            compression_heads_override
            if compression_heads_override is not None
            else getattr(self.config, "capsule_compression_heads", "all")
        )
        use_compression_layer = (
            compression_layers == "all"
            or (isinstance(compression_layers, list) and self.layer_idx in compression_layers)
        )
        keep_uncompressed = (
            layerwise_uncompressed_layers == "all"
            or (
                isinstance(layerwise_uncompressed_layers, list)
                and self.layer_idx in layerwise_uncompressed_layers
            )
        )
        if use_compression_layer and keep_uncompressed and attention_mask_uncompressed is not None:
            if (
                layerwise_head_keep_heads is not None
                and layerwise_head_keep_heads != "all"
                and isinstance(layerwise_head_keep_heads, list)
                and attention_mask is not None
            ):
                num_heads = self.config.num_attention_heads
                keep_heads_set = set(layerwise_head_keep_heads)
                bad_heads = sorted(h for h in keep_heads_set if h < 0 or h >= num_heads)
                if bad_heads:
                    raise ValueError(
                        f"layerwise_head_keep_heads contains out-of-range head ids "
                        f"{bad_heads}; expected 0..{num_heads - 1}"
                    )
                mask_keep = attention_mask_uncompressed.expand(
                    bsz, num_heads, q_len, -1
                ).clone()
                mask_strict = attention_mask.expand(
                    bsz, num_heads, q_len, -1
                ).clone()
                for h in range(num_heads):
                    if h not in keep_heads_set:
                        mask_keep[:, h, :, :] = mask_strict[:, h, :, :]
                attention_mask = mask_keep
            else:
                attention_mask = attention_mask_uncompressed
        if (
            use_compression_layer
            and not keep_uncompressed
            and
            (
                attention_mask_without_layerwise_keep is not None
                and (
                    layerwise_retained_token_keep_layers is not None
                    or layerwise_name_arg_keep_layers is not None
                )
            )
        ):
            keep_layers = (
                layerwise_retained_token_keep_layers
                if layerwise_retained_token_keep_layers is not None
                else layerwise_name_arg_keep_layers
            )
            keep_layerwise_tokens = keep_layers == "all" or (
                isinstance(keep_layers, list)
                and self.layer_idx in keep_layers
            )
            if not keep_layerwise_tokens:
                attention_mask = attention_mask_without_layerwise_keep
            elif (
                layerwise_head_keep_heads is not None
                and layerwise_head_keep_heads != "all"
                and isinstance(layerwise_head_keep_heads, list)
                and attention_mask is not None
            ):
                num_heads = self.config.num_attention_heads
                keep_heads_set = set(layerwise_head_keep_heads)
                bad_heads = sorted(h for h in keep_heads_set if h < 0 or h >= num_heads)
                if bad_heads:
                    raise ValueError(
                        f"layerwise_head_keep_heads contains out-of-range head ids "
                        f"{bad_heads}; expected 0..{num_heads - 1}"
                    )
                mask_keep = attention_mask.expand(bsz, num_heads, q_len, -1).clone()
                mask_strict = attention_mask_without_layerwise_keep.expand(
                    bsz, num_heads, q_len, -1
                ).clone()
                for h in range(num_heads):
                    if h not in keep_heads_set:
                        mask_keep[:, h, :, :] = mask_strict[:, h, :, :]
                attention_mask = mask_keep
        # no compression for this layer: use causal mask for all heads
        if not use_compression_layer and causal_mask is not None:
            attention_mask = causal_mask
        # compression for selected layers and heads
        elif (
            use_compression_layer
            and compression_heads != "all"
            and isinstance(compression_heads, list)
            and causal_mask is not None
            and attention_mask is not None
        ):
            num_heads = self.config.num_attention_heads
            comp_heads_set = set(compression_heads)
            mask_comp = attention_mask.expand(bsz, num_heads, q_len, -1).clone()
            mask_caus = causal_mask.expand(bsz, num_heads, q_len, -1).clone()
            for h in range(num_heads):
                if h not in comp_heads_set:
                    mask_comp[:, h, :, :] = mask_caus[:, h, :, :]
            attention_mask = mask_comp

        # Record per-layer/head assignment for compression_dynamic visualize_attn_scores
        if record_compression_dynamic_attn_viz:
            num_heads = self.config.num_attention_heads
            comp_heads_set = (
                set(compression_heads)
                if isinstance(compression_heads, list)
                else (
                    set(range(num_heads))
                    if compression_heads == "all"
                    else set()
                )
            )
            keep_heads_set = (
                set(range(num_heads))
                if layerwise_head_keep_heads == "all"
                else (
                    set(int(h) for h in layerwise_head_keep_heads)
                    if isinstance(layerwise_head_keep_heads, list)
                    else set(range(num_heads))
                )
            )
            for h in range(num_heads):
                keep_layers_for_viz = (
                    layerwise_uncompressed_layers
                    if layerwise_uncompressed_layers is not None
                    else (
                        layerwise_retained_token_keep_layers
                        if layerwise_retained_token_keep_layers is not None
                        else layerwise_name_arg_keep_layers
                    )
                )
                keep_layerwise_tokens_for_viz = keep_layers_for_viz == "all" or (
                    isinstance(keep_layers_for_viz, list)
                    and self.layer_idx in keep_layers_for_viz
                )
                if keep_layers_for_viz is not None and use_compression_layer:
                    if keep_layerwise_tokens_for_viz and h in keep_heads_set:
                        assignment_collector[self.layer_idx, h] = 0.0
                    elif compression_heads == "all" or h in comp_heads_set:
                        assignment_collector[self.layer_idx, h] = 1.0
                    else:
                        assignment_collector[self.layer_idx, h] = 0.0
                elif use_compression_layer and (compression_heads == "all" or h in comp_heads_set):
                    assignment_collector[self.layer_idx, h] = 1.0
                else:
                    assignment_collector[self.layer_idx, h] = 0.0

        # Per-head mask for one representative compressed layer
        if record_compression_dynamic_attn_viz and attention_mask_collector is not None:
            if attention_mask is not None:
                viz_layer = (
                    int(attention_mask_visual_layer_idx)
                    if attention_mask_visual_layer_idx is not None
                    else 0
                )
                if self.layer_idx == viz_layer:
                    mask_for_viz = attention_mask
                    if mask_for_viz.dim() == 4 and mask_for_viz.shape[1] == 1:
                        mask_for_viz = mask_for_viz.expand(
                            bsz, self.config.num_attention_heads, q_len, -1
                        )
                    attention_mask_collector[0] = (
                        mask_for_viz[0].detach().cpu().float().numpy()
                    )

        # Apply 4D attention mask
        if attention_mask is not None:
            if attention_mask.dim() == 4:
                sample_mask = attention_mask[0, 0, 0, :]
                visible_indices = (sample_mask > -1000).nonzero(as_tuple=True)[0]
                logger.debug(
                    f"[MASK_CHECK] Q_len={query_states.shape[2]} KV_len={key_states.shape[2]} "
                    f"Visible_KV_indices_count={len(visible_indices)} "
                    f"First_10_visible={visible_indices[:10].tolist()}"
                )
                if attention_mask.shape[-1] != kv_seq_len:
                    # Slice or pad to match
                    if attention_mask.shape[-1] < kv_seq_len:
                        # Pad with -inf
                        pad_size = kv_seq_len - attention_mask.shape[-1]
                        min_val = torch.finfo(attention_mask.dtype).min
                        padding = torch.full(
                            (bsz, 1, q_len, pad_size), min_val,
                            dtype=attention_mask.dtype, device=attention_mask.device
                        )
                        attention_mask = torch.cat([attention_mask, padding], dim=-1)
                    else:
                        attention_mask = attention_mask[..., :kv_seq_len]
                
        # need_attn_weights = False
        need_attn_weights = (
            attention_score_collector is not None
            or compression_lh_collector is not None
        )
        if need_attn_weights:
            # or self.config._attn_implementation == "eager"
            if query_states.device.type == "cuda":
                query_states = query_states.contiguous()
                key_states = key_states_kv.contiguous()
                value_states = value_states_kv.contiguous()
            else:
                key_states = key_states_kv
                value_states = value_states_kv

            attn_output, attn_weights = eager_attention_forward(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
            )
        else:
            key_states = key_states_kv
            value_states = value_states_kv
            use_compact_masked_attention = bool(
                getattr(self.config, "capsule_compact_masked_attention", False)
            )
            if active_resource_past_key_value is not None and not self.training:
                resource_k = active_resource_past_key_value.get("key")
                resource_v = active_resource_past_key_value.get("value")
                resource_groups = active_resource_past_key_value.get("kv_group_ids")
                full_resource_length = int(
                    active_resource_past_key_value.get("full_resource_length", 0)
                )
                if attention_mask is None:
                    attention_mask = torch.zeros(
                        (bsz, 1, q_len, kv_seq_len),
                        dtype=query_states.dtype,
                        device=query_states.device,
                    )
                attn_output, compact_stats = split_resource_sdpa(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    resource_k,
                    resource_v,
                    resource_groups,
                    num_key_value_groups=self.num_key_value_groups,
                    full_resource_length=full_resource_length,
                    dropout_p=0.0,
                    scale=self.scaling,
                )
                attn_weights = None
                phase = "prefill" if q_len > 1 else "decode"
                self._compact_attention_stats[
                    f"{phase}_dense_qk_elements"
                ] += compact_stats.dense_qk_elements
                self._compact_attention_stats[
                    f"{phase}_compact_qk_elements"
                ] += compact_stats.compact_qk_elements
                self._compact_attention_stats[
                    f"{phase}_sdpa_calls"
                ] += compact_stats.sdpa_calls
                self._compact_attention_stats[
                    f"{phase}_split_attn_s"
                ] += compact_stats.wall_time_s
                self._compact_attention_stats[
                    f"{phase}_sdpa_kernel_s"
                ] += compact_stats.sdpa_kernel_time_s
            elif (
                use_compact_masked_attention
                and not self.training
                and attention_mask is not None
                and self.sliding_window is None
            ):
                attn_output, compact_stats = compact_masked_sdpa(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    num_key_value_groups=self.num_key_value_groups,
                    dropout_p=0.0,
                    scale=self.scaling,
                )
                attn_weights = None
                phase = "prefill" if q_len > 1 else "decode"
                self._compact_attention_stats[
                    f"{phase}_dense_qk_elements"
                ] += compact_stats.dense_qk_elements
                self._compact_attention_stats[
                    f"{phase}_compact_qk_elements"
                ] += compact_stats.compact_qk_elements
                self._compact_attention_stats[
                    f"{phase}_sdpa_calls"
                ] += compact_stats.sdpa_calls
                self._compact_attention_stats[
                    f"{phase}_split_attn_s"
                ] += compact_stats.wall_time_s
                self._compact_attention_stats[
                    f"{phase}_sdpa_kernel_s"
                ] += compact_stats.sdpa_kernel_time_s
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS["sdpa"]
                if query_states.device.type == "cuda" and attention_mask is not None:
                    query_states = query_states.contiguous()
                    key_states = key_states.contiguous()
                    value_states = value_states.contiguous()
                attn_output, attn_weights = attention_interface(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    sliding_window=self.sliding_window,  # diff with Llama
                    **kwargs,
                )


        if attention_score_collector is not None:
            # Reduce immediately (do not store full attn matrices).
            attention_score_collector.accumulate(attn_weights)

        if compression_lh_collector is not None:
            compression_lh_collector.accumulate(self.layer_idx, attn_weights)

        if (
            compression_probe_collect_heads_layer is not None
            and int(compression_probe_collect_heads_layer) == int(self.layer_idx)
            and compression_probe_heads_storage is not None
        ):
            nh = self.config.num_attention_heads
            hd = self.head_dim
            per_head_mean = attn_output.reshape(bsz, q_len, nh, hd).float().mean(dim=(0, 1))
            compression_probe_heads_storage.clear()
            compression_probe_heads_storage.append(per_head_mean.detach())

        input_shape = hidden_states.shape[:-1]
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        past_key_value = (key_states_kv, value_states_kv) if use_cache else None
        
        return attn_output, past_key_value


class Qwen3DecoderLayer(GradientCheckpointingLayer):
    
    def __init__(self, config: Qwen3Config, layer_idx: int):
        # Don't call super().__init__ to avoid double initialization
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass with gist support."""
        residual = hidden_states
        
        # Self-attention
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            cache_position=cache_position,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        
        # MLP
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        outputs = (hidden_states,)
        if use_cache:
            outputs += (present_key_value,)
        
        return outputs


class Qwen3Model(Qwen3PreTrainedModel):
    """
    Qwen3Model with Gist support - reimplements layers to use GistQwen3Attention.
    
    Similar to GistLlamaModel, this reimplements the model from scratch
    to use custom attention layers that properly handle 4D gist masks.
    """
    
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # compression
        self._last_capsule_indices = None
        self._last_per_tool_boundaries = None  # expanded coords for mask when per-tool capsule
        self._cached_position_ids = None  # prefill position ids; reused at decode when not using packing path
        self.mask_generator = AttentionMask(config)
        # Lazy-loaded external scorer model for attention_topk (if configured).
        self._attention_topk_score_model: "Qwen3Model | None" = None
        self._attention_topk_score_model_key: tuple[str, str] | None = None
        # (dataset_index, k, model_stamp, sm_tag, seq_len) -> LongTensor[seq_len] CPU — one scorer pass per sample.
        self.__dict__["_attention_topk_memo"] = {}
        # capsule embed tokens
        self.vocab_mode = getattr(self.config, "capsule_token_vocab_mode", VocabMode.NONE.value)
        if self.vocab_mode == "virtual":
            self.capsule_embed_tokens = nn.Embedding(1, config.hidden_size, padding_idx=None)
            self.capsule_embed_tokens._is_hf_initialized = True
            self.capsule_embed_tokens.requires_grad_(True)
            self.capsule_num = 1
            # RANDOM TOKEN
            # self.capsule_token_ids = [151945]
            self.capsule_token_ids = [self.config.vocab_size]
        elif self.vocab_mode == VocabMode.REUSE.value:
            # Reuse mode: do nothing to embeddings.
            # Capsule positions are existing tokens selected by the mask logic; they use `embed_tokens`.
            self.capsule_embed_tokens = None
            self.capsule_token_ids = []
            self.capsule_num = 0
        elif self.vocab_mode == VocabMode.NEW.value:
            self.capsule_embed_tokens = None
            self.capsule_num = getattr(self.config, "capsule_token_capsule_num", 1)
            self.capsule_token_ids = list(range(self.config.vocab_size - self.capsule_num, self.config.vocab_size))
        else:
            # base mask
            self.capsule_embed_tokens = None
            self.capsule_num = 0
            self.capsule_token_ids = []
        # insertion rules
        self.capsule_insert_rule = getattr(self.config, "capsule_insert_rule", InsertRule.INTERLEAVE.value)
        self.capsule_insert_count = getattr(self.config, "capsule_insert_count", 0)
        self.capsule_initialized = (
            False
            if self.vocab_mode in (VocabMode.VIRTUAL.value, VocabMode.NEW.value)
            else True
        )

        # Initialize weights and apply final processing
        self.post_init()
    
    def _init_embed_helper(self, init_from: str = "mean"):
        if init_from == "mean":
            capsule_init = self.embed_tokens.weight.mean(dim=0)
        elif init_from == "bos":
            capsule_init = self.embed_tokens.weight[self.config.bos_token_id]
        elif init_from == "eos":
            eos_id = (
                self.config.eos_token_id[0]
                if isinstance(self.config.eos_token_id, list)
                else self.config.eos_token_id
            )
            capsule_init = self.embed_tokens.weight[eos_id]
        else:
            raise ValueError("init_from must be one of {'bos', 'eos', 'mean'}")
        
        # Verify the initialization result is valid
        if torch.isnan(capsule_init).any():
            logger.error(f"capsule_init contains NaN after {init_from} initialization!")
            raise RuntimeError(f"Capsule initialization failed - capsule_init contains NaN")
        
        return capsule_init
    
    def _init_capsule_embed(self, init_from: str = "mean"):
        tokenizer_vocab_size = getattr(self.config, "_tokenizer_vocab_size", None)

        # -------- vocab_mode == "new" --------
        if self.vocab_mode == VocabMode.NEW.value:
            old_size = self.config.vocab_size
            # Use tokenizer vocab_size if available, otherwise calculate from capsule_num
            if tokenizer_vocab_size is not None and tokenizer_vocab_size > old_size:
                new_size = tokenizer_vocab_size
                # Update capsule_token_ids to use tokenizer vocab_size (where the new tokens actually are)
                # New tokens are assigned IDs starting from the tokenizer's original vocab_size
                org_tokenizer_vocab_size = tokenizer_vocab_size - self.capsule_num
                self.capsule_token_ids = list(range(org_tokenizer_vocab_size, tokenizer_vocab_size))
                logger.info(f"Updated capsule_token_ids to {self.capsule_token_ids} based on tokenizer vocab_size {tokenizer_vocab_size}")
            else:
                new_size = self.vocab_size + self.capsule_num
                # Keep the original capsule_token_ids calculation
                self.capsule_token_ids = list(range(old_size, new_size))
            
            logger.info(f"Resizing embeddings from {old_size} to {new_size}")
            self.resize_token_embeddings(new_size)
            # Explicitly update config vocab_size after resizing
            self.config.vocab_size = new_size

            with torch.no_grad():
                if init_from == "mean":
                    init_embed = self.embed_tokens.weight[:old_size].mean(dim=0)
                else:
                    if init_from == "eos":
                        if isinstance(self.config.eos_token_id, list):
                            source_id = self.config.eos_token_id[0]
                        else:
                            source_id = self.config.eos_token_id
                    else:
                        source_id = self.config.bos_token_id
                    init_embed = self.embed_tokens.weight[source_id]

                for idx in range(old_size, new_size):
                    self.embed_tokens.weight[idx] = init_embed
                
                logger.info(f"Initialized {new_size - old_size} new input embeddings using '{init_from}' method")

        # -------- vocab_mode == "virtual" --------
        elif self.vocab_mode == VocabMode.VIRTUAL.value:
            with torch.no_grad():
                if self.capsule_embed_tokens is None:
                    raise ValueError("capsule_embed_tokens is not initialized")
                
                capsule_init = self._init_embed_helper(init_from)
                self.capsule_embed_tokens.weight.copy_(capsule_init)               
                if torch.isnan(self.capsule_embed_tokens.weight).any():
                    logger.error(f"NaN detected in capsule_embed_tokens.weight after initialization!")
                    raise RuntimeError("Capsule embedding initialization failed - NaN detected")
                logger.info(f"Capsule embedding initialized successfully")
            self.capsule_embed_tokens.weight.requires_grad_(True)
        # -------- vocab_mode == "reuse" / "none" --------
        elif self.vocab_mode in (VocabMode.REUSE.value, VocabMode.NONE.value):
            # Nothing to initialize: reuse uses `embed_tokens`; none disables capsule embedding init.
            return
        else:
            # TODO
            with torch.no_grad():
                if self.capsule_embed_tokens is None:
                    raise ValueError("capsule_embed_tokens is not initialized")
                
                capsule_init = self._init_embed_helper(init_from)
                self.capsule_embed_tokens.weight.copy_(capsule_init)               
                if torch.isnan(self.capsule_embed_tokens.weight).any():
                    logger.error(f"NaN detected in capsule_embed_tokens.weight after initialization!")
                    raise RuntimeError("Capsule embedding initialization failed - NaN detected")
                logger.info(f"Capsule embedding initialized successfully")
            self.capsule_embed_tokens.weight.requires_grad_(True)
    
    def _init_embed(self):
        """Lazy initialization of capsule embeddings - called from forward() if not already initialized."""
        if self.capsule_initialized:
            return
        
        if self.embed_tokens.weight.is_meta:
            logger.warning("embed_tokens is meta, skipping init for now (will trigger via hook)")
            return
        
        params = [self.embed_tokens.weight]
        if self.capsule_embed_tokens is not None:
            params.append(self.capsule_embed_tokens.weight)
        # Note: lm_head is in Qwen3ForCausalLM, not Qwen3Model, so we don't include it here
        init_from = getattr(self.config, 'capsule_token_init_from', 'mean')
        
        try:
            if is_deepspeed_zero3_enabled():
                with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                    self._init_capsule_embed(init_from)
            else:
                self._init_capsule_embed(init_from)
            self.capsule_initialized = True
            logger.info("Capsule embeddings initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize capsule embeddings: {e}")
            raise
    
    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _resolve_capsule_mode(self) -> str:
        """
        Resolve capsule config into a single "mode" string consumed by the capsule expansion code.

        Returned values:
        - "new_token" or "none" when `capsule_capsule_token_source` is NEW/none
        - one of ExistingTokenPosition string values when using EXISTING_TOKEN (e.g. ``last_token``,
          ``every_n_tokens``, ``every_subspan_last_n_tokens``, ...).
        """
        capsule_token_source = getattr(
            self.config,
            "capsule_capsule_token_source",
            CapsuleTokenSource.NEW_TOKEN.value,
        )
        if capsule_token_source != CapsuleTokenSource.EXISTING_TOKEN.value:
            # "new_token" or "none"
            return capsule_token_source

        existing_pos = getattr(
            self.config,
            "capsule_existing_token_position",
            ExistingTokenPosition.LAST.value,
        )

        valid = {e.value for e in ExistingTokenPosition}
        if existing_pos not in valid:
            logger.warning(
                "Unknown capsule_existing_token_position=%r; falling back to %s",
                existing_pos,
                ExistingTokenPosition.LAST.value,
            )
            existing_pos = ExistingTokenPosition.LAST.value

        return existing_pos

    def _resolve_use_per_tool_expansion(self, per_tool_boundaries: Optional[torch.Tensor]) -> bool:
        """True when StrategyInterval is PERTOOL and per_tool_boundaries is valid [B, max_tools, 2]."""
        strategy = getattr(self.config, "capsule_interval_strategy", StrategyInterval.FIXED.value)
        if strategy != StrategyInterval.PERTOOL.value:
            return False
        logger.debug("line 457")
        return (
            per_tool_boundaries is not None
            and isinstance(per_tool_boundaries, torch.Tensor)
            and per_tool_boundaries.dim() == 3
            and per_tool_boundaries.shape[2] == 2
        )

    def _compute_inference_keep_mask(
        self,
        capsule_indices: Optional[torch.Tensor],
        tool_boundaries: Optional[torch.Tensor],
        per_tool_boundaries: Optional[torch.Tensor],
        per_tool_unmask_spans: Optional[torch.Tensor],
        expanded_seq_len: Optional[int] = None,
    ) -> Optional[torch.BoolTensor]:
        """Compute which KV positions to keep for efficient decode after prefill.

        After prefill with compression, decode tokens can only attend to:
        - Positions outside the tool compression region (prefix / suffix)
        - Capsule (summary) tokens inside the compression region
        - Unmask-span tokens inside the compression region

        Raw tool tokens that are masked from all future queries are pruned from the
        KV cache so that decode attention is proportional to the effective (compressed)
        sequence length rather than the full expanded length.

        Returns:
            A 1-D boolean mask of length ``expanded_seq_len`` (True = keep),
            or ``None`` when pruning is not applicable.
        """
        def _to_remove_from_capsule_pruning() -> Optional[torch.BoolTensor]:
            """Prune raw KV slots in the tools compression region.

            Keep the union of:
            - Capsule (summary) tokens when ``capsule_indices`` is present
            - Explicit unmask spans when ``per_tool_unmask_spans`` is present

            Either signal can be absent; pruning applies as long as the tools compression
            region is known via ``tool_boundaries``.
            """
            if (
                tool_boundaries is None
                or not isinstance(tool_boundaries, torch.Tensor)
                or tool_boundaries.dim() != 2
            ):
                return None

            # KV pruning indexes KV cache length. Prefer expanded_seq_len when provided.
            if isinstance(expanded_seq_len, int) and expanded_seq_len > 0:
                seq_len = int(expanded_seq_len)
            elif isinstance(capsule_indices, torch.Tensor) and capsule_indices.numel() > 0:
                seq_len = int(capsule_indices.shape[1])
            elif isinstance(per_tool_unmask_spans, torch.Tensor) and per_tool_unmask_spans.numel() > 0:
                seq_len = int(per_tool_unmask_spans.max().item()) + 1
            else:
                return None

            device = (
                capsule_indices.device
                if isinstance(capsule_indices, torch.Tensor)
                else (
                    per_tool_unmask_spans.device
                    if isinstance(per_tool_unmask_spans, torch.Tensor)
                    else tool_boundaries.device
                )
            )

            # If capsule_indices exists but doesn't align to KV length, skip pruning (avoid mis-prune).
            if (
                isinstance(capsule_indices, torch.Tensor)
                and capsule_indices.numel() > 0
                and int(capsule_indices.shape[1]) != seq_len
            ):
                logger.warning(
                    "[CAPSULE] skipping capsule KV pruning due to length mismatch: "
                    "capsule_indices_len=%d expanded_seq_len=%s",
                    int(capsule_indices.shape[1]),
                    expanded_seq_len,
                )
                return None

            comp_start = int(tool_boundaries[0, 0].item())
            comp_end = int(tool_boundaries[0, 1].item())
            if comp_start < 0 or comp_end <= comp_start:
                return None

            k_idx = torch.arange(seq_len, device=device)
            in_comp = (k_idx >= comp_start) & (k_idx < comp_end)

            keep_capsule = torch.zeros(seq_len, dtype=torch.bool, device=device)
            if isinstance(capsule_indices, torch.Tensor) and capsule_indices.numel() > 0:
                keep_capsule = capsule_indices[0].to(device=device).bool()

            keep_unmask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            if (
                per_tool_unmask_spans is not None
                and isinstance(per_tool_unmask_spans, torch.Tensor)
                and per_tool_unmask_spans.dim() == 4
            ):
                max_tools = per_tool_unmask_spans.shape[1]
                n_spans = per_tool_unmask_spans.shape[2]
                for t in range(max_tools):
                    for s in range(n_spans):
                        u_start = int(per_tool_unmask_spans[0, t, s, 0].item())
                        u_end = int(per_tool_unmask_spans[0, t, s, 1].item())
                        if u_start >= 0 and u_end > u_start:
                            keep_unmask = keep_unmask | (
                                (k_idx >= u_start) & (k_idx < u_end)
                            )

            # Per-tool sinks: preserve first N keys of each tool span so they survive
            keep_per_tool_sink = torch.zeros(seq_len, dtype=torch.bool, device=device)
            pts_size = int(getattr(self.config, "capsule_per_tool_sink_size", 0) or 0)
            if (
                pts_size > 0
                and per_tool_boundaries is not None
                and isinstance(per_tool_boundaries, torch.Tensor)
                and per_tool_boundaries.dim() == 3
                and per_tool_boundaries.shape[2] == 2
            ):
                ptb0 = per_tool_boundaries[0].to(device=device)
                for t in range(int(ptb0.shape[0])):
                    t_start = int(ptb0[t, 0].item())
                    t_end = int(ptb0[t, 1].item())
                    if t_start < 0 or t_end <= t_start:
                        continue
                    sink_end = min(t_start + pts_size, t_end)
                    if sink_end > t_start:
                        keep_per_tool_sink = keep_per_tool_sink | (
                            (k_idx >= t_start) & (k_idx < sink_end)
                        )

            keep_inside = keep_capsule | keep_unmask | keep_per_tool_sink
            to_remove = in_comp & ~keep_inside
            return to_remove

        to_remove_caps = _to_remove_from_capsule_pruning()
        to_remove_iso = None

        if to_remove_caps is None and to_remove_iso is None:
            return None

        # Combine independent pruning signals.
        if to_remove_caps is None:
            to_remove = to_remove_iso
        elif to_remove_iso is None:
            to_remove = to_remove_caps
        else:
            if to_remove_caps.shape != to_remove_iso.shape:
                # Should not happen; be conservative and keep the existing capsule pruning only.
                logger.error(
                    f"[CAPSULE] keep_mask shape mismatch: caps={tuple(to_remove_caps.shape)} "
                    f"iso={tuple(to_remove_iso.shape)}; ignoring tool-isolation pruning"
                )
                to_remove = to_remove_caps
            else:
                to_remove = to_remove_caps | to_remove_iso

        keep = ~to_remove
        if keep.all():
            logger.warning(f"[CAPSULE] no pruning applied")
            return None
        logger.info(f"[CAPSULE] pruning applied, keeping {keep.sum()} positions")
        return keep

    def _build_attention_mask_for_attention_topk_scoring(self, scoring_mask: str) -> AttentionMask:
        """
        Build an AttentionMask used only for the attention_topk *scoring* forward.

        - ``causal``: standard causal attention only (like ``capsule_unit: "causal"`` in config_00),
          no interval/compression mask. We also disable ``per_tool_self_attention`` so the early
          tool-isolation / compression branch in ``AttentionMask.__call__`` does not override causal.
        - ``pertool``: same mask semantics as training (interval + compression + boundaries), e.g. config_21.
        """
        scoring_mask = (scoring_mask or "pertool").lower()
        if scoring_mask not in ("causal", "pertool"):
            raise ValueError(
                f"capsule_attention_topk_scoring_mask must be 'causal' or 'pertool', got {scoring_mask!r}"
            )
        cfg = deepcopy(self.config)
        if scoring_mask == "causal":
            cfg.capsule_capsule_unit = "causal"
            cfg.capsule_position_per_tool_self_attention = False
        return AttentionMask(cfg)

    @staticmethod
    def _attention_topk_effective_seq_lens(
        attention_mask: "torch.Tensor | None",
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.LongTensor:
        """Per-row counts of non-padding positions; defaults to seq_len when mask is absent."""
        out = torch.full(
            (batch_size,), seq_len, dtype=torch.long, device=device
        )
        if attention_mask is None:
            return out
        am = attention_mask
        if am.dim() < 2:
            return out
        rows = min(batch_size, am.shape[0])
        for b in range(rows):
            row = am[b]
            if row.dtype == torch.bool:
                cnt = int(row.sum().item())
            else:
                cnt = int((row != 0).sum().item())
            out[b] = min(cnt, seq_len)
        return out

    @staticmethod
    def _normalize_attention_topk_per_tool_boundaries(
        per_tool_boundaries: "torch.Tensor | None",
        batch_size: int,
        seq_len: int,
        eff_lens: torch.LongTensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, bool, bool]:
        """
        Build [B, max_tools, 2] for top-k scoring/selection.

        Returns (normalized_tensor, had_real_boundaries, all_rows_have_tool_boundaries).
        ``had_real_boundaries`` is True if any row had a valid segment in the input.
        ``all_rows_have_tool_boundaries`` is True iff every row had at least one valid
        segment (so a batch-wide pertool mask is well-defined). Rows without any valid
        segment get a single fallback segment [0, eff_len) for top-k only.
        """
        had_real = False
        per_row_from_input = [False] * batch_size
        parsed: list[list[tuple[int, int]]] = [[] for _ in range(batch_size)]
        if (
            per_tool_boundaries is not None
            and isinstance(per_tool_boundaries, torch.Tensor)
            and per_tool_boundaries.dim() == 3
            and per_tool_boundaries.shape[0] == batch_size
            and per_tool_boundaries.shape[2] == 2
        ):
            max_in = per_tool_boundaries.shape[1]
            for b in range(batch_size):
                for t in range(max_in):
                    t_start = int(per_tool_boundaries[b, t, 0].item())
                    t_end = int(per_tool_boundaries[b, t, 1].item())
                    if t_start < 0 or t_end <= t_start:
                        continue
                    t_end = min(t_end, seq_len)
                    # After clipping to seq_len, require a non-empty range. Otherwise we
                    # would append (e.g.) (210, 100) for seq_len=100 — top-k skips it but
                    # blocks the [0, eff_len) fallback, yielding all-zero capsule_indices.
                    if t_start >= seq_len or t_end <= t_start:
                        continue
                    parsed[b].append((t_start, t_end))
                    had_real = True
                    per_row_from_input[b] = True

        for b in range(batch_size):
            el = int(eff_lens[b].item())
            el = max(0, min(el, seq_len))
            if not parsed[b] and el > 0:
                parsed[b].append((0, el))

        max_tools = max((len(parsed[b]) for b in range(batch_size)), default=0)
        if max_tools == 0:
            max_tools = 1
            parsed = [[(0, 0)] for _ in range(batch_size)]

        padded = torch.full(
            (batch_size, max_tools, 2), -1, dtype=torch.long, device=device
        )
        for b in range(batch_size):
            for t, (ts, te) in enumerate(parsed[b]):
                padded[b, t, 0] = ts
                padded[b, t, 1] = te
        all_rows_have_tools = all(per_row_from_input)
        return padded, had_real, all_rows_have_tools

    @staticmethod
    def _maybe_shift_tool_bounds_to_segment_local(
        tool_boundaries: "torch.Tensor | None",
        per_tool_boundaries: "torch.Tensor | None",
        *,
        past_kv_len: int,
        segment_len: int,
    ) -> tuple["torch.Tensor | None", "torch.Tensor | None"]:
        """
        When decoding with ``past_kv_len > 0``, callers may pass tool boundaries in global
        key indices (past + current). Attention-topk and expansion expect segment-local
        indices matching ``input_ids.shape[1]``.

        If every non-negative coordinate is already within the **segment-local** half-open
        range ``[0, segment_len)`` for starts and ``(0, segment_len]`` for ends (i.e. exclusive
        end may equal ``segment_len``), assume boundaries are already local and do **not**
        subtract ``past_kv_len`` (avoids double-shifting, e.g. ``[[0, L]]`` on a tools-only
        segment of length ``L`` with cached system KV).
        """
        if past_kv_len <= 0 or segment_len <= 0:
            return tool_boundaries, per_tool_boundaries

        def _max_nonneg(t: "torch.Tensor | None") -> int | None:
            if t is None or not isinstance(t, torch.Tensor) or t.numel() == 0:
                return None
            pos = t[t >= 0]
            if pos.numel() == 0:
                return None
            return int(pos.max().item())

        mx_ptb = _max_nonneg(per_tool_boundaries)
        mx_tb = _max_nonneg(tool_boundaries)
        candidates = [v for v in (mx_ptb, mx_tb) if v is not None]
        if not candidates or max(candidates) <= int(segment_len):
            return tool_boundaries, per_tool_boundaries

        tb_out = tool_boundaries
        ptb_out = per_tool_boundaries
        pk = int(past_kv_len)
        if isinstance(tb_out, torch.Tensor):
            tb_out = tb_out.clone()
            m = tb_out >= 0
            tb_out = torch.where(m, tb_out - pk, tb_out)
        if isinstance(ptb_out, torch.Tensor):
            ptb_out = ptb_out.clone()
            m = ptb_out >= 0
            ptb_out = torch.where(m, ptb_out - pk, ptb_out)
        return tb_out, ptb_out

    @staticmethod
    def _flatten_capsule_config_dict(config_dict: dict, parent_key: str = "capsule", sep: str = "_") -> dict:
        out: dict = {}
        for key, value in config_dict.items():
            new_key = f"{parent_key}{sep}{key}" if parent_key else key
            if isinstance(value, dict):
                out.update(Qwen3Model._flatten_capsule_config_dict(value, parent_key=new_key, sep=sep))
            else:
                out[new_key] = value
        return out

    # ── Scorer model resolution ─────────────────────────────────────────────────
    # Shared infrastructure: both attention_topk and compression_dynamic need a
    # frozen scorer (backbone copy or external checkpoint).  `_resolve_scorer` is
    # the single implementation; callers provide the config keys and a namespace
    # used for caching so the two subsystems never collide.

    def _resolve_scorer(
        self,
        *,
        source: str,
        checkpoint_path: str,
        config_path: str,
        namespace: str,
    ) -> tuple["Qwen3Model", str]:
        """
        Return ``(scorer_model, model_stamp)`` for the given *namespace*.

        Parameters
        ----------
        source : ``"backbone"`` or ``"checkpoint"``
        checkpoint_path : directory for ``"checkpoint"`` mode (ignored otherwise)
        config_path : optional capsule-config JSON overlay for the scorer
        namespace : cache key prefix (e.g. ``"attn_topk"`` or ``"comp_dyn"``)

        The result is cached in ``self.__dict__`` (invisible to the optimizer /
        DDP / state-dict) under ``_scorer_{namespace}``, ``_scorer_{namespace}_key``,
        ``_scorer_{namespace}_stamp``.
        """
        source = (source or "backbone").lower()
        if source not in ("backbone", "checkpoint"):
            raise ValueError(f"score_source must be 'backbone' or 'checkpoint', got {source!r}")

        checkpoint_path = (checkpoint_path or "").strip()
        config_path = (config_path or "").strip()
        if source == "checkpoint":
            if not checkpoint_path:
                raise ValueError(
                    f"[{namespace}] score_checkpoint_path is required when score_source='checkpoint'"
                )
            if not os.path.isdir(checkpoint_path):
                raise ValueError(
                    f"[{namespace}] score_checkpoint_path does not exist or is not a directory: "
                    f"{checkpoint_path!r}"
                )

        cache_key = (source, checkpoint_path, config_path)
        k_model = f"_scorer_{namespace}"
        k_key = f"_scorer_{namespace}_key"
        k_stamp = f"_scorer_{namespace}_stamp"
        if self.__dict__.get(k_model) is not None and self.__dict__.get(k_key) == cache_key:
            return self.__dict__[k_model], self.__dict__[k_stamp]

        device = next(self.parameters()).device

        if source == "backbone":
            all_params = list(self.parameters())
            ctx = (
                deepspeed.zero.GatheredParameters(all_params, modifier_rank=None)
                if is_deepspeed_zero3_enabled()
                else _null_context()
            )
            with ctx:
                raw_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

            scorer_config = self.config.__class__(**self.config.to_dict())
            config_base_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "configs", "models", "config_00.json")
            )
            if not os.path.isfile(config_base_path):
                raise ValueError(f"config_00.json not found for backbone scorer: {config_base_path!r}")
            with open(config_base_path, "r", encoding="utf-8") as fh:
                config_00 = json.load(fh)
            flattened_00 = Qwen3Model._flatten_capsule_config_dict(config_00, parent_key="capsule")
            flattened_00["enable_capsule"] = bool(config_00.get("enable_capsule", False))
            for key, value in flattened_00.items():
                setattr(scorer_config, key, value)
            logger.info("[%s] backbone scorer uses config_00 from %s", namespace, config_base_path)
            scorer_model = _build_scorer_model_from_state(scorer_config, raw_state, device)
            stamp_src = f"backbone:{getattr(self.config, 'name_or_path', '')}"
        else:
            logger.info(
                "[%s] loading external scorer checkpoint=%s config_overlay=%s",
                namespace, checkpoint_path, config_path or "<none>",
            )
            zero_to_fp32_script = os.path.join(checkpoint_path, "zero_to_fp32.py")
            if os.path.isfile(zero_to_fp32_script):
                import sys
                sys.path.insert(0, checkpoint_path)
                from zero_to_fp32 import load_state_dict_from_zero_checkpoint
                scorer_config = Qwen3Config.from_pretrained(checkpoint_path)
                scorer_lm = Qwen3ForCausalLM(scorer_config)
                scorer_lm = load_state_dict_from_zero_checkpoint(scorer_lm, checkpoint_path)
            else:
                scorer_lm = Qwen3ForCausalLM.from_pretrained(checkpoint_path)
            scorer_model: "Qwen3Model" = scorer_lm.model
            if config_path:
                if not os.path.isfile(config_path):
                    raise ValueError(f"[{namespace}] score_config_path does not exist: {config_path!r}")
                with open(config_path, "r", encoding="utf-8") as fh:
                    external_cfg = json.load(fh)
                flattened = Qwen3Model._flatten_capsule_config_dict(external_cfg, parent_key="capsule")
                flattened["enable_capsule"] = bool(external_cfg.get("enable_capsule", False))
                for key, value in flattened.items():
                    setattr(scorer_model.config, key, value)
            scorer_model.eval()
            scorer_model.requires_grad_(False)
            for p in scorer_model.parameters():
                p.data = p.data.detach().contiguous()
            scorer_model = scorer_model.to(device=device)
            stamp_src = f"checkpoint:{checkpoint_path}|cfg:{config_path}"

        scorer_model.mask_generator = AttentionMask(scorer_model.config)
        model_stamp = hashlib.md5(stamp_src.encode("utf-8")).hexdigest()[:8]

        self.__dict__[k_model] = scorer_model
        self.__dict__[k_key] = cache_key
        self.__dict__[k_stamp] = model_stamp
        logger.info("[%s] scorer ready (source=%s stamp=%s device=%s)", namespace, source, model_stamp, device)
        return scorer_model, model_stamp

    # ── Thin wrappers that read config keys and forward to _resolve_scorer ────

    def _resolve_attention_topk_score_model(self) -> tuple["Qwen3Model", str]:
        cfg = self.config
        return self._resolve_scorer(
            source=str(getattr(cfg, "capsule_attention_topk_score_source", "backbone") or "backbone"),
            checkpoint_path=str(getattr(cfg, "capsule_attention_topk_score_checkpoint_path", "") or ""),
            config_path=str(getattr(cfg, "capsule_attention_topk_score_config_path", "") or ""),
            namespace="attn_topk",
        )

    def _resolve_compression_dynamic_scorer(self) -> tuple["Qwen3Model", str]:
        cfg = self.config
        return self._resolve_scorer(
            source=str(getattr(cfg, "capsule_compression_dynamic_score_source", "backbone") or "backbone"),
            checkpoint_path=str(getattr(cfg, "capsule_compression_dynamic_score_checkpoint_path", "") or ""),
            config_path=str(getattr(cfg, "capsule_compression_dynamic_score_config_path", "") or ""),
            namespace="comp_dyn",
        )
     

    def _compute_attention_topk_capsule_indices(
        self,
        input_ids: torch.LongTensor,
        attention_mask: "torch.Tensor | None",
        tool_boundaries: "torch.Tensor | None",
        per_tool_boundaries: "torch.Tensor | None",
        index: "torch.LongTensor | None",
        labels: "torch.LongTensor | None" = None,
        *,
        masked_topk_selection: bool = False,
    ) -> tuple[torch.LongTensor, Optional[torch.Tensor]]:
        """
        Compute capsule_indices for existing_token_position="attention_topk_tokens".

        Returns ``(capsule_indices, per_tool_for_mask)``. When no real tool segments
        exist in the batch, ``per_tool_for_mask`` is None so the main forward does not
        apply per-tool attention/compression masks (causal-only).

        Scoring: per key ``k`` inside each tool span, sum attention from **label / target
        query positions** (``labels != -100``) into ``k``, matching
        ``model_utils.label_cross_attention_utils.compute_tool_span_key_scores_and_topk_mask``.
        If ``labels`` is absent, ``infer_label_positions`` falls back to all sequence
        positions (same as ``model_utils.label_cross_attention_utils``).

        Steps
        -----
        0. In-memory memo: if ``index`` is set and every row key is cached, return
           immediately (no disk, no scorer forward). Each dataset index is computed at
           most once per run; later forwards reuse the memo.
        1. Resolve all config knobs and compute the cache-file stamp.
        2. Return immediately on a full on-disk cache hit (and fill memo).
        3. Run a scoring forward through a SEPARATE frozen scorer (never self).
           The scorer's mask_generator is swapped temporarily; self is untouched.
        4. Top-k selection per tool segment from label-query cross-attention scores.
        5. Write per-sample results to cache.
        6. Optional visualisation.
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        eff_lens = self._attention_topk_effective_seq_lens(
            attention_mask, batch_size, seq_len, device
        )
        per_tool_norm, had_real_tool_boundaries, all_rows_have_tool_boundaries = (
            self._normalize_attention_topk_per_tool_boundaries(
                per_tool_boundaries, batch_size, seq_len, eff_lens, device
            )
        )
        use_pertool_geometry = (
            had_real_tool_boundaries and all_rows_have_tool_boundaries
        )
        per_tool_for_attention_mask = (
            per_tool_boundaries if use_pertool_geometry else None
        )

        # ── Config knobs (all resolved before any branching) ──────────────────
        k: int = max(1, int(getattr(self.config, "capsule_existing_token_n", 1)))
    
        cache_enabled: bool = bool(
            getattr(self.config, "capsule_attention_topk_cache_enabled", True)
        )
        cache_dir: str = str(
            getattr(
                self.config,
                "capsule_attention_topk_cache_dir",
                "capsule/mask/attention_topk_cache",
            )
        )
        visualize_attn: bool = bool(
            getattr(self.config, "capsule_attention_topk_visualize_attn_scores", False)
        )
        visualize_n: int = int(
            getattr(self.config, "capsule_attention_topk_visualize_num_samples", 1)
        )
        scoring_mask: str = str(
            getattr(self.config, "capsule_attention_topk_scoring_mask", "pertool") or "pertool"
        ).lower()
        if scoring_mask not in ("causal", "pertool"):
            raise ValueError(
                f"capsule_attention_topk_scoring_mask must be 'causal' or 'pertool', "
                f"got {scoring_mask!r}"
            )
        # Without full-batch per-tool metadata, use causal attention for scoring only
        # (no interval/compression-style mask). Main forward skips pertool mask when
        # ``per_tool_for_attention_mask`` is None (see _last_per_tool_boundaries).
        effective_scoring_mask = (
            "pertool" if scoring_mask == "pertool" and use_pertool_geometry else "causal"
        )
        sm_tag = "causal" if effective_scoring_mask == "causal" else "pt"
    
        # scorer resolution happens once; stamp is used for cache filenames
        scorer_model, model_stamp = self._resolve_attention_topk_score_model()

        memo: dict = self.__dict__.setdefault("_attention_topk_memo", {})

        # ── 0. In-memory memo (fast path: one compute per dataset index per run) ─
        if index is not None:
            memo_keys: list[tuple[int, int, str, str, int, str]] = []
            all_memo_hit = True
            for b in range(batch_size):
                key = (
                    int(index[b].item()),
                    k,
                    model_stamp,
                    sm_tag,
                    seq_len,
                    _ATTENTION_TOPK_SCORE_CACHE_TAG,
                )
                memo_keys.append(key)
                if key not in memo or memo[key].shape[0] != seq_len:
                    all_memo_hit = False
            if all_memo_hit:
                capsule_indices = torch.zeros(
                    (batch_size, seq_len), dtype=torch.long, device=device
                )
                for b, key in enumerate(memo_keys):
                    capsule_indices[b] = memo[key].to(device=device, dtype=torch.long)
                logger.info(
                    "[attention_topk] in-memory memo hit for full batch (no disk / no scorer forward)"
                )
                return capsule_indices, per_tool_for_attention_mask
    
        capsule_indices = torch.zeros(
            (batch_size, seq_len), dtype=torch.long, device=device
        )
    
        # ── 1. Cache lookup ───────────────────────────────────────────────────
        if cache_enabled and index is not None:
            cache_paths: list[str] = []
            all_hit = True
            for b in range(batch_size):
                fname = (
                    f"capsule_indices_attn_topk_idx{int(index[b].item())}"
                    f"_k{k}_m{model_stamp}_sm{sm_tag}_{_ATTENTION_TOPK_SCORE_CACHE_TAG}.pt"
                )
                path = os.path.join(cache_dir, fname)
                cache_paths.append(path)
                if not os.path.exists(path):
                    all_hit = False
                    break

            if all_hit:
                loaded_rows: list[torch.Tensor] = []
                cache_shape_ok = True
                for b, path in enumerate(cache_paths):
                    loaded = torch.load(path, map_location="cpu", weights_only=True)
                    cached = loaded
                    cached_seq_len = None
                    if isinstance(loaded, dict):
                        cached = loaded.get("capsule_indices", None)
                        cached_seq_len = loaded.get("seq_len", None)
                    if cached is None or not isinstance(cached, torch.Tensor):
                        cache_shape_ok = False
                        break
                    if cached_seq_len is not None and int(cached_seq_len) != int(seq_len):
                        cache_shape_ok = False
                        break
                    if cached.numel() != seq_len:
                        cache_shape_ok = False
                        break
                    loaded_rows.append(cached.to(dtype=torch.long).view(-1))

                if cache_shape_ok and len(loaded_rows) == batch_size:
                    for b, cached_row in enumerate(loaded_rows):
                        capsule_indices[b] = cached_row.to(device=device, dtype=torch.long)
                        key = (
                            int(index[b].item()),
                            k,
                            model_stamp,
                            sm_tag,
                            seq_len,
                            _ATTENTION_TOPK_SCORE_CACHE_TAG,
                        )
                        memo[key] = capsule_indices[b].detach().cpu().clone()
                    logger.info("[attention_topk] full cache hit for batch")
                    return capsule_indices, per_tool_for_attention_mask

                logger.warning(
                    "[attention_topk] cache shape mismatch detected; ignoring cache files and recomputing "
                    "(this can happen if old cache was generated with different sequence lengths)."
                )
    
        # ── 2. Scoring forward ────────────────────────────────────────────────
        # scorer_model is always a separate frozen instance (never self).
        # We swap its mask_generator temporarily; self.mask_generator is NEVER
        # touched, so the live training mask is completely unaffected.
        qk_acc = torch.zeros(
            (batch_size, seq_len, seq_len), dtype=torch.float32, device=device
        )
        collector = AttentionTopKScoreCollector(qk_acc)
    
        zeros_override = torch.zeros(
            (batch_size, seq_len), dtype=torch.long, device=device
        )
    
        # Build the scoring mask from the scorer's config (independent of self).
        scoring_mask_gen = scorer_model._build_attention_mask_for_attention_topk_scoring(
            effective_scoring_mask
        )

        # Masked top-k: binary allow[q,k] from the same additive mask as the scorer forward.
        qk_allow_cpu = None
        if masked_topk_selection:
            mask_dtype = torch.float32
            fm = scoring_mask_gen(
                attention_mask=attention_mask,
                input_shape=(batch_size, seq_len),
                dtype=mask_dtype,
                device=device,
                past_kv_length=0,
                capsule_indices=zeros_override,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=per_tool_norm,
                per_tool_unmask_spans=None,
            )
            thr = torch.tensor(-1e4, device=fm.device, dtype=fm.dtype)
            qk_allow_cpu = (fm > thr).to(torch.float32).detach().cpu()

        logger.info(
            "[attention_topk] scoring forward: scoring_mask=%r (effective=%r) sm_tag=%s "
            "use_pertool_geometry=%s",
            scoring_mask, effective_scoring_mask, sm_tag, use_pertool_geometry,
        )
    
        original_mask_gen = scorer_model.mask_generator
        scorer_model.mask_generator = scoring_mask_gen
        try:
            # When using score_source="checkpoint" under ZeRO-3, the checkpoint-loaded
            # scorer can have partitioned (1-D) parameters. Gather them for the scorer
            # forward so ops like nn.Embedding see proper 2-D weights.
            scorer_params = list(scorer_model.parameters())
            zero_ctx = (
                deepspeed.zero.GatheredParameters(scorer_params, modifier_rank=None)
                if is_deepspeed_zero3_enabled()
                else _null_context()
            )
            with torch.no_grad(), zero_ctx:
                scorer_model.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=None,
                    past_key_values=None,
                    inputs_embeds=None,
                    use_cache=False,
                    cache_position=None,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_norm,
                    index=index,
                    capsule_indices_override=zeros_override,
                    attention_topk_skip=True,
                    attention_score_collector=collector,
                    return_dict=False,
                )
        finally:
            # Always restore, even on exception, so scorer stays usable next call.
            scorer_model.mask_generator = original_mask_gen

        allow_full: "torch.Tensor | None" = None
        masked_topk_selection_used = False
        if masked_topk_selection and qk_allow_cpu is not None:
            allow_full = qk_allow_cpu.to(device=device, dtype=qk_acc.dtype)
            if allow_full.dim() == 4:
                allow_full = allow_full[:, 0]
            masked_topk_selection_used = True

        # Label-query → tool-key cross-attention mass; per-tool top-k (shared with analysis).
        scores_for_topk = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=device)
        for b in range(batch_size):
            row_labels = (
                labels[b : b + 1, :seq_len]
                if labels is not None and isinstance(labels, torch.Tensor) and labels.dim() == 2
                else None
            )
            label_pos = infer_label_positions(row_labels, seq_len=seq_len)
            allow_b = None
            if allow_full is not None:
                allow_b = allow_full[b].detach().cpu().to(torch.float32)
                if allow_b.dim() == 3:
                    allow_b = allow_b[0]
            qkb = qk_acc[b].detach().cpu()
            if allow_b is not None and allow_b.shape != qkb.shape:
                allow_b = None
            
            scores_b, cap_b = compute_tool_span_key_scores_and_topk_mask(
                qkb,
                label_pos,
                per_tool_norm[b].detach().cpu(),
                allow_b,
                k,
            )
            scores_for_topk[b] = scores_b.to(device=device)
            capsule_indices[b] = cap_b.to(device=device, dtype=torch.long)
    
        # ── 4. Write cache ────────────────────────────────────────────────────
        if cache_enabled and index is not None:
            os.makedirs(cache_dir, exist_ok=True)
            for b in range(batch_size):
                fname = (
                    f"capsule_indices_attn_topk_idx{int(index[b].item())}"
                    f"_k{k}_m{model_stamp}_sm{sm_tag}_{_ATTENTION_TOPK_SCORE_CACHE_TAG}.pt"
                )
                path = os.path.join(cache_dir, fname)
                torch.save(
                    {"capsule_indices": capsule_indices[b].detach().cpu(), "seq_len": int(seq_len)}, path
                )
                key = (
                    int(index[b].item()),
                    k,
                    model_stamp,
                    sm_tag,
                    seq_len,
                    _ATTENTION_TOPK_SCORE_CACHE_TAG,
                )
                memo[key] = capsule_indices[b].detach().cpu().clone()
        elif index is not None:
            # cache disabled but still memoize per index so we do not re-score every forward
            for b in range(batch_size):
                key = (
                    int(index[b].item()),
                    k,
                    model_stamp,
                    sm_tag,
                    seq_len,
                    _ATTENTION_TOPK_SCORE_CACHE_TAG,
                )
                memo[key] = capsule_indices[b].detach().cpu().clone()
    
        export_payload = {
            "score_acc": scores_for_topk.detach().cpu().clone(),
            "per_tool_norm": per_tool_norm.detach().cpu().clone(),
            "capsule_indices": capsule_indices.detach().cpu().clone(),
            "k": int(k),
            "seq_len": int(seq_len),
            "masked_topk_selection": masked_topk_selection_used,
        }
        export_payload["qk_acc"] = qk_acc.detach().cpu().clone()
        if masked_topk_selection_used and qk_allow_cpu is not None:
            export_payload["qk_allow"] = qk_allow_cpu[0, 0].clone()
        self._last_attention_topk_export = export_payload

        # ── 5. Visualise ──────────────────────────────────────────────────────
        if visualize_attn:
            n_vis = min(batch_size, max(1, visualize_n))
            for b in range(n_vis):
                save_path = (
                    f"./masks/attention_scores_topk_b{b}_{visualization_timestamp}.png"
                )
                visualize_attention_scores_topk(
                    key_scores=qk_acc[b],
                    capsule_indices=capsule_indices[b],
                    per_tool_boundaries=per_tool_norm[b],
                    save_path=save_path,
                    selection_scores=scores_for_topk[b],
                )
    
        return capsule_indices, per_tool_for_attention_mask

    def _expand_capsule_tokens(
        self,
        input_ids: torch.LongTensor,
        tool_boundaries: Optional[torch.Tensor] = None,
        per_tool_boundaries: Optional[torch.Tensor] = None,
        per_tool_unmask_spans: Optional[torch.Tensor] = None,
    ):
        """Expand with capsule tokens. CapsuleTokenSource (mode) and StrategyInterval determine path.

        Returns:
            ``(input_ids, capsule_indices, tool_boundaries, expanded_per_tool_boundaries)``.
            ``expanded_per_tool_boundaries`` is ``[B, max_tools, 2]`` in the same index space as
            expanded ``input_ids`` for the per-tool expansion path (NEW_TOKEN insertion and
            neighbors); ``None`` for the single-region ``_expand_capsule_tokens_fixed`` path.
        """
        if not getattr(self.config, "enable_capsule", False):
            return input_ids, None, tool_boundaries, per_tool_boundaries
        if not getattr(self.config, "capsule_position_enable_compression", True):
            return input_ids, None, tool_boundaries, per_tool_boundaries

        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        dtype = input_ids.dtype
        padding_idx = self.config.pad_token_id if self.config.pad_token_id is not None else 0

        mode = self._resolve_capsule_mode()
        logger.debug(f"per_tool_boundaries: {per_tool_boundaries}")
        if self._resolve_use_per_tool_expansion(per_tool_boundaries):
            logger.debug("using per-tool expansion")
            result = self._expand_capsule_tokens_per_tool(
                input_ids,
                tool_boundaries,
                per_tool_boundaries,
                mode,
                padding_idx,
                device,
                dtype,
                per_tool_unmask_spans=per_tool_unmask_spans,
            )
        else:
            logger.debug("using fixed expansion")
            result = self._expand_capsule_tokens_fixed(
                input_ids, tool_boundaries, batch_size, seq_len, padding_idx, device, dtype
            )
        if result[1] is not None and isinstance(result[1], torch.Tensor):
            total_capsules = int(result[1].sum().item())
            logger.debug(f"total capsule tokens: {total_capsules}")
        return result

    def _expand_capsule_tokens_fixed(
        self,
        input_ids: torch.LongTensor,
        tool_boundaries: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
        padding_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        """Single-region expansion (StrategyInterval FIXED or RANDOM) with [B, 2] tool_boundaries."""
        if tool_boundaries is None or not (isinstance(tool_boundaries, torch.Tensor) and tool_boundaries.dim() == 2):
            if tool_boundaries is not None:
                raise ValueError(f"Unexpected tool_boundaries type: {type(tool_boundaries)}, value: {tool_boundaries}")
            new_capsule_indices = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            return input_ids, new_capsule_indices, None, None

        ratio = self.config.capsule_interval_size[0] if isinstance(self.config.capsule_interval_size, list) else self.config.capsule_interval_size
        wstride = max(1, int(getattr(self.config, "capsule_insert_window_stride", 1024)))
        new_tool_boundaries = tool_boundaries.clone() if tool_boundaries is not None else None

        sample_info = []
        max_new_seq_len = seq_len
        for b in range(batch_size):
            c_start, c_end = int(tool_boundaries[b, 0].item()), int(tool_boundaries[b, 1].item())
            c_len = max(0, c_end - c_start)
            if self.capsule_insert_rule in [InsertRule.START.value, InsertRule.END.value]:
                num_capsules = len(self.capsule_token_ids) * self.capsule_insert_count
            elif self.capsule_insert_rule == InsertRule.INTERLEAVE.value:
                # Beacon-style: fixed-size windows along the tool span; interval (ratio) resets each window.
                num_capsules = 0
                off = 0
                while off < c_len:
                    wlen = min(wstride, c_len - off)
                    num_capsules += (wlen // ratio) * self.capsule_insert_count
                    off += wstride
            else:
                num_capsules = c_len // ratio * self.capsule_insert_count if c_len > 0 else 0
            current_new_len = seq_len + num_capsules if c_len > 0 else seq_len
            max_new_seq_len = max(max_new_seq_len, current_new_len)
            sample_info.append((c_start, c_end, c_len, num_capsules, current_new_len))

        new_input_ids = torch.full((batch_size, max_new_seq_len), padding_idx, dtype=dtype, device=device)
        new_capsule_indices = torch.zeros((batch_size, max_new_seq_len), dtype=torch.long, device=device)

        for b in range(batch_size):
            c_start, c_end, c_len, num_capsules, current_new_len = sample_info[b]
            
            # handle case when no tool boundaries
            if c_start == -1 or c_end == -1:
                # No compression for this sample, just copy original
                new_input_ids[b, :seq_len] = input_ids[b]
                continue
            
            if c_start > 0:
                new_input_ids[b, :c_start] = input_ids[b, :c_start]
        
            if num_capsules > 0:
                src_ptr, dst_ptr = c_start, c_start
                if self.capsule_insert_rule == InsertRule.END.value:
                    raw_segment_len = c_end - c_start
                    # copy all raw tokens at once
                    new_input_ids[b, dst_ptr : dst_ptr + raw_segment_len] = input_ids[b, src_ptr : c_end]
                    dst_ptr += raw_segment_len
                    src_ptr += raw_segment_len
                    # append all capsules at the end of the boundary
                    for i in range(num_capsules):
                        # i can be larger than len(self.capsule_token_ids)
                        cap_id = self.capsule_token_ids[i % len(self.capsule_token_ids)]
                        new_input_ids[b, dst_ptr] = cap_id
                        new_capsule_indices[b, dst_ptr] = 1
                        dst_ptr += 1
                elif self.capsule_insert_rule == InsertRule.INTERLEAVE.value:
                    # Per window: full ratio-blocks get a capsule; tail is raw so expanded length matches num_capsules.
                    while src_ptr < c_end:
                        rel = src_ptr - c_start
                        win_limit = min(c_start + ((rel // wstride) + 1) * wstride, c_end)
                        while src_ptr + ratio <= win_limit:
                            new_input_ids[b, dst_ptr : dst_ptr + ratio] = input_ids[b, src_ptr : src_ptr + ratio]
                            dst_ptr += ratio
                            src_ptr += ratio
                            for i in range(self.capsule_insert_count):
                                new_input_ids[b, dst_ptr] = self.capsule_token_ids[i]
                                new_capsule_indices[b, dst_ptr] = 1
                                dst_ptr += 1
                        if src_ptr < win_limit:
                            tail = win_limit - src_ptr
                            new_input_ids[b, dst_ptr : dst_ptr + tail] = input_ids[b, src_ptr : src_ptr + tail]
                            dst_ptr += tail
                            src_ptr = win_limit
                else:
                    # example ratio=2: [token, token, capsule]
                    for _ in range(num_capsules):
                        new_input_ids[b, dst_ptr : dst_ptr + ratio] = input_ids[b, src_ptr : src_ptr + ratio]
                        dst_ptr += ratio
                        src_ptr += ratio
                        # insert 1 capsule # TODO: support multiple capsules
                        new_input_ids[b, dst_ptr] = self.capsule_token_ids[0]
                        new_capsule_indices[b, dst_ptr] = 1
                        dst_ptr += 1
                
                # copy remaining tokens within the compression boundary (if ratio doesn't divide perfectly)
                rem_in_boundary = c_end - src_ptr
                if rem_in_boundary > 0:
                    new_input_ids[b, dst_ptr : dst_ptr + rem_in_boundary] = input_ids[b, src_ptr : src_ptr + rem_in_boundary]
                    dst_ptr += rem_in_boundary
                    src_ptr += rem_in_boundary
                
                if new_tool_boundaries is not None:
                    new_tool_boundaries[b, 1] = c_start + c_len + num_capsules
                # copy Suffix (tokens after compression)
                rem_suffix = seq_len - c_end
                if rem_suffix > 0:
                    new_input_ids[b, dst_ptr : dst_ptr + rem_suffix] = input_ids[b, src_ptr:]
            else:
                # no compression for this sample, just copy original (it will be padded at the end)
                new_input_ids[b, :seq_len] = input_ids[b]
        return new_input_ids, new_capsule_indices, new_tool_boundaries, None

    def _expand_capsule_tokens_per_tool(
        self,
        input_ids: torch.LongTensor,
        tool_boundaries: Optional[torch.Tensor],
        per_tool_boundaries: torch.Tensor,
        mode: str,
        padding_idx: int,
        device: torch.device,
        dtype: torch.dtype,
        per_tool_unmask_spans: Optional[torch.Tensor] = None,
    ):
        """Per-tool compression: new_token (insert) or existing-token modes (last_token, first_token, last_n_tokens, every_n_tokens, every_subspan_last_n_tokens), or none. ``last_token`` and ``last_n_tokens`` both use ``capsule_existing_token_n`` for how many tail tokens to mark (default 1)."""
        batch_size, seq_len = input_ids.shape
        max_tools = per_tool_boundaries.shape[1]
        new_tool_boundaries = tool_boundaries.clone() if tool_boundaries is not None else None

        logger.debug(f"mode: {mode}")
        if mode == "none":
            new_capsule_indices = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            self._last_per_tool_boundaries = per_tool_boundaries
            return input_ids, new_capsule_indices, tool_boundaries, per_tool_boundaries

        # --- Existing-token modes: no sequence expansion, mark positions in-place ---
        if mode in (ExistingTokenPosition.LAST.value, ExistingTokenPosition.LAST_N.value):
            n_cfg = max(1, int(getattr(self.config, "capsule_existing_token_n", 1)))
            new_capsule_indices = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            for b in range(batch_size):
                for t in range(max_tools):
                    t_start = int(per_tool_boundaries[b, t, 0].item())
                    t_end = int(per_tool_boundaries[b, t, 1].item())
                    if t_start < 0 or t_end <= t_start:
                        continue
                    # Clamp to actual sequence range (in case a tool boundary slightly exceeds seq_len).
                    t_end_eff = min(t_end, seq_len)
                    tool_len = t_end_eff - t_start
                    if tool_len <= 0:
                        continue

                    effective_n = (
                        max(1, tool_len - 1)
                        if n_cfg > tool_len
                        else n_cfg
                    )

                    mark_from = t_end_eff - effective_n
                    mark_from = max(t_start, mark_from)
                    new_capsule_indices[b, mark_from:t_end_eff] = 1
            self._last_per_tool_boundaries = per_tool_boundaries
            return input_ids, new_capsule_indices, tool_boundaries, per_tool_boundaries

        if mode == ExistingTokenPosition.FIRST.value:
            new_capsule_indices = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            for b in range(batch_size):
                for t in range(max_tools):
                    t_start = int(per_tool_boundaries[b, t, 0].item())
                    t_end = int(per_tool_boundaries[b, t, 1].item())
                    if t_start < 0 or t_end <= t_start:
                        continue
                    if t_start < seq_len:
                        new_capsule_indices[b, t_start] = 1
            self._last_per_tool_boundaries = per_tool_boundaries
            return input_ids, new_capsule_indices, tool_boundaries, per_tool_boundaries

        if mode == ExistingTokenPosition.EVERY_N.value:
            n_cfg = max(1, int(getattr(self.config, "capsule_existing_token_n", 1)))
            new_capsule_indices = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            for b in range(batch_size):
                for t in range(max_tools):
                    t_start = int(per_tool_boundaries[b, t, 0].item())
                    t_end = int(per_tool_boundaries[b, t, 1].item())
                    if t_start < 0 or t_end <= t_start:
                        continue

                    # Clamp to actual sequence range.
                    t_end_eff = min(t_end, seq_len)
                    tool_len = t_end_eff - t_start
                    if tool_len <= 0:
                        continue

                    if tool_len < n_cfg:
                        # If the whole tool doesn't contain enough tokens for the first "every N" pick,
                        # fall back to marking the last (len-1) tokens (at least one).
                        effective_n = max(1, tool_len - 1)
                        mark_from = t_end_eff - effective_n
                        new_capsule_indices[b, mark_from:t_end_eff] = 1
                        continue

                    # Normal case:
                    # Mark positions t_start+n-1, t_start+2n-1, ... (0-indexed within tool).
                    start_pos = t_start + n_cfg - 1
                    for pos in range(start_pos, t_end_eff, n_cfg):
                        new_capsule_indices[b, pos] = 1

                    # Handle the "last incomplete block" (remainder < n):
                    # include the final token in the tool so the tail isn't left untouched.
                    if (tool_len % n_cfg) != 0:
                        new_capsule_indices[b, t_end_eff - 1] = 1
            self._last_per_tool_boundaries = per_tool_boundaries
            return input_ids, new_capsule_indices, tool_boundaries, per_tool_boundaries

        if mode == ExistingTokenPosition.EVERY_SUBSPAN.value:
            # Tool-wide: last ``existing_token_n`` tokens (same semantics as ``last_n_tokens`` / config_211-style).
            # Per listed subspan: last ``existing_token_subspan_n`` tokens when set, else same as tool ``n``.
            n_tool = max(0, int(getattr(self.config, "capsule_existing_token_n", 1)))
            _sub_n = getattr(self.config, "capsule_existing_token_subspan_n", None)
            n_subspan = n_tool if _sub_n is None else max(0, int(_sub_n))
            new_capsule_indices = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            sub_bnd = per_tool_unmask_spans
            sub_ok = (
                sub_bnd is not None
                and isinstance(sub_bnd, torch.Tensor)
                and sub_bnd.dim() == 4
                and sub_bnd.shape[0] == batch_size
                and sub_bnd.shape[1] == max_tools
            )
            num_sub_slots = int(sub_bnd.shape[2]) if sub_ok else 0
            for b in range(batch_size):
                for t in range(max_tools):
                    t_start = int(per_tool_boundaries[b, t, 0].item())
                    t_end = int(per_tool_boundaries[b, t, 1].item())
                    if t_start < 0 or t_end <= t_start:
                        continue
                    t_end_eff = min(t_end, seq_len)
                    if t_end_eff <= t_start:
                        continue
                    if sub_ok:
                        for s in range(num_sub_slots):
                            a_s = int(sub_bnd[b, t, s, 0].item())
                            a_e = int(sub_bnd[b, t, s, 1].item())
                            if a_s < 0 or a_e <= a_s:
                                continue
                            a_s = max(t_start, a_s)
                            a_e = min(t_end_eff, a_e)
                            if a_e <= a_s:
                                continue
                            seg_len = a_e - a_s
                            if n_subspan <= 0 or seg_len <= 0:
                                continue
                            effective_n = (
                                max(1, seg_len - 1) if n_subspan > seg_len else n_subspan
                            )
                            mf = max(a_s, a_e - effective_n)
                            new_capsule_indices[b, mf:a_e] = 1
                    # Always apply tool-wide tail
                    if n_tool > 0:
                        tool_len = t_end_eff - t_start
                        effective_n = (
                            max(1, tool_len - 1) if n_tool > tool_len else n_tool
                        )
                        mf = max(t_start, t_end_eff - effective_n)
                        new_capsule_indices[b, mf:t_end_eff] = 1
            self._last_per_tool_boundaries = per_tool_boundaries
            return input_ids, new_capsule_indices, tool_boundaries, per_tool_boundaries

        if mode == ExistingTokenPosition.ATTENTION_TOPK.value:
            # Top-k markers come only from `_compute_attention_topk_capsule_indices`. If this runs,
            # do not fall through to NEW_TOKEN insertion (wrong sequence length and wrong mask geometry).
            new_capsule_indices = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            self._last_per_tool_boundaries = per_tool_boundaries
            return input_ids, new_capsule_indices, tool_boundaries, per_tool_boundaries

        # mode == CapsuleTokenSource.NEW_TOKEN.value: per-tool span = one window; interleave uses interval sizes (step-random from list when configured).
        num_capsules_per_tool = max(1, self.capsule_insert_count)
        insert_rule = getattr(self.config, "capsule_insert_rule", InsertRule.INTERLEAVE.value)
        use_interleave = insert_rule == InsertRule.INTERLEAVE.value
        interval_mix = getattr(self.config, "capsule_interval_mix", "step-random")

        def interval_sizes_list() -> List[int]:
            sz = self.config.capsule_interval_size
            raw = list(sz) if isinstance(sz, (list, tuple)) else [sz]
            out = [int(x) for x in raw if int(x) > 0]
            return out if out else [1]

        _iv0 = interval_sizes_list()
        _step_rng: random.Random | None = None
        if self.training and interval_mix == "step-random" and len(_iv0) > 1:
            _step_rng = random.Random(42)

        def pick_block_size(remaining: int) -> Optional[int]:
            sizes = interval_sizes_list()
            if remaining <= 0:
                return None
            if interval_mix == "step-random" and len(sizes) > 1:
                cand = [x for x in sizes if x <= remaining]
                if not cand:
                    return None
                if _step_rng is not None:
                    return _step_rng.choice(cand)
                return cand[0]
            r0 = sizes[0]
            return r0 if r0 <= remaining else None

        def plan_interleave_blocks(tool_len: int) -> List[int]:
            plan: List[int] = []
            pos = 0
            while pos < tool_len:
                rem = tool_len - pos
                r = pick_block_size(rem)
                if r is None:
                    break
                plan.append(r)
                pos += r
            return plan

        logger.debug(
            f"[per_tool] batch_size={batch_size}, seq_len={seq_len}, max_tools={max_tools}, "
            f"use_interleave={use_interleave}"
        )

        sample_tool_info: List[List[Tuple[int, int, int, List[int]]]] = []
        max_new_seq_len = seq_len
        for b in range(batch_size):
            tool_info: List[Tuple[int, int, int, List[int]]] = []
            total_caps = 0
            for t in range(max_tools):
                t_start = int(per_tool_boundaries[b, t, 0].item())
                t_end = int(per_tool_boundaries[b, t, 1].item())
                if t_start < 0 or t_end <= t_start:
                    tool_info.append((-1, -1, 0, []))
                    continue
                if use_interleave:
                    tool_len = min(t_end, seq_len) - t_start
                    if tool_len <= 0:
                        tool_info.append((-1, -1, 0, []))
                        continue
                    plan = plan_interleave_blocks(tool_len)
                    n_caps = len(plan) * self.capsule_insert_count
                    tool_info.append((t_start, t_end, n_caps, plan))
                else:
                    tool_info.append((t_start, t_end, num_capsules_per_tool, []))
                total_caps += tool_info[-1][2]
            max_new_seq_len = max(max_new_seq_len, seq_len + total_caps)
            sample_tool_info.append(tool_info)
            logger.debug(f"[per_tool] b={b} tool_info={tool_info} total_caps={total_caps}")

        new_input_ids = torch.full((batch_size, max_new_seq_len), padding_idx, dtype=dtype, device=device)
        new_capsule_indices = torch.zeros((batch_size, max_new_seq_len), dtype=torch.long, device=device)

        expanded_per_tool = torch.full(
            (batch_size, max_tools, 2), -1, dtype=per_tool_boundaries.dtype, device=device
        )
        for b in range(batch_size):
            tool_info = sample_tool_info[b]
            total_caps_b = sum(tool_info[t][2] for t in range(max_tools))
            src_ptr = 0
            dst_ptr = 0
            cap_idx = 0
            for t in range(max_tools):
                t_start, t_end, n_caps, plan = tool_info[t]
                if t_start < 0 or t_end <= t_start:
                    continue
                if src_ptr < t_start:
                    gap_len = t_start - src_ptr
                    new_input_ids[b, dst_ptr : dst_ptr + gap_len] = input_ids[b, src_ptr : t_start]
                    dst_ptr += gap_len
                new_start_exp = dst_ptr
                t_end_read = min(t_end, seq_len)
                if use_interleave and plan:
                    src = t_start
                    for r in plan:
                        new_input_ids[b, dst_ptr : dst_ptr + r] = input_ids[b, src : src + r]
                        dst_ptr += r
                        src += r
                        for i in range(self.capsule_insert_count):
                            tid = i % len(self.capsule_token_ids)
                            new_input_ids[b, dst_ptr] = self.capsule_token_ids[tid]
                            new_capsule_indices[b, dst_ptr] = 1
                            dst_ptr += 1
                            cap_idx += 1
                    if src < t_end_read:
                        tail = t_end_read - src
                        new_input_ids[b, dst_ptr : dst_ptr + tail] = input_ids[b, src:t_end_read]
                        dst_ptr += tail
                elif use_interleave:
                    seg_len = t_end_read - t_start
                    new_input_ids[b, dst_ptr : dst_ptr + seg_len] = input_ids[b, t_start:t_end_read]
                    dst_ptr += seg_len
                else:
                    seg_len = t_end - t_start
                    new_input_ids[b, dst_ptr : dst_ptr + seg_len] = input_ids[b, t_start : t_end]
                    dst_ptr += seg_len
                    for _ in range(n_caps):
                        cap_id = self.capsule_token_ids[cap_idx % len(self.capsule_token_ids)]
                        new_input_ids[b, dst_ptr] = cap_id
                        new_capsule_indices[b, dst_ptr] = 1
                        dst_ptr += 1
                        cap_idx += 1
                new_end_exp = dst_ptr
                src_ptr = t_end
                expanded_per_tool[b, t, 0] = new_start_exp
                expanded_per_tool[b, t, 1] = new_end_exp
            if src_ptr < seq_len:
                suffix_len = seq_len - src_ptr
                new_input_ids[b, dst_ptr : dst_ptr + suffix_len] = input_ids[b, src_ptr:]
                dst_ptr += suffix_len
            # Tool list boundary = original tool_boundaries shifted by inserted capsules. Start is the tool boundary start (NOT the first tool's start); end = original end + total_caps_b.
            if new_tool_boundaries is not None and tool_boundaries is not None:
                orig_start = int(tool_boundaries[b, 0].item())
                orig_end = int(tool_boundaries[b, 1].item())
                new_tool_boundaries[b, 0] = orig_start
                new_tool_boundaries[b, 1] = orig_end + total_caps_b
            actual_caps = int((new_capsule_indices[b] > 0).sum().item())
            if actual_caps != total_caps_b:
                logger.warning(
                    f"[per_tool] b={b} capsule mismatch: expected {total_caps_b}, got {actual_caps} "
                    f"(dst_ptr={dst_ptr}, src_ptr={src_ptr}, seq_len={seq_len})"
                )
            logger.debug(
                f"[per_tool] b={b} done: dst_ptr={dst_ptr} actual_caps={actual_caps} "
                f"expanded_per_tool[b]={expanded_per_tool[b].tolist()}"
            )
        self._last_per_tool_boundaries = expanded_per_tool
        return new_input_ids, new_capsule_indices, new_tool_boundaries, expanded_per_tool

    def _expand_labels(self, labels, capsule_indices):
        if not getattr(self.config, 'enable_capsule', False):
            return labels
        batch_size, new_seq_len = capsule_indices.shape
        device = labels.device
        ordinal_mask = (capsule_indices == 0)
        n_ordinal = ordinal_mask.sum().item()

        # Labels may be for the expanded sequence (same length as logits) or for the original sequence.
        if labels.shape == (batch_size, new_seq_len):
            # Labels already aligned to expanded sequence: use as-is.
            # Only mask out capsule positions when the capsule is a *new* token; when the capsule is
            # the existing last/first semantic token, keep the label so we still train next-token prediction.
            new_labels = labels.clone()
            if getattr(self.config, "capsule_capsule_token_source", CapsuleTokenSource.NEW_TOKEN.value) == CapsuleTokenSource.NEW_TOKEN.value:
                new_labels[capsule_indices > 0] = -100
            return new_labels
        # Labels are for the original sequence (length n_ordinal): scatter into ordinal positions
        new_labels = torch.full((batch_size, new_seq_len), -100, dtype=labels.dtype, device=device)
        labels_flat = labels.flatten()
        n_labels = labels_flat.shape[0]
        if n_labels != n_ordinal:
            raise ValueError(
                f"_expand_labels: labels length {n_labels} does not match number of ordinal positions {n_ordinal}. "
                "Labels must be either (batch_size, new_seq_len) for expanded sequence or (batch_size, orig_seq_len) with orig_seq_len == n_ordinal."
            )
        new_labels[ordinal_mask] = labels_flat
        return new_labels

    @staticmethod
    def _expand_ordinal_mask(
        mask: torch.Tensor,
        capsule_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter a pre-capsule ``[B, T]`` bool mask onto expanded ordinal positions."""
        batch_size, new_seq_len = capsule_indices.shape
        ordinal_mask = capsule_indices == 0
        n_ordinal = int(ordinal_mask.sum().item())
        mask_flat = mask.reshape(-1)
        if mask_flat.shape[0] != n_ordinal:
            raise ValueError(
                f"_expand_ordinal_mask: mask length {mask_flat.shape[0]} != "
                f"ordinal positions {n_ordinal}"
            )
        out = torch.zeros(
            (batch_size, new_seq_len),
            dtype=torch.bool,
            device=mask.device,
        )
        out[ordinal_mask] = mask_flat.to(dtype=torch.bool)
        return out

    @staticmethod
    def _per_tool_span_bitmap(
        per_tool_boundaries: torch.Tensor,
        batch_size: int,
        total_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        """Boolean mask of shape ``[B, total_len]`` True inside each valid tool span."""
        max_tools = int(per_tool_boundaries.shape[1])
        is_tool = torch.zeros((batch_size, total_len), dtype=torch.bool, device=device)
        for b in range(batch_size):
            for t in range(max_tools):
                start = int(per_tool_boundaries[b, t, 0].item())
                end = int(per_tool_boundaries[b, t, 1].item())
                if start != -1 and start < end:
                    is_tool[b, start:end] = True
        return is_tool, max_tools

    @staticmethod
    def _additive_mask_unblocked(
        attention_mask_4d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Head-0 query–key allowed mask and last-query row (prefix / relaxed visibility)."""
        m = attention_mask_4d[:, 0, :, :]
        finfo_min = torch.finfo(m.dtype).min
        ok = m > (finfo_min / 2)
        relaxed = ok[:, -1, :].to(torch.bool)
        return ok, relaxed

    @staticmethod
    def _position_pack_witness_inputs_ok(
        batch_size: int,
        total_len: int,
        past_kv_len: int,
        q_len: int,
        max_tools: int,
        capsule_indices: torch.Tensor | None,
        per_tool_unmask_spans: torch.Tensor | None,
    ) -> tuple[bool, bool]:
        capsule_ok = (
            capsule_indices is not None
            and isinstance(capsule_indices, torch.Tensor)
            and capsule_indices.dim() == 2
            and capsule_indices.shape[0] == batch_size
            and capsule_indices.shape[1] == total_len
            and past_kv_len + q_len <= total_len
        )
        unmask_ok = (
            per_tool_unmask_spans is not None
            and isinstance(per_tool_unmask_spans, torch.Tensor)
            and per_tool_unmask_spans.dim() == 4
            and per_tool_unmask_spans.shape[0] == batch_size
            and per_tool_unmask_spans.shape[1] == max_tools
            and per_tool_unmask_spans.shape[-1] == 2
        )
        return capsule_ok, unmask_ok

    @staticmethod
    def _compression_witness_queries(
        batch_size: int,
        q_len: int,
        past_kv_len: int,
        total_len: int,
        max_tools: int,
        device: torch.device,
        tool_boundaries: torch.Tensor,
        per_tool_boundaries: torch.Tensor,
        capsule_indices: torch.Tensor | None,
        capsule_ok: bool,
        per_tool_unmask_spans: torch.Tensor | None,
        unmask_ok: bool,
    ) -> torch.Tensor:
        """Query positions that define compression visibility (capsule and/or unmask-span rows)."""
        g = torch.arange(total_len, device=device, dtype=torch.long).view(1, total_len)
        is_witness = torch.zeros(batch_size, total_len, dtype=torch.bool, device=device)

        # 1. capsule
        if capsule_ok and capsule_indices is not None:
            is_witness |= (capsule_indices[:, :total_len] > 0)
        
        # 2. system
        b_st = per_tool_boundaries[:, :, 0]
        valid_tools = b_st >= 0
        first_tool_start = b_st.masked_fill(~valid_tools, 10**9).min(dim=1).values.view(-1, 1)
        is_witness |= (g < first_tool_start)

        # 3. tools
        if unmask_ok and per_tool_unmask_spans is not None:
            n_span = per_tool_unmask_spans.shape[2]
            for t in range(max_tools):
                ts = per_tool_boundaries[:, t, 0].view(-1, 1).to(device=device)
                te = per_tool_boundaries[:, t, 1].view(-1, 1).to(device=device)
                in_tool = (g >= ts) & (g < te)
                for s in range(n_span):
                    us = per_tool_unmask_spans[:, t, s, 0].view(-1, 1).to(device=device)
                    ue = per_tool_unmask_spans[:, t, s, 1].view(-1, 1).to(device=device)
                    valid = (us >= 0) & (ue > us)
                    is_witness |= (in_tool & (g >= us) & (g < ue) & valid)
        
        # 4. query
        if tool_boundaries.dim() == 2:
            all_tools_end = tool_boundaries[:, 1].view(-1, 1)
        else:
            # if [B, max_tools, 2]
            all_tools_end = tool_boundaries[:, :, 1].max(dim=1).values.view(-1, 1)
        is_real_query = (g >= all_tools_end)
        is_witness |= is_real_query
        return is_witness


    @staticmethod
    def _pack_visible_keys_from_witnesses(
        ok: torch.Tensor,
        past_kv_len: int,
        is_witness_q: torch.Tensor,
        relaxed: torch.Tensor,
        is_tool_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Tool keys: ``relaxed`` (last query row) ∧ OR of causal witness rows.

        Pure OR over witnesses revives keys only raw queries keep visible. Pure AND over
        witnesses zeros almost everything when many capsule rows disagree. Requiring both
        the **suffix** query's mask and **some** compression witness to allow ``k`` matches
        ``skip if the final attention layout masks it`` while still counting capsule-visible keys.
        """
        q_len, kv_len = int(ok.shape[1]), int(ok.shape[2])
        device, dtype_long = ok.device, torch.long
        q_idx = past_kv_len + torch.arange(q_len, device=device).view(1, q_len, 1)
        k_idx = torch.arange(kv_len, device=device).view(1, 1, kv_len)
        causal_mask = q_idx >= k_idx # [1, q_len, kv_len]
        ok_b = ok.to(torch.bool)

        witness_votes = ok_b & causal_mask & is_witness_q
        seen_by_some_witness = witness_votes.any(dim=1)
        has_any_witness = is_witness_q.any(dim=1, keepdim=True)
        return torch.where(
            has_any_witness,
            seen_by_some_witness & relaxed,
            relaxed
        )

    

    @staticmethod
    def _intersect_pack_visible_with_padding(
        visible: torch.Tensor,
        attention_mask_2d: torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor:
        if (
            attention_mask_2d is not None
            and isinstance(attention_mask_2d, torch.Tensor)
            and attention_mask_2d.dim() == 2
            and attention_mask_2d.shape[0] == batch_size
            and attention_mask_2d.shape[1] == visible.shape[1]
        ):
            return visible & attention_mask_2d.to(device=visible.device).bool()
        return visible

    @staticmethod
    def _tool_segment_position_ids_from_visibility(
        tool_vis: torch.Tensor, tool_pack_ablation: str
    ) -> torch.Tensor:
        """Map packed visibility inside one tool to per-position RoPE ids (ablation-specific)."""
        mode = (tool_pack_ablation or "reset").lower().strip()
        v = tool_vis
        L = int(v.shape[0])
        if L == 0:
            return v.long()
        device = v.device
        if mode == "reset":
            r = torch.cumsum(v.long(), dim=-1)
            return torch.where(v, r - 1, torch.zeros_like(r))
        if mode == "folding":
            tool_rank = torch.cumsum(v.long(), dim=-1)
            xf = torch.cummax(tool_rank * v.long(), dim=-1)[0]
            return (xf - 1).clamp(min=0)
        raise ValueError(
            f"Unknown capsule_position_tool_pack_ablation {tool_pack_ablation!r}; "
            "expected 'reset', 'folding', or 'hole'."
        )

    @staticmethod
    def _cumsum_packed_position_ids(
        visible: torch.Tensor,
        is_tool_mask: torch.Tensor,
        per_tool_boundaries: torch.Tensor,
        batch_size: int,
        max_tools: int,
        past_kv_len: int,
        base_logical_ids: torch.Tensor,
        tool_pack_ablation: str = "reset",
    ) -> torch.Tensor:
        non_tool_mask = ~is_tool_mask
        non_tool_visible = visible & (~is_tool_mask)
        compressed_non_tool_ids = torch.cumsum(non_tool_visible.long(), dim=-1) - 1
        packed_ids = torch.where(non_tool_mask, compressed_non_tool_ids, base_logical_ids)

        for b in range(batch_size):
            for t in range(max_tools):
                start = int(per_tool_boundaries[b, t, 0].item())
                end = int(per_tool_boundaries[b, t, 1].item())
                if start == -1 or start >= end:
                    continue
                tool_vis = visible[b, start:end]
                
                if tool_pack_ablation == "hole":
                    pass
                else:
                    tool_ids = Qwen3Model._tool_segment_position_ids_from_visibility(
                        tool_vis, tool_pack_ablation
                    )
                    packed_ids[b, start:end] = tool_ids

        return packed_ids[:, past_kv_len:].contiguous()

    @staticmethod
    def _batch_position_ids_per_tool_local(
        idx: torch.Tensor,
        tool_boundaries_2d: torch.Tensor | None,
        boundaries_tools_only: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized RoPE ids for global indices ``idx`` (prefix global; inside tools local).

        Global ``idx`` falls in prefix, inside a listed per-tool span, or suffix; see copy-model
        docstring for the exact numbering rule.
        """
        device = idx.device
        dtype = idx.dtype
        B, L = idx.shape
        b_st = boundaries_tools_only[:, :, 0].to(device=device, dtype=dtype)
        b_en = boundaries_tools_only[:, :, 1].to(device=device, dtype=dtype)
        valid = (b_st >= 0) & (b_en > b_st)
        has_any = valid.any(dim=1)

        big = torch.iinfo(torch.long).max
        first_from_tools = b_st.masked_fill(~valid, big).min(dim=1).values
        last_from_tools = b_en.masked_fill(~valid, -1).max(dim=1).values

        if tool_boundaries_2d is not None:
            ts2 = tool_boundaries_2d[:, 0].to(device=device, dtype=dtype)
            te2 = tool_boundaries_2d[:, 1].to(device=device, dtype=dtype)
        else:
            ts2 = torch.full((B,), -1, device=device, dtype=dtype)
            te2 = torch.full((B,), -1, device=device, dtype=dtype)

        first_tool_start = torch.where(has_any, first_from_tools, ts2)
        last_tool_end = torch.where(has_any, last_from_tools, te2)

        idx_b = idx.unsqueeze(-1)
        st_b = b_st.unsqueeze(1)
        en_b = b_en.unsqueeze(1)
        valid_b = valid.unsqueeze(1)
        in_tool = (idx_b >= st_b) & (idx_b < en_b) & valid_b
        in_any = in_tool.any(dim=-1)
        t_pick = in_tool.long().argmax(dim=-1)
        chosen_start = torch.gather(b_st, 1, t_pick)

        in_prefix = idx < first_tool_start.unsqueeze(-1)
        valid_suffix = (last_tool_end >= 0).unsqueeze(-1) & (idx >= last_tool_end.unsqueeze(-1))
        suffix_pos = first_tool_start.unsqueeze(-1) + (idx - last_tool_end.unsqueeze(-1))
        mid = ~in_prefix & ~valid_suffix
        pos_in_tool = idx - chosen_start

        pos = idx.clone()
        pos[in_prefix] = idx[in_prefix]
        pos[valid_suffix] = suffix_pos[valid_suffix]
        pos[mid & in_any] = pos_in_tool[mid & in_any]
        pos[mid & ~in_any] = idx[mid & ~in_any]
        return pos

    def _get_position_ids(
        self,
        batch_size: int,
        current_seq_len: int,
        past_kv_len: int,
        device: torch.device,
        per_tool_boundaries: torch.Tensor | None = None,
        attention_mask_4d: torch.Tensor | None = None,
        attention_mask_2d: torch.Tensor | None = None,
        capsule_indices: torch.LongTensor | None = None,
        per_tool_unmask_spans: torch.Tensor | None = None,
        tool_boundaries: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """RoPE position IDs for the current query block.
        1. System Prompt and Query are kept continuous (skip the original positions of masked tools).
        2. Position IDs inside each tool start from 0 and increase continuously (without the masked part).
        """
        use_per_tool_local = bool(
            getattr(self.config, "capsule_position_per_tool_local_positions", True)
        )
        enable_compression = bool(
            getattr(self.config, "capsule_position_enable_compression", True)
        )
        tool_pack_ablation = getattr(
            self.config, "capsule_position_tool_pack_ablation", "reset"
        )
        tool_pack_ablation = str(tool_pack_ablation or "reset").lower().strip()
        if tool_pack_ablation not in ("reset", "folding", "hole"):
            tool_pack_ablation = "reset"

        tool_boundaries_2d = (
            tool_boundaries
            if tool_boundaries is not None
            and isinstance(tool_boundaries, torch.Tensor)
            and tool_boundaries.dim() == 2
            and tool_boundaries.shape[1] == 2
            else None
        )

        total_len = past_kv_len + current_seq_len
        full_indices = torch.arange(
            total_len, 
            device=device, 
            dtype=torch.long
        ).unsqueeze(0).expand(batch_size, -1)

        if use_per_tool_local and per_tool_boundaries is not None:
            base_logical_ids = self._batch_position_ids_per_tool_local(
                full_indices, tool_boundaries_2d, per_tool_boundaries
            )
        else:
            base_logical_ids = full_indices
        
            
        if (
            enable_compression
            and use_per_tool_local
            and per_tool_boundaries is not None
            and attention_mask_4d is not None
        ):
            is_tool_mask, max_tools = self._per_tool_span_bitmap(
                per_tool_boundaries, batch_size, total_len, device
            )

            ok, relaxed = self._additive_mask_unblocked(attention_mask_4d)
            q_len = int(ok.shape[1])
            capsule_ok, unmask_ok = self._position_pack_witness_inputs_ok(
                batch_size,
                total_len,
                past_kv_len,
                q_len,
                max_tools,
                capsule_indices,
                per_tool_unmask_spans,
            )
            if capsule_ok or unmask_ok:
                witness_q = self._compression_witness_queries(
                    batch_size,
                    q_len,
                    past_kv_len,
                    total_len,
                    max_tools,
                    device,
                    tool_boundaries,
                    per_tool_boundaries,
                    capsule_indices,
                    capsule_ok,
                    per_tool_unmask_spans,
                    unmask_ok,
                )
                visible = self._pack_visible_keys_from_witnesses(
                    ok, past_kv_len, witness_q, relaxed, is_tool_mask
                )
            else:
                visible = relaxed

            visible = self._intersect_pack_visible_with_padding(
                visible, attention_mask_2d, batch_size
            )
            return self._cumsum_packed_position_ids(
                visible=visible,
                is_tool_mask=is_tool_mask,
                per_tool_boundaries=per_tool_boundaries,
                batch_size=batch_size,
                max_tools=max_tools,
                past_kv_len=past_kv_len,
                tool_pack_ablation=tool_pack_ablation,
                base_logical_ids=base_logical_ids,
            )
        
        return base_logical_ids[:, past_kv_len:].contiguous()


    @staticmethod
    def _normalize_per_tool_for_lh_collector(
        per_tool_boundaries: torch.Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        if per_tool_boundaries is not None and per_tool_boundaries.dim() == 3:
            return per_tool_boundaries
        return _fallback_per_tool_boundaries(batch_size, seq_len, device)

    @staticmethod
    def _masked_mean_hidden(
        hidden: torch.Tensor,
        attention_mask_2d: torch.Tensor | None,
    ) -> torch.Tensor:
        if attention_mask_2d is None:
            return hidden.float().mean(dim=(0, 1))
        m = attention_mask_2d.bool()
        if m.shape[0] != hidden.shape[0] or m.shape[1] != hidden.shape[1]:
            return hidden.float().mean(dim=(0, 1))
        w = m.unsqueeze(-1).to(dtype=hidden.dtype)
        num = (hidden.float() * w).sum(dim=(0, 1))
        den = w.sum(dim=(0, 1)).clamp(min=1.0)
        return num / den

    def _compression_probe_forward(
        self,
        scorer: "Qwen3Model",
        *,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        tool_boundaries: torch.Tensor | None,
        per_tool_boundaries: torch.Tensor | None,
        per_tool_unmask_spans: torch.Tensor | None,
        index: torch.LongTensor | None,
        capsule_indices: torch.Tensor,
        compression_lh_collector: CompressionLHScoreCollector | None,
        compression_probe_collect_heads_layer: int | None,
        compression_probe_heads_storage: list | None,
    ) -> None:
        """Run a scoring forward on *scorer* (backbone copy or checkpoint).

        Follows the same pattern as attention-topk: swap the scorer's
        mask_generator to a clean causal mask, run forward with
        ``_compression_internal_probe=True``, and restore.
        """
        scoring_mask_gen = scorer._build_attention_mask_for_attention_topk_scoring("causal")
        original_mask_gen = scorer.mask_generator
        scorer.mask_generator = scoring_mask_gen
        try:
            scorer_params = list(scorer.parameters())
            zero_ctx = (
                deepspeed.zero.GatheredParameters(scorer_params, modifier_rank=None)
                if is_deepspeed_zero3_enabled()
                else _null_context()
            )
            with torch.no_grad(), zero_ctx:
                scorer.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=None,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_boundaries,
                    per_tool_unmask_spans=per_tool_unmask_spans,
                    index=index,
                    capsule_indices_override=capsule_indices,
                    past_key_values=None,
                    inputs_embeds=None,
                    use_cache=False,
                    attention_topk_skip=True,
                    attention_score_collector=None,
                    _compression_internal_probe=True,
                    compression_lh_collector=compression_lh_collector,
                    compression_probe_collect_heads_layer=compression_probe_collect_heads_layer,
                    compression_probe_heads_storage=compression_probe_heads_storage,
                    return_dict=False,
                )
        finally:
            scorer.mask_generator = original_mask_gen

    def _select_topk_from_cross_scores(
        self,
        acc: torch.Tensor,
        topk_layers: int,
        topk_heads: int,
    ) -> tuple[list[int], list[int]]:
        layer_scores = acc.sum(dim=1)
        head_scores = acc.sum(dim=0)
        li = _topk_indices_largest(layer_scores, topk_layers)
        hi = _topk_indices_largest(head_scores, topk_heads)
        return li, hi

    def _select_topk_from_cosine(
        self,
        layer_hiddens: list[torch.Tensor],
        per_head_mean: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        topk_layers: int,
        topk_heads: int,
        *,
        use_all_layers: bool,
        use_all_heads: bool,
        n_layers: int,
        n_heads: int,
        return_scores: bool = False,
    ) -> (
        tuple[list[int] | str, list[int] | str]
        | tuple[list[int] | str, list[int] | str, torch.Tensor | None, torch.Tensor | None]
    ):
        if use_all_layers and use_all_heads:
            if return_scores:
                return "all", "all", None, None
            return "all", "all"
        if use_all_layers:
            li: list[int] | str = "all"
            layer_scores = None
        elif not layer_hiddens:
            li = list(range(min(topk_layers, n_layers)))
            layer_scores = None
        else:
            ref = self._masked_mean_hidden(layer_hiddens[-1], attention_mask)
            parts = []
            for h in layer_hiddens:
                v = self._masked_mean_hidden(h, attention_mask)
                parts.append(
                    F.cosine_similarity(v.unsqueeze(0), ref.unsqueeze(0), dim=-1).squeeze()
                )
            layer_scores = torch.stack(parts)
            li = _topk_indices_largest(layer_scores, topk_layers)
        if use_all_heads:
            hi: list[int] | str = "all"
            head_scores = None
        elif per_head_mean is None or per_head_mean.numel() == 0:
            hi = list(range(min(topk_heads, n_heads)))
            head_scores = None
        else:
            u = per_head_mean.float()
            centroid = u.mean(dim=0, keepdim=True)
            head_scores = F.cosine_similarity(u, centroid, dim=-1)
            hi = _topk_indices_largest(head_scores, topk_heads)
        if return_scores:
            return li, hi, layer_scores, head_scores
        return li, hi

    @staticmethod
    def _compression_mask_visual_layer(resolved_layers: list | str) -> int:
        """Pick a layer index for per-head mask visualization (a layer that uses compression)."""
        if resolved_layers == "all":
            return 0
        if isinstance(resolved_layers, list) and len(resolved_layers) > 0:
            return min(int(x) for x in resolved_layers)
        return 0

    @staticmethod
    def _resolve_effective_attention_mask_for_layer_head(
        *,
        layer_idx: int,
        head_idx: int,
        attention_mask: torch.Tensor,
        attention_mask_without_layerwise_keep: torch.Tensor | None,
        attention_mask_uncompressed: torch.Tensor | None,
        causal_mask: torch.Tensor | None,
        compression_layers: list | str,
        compression_heads: list | str,
        layerwise_retained_token_keep_layers,
        layerwise_name_arg_keep_layers,
        layerwise_uncompressed_layers,
        layerwise_head_keep_heads,
    ) -> tuple[torch.Tensor, str]:
        """
        Mirror Qwen3Attention mask selection for one (layer, head).
        Returns a [1, 1, q, kv] slice and a short label ('kept', 'strict', 'causal', ...).
        """
        mask = attention_mask
        kind = "compression"

        use_compression_layer = compression_layers == "all" or (
            isinstance(compression_layers, list) and layer_idx in compression_layers
        )
        keep_uncompressed = layerwise_uncompressed_layers == "all" or (
            isinstance(layerwise_uncompressed_layers, list)
            and layer_idx in layerwise_uncompressed_layers
        )

        if use_compression_layer and keep_uncompressed and attention_mask_uncompressed is not None:
            mask = attention_mask_uncompressed
            kind = "uncompressed"
            if (
                layerwise_head_keep_heads is not None
                and layerwise_head_keep_heads != "all"
                and isinstance(layerwise_head_keep_heads, list)
                and head_idx not in set(layerwise_head_keep_heads)
            ):
                mask = attention_mask
                kind = "strict"

        if (
            use_compression_layer
            and not keep_uncompressed
            and attention_mask_without_layerwise_keep is not None
            and (
                layerwise_retained_token_keep_layers is not None
                or layerwise_name_arg_keep_layers is not None
            )
        ):
            keep_layers = (
                layerwise_retained_token_keep_layers
                if layerwise_retained_token_keep_layers is not None
                else layerwise_name_arg_keep_layers
            )
            keep_layerwise_tokens = keep_layers == "all" or (
                isinstance(keep_layers, list) and layer_idx in keep_layers
            )
            if not keep_layerwise_tokens:
                mask = attention_mask_without_layerwise_keep
                kind = "strict"
            elif (
                layerwise_head_keep_heads is not None
                and layerwise_head_keep_heads != "all"
                and isinstance(layerwise_head_keep_heads, list)
            ):
                if head_idx in set(layerwise_head_keep_heads):
                    mask = attention_mask
                    kind = "kept"
                else:
                    mask = attention_mask_without_layerwise_keep
                    kind = "strict"
            else:
                mask = attention_mask
                kind = "kept"

        if not use_compression_layer and causal_mask is not None:
            mask = causal_mask
            kind = "causal"
        elif (
            use_compression_layer
            and compression_heads != "all"
            and isinstance(compression_heads, list)
            and causal_mask is not None
            and head_idx not in set(compression_heads)
        ):
            mask = causal_mask
            kind = "causal"

        if mask.dim() == 4:
            if mask.shape[1] == 1:
                out = mask[:, :1, :, :]
            else:
                out = mask[:, head_idx : head_idx + 1, :, :]
        else:
            out = mask.unsqueeze(0).unsqueeze(0)

        label = "kept" if kind in ("kept", "uncompressed") else kind
        return out, label

    def _resolve_effective_compression_layers_heads(
        self,
        *,
        internal_probe: bool,
        past_kv_len: int,
        attention_topk_skip: bool,
        attention_score_collector: AttentionTopKScoreCollector | None,
        batch_size: int,
        current_seq_len: int,
        input_ids: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        tool_boundaries: torch.Tensor | None,
        per_tool_boundaries: torch.Tensor | None,
        per_tool_unmask_spans: torch.Tensor | None,
        capsule_indices: torch.Tensor | None,
        index: torch.LongTensor | None,
        device: torch.device,
    ) -> tuple[list | str, list | str]:
        cfg = self.config
        static_l = getattr(cfg, "capsule_compression_layers", "all")
        static_h = getattr(cfg, "capsule_compression_heads", "all")
        if internal_probe:
            return "all", "all"
        mode = str(getattr(cfg, "capsule_compression_dynamic_mode", None) or "static").lower()
        if mode not in ("static", "naive_iter", "cosine_similarity", "cross_attention"):
            mode = "static"
        skip_dynamic = (
            attention_topk_skip
            or attention_score_collector is not None
            or not getattr(cfg, "enable_capsule", False)
            or mode == "static"
        )
        if past_kv_len > 0:
            cached = self.__dict__.get("_compression_dynamic_decode_cache")
            if cached is not None:
                return cached
            return static_l, static_h
        if skip_dynamic:
            return static_l, static_h
        topk_l = max(1, int(getattr(cfg, "capsule_compression_dynamic_topk_layers", 4)))
        topk_h = max(1, int(getattr(cfg, "capsule_compression_dynamic_topk_heads", 4)))
        n_layers = int(cfg.num_hidden_layers)
        n_heads = int(cfg.num_attention_heads)
        use_all_layers = topk_l >= n_layers
        use_all_heads = topk_h >= n_heads
        if mode == "naive_iter":
            res_l = "all" if use_all_layers else list(range(min(topk_l, n_layers)))
            res_h = "all" if use_all_heads else list(range(min(topk_h, n_heads)))
            resolved = (res_l, res_h)
            self.__dict__["_compression_dynamic_decode_cache"] = resolved
            return resolved
        if input_ids is None or capsule_indices is None:
            return static_l, static_h

        # Resolve scorer once — used by both cross_attention and cosine_similarity.
        scorer, _ = self._resolve_compression_dynamic_scorer()

        if mode == "cross_attention":
            if use_all_layers and use_all_heads:
                resolved = ("all", "all")
                self.__dict__["_compression_dynamic_decode_cache"] = resolved
                return resolved
            per_tool = self._normalize_per_tool_for_lh_collector(
                per_tool_boundaries, batch_size, current_seq_len, device
            )
            collector = CompressionLHScoreCollector(
                n_layers, n_heads, per_tool, device=device, qk_acc=None
            )
            self._compression_probe_forward(
                scorer,
                input_ids=input_ids,
                attention_mask=attention_mask,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=per_tool_boundaries,
                per_tool_unmask_spans=per_tool_unmask_spans,
                index=index,
                capsule_indices=capsule_indices,
                compression_lh_collector=collector,
                compression_probe_collect_heads_layer=None,
                compression_probe_heads_storage=None,
            )
            if bool(getattr(cfg, "capsule_compression_dynamic_visualize_attn_scores", False)):
                self.__dict__["_compression_dynamic_lh_probe_scores"] = (
                    collector.acc.detach().cpu().clone()
                )
            if use_all_layers:
                hi = _topk_indices_largest(collector.acc.sum(dim=0), topk_h)
                resolved = ("all", hi)
            elif use_all_heads:
                li = _topk_indices_largest(collector.acc.sum(dim=1), topk_l)
                resolved = (li, "all")
            else:
                li, hi = self._select_topk_from_cross_scores(collector.acc, topk_l, topk_h)
                resolved = (li, hi)
            self.__dict__["_compression_dynamic_decode_cache"] = resolved
            return resolved
        if mode == "cosine_similarity":
            if use_all_layers and use_all_heads:
                resolved = ("all", "all")
                self.__dict__["_compression_dynamic_decode_cache"] = resolved
                return resolved
            layer_hiddens: list[torch.Tensor] = []
            hooks: list = []

            def _hook(_module, _inp, out):
                layer_hiddens.append(out[0].detach())

            probe_heads: list[torch.Tensor] = []
            try:
                if not use_all_layers:
                    for layer in scorer.layers:
                        hooks.append(layer.register_forward_hook(_hook))
                self._compression_probe_forward(
                    scorer,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_boundaries,
                    per_tool_unmask_spans=per_tool_unmask_spans,
                    index=index,
                    capsule_indices=capsule_indices,
                    compression_lh_collector=None,
                    compression_probe_collect_heads_layer=(
                        None if use_all_heads else n_layers - 1
                    ),
                    compression_probe_heads_storage=(
                        None if use_all_heads else probe_heads
                    ),
                )
            finally:
                for h in hooks:
                    h.remove()
            ph = probe_heads[0] if probe_heads else None
            want_viz = bool(getattr(cfg, "capsule_compression_dynamic_visualize_attn_scores", False))
            if want_viz:
                li, hi, layer_scores_t, head_scores_t = self._select_topk_from_cosine(
                    layer_hiddens,
                    ph,
                    attention_mask,
                    topk_l,
                    topk_h,
                    use_all_layers=use_all_layers,
                    use_all_heads=use_all_heads,
                    n_layers=n_layers,
                    n_heads=n_heads,
                    return_scores=True,
                )
                self.__dict__["_compression_dynamic_lh_probe_scores"] = {
                    "kind": "cosine_similarity",
                    "layer_scores": (
                        layer_scores_t.detach().cpu().clone()
                        if torch.is_tensor(layer_scores_t)
                        else None
                    ),
                    "head_scores": (
                        head_scores_t.detach().cpu().clone()
                        if torch.is_tensor(head_scores_t)
                        else None
                    ),
                }
            else:
                li, hi = self._select_topk_from_cosine(
                    layer_hiddens,
                    ph,
                    attention_mask,
                    topk_l,
                    topk_h,
                    use_all_layers=use_all_layers,
                    use_all_heads=use_all_heads,
                    n_layers=n_layers,
                    n_heads=n_heads,
                )
            resolved = (li, hi)
            self.__dict__["_compression_dynamic_decode_cache"] = resolved
            return resolved
        return static_l, static_h

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Tuple[torch.Tensor, ...] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        tool_boundaries: torch.Tensor | None = None,
        per_tool_boundaries: torch.Tensor | None = None,
        per_tool_unmask_spans: torch.Tensor | None = None,
        index: torch.LongTensor | None = None,
        capsule_indices_override: torch.Tensor | None = None,
        attention_topk_skip: bool = False,
        attention_score_collector: AttentionTopKScoreCollector | None = None,
        return_dict: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        global TEMP_VIS
        
        logger.debug(f"line 548 use_cache: {use_cache}")
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        # Private kwarg: only `_compression_probe_forward` passes True so the nested
        # scoring forward uses compression on all layers/heads and skips another probe.
        _compression_internal_probe = bool(kwargs.pop("_compression_internal_probe", False))
        # Private kwarg: allow callers (e.g. per-tool KV caching) to force capsule expansion
        # even when a non-empty past_key_values is provided.
        force_capsule_expansion = bool(kwargs.pop("force_capsule_expansion", False))
        active_resource_past_key_values = kwargs.pop(
            "active_resource_past_key_values", None
        )

        # input handling
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time"
            )
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
            device = input_ids.device
            dtype = input_ids.dtype
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
            device = inputs_embeds.device
            dtype = inputs_embeds.dtype
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")
        
        current_seq_len = seq_length
        past_kv_len = 0
        if past_key_values is not None:
            if hasattr(past_key_values, "get_seq_length"):
                try:
                    maybe_len = past_key_values.get_seq_length()
                    past_kv_len = int(maybe_len) if maybe_len is not None else 0
                except Exception:
                    past_kv_len = 0

            # Fallback to legacy tuple/list-of-tuples format: ((k, v), (k, v), ...)
            if past_kv_len == 0:
                first_layer = None
                try:
                    first_layer = past_key_values[0]
                except Exception:
                    first_layer = None

                if isinstance(first_layer, (tuple, list)) and len(first_layer) > 0:
                    k0 = first_layer[0]
                    if isinstance(k0, torch.Tensor):
                        # Expected cache shape: (B, num_kv_heads, T, head_dim)
                        if k0.dim() == 4:
                            past_kv_len = int(k0.shape[2])
                        elif k0.dim() == 3:
                            past_kv_len = int(k0.shape[1])

            if past_kv_len > 0:
                current_seq_len = current_seq_len + past_kv_len

        if past_kv_len == 0:
            self.__dict__["_compression_dynamic_decode_cache"] = None
            self.__dict__["_compression_dynamic_lh_probe_scores"] = None
            self._kv_cache_pruned = False
            self._effective_kv_len = None
            self._original_expanded_seq_len = None
            self._last_inference_keep_mask = None
            self._last_expanded_input_ids_for_viz = None
            if use_cache == True:
                self._last_per_tool_boundaries = per_tool_boundaries
                logger.info(f"line 3199: {self._last_per_tool_boundaries}")

        # 2. embedding
        capsule_size = None
        resolved_mode = self._resolve_capsule_mode()
        capsule_position_enable_compression = getattr(self.config, "capsule_position_enable_compression", True)
        capsule_token_source = getattr(
            self.config,
            "capsule_capsule_token_source",
            CapsuleTokenSource.NEW_TOKEN.value,
        )
        attention_topk_mode = resolved_mode == ExistingTokenPosition.ATTENTION_TOPK.value
        should_insert_capsules = (
            getattr(self.config, "enable_capsule", False)
            and (past_kv_len == 0 or force_capsule_expansion)
            and input_ids is not None
            and capsule_position_enable_compression
            and capsule_token_source != CapsuleTokenSource.NONE.value
        )

        logger.debug(f"enable_capsule: {self.config.enable_capsule}")
        logger.debug(f"past_kv_length: {past_kv_len}")
        logger.debug(f"should_insert_capsules: {should_insert_capsules}")
        logger.debug(f"capsule_embed_tokens: {self.capsule_embed_tokens}")
        capsule_indices = None
        capsule_indices_for_inputs = None  # segment-local (matches input_ids.shape[1])
        if should_insert_capsules:
            logger.debug(f"using capsule embed tokens with seq_len: {input_ids.shape[1]}")
            if capsule_indices_override is not None:
                # Used by attention_topk scoring pass and/or external capsule-index overrides.
                capsule_indices = capsule_indices_override
            elif attention_topk_mode and not attention_topk_skip:
                logger.info(f"using attention topk mode index: {index}")
                # When expanding on top of an existing KV cache, boundaries are expressed in
                # global coordinates (past + current) but attention-topk operates on the
                # current segment (input_ids). Shift into segment-local coordinates for scoring.
                tb_for_topk = tool_boundaries
                ptb_for_topk = per_tool_boundaries
                if force_capsule_expansion and past_kv_len > 0:
                    tb_for_topk, ptb_for_topk = Qwen3Model._maybe_shift_tool_bounds_to_segment_local(
                        tb_for_topk,
                        ptb_for_topk,
                        past_kv_len=past_kv_len,
                        segment_len=int(input_ids.shape[1]),
                    )
                capsule_indices, self._last_per_tool_boundaries = (
                    self._compute_attention_topk_capsule_indices(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        tool_boundaries=tb_for_topk,
                        per_tool_boundaries=ptb_for_topk,
                        index=None,
                        # Training: label-query positions for top-k (supervised spans).
                        # Eval/inference: all positions — matches generation (no answer leakage).
                        labels=labels if self.training else None,
                    )
                )
                # Align capsule_indices to KV-length (past + current) for mask generation/persistence.
                if force_capsule_expansion and past_kv_len > 0:
                    if isinstance(capsule_indices, torch.Tensor) and capsule_indices.dim() == 2:
                        pad0 = torch.zeros(
                            (capsule_indices.shape[0], past_kv_len),
                            dtype=capsule_indices.dtype,
                            device=capsule_indices.device,
                        )
                        capsule_indices = torch.cat([pad0, capsule_indices], dim=1)
            else:
                # shift boundaries into segment-local coordinates before expansion, then shift back.
                tb_for_expand = tool_boundaries
                ptb_for_expand = per_tool_boundaries
                if force_capsule_expansion and past_kv_len > 0:
                    tb_for_expand, ptb_for_expand = Qwen3Model._maybe_shift_tool_bounds_to_segment_local(
                        tb_for_expand,
                        ptb_for_expand,
                        past_kv_len=past_kv_len,
                        segment_len=int(input_ids.shape[1]),
                    )

                input_ids, capsule_indices, tool_boundaries, expanded_ptb = self._expand_capsule_tokens(
                    input_ids,
                    tool_boundaries=tb_for_expand,
                    per_tool_boundaries=ptb_for_expand,
                    per_tool_unmask_spans=per_tool_unmask_spans,
                )

                if force_capsule_expansion and past_kv_len > 0:
                    # Shift expanded boundaries back into global coordinates (past + current).
                    if isinstance(tool_boundaries, torch.Tensor):
                        tb = tool_boundaries.clone()
                        m = tb >= 0
                        tool_boundaries = torch.where(m, tb + past_kv_len, tb)
                    if isinstance(expanded_ptb, torch.Tensor) and expanded_ptb.dim() == 3:
                        ep = expanded_ptb.clone()
                        m2 = ep >= 0
                        per_tool_boundaries = torch.where(m2, ep + past_kv_len, ep)
                    if isinstance(capsule_indices, torch.Tensor) and capsule_indices.dim() == 2:
                        pad0 = torch.zeros(
                            (capsule_indices.shape[0], past_kv_len),
                            dtype=capsule_indices.dtype,
                            device=capsule_indices.device,
                        )
                        capsule_indices = torch.cat([pad0, capsule_indices], dim=1)
            # Keep KV-length capsule indices for variable persistence across cached decode steps.
            self._last_capsule_indices = capsule_indices

            # Segment-local view for operations that index into the current `input_ids`.
            capsule_indices_for_inputs = capsule_indices
            if (
                isinstance(capsule_indices, torch.Tensor)
                and capsule_indices.dim() == 2
                and isinstance(input_ids, torch.Tensor)
                and input_ids.dim() == 2
            ):
                seg_len = int(input_ids.shape[1])
                if capsule_indices.shape[1] == seg_len + int(past_kv_len):
                    logger.debug(f"[DEBUG_INDEX_SLICE] slice success")
                    capsule_indices_for_inputs = capsule_indices[:, int(past_kv_len) :]
                elif capsule_indices.shape[1] != seg_len:
                    logger.warning(f"[DEBUG_INDEX_SLICE] slice failed")
                    # Fallback: take the rightmost segment to match input_ids length.
                    capsule_indices_for_inputs = capsule_indices[:, -seg_len:]
            logger.debug(f"[DEBUG_INDEX_SLICE] Input_IDs_Len: {input_ids.shape[1]}, Past_KV_Len: {past_kv_len}")
            logger.debug(f"[DEBUG_INDEX_SLICE] Original_Indices_Shape: {capsule_indices.shape}")
            logger.debug(f"[DEBUG_INDEX_SLICE] Sliced Indices: {capsule_indices_for_inputs}")
            # attention mask expansion
            if attention_mask is not None:
                batch_size, original_seq_len = attention_mask.shape
                new_seq_len = input_ids.shape[1]
                expanded_mask = torch.ones(
                    (batch_size, new_seq_len),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device
                )
                ordinal_mask = (capsule_indices_for_inputs == 0)
                mode = self._resolve_capsule_mode()
                if mode == CapsuleTokenSource.NEW_TOKEN.value:
                    expanded_mask[ordinal_mask] = attention_mask.view(-1)
                    attention_mask = expanded_mask
                

            # capsule size verification
            if capsule_indices_for_inputs is not None:
                capsule_ids = input_ids[capsule_indices_for_inputs > 0]
                if capsule_ids is not None and capsule_ids.numel() <= 0:
                    if attention_topk_skip:
                        logger.debug(
                            "No capsule marker positions (expected: attention_topk scoring forward "
                            "uses capsule_indices_override=all-zero until top-k selection runs)."
                        )
                    else:
                        logger.debug("No capsule_ids found in input_ids")
                elif self.vocab_mode == VocabMode.NEW.value:
                    list_in = capsule_ids.unique().tolist() in self.capsule_token_ids
                    list_equal = capsule_ids.unique().tolist() == self.capsule_token_ids
                    # assert isinstance(self.capsule_token_ids, list) and (list_in or list_equal), f"Expected all capsule tokens to be {self.capsule_token_ids}, got {capsule_ids.unique().tolist()}"
                else:
                    # RANDOM TOKEN
                    # logger.info(f"capsule ids: {capsule_ids.unique().tolist()}")
                    # assert (capsule_ids == self.config.vocab_size).all(), f"Expected all capsule tokens to be {self.config.vocab_size}, got {capsule_ids.unique().tolist()}"
                    pass
                capsule_size = (
                    (capsule_indices_for_inputs > 0).sum().item()
                    if capsule_indices_for_inputs is not None
                    else 0
                )
            
            # embed tokens
            if self.capsule_embed_tokens is not None:
                ordinal_mask = capsule_indices_for_inputs == 0
                capsule_mask = capsule_indices_for_inputs > 0
                ordinal_input_ids = input_ids[ordinal_mask]
                ordinal_inputs_embeds_flat = self.embed_tokens(ordinal_input_ids)
                capsule_input_ids = input_ids[capsule_mask]
                capsule_input_embeds_flat = self.capsule_embed_tokens(torch.zeros_like(capsule_input_ids))
                hidden_size = ordinal_inputs_embeds_flat.shape[-1]
                inputs_embeds = ordinal_inputs_embeds_flat.new_zeros(*input_ids.shape, hidden_size)
                inputs_embeds[ordinal_mask] = ordinal_inputs_embeds_flat
                inputs_embeds[capsule_mask] = capsule_input_embeds_flat
            else:
                logger.debug("using regular embed tokens when vocab_mode is new")
                inputs_embeds = self.embed_tokens(input_ids)
                
        else:
            logger.debug("using regular embed tokens")
            inputs_embeds = self.embed_tokens(input_ids)
        
        logger.debug(f"new seq_len: {input_ids.shape[1]} with capsule_size: {capsule_size}")

        # When running with a non-empty KV cache, we still need capsule_indices for
        # mask generation and variable persistence even if we are not expanding
        # capsules in this forward (e.g. attention_topk mode with cached prefix).
        #
        # Important: do NOT "pre-extend" in single-token decode — the decode path below
        # appends the new token indicator, and extending here would double-count by 1.
        if (
            past_kv_len > 0
            and capsule_indices is None
            and isinstance(input_ids, torch.Tensor)
            and input_ids.dim() == 2
            and int(input_ids.shape[1]) > 1
        ):
            cached_ci = getattr(self, "_last_capsule_indices", None)
            if isinstance(cached_ci, torch.Tensor) and cached_ci.dim() == 2:
                # Extend to cover the current segment if needed.
                if input_ids is not None and isinstance(input_ids, torch.Tensor) and input_ids.dim() == 2:
                    seg_len = int(input_ids.shape[1])
                    if cached_ci.shape[0] == batch_size and cached_ci.shape[1] == int(past_kv_len):
                        z = torch.zeros(
                            (batch_size, seg_len),
                            dtype=cached_ci.dtype,
                            device=cached_ci.device,
                        )
                        capsule_indices = torch.cat([cached_ci, z], dim=1)
                        self._last_capsule_indices = capsule_indices
                    elif cached_ci.shape[0] == batch_size:
                        capsule_indices = cached_ci
                else:
                    capsule_indices = cached_ci

        
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        
        logger.debug(f"line 691 input ids: {input_ids}")

        # Decode: single new token with cache.  Prefill continuation (multi-token
        # segment on top of past KV) must keep the full segment — do not slice.
        if past_kv_len > 0 and input_ids.shape[1] == 1:
            # decoding
            capsule_indices = getattr(self, "_last_capsule_indices", None)
            if capsule_indices is not None:
                logger.debug(f"cached capsule size: {(capsule_indices > 0).sum().item()}")
                new_token_indicator = torch.zeros((batch_size, 1), device=device, dtype=dtype)
                capsule_indices = torch.cat([capsule_indices, new_token_indicator], dim=1)
                # Update the stored version to keep it growing
                self._last_capsule_indices = capsule_indices   
            # input handling
            input_ids = input_ids[:, -1:]
            logger.debug(f"line 549 input_ids shape: {input_ids.shape}") 
            inputs_embeds = inputs_embeds[:, -1:, :]
            

        logger.debug(f"line 568 input_ids shape: {input_ids.shape}")
        logger.debug(f"line 564 inputs_embeds shape: {inputs_embeds.shape}")
        batch_size, current_seq_len = inputs_embeds.shape[:2]
        mask_dtype = inputs_embeds.dtype
        mask_device = inputs_embeds.device        

        # prepare attention mask (2D [B, kv_len] for padding). ``mask_generator`` below replaces
        # ``attention_mask`` with a 4D additive mask; dynamic top-k probe forwards must still
        # receive the 2D mask or ``AttentionMask._base_causal_mask`` mis-indexes (6D broadcast).
        if attention_mask is None or (past_kv_len > 0 and attention_mask.shape[-1] != current_seq_len):
            attention_mask = torch.ones(
                (batch_size, current_seq_len + past_kv_len),
                dtype=torch.bool,
                device=inputs_embeds.device,
            )
        padding_attention_mask = attention_mask

        # Ensure KV-length alignment across mask inputs (global invariant):
        # - padding_attention_mask last dim == kv_len
        # - capsule_indices second dim == kv_len when provided
        kv_len_target = int(padding_attention_mask.shape[-1])
        if isinstance(capsule_indices, torch.Tensor) and capsule_indices.dim() == 2:
            if capsule_indices.shape[1] != kv_len_target:
                if capsule_indices.shape[1] > kv_len_target:
                    capsule_indices = capsule_indices[:, -kv_len_target:]
                else:
                    pad = torch.zeros(
                        (capsule_indices.shape[0], kv_len_target - capsule_indices.shape[1]),
                        dtype=capsule_indices.dtype,
                        device=capsule_indices.device,
                    )
                    capsule_indices = torch.cat([pad, capsule_indices], dim=1)
                self._last_capsule_indices = capsule_indices

        # Prepare 4D masks: causal-only (for non-compression layers/heads) and full compression
        per_tool_for_mask = per_tool_boundaries
        if attention_topk_mode:
            ptb_last = getattr(self, "_last_per_tool_boundaries", None)
            if isinstance(ptb_last, torch.Tensor):
                per_tool_for_mask = ptb_last

        # Drop per-tool subspan unmasking when requested. Keep other modes untouched.
        keep_subspan = bool(getattr(self.config, "capsule_designated_keep_subspan", False))
        if not keep_subspan and resolved_mode == ExistingTokenPosition.EVERY_SUBSPAN.value:
            per_tool_unmask_spans = None
            

        causal_mask = self.mask_generator.get_causal_only_mask(
            padding_attention_mask,
            (batch_size, current_seq_len),
            mask_dtype,
            mask_device,
            past_kv_len,
        )
        attention_mask_without_layerwise_keep = None
        attention_mask_uncompressed = None
        layerwise_name_arg_keep_layers = getattr(
            self.config, "capsule_layerwise_name_arg_keep_layers", None
        )
        layerwise_retained_token_keep_layers = getattr(
            self.config, "capsule_layerwise_retained_token_keep_layers", None
        )
        layerwise_head_keep_heads = getattr(
            self.config, "capsule_layerwise_head_keep_heads", None
        )
        layerwise_uncompressed_layers = getattr(
            self.config, "capsule_layerwise_uncompressed_layers", None
        )
        if getattr(self, "_kv_cache_pruned", False) and past_kv_len > 0:
            attention_mask = causal_mask
        else:
            attention_mask = self.mask_generator(
                    attention_mask=padding_attention_mask,
                    input_shape=(batch_size, current_seq_len),
                    dtype=mask_dtype,
                    device=mask_device,
                    past_kv_length=past_kv_len,
                    capsule_indices=capsule_indices,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_for_mask,
                    per_tool_unmask_spans=per_tool_unmask_spans,
            )
            if layerwise_uncompressed_layers is not None:
                # Layerwise "uncompressed" is intended to match config_11:
                # no capsule compression, but keep per-tool isolation/local-position
                # behavior. Build that mask by reusing AttentionMask's
                # enable_compression=False path instead of falling back to full
                # causal attention.
                prev_enable_compression = self.mask_generator.enable_compression
                self.mask_generator.enable_compression = False
                try:
                    attention_mask_uncompressed = self.mask_generator(
                        attention_mask=padding_attention_mask,
                        input_shape=(batch_size, current_seq_len),
                        dtype=mask_dtype,
                        device=mask_device,
                        past_kv_length=past_kv_len,
                        capsule_indices=capsule_indices,
                        tool_boundaries=tool_boundaries,
                        per_tool_boundaries=per_tool_for_mask,
                        per_tool_unmask_spans=per_tool_unmask_spans,
                    )
                finally:
                    self.mask_generator.enable_compression = prev_enable_compression

                # Every non-kept layer/head must use a true strict schema mask.
                # Passing capsule_indices=None is not strict: AttentionMask treats
                # it as "no capsule compression", leaving the full schema visible
                # to suffix/assistant queries.
                strict_capsule_indices = (
                    torch.zeros_like(capsule_indices)
                    if isinstance(capsule_indices, torch.Tensor)
                    else torch.zeros(
                        (batch_size, kv_len_target),
                        dtype=torch.long,
                        device=mask_device,
                    )
                )
                attention_mask = self.mask_generator(
                    attention_mask=padding_attention_mask,
                    input_shape=(batch_size, current_seq_len),
                    dtype=mask_dtype,
                    device=mask_device,
                    past_kv_length=past_kv_len,
                    capsule_indices=strict_capsule_indices,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_for_mask,
                    per_tool_unmask_spans=None,
                )
            if (
                layerwise_retained_token_keep_layers is not None
                and layerwise_retained_token_keep_layers != "all"
            ):
                strict_capsule_indices = (
                    torch.zeros_like(capsule_indices)
                    if isinstance(capsule_indices, torch.Tensor)
                    else capsule_indices
                )
                attention_mask_without_layerwise_keep = self.mask_generator(
                    attention_mask=padding_attention_mask,
                    input_shape=(batch_size, current_seq_len),
                    dtype=mask_dtype,
                    device=mask_device,
                    past_kv_length=past_kv_len,
                    capsule_indices=strict_capsule_indices,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_for_mask,
                    per_tool_unmask_spans=None,
                )
            elif (
                layerwise_name_arg_keep_layers is not None
                and layerwise_name_arg_keep_layers != "all"
                and per_tool_unmask_spans is not None
            ):
                attention_mask_without_layerwise_keep = self.mask_generator(
                    attention_mask=padding_attention_mask,
                    input_shape=(batch_size, current_seq_len),
                    dtype=mask_dtype,
                    device=mask_device,
                    past_kv_length=past_kv_len,
                    capsule_indices=capsule_indices,
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_for_mask,
                    per_tool_unmask_spans=None,
                )

        # RoPE positions after ``mask_generator`` (reuse its additive mask; no duplicate capsule/unmask logic).
        # Callers that continue from an externally pruned KV cache may pass explicit ``position_ids``
        # for the current segment (e.g. suffix starts at ``system_len`` while ``past_kv_len`` counts
        # packed physical keys including tools).
        if (
            position_ids is not None
            and isinstance(position_ids, torch.Tensor)
            and past_kv_len > 0
            and position_ids.dim() == 2
            and int(position_ids.shape[0]) == int(batch_size)
            and int(position_ids.shape[1]) == int(current_seq_len)
        ):
            position_ids = position_ids.to(device=device, dtype=torch.long)
        else:
            position_ids = self._get_position_ids(
                batch_size=batch_size,
                current_seq_len=current_seq_len,
                past_kv_len=past_kv_len,
                device=device,
                per_tool_boundaries=per_tool_boundaries,
                attention_mask_4d=attention_mask,
                attention_mask_2d=padding_attention_mask,
                capsule_indices=capsule_indices,
                per_tool_unmask_spans=per_tool_unmask_spans,
                tool_boundaries=tool_boundaries,
            )
        # Non-compression decode reuses slices from full prefill; compression path ignores this.
        if past_kv_len == 0:
            self._cached_position_ids = position_ids.detach().clone()

        torch.set_printoptions(threshold=float('inf'))
        logger.debug(f"line 969 position_ids: {position_ids}")
        logger.debug(f"line 969 tool_boundaries: {tool_boundaries}")
        logger.debug(f"line 969 per_tool_boundaries: {per_tool_boundaries}")
        logger.debug(f"line 969 per_tool_unmask_spans: {per_tool_unmask_spans}")
        logger.debug(f"line 969 capsule_indices: {capsule_indices}")

        if attention_mask is not None:
            logger.debug(f"line 805 attention_mask shape: {attention_mask.shape}")
            if (
                per_tool_unmask_spans is not None
                and isinstance(per_tool_unmask_spans, torch.Tensor)
                and per_tool_unmask_spans.dim() == 4
                and past_kv_len == 0
            ):
                # High-signal debug: show first sample's unmask spans (token indices).
                # Useful for catching "span pulled left" issues where whitespace tokens get unmasked.
                try:
                    spans0 = per_tool_unmask_spans[0].detach().cpu().tolist()
                    logger.debug(
                        "per_tool_unmask_spans[0] (first 8): %s%s",
                        spans0[:8],
                        " ..." if len(spans0) > 8 else "",
                    )
                    # Optionally decode token strings if a tokenizer is attached.
                    tok = getattr(self, "tokenizer", None) or getattr(self, "_tokenizer", None)
                    if (
                        tok is not None
                        and hasattr(tok, "decode")
                        and input_ids is not None
                        and isinstance(input_ids, torch.Tensor)
                        and input_ids.dim() == 2
                        and input_ids.shape[0] > 0
                    ):
                        for t_idx, row in list(enumerate(spans0[:4])):
                            span_rows = row if isinstance(row, list) else []
                            for span in span_rows[:8]:
                                if not isinstance(span, (list, tuple)) or len(span) < 2:
                                    continue
                                us, ue = span[0], span[1]
                                if us is None or ue is None:
                                    continue
                                us_i, ue_i = int(us), int(ue)
                                if us_i < 0 or ue_i <= us_i:
                                    continue
                                ids = input_ids[0, us_i:ue_i].detach().cpu().tolist()
                                try:
                                    s = tok.decode(ids)
                                except Exception:
                                    s = "<decode failed>"
                                logger.debug(
                                    "unmask_span tool=%d [%d,%d): ids=%s text=%r",
                                    t_idx,
                                    us_i,
                                    ue_i,
                                    ids[:16] + (["..."] if len(ids) > 16 else []),
                                    s[:200],
                                )
                except Exception:
                    pass

            skip_temp_vis = (
                not _compression_internal_probe
                and past_kv_len == 0
                and bool(
                    getattr(
                        self.config,
                        "capsule_compression_dynamic_visualize_attn_scores",
                        False,
                    )
                )
                and getattr(self.config, "enable_capsule", False)
            )
            # Visualize and save image (once). Skipped when compression_dynamic
            # visualize_attn_scores runs — that path records per-layer/head masks.
            # if TEMP_VIS and not skip_temp_vis:
            #     vis_layer, vis_head = 0, 0
            #     compression_layers_cfg = getattr(
            #         self.config, "capsule_compression_layers", "all"
            #     )
            #     compression_heads_cfg = getattr(
            #         self.config, "capsule_compression_heads", "all"
            #     )
            #     vis_mask, mask_kind = self._resolve_effective_attention_mask_for_layer_head(
            #         layer_idx=vis_layer,
            #         head_idx=vis_head,
            #         attention_mask=attention_mask,
            #         attention_mask_without_layerwise_keep=attention_mask_without_layerwise_keep,
            #         attention_mask_uncompressed=attention_mask_uncompressed,
            #         causal_mask=causal_mask,
            #         compression_layers=compression_layers_cfg,
            #         compression_heads=compression_heads_cfg,
            #         layerwise_retained_token_keep_layers=layerwise_retained_token_keep_layers,
            #         layerwise_name_arg_keep_layers=layerwise_name_arg_keep_layers,
            #         layerwise_uncompressed_layers=layerwise_uncompressed_layers,
            #         layerwise_head_keep_heads=layerwise_head_keep_heads,
            #     )
            #     vis_title = (
            #         f"ATTENTION MASK DEBUG: layer {vis_layer} head {vis_head} "
            #         f"({mask_kind})"
            #     )
            #     visualize_attention_mask(
            #         attention_mask=vis_mask,
            #         capsule_indices=capsule_indices,
            #         tool_boundaries=tool_boundaries,
            #         per_tool_boundaries=per_tool_for_mask,
            #         title=vis_title,
            #     )
            # else:
            #     TEMP_VIS = True

        #     save_attention_mask_to_file(
        #         attention_mask=attention_mask,
        #         capsule_indices=capsule_indices,
        #         tool_boundaries=tool_boundaries,
        #         save_path=f"attention_mask_data_{timestamp}.pt"
        #     )
            
        
        hidden_states = inputs_embeds

        # Frozen `embed_tokens` (e.g. vocab_mode=reuse) yields embeddings with `requires_grad=False`.
        # `torch.utils.checkpoint` then skips backward through checkpointed decoder layers
        if (
            self.training
            and len(self.layers) > 0
            and getattr(self.layers[0], "gradient_checkpointing", False)
            and not hidden_states.requires_grad
        ):
            hidden_states = hidden_states.detach().requires_grad_(True)

        # Decoder layers
        next_decoder_cache = () if use_cache else None
        _dyn_mode = str(
            getattr(self.config, "capsule_compression_dynamic_mode", None) or "static"
        ).lower()
        # Never run PNG / collector setup on the nested scorer probe forward (same config
        # would otherwise duplicate plots and cannot use main batch tensors for titles).
        do_compress_dynamic_attn_viz = (
            not _compression_internal_probe
            and past_kv_len == 0
            and bool(
                getattr(
                    self.config,
                    "capsule_compression_dynamic_visualize_attn_scores",
                    False,
                )
            )
            and getattr(self.config, "enable_capsule", False)
        )
        if do_compress_dynamic_attn_viz:
            assignment_collector = np.zeros(
                (self.config.num_hidden_layers, self.config.num_attention_heads),
                dtype=np.float32,
            )
            attention_mask_collector = [None]
            layer_kwargs = {
                **kwargs,
                "compression_assignment_collector": assignment_collector,
                "attention_mask_collector": attention_mask_collector,
            }
        else:
            assignment_collector = None
            attention_mask_collector = None
            layer_kwargs = dict(kwargs)

        if attention_score_collector is not None:
            # Passed down into Qwen3Attention where it can reduce attention weights into per-key scores.
            layer_kwargs["attention_score_collector"] = attention_score_collector

        resolved_cl, resolved_ch = self._resolve_effective_compression_layers_heads(
            internal_probe=_compression_internal_probe,
            past_kv_len=past_kv_len,
            attention_topk_skip=attention_topk_skip,
            attention_score_collector=attention_score_collector,
            batch_size=batch_size,
            current_seq_len=current_seq_len,
            input_ids=input_ids,
            attention_mask=padding_attention_mask,
            tool_boundaries=tool_boundaries,
            per_tool_boundaries=per_tool_for_mask,
            per_tool_unmask_spans=per_tool_unmask_spans,
            capsule_indices=capsule_indices,
            index=index,
            device=mask_device,
        )
        if do_compress_dynamic_attn_viz:
            keep_layers_for_viz = (
                layerwise_uncompressed_layers
                if layerwise_uncompressed_layers is not None
                else (
                    layerwise_retained_token_keep_layers
                    if layerwise_retained_token_keep_layers is not None
                    else layerwise_name_arg_keep_layers
                )
            )
            if isinstance(keep_layers_for_viz, list) and keep_layers_for_viz:
                layer_kwargs["attention_mask_visual_layer_idx"] = min(
                    int(layer_idx) for layer_idx in keep_layers_for_viz
                )
            else:
                layer_kwargs["attention_mask_visual_layer_idx"] = (
                    Qwen3Model._compression_mask_visual_layer(resolved_cl)
                )
        layer_kwargs["compression_layers_override"] = resolved_cl
        layer_kwargs["compression_heads_override"] = resolved_ch
        if layerwise_name_arg_keep_layers is not None:
            layer_kwargs["layerwise_name_arg_keep_layers"] = layerwise_name_arg_keep_layers
        if layerwise_retained_token_keep_layers is not None:
            layer_kwargs["layerwise_retained_token_keep_layers"] = (
                layerwise_retained_token_keep_layers
            )
        if layerwise_head_keep_heads is not None:
            layer_kwargs["layerwise_head_keep_heads"] = layerwise_head_keep_heads
        if layerwise_uncompressed_layers is not None:
            layer_kwargs["layerwise_uncompressed_layers"] = layerwise_uncompressed_layers
        if attention_mask_without_layerwise_keep is not None:
            layer_kwargs["attention_mask_without_layerwise_keep"] = attention_mask_without_layerwise_keep
        if attention_mask_uncompressed is not None:
            layer_kwargs["attention_mask_uncompressed"] = attention_mask_uncompressed

        for idx, decoder_layer in enumerate(self.layers):
            past_key_value = (
                past_key_values[idx] if past_key_values is not None else None
            )
            
            layer_outputs = decoder_layer(
                hidden_states,
                position_embeddings=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                cache_position=None,
                use_cache=use_cache,
                causal_mask=causal_mask,
                tool_boundaries=tool_boundaries,
                per_tool_boundaries=per_tool_for_mask,
                active_resource_past_key_value=(
                    active_resource_past_key_values[idx]
                    if active_resource_past_key_values is not None
                    else None
                ),
                **layer_kwargs,
            )
            hidden_states = layer_outputs[0]
            if use_cache:
                next_decoder_cache += (layer_outputs[1],)

        if do_compress_dynamic_attn_viz and assignment_collector is not None:
            has_layerwise_keep_viz = (
                layerwise_uncompressed_layers is not None
                or layerwise_retained_token_keep_layers is not None
                or layerwise_name_arg_keep_layers is not None
            )
            visualize_compression_dynamic_attn_assignment(
                num_layers=self.config.num_hidden_layers,
                num_heads=self.config.num_attention_heads,
                compression_layers=resolved_cl,
                compression_heads=resolved_ch,
                assignment_grid=assignment_collector,
                save_path=f"./masks/compression_layers_heads_{visualization_timestamp}.png",
                title=(
                    "Recorded in forward: 0=layer/head kept, 1=strict cross-attention mask"
                    if has_layerwise_keep_viz
                    else None
                ),
                zero_label=("Layer/head kept" if has_layerwise_keep_viz else "Causal only"),
                one_label=("Strict mask" if has_layerwise_keep_viz else "Compression"),
            )
            mask_viz_layer = int(
                layer_kwargs.get("attention_mask_visual_layer_idx", 0)
            )
            if attention_mask_collector is not None and attention_mask_collector[0] is not None:
                assignment_row = (
                    assignment_collector[mask_viz_layer]
                    if assignment_collector is not None
                    else None
                )
                viz_kept_template = None
                viz_strict_template = None
                if has_layerwise_keep_viz and attention_mask_without_layerwise_keep is not None:
                    viz_strict_template = (
                        attention_mask_without_layerwise_keep[0, 0]
                        .detach()
                        .cpu()
                        .float()
                        .numpy()
                    )
                    viz_kept_template = (
                        attention_mask[0, 0].detach().cpu().float().numpy()
                    )
                visualize_attention_mask_per_head(
                    attention_mask_collector[0],
                    layer_idx=mask_viz_layer,
                    save_path=f"./masks/attention_mask_per_head_{visualization_timestamp}.png",
                    tool_boundaries=tool_boundaries,
                    per_tool_boundaries=per_tool_for_mask,
                    per_tool_unmask_spans=per_tool_unmask_spans,
                    capsule_indices=capsule_indices,
                    layerwise_head_keep_heads=layerwise_head_keep_heads,
                    assignment_row=assignment_row,
                    mask_kept_template=viz_kept_template,
                    mask_strict_template=viz_strict_template,
                )
            if not has_layerwise_keep_viz:
                lh_probe = self.__dict__.get("_compression_dynamic_lh_probe_scores")
                visualize_compression_dynamic_lh_probe(
                    lh_probe,
                    num_layers=self.config.num_hidden_layers,
                    num_heads=self.config.num_attention_heads,
                    selected_layers=resolved_cl,
                    selected_heads=resolved_ch,
                    topk_layers=max(
                        1, int(getattr(self.config, "capsule_compression_dynamic_topk_layers", 4))
                    ),
                    topk_heads=max(
                        1, int(getattr(self.config, "capsule_compression_dynamic_topk_heads", 4))
                    ),
                    dynamic_mode=_dyn_mode,
                    static_compression_layers=getattr(
                        self.config, "capsule_compression_layers", "all"
                    ),
                    static_compression_heads=getattr(
                        self.config, "capsule_compression_heads", "all"
                    ),
                    save_path=(
                        f"./masks/compression_dynamic_lh_probe_{visualization_timestamp}.png"
                    ),
                )
        
        # Expanded token ids (prefill) for optional KV-pruning visualization (aligned with keep_mask length).
        if (
            past_kv_len == 0
            and input_ids is not None
            and capsule_indices is not None
            and input_ids.shape[1] == capsule_indices.shape[1]
        ):
            self._last_expanded_input_ids_for_viz = input_ids[0].detach().cpu().clone()

        hidden_states = self.norm(hidden_states)
        
        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, next_cache]
                if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache
        )


class Qwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
    
    def get_input_embeddings(self):
        return self.model.embed_tokens
    
    def set_input_embeddings(self, value):
        self.model.embed_tokens = value
    
    def get_output_embeddings(self):
        return self.lm_head
    
    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings
    
    def set_decoder(self, decoder):
        self.model = decoder
    
    def get_decoder(self):
        return self.model

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        """Override the default from_pretrained to extend vocab size"""
        kwargs.update(output_loading_info=True)
        model, loading_info = super().from_pretrained(*args, **kwargs)
        
        # Initialize embeddings (may resize if vocab_mode == "new")
        old_vocab_size = model.model.config.vocab_size
        model.model._init_embed()
        new_vocab_size = model.model.config.vocab_size
        model.config.vocab_size = new_vocab_size
        if new_vocab_size > old_vocab_size:
            model.resize_token_embeddings(new_vocab_size)
            logger.debug(f"Resized model embeddings and lm_head to {new_vocab_size} during model initialization")
        return model
    
    def _reinitialize_embeddings(self):
        old_vocab_size = self.model.config.vocab_size
        self.model._init_embed()
        new_vocab_size = self.model.config.vocab_size
        self.config.vocab_size = new_vocab_size
        if new_vocab_size > old_vocab_size:
            self.resize_token_embeddings(new_vocab_size)
            logger.debug(f"Resized model embeddings and lm_head to {new_vocab_size} during reinitialization")

    

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Tuple[torch.Tensor, ...] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        tool_boundaries: torch.Tensor | None = None,
        per_tool_boundaries: torch.Tensor | None = None,
        per_tool_unmask_spans: torch.Tensor | None = None,
        tool_target_loss_mask: torch.Tensor | None = None,
        index: torch.LongTensor | None = None,
        capsule_indices_override: torch.Tensor | None = None,
        attention_topk_skip: bool = False,
        attention_score_collector: AttentionTopKScoreCollector | None = None,
        active_resource_past_key_values=None,
        return_dict: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        past_key_values = past_key_values if use_cache else None
        logger.debug(f"line 851 use_cache: {use_cache}")
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            tool_boundaries=tool_boundaries,
            per_tool_boundaries=per_tool_boundaries,
            per_tool_unmask_spans=per_tool_unmask_spans,
            index=index,
            capsule_indices_override=capsule_indices_override,
            attention_topk_skip=attention_topk_skip,
            attention_score_collector=attention_score_collector,
            active_resource_past_key_values=active_resource_past_key_values,
            **kwargs,
        )
        
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            # expand labels if capsule tokens were inserted
            if hasattr(self.model, '_last_capsule_indices'):
                capsule_indices = self.model._last_capsule_indices
                if capsule_indices is not None:
                    labels = self.model._expand_labels(labels, capsule_indices)
                    logger.debug(f"expanded labels shape: {labels.shape}")
            assert logits.shape[1] == labels.shape[1], f"logits shape {logits.shape} != labels shape {labels.shape}"
            valid = labels != -100
            if not valid.any(dim=1).all():
                # Return zero loss if no valid labels found in any sample
                # This prevents errors in the trainer while indicating no loss should be computed
                logger.warning(f"No valid labels found in some samples: {valid.any(dim=1)}. Returning zero loss.")
                # Important: make this a non-leaf tensor so Trainer can safely do in-place scaling (loss *= ...).
                # Tie it to the graph to keep deepspeed/accelerate happy even when labels are all -100.
                loss = logits.sum() * 0.0
            else:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                assert shift_logits.shape[1] == shift_labels.shape[1], f"shift_logits shape {shift_logits.shape} != shift_labels shape {shift_labels.shape}"
                logger.debug(f"shift_logits shape: {shift_logits.shape}")
                logger.debug(f"shift_labels shape: {shift_labels.shape}")
                loss_fct = CrossEntropyLoss(ignore_index=-100, reduction='mean')
                # use actual logits vocab size instead of config to handle cases where config might be outdated
                logits_vocab_size = shift_logits.shape[-1]
                flat_logits = shift_logits.view(-1, logits_vocab_size)

                tool_field = str(getattr(self.config, "capsule_tool_field_loss", "name") or "name").lower()
                tool_field_only = self.training and bool(
                    getattr(self.config, "capsule_tool_field_only_loss", False)
                )
                lambda_field = float(getattr(self.config, "capsule_tool_field_loss_weight", 0.0) or 0.0)

                # Assistant tool-call CE: -log P(y | schema + query + instruction) on masked targets.
                shift_field_labels = None
                n_field = 0
                n_target_mask = 0
                n_shift_target_mask = 0
                use_field_loss = self.training and (
                    tool_field_only or (lambda_field > 0.0 and tool_field != "none")
                )
                if use_field_loss and tool_field != "none" and tool_target_loss_mask is not None:
                    field_mask = tool_target_loss_mask
                    capsule_indices_for_aux = getattr(self.model, "_last_capsule_indices", None)
                    if capsule_indices_for_aux is not None:
                        field_mask = self.model._expand_ordinal_mask(
                            tool_target_loss_mask, capsule_indices_for_aux
                        )
                    if field_mask.shape == labels.shape:
                        shift_field_mask = field_mask[..., 1:]
                        n_target_mask = int(field_mask.sum().item())
                        n_shift_target_mask = int(shift_field_mask.sum().item())
                        shift_field_labels = shift_labels.clone()
                        valid = shift_field_mask & (shift_labels != -100)
                        shift_field_labels[~valid] = -100
                        n_field = int(valid.sum().item())
                    elif tool_field_only or lambda_field > 0.0:
                        logger.warning(
                            "tool_field_loss skipped: target_mask shape %s != labels shape %s",
                            tuple(field_mask.shape), tuple(labels.shape),
                        )

                if use_field_loss and (tool_field_only or lambda_field > 0.0):
                    logger.info(
                        f"[tool_field_loss] field={tool_field} mask={n_target_mask} shift_mask={n_shift_target_mask} "
                        f"n_field={n_field} labels_valid={int((labels != -100).sum().item())}"
                    )

                if tool_field_only:
                    if tool_field == "none" or shift_field_labels is None or n_field == 0:
                        logger.warning(
                            "tool_field_only_loss: field=%s n_field=%d; returning zero loss",
                            tool_field, n_field,
                        )
                        loss = logits.sum() * 0.0
                    else:
                        loss = loss_fct(flat_logits, shift_field_labels.view(-1))
                        if torch.isfinite(loss):
                            logger.info(
                                f"tool_field_only_loss={float(loss.item()):.4f} "
                                f"field={tool_field} n={n_field}"
                            )
                        else:
                            loss = logits.sum() * 0.0
                else:
                    loss = loss_fct(flat_logits, shift_labels.view(-1))
                    if (
                        self.training
                        and lambda_field > 0.0
                        and tool_field != "none"
                        and shift_field_labels is not None
                        and n_field > 0
                    ):
                        aux_loss = loss_fct(flat_logits, shift_field_labels.view(-1))
                        if torch.isfinite(aux_loss):
                            loss = loss + lambda_field * aux_loss
                            logger.info(
                                f"tool_field_aux_loss={float(aux_loss.item()):.4f} "
                                f"field={tool_field} n={n_field} lambda={lambda_field:.4f}"
                            )
                    elif self.training and lambda_field > 0.0 and tool_field != "none" and n_field == 0:
                        logger.info(
                            "tool_field_aux_loss skipped: no supervised tokens for field=%s",
                            tool_field,
                        )

        
        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )
    
    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        tool_boundaries=None,
        per_tool_boundaries=None,
        per_tool_unmask_spans=None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        past_len = 0
        if past_key_values is not None:
            if hasattr(past_key_values, "get_seq_length"):
                try:
                    maybe_len = past_key_values.get_seq_length()
                    past_len = int(maybe_len) if maybe_len is not None else 0
                except Exception:
                    past_len = 0
            elif isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
                layer0 = past_key_values[0]
                if isinstance(layer0, (tuple, list)) and len(layer0) > 0 and isinstance(layer0[0], torch.Tensor):
                    k0 = layer0[0]
                    past_len = int(k0.shape[2]) if k0.dim() == 4 else int(k0.shape[-2])

        position_ids = kwargs.get("position_ids", None)
        if past_len > 0:
            input_ids = input_ids[:, -1:]
            # RoPE is computed inside ``Qwen3Model.forward`` via ``_get_position_ids``.
            position_ids = None

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}
        
        logger.debug(f"line 714 past_len: {past_len}")
        logger.debug(f"line 715 input_ids shape: {input_ids.shape}")
        logger.debug(f"line 716 position_ids: {position_ids}")

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "tool_boundaries": tool_boundaries,
                "per_tool_boundaries": per_tool_boundaries,
                "per_tool_unmask_spans": per_tool_unmask_spans,
            }
        )
        return model_inputs
    
    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        """Reorder cache for beam search."""
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(
                    past_state.index_select(0, beam_idx) for past_state in layer_past
                ),
            )
        return reordered_past
