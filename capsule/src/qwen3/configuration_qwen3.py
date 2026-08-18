# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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
"""Qwen3 model configuration"""

from transformers.configuration_utils import PretrainedConfig, layer_type_validation
from transformers.utils import logging


logger = logging.get_logger(__name__)


class Qwen3Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`Qwen3Model`]. It is used to instantiate a
    Qwen3 model according to the specified arguments, defining the model architecture. Instantiating a configuration
    with the defaults will yield a similar configuration to that of
    Qwen3-8B [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.


    Args:
        vocab_size (`int`, *optional*, defaults to 151936):
            Vocabulary size of the Qwen3 model. Defines the number of different tokens that can be represented by the
            `inputs_ids` passed when calling [`Qwen3Model`]
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 22016):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer encoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer in the Transformer encoder.
        num_key_value_heads (`int`, *optional*, defaults to 32):
            This is the number of key_value heads that should be used to implement Grouped Query Attention. If
            `num_key_value_heads=num_attention_heads`, the model will use Multi Head Attention (MHA), if
            `num_key_value_heads=1` the model will use Multi Query Attention (MQA) otherwise GQA is used. When
            converting a multi-head checkpoint to a GQA checkpoint, each group key and value head should be constructed
            by meanpooling all the original heads within that group. For more details, check out [this
            paper](https://huggingface.co/papers/2305.13245). If it is not specified, will default to `32`.
        head_dim (`int`, *optional*, defaults to 128):
            The attention head dimension.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function (function or string) in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 32768):
            The maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            The epsilon used by the rms normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether or not the model should return the last key/values attentions (not used by all models). Only
            relevant if `config.is_decoder=True`.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether the model's input and output word embeddings should be tied.
        rope_parameters (`RopeParameters`, *optional*):
            Dictionary containing the configuration parameters for the RoPE embeddings. The dictionary should contain
            a value for `rope_theta` and optionally parameters used for scaling in case you want to use RoPE
            with longer `max_position_embeddings`.
        attention_bias (`bool`, defaults to `False`, *optional*, defaults to `False`):
            Whether to use a bias in the query, key, value and output projection layers during self-attention.
        use_sliding_window (`bool`, *optional*, defaults to `False`):
            Whether to use sliding window attention.
        sliding_window (`int`, *optional*, defaults to 4096):
            Sliding window attention (SWA) window size. If not specified, will default to `4096`.
        max_window_layers (`int`, *optional*, defaults to 28):
            The number of layers using full attention. The first `max_window_layers` layers will use full attention, while any
            additional layer afterwards will use SWA (Sliding Window Attention).
        layer_types (`list`, *optional*):
            Attention pattern for each layer.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        pad_token_id (`int`, *optional*):
            Padding token id.
        bos_token_id (`int`, *optional*):
            Beginning of stream token id.
        eos_token_id (`int`, *optional*):
            End of stream token id.

    ```python
    >>> from transformers import Qwen3Model, Qwen3Config

    >>> # Initializing a Qwen3 style configuration
    >>> configuration = Qwen3Config()

    >>> # Initializing a model from the Qwen3-8B style configuration
    >>> model = Qwen3Model(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "qwen3"
    keys_to_ignore_at_inference = ["past_key_values"]

    # Default tensor parallel plan for base model `Qwen3`
    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size: int | None = 151936,
        hidden_size: int | None = 4096,
        intermediate_size: int | None = 22016,
        num_hidden_layers: int | None = 32,
        num_attention_heads: int | None = 32,
        num_key_value_heads: int | None = 32,
        head_dim: int | None = 128,
        hidden_act: str | None = "silu",
        max_position_embeddings: int | None = 32768,
        initializer_range: float | None = 0.02,
        rms_norm_eps: int | None = 1e-6,
        use_cache: bool | None = False,
        tie_word_embeddings: bool | None = False,
        attention_bias: bool | None = False,
        use_sliding_window: bool | None = False,
        sliding_window: int | None = 4096,
        max_window_layers: int | None = 28,
        layer_types: list[str] | None = None,
        attention_dropout: float | None = 0.0,
        # customized
        enable_capsule: bool | None = True,
        # global config
        capsule_capsule_unit: str | None = "interval",
        capsule_window_size: int | None = 1024,
        capsule_sink_size: int | None = 0,
        capsule_parallel_window: int | None = 1,
        # Per-tool attention sinks: keep first N tokens of each tool span always visible
        # (causally), and preserve them through KV pruning. Independent of capsule_sink_size.
        capsule_per_tool_sink_size: int | None = 0,
        # Assistant tool-call CE loss: ``name`` | ``call`` | ``none`` (see ``tool_field_loss``).
        capsule_tool_field_loss: str | None = "name",
        capsule_tool_field_loss_weight: float | None = 0.0,
        capsule_tool_field_only_loss: bool | None = False,
        # interval config
        capsule_interval_num: int | None = None,
        capsule_interval_size: list[int] | None = [2,4,8,16,32],
        capsule_interval_strategy: str | None = "fixed",
        capsule_interval_mix: str | None = "step-random",
        # insertion config
        capsule_insert_reference: str | None = "interval",
        capsule_insert_rule: str | None = "interleave",
        capsule_insert_index: int | None = None,
        capsule_insert_window_stride: int | None = 1024,
        capsule_insert_window_stride_mix: str | None = None,
        capsule_insert_count: int | None = 1,
        # token config
        capsule_token_name: str | None = None,
        capsule_token_vocab_mode: str | None = "virtual",
        capsule_token_init_from: str | None = "eos",
        # visibility config
        capsule_visibility_caps_to_raw: str | None = "local",
        capsule_visibility_caps_to_caps: bool | None = True,
        capsule_visibility_raw_to_caps: bool | None = True,
        # summary token: new token (insert) vs existing token in context
        capsule_capsule_token_source: str | None = "new_token",
        capsule_existing_token_position: str | None = "last_token",
        capsule_existing_token_n: int | None = 1,
        capsule_existing_token_subspan_n: int | None = None,
        # attention-topk selection for existing_token mode
        capsule_attention_topk_visualize_attn_scores: bool | None = False,
        capsule_attention_topk_visualize_num_samples: int | None = 1,
        capsule_attention_topk_cache_enabled: bool | None = True,
        capsule_attention_topk_cache_dir: str | None = "capsule/mask/attention_topk_cache",
        capsule_attention_topk_scoring_mask: str | None = "pertool",
        capsule_attention_topk_score_source: str | None = "backbone",
        capsule_attention_topk_score_checkpoint_path: str | None = None,
        capsule_attention_topk_score_config_path: str | None = None,
        # per-tool: when True, position_ids inside each tool segment are 0,1,2,... (encode each tool independently)
        # position sub-config (from SparseSummaryConfig.position)
        capsule_position_per_tool_local_positions: bool | None = None,
        capsule_position_tool_pack_ablation: str | None = None,
        capsule_position_enable_compression: bool | None = None,
        capsule_position_tool_can_see_prefix: bool | None = None,
        # SparseSummaryConfig.designated (flattened as capsule_designated_* on HF config)
        capsule_designated_compress_tool_names: bool | None = None,
        capsule_designated_compress_arg_names: bool | None = None,
        capsule_designated_compress_sl_tokens: bool | None = None,
        capsule_designated_salient_tokens_json_path: str | None = None,
        capsule_designated_salient_positions_json_path: str | None = None,
        capsule_designated_salient_position_window_frac: float | None = None,
        capsule_designated_keep_subspan: bool | None = None,
        capsule_designated_content_tool_name: bool | None = None,
        capsule_designated_compress_tool_description: bool | None = None,
        capsule_designated_compress_arg_description: bool | None = None,
        capsule_designated_compress_tool_arg_types: bool | None = None,
        capsule_designated_compress_tool_arg_required: bool | None = None,
        capsule_designated_compress_tool_arg_constraints: bool | None = None,
        capsule_designated_compress_tool_arg_extra_fields: bool | None = None,
        capsule_position_per_tool_self_attention: bool | None = None,
        # which layers/heads use compression mask (others use causal-only)
        capsule_compression_layers: list | str | None = "all",
        capsule_compression_heads: list | str | None = "all",
        capsule_layerwise_name_arg_keep_layers: list | str | None = None,
        capsule_layerwise_retained_token_keep_layers: list | str | None = None,
        capsule_layerwise_head_keep_heads: list | str | None = None,
        capsule_layerwise_uncompressed_layers: list | str | None = None,
        # dynamic top-k compression layers/heads (see configs.base.base_model.CompressionDynamicConfig)
        capsule_compression_dynamic_mode: str | None = None,
        capsule_compression_dynamic_topk_layers: int | None = None,
        capsule_compression_dynamic_topk_heads: int | None = None,
        capsule_compression_dynamic_score_source: str | None = None,
        capsule_compression_dynamic_score_checkpoint_path: str | None = None,
        capsule_compression_dynamic_score_config_path: str | None = None,
        capsule_compression_dynamic_visualize_attn_scores: bool | None = None,
        capsule_compression_dynamic_visualize_num_samples: int | None = None,
        # TBD       
        beacon_attn: str | None = "full-coverage",
        beacon_param: list[dict] | None = [],
        beacon_attend_prev: bool | None = True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if self.use_sliding_window else None
        self.max_window_layers = max_window_layers

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        self.layer_types = layer_types
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention"
                if self.sliding_window is not None and i >= self.max_window_layers
                else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        layer_type_validation(self.layer_types, self.num_hidden_layers)

        self.enable_capsule = enable_capsule
        # global config
        self.capsule_capsule_unit = capsule_capsule_unit
        self.capsule_window_size = capsule_window_size
        self.capsule_sink_size = capsule_sink_size
        self.capsule_parallel_window = capsule_parallel_window
        self.capsule_per_tool_sink_size = capsule_per_tool_sink_size
        self.capsule_tool_field_loss = capsule_tool_field_loss
        self.capsule_tool_field_loss_weight = capsule_tool_field_loss_weight
        self.capsule_tool_field_only_loss = capsule_tool_field_only_loss

        # interval config
        self.capsule_interval_num = capsule_interval_num
        self.capsule_interval_size = capsule_interval_size
        self.capsule_interval_strategy = capsule_interval_strategy
        self.capsule_interval_mix = capsule_interval_mix

        # insertion config
        self.capsule_insert_reference = capsule_insert_reference
        self.capsule_insert_rule = capsule_insert_rule
        self.capsule_insert_index = capsule_insert_index
        self.capsule_insert_window_stride = capsule_insert_window_stride
        self.capsule_insert_window_stride_mix = capsule_insert_window_stride_mix
        self.capsule_insert_count = capsule_insert_count
        
        # token config
        self.capsule_token_name = capsule_token_name
        self.capsule_token_vocab_mode = capsule_token_vocab_mode
        self.capsule_token_init_from = capsule_token_init_from
        
        # visibility config
        self.capsule_visibility_caps_to_raw = capsule_visibility_caps_to_raw
        self.capsule_visibility_caps_to_caps = capsule_visibility_caps_to_caps
        self.capsule_visibility_raw_to_caps = capsule_visibility_raw_to_caps
        self.capsule_capsule_token_source = capsule_capsule_token_source or "new_token"
        self.capsule_existing_token_position = capsule_existing_token_position or "last_token"
        self.capsule_existing_token_n = capsule_existing_token_n if capsule_existing_token_n is not None else 1
        self.capsule_existing_token_subspan_n = capsule_existing_token_subspan_n
        self.capsule_attention_topk_visualize_attn_scores = (
            capsule_attention_topk_visualize_attn_scores if capsule_attention_topk_visualize_attn_scores is not None else False
        )
        self.capsule_attention_topk_visualize_num_samples = (
            capsule_attention_topk_visualize_num_samples if capsule_attention_topk_visualize_num_samples is not None else 1
        )
        self.capsule_attention_topk_cache_enabled = (
            capsule_attention_topk_cache_enabled if capsule_attention_topk_cache_enabled is not None else True
        )
        self.capsule_attention_topk_cache_dir = (
            capsule_attention_topk_cache_dir if capsule_attention_topk_cache_dir is not None else "capsule/mask/attention_topk_cache"
        )
        self.capsule_attention_topk_scoring_mask = (
            capsule_attention_topk_scoring_mask
            if capsule_attention_topk_scoring_mask is not None
            else "pertool"
        )
        self.capsule_attention_topk_score_source = (
            capsule_attention_topk_score_source
            if capsule_attention_topk_score_source is not None
            else "backbone"
        )
        self.capsule_attention_topk_score_checkpoint_path = capsule_attention_topk_score_checkpoint_path
        self.capsule_attention_topk_score_config_path = capsule_attention_topk_score_config_path
        # Position sub-config (SparseSummaryConfig.position)
        self.capsule_position_per_tool_local_positions = capsule_position_per_tool_local_positions
        self.capsule_position_tool_pack_ablation = (
            str(capsule_position_tool_pack_ablation).lower().strip()
            if capsule_position_tool_pack_ablation is not None
            else "reset"
        )
        self.capsule_position_enable_compression = capsule_position_enable_compression
        self.capsule_position_tool_can_see_prefix = capsule_position_tool_can_see_prefix
        self.capsule_designated_compress_tool_names = capsule_designated_compress_tool_names
        self.capsule_designated_compress_arg_names = capsule_designated_compress_arg_names
        self.capsule_designated_compress_sl_tokens = capsule_designated_compress_sl_tokens
        self.capsule_designated_salient_tokens_json_path = capsule_designated_salient_tokens_json_path
        self.capsule_designated_salient_positions_json_path = capsule_designated_salient_positions_json_path
        self.capsule_designated_salient_position_window_frac = capsule_designated_salient_position_window_frac
        self.capsule_designated_keep_subspan = capsule_designated_keep_subspan
        self.capsule_designated_content_tool_name = capsule_designated_content_tool_name
        self.capsule_designated_compress_tool_description = (
            capsule_designated_compress_tool_description if capsule_designated_compress_tool_description is not None else False
        )
        self.capsule_designated_compress_arg_description = (
            capsule_designated_compress_arg_description if capsule_designated_compress_arg_description is not None else False
        )
        self.capsule_designated_compress_tool_arg_types = (
            capsule_designated_compress_tool_arg_types if capsule_designated_compress_tool_arg_types is not None else False
        )
        self.capsule_designated_compress_tool_arg_required = (
            capsule_designated_compress_tool_arg_required if capsule_designated_compress_tool_arg_required is not None else False
        )
        self.capsule_designated_compress_tool_arg_constraints = (
            capsule_designated_compress_tool_arg_constraints if capsule_designated_compress_tool_arg_constraints is not None else False
        )
        self.capsule_designated_compress_tool_arg_extra_fields = (
            capsule_designated_compress_tool_arg_extra_fields if capsule_designated_compress_tool_arg_extra_fields is not None else False
        )
        self.capsule_position_per_tool_self_attention = capsule_position_per_tool_self_attention
        # Which layers/heads use compression mask; rest use causal-only
        self.capsule_compression_layers = capsule_compression_layers if capsule_compression_layers is not None else "all"
        self.capsule_compression_heads = capsule_compression_heads if capsule_compression_heads is not None else "all"
        self.capsule_layerwise_name_arg_keep_layers = capsule_layerwise_name_arg_keep_layers
        self.capsule_layerwise_retained_token_keep_layers = capsule_layerwise_retained_token_keep_layers
        self.capsule_layerwise_head_keep_heads = capsule_layerwise_head_keep_heads
        self.capsule_layerwise_uncompressed_layers = capsule_layerwise_uncompressed_layers
        _dyn_mode = capsule_compression_dynamic_mode
        self.capsule_compression_dynamic_mode = str(_dyn_mode or "static").lower()
        self.capsule_compression_dynamic_topk_layers = (
            int(capsule_compression_dynamic_topk_layers)
            if capsule_compression_dynamic_topk_layers is not None
            else 4
        )
        self.capsule_compression_dynamic_topk_heads = (
            int(capsule_compression_dynamic_topk_heads)
            if capsule_compression_dynamic_topk_heads is not None
            else 4
        )
        self.capsule_compression_dynamic_score_source = (
            str(capsule_compression_dynamic_score_source or "backbone").lower()
        )
        self.capsule_compression_dynamic_score_checkpoint_path = (
            capsule_compression_dynamic_score_checkpoint_path
        )
        self.capsule_compression_dynamic_score_config_path = (
            capsule_compression_dynamic_score_config_path
        )
        self.capsule_compression_dynamic_visualize_attn_scores = bool(
            capsule_compression_dynamic_visualize_attn_scores
            if capsule_compression_dynamic_visualize_attn_scores is not None
            else False
        )
        self.capsule_compression_dynamic_visualize_num_samples = int(
            capsule_compression_dynamic_visualize_num_samples
            if capsule_compression_dynamic_visualize_num_samples is not None
            else 1
        )
        # TBD
        self.beacon_attn = beacon_attn
        self.beacon_param = beacon_param
        self.beacon_attend_prev = beacon_attend_prev 

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["Qwen3Config"]