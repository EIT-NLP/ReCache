from typing import Optional, Literal, List
from pydantic import BaseModel, field_validator, Field

from .insertion_rules import *

class IntervalConfig(BaseModel):
    """
    Defines how a window is partitioned.
    Only used when capsule_unit != WINDOW.
    """
    num: Optional[int] = None
    size: Optional[List[int]] = None
    strategy: StrategyInterval = Field(
        default=StrategyInterval.FIXED,
        description="Partitioning/expansion: fixed (equal segments), random (autocompressor-style), or pertool (per-tool compression)."
    )
    mix: Optional[StrategyRandomMix] = None

    @field_validator("num", "size")
    @classmethod
    def at_least_one(cls, v, info):
        # validation deferred to parent config
        return v

    @field_validator("size")
    @classmethod
    def size_required_for_fixed_or_random(cls, v, info):
        strategy = info.data.get("strategy")
        if strategy in {StrategyInterval.FIXED, StrategyInterval.RANDOM} and not v:
            raise ValueError("size must be provided for FIXED or RANDOM interval strategy")
        return v

    @field_validator("mix")
    @classmethod
    def mix_required_for_random(cls, v, info):
        if info.data.get("strategy") == StrategyInterval.RANDOM and v is None:
            raise ValueError("mix is required when strategy='random'")
        return v
    

class InsertConfig(BaseModel):
    """
    Defines where summarization tokens are inserted.
    """
    reference: InsertReference
    rule: InsertRule

    # used only when rule == INDEX
    index: Optional[int] = None

    # used only when rule == STRIDE
    window_stride: Optional[int] = None
    window_stride_mix: Optional[StrategyRandomMix] = None


    # number of summary tokens per insertion point
    count: int = 1

    @field_validator("index")
    @classmethod
    def index_required(cls, v, info):
        if info.data.get("rule") == InsertRule.INDEX and v is None:
            raise ValueError("index is required when rule='index'")
        return v

    @field_validator("window_stride")
    @classmethod
    def stride_required(cls, v, info):
        if info.data.get("rule") == InsertRule.STRIDE and v is None:
            raise ValueError("stride is required when rule='stride'")
        return v

class PositionDesignatedConfig(BaseModel):
    """Tool-list formatting and which substrings keep global visibility (unmask) under per-tool compression."""
    compress_tool_names: bool = Field(
        default=True,
        description="When True, per-tool token spans (for local positions / compression) include the tool name. "
        "When False, only the ``name`` key/value substring is excluded; OpenAI-style wrappers and the comma "
        "after the name stay inside per-tool spans (possibly two spans per tool object).",
    )
    compress_arg_names: bool = Field(
        default=True,
        description="When True, JSON Schema property names under ``parameters.properties`` follow the normal "
        "per-tool compression span. When False, each property-name token span is added as an extra unmask region "
        "(same mechanism as ``compress_tool_names=False`` for tool names).",
    )
    compress_sl_tokens: bool = Field(
        default=True,
        description="When True, tokenizer tokens inside each tool are compressed like other tool tokens. "
        "When False, each token whose id appears in ``salient_tokens_json_path`` (see that file's "
        "``token_id`` / ``global_top_tokens`` entries) is added as a single-token unmask span for that tool.",
    )
    salient_tokens_json_path: Optional[str] = Field(
        default=None,
        description=(
            "JSON file listing salient vocabulary token ids (e.g. ``global_top_tokens`` with ``token_id``). "
            "Used only when ``compress_sl_tokens`` is False. Path may be relative to the repo root or CWD."
        ),
    )
    salient_positions_json_path: Optional[str] = Field(
        default=None,
        description=(
            "Optional JSON (e.g. pooled top-k summary) containing ``rows`` with ``rel_01`` in ``[0,1]``. "
            "Optional ``pool_stage``: ``1`` unmasks only the exact token; ``2`` (default) widens using "
            "``salient_position_window_frac``. Path may be relative to the repo root or CWD."
        ),
    )
    salient_position_window_frac: float = Field(
        default=0.02,
        description=(
            "Half-width (fraction of per-tool token length) around each ``rel_01`` when ``pool_stage`` "
            "is not ``1`` (see ``salient_positions_json_path``)."
        ),
    )
    salient_position_random_seed: Optional[int] = Field(
        default=None,
        description=(
            "When set, ignore ``rel_01`` positions and unmask the same number of tokens per tool "
            "as the attention top-k JSON would (given ``salient_position_window_frac``), chosen "
            "uniformly at random with this seed (plus tool index)."
        ),
    )
    keep_subspan: bool = Field(
        default=True,
        description=(
            "When True and existing_token_position='every_subspan_last_n_tokens', the provided "
            "per-tool subspans are treated as extra unmask regions (subspan tokens remain visible); "
            "when False, subspans are masked like other tool tokens (except capsule keys / other unmask spans)."
        ),
    )
    content_tool_name: bool = Field(
        default=False,
        description=(
            "When True, each tool in the ``<tools>`` JSON is rewritten to a one-field object with only "
            "``name`` (see ``utils.data_conversion.sharegpt.tools_json_keep_names_only``). "
            "Flattened onto the HF model config as ``capsule_designated_content_tool_name``."
        ),
    )
    compress_tool_description: bool = Field(
        default=True,
        description="When True, tool-level description/title under ``function`` stay compressed (unmasked when False).",
    )
    compress_arg_description: bool = Field(
        default=True,
        description=(
            "When True, argument-level description/title fields (``parameters``, "
            "``properties`` values, nested schemas) stay compressed (unmasked when False)."
        ),
    )
    compress_tool_arg_types: bool = Field(
        default=True,
        description="When True, remove argument schema type/items/additionalProperties fields.",
    )
    compress_tool_arg_required: bool = Field(
        default=True,
        description="When True, remove the JSON Schema required list under parameters.",
    )
    compress_tool_arg_constraints: bool = Field(
        default=True,
        description="When True, remove argument schema constraints such as enum/default/ranges/pattern.",
    )
    compress_tool_arg_extra_fields: bool = Field(
        default=True,
        description=(
            "When True, non-core argument schema keys stay compressed. Core keys are "
            "type/items/additionalProperties, description/title, and constraint keys "
            "(enum, default, pattern, …). Extra fields include e.g. ``examples``, "
            "``deprecated``, ``nullable``, ``$ref``, ``anyOf``."
        ),
    )


class ArgsSaliencyConfig(BaseModel):
    """Fine-grained unmask within each tool argument (``parameters.properties`` / Toolbench params).

    Active only when ``saliency`` is True. ``saliency_path`` JSON uses the same pooled
    ``rel_01`` layout as tool-level positions, but each ``rel_01`` is interpreted relative
    to that argument's token span (see ``extract_label_top_attn_pos_to_json --argument_only``).
    """

    saliency: bool = Field(
        default=False,
        description="When True, apply ``saliency_path`` rel_01 unmasking inside each argument span.",
    )
    salience_window_frac: float = Field(
        default=0.005,
        description=(
            "Half-width (fraction of argument token length) around each ``rel_01`` when "
            "``pool_stage`` is not ``1`` (see ``saliency_path``). Ignored when "
            "``salience_window_n`` is set."
        ),
    )
    salience_window_n: Optional[int] = Field(
        default=None,
        description=(
            "When set, ``pool_stage != 1`` unmasks the last N tokens of each argument span "
            "``[te-N, te)`` instead of a fraction-based window around ``rel_01``."
        ),
    )
    saliency_path: Optional[str] = Field(
        default=None,
        description=(
            "JSON with pooled ``rel_01`` rows for arguments (e.g. top20_pos_args_*.json). "
            "Path may be relative to the repo root or CWD."
        ),
    )


class PositionEncodingConfig(BaseModel):
    """
    Handles position encoding and tool-segment behavior.
    - When enable_compression is False, the rest of SparseSummaryConfig is effectively invalidated
      (no capsule expansion); only per-tool position encoding and per-tool-only self-attention apply.
    """
    per_tool_local_positions: bool = Field(
        default=True,
        description="When True, position_ids within each tool segment are 0,1,2,... (encode each tool independently)."
    )
    tool_pack_ablation: Literal["reset", "folding", "hole"] = Field(
        default="hole",
        description=(
            "How to assign RoPE ids inside each tool given packed visibility: "
            "'reset' — masked slots are 0; one running counter for all visible slots in the tool; "
            "'folding' — masked slots repeat the last visible packed id (RoPE 'holds' across gaps); "
            "'hole' — each contiguous visible run restarts at 0 (gaps break the counter)."
        ),
    )
    enable_compression: bool = Field(
        default=True,
        description="When False: no capsule insertion or compression; SparseSummaryConfig insert/token/visibility are unused. "
                    "Only per-tool self-attention isolation and optional per_tool_local_positions apply (same as enable_capsule=False for capsule machinery)."
    )
    tool_can_see_prefix: bool = Field(
        default=False,
        description="When True, tokens inside a tool can attend to the previous system/instruction prefix. When False, tool self-attention is strictly within the tool only."
    )
    per_tool_self_attention: bool = Field(
        default=False,
        description="When True, apply per-tool self-attention isolation in the attention mask (each tool attends only within itself). With enable_compression True this is applied inside the compression path (_generate_block_mask); with enable_compression False the tool-isolation-only path is used."
    )


class VisibilityConfig(BaseModel):
    """
    Controls attention masking involving summary tokens.
    """
    # what information is compressed
    caps_to_raw: VisibilityPolicy = Field(
        default=VisibilityPolicy.LOCAL,
        description="What raw tokens a capsule token can attend to."
    )
    # whether compression affects future decoding
    raw_to_caps: bool = Field(
        default=True,
        description="Whether content tokens can attend to capsule tokens that precede them (compression boundary)."
    )
    # whether compression is chained
    caps_to_caps: bool = Field(
        default=True,
        description="Whether capsule tokens can attend to previous capsule tokens"
    )


class TokenConfig(BaseModel):
    """
    How capsule tokens are represented in vocab / embeddings.
    """
    name: Optional[str] = Field(
        default=None,
        description="The name of the capsule token. Not required for virtual tokens."
    )
    vocab_mode: Literal["new", "reuse", "virtual", "none"] = Field(
        default="virtual",
        description=("The vocabulary mode to use for the capsule token. "
                     "new: add_special_tokens + resize, "
                     "reuse: tie to existing token id, "
                     "virtual: recommended (beacon-style, no tokenizer resize)")
    )
    capsule_num: int = Field(default=1, description="The number of capsule tokens to insert. only work when vocab_mode=new")
    init_from: Literal["eos", "bos", "mean", "reuse"] = Field(
        default="mean",
        description="The initialization method for the capsule token."
    )


class AttentionTopKConfig(BaseModel):
    """
    Config for `existing_token_position="attention_topk_tokens"`.

    The model will:
      1) run a scoring pass to compute accumulated attention scores inside each tool
      2) pick top-k key tokens per tool (k = existing_token_n)
      3) treat those selected tokens as capsule keys for the training/final mask
    """

    visualize_attn_scores: bool = Field(
        default=False,
        description="Whether to save attention-score + selected-mask visualizations."
    )
    visualize_num_samples: int = Field(
        default=1,
        description="How many batch samples to visualize (per forward/scoring run)."
    )
    cache_enabled: bool = Field(
        default=True,
        description="Whether to cache computed capsule indices to disk."
    )
    cache_dir: str = Field(
        default="masks/attention_topk_cache",
        description="Directory to save cached capsule indices for attention-topk."
    )
    scoring_mask: Literal["causal", "pertool"] = Field(
        default="pertool",
        description=(
            "Which attention mask to use during the attention_topk scoring forward: "
            "'causal' matches a minimal causal setup (e.g. capsule_unit='causal', no compression mask); "
            "'pertool' uses the same interval/compression mask as training (e.g. interval + pertool like config_21)."
        ),
    )
    score_source: Literal["backbone", "checkpoint"] = Field(
        default="backbone",
        description=(
            "Where attention scores are collected from. "
            "'backbone' uses the current training model; "
            "'checkpoint' loads a separate model checkpoint for score collection only."
        ),
    )
    score_checkpoint_path: Optional[str] = Field(
        default=None,
        description="Path to external checkpoint used when score_source='checkpoint'.",
    )
    score_config_path: Optional[str] = Field(
        default=None,
        description=(
            "Optional path to an external capsule config json (e.g. configs/models/config_00.json). "
            "Applied only to the scorer model; main training config remains unchanged."
        ),
    )


class CompressionDynamicConfig(BaseModel):
    """
    Optional dynamic selection of which decoder layers and attention heads use the compression mask.

    When ``mode`` is ``static`` (default), ``compression_layers`` / ``compression_heads`` are used
    exactly as fixed lists or ``all``. Other modes pick top-k layers and top-k heads per prefill
    step (cached for subsequent decode steps in the same sequence).

    - ``naive_iter``: first ``topk_layers`` layer indices and first ``topk_heads`` head indices.
    - ``cosine_similarity``: rank layers by cosine similarity of masked-mean hidden states to the
      final layer; rank heads using per-head mean pre-output attention slices at the last layer.
    - ``cross_attention``: rank by summed in-tool attention mass per (layer, head), analogous to
      attention-topk scoring but aggregated per head and per layer.

    If ``topk_layers`` is at least ``num_hidden_layers`` (or ``topk_heads`` at least ``num_attention_heads``),
    that axis is treated as ``all``: no top-k logic runs for that axis (and no probe forward when both axes are ``all``).
    """

    mode: Literal["static", "naive_iter", "cosine_similarity", "cross_attention"] = Field(
        default="static",
        description="How to choose compression layers/heads for each prefill forward.",
    )
    topk_layers: int = Field(
        default=4,
        ge=1,
        description="Number of layers to keep under the compression mask when mode != static. Set to 999 to use all layers.",
    )
    topk_heads: int = Field(
        default=4,
        ge=1,
        description="Number of attention heads to keep under the compression mask when mode != static. Set to 999 to use all heads.",
    )
    score_source: Literal["backbone", "checkpoint"] = Field(
        default="backbone",
        description=(
            "Where layer/head scores are collected from. "
            "'backbone' copies current training weights into a frozen scorer; "
            "'checkpoint' loads a separate model from score_checkpoint_path."
        ),
    )
    score_checkpoint_path: Optional[str] = Field(
        default=None,
        description="Path to an external checkpoint directory (required when score_source='checkpoint').",
    )
    score_config_path: Optional[str] = Field(
        default=None,
        description="Optional capsule config JSON overlay applied only to the scorer model.",
    )
    visualize_attn_scores: bool = Field(
        default=False,
        description=(
            "On prefill (main model only): save (1) layer×head assignment grid, (2) per-head mask for one "
            "compressed layer, (3) for mode=cross_attention a probe score heatmap + marginals showing "
            "which layers/heads were selected vs in-tool attention mass; static/cosine modes show a short "
            "caption in that panel when no probe matrix exists."
        ),
    )
    visualize_num_samples: int = Field(
        default=1,
        ge=1,
        description="Number of batch rows to render for attention score panels.",
    )


class SparseSummaryConfig(BaseModel):
    # ================= Window =================
    window_size: Optional[int] = None

    # ================= Structure =================
    capsule_unit: CapsuleUnit = CapsuleUnit.WINDOW
    interval: Optional[IntervalConfig] = None

    # ================= Capsule token: new vs existing in context =================
    capsule_token_source: CapsuleTokenSource = Field(
        default=CapsuleTokenSource.NEW_TOKEN,
        description="Use a new capsule token (inserted) or an existing token already in the context."
    )
    existing_token_position: ExistingTokenPosition = Field(
        default=ExistingTokenPosition.LAST,
        description=(
            "When capsule_token_source is 'existing_token': which token(s) of each tool to use. "
            "'last_token' = last N tokens (same as last_n_tokens; N = existing_token_n, default 1); "
            "'first_token' = first token; "
            "'last_n_tokens' = last N tokens; 'every_n_tokens' = one token after every N tokens; "
            "'every_subspan_last_n_tokens' = last ``existing_token_n`` tokens of each whole tool (always, same as last_n_tokens) "
            "plus last ``existing_token_subspan_n`` tokens (default: same as existing_token_n) inside each listed subspan; "
            "requires batched ``per_tool_unmask_spans`` for subspan behavior; "
            "'attention_topk_tokens' = top-k keys selected by accumulated attention inside each tool. "
            "N is controlled by existing_token_n."
        )
    )
    existing_token_n: int = Field(
        default=1,
        description=(
            "N for 'last_token' and 'last_n_tokens' (keep last N tokens per tool), "
            "'every_n_tokens' (keep a token after every N tokens within each tool), "
            "'every_subspan_last_n_tokens' (keep last N tokens per whole tool, and optionally different count per subspan via existing_token_subspan_n), "
            "and 'attention_topk_tokens' (top-N selection; N = existing_token_n)."
        )
    )
    existing_token_subspan_n: Optional[int] = Field(
        default=None,
        description=(
            "When existing_token_position is 'every_subspan_last_n_tokens': keep the last this many tokens inside each "
            "listed subspan. If None, defaults to existing_token_n."
        ),
    )

    attention_topk: Optional[AttentionTopKConfig] = Field(
        default=None,
        description="Extra options for attention_topk_tokens (visualization, caching, behavior flags).",
    )

    # ================= Token (only when summary_token_source == "new_token") =================
    token: Optional[TokenConfig] = None

    # ================= Insertion =================
    insert: Optional[InsertConfig] = None

    # ================= Attention =================
    visibility: Optional[VisibilityConfig] = None

    # ================= Advanced =================
    sink_size: Optional[int] = None
    parallel_window: int = 1

    # ================= Per-tool sinks =================
    per_tool_sink_size: int = Field(
        default=0,
        description=(
            "Per-tool attention sinks: keep the first N tokens of EACH tool span always "
            "visible to all causally-valid queries (q_pos >= k_pos), overriding per-tool "
            "isolation, compression, and any other masking. Independent of the global "
            "`sink_size` (which anchors the first N tokens of the whole sequence). "
            "0 disables; useful values are 1-8 to preserve tool grammar opens "
            "(`{\"type\":\"function\",\"function\":{`) so the model can always recognise "
            "tool boundaries during long suffix decoding. Per-tool sink keys are also "
            "preserved through KV pruning so they survive into the decode phase."
        ),
    )

    # ================= Tool-call supervised loss (assistant output) =================
    tool_field_loss: Literal["name", "call", "none"] = Field(
        default="name",
        description=(
            "Assistant tool-call CE target under full context (schema + query + instruction): "
            "`name` = L_name = -log P(tool_name | context), "
            "`call` = L_call = -log P(tool_call | context), or `none`."
        ),
    )
    tool_field_loss_weight: float = Field(
        default=0.0,
        description=(
            "Weight (lambda) for auxiliary next-token CE on ``tool_field_loss`` targets. "
            "0.0 disables. Typical useful values: 1.0-10.0."
        ),
    )
    tool_field_only_loss: bool = Field(
        default=False,
        description=(
            "When True, training uses only the tool-call field CE (see ``tool_field_loss``); "
            "main next-token CE is skipped. Use ``tool_field_loss: none`` for zero loss."
        ),
    )

    # ================= Tool-list visibility (ShareGPT / per-tool unmask) =================
    designated: PositionDesignatedConfig = Field(
        default_factory=PositionDesignatedConfig,
        description="Tool-name / argument-name visibility and optional tools JSON shrinking (see PositionDesignatedConfig).",
    )

    # ================= Per-argument saliency (ShareGPT unmask) =================
    args: Optional[ArgsSaliencyConfig] = Field(
        default=None,
        description="Fine-grained argument unmask from pooled rel_01; used only when ``args.saliency`` is True.",
    )

    # ================= Position / tool segment =================
    position: Optional[PositionEncodingConfig] = Field(
        default_factory=lambda: PositionEncodingConfig(),
        description="Position encoding and compression gate: per_tool_local_positions and enable_compression."
    )

    # ================= Which layers/heads use compression mask =================
    compression_layers: Optional[List[int] | Literal["all"]] = Field(
        default="all",
        description=(
            "Layers that use the compression attention mask: 'all' or a list of layer indices. "
            "Other layers use causal-only. Valid indices: 0 to num_hidden_layers - 1 (e.g. Qwen3-8B has 32 layers, so 0..31)."
        ),
    )
    compression_heads: Optional[List[int] | Literal["all"]] = Field(
        default="all",
        description=(
            "Heads that use compression (within compression layers): 'all' or a list of head indices. "
            "Other heads use causal-only. Valid indices: 0 to num_attention_heads - 1 (e.g. Qwen3-8B has 32 heads, so 0..31)."
        ),
    )
    layerwise_name_arg_keep_layers: Optional[List[int] | Literal["all"]] = Field(
        default=None,
        description=(
            "Fixed layers that keep designated tool-name and argument-name spans unmasked. "
            "When unset, behavior is unchanged and all layers use the configured designated spans. "
            "When set to a list, compression layers not in the list treat unmask spans "
            "(tool names, argument names, salient/top-k spans) as normal tool text. "
            "Existing-token capsule positions such as last-token capsules are not controlled by this setting."
        ),
    )
    layerwise_keep_layers: Optional[List[int] | Literal["all"]] = Field(
        default=None,
        description=(
            "Alias for the layer set that keeps the configured unmask behavior. "
            "Use with layerwise_keep_mode to select the masking technique without "
            "remembering implementation-specific field names."
        ),
    )
    layerwise_keep_mode: Optional[
        Literal[
            "config_11",
            "config11",
            "uncompressed",
            "config_212",
            "config212",
            "config_214",
            "config214",
            "2.1.2",
            "2.1.4",
            "retained_token",
            "retained_mask",
            "existing_token",
            "capsule_token",
            "name_arg",
        ]
    ] = Field(
        default=None,
        description=(
            "Technique used by layerwise_keep_layers. Prefer semantic values: "
            "uncompressed maps to layerwise_uncompressed_layers; retained_token/"
            "existing_token/capsule_token maps to layerwise_retained_token_keep_layers; "
            "name_arg maps to layerwise_name_arg_keep_layers. Config-number aliases "
            "are kept only for compatibility."
        ),
    )
    layerwise_retained_token_keep_layers: Optional[List[int] | Literal["all"]] = Field(
        default=None,
        description=(
            "Fixed layers that keep both existing-token capsules and designated unmask spans. "
            "When set, only these layers (and layerwise_head_keep_heads within them) use the "
            "configured retained-token mask; all other layers/heads use a strict mask without "
            "existing-token capsules or designated unmask spans."
        ),
    )
    layerwise_head_keep_heads: Optional[List[int] | Literal["all"]] = Field(
        default=None,
        description=(
            "Within layerwise_name_arg_keep_layers or layerwise_retained_token_keep_layers, "
            "heads that keep the configured retained-token mask. "
            "Heads not listed use the stricter no-unmask mask instead of causal/full attention. "
            "This is different from compression_heads, whose unlisted heads use causal-only."
        ),
    )
    head_keep_groups: Optional[List[int]] = Field(
        default=None,
        description=(
            "Optional grouped-head shorthand. When layerwise_head_keep_heads is unset, "
            "each group id is expanded by head_keep_group_size into query head ids."
        ),
    )
    head_keep_group_size: Optional[int] = Field(
        default=4,
        description="Number of query heads per grouped-head id for head_keep_groups.",
    )
    layerwise_uncompressed_layers: Optional[List[int] | Literal["all"]] = Field(
        default=None,
        description=(
            "Layers that retain config11-style per-tool isolation without position compression. "
            "Other compression layers use the normal isolation-plus-compression mask."
        ),
    )
    compression_dynamic: Optional[CompressionDynamicConfig] = Field(
        default=None,
        description=(
            "If set with mode other than 'static', overrides fixed compression_layers / compression_heads "
            "each prefill via the selected strategy (see CompressionDynamicConfig). If None or mode=static, "
            "compression_layers and compression_heads behave as before."
        ),
    )

    # ================= Validation =================
    @field_validator("window_size")
    @classmethod
    def validate_window_size(cls, v, info):
        unit = info.data.get("capsule_unit")
        if unit == CapsuleUnit.CAUSAL and v is not None:
            raise ValueError("window_size must be None when capsule_unit == CAUSAL")
        if unit != CapsuleUnit.CAUSAL and v is None:
            raise ValueError("window_size is required when capsule_unit != CAUSAL")
        return v

    @field_validator("interval")
    @classmethod
    def validate_interval(cls, v, info):
        unit = info.data.get("capsule_unit")
        if unit == CapsuleUnit.CAUSAL and v is not None:
            raise ValueError("interval must be None when capsule_unit == CAUSAL")
        if unit != CapsuleUnit.WINDOW and unit != CapsuleUnit.CAUSAL and v is None:
            raise ValueError("interval config required when capsule_unit != WINDOW and != CAUSAL")
        return v

    @field_validator("token")
    @classmethod
    def validate_token(cls, v, info):
        unit = info.data.get("capsule_unit")
        source = info.data.get("capsule_token_source", "new_token")
        if unit == CapsuleUnit.CAUSAL and v is not None:
            raise ValueError("token must be None when capsule_unit == CAUSAL")
        if unit != CapsuleUnit.CAUSAL and source == "new_token" and v is None:
            raise ValueError("token is required when capsule_unit != CAUSAL and capsule_token_source == 'new_token'")
        return v

    @field_validator("existing_token_position")
    @classmethod
    def validate_existing_token_position(cls, v, info):
        source = info.data.get("capsule_token_source", "new_token")
        if source == CapsuleTokenSource.EXISTING_TOKEN.value:
            valid = {e.value for e in ExistingTokenPosition}
            v_str = v.value if isinstance(v, ExistingTokenPosition) else v
            if v_str not in valid:
                raise ValueError(f"existing_token_position must be one of {valid} when capsule_token_source == 'existing_token'")
        return v

    @field_validator("insert")
    @classmethod
    def validate_insert(cls, v, info):
        unit = info.data.get("capsule_unit")
        if unit == CapsuleUnit.CAUSAL and v is not None:
            raise ValueError("insert must be None when capsule_unit == CAUSAL")
        if unit != CapsuleUnit.CAUSAL and v is None:
            raise ValueError("insert is required when capsule_unit != CAUSAL")
        return v

    @field_validator("visibility")
    @classmethod
    def validate_visibility(cls, v, info):
        unit = info.data.get("capsule_unit")
        if unit == CapsuleUnit.CAUSAL and v is not None:
            raise ValueError("visibility must be None when capsule_unit == CAUSAL")
        if unit != CapsuleUnit.CAUSAL and v is None:
            raise ValueError("visibility is required when capsule_unit != CAUSAL")
        return v


"""
Example Configurations:
############# Gist #############
SparseSummaryConfig(
    window_size=2048,
    capsule_unit=CapsuleUnit.WINDOW,
    insert=InsertConfig(
        reference=InsertReference.WINDOW,
        rule=InsertRule.END,
        count=1,
    ),
    visibility=VisibilityConfig(
        summary_to_content=VisibilityPolicy.WINDOW
    ),
)

############# Beacon #############
SparseSummaryConfig(
    window_size=2048,
    capsule_unit=CapsuleUnit.INTERVAL,
    interval=IntervalConfig(
        size=[2, 4, 8, 16, 32], # compression ratio α
        strategy= StrategyInterval.FIXED,
        mix=StrategyRandomMix.STEP_RANDOM
    ),
    insert=InsertConfig(
        reference=InsertReference.INTERVAL,
        rule=InsertRule.END,
        count=1,
    ),
    visibility=VisibilityConfig(
        summary_to_content=VisibilityPolicy.LOCAL
    ),
)

############# Autocompressor #############
SparseSummaryConfig(
    window_size=4096,
    capsule_unit=CapsuleUnit.WINDOW,
    token=TokenConfig(
        init_from="eos",
        vocab_mode="new",
    ),
    interval=IntervalConfig(strategy=StrategyInterval.RANDOM),
    insert=InsertConfig(
        reference=InsertReference.WINDOW,
        rule=InsertRule.STRIDE,
        window_stride=4096,
        window_stride_mix=StrategyRandomMix.STEP_RANDOM,
    ),
    visibility=VisibilityConfig(
        summary_to_content=VisibilityPolicy.LOCAL
    ),
)

"""

