from enum import Enum



class CapsuleUnit(str, Enum):
    #============================================#
    # core idea of gist [https://arxiv.org/pdf/2304.08467]
    # also autocompressor [https://arxiv.org/pdf/2305.14788] but with random segmenting and multiple windows
    # insert g tokens at the end of the window (as the entire context)
    # "given a (task, input) pair (t, x),
    # we concatenate t and x with a set of k copies of g in between:(t, g1, . . . , gk, x)"
    #============================================#
    WINDOW = "window"

    #============================================#
    # core idea of beacon [https://arxiv.org/pdf/2401.03462]
    # "given the input context X whose length may exceed the LLM’s context window N,
    # it is first partitioned into chunks of the same size w (e.g., 1024)"
    # "for each chunk Xi, we determine a compression ratio αi (w is evenly divisible by αi).
    # The chunk is further split into fine-grained units of size α.
    # Then a group of ki = w/αi beacon tokens are interleaved with these units."
    #============================================#
    INTERVAL = "interval"
    #============================================#
    # core idea of autocompressor [https://arxiv.org/pdf/2305.14788]
    # similar to becon but with random segmenting
    #============================================#
    DYNAMIC = "dynamic"
    CAUSAL = "causal"


class InsertReference(str, Enum):
    # Reference frame (what it’s relative to)
    WINDOW = "window"
    INTERVAL = "interval"

class InsertRule(str, Enum):
    START = "start"        # beginning of ref unit
    END = "end"            # end of ref unit
    INTERLEAVE = "interleave"  # between ref units
    INDEX = "index"        # absolute index
    STRIDE = "stride"      # every k tokens


class VisibilityPolicy(str, Enum):
    LOCAL = "local"      # same interval only
    WINDOW = "window"    # entire window
    PREFIX = "prefix"    # sink-style (StreamingLLM)


class CapsuleTokenSource(str, Enum):
    """Whether the capsule is a new token or an existing token in the context."""
    NEW_TOKEN = "new_token"
    EXISTING_TOKEN = "existing_token"
    NONE = "none"


class ExistingTokenPosition(str, Enum):
    """Which position in each unit to use when summary_token_source is EXISTING_TOKEN."""
    LAST = "last_token"       # last N tokens of each tool (N = existing_token_n / capsule_existing_token_n, default 1)
    FIRST = "first_token"     # first single token of each tool
    LAST_N = "last_n_tokens"  # last N tokens of each tool (N = existing_token_n)
    EVERY_N = "every_n_tokens"  # one token after every N tokens within each tool (N = existing_token_n)
    EVERY_SUBSPAN = "every_subspan_last_n_tokens"  # tool: last existing_token_n tokens (last_n_tokens semantics); each subspan: last existing_token_subspan_n (default existing_token_n); batched ``per_tool_unmask_spans``
    ATTENTION_TOPK = "attention_topk_tokens"  # top-k keys selected by accumulated attention inside each tool
    NONE = "none"  # do not mark any token as capsule; keeps interval/per-tool mask without last-token compression


class StrategyInterval(str, Enum):
    FIXED = "fixed" # classic beacon (equal segments)
    RANDOM = "random" # autocompressor-style
    PERTOOL = "pertool" # per-tool compression

class StrategyRandomMix(str, Enum):
    INSTANCE_RANDOM = "instance-random"
    WINDOW_RANDOM = "window-random"
    STEP_RANDOM = "step-random"
    SEQUENCE = "sequence"


class VocabMode(str, Enum):
    NEW = "new"
    VIRTUAL = "virtual"
    REUSE = "reuse"
    NONE = "none"