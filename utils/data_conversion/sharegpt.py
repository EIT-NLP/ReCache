"""Data collator for ShareGPT format with tools compression."""

import json
import logging
import math
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Collection, Dict, FrozenSet, List, Optional, Union

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase


logger = logging.getLogger(__name__)
# from loguru import logger
REASONING_PART = "<think>\n\n</think>\n\n"
ASSISTANT_PROMPT = "<|im_start|>assistant\n"


def _merge_half_open_int_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent half-open token intervals ``[a, b)``."""
    if not spans:
        return []
    spans = sorted(spans)
    out: list[tuple[int, int]] = [spans[0]]
    for a, b in spans[1:]:
        la, lb = out[-1]
        if a <= lb:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def _resolve_salient_tokens_json_path(path: str) -> Optional[str]:
    """Return an absolute path to a readable JSON file, or None."""
    if not path or not isinstance(path, str):
        return None
    candidates: list[str] = [path]
    if not os.path.isabs(path):
        candidates.append(os.path.join(os.getcwd(), path))
        _here = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.abspath(os.path.join(_here, "..", ".."))
        candidates.append(os.path.join(repo_root, path))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    logger.warning(f"salient_tokens_json_path not found (tried {candidates})")
    return None


@lru_cache(maxsize=64)
def _load_salient_token_ids_from_resolved_json(resolved_abs_path: str) -> FrozenSet[int]:
    """Load token ids from JSON (``global_top_tokens`` / ``token_ids`` / top-level list)."""
    ids: set[int] = set()
    with open(resolved_abs_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        for x in data:
            if isinstance(x, int):
                ids.add(x)
            elif isinstance(x, dict) and "token_id" in x:
                ids.add(int(x["token_id"]))
    elif isinstance(data, dict):
        for key in ("token_ids", "salient_token_ids", "ids"):
            raw = data.get(key)
            if isinstance(raw, list):
                for x in raw:
                    if isinstance(x, int):
                        ids.add(x)
                    elif isinstance(x, dict) and "token_id" in x:
                        ids.add(int(x["token_id"]))
        rows = data.get("global_top_tokens")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and "token_id" in row:
                    ids.add(int(row["token_id"]))
    return frozenset(ids)


def salient_token_ids_from_json_path(json_path: Optional[str]) -> FrozenSet[int]:
    """Public helper: resolve path and return salient tokenizer token ids (empty if missing)."""
    resolved = _resolve_salient_tokens_json_path(json_path or "")
    if resolved is None:
        return frozenset()
    return _load_salient_token_ids_from_resolved_json(resolved)


def _rows_with_rel01(data: Any) -> list[dict]:
    if isinstance(data, dict):
        rows = data.get("rows")
        if isinstance(rows, list) and rows:
            return [r for r in rows if isinstance(r, dict) and "rel_01" in r]
        for v in data.values():
            if isinstance(v, dict):
                rows = v.get("rows")
                if isinstance(rows, list) and rows:
                    return [r for r in rows if isinstance(r, dict) and "rel_01" in r]
    return []


@lru_cache(maxsize=32)
def _load_rel01_entries_from_resolved_json(resolved_abs_path: str) -> tuple[tuple[float, int], ...]:
    """Each row is ``(rel_01, pool_stage)``. Missing ``pool_stage`` defaults to 2 (windowed)."""
    with open(resolved_abs_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = _rows_with_rel01(data)
    out: list[tuple[float, int]] = []
    for r in rows:
        p = float(r["rel_01"])
        raw_stage = r.get("pool_stage", 2)
        try:
            stage = int(raw_stage)
        except (TypeError, ValueError):
            stage = 2
        out.append((p, stage))
    return tuple(out)


def salient_rel01_entries_from_positions_json_path(json_path: Optional[str]) -> tuple[tuple[float, int], ...]:
    resolved = _resolve_salient_tokens_json_path(json_path or "")
    if resolved is None:
        return ()
    return _load_rel01_entries_from_resolved_json(resolved)


def _argument_rel01_unmask_spans(
    elem_slice: str,
    *,
    elem_base: int,
    t_start: int,
    t_end: int,
    rel_entries: Collection[tuple[float, int]],
    window_frac: float,
    window_n: Optional[int] = None,
    char_to_tok_start,
    char_to_tok_end,
    tok_start_offsets: Optional[list[int]] = None,
    tok_end_offsets: Optional[list[int]] = None,
    special_tokens_count: int = 0,
) -> list[tuple[int, int]]:
    """Pooled ``rel_01`` per argument entry → global token unmask spans inside the tool."""
    if not rel_entries:
        return []
    out: list[tuple[int, int]] = []
    for cs, ce, _arg_name in _argument_entry_char_spans(elem_slice):
        for a_start, a_end in _char_spans_to_token_spans_in_tool(
            [(cs, ce)],
            elem_base=elem_base,
            t_start=t_start,
            t_end=t_end,
            char_to_tok_start=char_to_tok_start,
            char_to_tok_end=char_to_tok_end,
            tok_start_offsets=tok_start_offsets,
            tok_end_offsets=tok_end_offsets,
            special_tokens_count=special_tokens_count,
        ):
            out.extend(
                _rel01_position_unmask_spans(
                    a_start, a_end, rel_entries, window_frac, window_n=window_n
                )
            )
    return _merge_half_open_int_spans(out)


def _rel01_position_unmask_spans(
    t_start: int,
    t_end: int,
    rel_entries: Collection[tuple[float, int]],
    window_frac: float,
    *,
    window_n: Optional[int] = None,
) -> list[tuple[int, int]]:
    """Half-open spans for each ``(p, pool_stage)`` in ``[t_start, t_end)``.

    ``pool_stage == 1``: single-token span at ``p``.
    If ``window_n`` is set, return ``[te-N, te)`` and ignore ``rel_entries``.
    ``pool_stage == 2`` (or any other int): widen by ``window_frac * L`` around ``p``.
    """
    ts, te = int(t_start), int(t_end)
    L = te - ts
    if L <= 0:
        return []
    n_fixed = int(window_n) if window_n is not None else None
    if n_fixed is not None:
        n = max(1, n_fixed)
        lo, hi = max(ts, te - n), te
        return [(lo, hi)] if hi > lo else []
    if not rel_entries:
        return []
    w_default = max(0.0, float(window_frac))
    out: list[tuple[int, int]] = []
    if L == 1:
        return [(ts, te)]
    for raw_p, pool_stage in rel_entries:
        p = max(0.0, min(1.0, float(raw_p)))
        if int(pool_stage) == 1:
            i_c = p * (L - 1)
            lo = ts + int(math.floor(i_c))
            hi = ts + int(math.ceil(i_c))
            if hi <= lo:
                hi = lo + 1
        else:
            half = w_default * L
            i_c = p * (L - 1)
            lo = ts + int(math.floor(i_c - half))
            hi = ts + int(math.ceil(i_c + half))
            if hi <= lo:
                hi = lo + 1
        lo = max(ts, lo)
        hi = min(te, hi)
        if hi > lo:
            out.append((lo, hi))
    return _merge_half_open_int_spans(out)


def _tool_position_unmask_spans(
    t_start: int,
    t_end: int,
    rel_entries: Collection[tuple[float, int]],
    window_frac: float,
    *,
    random_seed: Optional[int] = None,
    tool_idx: int = 0,
    exclude_spans: Optional[Collection[tuple[int, int]]] = None,
) -> list[tuple[int, int]]:
    """Like ``_rel01_position_unmask_spans``, or same merged token count with random indices."""
    ref = _rel01_position_unmask_spans(t_start, t_end, rel_entries, window_frac)
    if random_seed is None or not rel_entries:
        return ref
    ts, te = int(t_start), int(t_end)
    if te <= ts:
        return []
    att_pos = {i for lo, hi in ref for i in range(lo, hi)}
    exclude = {i for lo, hi in (exclude_spans or ()) for i in range(int(lo), int(hi))}
    n_new = len(att_pos - exclude)
    if n_new <= 0:
        return []
    pool = [i for i in range(ts, te) if i not in exclude]
    if not pool:
        return []
    picks = random.Random(int(random_seed) + int(tool_idx)).sample(pool, min(n_new, len(pool)))
    return [(i, i + 1) for i in picks]


def _salient_token_unmask_spans_for_tool(
    t_start: int,
    t_end: int,
    base_ids: list[int],
    special_tokens_count: int,
    salient_ids: Collection[int],
) -> list[tuple[int, int]]:
    """Half-open token spans ``(j, j+1)`` inside ``[t_start, t_end)`` whose id is in ``salient_ids``."""
    if not salient_ids or t_end <= t_start:
        return []
    n_base = len(base_ids)
    out: list[tuple[int, int]] = []
    for j in range(int(t_start), int(t_end)):
        bi = j - int(special_tokens_count)
        if bi < 0 or bi >= n_base:
            continue
        if int(base_ids[bi]) in salient_ids:
            out.append((j, j + 1))
    return out


def normalize_tools_for_sharegpt(tools: Union[str, list, dict, None]) -> str:
    """Match training / eval: ``tools`` must be a JSON string for ``incorporate_tools`` and span logic.

    Parsed datasets often load ``tools`` as a Python ``list``; ``json.dumps`` must match how
    inference builds ``tools_str`` or the ``<tools>...</tools>`` section differs from training.
    """
    if tools is None or tools == "":
        return ""
    if isinstance(tools, str):
        return tools
    return json.dumps(tools, ensure_ascii=False)


def mask_len_tokens_before_reasoning(
    tokenizer: PreTrainedTokenizerBase,
    formatted_assistant_full: str,
    reasoning_part: str = REASONING_PART,
) -> int:
    """Leading token count to mask in labels — prefix before ``reasoning_part`` in *one* encode of the full string.

    ``_format_assistant_message(..., include_reasoning=True)`` builds the header with
    ``apply_chat_template``, which may not match ``len(tokenizer(ASSISTANT_PROMPT))`` when
    taken as tokens of the full assistant string (BPE boundaries).  Masking with a constant
    token length desynchronizes ``prompt_ids + response_ids`` from
    ``tokenize(sharegpt + inference_infix) + tokenize(tail)``.
    """
    if not formatted_assistant_full.strip():
        return 0
    if reasoning_part not in formatted_assistant_full:
        return len(
            tokenizer(ASSISTANT_PROMPT, add_special_tokens=False)["input_ids"]
        )
    cut = formatted_assistant_full.index(reasoning_part)
    enc = tokenizer(
        formatted_assistant_full,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = getattr(enc, "offset_mapping", None)
    if not offsets:
        # Fallback: encode prefix substring (may still disagree with full at boundary; rare)
        return len(
            tokenizer(formatted_assistant_full[:cut], add_special_tokens=False)["input_ids"]
        )
    n = 0
    for s, e in offsets:
        if e <= cut:
            n += 1
        else:
            break
    return n


def assistant_infix_before_reasoning(
    tokenizer: PreTrainedTokenizerBase,
    *,
    role: str = "function",
    dummy_content: str = '{"name":"_","arguments":"{}"}',
    reasoning_part: str = REASONING_PART,
) -> str:
    """String to append after ``sharegpt_prompt`` during inference (before model writes thinking + answer).

    Must match the character prefix of ``_format_assistant_message(..., include_reasoning=True)``
    before ``reasoning_part``, not necessarily the literal :data:`ASSISTANT_PROMPT`.
    """
    full, _ = _format_assistant_message(
        tokenizer,
        dummy_content,
        role,
        include_reasoning=True,
    )
    if reasoning_part not in full:
        return ASSISTANT_PROMPT
    return full[: full.index(reasoning_part)]


# Keep aligned with ``ExistingTokenPosition.EVERY_SUBSPAN`` in ``capsule/configs/base/insertion_rules.py``.
EXISTING_TOKEN_POSITION_EVERY_SUBSPAN_LAST_N = "every_subspan_last_n_tokens"



def _strip_tool_object_to_name_only(obj: Any) -> Optional[Any]:
    """
    Return ``{"name": "<tool_name>"}`` if a name can be read from the object.

    Accepts OpenAI-style ``{"type": "function", "function": {"name": "...", ...}}``
    or a flat ``{"name": "...", ...}``.
    """
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function")
    if isinstance(fn, dict) and "name" in fn:
        return {"name": fn["name"]}
    if "name" in obj:
        return {"name": obj["name"]}
    return None


def tools_json_keep_names_only(tools: str) -> str:
    """
    Parse ``tools`` as JSON and return a JSON array string with each tool reduced to name-only stubs.

    If parsing fails or no recognizable tools are found, returns ``tools`` unchanged.
    """
    if not tools or not str(tools).strip():
        return tools
    s = str(tools).strip()
    try:
        data = json.loads(s)
    except (json.JSONDecodeError, TypeError):
        logger.warning("[tools_json_keep_names_only]: invalid JSON; leaving tools string unchanged")
        return tools

    if isinstance(data, list):
        shrunk = []
        for item in data:
            minimal = _strip_tool_object_to_name_only(item)
            if minimal is not None:
                shrunk.append(minimal)
        if not shrunk:
            return tools
        return json.dumps(shrunk, ensure_ascii=False)

    if isinstance(data, dict):
        minimal = _strip_tool_object_to_name_only(data)
        if minimal is None:
            return tools
        return json.dumps([minimal], ensure_ascii=False)

    return tools


_SCHEMA_CONSTRAINT_KEYS = {
    "enum",
    "const",
    "default",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "uniqueItems",
    "multipleOf",
}


def incorporate_tools(system_text: str, tools: str) -> str:
    if "<tools>" in system_text and "</tools>" in system_text:
        pattern = r"<tools>(?:(?!<tools>).)*?</tools>"
        matches = list(re.finditer(pattern, system_text, flags=re.DOTALL))
        if matches:
            last_match = matches[-1]
            replacement = f"<tools>{tools}</tools>"
            system_text = (
                system_text[:last_match.start()] + 
                replacement + 
                system_text[last_match.end():]
            )
        else:
            replacement = f"<tools>{tools}</tools>"
            last_match = None
            for match in re.finditer(r"<tools>(?:(?!<tools>).)*?</tools>", system_text, flags=re.DOTALL):
                last_match = match
            if last_match:
                system_text = (
                    system_text[:last_match.start()] + 
                    replacement + 
                    system_text[last_match.end():]
                )
    else:
        tools_section = f"<tools>{tools}</tools>"
        system_text = system_text + tools_section
    return system_text

def _get_json_array_element_spans(s: str) -> list[tuple[int, int]]:
    """
    Return character (start, end) spans for each top-level element in a JSON array string.
    Handles nested braces and quoted strings so we don't split on commas inside them.

    Note: spans include the element's leading whitespace/newlines. We also include the
    separating comma *with the preceding element* (when present) so there is no tiny
    "gap" token between consecutive tools (which otherwise can show up as sawteeth in
    attention mask visualizations).
    """
    s = s.strip()
    if not s.startswith("["):
        return []
    spans: list[tuple[int, int]] = []
    depth = 0  # 0 = outside array, 1 = inside array (between elements), 2+ = inside object/array
    i = 0
    in_string = False
    quote_char = None
    escape = False
    elem_start: Optional[int] = None
    n = len(s)
    while i < n:
        c = s[i]
        if escape:
            escape = False
            i += 1
            continue
        if in_string:
            if c == "\\":
                escape = True
            elif c == quote_char:
                in_string = False
            i += 1
            continue
        if c in "\"'":
            in_string = True
            quote_char = c
            i += 1
            continue
        if c == "[" or c == "{":
            if depth == 0 and c == "[":
                i += 1
                elem_start = i
                depth = 1
                continue
            depth += 1
            i += 1
            continue
        if c == "]" or c == "}":
            depth -= 1
            if c == "]" and depth == 0:
                if elem_start is not None and i > elem_start:
                    spans.append((elem_start, i))
                break
            i += 1
            continue
        if depth == 1 and c == ",":
            if elem_start is not None:
                j = i + 1
                while j < n and s[j].isspace():
                    j += 1
                spans.append((elem_start, j))
            i += 1
            # Start next element after the comma + trailing whitespace.
            while i < n and s[i].isspace():
                i += 1
            elem_start = i
            continue
        i += 1
    return spans


_JSON_STRING_CHUNK = r'"(?:[^"\\]|\\.)*"'


def _tool_name_value_char_span(elem: str) -> Optional[tuple[int, int]]:
    """
    Return ``(start, end)`` character offsets in ``elem`` for the substring
    ``"name": "<tool_name>"`` only (no trailing comma or whitespace).

    Used when ``compress_tool_names`` is False: tokens in this span stay outside
    per-tool local segments; preceding ``{"type": "function", "function": {`` and
    following ``, "parameters": ...`` (including the comma after the name) are
    inside compressed per-tool spans.

    Matches OpenAI-style: ``"function": { "name": "...",`` capturing only the name
    key/value, or top-level ``{ "name": "...",``. Returns ``None`` if not found.
    """
    # Nested: only the "name": "<tool>" group, not "function": { ... wrapper
    pat_fn = re.compile(
        r'"function"\s*:\s*\{\s*("name"\s*:\s*' + _JSON_STRING_CHUNK + r")",
        re.DOTALL,
    )
    m = pat_fn.search(elem)
    if m:
        return (m.start(1), m.end(1))
    pat_top = re.compile(
        r"^\s*\{\s*(" + r'"name"\s*:\s*' + _JSON_STRING_CHUNK + r")",
        re.DOTALL,
    )
    m = pat_top.search(elem)
    if m:
        return (m.start(1), m.end(1))
    return None


def _skip_ws(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    return i


def _skip_json_string(s: str, start: int) -> int:
    """``start`` is the index of the opening ``"``; return index after the closing quote."""
    if start >= len(s) or s[start] != '"':
        return start
    i = start + 1
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i + 1
        i += 1
    return n


def _json_value_end(s: str, i: int) -> int:
    """Return index immediately after the JSON value starting at ``i`` (non-ws)."""
    i = _skip_ws(s, i)
    if i >= len(s):
        return i
    c = s[i]
    if c == '"':
        return _skip_json_string(s, i)
    if c == "{":
        depth = 0
        j = i
        n = len(s)
        while j < n:
            if s[j] == '"':
                j = _skip_json_string(s, j)
                continue
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
        return n
    if c == "[":
        depth = 0
        j = i
        n = len(s)
        while j < n:
            if s[j] == '"':
                j = _skip_json_string(s, j)
                continue
            if s[j] == "[":
                depth += 1
            elif s[j] == "]":
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
        return n
    j = i
    n = len(s)
    while j < n and s[j] not in ",}]\r\n\t ":
        j += 1
    return j


def _iter_json_object_string_key_values(s: str, open_brace: int) -> list[tuple[int, int, int, int]]:
    """
    From ``s[open_brace] == '{'``, iterate top-level ``"key": value`` entries.

    Returns list of ``(key_start, key_end, val_start, val_end)`` character spans
    (half-open ``[key_start, key_end)`` includes both quotes of the key string).
    """
    if open_brace < 0 or open_brace >= len(s) or s[open_brace] != "{":
        return []
    out: list[tuple[int, int, int, int]] = []
    i = open_brace + 1
    n = len(s)
    while i < n:
        i = _skip_ws(s, i)
        if i >= n:
            break
        if s[i] == "}":
            break
        if s[i] != '"':
            i += 1
            continue
        key_start = i
        key_end = _skip_json_string(s, i)
        i = _skip_ws(s, key_end)
        if i >= n or s[i] != ":":
            break
        i += 1
        i = _skip_ws(s, i)
        val_start = i
        val_end = _json_value_end(s, i)
        out.append((key_start, key_end, val_start, val_end))
        i = _skip_ws(s, val_end)
        if i < n and s[i] == ",":
            i += 1
            continue
        if i < n and s[i] == "}":
            break
    return out


def _parameters_object_open_brace(elem: str) -> Optional[int]:
    """Return char index of ``{`` opening the tool's ``parameters`` object."""
    m = re.search(r'"parameters"\s*:\s*\{', elem)
    if not m:
        return None
    return m.end() - 1


def _properties_object_open_brace(elem: str) -> Optional[int]:
    """Return char index of ``{`` opening the value of ``properties`` inside ``parameters`` only.

    A global ``"properties": {`` search is unsafe: JSON Schema often nests
    ``"properties": {`` inside parameter values; that must not steal the span
    used for ``parameters.properties`` keys/values.
    """
    p_open = _parameters_object_open_brace(elem)
    if p_open is None:
        return None
    for ks, ke, vs, ve in _iter_json_object_string_key_values(elem, p_open):
        if elem[ks:ke] != '"properties"':
            continue
        j = _skip_ws(elem, vs)
        if j < len(elem) and elem[j] == "{":
            return j
    return None


def _json_schema_properties_key_char_spans(elem: str) -> list[tuple[int, int]]:
    """Spans of each property *name* string (including quotes) under ``parameters.properties``."""
    ob = _properties_object_open_brace(elem)
    if ob is None:
        return []
    return [(ks, ke) for ks, ke, _vs, _ve in _iter_json_object_string_key_values(elem, ob)]


def _json_schema_properties_entry_char_spans(elem: str) -> list[tuple[int, int, str]]:
    """Each property ``\"key\": <value>``; ends at value ``}`` or ``},`` (not the next key)."""
    ob = _properties_object_open_brace(elem)
    if ob is None:
        return []
    out: list[tuple[int, int, str]] = []
    for ks, ke, _vs, ve in _iter_json_object_string_key_values(elem, ob):
        ce = ve
        j = _skip_ws(elem, ve)
        if j < len(elem) and elem[j] == ",":
            ce = j + 1
        out.append((ks, ce, elem[ks:ke]))
    return out


def _toolbench_doc_object_open_brace(elem: str) -> Optional[int]:
    """Return char index of ``{`` opening the Toolbench ``doc`` object."""
    m = re.search(r'"doc"\s*:\s*\{', elem)
    if not m:
        return None
    return m.end() - 1


def _toolbench_doc_name_value_char_span(elem: str) -> Optional[tuple[int, int]]:
    """Toolbench fallback: ``doc.name`` as ``"name": "<tool_name>"`` span."""
    doc_open = _toolbench_doc_object_open_brace(elem)
    if doc_open is None:
        return None
    for ks, ke, vs, ve in _iter_json_object_string_key_values(elem, doc_open):
        if elem[ks:ke] != '"name"':
            continue
        j = _skip_ws(elem, vs)
        if j < len(elem) and elem[j] == '"':
            return (ks, ve)
    return None


def _parameter_object_name_value_char_spans(
    obj_slice: str, *, base_offset: int = 0
) -> list[tuple[int, int]]:
    """Spans of each ``"name"`` string value in a Toolbench parameter object."""
    ob = obj_slice.find("{")
    if ob < 0:
        return []
    out: list[tuple[int, int]] = []
    for ks, ke, vs, ve in _iter_json_object_string_key_values(obj_slice, ob):
        if obj_slice[ks:ke] != '"name"':
            continue
        j = _skip_ws(obj_slice, vs)
        if j < len(obj_slice) and obj_slice[j] == '"':
            out.append((base_offset + vs, base_offset + ve))
        break
    return out


def _toolbench_parameter_list_name_char_spans(elem: str, array_start: int) -> list[tuple[int, int]]:
    """Spans of parameter name strings inside a Toolbench parameter array."""
    arr_text = elem[array_start:]
    if not arr_text.startswith("["):
        return []
    out: list[tuple[int, int]] = []
    for sc_start, sc_end in _get_json_array_element_spans(arr_text):
        out.extend(
            _parameter_object_name_value_char_spans(
                arr_text[sc_start:sc_end],
                base_offset=array_start + sc_start,
            )
        )
    return out


_TOOLBENCH_PARAM_LIST_KEYS = frozenset({'"required_parameters"', '"optional_parameters"'})


def _toolbench_doc_parameter_name_char_spans(elem: str) -> list[tuple[int, int]]:
    """Toolbench fallback: parameter names from list fields or ``doc.parameters`` arrays."""
    doc_open = _toolbench_doc_object_open_brace(elem)
    if doc_open is None:
        return []
    out: list[tuple[int, int]] = []
    for ks, ke, vs, ve in _iter_json_object_string_key_values(elem, doc_open):
        key = elem[ks:ke]
        j = _skip_ws(elem, vs)
        if key in _TOOLBENCH_PARAM_LIST_KEYS or key == '"parameters"':
            if j < len(elem) and elem[j] == "[":
                out.extend(_toolbench_parameter_list_name_char_spans(elem, j))
            elif key == '"parameters"' and j < len(elem) and elem[j] == "{":
                for pks, pke, pvs, pve in _iter_json_object_string_key_values(elem, j):
                    if elem[pks:pke] != '"properties"':
                        continue
                    pj = _skip_ws(elem, pvs)
                    if pj < len(elem) and elem[pj] == "{":
                        out.extend(
                            (ks2, ke2)
                            for ks2, ke2, _vs2, _ve2 in _iter_json_object_string_key_values(
                                elem, pj
                            )
                        )
                    break
    return out


def _toolbench_array_parameter_entry_char_spans(
    arr_text: str, *, base_offset: int = 0
) -> list[tuple[int, int, str]]:
    """Each ``{...}`` in a Toolbench parameter array: ``{`` through ``}`` or ``},`` (not next arg)."""
    i = arr_text.find("[")
    if i < 0:
        return []
    out: list[tuple[int, int, str]] = []
    n = len(arr_text)
    i += 1
    while i < n:
        i = _skip_ws(arr_text, i)
        if i >= n or arr_text[i] == "]":
            break
        if arr_text[i] != "{":
            break
        start = i
        end = _json_value_end(arr_text, i)
        if end <= start:
            break
        ce = end
        j = _skip_ws(arr_text, end)
        if j < n and arr_text[j] == ",":
            ce = j + 1
        out.append(
            (
                base_offset + start,
                base_offset + ce,
                _toolbench_parameter_object_arg_name(arr_text[start:end]),
            )
        )
        i = ce
    return out


def _toolbench_parameter_object_arg_name(obj_slice: str) -> str:
    ob = obj_slice.find("{")
    if ob < 0:
        return ""
    for ks, ke, vs, ve in _iter_json_object_string_key_values(obj_slice, ob):
        if obj_slice[ks:ke] != '"name"':
            continue
        j = _skip_ws(obj_slice, vs)
        if j < len(obj_slice) and obj_slice[j] == '"':
            return obj_slice[vs:ve]
        break
    return ""


def _toolbench_doc_parameter_entry_char_spans(elem: str) -> list[tuple[int, int, str]]:
    """Full Toolbench parameter objects (array elements or ``doc.parameters.properties`` entries)."""
    doc_open = _toolbench_doc_object_open_brace(elem)
    if doc_open is None:
        return []
    out: list[tuple[int, int, str]] = []
    for ks, ke, vs, ve in _iter_json_object_string_key_values(elem, doc_open):
        key = elem[ks:ke]
        j = _skip_ws(elem, vs)
        if key in _TOOLBENCH_PARAM_LIST_KEYS or key == '"parameters"':
            if j < len(elem) and elem[j] == "[":
                out.extend(_toolbench_array_parameter_entry_char_spans(elem[j:], base_offset=j))
            elif key == '"parameters"' and j < len(elem) and elem[j] == "{":
                for pks, pke, pvs, pve in _iter_json_object_string_key_values(elem, j):
                    if elem[pks:pke] != '"properties"':
                        continue
                    pj = _skip_ws(elem, pvs)
                    if pj < len(elem) and elem[pj] == "{":
                        for ks2, ke2, _vs2, ve2 in _iter_json_object_string_key_values(elem, pj):
                            ce = ve2
                            jj = _skip_ws(elem, ve2)
                            if jj < len(elem) and elem[jj] == ",":
                                ce = jj + 1
                            out.append((ks2, ce, elem[ks2:ke2]))
                    break
    return out


def _tool_schema_segment_unmask_char_spans(
    elem: str,
    *,
    compress_tool_description: bool = True,
    compress_arg_description: bool = True,
    compress_tool_arg_types: bool = True,
    compress_tool_arg_required: bool = True,
    compress_tool_arg_constraints: bool = True,
    compress_tool_arg_extra_fields: bool = True,
) -> list[tuple[int, int]]:
    """Char spans to keep unmasked when the matching ``compress_*`` flag is False."""
    if all(
        (
            compress_tool_description,
            compress_arg_description,
            compress_tool_arg_types,
            compress_tool_arg_required,
            compress_tool_arg_constraints,
            compress_tool_arg_extra_fields,
        )
    ):
        return []

    spans: list[tuple[int, int]] = []
    core_keys = {"type", "items", "additionalProperties"} | _SCHEMA_CONSTRAINT_KEYS

    def _collect_schema_fields(s: str, ob: int) -> None:
        for ks, ke, vs, ve in _iter_json_object_string_key_values(s, ob):
            key = s[ks + 1 : ke - 1]
            if not compress_arg_description and key in {"description", "title"}:
                spans.append((ks, ve))
            elif not compress_tool_arg_types and key in {"type", "items", "additionalProperties"}:
                spans.append((ks, ve))
            elif not compress_tool_arg_constraints and key in _SCHEMA_CONSTRAINT_KEYS:
                spans.append((ks, ve))
            elif (
                not compress_tool_arg_extra_fields
                and key not in core_keys
                and key not in {"description", "title"}
            ):
                spans.append((ks, ve))
            j = _skip_ws(s, vs)
            if j >= len(s):
                continue
            if s[j] == "{":
                _collect_schema_fields(s, j)
            elif not compress_tool_arg_types and s[j] == "[" and key == "items":
                i = j + 1
                while i < len(s):
                    i = _skip_ws(s, i)
                    if i >= len(s) or s[i] == "]":
                        break
                    if s[i] == "{":
                        _collect_schema_fields(s, i)
                    i = _json_value_end(s, i)
                    i = _skip_ws(s, i)
                    if i < len(s) and s[i] == ",":
                        i += 1

    def _collect_parameters_fields(s: str, ob: int) -> None:
        for ks, ke, vs, ve in _iter_json_object_string_key_values(s, ob):
            key = s[ks + 1 : ke - 1]
            if not compress_arg_description and key in {"description", "title"}:
                spans.append((ks, ve))
            elif not compress_tool_arg_required and key == "required":
                spans.append((ks, ve))
            elif key == "properties":
                j = _skip_ws(s, vs)
                if j < len(s) and s[j] == "{":
                    for _pks, _pke, pvs, _pve in _iter_json_object_string_key_values(s, j):
                        pj = _skip_ws(s, pvs)
                        if pj < len(s) and s[pj] == "{":
                            _collect_schema_fields(s, pj)

    def _collect_tool_fields(s: str, ob: int) -> None:
        for ks, ke, vs, ve in _iter_json_object_string_key_values(s, ob):
            key = s[ks + 1 : ke - 1]
            if not compress_tool_description and key in {"description", "title"}:
                spans.append((ks, ve))
            elif key == "function":
                j = _skip_ws(s, vs)
                if j < len(s) and s[j] == "{":
                    _collect_tool_fields(s, j)
            elif key == "parameters":
                j = _skip_ws(s, vs)
                if j < len(s) and s[j] == "{":
                    _collect_parameters_fields(s, j)

    top = elem.find("{")
    if top >= 0:
        _collect_tool_fields(elem, top)
    return spans


def _argument_entry_char_spans(elem: str) -> list[tuple[int, int, str]]:
    """OpenAI ``properties`` entries, else Toolbench parameter objects."""
    spans = _json_schema_properties_entry_char_spans(elem)
    if spans:
        return spans
    return _toolbench_doc_parameter_entry_char_spans(elem)


def _map_char_span_to_tool_token_span(
    tokenizer: PreTrainedTokenizerBase,
    tool_ids: list[int],
    cs: int,
    ce: int,
) -> tuple[int, int] | None:
    """Map half-open char span in ``decode(tool_ids)`` to local token ``[lo, hi)`` (strict containment)."""
    if cs >= ce:
        return None
    lo = hi = None
    pos = 0
    for j, tid in enumerate(tool_ids):
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        a, b = pos, pos + len(piece)
        pos = b
        if a >= cs and b <= ce:
            if lo is None:
                lo = j
            hi = j + 1
    if lo is None or hi is None or hi <= lo:
        return None
    return lo, hi


def _char_spans_to_token_spans_in_slice(
    char_spans: list[tuple[int, int]],
    *,
    offset_mapping: list[tuple[int, int]],
    abs_offset: int,
) -> list[tuple[int, int]]:
    """Map half-open char spans to absolute token ``[start, end)`` (tokens fully inside span)."""
    out: list[tuple[int, int]] = []
    for cs, ce in char_spans:
        if cs >= ce:
            continue
        lo = hi = None
        for j, (a, b) in enumerate(offset_mapping):
            if a >= cs and b <= ce:
                if lo is None:
                    lo = j
                hi = j + 1
        if lo is not None and hi is not None and hi > lo:
            out.append((abs_offset + lo, abs_offset + hi))
    return out


def resolve_argument_entry_token_spans(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: list[int] | torch.Tensor,
    per_tool_boundaries: list,
) -> list[list[dict[str, Any]]]:
    """
    Per tool, list of argument entries with absolute token span and ``arg_name``.

    Char spans: full ``\"key\": <value>`` (OpenAI) or whole parameter object (Toolbench).
    """
    if isinstance(token_ids, torch.Tensor):
        ids = token_ids.detach().cpu().tolist()
    else:
        ids = list(token_ids)
    seq_len = len(ids)
    by_tool: list[list[dict[str, Any]]] = []

    for t_start, t_end in per_tool_boundaries:
        if not isinstance(t_start, (int, float)) or not isinstance(t_end, (int, float)):
            by_tool.append([])
            continue
        t_start, t_end = int(t_start), int(t_end)
        if t_start < 0 or t_end <= t_start or t_start >= seq_len:
            by_tool.append([])
            continue
        t_end = min(t_end, seq_len)
        tool_ids = ids[t_start:t_end]
        elem = tokenizer.decode(tool_ids, skip_special_tokens=False)

        entries: list[dict[str, Any]] = []
        for cs, ce, arg_name in _argument_entry_char_spans(elem):
            mapped = _map_char_span_to_tool_token_span(tokenizer, tool_ids, cs, ce)
            if mapped is None:
                continue
            a0, a1 = mapped
            entries.append(
                {
                    "span": [t_start + a0, t_start + a1],
                    "arg_name": arg_name,
                    "span_char": elem[cs:ce],
                }
            )
        by_tool.append(entries)
    return by_tool


def _json_schema_properties_value_char_spans(elem: str) -> list[tuple[int, int]]:
    """Locate each top-level JSON value under ``parameters.properties`` in one tool object slice.

    **Input:** ``elem`` is the raw substring of a single tool JSON object (from the ``<tools>`` array).

    **Output:** A list of half-open character intervals ``(val_start, val_end)`` **relative to
    ``elem``** (0-based indices into ``elem``). Each interval is the full serialized value of one
    property—object, array, string (including quotes), number, boolean, or ``null``—as returned by
    the JSON scanner starting at the ``"properties"`` object's ``{``.

    Empty list if there is no ``"properties": { ... }`` pattern or no parseable entries. Used only
    when ``existing_token_position`` is ``every_subspan_last_n_tokens`` to build token subspans
    (see ``find_individual_tool_boundaries``). For other layouts, extend that call site instead.
    """
    ob = _properties_object_open_brace(elem)
    if ob is None:
        return []
    return [(vs, ve) for _ks, _ke, vs, ve in _iter_json_object_string_key_values(elem, ob)]


def _char_spans_to_token_spans_in_tool(
    char_spans: list[tuple[int, int]],
    *,
    elem_base: int,
    t_start: int,
    t_end: int,
    char_to_tok_start,
    char_to_tok_end,
    tok_start_offsets: Optional[list[int]] = None,
    tok_end_offsets: Optional[list[int]] = None,
    special_tokens_count: int = 0,
) -> list[tuple[int, int]]:
    """Absolute-char spans ``(elem_base + ns, elem_base + ne)`` → token ``[start,end)`` clipped to the tool.

    When ``offset_mapping`` is available (``tok_*`` lists), map by **set overlap** between the
    half-open char interval ``[abs_ns, abs_ne)`` and each token's ``[start, end)`` from the
    tokenizer, instead of pairing ``char_to_tok_start(ns)`` with ``char_to_tok_end(ne)``. The
    pointwise helpers can pick a token whose end is past ``abs_ns`` while its start is already
    at or past ``abs_ne`` (no actual character overlap), which mis-associates adjacent JSON
    fields separated by commas with the wrong token span.
    """
    out: list[tuple[int, int]] = []
    use_overlap = (
        tok_start_offsets is not None
        and tok_end_offsets is not None
        and len(tok_start_offsets) == len(tok_end_offsets)
        and len(tok_start_offsets) > 0
    )
    n_tok = len(tok_start_offsets) if use_overlap else 0
    if use_overlap:
        import bisect

    for ns, ne in char_spans:
        abs_ns = elem_base + ns
        abs_ne = elem_base + ne
        if abs_ns >= abs_ne:
            continue

        if use_overlap:
            j = bisect.bisect_left(tok_start_offsets, abs_ns)
            if (
                j < n_tok
                and tok_start_offsets[j] == abs_ns
                and tok_end_offsets[j] > abs_ns
                and tok_start_offsets[j] < abs_ne
            ):
                lo = j
            else:
                lo = bisect.bisect_right(tok_end_offsets, abs_ns)
                while lo < n_tok and (
                    tok_start_offsets[lo] >= abs_ne or tok_end_offsets[lo] <= abs_ns
                ):
                    lo += 1
            hi = bisect.bisect_left(tok_start_offsets, abs_ne)
            while hi > lo and tok_end_offsets[hi - 1] <= abs_ns:
                hi -= 1
            if lo >= hi:
                continue
            a = lo + special_tokens_count
            b = hi + special_tokens_count
        else:
            a = char_to_tok_start(abs_ns)
            b = char_to_tok_end(abs_ne)

        a = max(a, t_start)
        b = min(b, t_end)
        if b > a:
            out.append((a, b))
    return out


def find_tool_boundaries(
    tokenizer: PreTrainedTokenizerBase,
    full_text: str,
    formatted_parts: Optional[list[str]] = None,
    system: Optional[str] = None,
    tools: Optional[str] = None
    ) -> tuple[int, int]:
    tools_start_idx = -1
    tools_end_idx = -1
    if not tools:
        return tools_start_idx, tools_end_idx
    tools_start_matches = list(re.finditer(r"<tools>", full_text))
    tools_end_matches = list(re.finditer(r"</tools>", full_text))
    
    if tools_start_matches and tools_end_matches:
        tools_start_match = tools_start_matches[-1]
        tools_end_match = None
        for end_match in tools_end_matches:
            if end_match.start() > tools_start_match.start():
                tools_end_match = end_match
                break
            
        if tools_end_match:
            tools_start_char = tools_start_match.start()
            tools_end_char = tools_end_match.end()            
            text_before_tools = full_text[:tools_start_char]
            text_until_tools_end = full_text[:tools_end_char]
                
            # Tokenize to get positions
            tokens_before = tokenizer(text_before_tools, add_special_tokens=False)["input_ids"]
            tokens_until_end = tokenizer(text_until_tools_end, add_special_tokens=False)["input_ids"]
            
            if formatted_parts and system:
                system_tokens = tokenizer(formatted_parts[0], add_special_tokens=True)["input_ids"]
                special_tokens_count = len(system_tokens) - len(tokenizer(formatted_parts[0], add_special_tokens=False)["input_ids"])
            else:
                special_tokens_count = 0
                
            tools_start_idx = len(tokens_before) + special_tokens_count
            tools_end_idx = len(tokens_until_end) + special_tokens_count
                
            logger.debug(f"Found tool list boundaries (last occurrence): start={tools_start_idx}, end={tools_end_idx}")
    else:
        logger.warning("Tools provided but <tools> or </tools> tags not found in formatted text")
    return tools_start_idx, tools_end_idx


def find_individual_tool_boundaries(
    tokenizer: PreTrainedTokenizerBase,
    full_text: str,
    formatted_parts: Optional[list[str]] = None,
    system: Optional[str] = None,
    tools: Optional[str] = None,
    compress_tool_names: bool = True,
    compress_arg_names: bool = True,
    compress_tool_description: bool = True,
    compress_arg_description: bool = True,
    compress_tool_arg_types: bool = True,
    compress_tool_arg_required: bool = True,
    compress_tool_arg_constraints: bool = True,
    compress_tool_arg_extra_fields: bool = True,
    compress_sl_tokens: bool = True,
    salient_tokens_json_path: Optional[str] = None,
    salient_positions_json_path: Optional[str] = None,
    salient_position_window_frac: float = 0.02,
    salient_position_random_seed: Optional[int] = None,
    args_saliency: bool = False,
    args_saliency_path: Optional[str] = None,
    args_salience_window_frac: float = 0.02,
    args_salience_window_n: Optional[int] = None,
    existing_token_position: Optional[str] = None,
) -> tuple[
    int,
    int,
    list[tuple[int, int]],
    list[list[tuple[int, int]]],
    list[list[tuple[int, int]]],
]:
    """
    Return ``(tools_start_idx, tools_end_idx, per_tool, unmask_spans, per_tool_subspans)``.

    There is always **one** ``per_tool`` entry per logical JSON tool object,
    covering the **full** element span.

    ``unmask_spans[t]`` is a list of token half-open intervals ``(u_start, u_end)``
    excluded from compression / isolation / local-position encoding (tool
    ``name`` field, JSON Schema property names, and other schema segments when
    the matching ``compress_*`` flag is False, plus optionally individual
    tokenizer tokens whose ids appear in the salient JSON when
    ``compress_sl_tokens`` is False).  An empty list means nothing to unmask for
    that tool.

    When ``salient_positions_json_path`` is set (e.g. pooled ``rel_01`` rows), each row
    maps ``p in [0,1]`` to index ``p * (L-1)`` within the tool span (length ``L``).
    If ``pool_stage`` is ``1``, only that token is unmasked; if ``2`` (default when omitted),
    widen by ``salient_position_window_frac * L``.

    When ``args_saliency`` is True, ``args_saliency_path`` rows apply the same mapping inside
    each argument entry span (``rel_01`` relative to that argument, not the whole tool).

    ``per_tool_subspans[t]`` lists disjoint in-tool token intervals **only when**
    ``existing_token_position == "every_subspan_last_n_tokens"`` (then the model keeps the last
    ``n`` tokens inside each subspan, ``n`` = ``existing_token_n``). Otherwise each entry is
    ``[]``. Subspans default to JSON Schema ``parameters.properties`` values; adjust the guarded
    block below for other layouts. Forward batch key: ``per_tool_unmask_spans``.
    """
    tools_start_idx = -1
    tools_end_idx = -1
    per_tool: list[tuple[int, int]] = []
    unmask_spans: list[list[tuple[int, int]]] = []
    per_tool_subspans: list[list[tuple[int, int]]] = []
    _empty = (tools_start_idx, tools_end_idx, per_tool, unmask_spans, per_tool_subspans)
    if not tools:
        return _empty

    tools_start_matches = list(re.finditer(r"<tools>", full_text))
    tools_end_matches = list(re.finditer(r"</tools>", full_text))
    if not tools_start_matches or not tools_end_matches:
        return _empty

    tools_start_match = tools_start_matches[-1]
    tools_end_match = None
    for em in tools_end_matches:
        if em.start() > tools_start_match.start():
            tools_end_match = em
            break
    if not tools_end_match:
        return _empty

    tools_start_char = tools_start_match.start()
    tools_end_char = tools_end_match.end()
    # We want tool/per-tool boundaries to EXCLUDE the outer list brackets: start after the first '['
    # and end before the last ']'. However, JSON element parsing requires a well-formed JSON array,
    # so we parse on the bracket-wrapped substring and then map spans back to absolute offsets.
    tools_region_start = tools_start_match.end()
    tools_region_end = tools_end_match.start()
    open_bracket = full_text.find("[", tools_region_start, tools_region_end)
    close_bracket = full_text.rfind("]", tools_region_start, tools_region_end)
    if open_bracket < 0 or close_bracket < 0 or close_bracket <= open_bracket:
        return _empty
    # Absolute char span of the JSON array, including brackets.
    tools_array_start = open_bracket
    tools_array_end = close_bracket + 1  # exclusive
    tools_array_text = full_text[tools_array_start:tools_array_end]
    # Absolute char span of the tools content *inside* brackets.
    content_start = open_bracket + 1
    content_end = close_bracket
    tools_content = full_text[content_start:content_end]
    logger.debug(f"line 641 tools_content: {tools_content}")

    # Tokenize to get overall boundaries
    text_before_tools = full_text[:tools_start_char]
    tokens_before = tokenizer(text_before_tools, add_special_tokens=False)["input_ids"]
    if formatted_parts and system:
        system_tokens = tokenizer(formatted_parts[0], add_special_tokens=True)["input_ids"]
        special_tokens_count = len(system_tokens) - len(tokenizer(formatted_parts[0], add_special_tokens=False)["input_ids"])
    else:
        special_tokens_count = 0

    # Character-offset -> token-index mapping.
    #
    # Prefer offset mappings (Fast tokenizers): stable + O(1) queries after one tokenize.
    # Fallback (Slow tokenizers): re-tokenize prefix; correct for most tokenizers but O(n^2).
    tok_start_offsets = None
    tok_end_offsets = None
    try:
        enc_full = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = enc_full.get("offset_mapping", None)
        if offsets is not None:
            tok_start_offsets = [int(s) for (s, _e) in offsets]
            tok_end_offsets = [int(e) for (_s, e) in offsets]
    except Exception as e:
        logger.warning(f"Error getting token offsets: {e}")
        tok_start_offsets = None
        tok_end_offsets = None

    def _char_to_tok_start(char_pos: int) -> int:
        """
        Map absolute char position to the first token that *covers* (overlaps) char_pos.

        Using token *start* offsets is fragile with tokenizers that merge leading
        whitespace/newlines into the following token (token start < char_pos but token
        still spans across char_pos). We instead use token *end* offsets: the first token
        with end_offset > char_pos is the token that contains/overlaps char_pos.
        """
        if tok_end_offsets is not None:
            import bisect
            n = bisect.bisect_right(tok_end_offsets, int(char_pos))
            return n + special_tokens_count
        return len(tokenizer(full_text[:char_pos], add_special_tokens=False)["input_ids"]) + special_tokens_count

    def _char_to_tok_end(char_pos: int) -> int:
        """
        Map absolute char position to the token index right after the last token that
        ends at/before char_pos (i.e. tokens fully contained in full_text[:char_pos]).

        Important: using token *start* offsets can accidentally include a token that
        starts before char_pos but spans across it (common when tokenizers merge
        punctuation like ']' into the preceding token). Using token *end* offsets
        avoids including any token that overlaps char_pos.
        """
        if tok_end_offsets is not None:
            import bisect
            n = bisect.bisect_right(tok_end_offsets, int(char_pos))
            return n + special_tokens_count
        return len(tokenizer(full_text[:char_pos], add_special_tokens=False)["input_ids"]) + special_tokens_count

    # Overall tool list boundaries: exclude outer '[' and ']'.
    tools_start_idx = _char_to_tok_start(content_start)
    tools_end_idx = _char_to_tok_end(content_end)

    base_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    salient_ids: FrozenSet[int] = frozenset()
    if not compress_sl_tokens:
        salient_ids = salient_token_ids_from_json_path(salient_tokens_json_path)
    rel01_entries = (
        salient_rel01_entries_from_positions_json_path(salient_positions_json_path)
        if salient_positions_json_path
        else ()
    )
    args_rel01_entries = (
        salient_rel01_entries_from_positions_json_path(args_saliency_path)
        if args_saliency and args_saliency_path
        else ()
    )

    # Per-tool character spans within tools_content
    try:
        spans_char = _get_json_array_element_spans(tools_array_text)
    except Exception as e:
        logger.warning(f"element parsing error: {e}")
        spans_char = []
    if not spans_char:
        per_tool = [(tools_start_idx, tools_end_idx)] if tools_start_idx >= 0 and tools_end_idx >= 0 else []
        unmask_spans = []
        per_tool_subspans = [[] for _ in per_tool]
        for t0, t1 in per_tool:
            sl = _salient_token_unmask_spans_for_tool(
                t0, t1, base_ids, special_tokens_count, salient_ids
            )
            pos_sp = _tool_position_unmask_spans(
                t0,
                t1,
                rel01_entries,
                salient_position_window_frac,
                random_seed=salient_position_random_seed,
                exclude_spans=sl,
            )
            unmask_spans.append(_merge_half_open_int_spans(list(sl) + pos_sp))
        logger.debug(
            f"find_individual_tool_boundaries fallback single segment tools=[{tools_start_idx},{tools_end_idx}) "
            f"compress_tool_names={compress_tool_names} compress_arg_names={compress_arg_names} "
            f"compress_sl_tokens={compress_sl_tokens} (no JSON element spans)"
        )
        return tools_start_idx, tools_end_idx, per_tool, unmask_spans, per_tool_subspans

    logger.debug(
        f"find_individual_tool_boundaries tools=[{tools_start_idx},{tools_end_idx}) n_parsed_tools={len(spans_char)} "
        f"compress_tool_names={compress_tool_names} compress_arg_names={compress_arg_names} "
        f"compress_sl_tokens={compress_sl_tokens} special_tokens_count={special_tokens_count} "
        f"n_salient_ids={len(salient_ids)}"
    )
    # Debug helper: decode token spans back to text.
    n_base = len(base_ids)

    def _decode_tok_span(ta: int, tb: int, *, max_chars: int = 800) -> str:
        lo = max(0, min(n_base, int(ta) - special_tokens_count))
        hi = max(0, min(n_base, int(tb) - special_tokens_count))
        if hi < lo:
            lo, hi = hi, lo
        ids_slice = base_ids[lo:hi]
        try:
            dec = tokenizer.decode(ids_slice, skip_special_tokens=False)
        except Exception:
            dec = "<decode error>"
        if max_chars is not None and isinstance(dec, str) and len(dec) > max_chars:
            dec = dec[:max_chars] + "…<truncated>"
        return dec

    decoded = _decode_tok_span(tools_start_idx, tools_end_idx)
    logger.debug(
        f"[find_individual_tool_boundaries] tools_span tok[{tools_start_idx}:{tools_end_idx}) decoded={decoded}"
    )

    per_tool = []
    unmask_spans = []
    per_tool_subspans = []
    for i, (sc_start, sc_end) in enumerate(spans_char):
        # spans_char are offsets within tools_array_text (which includes the leading '['),
        # so map them back to absolute offsets in full_text.
        elem_base = tools_array_start + sc_start
        elem_end_abs = tools_array_start + sc_end
        elem_slice = full_text[elem_base:elem_end_abs]

        # Always one per_tool entry = full element span
        t_start = _char_to_tok_start(elem_base)
        t_end = _char_to_tok_end(elem_end_abs)
        t_start = max(t_start, tools_start_idx)
        t_end = min(t_end, tools_end_idx)
        if t_end <= t_start:
            continue

        # Ensure the first/last tool cover the full tools list brackets.
        if i == 0:
            t_start = tools_start_idx
        if i == len(spans_char) - 1:
            t_end = tools_end_idx

        if i == 0 and logger.isEnabledFor(logging.DEBUG):
            decoded = _decode_tok_span(t_start, t_end)
            logger.debug(
                f"[find_individual_tool_boundaries] first_tool_span tok[{t_start}:{t_end}) decoded={decoded}"
            )

        unmask_char: list[tuple[int, int]] = []
        if not compress_tool_names:
            nv = _tool_name_value_char_span(elem_slice)
            if nv is None:
                nv = _toolbench_doc_name_value_char_span(elem_slice)
            if nv is not None:
                unmask_char.append(nv)
        if not compress_arg_names:
            nv = _json_schema_properties_key_char_spans(elem_slice)
            if not nv:
                nv = _toolbench_doc_parameter_name_char_spans(elem_slice)
            logger.debug(f"json_schema_properties_key_char_spans: {nv}")
            if nv:
                unmask_char.extend(nv)
        unmask_char.extend(
            _tool_schema_segment_unmask_char_spans(
                elem_slice,
                compress_tool_description=compress_tool_description,
                compress_arg_description=compress_arg_description,
                compress_tool_arg_types=compress_tool_arg_types,
                compress_tool_arg_required=compress_tool_arg_required,
                compress_tool_arg_constraints=compress_tool_arg_constraints,
                compress_tool_arg_extra_fields=compress_tool_arg_extra_fields,
            )
        )
        tool_unmask = _char_spans_to_token_spans_in_tool(
            unmask_char,
            elem_base=elem_base,
            t_start=t_start,
            t_end=t_end,
            char_to_tok_start=_char_to_tok_start,
            char_to_tok_end=_char_to_tok_end,
            tok_start_offsets=tok_start_offsets,
            tok_end_offsets=tok_end_offsets,
            special_tokens_count=special_tokens_count,
        )
        sl_spans = _salient_token_unmask_spans_for_tool(
            t_start, t_end, base_ids, special_tokens_count, salient_ids
        )
        pos_sp = _tool_position_unmask_spans(
            t_start,
            t_end,
            rel01_entries,
            salient_position_window_frac,
            random_seed=salient_position_random_seed,
            tool_idx=i,
            exclude_spans=list(tool_unmask) + sl_spans,
        )
        arg_pos_sp: list[tuple[int, int]] = []
        if args_rel01_entries:
            arg_pos_sp = _argument_rel01_unmask_spans(
                elem_slice,
                elem_base=elem_base,
                t_start=t_start,
                t_end=t_end,
                rel_entries=args_rel01_entries,
                window_frac=args_salience_window_frac,
                window_n=args_salience_window_n,
                char_to_tok_start=_char_to_tok_start,
                char_to_tok_end=_char_to_tok_end,
                tok_start_offsets=tok_start_offsets,
                tok_end_offsets=tok_end_offsets,
                special_tokens_count=special_tokens_count,
            )
        tool_unmask = _merge_half_open_int_spans(
            list(tool_unmask) + sl_spans + pos_sp + arg_pos_sp
        )
        if tool_unmask:
            kept_substrings = [
                _decode_tok_span(a, b, max_chars=400) for a, b in tool_unmask
            ]
            logger.debug(
                f"[find_individual_tool_boundaries] tool={i} kept_unmasked_substrings={kept_substrings}"
            )

        sub_tok = []

        per_tool.append((t_start, t_end))
        unmask_spans.append(tool_unmask)
        per_tool_subspans.append(sub_tok)
        logger.debug(
            f"find_individual_tool_boundaries tool={i} span=[{t_start},{t_end}) n_unmask={len(tool_unmask)} n_subspans={len(sub_tok)} "
            f"compress_tool_names={compress_tool_names} compress_arg_names={compress_arg_names} "
            f"compress_sl_tokens={compress_sl_tokens}"
        )
    return tools_start_idx, tools_end_idx, per_tool, unmask_spans, per_tool_subspans



def _format_assistant_message(
    tokenizer: PreTrainedTokenizerBase,
    content: str,
    role: str,
    include_reasoning: bool = False,
) -> tuple[str, str]:
    """
    Format assistant or function call message with optional reasoning.
    This is the single source of truth for formatting - used by both
    apply_chat_template_sharegpt and __call__ method.
    
    Args:
        tokenizer: Tokenizer to use
        content: Message content
        role: Role type ("assistant" or "function")
        include_reasoning: Whether to include reasoning tags
    
    Returns:
        Tuple of (full_formatted_text, content_only_text) where:
        - full_formatted_text: Complete formatted message with prompt/reasoning
        - content_only_text: Just the content part (for labels, without prompt/reasoning)
    """
    is_function = (role == "function")
    
    if is_function:
        # Format function call content
        try:
            # Try to parse and format as JSON for better readability
            func_call_dict = json.loads(content)
            
            # If "arguments" is a string, try to parse it as JSON
            if "arguments" in func_call_dict and isinstance(func_call_dict["arguments"], str):
                try:
                    arguments_dict = json.loads(func_call_dict["arguments"])
                    func_call_dict["arguments"] = arguments_dict
                except (json.JSONDecodeError, TypeError):
                    # If arguments is not valid JSON, keep it as string
                    pass
            
            formatted_json = json.dumps(func_call_dict, ensure_ascii=False, indent=2)
            tool_call_content = f"<tool_call>{formatted_json}</tool_call>"
            # logger.debug(f"[TEMPLATE] Formatted JSON: {tool_call_content}")
        except (json.JSONDecodeError, TypeError):
            # If content is not valid JSON, use as-is
            tool_call_content = f"<tool_call>{content}</tool_call>"
            # logger.debug(f"[TEMPLATE] Fallback: {tool_call_content}")
        content_only = tool_call_content + "<|im_end|>\n"
        
        if include_reasoning:        
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                messages_prompt = [{"role": "assistant", "content": ""}]
                assistant_prompt = tokenizer.apply_chat_template(
                    messages_prompt, tokenize=False, add_generation_prompt=True
                )
                if "\n" in assistant_prompt:
                    assistant_prompt = assistant_prompt.split("\n", 1)[0] + "\n"
                full_formatted = assistant_prompt + REASONING_PART + content_only
            else:
                full_formatted = f"<|im_start|>assistant{REASONING_PART}{content_only}"
        else:
            # Without reasoning - try JSON format first, then fallback
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                try:
                    tool_call = parse_function_call_to_tool_call(content)
                    if tool_call:
                        messages = [{"role": "assistant", "content": "", "tool_calls": [tool_call]}]
                    else:
                        messages = [{"role": "assistant", "content": tool_call_content}]
                    
                    full_formatted = tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=False
                    )
                    messages_no_content = [{"role": "assistant", "content": ""}]
                    assistant_prompt_only = tokenizer.apply_chat_template(
                        messages_no_content, tokenize=False, add_generation_prompt=False
                    )
                    if assistant_prompt_only in full_formatted:
                        content_only = full_formatted.replace(assistant_prompt_only, "", 1)
                except Exception as e:
                    logger.warning(f"[TEMPLATE] Error formatting function call: {e}, using fallback")
                    full_formatted = f"<|im_start|>assistant{content_only}"
            else:
                full_formatted = f"<|im_start|>assistant{content_only}"
    else:
        # Format assistant message
        content_only = content + "<|im_end|>\n"
        if include_reasoning:
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                messages_prompt = [{"role": "assistant", "content": ""}]
                assistant_prompt = tokenizer.apply_chat_template(
                    messages_prompt, tokenize=False, add_generation_prompt=True
                )
                if "\n" in assistant_prompt:
                    assistant_prompt = assistant_prompt.split("\n", 1)[0] + "\n"
                full_formatted = assistant_prompt + REASONING_PART + content_only           
            else:
                full_formatted = f"<|im_start|>assistant{REASONING_PART}{content_only}"
        else:
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                messages = [{"role": "assistant", "content": content}]
                full_formatted = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
                # Extract content by removing assistant prompt
                messages_no_content = [{"role": "assistant", "content": ""}]
                assistant_prompt_only = tokenizer.apply_chat_template(
                    messages_no_content, tokenize=False, add_generation_prompt=False
                )
                if assistant_prompt_only in full_formatted:
                    content_only = full_formatted.replace(assistant_prompt_only, "", 1)
            else:
                full_formatted = f"<|im_start|>assistant{content_only}"
    
    return full_formatted, content_only


def parse_function_call_to_tool_call(content: str) -> dict:
    """
    Parse function call content string into tool_call format for chat templates.
    
    Args:
        content: JSON string like '{"name": "add", "arguments": "{\\"a\\": 2000, \\"b\\": 400}"}'
    
    Returns:
        Tool call dict in format: {"type": "function", "function": {"name": "...", "arguments": "..."}}
        Returns empty dict if parsing fails.
    """
    try:
        func_call = json.loads(content)
        if isinstance(func_call, dict) and "name" in func_call and "arguments" in func_call:
            return {
                "type": "function",
                "function": {
                    "name": func_call["name"],
                    "arguments": func_call["arguments"]  # Keep as JSON string
                }
            }
    except (json.JSONDecodeError, TypeError, KeyError):
        pass
    return {}


def apply_chat_template_sharegpt(
    tokenizer: PreTrainedTokenizerBase,
    conversations: list,
    system: str = "",
    tools: str = "",
    include_reasoning: bool = False,
    compress_tool_names: bool = True,
    compress_arg_names: bool = True,
    compress_sl_tokens: bool = True,
    salient_tokens_json_path: Optional[str] = None,
    salient_positions_json_path: Optional[str] = None,
    salient_position_window_frac: float = 0.02,
    salient_position_random_seed: Optional[int] = None,
    args_saliency: bool = False,
    args_saliency_path: Optional[str] = None,
    args_salience_window_frac: float = 0.02,
    args_salience_window_n: Optional[int] = None,
    content_tool_name: bool = False,
    compress_tool_description: bool = False,
    compress_arg_description: bool = False,
    compress_tool_arg_types: bool = False,
    compress_tool_arg_required: bool = False,
    compress_tool_arg_constraints: bool = False,
    compress_tool_arg_extra_fields: bool = False,
    existing_token_position: Optional[str] = None,
) -> tuple[
    str,
    int,
    int,
    list[tuple[int, int]],
    list[list[tuple[int, int]]],
    list[list[tuple[int, int]]],
]:
    """
    Apply chat template similar to LLaMA-Factory format.
    Returns: (formatted_text, tools_start_idx, tools_end_idx,
              per_tool_boundaries, unmask_spans, per_tool_subspans).

    ``compress_tool_description`` / ``compress_arg_description`` / ``compress_tool_arg_*`` control which schema
    segments stay unmasked (see ``find_individual_tool_boundaries``).
    When ``content_tool_name`` is True, it takes precedence and rewrites to name-only
    stubs; ``compress_tool_names`` / ``compress_arg_names`` are then treated as True.

    ``compress_sl_tokens`` / ``salient_tokens_json_path`` control optional unmasking of
    individual tokenizer ids listed in the salient JSON (see ``find_individual_tool_boundaries``).

    ``salient_positions_json_path`` (optional): ``rows`` with ``rel_01`` and optional
    ``pool_stage`` (``1`` = exact token; ``2`` or omitted = use ``salient_position_window_frac``).

    ``args_saliency`` / ``args_saliency_path``: when enabled, same rel_01 mapping inside each
    argument entry (see ``ArgsSaliencyConfig``).

    ``existing_token_position`` should match the model's ``capsule_existing_token_position``.
    Token subspans (last tuple element) are computed only for ``every_subspan_last_n_tokens``.
    """
    if tools and not isinstance(tools, str):
        tools = normalize_tools_for_sharegpt(tools)
    if content_tool_name and tools:
        tools = tools_json_keep_names_only(tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False))
        compress_tool_names = True
        compress_arg_names = True

    # Map role names
    role_mapping = {
        "system": "system",
        "human": "user",
        "gpt": "assistant",
        "function_call": "function",
        "observation": "observation",
    }
    
    formatted_parts = []
    
    # Format system message with tools
    formatted_system = ""
    if system or tools:
        system_text = system if system else ""
        
        # Find where to insert tools in system message
        if tools:
            system_text = incorporate_tools(system_text, tools)
    
        if system_text:
            # Use chat template format similar to LLaMA-Factory
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                # Try to use the tokenizer's chat template
                messages = [{"role": "system", "content": system_text}]
                formatted_system = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            else:
                # Fallback to simple format
                formatted_system = f"<|im_start|>system\n{system_text}<|im_end|>\n"
            formatted_parts.append(formatted_system)
    
    # Format conversations
    for msg in conversations:
        role = role_mapping.get(msg.get("from", ""), msg.get("role"))
        content = msg.get("value", "") or msg.get("content", "")
        if role == "system":
            if formatted_system:
                continue
            formatted_msg = f"<|im_start|>system\n{content}<|im_end|>\n"
            formatted_parts.append(formatted_msg)
        
        elif role == "user":
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                messages = [{"role": "user", "content": content}]
                formatted_msg = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            else:
                formatted_msg = f"<|im_start|>user\n{content}<|im_end|>\n"
            formatted_parts.append(formatted_msg)
        elif role == "assistant":
            # Use shared formatting function
            formatted_msg, _ = _format_assistant_message(
                tokenizer, content, "assistant", include_reasoning
            )
            formatted_parts.append(formatted_msg)
        elif role == "function":
            # Use shared formatting function
            formatted_msg, _ = _format_assistant_message(
                tokenizer, content, "function", include_reasoning
            )
            formatted_parts.append(formatted_msg)
        elif role == "observation":
            # observation role - this is a tool result
            # Format as tool/system message
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                # Try to format as tool message if supported
                try:
                    messages = [{"role": "tool", "content": content}]
                    formatted_msg = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False
                    )
                except:
                    # Fallback to system message format
                    formatted_msg = f"<|im_start|>system<tool_response>{content}</tool_response><|im_end|>\n"
            else:
                formatted_msg = f"<|im_start|>system<tool_response>{content}</tool_response><|im_end|>\n"
            formatted_parts.append(formatted_msg)
    
    full_text = "".join(formatted_parts)
    
    # find tool boundaries in the formatted text
    tools_start_idx, tools_end_idx, per_tool_boundaries, unmask_spans, per_tool_subspans = find_individual_tool_boundaries(
        tokenizer=tokenizer,
        full_text=full_text,
        formatted_parts=formatted_parts,
        system=system,
        tools=tools,
        compress_tool_names=compress_tool_names,
        compress_arg_names=compress_arg_names,
        compress_tool_description=compress_tool_description,
        compress_arg_description=compress_arg_description,
        compress_tool_arg_types=compress_tool_arg_types,
        compress_tool_arg_required=compress_tool_arg_required,
        compress_tool_arg_constraints=compress_tool_arg_constraints,
        compress_tool_arg_extra_fields=compress_tool_arg_extra_fields,
        compress_sl_tokens=compress_sl_tokens,
        salient_tokens_json_path=salient_tokens_json_path,
        salient_positions_json_path=salient_positions_json_path,
        salient_position_window_frac=salient_position_window_frac,
        salient_position_random_seed=salient_position_random_seed,
        args_saliency=args_saliency,
        args_saliency_path=args_saliency_path,
        args_salience_window_frac=args_salience_window_frac,
        args_salience_window_n=args_salience_window_n,
        existing_token_position=existing_token_position,
    )

    return (
        full_text,
        tools_start_idx,
        tools_end_idx,
        per_tool_boundaries,
        unmask_spans,
        per_tool_subspans,
    )


def _pad_spans_to_tensor(
    spans_list: list[list[tuple[int, int]]],
    batch_size: int,
) -> Optional[torch.Tensor]:
    """Pad a list-of-list-of-(start,end) spans to ``[batch_size, max_items, 2]`` tensor."""
    max_items = max((len(s) for s in spans_list), default=0) if spans_list else 0
    if max_items == 0:
        return None
    padded = []
    for spans in spans_list:
        row = list(spans) + [(-1, -1)] * (max_items - len(spans))
        padded.append(row[:max_items])
    while len(padded) < batch_size:
        padded.append([(-1, -1)] * max_items)
    return torch.tensor(padded[:batch_size], dtype=torch.long)


def _pad_per_tool_unmask_spans(
    batch_rows: list[list[list[tuple[int, int]]]],
    batch_size: int,
) -> Optional[torch.Tensor]:
    """``batch_rows[b][t]`` = list of (start, end) unmask spans for tool ``t`` -> ``[B, T, S, 2]``."""
    if not batch_rows:
        return None
    max_tools = max((len(r) for r in batch_rows), default=0)
    max_spans = 0
    for r in batch_rows:
        for tool_spans in r:
            max_spans = max(max_spans, len(tool_spans))
    if max_tools == 0:
        max_tools = 1
    if max_spans == 0:
        max_spans = 1
    out = torch.full((batch_size, max_tools, max_spans, 2), -1, dtype=torch.long)
    for b, row in enumerate(batch_rows[:batch_size]):
        for t, tool_spans in enumerate(row[:max_tools]):
            for s, span in enumerate((tool_spans or [])[:max_spans]):
                if len(span) >= 2:
                    out[b, t, s, 0] = int(span[0])
                    out[b, t, s, 1] = int(span[1])
    return out


def _shift_tool_token_indices_for_left_pad(
    pad_deltas: list[int],
    tool_boundaries: Optional[torch.Tensor],
    per_tool_boundaries: Optional[torch.Tensor],
    per_tool_unmask_spans: Optional[torch.Tensor],
) -> tuple[
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Add per-row left-padding delta to non-negative token indices (in-place on clones)."""

    def _shift(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None or not isinstance(t, torch.Tensor):
            return t
        out = t.clone()
        for b, d in enumerate(pad_deltas):
            if b >= out.shape[0] or d <= 0:
                continue
            row = out[b]
            m = row >= 0
            out[b] = torch.where(m, row + d, row)
        return out

    return (
        _shift(tool_boundaries),
        _shift(per_tool_boundaries),
        _shift(per_tool_unmask_spans),
    )

@dataclass
class ShareGPTDataCollator:
    """Data collator for ShareGPT format with tools compression (decoder-only models)."""

    tokenizer: PreTrainedTokenizerBase
    max_length: Optional[int] = None
    max_length_human: Optional[int] = None
    label_pad_token_id: int = -100
    return_tensors: str = "pt"
    pad_token: int = 0
    print_examples: bool = False
    compress_tool_names: bool = True
    compress_arg_names: bool = True
    compress_sl_tokens: bool = True
    salient_tokens_json_path: Optional[str] = None
    salient_positions_json_path: Optional[str] = None
    salient_position_window_frac: float = 0.02
    salient_position_random_seed: Optional[int] = None
    args_saliency: bool = False
    args_saliency_path: Optional[str] = None
    args_salience_window_frac: float = 0.02
    args_salience_window_n: Optional[int] = None
    content_tool_name: bool = False
    compress_tool_description: bool = False
    compress_arg_description: bool = False
    compress_tool_arg_types: bool = False
    compress_tool_arg_required: bool = False
    compress_tool_arg_constraints: bool = False
    compress_tool_arg_extra_fields: bool = False
    existing_token_position: Optional[str] = None

    def __post_init__(self):
        if self.max_length_human is None:
            self.max_length_human = self.max_length

    def print_data_example(self, input_ids: list[int], labels: list[int]) -> None:
        """Print data example with input_ids, labels, and label id-to-string mapping."""
        if not self.print_examples:
            return
        valid_labels = list(filter(lambda x: x != self.label_pad_token_id, labels))
        logger.info(f"input_ids:\n{input_ids}")
        logger.info(f"inputs:\n{self.tokenizer.decode(input_ids, skip_special_tokens=False)}")
        logger.info(f"label_ids:\n{labels}")
        logger.info(f"labels:\n{self.tokenizer.decode(valid_labels, skip_special_tokens=False)}")
        # Print id-to-string mapping for valid labels
        if valid_labels:
            label_tokens = self.tokenizer.convert_ids_to_tokens(valid_labels)
            logger.info("label_id_to_string_mapping:\n")
            # Create table-like format
            table_rows = []
            for idx, (token_id, token_str) in enumerate(zip(valid_labels, label_tokens)):
                table_rows.append(f"  [{idx:4d}] {token_id:6d} -> {repr(token_str)}")
            logger.info("\n".join(table_rows))
        else:
            logger.warning(f"No valid labels found (all {len(labels)} labels are {self.label_pad_token_id})")

    def __call__(self, batch, return_tensors=None):
        if any("human" in instance.get("split", "") for instance in batch):
            max_length = self.max_length_human
        else:
            max_length = self.max_length

        if return_tensors is None:
            return_tensors = self.return_tensors

        model_inputs = defaultdict(list)
        
        for instance in batch:
            conversations = instance.get("conversations", [])
            system = instance.get("system", "")
            tools = instance.get("tools", "")
            
            if not conversations:
                logger.warning("Skipping instance with no conversations")
                continue
            
            # Process all turns together in one example (like LLaMA-Factory)
            # Build input_ids and labels by concatenating all turns
            all_input_ids = []
            all_labels = []
            
            # Step 1: Encode all messages similar to LLaMA-Factory's _encode
            # Turn 0: prefix + system + tools + message
            # Turn t > 0: just message
            encoded_messages = []
            formatted_messages: list[str] = []

            for i, msg in enumerate(conversations):
                role = msg.get("from", "")
                content = msg.get("value", "")
                
                if not content:
                    logger.warning(f"Message {i} has empty content, encoding as empty")
                    # Append empty list to maintain alignment with conversations
                    encoded_messages.append([])
                    formatted_messages.append("")
                    continue
                
                # Build the messages list for this specific message
                if i == 0:
                    # Track tool boundaries for the final sequence
                    final_tools_start = -1
                    final_tools_end = -1
                    final_per_tool_boundaries: list[tuple[int, int]] = []
                    final_unmask_spans: list[list[tuple[int, int]]] = []
                    final_per_tool_subspans: list[list[tuple[int, int]]] = []
                    final_segment_boundaries: list[tuple[int, int]] = []
                    # First message: include system + tools
                    (
                        formatted_text,
                        tools_start_idx,
                        tools_end_idx,
                        per_tool_boundaries,
                        unmask_spans,
                        per_tool_subspans,
                    ) = apply_chat_template_sharegpt(
                        self.tokenizer,
                        [msg],  # Just this message
                        system=system,
                        tools=tools,
                        compress_tool_names=self.compress_tool_names,
                        compress_arg_names=self.compress_arg_names,
                        compress_sl_tokens=self.compress_sl_tokens,
                        salient_tokens_json_path=self.salient_tokens_json_path,
                        salient_positions_json_path=self.salient_positions_json_path,
                        salient_position_window_frac=self.salient_position_window_frac,
                        salient_position_random_seed=self.salient_position_random_seed,
                        args_saliency=self.args_saliency,
                        args_saliency_path=self.args_saliency_path,
                        args_salience_window_frac=self.args_salience_window_frac,
                        args_salience_window_n=self.args_salience_window_n,
                        content_tool_name=self.content_tool_name,
                        compress_tool_description=self.compress_tool_description,
                        compress_arg_description=self.compress_arg_description,
                        compress_tool_arg_types=self.compress_tool_arg_types,
                        compress_tool_arg_required=self.compress_tool_arg_required,
                        compress_tool_arg_constraints=self.compress_tool_arg_constraints,
                        compress_tool_arg_extra_fields=self.compress_tool_arg_extra_fields,
                        existing_token_position=self.existing_token_position,
                    )
                    # Add special tokens for first message
                    message_ids = self.tokenizer(formatted_text, add_special_tokens=True)["input_ids"]
                    formatted_messages.append(formatted_text)

                    # Tool boundaries returned by apply_chat_template_sharegpt() are already aligned
                    # to the tokenization regime used in this collator (they account for any special
                    # tokens implicitly added by the tokenizer when applicable). Do NOT shift again,
                    # otherwise tool spans drift and tool-name unmask spans no longer line up.
                    if tools_start_idx >= 0 and tools_end_idx >= 0:
                        final_tools_start = tools_start_idx
                        final_tools_end = tools_end_idx
                    final_per_tool_boundaries.extend(list(per_tool_boundaries))
                    final_unmask_spans.extend(list(unmask_spans))
                    final_per_tool_subspans.extend(list(per_tool_subspans))
                else:
                    # Subsequent messages: no system/tools
                    # entire input for each intermediate role, response parts should be masked
                    formatted_text, _, _, _, _, _ = apply_chat_template_sharegpt(
                        self.tokenizer,
                        [msg],
                        system="",
                        tools="",
                        include_reasoning=True,  # Reasoning included in input
                        existing_token_position=self.existing_token_position,
                    )
                    # No special tokens for subsequent messages
                    message_ids = self.tokenizer(formatted_text, add_special_tokens=False)["input_ids"]
                    formatted_messages.append(formatted_text)

                encoded_messages.append(message_ids)
            
            # Step 2: Build pairs of (prompt, response) for training
            # Iterate through encoded messages and pair user/observation with assistant responses
            prev_end = 0
            for i in range(len(conversations)):
                msg = conversations[i]
                role = msg.get("from", "")
                
                # Only create training examples for assistant responses (function_call or gpt)
                if role in ("function_call", "gpt"):
                    prompt_ids = []
                    for j in range(prev_end,i):
                        prompt_ids.extend(encoded_messages[j])
                    prev_end = i+1


                    content = msg.get("value", "")
                    
                    # Use the already-encoded message which includes reasoning (from line 412)
                    # encoded_messages[i] already has reasoning included
                    response_ids = encoded_messages[i]
                    
                    # Extract content-only for labels (without reasoning, without prompt)
                    role_for_format = "function" if role == "function_call" else "assistant"
                    _, content_only = _format_assistant_message(
                        self.tokenizer,
                        content,
                        role_for_format,
                        include_reasoning=False,
                    )

                    # Tokenize content-only (without reasoning) for labels
                    label_ids = self.tokenizer(content_only, add_special_tokens=False)["input_ids"]
                    
                    if not response_ids:
                        logger.warning(f"Skipping turn {i} with empty response")
                        continue

                    fmt = formatted_messages[i]
                    ap_len = mask_len_tokens_before_reasoning(self.tokenizer, fmt)
                    ap_len = min(ap_len, len(response_ids))
                    fallback = len(
                        self.tokenizer(ASSISTANT_PROMPT, add_special_tokens=False)["input_ids"]
                    )
                    if ap_len == 0:
                        logger.warning(f"Skipping turn {i} with empty assistant prompt")
                        ap_len = min(fallback, len(response_ids))

                    labels_response = (
                        [self.label_pad_token_id] * ap_len + response_ids[ap_len:]
                    )

                    all_input_ids.extend(prompt_ids + response_ids)
                    all_labels.extend([self.label_pad_token_id] * len(prompt_ids) + labels_response)
            
            # Check if we have any valid turns
            if len(all_input_ids) == 0:
                logger.warning("Skipping instance with no valid turns")
                continue
            
            # Truncate if needed (adjust tool boundaries if truncated)
            if len(all_input_ids) > max_length:
                to_trim = len(all_input_ids) - max_length
                trim_threshold = len(all_input_ids) - to_trim
                # Adjust tool boundaries if they're in the truncated region
                if final_tools_end > trim_threshold:
                    final_tools_start = -1
                    final_tools_end = -1
                    final_per_tool_boundaries = []
                    final_unmask_spans = []
                    final_per_tool_subspans = []
                else:
                    # Drop any per-tool segment that extends past the trim
                    keep = [(i, s, e) for i, (s, e) in enumerate(final_per_tool_boundaries) if e <= trim_threshold]
                    final_per_tool_boundaries = [(s, e) for _, s, e in keep]
                    final_unmask_spans = [final_unmask_spans[i] for i, _, _ in keep]
                    final_per_tool_subspans = [
                        final_per_tool_subspans[i] for i, _, _ in keep
                    ]
                all_input_ids = all_input_ids[:-to_trim]
                all_labels = all_labels[:-to_trim]
                logger.warning(
                    f"Truncating source from {max_length + to_trim} to {max_length} tokens"
                )
            
            model_inputs["input_ids"].append(all_input_ids)
            model_inputs["labels"].append(all_labels)
            
            # Store tool boundaries for this instance (will be batched later)
            if "tool_boundaries" not in model_inputs:
                model_inputs["tool_boundaries"] = []
            model_inputs["tool_boundaries"].append([final_tools_start, final_tools_end])
            if "per_tool_boundaries" not in model_inputs:
                model_inputs["per_tool_boundaries"] = []
            model_inputs["per_tool_boundaries"].append(final_per_tool_boundaries)
            if "per_tool_unmask_spans" not in model_inputs:
                model_inputs["per_tool_unmask_spans"] = []
            model_inputs["per_tool_unmask_spans"].append(final_unmask_spans)
        
        # Check if we have any examples after processing
        if not model_inputs["input_ids"]:
            logger.warning("All examples in batch were skipped! Creating dummy batch.")
            # Return a minimal valid batch to avoid errors
            # Use a single pad token as a dummy example (will be ignored in loss calculation)
            dummy_input = [self.tokenizer.pad_token_id]
            dummy_completion = [self.tokenizer.eos_token_id]  # At least one token for completion
            model_inputs = {
                "input_ids": [dummy_input + dummy_completion],
                "labels": [self.label_pad_token_id] * len(dummy_input) + dummy_completion,
            }
            # Process the dummy batch through the same pipeline
            for key, value in model_inputs.items():
                if key == "labels":
                    pad_token_id = self.label_pad_token_id
                else:
                    pad_token_id = self.tokenizer.pad_token_id
                value_tensors = [torch.tensor(v[::-1], dtype=torch.long) for v in value]
                model_inputs[key] = torch.fliplr(
                    pad_sequence(
                        value_tensors,
                        batch_first=True,
                        padding_value=pad_token_id,
                    )
                )
            return model_inputs
        
        # Left-pad inputs, convert to tensor
        # Handle tool_boundaries, per_tool_boundaries, per_tool_unmask_spans separately
        tool_boundaries_list = model_inputs.pop("tool_boundaries", None)
        per_tool_boundaries_list = model_inputs.pop("per_tool_boundaries", None)
        unmask_spans_list = model_inputs.pop("per_tool_unmask_spans", None)
        seq_lens_pre_pad = [len(x) for x in model_inputs["input_ids"]]
        for key, value in model_inputs.items():
            if key == "labels":
                pad_token_id = self.label_pad_token_id
            else:
                pad_token_id = self.tokenizer.pad_token_id
            value_tensors = [torch.tensor(v[::-1]) for v in value]
            model_inputs[key] = torch.fliplr(
                pad_sequence(
                    value_tensors,
                    batch_first=True,
                    padding_value=pad_token_id,
                )
            )
        
        # Convert tool_boundaries to tensor [batch_size, 2]
        batch_size = model_inputs["input_ids"].shape[0]
        padded_len = int(model_inputs["input_ids"].shape[1])
        pad_deltas = [max(0, padded_len - int(L)) for L in seq_lens_pre_pad]
        while len(pad_deltas) < batch_size:
            pad_deltas.append(0)

        if tool_boundaries_list is not None:
            while len(tool_boundaries_list) < batch_size:
                tool_boundaries_list.append([-1, -1])
            tool_boundaries_tensor = torch.tensor(tool_boundaries_list[:batch_size], dtype=torch.long)
            model_inputs["tool_boundaries"] = tool_boundaries_tensor

        # Convert per_tool_boundaries to [batch_size, max_tools, 2]
        if per_tool_boundaries_list is not None:
            model_inputs["per_tool_boundaries"] = _pad_spans_to_tensor(per_tool_boundaries_list, batch_size)
        if unmask_spans_list is not None:
            model_inputs["per_tool_unmask_spans"] = _pad_per_tool_unmask_spans(unmask_spans_list, batch_size)

        # Boundaries were computed in unpadded token coordinates; left padding moves content right.
        tb, ptb, ums = _shift_tool_token_indices_for_left_pad(
            pad_deltas,
            model_inputs.get("tool_boundaries"),
            model_inputs.get("per_tool_boundaries"),
            model_inputs.get("per_tool_unmask_spans"),
        )
        if tb is not None:
            model_inputs["tool_boundaries"] = tb
        if ptb is not None:
            model_inputs["per_tool_boundaries"] = ptb
        if ums is not None:
            model_inputs["per_tool_unmask_spans"] = ums
        tool_boundaries_tensor = model_inputs.get("tool_boundaries")
        
        # Ensure input_ids is 2D
        if model_inputs["input_ids"].dim() == 0:
            # Handle scalar case
            model_inputs["input_ids"] = model_inputs["input_ids"].unsqueeze(0).unsqueeze(0)
        elif model_inputs["input_ids"].dim() == 1:
            # Handle 1D case - add batch dimension
            model_inputs["input_ids"] = model_inputs["input_ids"].unsqueeze(0)

        # Ensure all values are tensors (not None or other types)
        final_model_inputs = {}
        for key, value in model_inputs.items():
            if isinstance(value, torch.Tensor):
                final_model_inputs[key] = value
            elif value is None:
                logger.warning(f"Skipping None value for key {key}")
            else:
                logger.warning(f"Key {key} is not a tensor: {type(value)}, value: {value}")
                # Try to convert to tensor if it's a list
                if isinstance(value, list):
                    try:
                        final_model_inputs[key] = torch.tensor(value, dtype=torch.long)
                    except Exception as e:
                        logger.error(f"Failed to convert {key} to tensor: {e}")
        
        # Add tool_boundaries and per_tool_boundaries if computed
        if tool_boundaries_list is not None:
            final_model_inputs["tool_boundaries"] = tool_boundaries_tensor
        if per_tool_boundaries_list is not None and "per_tool_boundaries" in model_inputs:
            final_model_inputs["per_tool_boundaries"] = model_inputs["per_tool_boundaries"]
        if unmask_spans_list is not None and "per_tool_unmask_spans" in model_inputs:
            final_model_inputs["per_tool_unmask_spans"] = model_inputs["per_tool_unmask_spans"]       
        final_model_inputs["print_examples"] = self.print_examples

        return final_model_inputs
