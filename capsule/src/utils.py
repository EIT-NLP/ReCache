import os
import sys
import pytz
import json
import torch
import shutil
import pathlib
import time
import pickle
import logging
import string
import numpy as np
from contextlib import contextmanager
from dataclasses import dataclass
from transformers.tokenization_utils import PreTrainedTokenizer
from datetime import datetime
from collections import OrderedDict
from typing import Optional, List, Dict, Any, Mapping, Iterable, Union

logger = logging.getLogger(__name__)


@contextmanager
def do_nothing():
    yield

def optional_grad_ctx(with_grad=False):
    if with_grad:
        return do_nothing()
    else:
        return torch.no_grad()

def makedirs(path):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return path

def clear_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print('Failed to delete %s. Reason: %s' % (file_path, e))

def split_file_dir_name_ext(path):
    """Return the directory, name, and extension of a given file."""
    p = pathlib.Path(path)
    assert p.is_file(), f"{path} is not a valid file!"
    return p.parent, p.stem, p.suffix

def save_pickle(obj, path:str):
    """
    Save pickle file.
    """
    if not os.path.exists(path):
        makedirs(path)
    with open(path, "wb") as f:
        return pickle.dump(obj, f)

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
    
def save_json(obj, path:str):
    if not os.path.exists(path):
        makedirs(path)
    with open(path, "w") as f:
        return json.dump(obj, f)

def load_json(path, lines=False):
    if lines:
        output = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                output.append(json.loads(line))
        return output
    else:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def estimate_flops(config, seq_len, prefill=False, training=False):
    """
    Estimate FLOPs for one forward pass of a Qwen3 transformer.
    
    For training, multiply by ~3 (forward + backward).
    """
    L = config.num_hidden_layers
    H = config.hidden_size
    I = config.intermediate_size
    n_h = config.num_attention_heads
    n_kv = config.num_key_value_heads
    d = getattr(config, "head_dim", H // n_h)
    V = config.vocab_size
    S = seq_len

    if prefill:
        return _flops_prefill(S, H, I, n_h, n_kv, d, V, L, training)
    else:
        return _flops_decode(S, H, I, n_h, n_kv, d, V, L)


def estimate_flops_with_cache(config, query_seq_len, kv_seq_len, prefill=False, training=False):
    """
    Estimate FLOPs when tools KV is pre-cached.

    query_seq_len: number of new tokens being processed (non-cached portion).
    kv_seq_len:    total KV length (cached + new).
    """
    L = config.num_hidden_layers
    H = config.hidden_size
    I = config.intermediate_size
    n_h = config.num_attention_heads
    n_kv = config.num_key_value_heads
    d = getattr(config, "head_dim", H // n_h)
    V = config.vocab_size

    if prefill:
        return _flops_prefill_with_cache(
            query_seq_len, kv_seq_len, H, I, n_h, n_kv, d, V, L, training
        )
    else:
        return _flops_decode(kv_seq_len, H, I, n_h, n_kv, d, V, L)

def _flops_prefill(S, H, I, n_h, n_kv, d, V, L, training=False):
    # Per-layer: attention
    qkv = 2 * S * H * (n_h * d + 2 * n_kv * d)
    attn_scores = 2 * 2 * n_h * S * S * d       # QK^T + attn*V
    o_proj = 2 * S * (n_h * d) * H
    # Per-layer: MLP (SwiGLU has 3 projections)
    mlp = 3 * 2 * S * H * I

    layer = qkv + attn_scores + o_proj + mlp
    total = L * layer + 2 * S * H * V      # + lm_head

    if training:
        total *= 3  # forward + backward
    return total


def _flops_prefill_with_cache(S_q, S_kv, H, I, n_h, n_kv, d, V, L, training=False):
    """Prefill FLOPs when only S_q query tokens are computed against S_kv total KV."""
    # QKV projections only on the S_q new tokens
    qkv = 2 * S_q * H * (n_h * d + 2 * n_kv * d)
    # Attention: Q(S_q) * K^T(S_kv) and attn(S_q, S_kv) * V(S_kv)
    attn_scores = 2 * 2 * n_h * S_q * S_kv * d
    # O projection only on S_q tokens
    o_proj = 2 * S_q * (n_h * d) * H
    # MLP only on S_q tokens
    mlp = 3 * 2 * S_q * H * I

    layer = qkv + attn_scores + o_proj + mlp
    total = L * layer + 2 * S_q * H * V

    if training:
        total *= 3
    return total

def estimate_prefill_flops_effective_attention(
    config,
    expanded_seq_len: int,
    effective_kv_len: int,
    training: bool = False,
):
    """
    Prefill FLOPs with a **simplified** attention cost after compression.

    - ``expanded_seq_len``: length of the model sequence after inserting capsule
      tokens (same as ``capsule_indices.shape[1]`` when present): every position
      still pays QKV, MLP, and lm_head FLOPs.
    - ``effective_kv_len``: how many key positions are *needed* for later tokens
      once redundant raw-tool KV is ignored (matches post-prune cache length /
      ``_effective_kv_len`` in the model).  Attention matmuls are modeled as
      ``S_q × S_kv`` with ``S_q = expanded_seq_len`` and ``S_kv = effective_kv_len``,
      i.e. an upper-bound style proxy that dense attention would drop toward if
      masked keys were never materialized.

    When ``effective_kv_len >= expanded_seq_len``, this equals dense prefill.
    """
    if effective_kv_len >= expanded_seq_len:
        return estimate_flops(config, expanded_seq_len, prefill=True, training=training)
    L = config.num_hidden_layers
    H = config.hidden_size
    I = config.intermediate_size
    n_h = config.num_attention_heads
    n_kv = config.num_key_value_heads
    d = getattr(config, "head_dim", H // n_h)
    V = config.vocab_size
    S = expanded_seq_len
    S_kv = effective_kv_len
    qkv = 2 * S * H * (n_h * d + 2 * n_kv * d)
    attn_scores = 2 * 2 * n_h * S * S_kv * d
    o_proj = 2 * S * (n_h * d) * H
    mlp = 3 * 2 * S * H * I
    layer = qkv + attn_scores + o_proj + mlp
    total = L * layer + 2 * S * H * V
    if training:
        total *= 3
    return total


def _flops_decode(kv_len, H, I, n_h, n_kv, d, V, L):
    # Q/K/V projections on 1 token
    qkv = 2 * H * (n_h * d + 2 * n_kv * d)
    # Attention: Q(1) against K(kv_len), then attn(1,kv_len) * V(kv_len)
    attn_scores = 4 * n_h * kv_len * d
    # O projection on 1 token
    o_proj = 2 * (n_h * d) * H
    # MLP on 1 token (SwiGLU: 3 projections)
    mlp = 6 * H * I

    layer = qkv + attn_scores + o_proj + mlp
    lm_head = 2 * H * V
    return L * layer + lm_head

def resize_model_vocab_for_tokenizer(model, tokenizer, vocab_mode: str = "virtual", logger=None):
    """
    Resize model embeddings to match tokenizer vocab_size when vocab_mode is "new".
    
    This handles the case where tokenizer.vocab_size != len(tokenizer) (e.g., Qwen3 models).
    When vocab_mode is "new", the model embeddings should match the tokenizer's actual vocab size.
    
    Args:
        model: The model to resize (should have resize_token_embeddings method)
        tokenizer: The tokenizer to match vocab_size with
        vocab_mode: The vocabulary mode ("new", "virtual", or "reuse")
        logger: Optional logger instance for logging
    
    Returns:
        None (modifies model in place)
    """
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    # RANDOM TOKEN
    if vocab_mode == "new":
        if tokenizer.vocab_size != len(tokenizer):
            logger.info(
                f"Resizing model embeddings: tokenizer.vocab_size={tokenizer.vocab_size} != "
                f"len(tokenizer)={len(tokenizer)}. Resizing to {len(tokenizer)}"
            )
            model.resize_token_embeddings(len(tokenizer))
            if hasattr(model, 'model'):
                model.model.vocab_size = len(tokenizer)
                model.model.config.vocab_size = len(tokenizer)
            model.config.vocab_size = len(tokenizer)
            logger.debug(f"Resized model vocab_size to {len(tokenizer)}")

def format_numel_str(numel: int) -> str:
    T = 1e12
    B = 1e9
    M = 1e6
    K = 1e3
    if numel >= T:
        return f"{numel / T:.2f} T"
    if numel >= B:
        return f"{numel / B:.2f} B"
    elif numel >= M:
        return f"{numel / M:.2f} M"
    elif numel >= K:
        return f"{numel / K:.2f} K"
    else:
        return f"{numel}"

def batched_iter(iterable: Iterable, max_batch_size: int):
    """ Batches an iterable into lists of given maximum size, yielding them one by one. """
    batch = []
    for element in iterable:
        batch.append(element)
        if len(batch) >= max_batch_size:
            yield batch
            batch = []
    if len(batch) > 0:
        yield batch

def show_time(times):
    times = np.array(times)
    times = np.diff(times, axis=-1)
    print(times)
    return times

@contextmanager
def filelock(path, process_index=0):
    while os.path.exists(path):
        if i == 0 and process_index == 0:
            logger.info("found lock, waiting for other programs...")
        time.sleep(3)
        i = 1
    if process_index == 0:
        save_json("this is a lock", path)
    yield
    if process_index == 0:
        os.remove(path)

def normalize_text(text, ignore_case=True, ignore_punctuation=True, ignore_space=True, ignore_number=False):
    if isinstance(text, str):
        text = [text]
        unpack = True
    else:
        unpack = False
    if ignore_case:
        text = np.char.lower(text)
    if ignore_punctuation:
        repl_table = string.punctuation.maketrans("", "", string.punctuation)
        text = np.char.translate(text, table=repl_table)
    if ignore_number:
        repl_table = string.digits.maketrans("", "", string.digits)
        text = np.char.translate(text, table=repl_table)
    if ignore_space:
        for i, words in enumerate(np.char.split(text)):
            text[i] = " ".join(words)
    if isinstance(text, np.ndarray):
        text = text.tolist()
    if unpack:
        text = text[0]
    return text

def wrap_text(s):
    """Capitalize and add punctuation if there isn't."""
    s = s.strip()
    if not s[0].isupper():
        s = s[0].capitalize() + s[1:]
    if s[-1] not in string.punctuation:
        s += "."
    return s

def min_max_normalize(array):
    return (array - array.min(-1)[:,None])/(array.max(-1) - array.min(-1))[:, None]

def softmax(x:np.ndarray, axis=-1):
    if isinstance(x, list):
        x = np.array(x)
    x = x - x.max(axis=axis, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=axis, keepdims=True)

def get_max_length_in_nested_lists(lst):
    if len(lst) and isinstance(lst[0], list):
        lengths = []
        for elem in lst:
            length = get_max_length_in_nested_lists(elem)
            lengths.append(length)
        max_length = max(lengths)
        return max_length
    else:
        return len(lst)

def pad_nested_lists(lst, max_length, padding_value, padding_side="right"):
    if isinstance(lst, list) and len(lst) and isinstance(lst[0], list):
        masks = []
        for i, elem in enumerate(lst):
            lst[i], mask = pad_nested_lists(elem, max_length, padding_value, padding_side)
            masks.append(mask)
        return lst, masks
    elif isinstance(lst, list):
        if padding_side == "right":
            mask = [1] * len(lst) + [0] * (max_length - len(lst))
            lst = lst + [padding_value for _ in range(max_length - len(lst))]
            return lst, mask
        else:
            mask = [0] * (max_length - len(lst)) + [1] * len(lst)
            lst = [padding_value for _ in range(max_length - len(lst))] + lst
            return lst, mask
    else:
        raise NotImplementedError(f"Unrecognized type {lst}")

def mask_nested_lists(lst, mask_target, mask_value=0):
    if isinstance(lst[0], list):
        for i, elem in enumerate(lst):
            lst[i] = mask_nested_lists(elem, mask_target, mask_value)
        return lst
    else:
        return [x if x != mask_target else mask_value for x in lst]

def are_elements_of_same_length(lst: List):
    if not isinstance(lst[0], list):
        return False

    length = len(lst[0])
    return all(len(x) == length if isinstance(x, list) else False for x in lst)

def add_eos(inputs: Mapping, eos_token_id: int):
    """Add eos for BatchEncoding object."""
    assert isinstance(inputs["input_ids"], list), f"Make sure the return_tensors are set to list!"
    if inputs["input_ids"][-1] != eos_token_id:
        for k, v in inputs.items():
            if k in ["input_ids", "labels"]:
                v = v + [eos_token_id]
            elif k == "attention_mask":
                v = v + [1]
            elif k == "position_ids":
                v = v + [v[-1] + 1]
            elif k == "token_type_ids":
                v = v + v[-1:]
            else:
                raise NotImplementedError(f"Inputs key {k} not implemented!")
            inputs[k] = v
    return inputs

def remove_eos(inputs: Mapping, eos_token_ids: Union[List,int]):
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    input_ids = inputs["input_ids"]
    eos_idx = [i for i, x in enumerate(input_ids) if x in eos_token_ids][0]
    for k, v in inputs.items():
        inputs[k].pop(eos_idx)
    return inputs



class FileLogger:
    def __init__(self, log_file) -> None:
        self.log_file = log_file
    
    def log(self, metrics, **kwargs):
        with open(self.log_file, "a+") as f:
            # get current time
            tz = pytz.timezone('Asia/Shanghai')
            time = f"{'Time': <10}: {json.dumps(datetime.now(tz).strftime('%Y-%m-%d, %H:%M:%S'), ensure_ascii=False)}\n"
            print(time)
            command = f"{'Command': <10}: {json.dumps(' '.join(sys.argv), ensure_ascii=False)}\n"
            print(command)
            metrics = f"{'Metrics': <10}: {json.dumps(metrics, ensure_ascii=False)}\n"
            msg = time + command

            for key, value in kwargs.items():
                x = f"{key: <10}: {json.dumps(value, ensure_ascii=False)}\n"
                print(x)
                msg += x
            msg += metrics
            print(metrics)
            f.write(str(msg) + "\n")


@dataclass
class DefaultDataCollator:
    """
    Data collator that can:
    1. Dynamically pad all inputs received. The inputs must be dict of lists.
    2. Add position_ids based on attention_mask if required.
    """
    tokenizer: PreTrainedTokenizer
    attention_padding_value: int = 0
    label_padding_value: int = -100

    keys_to_tensorize = {"input_ids", "attention_mask", "labels", "position_ids", "token_type_ids", "length", "depth", "index", "tool_boundaries", "per_tool_boundaries", "per_tool_unmask_spans"}

    def __call__(self, batch_elem: List) -> Dict[str, Any]:
        first_elem = batch_elem[0]
        return_batch = {}
        
        for key, value in first_elem.items():
            # HACK: any key containing attention_mask must be attention_mask
            # important to assign different pad token for different types of inputs
            if "attention_mask" in key:
                pad_token_id = self.attention_padding_value
            elif "label" in key:
                pad_token_id = self.label_padding_value
            else:
                pad_token_id = self.tokenizer.pad_token_id

            batch_value = [elem[key] for elem in batch_elem]
            
            # Special handling for tool_boundaries: it's always [start, end] per sample
            # When batched: [[start0, end0], [start1, end1]] -> tensor of shape [batch_size, 2]
            if key == "tool_boundaries" and key in self.keys_to_tensorize:
                # tool_boundaries is a fixed-size list of 2 elements, no padding needed
                if None not in batch_value and all(isinstance(v, (list, tuple)) and len(v) == 2 for v in batch_value):
                    return_batch[key] = torch.tensor(batch_value, dtype=torch.long)
                else:
                    # Handle None or invalid values - keep as list
                    return_batch[key] = batch_value
            # per_tool_boundaries: list of list of (start, end) per sample -> [batch_size, max_tools, 2]
            elif key == "per_tool_boundaries" and key in self.keys_to_tensorize:
                cleaned: list = []
                for v in batch_value:
                    if v is None:
                        cleaned.append([])
                    elif isinstance(v, (list, tuple)):
                        cleaned.append(list(v))
                    else:
                        cleaned.append([])
                max_tools = max((len(v) for v in cleaned), default=0)
                if max_tools == 0:
                    max_tools = 1
                padded = []
                for sample in cleaned:
                    row = list(sample) + [(-1, -1)] * (max_tools - len(sample))
                    padded.append([list(p) for p in row[:max_tools]])
                return_batch[key] = torch.tensor(padded, dtype=torch.long)
            # per_tool_unmask_spans: [tools][spans][start,end] per sample
            # -> [batch_size, max_tools, max_spans, 2]. Older single-span
            # layouts [tools][start,end] are accepted for compatibility.
            elif key == "per_tool_unmask_spans" and key in self.keys_to_tensorize:
                cleaned: list = []
                for v in batch_value:
                    sample_tools: list = []
                    if isinstance(v, (list, tuple)):
                        for tool_spans in v:
                            spans: list = []
                            if isinstance(tool_spans, (list, tuple)):
                                if (
                                    len(tool_spans) == 2
                                    and all(isinstance(x, (int, float)) for x in tool_spans)
                                ):
                                    spans.append([int(tool_spans[0]), int(tool_spans[1])])
                                else:
                                    for span in tool_spans:
                                        if isinstance(span, (list, tuple)) and len(span) == 2:
                                            spans.append([int(span[0]), int(span[1])])
                            sample_tools.append(spans)
                    cleaned.append(sample_tools)

                max_tools = max((len(sample) for sample in cleaned), default=0) or 1
                max_spans = (
                    max((len(spans) for sample in cleaned for spans in sample), default=0)
                    or 1
                )

                padded = []
                for sample in cleaned:
                    row = []
                    for spans in sample[:max_tools]:
                        span_row = [list(span) for span in spans[:max_spans]]
                        span_row += [[-1, -1]] * (max_spans - len(span_row))
                        row.append(span_row)
                    row += [[[-1, -1] for _ in range(max_spans)] for _ in range(max_tools - len(row))]
                    padded.append(row)
                return_batch[key] = torch.tensor(padded, dtype=torch.long)
            # pad all lists and nested lists (for other keys)
            elif isinstance(value, list) and key in self.keys_to_tensorize:
                max_length = get_max_length_in_nested_lists(batch_value)
                batch_value, _ = pad_nested_lists(batch_value, max_length, pad_token_id, self.tokenizer.padding_side)
                if None not in batch_value:
                    return_batch[key] = torch.tensor(batch_value)
                else:
                    return_batch[key] = batch_value
            elif key in self.keys_to_tensorize and None not in batch_value:
                # For other tensorizable keys that aren't lists
                return_batch[key] = torch.tensor(batch_value)
            else:
                # handle strings, None, and keys not in keys_to_tensorize
                return_batch[key] = batch_value
        return return_batch
