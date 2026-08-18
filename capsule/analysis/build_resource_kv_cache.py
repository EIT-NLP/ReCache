#!/usr/bin/env python3
"""Build persistent resource-wise or exact-prefix KV cache entries.

Resource-wise cache example::

    python capsule/analysis/build_resource_kv_cache.py \
      --cache-unit resource \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_11/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_11.json \
      --output-dir capsule/kv_cache/config_11_resource_kv

Compact active-HBM resource cache (Option B)::

    python capsule/analysis/build_resource_kv_cache.py \
      --cache-unit resource \
      --resource-cache-layout compact \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_11_cped_des_arg/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_11_cped_des_arg.json \
      --output-dir capsule/kv_cache/config_reroute_resource_kv

Dense combination-prefix cache example::

    python capsule/analysis/build_resource_kv_cache.py \
      --cache-unit combination \
      --data dataset/dataset_v1/test_seen/test_1000.json \
      --checkpoint capsule/data/outputs/4b/config_00/checkpoint-1542 \
      --capsule-config capsule/configs/models/config_00.json \
      --output-dir capsule/kv_cache/config_00_combinations

Combination identities cover the exact system-plus-ordered-resource prefix,
while system KV and combination-resource KV are stored separately. Consequently,
the same ordered resources under different system instructions produce distinct
combination entries, but a shared system entry is stored only once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import torch


CAPSULE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CAPSULE_ROOT.parent
for root in (CAPSULE_ROOT, REPO_ROOT, Path(__file__).resolve().parent):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from compute_efficiency_metrics import (  # noqa: E402
    DEFAULT_DATA,
    _first_user,
    _resolve_file,
    format_single_resource,
    formatter_kwargs,
    load_sparse_config,
    parse_resource_objects,
    semantic_pruning_enabled,
)


def _hash_ids(ids: Iterable[int]) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in ids).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inference_checkpoint(checkpoint: str) -> Path | None:
    """Validate local checkpoints accepted by Hugging Face ``from_pretrained``.

    DeepSpeed ZeRO shard directories are training checkpoints, not standalone
    inference checkpoints. They must first be consolidated/exported to a normal
    Hugging Face directory containing config/tokenizer files and model weights.
    Non-local strings are left to Hugging Face (e.g. a Hub model id).
    """
    path = Path(checkpoint).expanduser()
    if not path.exists():
        return None
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(
            "--checkpoint must be a Hugging Face model directory, not an individual "
            f"weight file: {path}"
        )
    hf_weights = sorted(
        set(path.glob("*.safetensors"))
        | set(path.glob("pytorch_model*.bin"))
    )
    has_weight_index = any(
        (path / name).is_file()
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
    )
    deepspeed_markers = (
        (path / "latest").exists()
        or (path / "zero_to_fp32.py").exists()
        or any(path.glob("global_step*"))
        or any(path.rglob("*model_states.pt"))
    )
    if deepspeed_markers and not (hf_weights or has_weight_index):
        if not (path / "zero_to_fp32.py").is_file():
            raise ValueError(
                "Raw DeepSpeed/ZeRO checkpoint detected without zero_to_fp32.py. "
                "Consolidate/export it to a Hugging Face inference directory first."
            )
        if not (path / "config.json").is_file():
            raise ValueError(
                "Raw DeepSpeed/ZeRO checkpoint lacks config.json and cannot be "
                "materialized as a standalone inference model."
            )
        return path
    if not (path / "config.json").is_file() or not (hf_weights or has_weight_index):
        raise ValueError(
            "Local --checkpoint is not a complete Hugging Face inference directory: "
            f"{path}. Expected config.json and consolidated model weights."
        )
    return path


def checkpoint_content_fingerprint(checkpoint: str) -> str:
    """Hash inference-relevant local checkpoint files for cache invalidation."""
    path = validate_inference_checkpoint(checkpoint)
    if path is None:
        return hashlib.sha256(f"hub:{checkpoint}".encode("utf-8")).hexdigest()
    names = {
        "config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    }
    files = {path / name for name in names if (path / name).is_file()}
    hf_weights = set(path.glob("*.safetensors")) | set(
        path.glob("pytorch_model*.bin")
    )
    files.update(hf_weights)
    digest = hashlib.sha256(b"reroute-checkpoint-v1")
    if not hf_weights:
        # Hashing every ZeRO optimizer shard can be prohibitively expensive.
        # The exact shard inventory, size, and nanosecond mtime still prevent a
        # stale cache from being reused after an in-place checkpoint update.
        zero_files = sorted(
            set(path.rglob("*model_states.pt"))
            | set(path.rglob("*optim_states.pt"))
            | ({path / "latest"} if (path / "latest").is_file() else set()),
            key=lambda item: str(item.relative_to(path)),
        )
        for file in zero_files:
            stat = file.stat()
            digest.update(str(file.relative_to(path)).encode("utf-8"))
            digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    for file in sorted(files, key=lambda item: str(item.relative_to(path))):
        relative = str(file.relative_to(path))
        digest.update(relative.encode("utf-8"))
        digest.update(file_sha256(file).encode("ascii"))
    return digest.hexdigest()


def system_cache_key(system_ids: list[int], fingerprint: str, dtype: str) -> str:
    raw = f"{_hash_ids(system_ids)}|{fingerprint}|{dtype}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def canonical_resource_schema(resource: dict[str, Any]) -> str:
    """Canonicalize structural JSON formatting without altering string values."""
    return json.dumps(
        resource, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def resource_identifier(resource: dict[str, Any]) -> str:
    """Return a readable namespace/type/name identifier for manifest auditing."""
    function = resource.get("function")
    body = function if isinstance(function, dict) else resource
    kind = str(resource.get("type") or body.get("type") or "resource")
    namespace = str(body.get("namespace") or resource.get("namespace") or "")
    name = str(body.get("name") or resource.get("name") or "unnamed")
    return "/".join(part for part in (kind, namespace, name) if part)


def resource_cache_key(
    *,
    resource_id: str,
    canonical_schema: str,
    system_ids: list[int],
    resource_ids: list[int],
    fingerprint: str,
    dtype: str,
) -> str:
    """Versioned exact identity for a reusable resource KV entry.

    The readable resource id is not trusted on its own: schema and rendered-token
    hashes prevent two versions of the same named tool from sharing incompatible
    K/V. The system hash remains necessary while resources can attend to the
    system prefix during independent cache construction.
    """
    identity = {
        "key_version": "resource-v3",
        "resource_id": resource_id,
        "schema_sha256": hashlib.sha256(
            canonical_schema.encode("utf-8")
        ).hexdigest(),
        "system_token_sha256": _hash_ids(system_ids),
        "resource_token_sha256": _hash_ids(resource_ids),
        "model_config_fingerprint": fingerprint,
        "dtype": dtype,
    }
    raw = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def combination_cache_key(prefix_ids: list[int], fingerprint: str, dtype: str) -> str:
    """Key an exact ordered system-plus-resource-combination token prefix."""
    raw = f"split-system-v2|{_hash_ids(prefix_ids)}|{fingerprint}|{dtype}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def legacy_cache(past):
    if hasattr(past, "to_legacy_cache"):
        past = past.to_legacy_cache()
    return tuple((layer[0], layer[1]) for layer in past)


def cache_to(past, device) -> tuple:
    return tuple((k.to(device), v.to(device)) for k, v in legacy_cache(past))


def cache_to_cpu(past) -> tuple:
    return tuple((k.detach().cpu(), v.detach().cpu()) for k, v in legacy_cache(past))


def save_torch_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def active_cache_to(active_cache, device) -> tuple:
    out = []
    for layer in active_cache:
        copied = dict(layer)
        # token_indices document which full-cache columns were retained, but
        # split_resource_sdpa consumes only the compact K/V tensors and group ids.
        # Keep this metadata on CPU so reported active-HBM storage matches the
        # tensors actually needed by attention.
        for name in ("key", "value", "kv_group_ids"):
            if isinstance(copied.get(name), torch.Tensor):
                copied[name] = copied[name].to(device)
        out.append(copied)
    return tuple(out)


def _selected_layer_ids(config, total_layers: int) -> list[int]:
    for name in (
        "layerwise_keep_layers",
        "layerwise_retained_token_keep_layers",
        "layerwise_uncompressed_layers",
        "layerwise_name_arg_keep_layers",
    ):
        value = getattr(config, name, None)
        if value == "all":
            return list(range(total_layers))
        if isinstance(value, list) and value:
            return sorted({int(x) for x in value})
    return list(range(total_layers))


def _selected_group_ids(config, total_groups: int) -> list[int]:
    value = getattr(config, "head_keep_groups", None)
    if isinstance(value, list) and value:
        return sorted({int(x) for x in value})
    return list(range(total_groups))


def _active_token_indices(config, meta: dict, capsule_indices, token_length: int):
    if not semantic_pruning_enabled(config):
        return torch.arange(token_length, dtype=torch.long)
    kept: set[int] = set()
    for start, end in meta.get("unmask_spans_relative", []):
        kept.update(range(max(0, int(start)), min(token_length, int(end))))
    if isinstance(capsule_indices, torch.Tensor) and capsule_indices.numel() == token_length:
        positions = torch.nonzero(capsule_indices.reshape(-1) > 0, as_tuple=False).flatten()
        kept.update(int(x) for x in positions.tolist())
    existing_n = max(0, int(getattr(config, "existing_token_n", 0) or 0))
    existing_position = getattr(config, "existing_token_position", "none")
    existing_position = str(
        existing_position.value
        if hasattr(existing_position, "value")
        else existing_position
    )
    if existing_n and existing_position in {"last_token", "last_n_tokens"}:
        kept.update(range(max(0, token_length - existing_n), token_length))
    return torch.tensor(sorted(kept), dtype=torch.long)


def compact_resource_cache(past, config, meta: dict, capsule_indices) -> tuple:
    """Build the active-HBM resource view after complete KV construction."""
    past = legacy_cache(past)
    total_layers = len(past)
    total_groups = int(past[0][0].shape[1])
    token_length = int(past[0][0].shape[2])
    selected_layer_ids = _selected_layer_ids(config, total_layers)
    invalid_layers = [x for x in selected_layer_ids if x < 0 or x >= total_layers]
    if invalid_layers:
        raise ValueError(
            f"Selected layer ids out of range 0..{total_layers - 1}: {invalid_layers}"
        )
    selected_group_ids = _selected_group_ids(config, total_groups)
    invalid_groups = [x for x in selected_group_ids if x < 0 or x >= total_groups]
    if invalid_groups:
        raise ValueError(
            f"Selected KV-group ids out of range 0..{total_groups - 1}: {invalid_groups}"
        )
    selected_layers = set(selected_layer_ids)
    group_ids = torch.tensor(selected_group_ids, dtype=torch.long)
    token_ids = _active_token_indices(
        config, meta, capsule_indices, token_length
    )
    out = []
    for layer_index, (key, value) in enumerate(past):
        entry = {
            "key": None,
            "value": None,
            "kv_group_ids": group_ids.clone(),
            "token_indices": token_ids.clone(),
            "full_resource_length": token_length,
        }
        if layer_index in selected_layers and group_ids.numel() and token_ids.numel():
            gids = group_ids.to(key.device)
            tids = token_ids.to(key.device)
            entry["key"] = key.index_select(1, gids).index_select(2, tids).detach().cpu()
            entry["value"] = value.index_select(1, gids).index_select(2, tids).detach().cpu()
        out.append(entry)
    return tuple(out)


def extract_tool_only_cache(past, system_len: int) -> tuple:
    """Remove the system prefix from a system+resource legacy KV cache."""
    return tuple(
        (k[:, :, int(system_len) :, :], v[:, :, int(system_len) :, :])
        for k, v in legacy_cache(past)
    )


def config_fingerprint(checkpoint: str, config_path: Path, dtype: str) -> str:
    raw = "|".join(
        (
            checkpoint_content_fingerprint(checkpoint),
            hashlib.sha256(config_path.read_bytes()).hexdigest(),
            dtype,
        )
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def format_first_turn(row, tokenizer, config):
    from utils.data_conversion.sharegpt import apply_chat_template_sharegpt

    first = _first_user(row.get("conversations") or [])
    if first is None:
        return None
    return apply_chat_template_sharegpt(
        tokenizer,
        [first],
        system=row.get("system") or "",
        tools=row.get("tools") or "",
        **formatter_kwargs(config),
    )


def relative_unmask_spans(tool_start: int, tool_end: int, spans) -> list[list[int]]:
    out: list[list[int]] = []
    for start, end in spans or []:
        lo = max(int(tool_start), int(start))
        hi = min(int(tool_end), int(end))
        if hi > lo:
            out.append([lo - int(tool_start), hi - int(tool_start)])
    return out


def discover_catalog(rows, tokenizer, config, fingerprint: str, dtype: str) -> dict:
    systems: dict[str, dict] = {}
    resources: dict[str, dict] = {}
    samples: list[dict] = []
    canonical_cache: dict[tuple[str, str], tuple[str, str]] = {}
    for sample_index, row in enumerate(rows):
        request_keys: list[str] = []
        sys_key_for_sample = None
        for resource in parse_resource_objects(row.get("tools") or ""):
            canonical = canonical_resource_schema(resource)
            identity = (row.get("system") or "", canonical)
            cached_identity = canonical_cache.get(identity)
            if cached_identity is not None:
                sys_key, key = cached_identity
                request_keys.append(key)
                sys_key_for_sample = sys_key
                continue

            formatted = format_single_resource(row, resource, tokenizer, config)
            if formatted is None:
                continue
            text, tools_start, _tools_end, per_tool, unmask, _subspans = formatted
            ids = tokenizer(text, add_special_tokens=True)["input_ids"]
            valid = [
                (int(start), int(end))
                for start, end in per_tool
                if int(start) >= 0 and int(end) > int(start)
            ]
            if tools_start < 0 or len(valid) != 1:
                continue
            start, end = valid[0]
            system_ids = [int(x) for x in ids[: int(tools_start)]]
            resource_ids = [int(x) for x in ids[start:end]]
            sys_key = system_cache_key(system_ids, fingerprint, dtype)
            resource_id = resource_identifier(resource)
            schema_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            key = resource_cache_key(
                resource_id=resource_id,
                canonical_schema=canonical,
                system_ids=system_ids,
                resource_ids=resource_ids,
                fingerprint=fingerprint,
                dtype=dtype,
            )
            systems.setdefault(sys_key, {"key": sys_key, "token_ids": system_ids})
            spans = unmask[0] if unmask else []
            resources.setdefault(
                key,
                {
                    "key": key,
                    "key_version": "resource-v3",
                    "resource_id": resource_id,
                    "schema_sha256": schema_sha256,
                    "system_token_sha256": _hash_ids(system_ids),
                    "resource_token_sha256": _hash_ids(resource_ids),
                    "system_key": sys_key,
                    "token_ids": resource_ids,
                    "token_length": len(resource_ids),
                    "unmask_spans_relative": relative_unmask_spans(start, end, spans),
                },
            )
            canonical_cache[identity] = (sys_key, key)
            request_keys.append(key)
            sys_key_for_sample = sys_key
        samples.append(
            {
                "sample_index": sample_index,
                "system_key": sys_key_for_sample,
                "resource_keys": request_keys,
            }
        )
    return {"systems": systems, "resources": resources, "samples": samples}


def discover_combination_catalog(
    rows, tokenizer, config, fingerprint: str, dtype: str
) -> dict:
    """Discover system entries and ordered dense resource-combination entries."""
    systems: dict[str, dict] = {}
    combinations: dict[str, dict] = {}
    samples: list[dict] = []
    for sample_index, row in enumerate(rows):
        formatted = format_first_turn(row, tokenizer, config)
        if formatted is None:
            continue
        text, tools_start, tools_end, _per_tool, _unmask, _subspans = formatted
        ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        tools_start = int(tools_start)
        tools_end = int(tools_end)
        if tools_start < 0 or tools_end <= tools_start:
            continue
        system_ids = [int(x) for x in ids[:tools_start]]
        combination_ids = [int(x) for x in ids[tools_start:tools_end]]
        prefix_ids = system_ids + combination_ids
        sys_key = system_cache_key(system_ids, fingerprint, dtype)
        key = combination_cache_key(prefix_ids, fingerprint, dtype)
        systems.setdefault(sys_key, {"key": sys_key, "token_ids": system_ids})
        combinations.setdefault(
            key,
            {
                "key": key,
                "system_key": sys_key,
                "token_ids": combination_ids,
                "token_length": len(combination_ids),
            },
        )
        samples.append(
            {
                "sample_index": sample_index,
                "system_key": sys_key,
                "combination_key": key,
            }
        )
    return {"systems": systems, "combinations": combinations, "samples": samples}


def _materialize_zero_weights(checkpoint: Path):
    """Return an inference directory and optional temporary-directory owner.

    A raw ZeRO checkpoint is consolidated outside the source checkpoint so the
    benchmark never mutates training artifacts. The temporary directory remains
    alive until Hugging Face has loaded the consolidated pickle weights.
    """
    if any(checkpoint.glob("pytorch_model*.bin")) or any(
        checkpoint.glob("model*.safetensors")
    ):
        return checkpoint, None
    if not (checkpoint / "zero_to_fp32.py").is_file():
        return checkpoint, None
    import shutil
    import sys
    import tempfile

    print(
        "Raw DeepSpeed ZeRO checkpoint detected; temporarily consolidating "
        "FP32 weights for single-GPU Hugging Face inference."
    )
    temporary = tempfile.TemporaryDirectory(prefix="reroute-zero-export-")
    export_dir = Path(temporary.name)
    sys.path.insert(0, str(checkpoint))
    try:
        from zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict

        convert_zero_checkpoint_to_fp32_state_dict(
            str(checkpoint), str(export_dir), safe_serialization=False
        )
        metadata_names = {
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
        }
        for name in metadata_names:
            source = checkpoint / name
            if source.is_file():
                shutil.copy2(source, export_dir / name)
    except Exception:
        temporary.cleanup()
        raise
    finally:
        if sys.path and sys.path[0] == str(checkpoint):
            sys.path.pop(0)
    return export_dir, temporary


def load_model(checkpoint: str, config_path: str, dtype: str, device: str):
    import gc

    from configs.args import ModelArgs
    from src import get_model_and_tokenizer

    ckpt = Path(checkpoint).expanduser()
    validate_inference_checkpoint(checkpoint)
    config_resolved, config = load_sparse_config(config_path)
    model_path, temporary_export = _materialize_zero_weights(ckpt)
    args = ModelArgs(
        model_name_or_path=str(model_path),
        capsule_config_path=str(config_resolved),
        enable_capsule=bool(getattr(config, "enable_capsule", True)),
        dtype=dtype,
        attn_impl="sdpa",
        padding_side="left",
    )
    try:
        model, tokenizer = get_model_and_tokenizer(
            args, device=device, evaluation_mode=True
        )
    finally:
        if temporary_export is not None:
            temporary_export.cleanup()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return model, tokenizer, config_resolved, config


def _capsule_indices_tool(model, system_len: int, tool_kv_len: int):
    inner = getattr(model, "model", None)
    indices = getattr(inner, "_last_capsule_indices", None)
    if not isinstance(indices, torch.Tensor) or indices.dim() != 2:
        return None
    if indices.shape[1] < system_len + tool_kv_len:
        return None
    return indices[:, system_len : system_len + tool_kv_len].detach().cpu()


def _unmask_tensor(relative_spans, system_len: int, device: torch.device):
    if not relative_spans:
        return None
    data = [
        [int(system_len) + int(start), int(system_len) + int(end)]
        for start, end in relative_spans
    ]
    return torch.tensor([[data]], dtype=torch.long, device=device)


def _build_system_entries(
    *,
    catalog: dict,
    model,
    device: torch.device,
    out_dir: Path,
    overwrite: bool,
) -> dict[str, tuple]:
    """Materialize shared system-prefix entries and return their GPU caches."""
    (out_dir / "systems").mkdir(parents=True, exist_ok=True)
    system_gpu: dict[str, tuple] = {}
    for index, (key, meta) in enumerate(catalog["systems"].items(), 1):
        path = out_dir / "systems" / f"{key}.pt"
        if path.exists() and not overwrite:
            blob = torch.load(path, map_location="cpu", weights_only=True)
            past = cache_to(blob["past_key_values"], device)
        else:
            ids = torch.tensor([meta["token_ids"]], dtype=torch.long, device=device)
            no_tools = torch.full((1, 2), -1, dtype=torch.long, device=device)
            with torch.inference_mode():
                outputs = model(
                    input_ids=ids,
                    use_cache=True,
                    tool_boundaries=no_tools,
                    per_tool_boundaries=None,
                    per_tool_unmask_spans=None,
                    return_dict=True,
                )
            past = legacy_cache(outputs.past_key_values)
            save_torch_atomic(
                path,
                {"past_key_values": cache_to_cpu(past), "token_length": ids.shape[1]},
            )
        system_gpu[key] = past
        meta["file"] = str(path.relative_to(out_dir))
        meta["token_length"] = len(meta["token_ids"])
        print(f"system {index}/{len(catalog['systems'])}: {key[:12]}")
    return system_gpu


def _build_combination_cache(
    *,
    args: argparse.Namespace,
    rows,
    model,
    tokenizer,
    config_path: Path,
    config,
    fingerprint: str,
    device: torch.device,
) -> Path:
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if bool(raw_config.get("enable_capsule", True)):
        raise ValueError(
            "The combination-cache dense baseline requires a configuration with "
            "enable_capsule=false, such as config_00.json."
        )
    catalog = discover_combination_catalog(
        rows, tokenizer, config, fingerprint, args.dtype
    )
    discovered = {int(item["sample_index"]) for item in catalog["samples"]}
    missing = [index for index in range(len(rows)) if index not in discovered]
    if missing:
        raise ValueError(
            "Could not identify an exact system/resource prefix for dataset "
            f"samples {missing[:10]}; cache construction aborted."
        )
    out_dir = Path(args.output_dir).expanduser().resolve()
    (out_dir / "combinations").mkdir(parents=True, exist_ok=True)
    system_gpu = _build_system_entries(
        catalog=catalog,
        model=model,
        device=device,
        out_dir=out_dir,
        overwrite=args.overwrite,
    )
    for index, (key, meta) in enumerate(catalog["combinations"].items(), 1):
        path = out_dir / "combinations" / f"{key}.pt"
        if not path.exists() or args.overwrite:
            system_past = system_gpu[meta["system_key"]]
            system_len = int(system_past[0][0].shape[2])
            ids = torch.tensor([meta["token_ids"]], dtype=torch.long, device=device)
            with torch.inference_mode():
                outputs = model(
                    input_ids=ids,
                    past_key_values=system_past,
                    use_cache=True,
                    return_dict=True,
                )
            combination_only = extract_tool_only_cache(
                outputs.past_key_values, system_len
            )
            save_torch_atomic(
                path,
                {
                    "past_key_values": cache_to_cpu(combination_only),
                    "token_length": int(ids.shape[1]),
                    "kv_length": int(combination_only[0][0].shape[2]),
                },
            )
        meta["file"] = str(path.relative_to(out_dir))
        print(f"combination {index}/{len(catalog['combinations'])}: {key[:12]}")

    manifest = {
        "schema_version": "reroute_combination_kv_cache_v2",
        "cache_unit": "combination",
        "system_cache_separated": True,
        "data": str(_resolve_file(args.data)),
        "data_sha256": file_sha256(_resolve_file(args.data)),
        "num_samples": len(rows),
        "checkpoint": str(Path(args.checkpoint).expanduser()),
        "capsule_config": str(config_path),
        "dtype": args.dtype,
        "fingerprint": fingerprint,
        **catalog,
    }
    manifest_path = out_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    print(
        f"Wrote {manifest_path}: {len(catalog['combinations'])} exact combinations"
    )
    return manifest_path


def build(args: argparse.Namespace) -> Path:
    device = torch.device(args.device)
    model, tokenizer, config_path, config = load_model(
        args.checkpoint, args.capsule_config, args.dtype, args.device
    )
    rows = json.loads(_resolve_file(args.data).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("--data must contain a JSON array of samples")
    fingerprint = config_fingerprint(args.checkpoint, config_path, args.dtype)
    if args.cache_unit == "combination":
        if args.resource_cache_layout != "full":
            raise ValueError(
                "--resource-cache-layout compact applies only to --cache-unit resource"
            )
        return _build_combination_cache(
            args=args,
            rows=rows,
            model=model,
            tokenizer=tokenizer,
            config_path=config_path,
            config=config,
            fingerprint=fingerprint,
            device=device,
        )

    position = getattr(config, "position", None)
    if not bool(position and getattr(position, "per_tool_local_positions", False)):
        raise ValueError(
            "Independent resource KV reuse requires position.per_tool_local_positions=true."
        )
    if not bool(position and getattr(position, "per_tool_self_attention", False)):
        raise ValueError(
            "Independent resource KV reuse requires "
            "position.per_tool_self_attention=true so a resource does not depend "
            "on other resources in the request."
        )

    catalog = discover_catalog(rows, tokenizer, config, fingerprint, args.dtype)
    invalid_samples = [
        int(item["sample_index"])
        for item in catalog["samples"]
        if item.get("system_key") is None or not item.get("resource_keys")
    ]
    if invalid_samples:
        raise ValueError(
            "Could not construct independent resource entries for dataset "
            f"samples {invalid_samples[:10]}; cache construction aborted."
        )
    out_dir = Path(args.output_dir).expanduser().resolve()
    (out_dir / "resources").mkdir(parents=True, exist_ok=True)
    system_gpu = _build_system_entries(
        catalog=catalog,
        model=model,
        device=device,
        out_dir=out_dir,
        overwrite=args.overwrite,
    )

    for index, (key, meta) in enumerate(catalog["resources"].items(), 1):
        path = out_dir / "resources" / f"{key}.pt"
        if path.exists() and not args.overwrite:
            existing = torch.load(path, map_location="cpu", weights_only=True)
            expected_key = (
                "active_resource_past_key_values"
                if args.resource_cache_layout == "compact"
                else "past_key_values"
            )
            if expected_key not in existing:
                raise ValueError(
                    f"Existing cache entry {path} uses a different layout; "
                    "choose another output directory or pass --overwrite."
                )
            meta["file"] = str(path.relative_to(out_dir))
            meta["kv_length"] = int(existing.get("kv_length", 0))
            continue
        system_past = system_gpu[meta["system_key"]]
        system_len = int(system_past[0][0].shape[2])
        resource_ids = torch.tensor([meta["token_ids"]], dtype=torch.long, device=device)
        resource_len = int(resource_ids.shape[1])
        tb = torch.tensor(
            [[system_len, system_len + resource_len]], dtype=torch.long, device=device
        )
        ptb = tb[:, None, :]
        unmask = _unmask_tensor(meta["unmask_spans_relative"], system_len, device)
        with torch.inference_mode():
            outputs = model(
                input_ids=resource_ids,
                past_key_values=system_past,
                tool_boundaries=tb,
                per_tool_boundaries=ptb,
                per_tool_unmask_spans=unmask,
                use_cache=True,
                force_capsule_expansion=True,
                return_dict=True,
            )
        full = legacy_cache(outputs.past_key_values)
        tool_only = extract_tool_only_cache(full, system_len)
        tool_kv_len = int(tool_only[0][0].shape[2])
        capsule_indices = _capsule_indices_tool(model, system_len, tool_kv_len)
        payload = {
            "token_length": resource_len,
            "kv_length": tool_kv_len,
            "capsule_indices": capsule_indices,
            "unmask_spans_relative": meta["unmask_spans_relative"],
        }
        if args.resource_cache_layout == "compact":
            payload["active_resource_past_key_values"] = compact_resource_cache(
                tool_only, config, meta, capsule_indices
            )
        else:
            payload["past_key_values"] = cache_to_cpu(tool_only)
        save_torch_atomic(path, payload)
        meta["file"] = str(path.relative_to(out_dir))
        meta["kv_length"] = tool_kv_len
        print(f"resource {index}/{len(catalog['resources'])}: {key[:12]}")

    manifest = {
        "schema_version": "reroute_resource_kv_cache_v3",
        "cache_unit": "resource",
        "data": str(_resolve_file(args.data)),
        "data_sha256": file_sha256(_resolve_file(args.data)),
        "num_samples": len(rows),
        "checkpoint": str(Path(args.checkpoint).expanduser()),
        "capsule_config": str(config_path),
        "dtype": args.dtype,
        "fingerprint": fingerprint,
        "resource_cache_layout": args.resource_cache_layout,
        **catalog,
    }
    manifest_path = out_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    print(
        f"Wrote {manifest_path}: {len(catalog['systems'])} systems, "
        f"{len(catalog['resources'])} resources"
    )
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--capsule-config", required=True)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--cache-unit",
        choices=("resource", "combination"),
        default="resource",
        help="Build independent resource entries or exact dense combination prefixes.",
    )
    parser.add_argument(
        "--resource-cache-layout",
        choices=("full", "compact"),
        default="full",
        help=(
            "For resource caches, store either complete per-resource K/V (Option A) "
            "or the route/token-pruned active-HBM view (Option B)."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
