from transformers.generation.utils import GenerationMixin

class CapsuleGenerationMixin(GenerationMixin):
    pass

import copy
import json
import os
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn


# ── Helpers ───────────────────────────────────────────────────────────────────

def _unwrap_model(model: nn.Module) -> nn.Module:
    """Strip DDP / FSDP / torch.compile wrappers to reach the raw module."""
    # torch.compile wraps in OptimizedModule
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    # FullyShardedDataParallel
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        if isinstance(model, FSDP):
            # Summon full params so we can copy weights out
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp.api import FullOptimStateDictConfig
            with FSDP.state_dict_type(
                model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            ):
                state = model.state_dict()
            return model, state   # caller must load state separately
    except ImportError:
        pass
    # DistributedDataParallel
    if hasattr(model, "module"):
        model = model.module
    return model, None


@contextmanager
def _temporary_mask_generator(model: nn.Module, new_generator):
    """Swap mask_generator on a raw (unwrapped) model, restore on exit."""
    original = model.mask_generator
    model.mask_generator = new_generator
    try:
        yield
    finally:
        model.mask_generator = original


