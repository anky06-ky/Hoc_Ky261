"""Switchable LoRA for C3b: the adapter is active only inside the refinement pass.

`SwitchableLoRALinear` is `la.train.lora.LoRALinear` (same parameter names, so checkpoints,
`save_adapter`, `export_adapter_fp16` and `load_lora_state_dict` work unchanged) whose
forward skips the LoRA branch entirely unless the shared `LoraSwitch` is on. With the switch
off the language model is bit-identical to stock (no extra matmuls), so the drafting
forwards, the AR stream and the KV cache stay stock, and only the refine window sees the
adapter (notes/design/c3b_refine.md §2).
"""
from __future__ import annotations

import contextlib
import json
import os
from typing import Any, Iterator, Optional, Sequence

import torch
from torch import nn

from la.train.lora import (CONFIG_FILE, WEIGHTS_FILE, LoRALinear, MiniPeftModel, _finalize_trainable,
                           _matches, load_lora_state_dict, lora_config_dict)

SWITCH_ATTR = "_la_refine_switch"


class LoraSwitch:
    """Shared on/off flag. `locked_on` (joint C2+C3b training, or an adapter that is merged
    anyway) keeps the adapter active in every pass: `enabled(False)` is then a no-op."""

    def __init__(self, locked_on: bool = False) -> None:
        self.locked_on = locked_on
        self.on = locked_on

    @contextlib.contextmanager
    def enabled(self, on: bool = True) -> Iterator[None]:
        prev = self.on
        self.on = bool(on) or self.locked_on
        try:
            yield
        finally:
            self.on = prev


class SwitchableLoRALinear(LoRALinear):
    def __init__(self, base_layer: nn.Linear, r: int, alpha: int, dropout: float,
                 switch: LoraSwitch) -> None:
        super().__init__(base_layer, r, alpha, dropout)
        self.__dict__["_switch"] = switch          # plain attribute, not a submodule

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._switch.on:
            return self.base_layer(x)
        return super().forward(x)


def inject_switchable(module: nn.Module, targets: Sequence[str], r: int, alpha: int,
                      dropout: float) -> tuple[MiniPeftModel, LoraSwitch]:
    """Replace every target nn.Linear of `module` by a SwitchableLoRALinear (switch off)."""
    if find_switch(module) is not None:
        raise RuntimeError("module already has a switchable LoRA")
    switch = LoraSwitch()
    hits = [(n, m) for n, m in module.named_modules() if isinstance(m, nn.Linear) and _matches(n, targets)]
    if not hits:
        raise ValueError(f"no nn.Linear matches LoRA targets {list(targets)}")
    for name, lin in hits:
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, SwitchableLoRALinear(lin, r, alpha, dropout, switch))
    module.__dict__[SWITCH_ATTR] = switch
    return MiniPeftModel(module, lora_config_dict(r, alpha, dropout, targets)), switch


def find_switch(module: Any) -> Optional[LoraSwitch]:
    return getattr(module, "__dict__", {}).get(SWITCH_ATTR)


def remove_switchable(module: nn.Module) -> int:
    """Put the base nn.Linear layers back; returns how many were replaced."""
    hits = [(n, m) for n, m in module.named_modules() if isinstance(m, SwitchableLoRALinear)]
    for name, m in hits:
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, m.base_layer)
    module.__dict__.pop(SWITCH_ATTR, None)
    return len(hits)


def attach_switchable_lora(handle: Any, r: int, alpha: int, dropout: float, targets: Sequence[str],
                           seed: int) -> tuple[MiniPeftModel, LoraSwitch]:
    """Training: switchable LoRA in `handle.model.language_model`, everything else frozen."""
    torch.manual_seed(seed)
    peft_lm, switch = inject_switchable(handle.model.language_model, targets, r, alpha, dropout)
    _finalize_trainable(handle.model, peft_lm)
    return peft_lm, switch


def load_switchable_adapter(lm: nn.Module, adapter_dir: str) -> LoraSwitch:
    """Inference: inject a saved adapter (PEFT layout, `la.train.lora.save_adapter`) unmerged."""
    from safetensors.torch import load_file
    with open(os.path.join(adapter_dir, CONFIG_FILE)) as f:
        c = json.load(f)
    targets = c["target_modules"]
    if isinstance(targets, str):
        targets = [targets]
    peft_lm, switch = inject_switchable(lm, targets, int(c["r"]), int(c["lora_alpha"]), 0.0)
    load_lora_state_dict(peft_lm, load_file(os.path.join(adapter_dir, WEIGHTS_FILE)))
    for p in peft_lm.parameters():
        p.requires_grad_(False)
    return switch


__all__ = ["LoraSwitch", "SwitchableLoRALinear", "inject_switchable", "find_switch",
           "remove_switchable", "attach_switchable_lora", "load_switchable_adapter", "SWITCH_ATTR"]
