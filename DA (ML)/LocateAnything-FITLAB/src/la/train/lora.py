"""LoRA on the language model (training.md §5, §6).

Two backends with the same on-disk format (PEFT `save_pretrained`: adapter_config.json +
adapter_model.safetensors, keys `base_model.model.<module>.lora_{A,B}.weight`):
- "peft": `peft.get_peft_model(language_model, LoraConfig(..., task_type="CAUSAL_LM"))`.
- "minimal": a vendored LoRA linear with PEFT's parameter names, used when peft is absent
  (CPU tests) or when asked for explicitly.
Both inject LoRA layers into `handle.model.language_model` in place, so the model keeps
working without the wrapper; the wrapper exposes `.base_model.model` like PEFT.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
from typing import Any, Iterator, Optional, Sequence

import torch
from torch import nn

ADAPTER_NAME = "default"
CONFIG_FILE = "adapter_config.json"
WEIGHTS_FILE = "adapter_model.safetensors"
_DTYPES = {"float32": torch.float32, "float16": torch.float16}


def peft_available() -> bool:
    return importlib.util.find_spec("peft") is not None


class LoRALinear(nn.Module):
    """y = base(x) + B(A(dropout(x))) * alpha / r, with PEFT's attribute layout."""

    def __init__(self, base_layer: nn.Linear, r: int, alpha: int, dropout: float) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("r must be positive")
        self.base_layer = base_layer
        self.r = r
        self.scaling = alpha / r
        self.lora_dropout = nn.ModuleDict({ADAPTER_NAME: nn.Dropout(dropout) if dropout > 0 else nn.Identity()})
        dev = base_layer.weight.device
        self.lora_A = nn.ModuleDict({ADAPTER_NAME: nn.Linear(base_layer.in_features, r, bias=False,
                                                             device=dev, dtype=torch.float32)})
        self.lora_B = nn.ModuleDict({ADAPTER_NAME: nn.Linear(r, base_layer.out_features, bias=False,
                                                             device=dev, dtype=torch.float32)})
        nn.init.kaiming_uniform_(self.lora_A[ADAPTER_NAME].weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B[ADAPTER_NAME].weight)

    @property
    def weight(self) -> torch.Tensor:          # some callers read .weight of a projection
        return self.base_layer.weight

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        a, b = self.lora_A[ADAPTER_NAME], self.lora_B[ADAPTER_NAME]
        h = self.lora_dropout[ADAPTER_NAME](x)
        if not torch.is_autocast_enabled(x.device.type):
            h = h.to(a.weight.dtype)
        delta = b(a(h)) * self.scaling
        return out + delta.to(out.dtype)


class _MiniLoraModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model


class MiniPeftModel(nn.Module):
    """Stand-in for `PeftModelForCausalLM`: `.base_model.model` is the injected module."""

    def __init__(self, model: nn.Module, config: dict) -> None:
        super().__init__()
        self.base_model = _MiniLoraModel(model)
        self.lora_config = dict(config)

    def get_base_model(self) -> nn.Module:
        return self.base_model.model

    def forward(self, *args, **kwargs):
        return self.base_model.model(*args, **kwargs)


def _matches(name: str, targets: Sequence[str]) -> bool:
    return any(name == t or name.endswith("." + t) for t in targets)


def inject_lora(module: nn.Module, targets: Sequence[str], r: int, alpha: int,
                dropout: float) -> MiniPeftModel:
    """Vendored LoRA: replace every nn.Linear whose name ends with a target by LoRALinear."""
    hits = [(n, m) for n, m in module.named_modules() if isinstance(m, nn.Linear) and _matches(n, targets)]
    if not hits:
        raise ValueError(f"no nn.Linear matches LoRA targets {list(targets)}")
    for name, lin in hits:
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, LoRALinear(lin, r, alpha, dropout))
    cfg = lora_config_dict(r, alpha, dropout, targets)
    return MiniPeftModel(module, cfg)


def lora_config_dict(r: int, alpha: int, dropout: float, targets: Sequence[str],
                     base_model_name_or_path: Optional[str] = None) -> dict:
    """adapter_config.json content that `peft.LoraConfig.from_pretrained` accepts."""
    return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": int(r), "lora_alpha": int(alpha),
            "lora_dropout": float(dropout), "target_modules": list(targets), "bias": "none",
            "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True,
            "modules_to_save": None, "use_rslora": False, "use_dora": False,
            "layers_to_transform": None, "layers_pattern": None, "rank_pattern": {},
            "alpha_pattern": {}, "base_model_name_or_path": base_model_name_or_path, "revision": None}


def trainable_parameters(peft_lm: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in peft_lm.named_parameters() if p.requires_grad]


def _finalize_trainable(root: nn.Module, peft_lm: nn.Module) -> None:
    for p in root.parameters():
        p.requires_grad_(False)
    for n, p in peft_lm.named_parameters():
        if ".lora_A." in n or ".lora_B." in n:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            p.requires_grad_(True)
    tr = trainable_parameters(peft_lm)
    if not tr:
        raise RuntimeError("no trainable LoRA parameters")
    bad = [n for n, p in tr if p.dtype != torch.float32]
    if bad:
        raise RuntimeError(f"trainable params must be fp32 (GradScaler): {bad[:3]}")


def attach_lora(handle: Any, r: int, alpha: int, dropout: float, targets: Sequence[str],
                seed: int, backend: str = "auto") -> Any:
    """Inject LoRA into `handle.model.language_model`; freeze everything else.

    backend: "auto" (peft if installed, else minimal) | "peft" | "minimal".
    Never sets config.use_llm_lora (that wraps before weights load,
    modeling_locateanything.py:148-150). `handle.model.language_model` stays the plain
    (injected) Qwen2ForCausalLM, so generate() never runs through a PEFT wrapper.
    """
    if backend not in ("auto", "peft", "minimal"):
        raise ValueError(backend)
    use_peft = backend == "peft" or (backend == "auto" and peft_available())
    torch.manual_seed(seed)
    lm = handle.model.language_model
    if use_peft:
        import peft
        cfg = peft.LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                              target_modules=list(targets), task_type="CAUSAL_LM")
        peft_lm = peft.get_peft_model(lm, cfg)
        handle.model.language_model = peft_lm.base_model.model     # keep the plain module in place
    else:
        peft_lm = inject_lora(lm, targets, r, alpha, dropout)
    _finalize_trainable(handle.model, peft_lm)
    return peft_lm


def is_peft_model(peft_lm: Any) -> bool:
    return not isinstance(peft_lm, MiniPeftModel) and hasattr(peft_lm, "peft_config")


def _saved_key(name: str) -> str:
    return name.replace(f".{ADAPTER_NAME}.", ".")


def lora_state_dict(peft_lm: nn.Module) -> dict[str, torch.Tensor]:
    """LoRA weights with PEFT's saved key names (adapter name stripped)."""
    return {_saved_key(n): p.detach() for n, p in peft_lm.named_parameters()
            if ".lora_A." in n or ".lora_B." in n}


def load_lora_state_dict(peft_lm: nn.Module, sd: dict[str, torch.Tensor], strict: bool = True) -> None:
    params = {_saved_key(n): p for n, p in peft_lm.named_parameters() if ".lora_A." in n or ".lora_B." in n}
    missing = sorted(set(params) - set(sd))
    unexpected = sorted(set(sd) - set(params))
    if strict and (missing or unexpected):
        raise KeyError(f"adapter mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
    with torch.no_grad():
        for k, p in params.items():
            if k in sd:
                p.copy_(sd[k].to(device=p.device, dtype=p.dtype))


def _adapter_config(peft_lm: Any) -> dict:
    if is_peft_model(peft_lm):
        c = peft_lm.peft_config[ADAPTER_NAME]
        d = c.to_dict()
        for k, v in list(d.items()):
            if isinstance(v, set):
                d[k] = sorted(v)
        if hasattr(d.get("peft_type"), "value"):
            d["peft_type"] = d["peft_type"].value
        if hasattr(d.get("task_type"), "value"):
            d["task_type"] = d["task_type"].value
        return d
    return dict(peft_lm.lora_config)


def save_adapter(peft_lm: Any, out_dir: str, dtype: str = "float32") -> None:
    """Write adapter_config.json + adapter_model.safetensors (PEFT save_pretrained format)."""
    from safetensors.torch import save_file
    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)} (never bfloat16)")
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.to(_DTYPES[dtype]).contiguous().cpu() for k, v in lora_state_dict(peft_lm).items()}
    tmp = os.path.join(out_dir, WEIGHTS_FILE + ".tmp")
    save_file(sd, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(out_dir, WEIGHTS_FILE))
    with open(os.path.join(out_dir, CONFIG_FILE), "w") as f:
        json.dump(_adapter_config(peft_lm), f, indent=2, default=str)


def load_adapter_weights(peft_lm: Any, adapter_dir: str) -> None:
    """Load weights written by `save_adapter` into an already-attached adapter (resume)."""
    from safetensors.torch import load_file
    load_lora_state_dict(peft_lm, load_file(os.path.join(adapter_dir, WEIGHTS_FILE)))


def _lora_dropout_modules(peft_lm: nn.Module) -> list[nn.Module]:
    return [m for n, m in peft_lm.named_modules() if n.endswith(f"lora_dropout.{ADAPTER_NAME}")]


@contextlib.contextmanager
def lora_dropout_off(peft_lm: nn.Module) -> Iterator[None]:
    """Held-out loss: keep train mode (training mask) but disable LoRA dropout (training.md §4)."""
    mods = _lora_dropout_modules(peft_lm)
    prev = [m.training for m in mods]
    for m in mods:
        m.train(False)
    try:
        yield
    finally:
        for m, t in zip(mods, prev):
            m.train(t)


@contextlib.contextmanager
def generation_view(handle: Any, peft_lm: Any) -> Iterator[Any]:
    """Use the training model for generation without merging (no fp16 merge drift).

    Sets handle.model.language_model to the injected module (LoRA layers stay active),
    switches to eval (inference mask path, LoRA dropout off), disables grad, and turns the
    lm_head window on (A's hook slices only when handle.patches.slice_lm_head is set; it is
    off while training). Restores modules, train flags and the hook state afterwards.
    """
    model = handle.model
    prev_lm = model.language_model
    prev_training = {id(m): m.training for m in model.modules()}
    patches = getattr(handle, "patches", None)
    prev_slice = getattr(patches, "slice_lm_head", None)
    installed = False
    model.language_model = peft_lm.base_model.model
    model.eval()
    if patches is not None:
        patches.slice_lm_head = True
        if getattr(handle, "_lm_head_hook", None) is None:
            from la.turing import install_lm_head_window
            install_lm_head_window(handle)
            installed = True
    try:
        with torch.no_grad():
            yield handle
    finally:
        if installed:
            from la.turing import remove_lm_head_window
            remove_lm_head_window(handle)
        if patches is not None:
            patches.slice_lm_head = prev_slice
        model.language_model = prev_lm
        for m in model.modules():
            m.training = prev_training.get(id(m), m.training)


@contextlib.contextmanager
def lora_disabled(peft_lm: Any) -> Iterator[None]:
    """Run the base model only (sanity checks: step-0 loss with B=0 must equal the base loss)."""
    if is_peft_model(peft_lm):
        with peft_lm.disable_adapter():
            yield
        return
    layers = [m for m in peft_lm.modules() if isinstance(m, LoRALinear)]
    prev = [m.scaling for m in layers]
    for m in layers:
        m.scaling = 0.0
    try:
        yield
    finally:
        for m, s in zip(layers, prev):
            m.scaling = s
