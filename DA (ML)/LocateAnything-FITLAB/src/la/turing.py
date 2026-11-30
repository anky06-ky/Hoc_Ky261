"""Loading LocateAnything-3B on Turing (sm_75) in float16, plus the Turing patches.

SPEC §4.1, reference code in notes/design/turing.md §3-§6. Every patch is applied from
outside: `$LA_MODEL_DIR` is never modified, and remote modules are found through
`sys.modules[type(obj).__module__]`.

torch and transformers are imported lazily, so `la.turing` (and `TuringPatches`) can be
imported in the torch-free venv.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
import types
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from la.tokens import BLOCK_SIZE

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from la.model import ModelHandle

FORBIDDEN_BACKENDS = ("flash_attn", "magi_attention")


@dataclass
class TuringPatches:
    vit_sdpa: bool = True          # turing.md §4.1 (modeling_vit.py:124-153, dict at :187-191)
    slice_lm_head: bool = True     # turing.md §4.2 (modeling_qwen2.py:1495-1496)
    share_rope: bool = True        # turing.md §4.3
    fp32_residual: bool = False    # turing.md §6.4b
    fp32_mlp_layers: tuple[int, ...] = ()   # turing.md §6.4a (requires fp32_residual=True)

    def __post_init__(self) -> None:
        self.fp32_mlp_layers = tuple(int(i) for i in self.fp32_mlp_layers)
        if self.fp32_mlp_layers and not self.fp32_residual:
            raise ValueError("fp32_mlp_layers requires fp32_residual=True (turing.md §6.4a)")

    def to_json(self) -> dict:
        return {"vit_sdpa": self.vit_sdpa, "slice_lm_head": self.slice_lm_head,
                "share_rope": self.share_rope, "fp32_residual": self.fp32_residual,
                "fp32_mlp_layers": list(self.fp32_mlp_layers)}

    @classmethod
    def from_any(cls, obj: Any) -> "TuringPatches":
        """From None, a TuringPatches, a dict, or any object with the same attributes
        (for example D's PatchesCfg)."""
        if obj is None:
            return cls()
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls(**obj)
        names = ("vit_sdpa", "slice_lm_head", "share_rope", "fp32_residual", "fp32_mlp_layers")
        return cls(**{n: getattr(obj, n) for n in names if hasattr(obj, n)})


def assert_no_forbidden_backends() -> None:
    for name in FORBIDDEN_BACKENDS:
        if importlib.util.find_spec(name) is not None:
            raise RuntimeError(f"{name} is installed; it must not be present on Turing "
                               f"(turing.md §1). Uninstall it from this env.")


def resolve_dtype(dtype: Any) -> "torch.dtype":
    """torch.float16 / torch.float32 from a dtype or its name. bfloat16 is always rejected."""
    import torch
    if dtype is None:
        return torch.float16
    if isinstance(dtype, str):
        table = {"float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
                 "float32": torch.float32, "fp32": torch.float32, "float": torch.float32}
        if dtype not in table:
            raise ValueError(f"dtype {dtype!r} not allowed on Turing; use float16 or float32")
        return table[dtype]
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(f"dtype {dtype} not allowed on Turing; use float16 or float32 "
                         f"(bfloat16 is never used on Turing)")
    return dtype


# --- loader -------------------------------------------------------------------------------

def load_turing(model_dir: str, dtype: Any = None, device: str = "cuda",
                patches: Optional[TuringPatches] = None,
                in_token_limit: Optional[int] = None) -> "ModelHandle":
    """Tokenizer + processor + model in fp16 (default) or fp32 with SDPA and the patches."""
    return _load(model_dir, dtype, device, patches, in_token_limit, adapter_dir=None)


def _load(model_dir: str, dtype: Any, device: str, patches: Optional[TuringPatches],
          in_token_limit: Optional[int], adapter_dir: Optional[str],
          gpu_budget_gb: Optional[float] = None,
          offload_reserve_gb: float = 2.0,
          before_place: Optional[Callable[[], None]] = None) -> "ModelHandle":
    from transformers import AutoModel, AutoProcessor, AutoTokenizer
    from la.model import ModelHandle

    assert_no_forbidden_backends()
    tdtype = resolve_dtype(dtype)
    patches = TuringPatches.from_any(patches)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    proc_kwargs: dict = {"trust_remote_code": True}
    if in_token_limit is not None:
        proc_kwargs["in_token_limit"] = int(in_token_limit)
    processor = AutoProcessor.from_pretrained(model_dir, **proc_kwargs)
    if in_token_limit is not None:
        # The kwarg route through ProcessorMixin is untested (io.md §8 item 5); set it directly.
        processor.image_processor.in_token_limit = int(in_token_limit)
    effective_limit = int(processor.image_processor.in_token_limit)

    model = AutoModel.from_pretrained(
        model_dir,
        dtype=tdtype,                    # never bfloat16 (README.md:333, config.json torch_dtype)
        attn_implementation="sdpa",      # overrides config.json "_attn_implementation": "magi"
        trust_remote_code=True,
    ).eval()
    if gpu_budget_gb is None:
        model = _place_retrying(model, device, patches, adapter_dir, before_place)
        offload_report = None
    else:
        if before_place is not None:
            before_place()               # e.g. wait for VRAM with the weights already in RAM
        model, offload_report = _place_offloaded(model, device, patches, adapter_dir,
                                                 gpu_budget_gb, offload_reserve_gb)
    adapter = adapter_dir

    handle = _make_handle(model, tokenizer, processor, tdtype, device, effective_limit, patches)
    handle.adapter = adapter
    apply_runtime_patches(handle)
    handle.backend_report = check_backends(handle)
    if offload_report is not None:
        handle.backend_report["offload"] = offload_report.to_json()
    return handle


PLACE_OOM_TRIES = 20


def _place_retrying(model: Any, device: Any, patches: TuringPatches, adapter_dir: Optional[str],
                    before_place: Optional[Callable[[], None]],
                    tries: int = PLACE_OOM_TRIES) -> Any:
    """before_place() then _place(); on a CUDA OOM during the move itself (the shared GPU filled
    up between the VRAM check and the copy) move the weights back to RAM, release the cache and
    wait again instead of failing the job and reloading from NFS. The adapter merge runs only
    after a complete move, so a retry never merges twice."""
    import torch
    for attempt in range(1, tries + 1):
        if before_place is not None:
            before_place()               # e.g. wait for VRAM (and reserve) with the weights in RAM
        if patches.share_rope:
            share_rope_cache(model)
        try:
            model = model.to(device)
        except torch.cuda.OutOfMemoryError:
            if before_place is None or attempt == tries:
                raise
            model = model.to("cpu")
            torch.cuda.empty_cache()
            print(f"[gpu] CUDA OOM while moving the weights (try {attempt}/{tries}); "
                  f"back in RAM, waiting for VRAM again", flush=True)
            continue
        return _place(model, device, patches, adapter_dir)   # already on device: merge + rope
    raise AssertionError("unreachable")


def _place(model: Any, device: Any, patches: TuringPatches, adapter_dir: Optional[str]) -> Any:
    """Move to the device, merge the adapter, share the RoPE cache (in that order)."""
    if patches.share_rope:
        share_rope_cache(model)          # lowers the host-side copy only
    model = model.to(device)             # Module._apply re-creates one buffer per module
    if adapter_dir is not None:
        _merge_adapter(model, adapter_dir)
    if patches.share_rope:
        share_rope_cache(model)          # after every .to(): this is the one that saves VRAM
    return model


def _place_offloaded(model: Any, device: Any, patches: TuringPatches, adapter_dir: Optional[str],
                     gpu_budget_gb: float, reserve_gb: float) -> tuple:
    """Like _place, but merges the adapter on CPU and offloads decoder layers (la.offload)."""
    from la.offload import place_with_offload
    if adapter_dir is not None:
        _merge_adapter(model, adapter_dir)
    if patches.share_rope:
        share_rope_cache(model)          # place_with_offload keeps shared buffers shared
    report = place_with_offload(model, device, gpu_budget_gb * 1024, reserve_gb * 1024)
    return model, report


def _make_handle(model: Any, tokenizer: Any, processor: Any, dtype: Any, device: str,
                 in_token_limit: int, patches: TuringPatches) -> "ModelHandle":
    from la.model import ModelHandle
    modeling_mod = sys.modules[type(model).__module__]
    return ModelHandle(
        model=model, tokenizer=tokenizer, processor=processor, dtype=dtype, device=device,
        modeling_mod=modeling_mod,
        gen_utils_mod=importlib.import_module(modeling_mod.sample_tokens.__module__),
        vit_mod=sys.modules[type(model.vision_model).__module__],
        qwen2_mod=sys.modules[type(model.language_model.model).__module__],
        in_token_limit=in_token_limit, patches=patches)


def _merge_adapter(model: Any, adapter_dir: str) -> None:
    """Merge a PEFT LoRA adapter into the language model (training.md §7): generate is
    never called through a PEFT wrapper. Uses peft when installed, else `merge_lora_weights`
    (same file format, written by peft or by la.train.lora)."""
    if importlib.util.find_spec("peft") is None:
        merge_lora_weights(model.language_model, adapter_dir)
        return
    from peft import PeftModel
    wrapped = PeftModel.from_pretrained(model.language_model, adapter_dir)
    model.language_model = wrapped.merge_and_unload()


_LORA_UNSUPPORTED = ("use_dora", "fan_in_fan_out", "rank_pattern", "alpha_pattern",
                     "layers_to_transform", "modules_to_save")


def merge_lora_weights(lm: Any, adapter_dir: str) -> int:
    """Fold a plain LoRA adapter (adapter_config.json + adapter_model.safetensors, PEFT key
    layout `base_model.model.<module>.lora_{A,B}.weight`) into the nn.Linear weights of `lm`:
    W += B @ A * scaling, computed in fp32. Returns the number of merged modules.

    Only the options la.train.lora writes are supported; anything else raises rather than
    merging something different from what peft would.
    """
    import json
    import os

    import torch
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, "adapter_config.json")) as fh:
        cfg = json.load(fh)
    if cfg.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"{adapter_dir}: peft_type {cfg.get('peft_type')!r} is not LORA")
    bad = [k for k in _LORA_UNSUPPORTED if cfg.get(k)]
    if bad:
        raise ValueError(f"{adapter_dir}: unsupported adapter options {bad}; install peft")
    if cfg.get("bias", "none") != "none":
        raise ValueError(f"{adapter_dir}: bias={cfg.get('bias')!r} unsupported; install peft")
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    scaling = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    prefix = "base_model.model."
    pairs: dict[str, dict[str, Any]] = {}
    for key, t in sd.items():
        if not key.startswith(prefix) or not key.endswith(".weight"):
            raise KeyError(f"{adapter_dir}: unexpected key {key!r}")
        body = key[len(prefix):-len(".weight")]
        for part in ("lora_A", "lora_B"):
            if body.endswith("." + part):
                pairs.setdefault(body[:-len(part) - 1], {})[part] = t
                break
        else:
            raise KeyError(f"{adapter_dir}: unexpected key {key!r}")
    with torch.no_grad():
        for name, ab in pairs.items():
            if set(ab) != {"lora_A", "lora_B"}:
                raise KeyError(f"{adapter_dir}: {name} lacks lora_A or lora_B")
            lin = lm.get_submodule(name)
            w = lin.weight
            delta = (ab["lora_B"].float() @ ab["lora_A"].float()) * scaling
            if tuple(delta.shape) != tuple(w.shape):
                raise ValueError(f"{name}: delta {tuple(delta.shape)} vs weight {tuple(w.shape)}")
            w.copy_((w.float() + delta.to(w.device)).to(w.dtype))
    return len(pairs)


def apply_runtime_patches(handle: "ModelHandle") -> None:
    """Patches that act after the model is on its device (ViT SDPA, lm_head, fp32 islands)."""
    p = handle.patches
    if p.vit_sdpa:
        patch_vit_sdpa(handle)
    if p.fp32_residual:
        patch_fp32_residual(handle)
    if p.fp32_mlp_layers:
        patch_mlp_fp32(handle, p.fp32_mlp_layers)
    if p.slice_lm_head or p.fp32_residual:
        # With fp32_residual the hook is also what casts the final hidden states back to fp16.
        install_lm_head_window(handle)


# --- 4.1 ViT SDPA ---------------------------------------------------------------------------

def _vit_sdpa_varlen(q: "torch.Tensor", k: "torch.Tensor", v: "torch.Tensor",
                     q_cu_seqlens: Optional["torch.Tensor"] = None,
                     k_cu_seqlens: Optional["torch.Tensor"] = None) -> "torch.Tensor":
    """Per-image 4-D SDPA without a mask; equal to the block-diagonal masked version.

    q, k, v: (T, H, D), images packed along T; q_cu_seqlens == k_cu_seqlens (self-attention).
    """
    import torch
    import torch.nn.functional as F
    if q_cu_seqlens is None:
        bounds = [0, q.shape[0]]
    else:
        bounds = [int(b) for b in q_cu_seqlens.tolist()]
    outs = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        qi = q[s:e].transpose(0, 1).unsqueeze(0)   # (1, H, n, D): mem-efficient eligible
        ki = k[s:e].transpose(0, 1).unsqueeze(0)
        vi = v[s:e].transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(qi, ki, vi)
        outs.append(o.squeeze(0).transpose(0, 1).reshape(e - s, -1))
    return torch.cat(outs, dim=0)


def patch_vit_sdpa(handle: "ModelHandle") -> None:
    """Route the MoonViT "sdpa" and "eager" entries to `_vit_sdpa_varlen`.

    The table is module-global (modeling_vit.py:187-191) and read at call time (:463).
    "eager" is routed too: it is O(N^2) and adds a bool mask (latent bug at :178).
    """
    table = handle.vit_mod.VL_VISION_ATTENTION_FUNCTIONS
    if not hasattr(handle.vit_mod, "_la_orig_vit_functions"):
        handle.vit_mod._la_orig_vit_functions = dict(table)
    table["sdpa"] = _vit_sdpa_varlen
    table["eager"] = _vit_sdpa_varlen


def unpatch_vit_sdpa(handle: "ModelHandle") -> None:
    orig = getattr(handle.vit_mod, "_la_orig_vit_functions", None)
    if orig is not None:
        handle.vit_mod.VL_VISION_ATTENTION_FUNCTIONS.update(orig)


# --- 4.2 lm_head window -----------------------------------------------------------------------

def install_lm_head_window(handle: "ModelHandle") -> Any:
    """Forward pre-hook on language_model.lm_head: keep the last `handle.lm_head_window` rows
    (read at call time) and cast to the weight dtype. A no-op in train mode.

    Slicing only happens when `handle.patches.slice_lm_head` is set; otherwise the hook only
    casts (needed by fp32_residual). Returns the RemovableHandle, also kept on the handle.
    """
    remove_lm_head_window(handle)
    lm_head = handle.model.language_model.lm_head

    def pre_hook(mod: Any, args: tuple) -> Optional[tuple]:
        if mod.training or not args:
            return None
        h = args[0]
        if handle.patches.slice_lm_head and h.dim() == 3:
            k = int(handle.lm_head_window)
            if k < BLOCK_SIZE:
                raise ValueError(f"lm_head_window={k} < BLOCK_SIZE={BLOCK_SIZE}")
            if h.shape[1] > k:
                h = h[:, -k:, :]
        if h.dtype != mod.weight.dtype:
            h = h.to(mod.weight.dtype)
        return (h,) + tuple(args[1:])

    hook = lm_head.register_forward_pre_hook(pre_hook)
    handle._lm_head_hook = hook
    return hook


def remove_lm_head_window(handle: "ModelHandle") -> None:
    hook = getattr(handle, "_lm_head_hook", None)
    if hook is not None:
        hook.remove()
        handle._lm_head_hook = None


@contextlib.contextmanager
def unpatched(handle: "ModelHandle") -> Iterator["ModelHandle"]:
    """Temporarily run the stock ViT attention and full-length lm_head (smoke step 3).

    The shared RoPE cache stays: its tables are value-identical to the per-layer copies, so it
    cannot change tokens. fp32 islands cannot be undone and are refused here.
    """
    p = handle.patches
    if p.fp32_residual or p.fp32_mlp_layers:
        raise RuntimeError("unpatched() is not supported with fp32 islands")
    had_vit = p.vit_sdpa
    had_hook = getattr(handle, "_lm_head_hook", None) is not None
    if had_vit:
        unpatch_vit_sdpa(handle)
    if had_hook:
        remove_lm_head_window(handle)
    try:
        yield handle
    finally:
        if had_vit:
            patch_vit_sdpa(handle)
        if had_hook:
            install_lm_head_window(handle)


# --- 4.3 shared RoPE cache --------------------------------------------------------------------

def share_rope_cache(model: Any) -> None:
    """Point every layer's cos/sin cache at layer 0's (36 identical copies -> 1).

    `nn.Module.to()` / `_apply` replaces each module's buffer with its own `fn(buf)`, which
    splits a shared buffer back into per-layer copies. Call this again after every move.
    """
    layers = model.language_model.model.layers
    r0 = layers[0].self_attn.rotary_emb
    for layer in layers[1:]:
        r = layer.self_attn.rotary_emb
        r.cos_cached = r0.cos_cached     # nn.Module.__setattr__ updates _buffers in place
        r.sin_cached = r0.sin_cached


def rope_cache_shared(model: Any) -> bool:
    """True iff every layer's cos/sin cache has the same storage as layer 0's."""
    layers = model.language_model.model.layers
    r0 = layers[0].self_attn.rotary_emb
    return all(layer.self_attn.rotary_emb.cos_cached.data_ptr() == r0.cos_cached.data_ptr()
               and layer.self_attn.rotary_emb.sin_cached.data_ptr() == r0.sin_cached.data_ptr()
               for layer in layers[1:])


# --- 6.4 fp32 islands ---------------------------------------------------------------------------

def _decoder_forward_fp32_residual(self: Any, hidden_states: Any, attention_mask: Any = None,
                                   position_ids: Any = None, past_key_value: Any = None,
                                   output_attentions: bool = False, use_cache: bool = False,
                                   **kwargs: Any) -> tuple:
    """Qwen2DecoderLayer.forward (modeling_qwen2.py:955-1013) with an fp32 residual stream."""
    wdt = self.mlp.gate_proj.weight.dtype
    residual = hidden_states.float()
    h = self.input_layernorm(hidden_states).to(wdt)      # RMSNorm computes in fp32 inside
    h, attn_w, present = self.self_attn(hidden_states=h, attention_mask=attention_mask,
                                        position_ids=position_ids, past_key_value=past_key_value,
                                        output_attentions=output_attentions, use_cache=use_cache)
    hidden = residual + h.float()
    h = self.post_attention_layernorm(hidden).to(wdt)
    hidden = hidden + self.mlp(h).float()
    out: tuple = (hidden,)
    if output_attentions:
        out += (attn_w,)
    if use_cache:
        out += (present,)
    return out


def patch_fp32_residual(handle: "ModelHandle") -> None:
    """Per-instance forward replacement on every decoder layer (turing.md §6.4b). The final
    norm then returns fp32; the lm_head pre-hook casts it back to the weight dtype."""
    for layer in handle.model.language_model.model.layers:
        layer.forward = types.MethodType(_decoder_forward_fp32_residual, layer)


def _mlp_forward_fp32(self: Any, x: Any) -> Any:
    import torch.nn.functional as F
    g = self.act_fn(self.gate_proj(x).float())
    u = self.up_proj(x).float()
    return F.linear(g * u, self.down_proj.weight.float())   # fp32 out


def patch_mlp_fp32(handle: "ModelHandle", layer_ids: tuple[int, ...]) -> None:
    """fp32 MLP for the given layers (turing.md §6.4a); needs patch_fp32_residual."""
    layers = handle.model.language_model.model.layers
    for i in layer_ids:
        mlp = layers[int(i)].mlp
        mlp.forward = types.MethodType(_mlp_forward_fp32, mlp)


# --- checks -----------------------------------------------------------------------------------

def check_backends(handle: "ModelHandle") -> dict:
    """Assert SDPA on LLM and ViT and that every parameter has handle.dtype."""
    model = handle.model
    llm = model.language_model.model
    llm_attn = getattr(llm, "_attn_implementation", None) or llm.config._attn_implementation
    if llm_attn != "sdpa":
        raise AssertionError(f"LLM attention is {llm_attn!r}, expected 'sdpa'")
    attn_classes = sorted({type(layer.self_attn).__name__ for layer in llm.layers})
    if attn_classes != ["Qwen2SdpaAttention"]:
        raise AssertionError(f"LLM attention classes {attn_classes}, expected Qwen2SdpaAttention")
    vit_impls = sorted({b.attn_implementation for b in model.vision_model.encoder.blocks})
    if vit_impls != ["sdpa"]:
        raise AssertionError(f"ViT attention {vit_impls}, expected ['sdpa']")
    bad = [n for n, p in model.named_parameters() if p.dtype != handle.dtype]
    if bad:
        raise AssertionError(f"{len(bad)} parameters are not {handle.dtype}: {bad[:5]}")
    rope_shared = rope_cache_shared(model)
    if handle.patches.share_rope and not rope_shared:
        raise AssertionError("share_rope is on but the layers hold separate RoPE caches "
                             "(was the model moved after share_rope_cache?)")
    vit_fn = handle.vit_mod.VL_VISION_ATTENTION_FUNCTIONS["sdpa"]
    lm = model.language_model
    tied = lm.lm_head.weight.data_ptr() == lm.model.embed_tokens.weight.data_ptr()
    return {"llm_attn": f"sdpa ({attn_classes[0]})",
            "vit_attn": "sdpa (patched per-image 4-D)" if vit_fn is _vit_sdpa_varlen
            else f"sdpa (stock {getattr(vit_fn, '__name__', vit_fn)})",
            "dtype": str(handle.dtype).replace("torch.", ""),
            "lm_head_tied": bool(tied),
            "rope_shared": bool(rope_shared),
            "patches": handle.patches.to_json()}
