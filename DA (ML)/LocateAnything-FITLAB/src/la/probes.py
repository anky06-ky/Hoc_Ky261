"""fp16 overflow probes and the weight-range check (SPEC §4.6, turing.md §6.3). Debug only:
every probe forces a GPU sync."""
from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:  # pragma: no cover
    from la.model import ModelHandle

FP16_MAX = 65504.0
FP16_MIN_NORMAL = 6.1e-5
FP16_MIN_SUBNORMAL = 6e-8
PROBE_FLAG_MAX = 2e4            # 3x margin below FP16_MAX (turing.md §6.3 acceptance)


def install_overflow_probes(handle: "ModelHandle") -> tuple[dict, list]:
    """Hooks recording max |x| and a non-finite count per probe point.

    Points: every LLM layer output, down_proj input and MLP output; every ViT block output;
    the mlp1 connector output. Returns (stats, hooks); call `h.remove()` on each hook.
    """
    import torch
    stats: dict[str, dict] = {}

    def rec(name: str, t: Any) -> None:
        if isinstance(t, (tuple, list)):
            t = t[0] if t else None
        if torch.is_tensor(t) and t.is_floating_point() and t.numel():
            s = stats.setdefault(name, {"max": 0.0, "nonfinite": 0, "calls": 0})
            finite = torch.isfinite(t)
            s["nonfinite"] += int((~finite).sum().item())
            vals = t.detach().abs().masked_fill(~finite, 0)
            s["max"] = max(s["max"], float(vals.amax().float().item()))
            s["calls"] += 1

    model = handle.model
    hooks: list = []
    for i, layer in enumerate(model.language_model.model.layers):
        hooks.append(layer.register_forward_hook(
            lambda m, a, o, n=f"llm{i}.out": rec(n, o)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda m, a, n=f"llm{i}.down_in": rec(n, a)))
        hooks.append(layer.mlp.register_forward_hook(
            lambda m, a, o, n=f"llm{i}.mlp_out": rec(n, o)))
    for i, block in enumerate(model.vision_model.encoder.blocks):
        hooks.append(block.register_forward_hook(lambda m, a, o, n=f"vit{i}.out": rec(n, o)))
    hooks.append(model.mlp1.register_forward_hook(lambda m, a, o: rec("mlp1.out", o)))
    return stats, hooks


def summarize_probes(stats: dict, flag_max: float = PROBE_FLAG_MAX, top: int = 10) -> dict:
    """ok is False if any point is flagged, None if no point recorded a call (no data),
    else True."""
    flagged = sorted(n for n, s in stats.items() if s["max"] >= flag_max or s["nonfinite"])
    ranked = sorted(stats.items(), key=lambda kv: -kv[1]["max"])[:top]
    has_data = any(s.get("calls", 0) > 0 for s in stats.values())
    ok: Optional[bool] = False if flagged else (True if has_data else None)
    return {"flag_max": flag_max, "flagged": flagged, "ok": ok,
            "top": [{"name": n, **s} for n, s in ranked],
            "max_overall": max((s["max"] for s in stats.values()), default=0.0),
            "nonfinite_total": sum(s["nonfinite"] for s in stats.values())}


def weight_range_report(model_dir: str, top: int = 5) -> dict:
    """Range of every checkpoint tensor against fp16 limits. CPU only, one tensor at a time.

    Returns max |w| (must be << 65504), the tensors with the largest share of nonzero
    |w| < 6.1e-5 (subnormal in fp16) and counts that would overflow or flush to zero.
    """
    import torch
    from safetensors import safe_open
    with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    rows: list[tuple[float, float, str]] = []
    n_overflow = n_flush = n_params = 0
    for shard in sorted(set(idx["weight_map"].values())):
        with safe_open(os.path.join(model_dir, shard), "pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if not t.is_floating_point():
                    continue
                a = t.float().abs()
                nz = a[a != 0]
                n_params += a.numel()
                n_overflow += int((a > FP16_MAX).sum().item())
                n_flush += int((nz < FP16_MIN_SUBNORMAL).sum().item())
                sub = float((nz < FP16_MIN_NORMAL).float().mean().item()) if nz.numel() else 0.0
                rows.append((float(a.max().item()) if a.numel() else 0.0, sub, key))
    worst_max = max(rows, default=(0.0, 0.0, ""))
    return {"n_tensors": len(rows), "n_params": n_params,
            "max_abs": {"value": worst_max[0], "tensor": worst_max[2]},
            "worst_subnormal_fraction": [{"tensor": k, "fraction": s, "max_abs": m}
                                         for m, s, k in sorted(rows, key=lambda r: -r[1])[:top]],
            "n_overflow_fp16": n_overflow, "n_flush_to_zero_fp16": n_flush,
            "ok": worst_max[0] < FP16_MAX / 10 and n_overflow == 0}
