"""`ControlledDecoder`: the C7 controller as an eval decoding variant.

Registration without touching `la.decoding` / `la.config`: `la.runner.eval.evaluate` takes a
`_build_decoder` hook. `c7_builder(controllers)` returns one that builds a `ControlledDecoder`
for the variant names listed in `controllers` and defers every other variant to the stock
builder. scripts/c7_eval.py uses it (variants of the eval YAML stay plain `loop: stock`
entries; their controller specs live in the YAML's `c7.controllers` block).

Optional one-line hooks the lead can add later (NOT done here, decoding/ and config.py belong
to other owners):
  la/config.py          LOOPS = ("stock", "instrumented", "controlled") and accept a
                        `controller:` mapping in VariantCfg;
  la/decoding/__init__  in build_decoder: `if loop == "controlled": from la.control.decoder
                        import ControlledDecoder; return ControlledDecoder.from_spec(name,
                        variant.controller, handle)`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

from la.control.params import VerifyParams


@dataclass
class ControllerCfg:
    policy: Any = field(default_factory=lambda: {"kind": "stock_hybrid"})
    actions: Optional[tuple[str, ...]] = None
    verify: dict = field(default_factory=dict)        # VerifyParams fields

    @classmethod
    def from_dict(cls, d: Mapping) -> "ControllerCfg":
        d = dict(d or {})
        unknown = set(d) - {"policy", "actions", "verify"}
        if unknown:
            raise ValueError(f"controller: unknown keys {sorted(unknown)}")
        acts = d.get("actions")
        return cls(policy=d.get("policy", {"kind": "stock_hybrid"}),
                   actions=tuple(acts) if acts is not None else None,
                   verify=dict(d.get("verify") or {}))


class ControlledDecoder:
    """Implements the `la.model.Decoder` protocol. Modes fast / hybrid only (the label is
    irrelevant: drafting always decodes fast-mode tokens and the stock hybrid view)."""

    def __init__(self, cfg: ControllerCfg, handle: Any = None, name: str = "c7",
                 keep_trace: bool = False):
        from la.control.policies import build_policy

        self.name = name
        self.cfg = cfg
        self.handle = handle
        self.policy = build_policy(cfg.policy, cfg.actions)
        self.vparams = VerifyParams(**cfg.verify)
        self.keep_trace = keep_trace
        self.last_trace: Any = None
        self._saved_window: Optional[int] = None
        self._entered = False

    @classmethod
    def from_spec(cls, name: str, spec: Mapping, handle: Any) -> "ControlledDecoder":
        return cls(ControllerCfg.from_dict(spec), handle=handle, name=name)

    def __enter__(self) -> "ControlledDecoder":
        from la.decoding.loop import VERIFY_LM_HEAD_WINDOW

        if self.handle is None:
            raise RuntimeError("ControlledDecoder needs a handle")
        self._saved_window = self.handle.lm_head_window
        if self._saved_window is not None:
            self.handle.lm_head_window = max(VERIFY_LM_HEAD_WINDOW, int(self._saved_window))
        self._entered = True
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._saved_window is not None:
            self.handle.lm_head_window = self._saved_window
            self._saved_window = None
        self._entered = False

    def generate(self, handle: Any, inputs: Any, gen: Any, seed: Optional[int]) -> Any:
        import torch

        from la import tokens as T
        from la.control.loop import ControlLoop, run_controlled
        from la.decoding.loop import _sync, new_decode_stats
        from la.model import RawGeneration, set_seed

        if not self._entered:
            raise RuntimeError("ControlledDecoder.generate called outside its context")
        if gen.mode not in ("fast", "hybrid"):
            raise ValueError(f"variant {self.name!r}: the controller needs mode fast or hybrid")
        if hasattr(self.policy, "reseed"):
            self.policy.reseed(0 if seed is None else int(seed))
        stats = new_decode_stats()
        timing: dict = {}
        set_seed(seed)
        dev = inputs.input_ids.device
        _sync(dev)
        t0 = time.time()
        from la.control.loop import ControlTrace
        trace = ControlTrace() if self.keep_trace else None
        with torch.no_grad():
            lp = ControlLoop(handle, inputs, gen, timing, vparams=self.vparams)
            ids = run_controlled(lp, self.policy, stats, trace)
        _sync(dev)
        t_gen = time.time() - t0
        self.last_trace = trace
        text = handle.tokenizer.decode(ids, skip_special_tokens=False)
        ended = (bool(ids) and ids[-1] == T.IM_END) or stats.ar_premature_stop
        return RawGeneration(new_token_ids=ids, text=text,
                             terminated="im_end" if ended else "max_len", stats=stats,
                             t_generate_s=t_gen, t_prefill_s=timing.get("prefill_s"),
                             history=None)


def c7_builder(controllers: Mapping[str, Mapping],
               fallback: Optional[Callable[[Any, Any], Any]] = None) -> Callable[[Any, Any], Any]:
    """`_build_decoder` hook for `la.runner.eval.evaluate`."""
    specs = {k: ControllerCfg.from_dict(v) for k, v in (controllers or {}).items()}
    if fallback is None:
        from la.runner.eval import _default_build_decoder as fallback  # bound now, not per call

    def build(variant: Any, handle: Any) -> Any:
        name = getattr(variant, "name", "")
        if name in specs:
            if getattr(variant, "penalty", None) is not None or getattr(variant, "verify", None) is not None:
                raise ValueError(f"variant {name!r}: a controlled variant takes no penalty/verify block")
            return ControlledDecoder(specs[name], handle=handle, name=name)
        return fallback(variant, handle)

    return build


__all__ = ["ControllerCfg", "ControlledDecoder", "c7_builder"]
