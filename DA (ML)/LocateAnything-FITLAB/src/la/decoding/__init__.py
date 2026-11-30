"""Decoding variants (owner E): P2 repetition-penalty patches and the P3 verify loop.

Importing this package does not import torch, so `la.config` can use the config
dataclasses. Torch-backed names (`InstrumentedDecoder`, `generate_instrumented`, ...) are
loaded on first access.
"""
from __future__ import annotations

from typing import Any

from la.decoding.penalty import DupBoxCfg, FuzzyCfg, PenaltyCfg, PenaltyContext
from la.decoding.verify import VerifyCfg, tolerance_k

LOOPS = ("stock", "instrumented")
_LAZY = {
    "InstrumentedDecoder": "la.decoding.loop",
    "generate_instrumented": "la.decoding.loop",
    "new_decode_stats": "la.decoding.loop",
    "PatchedStockDecoder": "la.decoding.penalty",
    "install_penalty": "la.decoding.penalty",
    "penalty_fn": "la.decoding.penalty",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'la.decoding' has no attribute {name!r}")


def _as_cfg(cls: type, block: Any, what: str) -> Any:
    if block is None or isinstance(block, cls):
        return block
    if isinstance(block, dict):
        return cls.from_dict(block)
    raise ValueError(f"{what}: expected a mapping or {cls.__name__}, got {type(block).__name__}")


def build_decoder(variant: Any, handle: Any) -> Any:
    """Decoder for one `decoding.variants` entry (D's VariantCfg, or any object with
    `name`, `modes`, `loop`, `penalty`, `verify`).

    loop=stock, no penalty, no verify -> la.model.StockDecoder()
    loop=stock, penalty set          -> PatchedStockDecoder (patch around stock generate)
    loop=instrumented                -> InstrumentedDecoder(penalty, verify)
    verify requires loop=instrumented and modes within {fast, hybrid}.
    """
    name = getattr(variant, "name", "stock")
    loop = getattr(variant, "loop", "stock") or "stock"
    penalty = _as_cfg(PenaltyCfg, getattr(variant, "penalty", None), f"{name}.penalty")
    verify = _as_cfg(VerifyCfg, getattr(variant, "verify", None), f"{name}.verify")
    if loop not in LOOPS:
        raise ValueError(f"variant {name!r}: loop {loop!r} not in {list(LOOPS)}")
    if verify is not None:
        if loop != "instrumented":
            raise ValueError(f"variant {name!r}: verify requires loop: instrumented")
        modes = getattr(variant, "modes", None)
        if modes is not None and any(m not in ("fast", "hybrid") for m in modes):
            raise ValueError(f"variant {name!r}: verify only supports modes fast/hybrid, got {list(modes)}")
    if loop == "stock":
        if penalty is None:
            from la.model import StockDecoder  # owner A

            return StockDecoder()
        from la.decoding.penalty import PatchedStockDecoder

        return PatchedStockDecoder(penalty, handle=handle, name=name)
    from la.decoding.loop import InstrumentedDecoder

    return InstrumentedDecoder(penalty, verify, handle=handle, name=name)


__all__ = ["build_decoder", "PenaltyCfg", "DupBoxCfg", "FuzzyCfg", "PenaltyContext", "VerifyCfg",
           "tolerance_k", "InstrumentedDecoder", "PatchedStockDecoder", "generate_instrumented",
           "install_penalty", "penalty_fn", "new_decode_stats"]
