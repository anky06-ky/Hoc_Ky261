"""C7 YAML files: a standard eval config (la.config) plus a top-level `c7:` block (no torch).

Collection (scripts/c7_collect.py):
    c7:
      collect:
        behaviour: {kind: stock_hybrid}       # or epsilon / mlp (DAgger refresh) / fixed / threshold
        actions: [accept, verify_k0, verify_k1, verify_k2, verify_tau, redecode]
        cf_fraction: 1.0                      # blocks with the full counterfactual set
        verify: {tau: 0.9, kmax: 8, point_k: 1, verify_text: true, accept_rule: speculative}
        store_features: true                  # needed to replay rule policies offline

Eval (scripts/c7_eval.py): `decoding.variants` lists plain `loop: stock` entries; the ones
named under `c7.controllers` are built as ControlledDecoder:
    c7:
      controllers:
        c7_stock_hybrid: {policy: {kind: stock_hybrid}}
        c7_mlp: {policy: {kind: mlp, path: ...}, verify: {...}}
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

from la.control.actions import parse_actions


@dataclass
class CollectCfg:
    behaviour: Any = field(default_factory=lambda: {"kind": "stock_hybrid"})
    actions: Optional[tuple[str, ...]] = None
    cf_fraction: float = 1.0
    verify: dict = field(default_factory=dict)
    store_features: bool = True

    @classmethod
    def from_dict(cls, d: Any) -> "CollectCfg":
        d = dict(d or {})
        known = {"behaviour", "actions", "cf_fraction", "verify", "store_features"}
        bad = set(d) - known
        if bad:
            raise ValueError(f"c7.collect: unknown keys {sorted(bad)}")
        acts = d.get("actions")
        out = cls(behaviour=d.get("behaviour", {"kind": "stock_hybrid"}),
                  actions=tuple(acts) if acts is not None else None,
                  cf_fraction=float(d.get("cf_fraction", 1.0)),
                  verify=dict(d.get("verify") or {}),
                  store_features=bool(d.get("store_features", True)))
        parse_actions(out.actions)
        if not 0.0 <= out.cf_fraction <= 1.0:
            raise ValueError("c7.collect.cf_fraction must be in [0, 1]")
        from la.control.params import VerifyParams  # no torch
        VerifyParams(**out.verify)
        return out


def split_c7(raw: dict) -> tuple[dict, dict]:
    """(eval config mapping without `c7`, the `c7` mapping)."""
    if not isinstance(raw, dict):
        raise ValueError("config: top level must be a mapping")
    raw = copy.deepcopy(raw)
    c7 = raw.pop("c7", None) or {}
    if not isinstance(c7, dict):
        raise ValueError("c7: expected a mapping")
    bad = set(c7) - {"collect", "controllers"}
    if bad:
        raise ValueError(f"c7: unknown keys {sorted(bad)}")
    return raw, c7


def load_c7_yaml(path: str) -> tuple[Any, dict, dict]:
    """(EvalConfig, c7 mapping, raw eval mapping) of a C7 YAML."""
    from la.config import config_from_dict
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    base, c7 = split_c7(raw)
    return config_from_dict(copy.deepcopy(base)), c7, base


__all__ = ["CollectCfg", "split_c7", "load_c7_yaml"]
