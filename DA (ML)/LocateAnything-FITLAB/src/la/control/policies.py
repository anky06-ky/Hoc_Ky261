"""Controller policies.

All policies map `BlockFeatures` to an index into the action set (`actions.parse_actions`) and
return the action distribution they sampled from (one-hot for deterministic policies), which
collection logs as the behaviour propensities.

- `FixedPolicy`      always one action (accept == stock fast; verify_* == P3 variants).
- `ThresholdPolicy`  the stock hybrid trigger generalised: per block type, thresholds on the
                     `is_abnormal` rule inputs, a structural-error flag, a minimum raw top-1
                     prob and a loop detector, plus which action to take on trigger. With
                     `STOCK_HYBRID` params it reproduces the stock hybrid decision exactly, so
                     "hybrid with grid-searched thresholds" is a list of configs.
- `EpsilonPolicy`    epsilon-random exploration around a base policy (collection behaviour).
- `MLPPolicy`        the learned policy (torch, CPU), see `la.control.learn.PolicyNet`.

`OraclePolicy` (best logged outcome per block) exists only offline, in `la.control.learn`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from la.control.actions import ActionSpec, parse_actions
from la.control.features import (BLOCK_TYPES, STOCK_PROB_THR, STOCK_SPREAD_THR, BlockFeatures,
                                 FEATURE_NAMES)


class Policy:
    """Base class. `act` returns (action index, probabilities over the action set)."""
    actions: tuple[ActionSpec, ...]

    def act(self, f: BlockFeatures) -> tuple[int, np.ndarray]:   # pragma: no cover - abstract
        raise NotImplementedError

    def index(self, name: str) -> int:
        for i, a in enumerate(self.actions):
            if a.name == name:
                return i
        raise ValueError(f"action {name!r} not in the action set {[a.name for a in self.actions]}")

    def onehot(self, i: int) -> np.ndarray:
        p = np.zeros(len(self.actions), dtype=np.float64)
        p[i] = 1.0
        return p

    def describe(self) -> dict:
        return {"kind": type(self).__name__, "actions": [a.name for a in self.actions]}


class FixedPolicy(Policy):
    def __init__(self, action: str, actions: Optional[Sequence[str]] = None):
        self.actions = parse_actions(actions)
        self.i = self.index(action)
        self.action = action

    def act(self, f: BlockFeatures) -> tuple[int, np.ndarray]:
        return self.i, self.onehot(self.i)

    def describe(self) -> dict:
        return dict(super().describe(), action=self.action)


@dataclass
class TriggerParams:
    prob_thr: float = STOCK_PROB_THR          # is_abnormal: first coord candidate prob below
    spread_thr: float = STOCK_SPREAD_THR      # ... and coord candidate id spread above
    structural: bool = True                   # malformed box frame triggers (stock: yes)
    min_top1: float = 0.0                     # trigger if a drafted slot's raw top-1 < this (0 = off)
    loop_ngram: int = 0                       # trigger if rep_ngram >= this (0 = off)
    on_trigger: str = "redecode"
    default: str = "accept"


# Per block type (keyed by `struct_type`); stock hybrid only fires on box frames, which reach
# the trigger as coord_box (abnormal slots) or error_box (malformed).
STOCK_HYBRID: dict[str, dict] = {t: {} for t in BLOCK_TYPES}


class ThresholdPolicy(Policy):
    """`params`: {"default": {...TriggerParams...}, "<block type>": {... overrides ...}}."""

    def __init__(self, params: Optional[dict] = None, actions: Optional[Sequence[str]] = None):
        self.actions = parse_actions(actions)
        params = dict(params or {})
        base = params.pop("default", {}) or {}
        unknown = set(params) - set(BLOCK_TYPES)
        if unknown:
            raise ValueError(f"threshold params: unknown block types {sorted(unknown)}")
        self.by_type: dict[str, TriggerParams] = {}
        for t in BLOCK_TYPES:
            merged = dict(base, **(params.get(t) or {}))
            bad = set(merged) - {f.name for f in dataclasses.fields(TriggerParams)}
            if bad:
                raise ValueError(f"threshold params[{t}]: unknown keys {sorted(bad)}")
            tp = TriggerParams(**merged)
            self.index(tp.on_trigger)
            self.index(tp.default)
            self.by_type[t] = tp
        self.raw = {"default": base, **params}

    def triggered(self, f: BlockFeatures) -> bool:
        d = f.draft
        p = self.by_type.get(d.struct_type, TriggerParams())
        if p.structural and d.struct_type == "error_box":
            return True
        if any(d.abnormal(p.prob_thr, p.spread_thr)):
            return True
        if p.min_top1 > 0 and f.min_top1 < p.min_top1:
            return True
        if p.loop_ngram > 0 and f.rep_ngram >= p.loop_ngram:
            return True
        return False

    def act(self, f: BlockFeatures) -> tuple[int, np.ndarray]:
        p = self.by_type.get(f.draft.struct_type, TriggerParams())
        i = self.index(p.on_trigger if self.triggered(f) else p.default)
        return i, self.onehot(i)

    def describe(self) -> dict:
        return dict(super().describe(), params=self.raw)


class EpsilonPolicy(Policy):
    """With prob epsilon a uniform action, else the base policy's (sampled) action. Uses its
    own numpy RNG so exploration never shifts the torch sampling stream."""

    def __init__(self, base: Policy, epsilon: float, seed: int = 0):
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.base = base
        self.actions = base.actions
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, f: BlockFeatures) -> tuple[int, np.ndarray]:
        _, pb = self.base.act(f)
        n = len(self.actions)
        p = (1.0 - self.epsilon) * pb + self.epsilon / n
        p = p / p.sum()
        i = int(self.rng.choice(n, p=p))
        return i, p

    def describe(self) -> dict:
        return dict(super().describe(), epsilon=self.epsilon, base=self.base.describe())


class MLPPolicy(Policy):
    """Learned policy. `sample=False` takes the argmax (inference default)."""

    def __init__(self, net: Any, sample: bool = False, seed: int = 0, path: Optional[str] = None):
        self.net = net
        self.actions = parse_actions(net.action_names)
        self.sample = sample
        self.rng = np.random.default_rng(seed)
        self.path = path
        if tuple(net.feature_names) != FEATURE_NAMES:
            raise ValueError("policy net was trained on a different feature set; retrain it")

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, f: BlockFeatures) -> tuple[int, np.ndarray]:
        p = self.net.probs_np(f.vector()[None, :])[0].astype(np.float64)
        p = p / p.sum()
        i = int(self.rng.choice(len(p), p=p)) if self.sample else int(np.argmax(p))
        return i, (p if self.sample else self.onehot(i))

    def describe(self) -> dict:
        return dict(super().describe(), path=self.path, sample=self.sample)


def build_policy(spec: Any, actions: Optional[Sequence[str]] = None, seed: int = 0) -> Policy:
    """From a mapping:
      {kind: fixed, action: accept}
      {kind: stock_hybrid}                       (ThresholdPolicy with stock params)
      {kind: threshold, params: {default: {...}, coord_box: {...}}}
      {kind: mlp, path: model.pt, sample: false}
      {kind: epsilon, epsilon: 0.2, base: {...}}
    """
    if isinstance(spec, Policy):
        return spec
    if isinstance(spec, str):
        spec = {"kind": spec}
    if not isinstance(spec, dict) or "kind" not in spec:
        raise ValueError(f"policy spec must be a mapping with 'kind', got {spec!r}")
    spec = dict(spec)
    kind = spec.pop("kind")
    acts = spec.pop("actions", actions)
    allowed = {"fixed": {"action"}, "stock_hybrid": set(), "threshold": {"params"},
               "epsilon": {"base", "epsilon"}, "mlp": {"path", "sample"}}
    if kind not in allowed:
        raise ValueError(f"unknown policy kind {kind!r}; known: {sorted(allowed)}")
    extra = set(spec) - allowed[kind]
    if extra:
        raise ValueError(f"policy {kind!r}: unknown keys {sorted(extra)}")
    if kind == "fixed":
        return FixedPolicy(spec.pop("action"), acts)
    if kind == "stock_hybrid":
        return ThresholdPolicy(None, acts)
    if kind == "threshold":
        return ThresholdPolicy(spec.pop("params", None), acts)
    if kind == "epsilon":
        base = build_policy(spec.pop("base", {"kind": "stock_hybrid"}), acts, seed)
        return EpsilonPolicy(base, float(spec.pop("epsilon")), seed=seed)
    if kind == "mlp":
        from la.control.learn import PolicyNet
        path = spec.pop("path")
        net = PolicyNet.load(path)
        if acts is not None and tuple(acts) != tuple(net.action_names):
            raise ValueError(f"mlp policy {path}: action set {net.action_names} != {list(acts)}")
        return MLPPolicy(net, sample=bool(spec.pop("sample", False)), seed=seed, path=path)
    raise ValueError(f"unknown policy kind {kind!r}")


__all__ = ["Policy", "FixedPolicy", "ThresholdPolicy", "TriggerParams", "EpsilonPolicy",
           "MLPPolicy", "build_policy", "STOCK_HYBRID"]
