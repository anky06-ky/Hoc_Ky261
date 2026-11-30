"""Controller actions (no torch)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

Kind = Literal["accept", "verify", "redecode"]


@dataclass(frozen=True)
class ActionSpec:
    name: str
    kind: Kind
    k: Optional[int] = None     # verify only: fixed coordinate tolerance in bins; None = tau-scaled


_ALL: dict[str, ActionSpec] = {
    "accept": ActionSpec("accept", "accept"),
    "verify_k0": ActionSpec("verify_k0", "verify", 0),
    "verify_k1": ActionSpec("verify_k1", "verify", 1),
    "verify_k2": ActionSpec("verify_k2", "verify", 2),
    "verify_tau": ActionSpec("verify_tau", "verify", None),
    "redecode": ActionSpec("redecode", "redecode"),
}
# Ordered from cheapest to most expensive (ties in learned rewards go to the earlier one).
ACTION_NAMES: tuple[str, ...] = tuple(_ALL)


def get_action(name: str) -> ActionSpec:
    if name not in _ALL:
        raise ValueError(f"unknown action {name!r}; known: {list(_ALL)}")
    return _ALL[name]


def parse_actions(names: Optional[Sequence[str]]) -> tuple[ActionSpec, ...]:
    """Action set in canonical order; None = all actions."""
    if names is None:
        names = ACTION_NAMES
    names = list(names)
    if not names:
        raise ValueError("actions: empty")
    if len(set(names)) != len(names):
        raise ValueError(f"actions: duplicates in {names}")
    for n in names:
        get_action(n)
    return tuple(_ALL[n] for n in ACTION_NAMES if n in names)


__all__ = ["ActionSpec", "ACTION_NAMES", "get_action", "parse_actions"]
