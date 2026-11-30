"""Strict mapping -> dataclass conversion for the decoding configs (no torch import).

Unknown keys, nulls for non-Optional fields, non-bool flags and non-numeric numbers raise
ValueError. Ints are accepted for float fields and become floats; the strings 'inf',
'+inf', '.inf' and 'infinity' are accepted for float fields and become math.inf.
"""
from __future__ import annotations

import dataclasses
import math
import sys
import types
import typing
from typing import Any, Literal

INF_STRINGS = ("inf", "+inf", ".inf", "infinity")


def strict_from_dict(cls: type, d: Any, path: str) -> Any:
    if d is None:
        d = {}
    if isinstance(d, cls):
        return d
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected a mapping, got {type(d).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(d) - names)
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}")
    hints = typing.get_type_hints(cls, globalns=vars(sys.modules[cls.__module__]))
    kwargs = {k: coerce(hints[k], v, f"{path}.{k}") for k, v in d.items()}
    return cls(**kwargs)


def coerce(tp: Any, v: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        if v is None:
            if type(None) in args:
                return None
            raise ValueError(f"{path}: null not allowed")
        errors = []
        for a in args:
            if a is type(None):
                continue
            try:
                return coerce(a, v, path)
            except ValueError as e:
                errors.append(str(e))
        raise ValueError("; ".join(errors))
    if v is None:
        raise ValueError(f"{path}: null not allowed")
    if origin is Literal:
        if v not in args or isinstance(v, bool):
            raise ValueError(f"{path}: {v!r} not in {list(args)}")
        return v
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return strict_from_dict(tp, v, path)
    if tp is bool:
        if not isinstance(v, bool):
            raise ValueError(f"{path}: expected true/false, got {v!r}")
        return v
    if tp is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{path}: expected an integer, got {v!r}")
        return v
    if tp is float:
        if isinstance(v, str) and v.strip().lower() in INF_STRINGS:
            return math.inf
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{path}: expected a number, got {v!r}")
        if math.isnan(v):
            raise ValueError(f"{path}: NaN not allowed")
        return float(v)
    if tp is str:
        if not isinstance(v, str):
            raise ValueError(f"{path}: expected a string, got {v!r}")
        return v
    return v


def require_bools(obj: Any, names: tuple[str, ...], path: str) -> None:
    for n in names:
        v = getattr(obj, n)
        if not isinstance(v, bool):
            raise ValueError(f"{path}.{n}: expected true/false, got {v!r}")
