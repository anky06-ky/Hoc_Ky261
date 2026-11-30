"""P3: per-block-type verification of MTP drafts against exact AR rows (SPEC §8.3).

`decoding.md` §5.2: in an MTP forward the uncached real tokens before the 6-row window keep
a plain causal mask, so their logit rows are exact next-token (AR) distributions. A drafted
token is checked against the row of the token before it; coordinates may be accepted within
a tolerance `k` that guarantees a per-box IoU of at least `tau`.

No torch import at module import time: `la.config` imports `VerifyCfg`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal, Optional

from la import tokens as T
from la.decoding._cfgutil import require_bools, strict_from_dict

SlotType = Literal["coord", "struct", "text"]
HIST_KEYS: tuple[str, ...] = tuple(str(i) for i in range(9)) + (">8",)


@dataclass
class VerifyCfg:
    kind: Literal["exact", "coord_tol"] = "coord_tol"   # exact = V1 (k=0 everywhere)
    verify_text: bool = True        # False = V3 (text/ref tokens never verified)
    verify_struct: bool = True
    tau: float = 0.9                # per-box IoU guarantee (sweep 0.95/0.9/0.8)
    kmax: int = 8
    point_k: int = 1
    # speculative is exact w.r.t. AR sampling for k=0 and equals argmax under greedy; argmax
    # under sampling keeps any draft equal to the AR mode (near-greedy), so configs reject it.
    accept_rule: Literal["argmax", "speculative"] = "speculative"
    draft_mode: Literal["fast"] = "fast"   # drafting uses fast-mode decode_bbox_avg (no is_abnormal)

    def __post_init__(self) -> None:
        require_bools(self, ("verify_text", "verify_struct"), "verify")
        for n in ("kmax", "point_k"):
            if isinstance(getattr(self, n), bool) or not isinstance(getattr(self, n), int):
                raise ValueError(f"verify.{n}: expected an integer, got {getattr(self, n)!r}")
        if self.kind not in ("exact", "coord_tol"):
            raise ValueError(f"verify.kind: {self.kind!r} not in ['exact', 'coord_tol']")
        if self.accept_rule not in ("argmax", "speculative"):
            raise ValueError(f"verify.accept_rule: {self.accept_rule!r} not in ['argmax', 'speculative']")
        if self.draft_mode != "fast":
            raise ValueError(f"verify.draft_mode: {self.draft_mode!r} not in ['fast']")
        if not 0.0 < float(self.tau) <= 1.0:
            raise ValueError("verify.tau: must be in (0, 1]")
        if self.kmax < 0 or self.point_k < 0:
            raise ValueError("verify.kmax and verify.point_k: must be >= 0")

    @classmethod
    def from_dict(cls, d: Any) -> "VerifyCfg":
        return strict_from_dict(cls, d, "verify")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def tolerance_k(w: int, h: int, tau: float, kmax: int) -> int:
    """Max k in [0, kmax] with w > 2k, h > 2k and (w-2k)(h-2k)/((w+2k)(h+2k)) >= tau.

    If every coordinate of a box is within k bins of the AR choice, the IoU between the two
    boxes is at least that ratio (P3 spec). Returns 0 when w <= 2 or h <= 2.
    """
    if w <= 2 or h <= 2:
        return 0
    best = 0
    for k in range(1, kmax + 1):
        if w <= 2 * k or h <= 2 * k:
            break
        if (w - 2 * k) * (h - 2 * k) / ((w + 2 * k) * (h + 2 * k)) < tau:
            break                     # the ratio decreases monotonically in k
        best = k
    return best


@dataclass
class Slot:
    """One drafted token awaiting (or under) verification."""
    token: int
    type: SlotType
    k: int = 0                        # coordinate tolerance in bins (coords only)


def block_slots(tokens: list[int], block_type: str, cfg: VerifyCfg) -> list[Slot]:
    """Type each drafted token of a block and give coords their tolerance."""
    k_box = 0
    if (cfg.kind == "coord_tol" and block_type == "coord_box" and len(tokens) == 6
            and all(T.is_coord(t) for t in tokens[1:5])):
        x1, y1, x2, y2 = (T.coord_to_bin(t) for t in tokens[1:5])
        k_box = tolerance_k(x2 - x1, y2 - y1, cfg.tau, cfg.kmax)
    k_point = min(cfg.point_k, cfg.kmax) if cfg.kind == "coord_tol" else 0
    out: list[Slot] = []
    for t in tokens:
        if T.is_coord(t):
            k = k_box if block_type == "coord_box" else (k_point if block_type == "point_box" else 0)
            out.append(Slot(t, "coord", k))
        elif t in T.STRUCT_TOKENS or block_type != "ref_object":
            out.append(Slot(t, "struct"))
        else:
            out.append(Slot(t, "text"))
    return out


def should_check(slot: Slot, cfg: VerifyCfg) -> bool:
    if slot.type == "text":
        return cfg.verify_text
    if slot.type == "struct":
        return cfg.verify_struct
    return True


@dataclass
class Decision:
    accept: bool
    checked: bool
    correction: Optional[int] = None    # AR token to append on reject
    abs_err: Optional[int] = None       # |d - c_hat| in bins (coords only)


def decide(slot: Slot, probs: Any, x0: int, cfg: VerifyCfg, greedy: bool) -> Decision:
    """Accept or reject one drafted token against an AR row.

    probs: [V] processed AR probabilities (after penalty, temperature, top-p/k), as the
    remote `sample_tokens` returns them. x0: the AR token `sample_tokens` drew from that row
    (the argmax when greedy); it is the correction under the argmax rule.
    """
    import torch

    if not should_check(slot, cfg):
        return Decision(True, False)
    vocab = probs.shape[-1]
    # Under greedy the AR token is exactly x0 (what slow mode would append).
    top = int(x0) if greedy else int(probs.argmax().item())
    abs_err: Optional[int] = None
    if slot.type == "coord" and vocab > T.COORD_END:
        if T.is_coord(top):
            c_hat = top
        else:
            c_hat = T.COORD_START + int(probs[T.COORD_START:T.COORD_END + 1].argmax().item())
        abs_err = abs(slot.token - c_hat)
    speculative = cfg.accept_rule == "speculative" and not greedy

    if not speculative:
        if slot.type == "coord":
            ok = T.is_coord(top) and abs_err is not None and abs_err <= slot.k
        else:
            ok = top == slot.token
        return Decision(ok, True, None if ok else int(x0), abs_err)

    # Speculative rule with a point-mass draft q: accept with prob p(window), where the
    # window is {d} for struct/text and the coord bins within k of d. On reject, sample
    # from p with the window removed. For k = 0 the output is distributed exactly as AR.
    if slot.type == "coord":
        lo = max(T.COORD_START, slot.token - slot.k)
        hi = min(T.COORD_END, slot.token + slot.k)
    else:
        lo = hi = slot.token
    mass = float(probs[lo:hi + 1].sum().item())
    u = float(torch.rand(()).item())
    if u < mass:
        return Decision(True, True, None, abs_err)
    resid = probs.clone()
    resid[lo:hi + 1] = 0
    total = float(resid.sum().item())
    if total <= 0:
        return Decision(True, True, None, abs_err)
    corr = int(torch.multinomial(resid / total, 1).item())
    return Decision(False, True, corr, abs_err)


def hist_key(err: int) -> str:
    return str(err) if err <= 8 else ">8"


__all__ = ["VerifyCfg", "tolerance_k", "Slot", "block_slots", "should_check", "Decision",
           "decide", "hist_key", "HIST_KEYS"]
