"""Scoring of one decoded box block against the boxes the model may still emit (pure Python).

Teacher forcing fixes the prefix, including the current <ref> unit: the category for
detection and layout, the line's own transcription for OCR (one <ref> per text line).
Within that group the model may legitimately pick another remaining box as "next" (row
order vs column order), so each prediction is scored against its own target (the primary
metrics: mean_iou_target, hit_target@t) and, as a diagnostic, against the best remaining
box of its group (`remaining_boxes`). A prediction that matches no remaining box, whose
x-interval matches one remaining box and whose y-interval matches a different one, while no
single remaining box matches both intervals, is a Frankenbox: the mixing error of
independent slots. A near-miss of the target is a plain miss even when a neighbour shares
its column or row. All boxes are (x1, y1, x2, y2) in bin units.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

Box = Sequence[float]

IOU_THRS = (0.5, 0.75, 0.95)
# Target-based keys of `summarize`: the headline numbers. The *_set / alt / franken keys
# depend on which boxes count as legitimate alternatives and are diagnostics only.
PRIMARY_KEYS = ("mean_iou_target",) + tuple(f"hit_target@{t}" for t in IOU_THRS)


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def remaining_boxes(cont: Sequence[Box], groups: Optional[Sequence[int]], k: int) -> list[Box]:
    """Boxes the model may legitimately emit at emission index k: cont[k:] within k's group.

    groups[j] is the index of the <ref> unit before box j (la.heads.features.BoxBlock.group).
    Boxes of another group are not alternatives: their <ref> (another category, or for OCR
    another transcription) is not the one teacher forcing fixed. So for OCR the result is
    just [target]. groups=None keeps every later box.
    """
    if not 0 <= k < len(cont):
        raise IndexError(f"k={k} outside the {len(cont)} boxes of the sample")
    if groups is None:
        return list(cont[k:])
    if len(groups) != len(cont):
        raise ValueError(f"{len(groups)} groups for {len(cont)} boxes")
    g = groups[k]
    return [b for b, gj in zip(cont[k:], groups[k:]) if gj == g]


@dataclass(frozen=True)
class BlockScore:
    iou_target: float
    iou_set: float          # best IoU over the remaining boxes (target included)
    kind: str               # hit | alt | franken | miss


def score_block(pred: Box, remaining: Sequence[Box], match: float = 0.5) -> BlockScore:
    """remaining[0] is the target; the rest are the boxes the model could emit instead."""
    if not remaining:
        raise ValueError("remaining must contain the target")
    ious = [iou(pred, r) for r in remaining]
    it, iset = ious[0], max(ious)
    if it >= match:
        kind = "hit"
    elif iset >= match:
        kind = "alt"
    else:
        xs = {i for i, r in enumerate(remaining) if interval_iou(pred[0], pred[2], r[0], r[2]) >= match}
        ys = {i for i, r in enumerate(remaining) if interval_iou(pred[1], pred[3], r[1], r[3]) >= match}
        # Mixing needs the two intervals to come from different boxes with no single box
        # explaining both; a box in xs and ys (usually the target) makes it a plain miss.
        kind = "franken" if xs and ys and xs.isdisjoint(ys) else "miss"
    return BlockScore(it, iset, kind)


def summarize(scores: Iterable[BlockScore]) -> dict:
    """Means and rates over blocks; PRIMARY_KEYS first, then the diagnostics."""
    s = list(scores)
    n = len(s)
    if n == 0:
        return {"n": 0}
    out = {"n": n, "mean_iou_target": sum(x.iou_target for x in s) / n}
    for t in IOU_THRS:
        out[f"hit_target@{t}"] = sum(x.iou_target >= t for x in s) / n
    out["mean_iou_set"] = sum(x.iou_set for x in s) / n
    for t in IOU_THRS:
        out[f"hit_set@{t}"] = sum(x.iou_set >= t for x in s) / n
    for k in ("hit", "alt", "franken", "miss"):
        out[f"rate_{k}"] = sum(x.kind == k for x in s) / n
    return out


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    m = sum(values) / len(values)
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
