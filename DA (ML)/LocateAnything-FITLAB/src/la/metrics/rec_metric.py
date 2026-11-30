"""Referring-expression comprehension (REC) metrics for one-box grounding (RefCOCOg).

Standard REC protocol: per query, the first predicted box in output order (any label, inside
or outside an LA ref group) against the single GT box. Acc@0.5 = share of queries with
IoU >= 0.5; mIoU = mean IoU. A query with no box (or an errored record) scores IoU 0.
The predicted box has its corners reordered and is clamped to the image, as LA-eval does
(`convert_normalized_bbox_to_absolute`); IoU is la.metrics.geometry.iou_xyxy.
"""
from __future__ import annotations

from typing import Optional, Sequence

from la.metrics.geometry import iou_xyxy
from la.schemas import DatasetSample, PredItem

REC_THRS: tuple[float, ...] = (0.5, 0.75, 0.9)


def first_box(items: Sequence[PredItem]) -> Optional[tuple[float, float, float, float]]:
    for it in items:
        if it.kind == "box" and it.xyxy is not None:
            return tuple(float(v) for v in it.xyxy)  # type: ignore[return-value]
    return None


def clamp_box(b: Sequence[float], wh: tuple[float, float]) -> tuple[float, float, float, float]:
    w, h = wh
    x1, x2 = sorted((min(max(b[0], 0.0), w), min(max(b[2], 0.0), w)))
    y1, y2 = sorted((min(max(b[1], 0.0), h), min(max(b[3], 0.0), h)))
    return (x1, y1, x2, y2)


def query_iou(sample: DatasetSample, items: Sequence[PredItem],
              wh: Optional[tuple[float, float]] = None) -> Optional[float]:
    """IoU of the first predicted box with the sample's single GT box; None if no box."""
    gts = [g for g in sample.gt if g.kind == "box" and not g.ignore]
    if len(gts) != 1:
        raise ValueError(f"{sample.dataset}/{sample.sample_id}: REC needs exactly one GT box, "
                         f"got {len(gts)}")
    b = first_box(items)
    if b is None:
        return None
    if wh is not None and wh[0] > 0 and wh[1] > 0:
        b = clamp_box(b, wh)
    return iou_xyxy(b, gts[0].xyxy)  # type: ignore[arg-type]


def rec_scores(ious: Sequence[Optional[float]], thrs: Sequence[float] = REC_THRS) -> dict:
    """Aggregate per-query IoUs (None = no box): acc_<t> for t in thrs, miou, no_box_rate, n."""
    n = len(ious)
    vals = [0.0 if v is None else float(v) for v in ious]
    out: dict = {"n": n}
    for t in thrs:
        out[f"acc_{int(round(t * 100))}"] = (sum(1 for v in vals if v >= t) / n) if n else None
    out["miou"] = (sum(vals) / n) if n else None
    out["no_box_rate"] = (sum(1 for v in ious if v is None) / n) if n else None
    return out
