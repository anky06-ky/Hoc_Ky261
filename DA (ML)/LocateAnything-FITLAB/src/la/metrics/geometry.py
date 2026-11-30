"""Box and point geometry, plus COCO RLE decoding (numpy only)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    """Continuous IoU without +1. Port of LA-eval `calculate_iou` (`other_metric.py:384-399`).

    Returns 0.0 whenever the intersection is empty or degenerate, which also covers inverted
    or zero-area boxes. Raises IndexError for sequences shorter than 4, as upstream does.
    """
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter))


def iou_xywh_coco(dt: Sequence[float], gt: Sequence[float], crowd: bool) -> float:
    """IoU of two [x, y, w, h] boxes as computed by `bbIou` (maskApi.c) in FastEvaluate.

    For a crowd GT the union is the detection area.
    """
    w = min(dt[2] + dt[0], gt[2] + gt[0]) - max(dt[0], gt[0])
    if w <= 0:
        return 0.0
    h = min(dt[3] + dt[1], gt[3] + gt[1]) - max(dt[1], gt[1])
    if h <= 0:
        return 0.0
    i = w * h
    da = dt[2] * dt[3]
    u = da if crowd else da + gt[2] * gt[3] - i
    return float(i / u)


def point_in_box(xy: Sequence[float], box: Sequence[float]) -> bool:
    """Inclusive borders; corners are reordered first. Port of `is_point_in_bbox`.

    Returns False unless `xy` has 2 values and `box` has 4, as upstream does.
    """
    if len(xy) != 2 or len(box) != 4:
        return False
    x, y = xy
    x1, y1, x2, y2 = box
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return bool(x1 <= x <= x2 and y1 <= y <= y2)


def point_in_mask(xy: Sequence[float], mask: np.ndarray) -> bool:
    """`int()` truncation (toward zero), bounds check, then `mask[y, x] == 1`.

    Port of `is_point_in_mask`. Only the first two values of `xy` are read, so a 4-value box
    is treated as its first corner, exactly as upstream.
    """
    x, y = int(xy[0]), int(xy[1])
    if x < 0 or y < 0 or y >= mask.shape[0] or x >= mask.shape[1]:
        return False
    return bool(mask[y, x] == 1)


def _rle_counts_from_string(s: str) -> list[int]:
    """Port of `rleFrString` (maskApi.c): LEB128-like 5-bit groups, deltas from index 3."""
    cnts: list[int] = []
    p = 0
    n = len(s)
    while p < n:
        x = 0
        k = 0
        more = 1
        while more:
            if p >= n:
                raise ValueError("truncated RLE string")
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def rle_decode(rle: dict) -> np.ndarray:
    """Decode a COCO RLE {"size": [h, w], "counts": str | bytes | list[int]} to a uint8 mask.

    Runs alternate 0,1,0,... starting with zeros, over the column-major (Fortran) flattening.
    """
    h, w = (int(v) for v in rle["size"])
    counts = rle["counts"]
    if isinstance(counts, (bytes, bytearray)):
        counts = counts.decode("ascii")
    cnts = _rle_counts_from_string(counts) if isinstance(counts, str) else [int(c) for c in counts]
    total = h * w
    if any(c < 0 for c in cnts) or sum(cnts) > total:
        raise ValueError(f"invalid RLE counts for size {h}x{w}")
    flat = np.zeros(total, dtype=np.uint8)
    pos = 0
    val = 0
    for c in cnts:
        if val:
            flat[pos:pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((w, h)).T.copy()


def la_clamp_box(bins: Sequence[int], width: float, height: float) -> list[float]:
    """Bins -> pixels exactly as LA-eval `convert_normalized_bbox_to_absolute`.

    `b * size / 1000`, clamp each coordinate to [0, size - 1], then reorder so x1<=x2, y1<=y2.
    """
    x1 = bins[0] * width / 1000
    y1 = bins[1] * height / 1000
    x2 = bins[2] * width / 1000
    y2 = bins[3] * height / 1000
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def la_clamp_point(bins: Sequence[int], width: float, height: float) -> list[float]:
    """Bins -> pixels as LA-eval `convert_normalized_point_to_absolute` (clamped to size-1)."""
    x = bins[0] * width / 1000
    y = bins[1] * height / 1000
    return [max(0, min(x, width - 1)), max(0, min(y, height - 1))]


def item_coords(item, wh: Optional[tuple[float, float]]) -> Optional[list[float]]:
    """Coordinates of a PredItem: LA-clamped from bins when `wh` is given, else as parsed."""
    if item.kind == "box":
        if wh is not None and len(item.bins) == 4:
            return la_clamp_box(item.bins, wh[0], wh[1])
        return None if item.xyxy is None else [float(v) for v in item.xyxy]
    if item.kind == "point":
        if wh is not None and len(item.bins) == 2:
            return la_clamp_point(item.bins, wh[0], wh[1])
        return None if item.xy is None else [float(v) for v in item.xy]
    return None
