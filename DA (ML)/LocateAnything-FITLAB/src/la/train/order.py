"""Box emission order for P4 targets (training.md §8). No torch."""
from __future__ import annotations

import random
import statistics
from typing import Literal, Optional, Sequence

from la.schemas import GTInstance

OrderPolicy = Literal["row", "original", "random"]
ORDER_POLICIES = ("row", "original", "random")


def _as_box(b: Sequence[float]) -> tuple[float, float, float, float]:
    if len(b) == 2:
        return (float(b[0]), float(b[1]), float(b[0]), float(b[1]))
    if len(b) == 4:
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    raise ValueError(f"expected 2 or 4 coordinates, got {len(b)}")


def row_order(boxes: Sequence[Sequence[float]], tau: float = 0.5, min_overlap: float = 0.5,
              point_tol_bins: float = 10.0, tall_factor: float = 3.0) -> list[int]:
    """Indices of `boxes` (x1, y1, x2, y2 in bins, or x, y points) in row-major order.

    Rows are formed greedily in order of the vertical center. A box joins the current row
    when its center is within `tau * median_height` of the row's mean center, or when it
    overlaps the row's band (the band of the row's first box) by at least `min_overlap` of
    the shorter height. Points (zero height) use `point_tol_bins` as the center tolerance.
    Inside a row, boxes are sorted by x1, then x2. Ties are broken by the remaining
    coordinates, so the output sequence of boxes does not depend on the input permutation.

    Tall boxes (height > `tall_factor` x median, e.g. DocLayNet tables and figures) join the
    row of their top edge (training.md §8 rules): for sorting and row assignment they are
    replaced by a band of median height starting at their y1.
    """
    raw = [_as_box(b) for b in boxes]
    if not raw:
        return []
    heights = [b[3] - b[1] for b in raw if b[3] - b[1] > 0]
    med = max(statistics.median(heights), 1.0) if heights else 1.0
    bs = [(b[0], b[1], b[2], b[1] + med) if b[3] - b[1] > tall_factor * med else b for b in raw]

    def cy(i: int) -> float:
        return (bs[i][1] + bs[i][3]) / 2.0

    order = sorted(range(len(bs)), key=lambda i: (cy(i), raw[i][0], raw[i][2], raw[i][1], raw[i][3], i))
    rows: list[dict] = []
    for i in order:
        x1, y1, x2, y2 = bs[i]
        c = cy(i)
        is_point = (y2 - y1) <= 0
        same = False
        r = rows[-1] if rows else None
        if r is not None:
            tol = point_tol_bins if (is_point or r["is_point"]) else tau * med
            ov = min(y2, r["bot"]) - max(y1, r["top"])
            ref_h = min(y2 - y1, r["bot"] - r["top"]) or 1.0
            same = abs(c - r["cy"]) <= tol or (ov / ref_h >= min_overlap and ref_h > 0 and ov > 0)
        if r is not None and same:
            r["ids"].append(i)
            r["cy"] = sum(cy(j) for j in r["ids"]) / len(r["ids"])
        else:
            rows.append({"ids": [i], "top": y1, "bot": y2, "cy": c, "is_point": is_point})
    out: list[int] = []
    for r in rows:
        out.extend(sorted(r["ids"], key=lambda j: (raw[j][0], raw[j][2], raw[j][1], raw[j][3], j)))
    return out


def _bins_of(g: GTInstance, width: int, height: int) -> tuple[float, ...]:
    if g.kind == "point":
        if g.xy is None:
            raise ValueError("point GT without xy")
        return (1000.0 * g.xy[0] / width, 1000.0 * g.xy[1] / height)
    if g.xyxy is None:
        raise ValueError("box GT without xyxy")
    x1, y1, x2, y2 = g.xyxy
    return (1000.0 * x1 / width, 1000.0 * y1 / height, 1000.0 * x2 / width, 1000.0 * y2 / height)


def order_items(gt: Sequence[GTInstance], policy: OrderPolicy, rng: random.Random,
                width: int, height: int, *, categories: Optional[Sequence[str]] = None,
                group_by_label: bool = True, tau: float = 0.5, min_overlap: float = 0.5,
                point_tol_bins: float = 10.0) -> list[int]:
    """Emission order of `gt` as indices into it.

    With `group_by_label`, instances are grouped by label: groups follow `categories`
    (query order) when given, else the first appearance of each label; labels missing
    from `categories` are dropped. The policy is applied inside each group. OCR passes
    `group_by_label=False`, because each label there is a transcription.
    """
    if policy not in ORDER_POLICIES:
        raise ValueError(f"unknown order policy {policy!r}")
    if group_by_label:
        keys = list(categories) if categories is not None else list(dict.fromkeys(g.label for g in gt))
        groups = [[i for i, g in enumerate(gt) if g.label == k] for k in dict.fromkeys(keys)]
    else:
        groups = [list(range(len(gt)))]
    out: list[int] = []
    for grp in groups:
        if policy == "original":
            out.extend(grp)
        elif policy == "random":
            g2 = list(grp)
            rng.shuffle(g2)
            out.extend(g2)
        else:
            coords = [_bins_of(gt[i], width, height) for i in grp]
            out.extend(grp[j] for j in row_order(coords, tau=tau, min_overlap=min_overlap,
                                                 point_tol_bins=point_tol_bins))
    return out
