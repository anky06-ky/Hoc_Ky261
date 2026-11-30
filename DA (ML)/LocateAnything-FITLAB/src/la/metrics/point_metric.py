"""Pointing P/R (LA-eval `calculate_pointing_metrics`, `other_metric.py:195-325`).

Compat details kept from upstream:
- keys are only lowercased (`k.lower()`), not letter-normalized; a later key that lowercases
  to the same string overwrites the earlier value (first position kept);
- every LA-compatible labelled item enters the pred dict, boxes included: they count in
  total_pred; in box mode they never match (`is_point_in_bbox` needs 2 values), in mask mode
  their first corner is tested (`is_point_in_mask` reads p[0], p[1]);
- per GT in dict order, the FIRST unused pred of the same key that falls inside matches;
- GT instances without the needed geometry still count in total_gt.
"""
from __future__ import annotations

from typing import Optional, Sequence

from la.metrics.geometry import item_coords, point_in_box, point_in_mask, rle_decode
from la.metrics.other_metric import PR
from la.metrics.textnorm import normalize_category_name
from la.schemas import GTInstance, PredItem


def _lower_collapse(pairs: Sequence[tuple[str, list]]) -> dict[str, list]:
    raw: dict[str, list] = {}
    for k, v in pairs:
        raw.setdefault(k, []).extend(v)
    out: dict[str, list] = {}
    for k, v in raw.items():
        out[k.lower()] = v
    return out


def image_point_pr(gt_items: Sequence[GTInstance], pred_items: Sequence[PredItem],
                   use_mask: bool, *, wh: Optional[tuple[float, float]] = None,
                   pred_dict: Optional[dict[str, list]] = None) -> PR:
    """(P, R, matches, total_gt, total_pred) for one image.

    `use_mask=False` is what LA-eval does for Rex `point_eval` files (GT boxes; data.md §2.6).
    With `wh`, pred coordinates are recomputed from bins with the LA clamp to [0, size-1].
    `pred_dict` (LA-eval `extracted_predictions`, raw labels) replaces `pred_items` if given.
    """
    gt = _lower_collapse([(g.label, [g]) for g in gt_items])
    pred = _lower_collapse(list(pred_dict.items())) if pred_dict is not None else \
        _lower_collapse([(it.label, [item_coords(it, wh)]) for it in pred_items
                         if it.la_compat and it.label is not None
                         and it.kind in ("box", "point") and item_coords(it, wh) is not None])
    total_gt = sum(len(v) for v in gt.values())
    total_pred = sum(len(v) for v in pred.values())
    if total_gt == 0:
        return (1.0, 1.0, 0, 0, total_pred) if total_pred == 0 else (0.0, 0.0, 0, 0, total_pred)
    if total_pred == 0:
        return (0.0, 0.0, 0, total_gt, 0)

    gts: list[tuple[str, object]] = []
    for k, insts in gt.items():
        for g in insts:
            if use_mask:
                if g.mask_rle is not None:
                    gts.append((k, rle_decode(g.mask_rle)))
            elif g.xyxy is not None:
                gts.append((k, list(g.xyxy)))
    preds = [(k, p) for k, ps in pred.items() for p in ps]

    matches = 0
    used: set[int] = set()
    for gk, geom in gts:
        for j, (pk, p) in enumerate(preds):
            if j in used or pk != gk:
                continue
            hit = point_in_mask(p, geom) if use_mask else point_in_box(p, geom)
            if hit:
                matches += 1
                used.add(j)
                break
    return (matches / total_pred, matches / total_gt, matches, total_gt, total_pred)


def image_point_pr_clean(gt_items: Sequence[GTInstance], pred_items: Sequence[PredItem],
                         use_mask: bool, label_mode: str = "class", *,
                         wh: Optional[tuple[float, float]] = None) -> PR:
    """Clean variant: point items only, ignore-aware, labels via `normalize_category_name`
    ("class") or none ("agnostic"); same first-unused rule."""
    def key(label: Optional[str]) -> Optional[str]:
        if label_mode == "agnostic":
            return ""
        return None if label is None else normalize_category_name(label)

    gts = []
    for g in gt_items:
        if g.ignore:
            continue
        if use_mask and g.mask_rle is not None:
            gts.append((key(g.label), rle_decode(g.mask_rle), True))
        elif g.xyxy is not None:
            gts.append((key(g.label), list(g.xyxy), False))
    preds = [(key(it.label), item_coords(it, wh)) for it in pred_items if it.kind == "point"]
    preds = [(k, p) for k, p in preds if p is not None]
    total_gt, total_pred = len(gts), len(preds)
    if total_gt == 0:
        return (1.0, 1.0, 0, 0, total_pred) if total_pred == 0 else (0.0, 0.0, 0, 0, total_pred)
    if total_pred == 0:
        return (0.0, 0.0, 0, total_gt, 0)
    matches = 0
    used: set[int] = set()
    for gk, geom, is_mask in gts:
        for j, (pk, p) in enumerate(preds):
            if j in used or pk is None or pk != gk:
                continue
            if point_in_mask(p, geom) if is_mask else point_in_box(p, geom):
                matches += 1
                used.add(j)
                break
    return (matches / total_pred, matches / total_gt, matches, total_gt, total_pred)
