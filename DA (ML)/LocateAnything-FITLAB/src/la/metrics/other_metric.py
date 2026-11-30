"""F1@mIoU for SROIE, HierText, DocLayNet and Dense200 (LA-eval `metrics/other_metric.py`).

compat: literal port, including key collapsing after normalization, class-agnostic greedy
matching inside GT-present keys, per-image P/R averaged over images, and samples that the
upstream code drops through an exception (see `image_pr_compat`).

clean: no key collapsing, explicit label modes, ignore-aware; same greedy rule and geometry.
"""
from __future__ import annotations

import re
import statistics
from typing import Literal, Optional, Sequence

from la.metrics.geometry import iou_xyxy, item_coords, la_clamp_box, la_clamp_point
from la.metrics.textnorm import normalize_category_name, normalize_text_exact
from la.schemas import DatasetSample, GTInstance, PredItem

PR = tuple[float, float, int, int, int]          # (P, R, matches, total_gt, total_pred)
LabelMode = Literal["agnostic", "class", "text_exact"]


# --- compat ------------------------------------------------------------------------------

def build_gt_dict(sample: DatasetSample) -> dict[str, list[list[float]]]:
    """Rex `gt` dict back from the flattened sample: label -> boxes, first-appearance order.
    Ignored GT (COCO crowd, attached from the official json) is not part of the Rex dict."""
    out: dict[str, list[list[float]]] = {}
    for g in sample.gt:
        if g.kind != "box" or g.xyxy is None or g.ignore:
            continue
        out.setdefault(g.label, []).append([float(v) for v in g.xyxy])
    return out


def compat_pred_dict(items: Sequence[PredItem], wh: Optional[tuple[float, float]]
                     ) -> dict[str, list[list[float]]]:
    """`extracted_predictions` rebuilt from parsed items, for records without `raw_answer`.

    Approximates `la_extracted_predictions` (which scoring prefers): labels are A's stripped
    labels and items keep answer order. Only items inside an LA ref group (`la_compat`) with
    a label. Points stay in the dict as 2-value entries, boxes as 4-value entries; with `wh`,
    coordinates are recomputed from bins with the upstream clamp to [0, size-1] and corner
    reordering.
    """
    out: dict[str, list[list[float]]] = {}
    for it in items:
        if not it.la_compat or it.label is None or it.kind not in ("box", "point"):
            continue
        c = item_coords(it, wh)
        if c is None:
            continue
        out.setdefault(it.label, []).append(c)
    return out


_REF_RE = re.compile(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)")
_NUM = r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
_POINT_RE = re.compile(r"<box>\s*" + _NUM * 2 + r"</box>")
_BOX_RE = re.compile(r"<box>\s*" + _NUM * 4 + r"</box>")


def la_extracted_predictions(text: str, wh: tuple[float, float], points: bool = True
                             ) -> dict[str, list[list[float]]]:
    """Literal port of LA-eval `parse_prediction` on the raw answer text.

    `points=True` is `inference_grounding_ddp.py` (per ref group: all 2-value matches first,
    then all 4-value matches); `points=False` is `inference_detection_ddp.py` (boxes only).
    Labels are the raw `[^<]+` text (no strip); values outside [0, 10000] are skipped;
    coordinates use the LA clamp with `wh`.
    """
    w, h = wh
    out: dict[str, list[list[float]]] = {}
    for label, boxes_str in _REF_RE.findall(text):
        if points:
            for m in _POINT_RE.findall(boxes_str):
                xy = [float(v) for v in m]
                if all(0 <= v <= 10000 for v in xy):
                    out.setdefault(label, []).append(la_clamp_point(xy, w, h))
        for m in _BOX_RE.findall(boxes_str):
            b = [float(v) for v in m]
            if all(0 <= v <= 10000 for v in b):
                out.setdefault(label, []).append(la_clamp_box(b, w, h))
    return out


def normalize_keys_compat(d: dict[str, list]) -> dict[str, list]:
    """`{k.lower(): v}` then `processed[normalize(k)] = v` (`other_metric.py:690-693,885-892`).

    A later key with the same normalized form overwrites the value of an earlier one; the
    dict keeps the position of the first such key (plain dict assignment semantics).
    """
    lowered: dict[str, list] = {}
    for k, v in d.items():
        lowered[k.lower()] = v
    out: dict[str, list] = {}
    for k, v in lowered.items():
        out[normalize_category_name(k)] = v
    return out


def _valid(boxes: list) -> list:
    return [b for b in boxes if b is not None and b != "None"]


def image_pr_compat(gt: dict[str, list], pred: dict[str, list], thr: float,
                    normalize: bool = True) -> Optional[PR]:
    """Port of `calculate_metrics_for_sample` (detection branch) + `calculate_detection_metrics`.

    Returns (P, R, matches, total_gt, total_pred), or None where upstream raises and the image
    is skipped by the caller's try/except (`other_metric.py:1185-1189`): this happens when a
    point-shaped prediction (2 values) sits under a GT-present key, because `calculate_iou`
    indexes `box[2]`. A dropped image counts in neither the P nor the R average.
    """
    if normalize:
        gt = normalize_keys_compat(gt)
        pred = normalize_keys_compat(pred)
    total_gt = sum(len(v) for v in gt.values())
    total_pred = sum(len(_valid(v)) for v in pred.values())
    if len(gt) == 0:
        return (1.0, 1.0, 0, total_gt, total_pred) if total_pred == 0 else \
            (0.0, 0.0, 0, total_gt, total_pred)
    if total_pred == 0:
        return (0.0, 0.0, 0, total_gt, total_pred)

    all_gt: list = []
    all_pred: list = []
    for c in gt:
        all_gt.extend(gt[c])
        all_pred.extend(_valid(pred.get(c, [])))

    matches = 0
    used: set[int] = set()
    for g in all_gt:
        best_iou = 0.0
        best = -1
        for i, p in enumerate(all_pred):
            if i in used:
                continue
            if len(p) < 4:
                return None                 # upstream IndexError -> sample skipped
            iou = iou_xyxy(g, p)
            if iou > best_iou and iou >= thr:
                best_iou = iou
                best = i
        if best != -1:
            matches += 1
            used.add(best)
    recall = matches / total_gt if total_gt > 0 else 0.0
    precision = matches / total_pred if total_pred > 0 else 0.0
    return (precision, recall, matches, total_gt, total_pred)


# --- clean -------------------------------------------------------------------------------

def _label_key(label: Optional[str], mode: LabelMode) -> Optional[str]:
    if mode == "agnostic":
        return ""
    if label is None:
        return None
    if mode == "text_exact":
        return normalize_text_exact(label)
    return normalize_category_name(label)


def _greedy(gts: list[tuple[Optional[str], list[float]]],
            preds: list[tuple[Optional[str], list[float]]],
            used: set[int], thr: float) -> int:
    """Greedy per GT in order: unused pred with the same key and the highest IoU >= thr;
    strict '>' so ties go to the first pred. Marks matched preds in `used`."""
    n = 0
    for gk, gb in gts:
        best_iou = 0.0
        best = -1
        for i, (pk, pb) in enumerate(preds):
            if i in used or pk is None or pk != gk:
                continue
            iou = iou_xyxy(gb, pb)
            if iou > best_iou and iou >= thr:
                best_iou = iou
                best = i
        if best != -1:
            used.add(best)
            n += 1
    return n


def image_pr_clean(gt_items: Sequence[GTInstance], pred_items: Sequence[PredItem], thr: float,
                   label_mode: LabelMode, *, wh: Optional[tuple[float, float]] = None) -> PR:
    """Per-image P/R without key collapsing.

    - GT: box instances. `ignore=True` GT is neither counted nor matchable; predictions that
      match an ignored GT (same rule, after the non-ignored pass) are removed from total_pred.
    - Preds: every parsed box (LA-compatible or not, labelled or not). With `wh`, geometry is
      the LA clamp from bins, so compat and clean differ only in grouping.
    - label_mode "agnostic": geometry only; "class": keys compared after
      `normalize_category_name`; "text_exact": after `normalize_text_exact` (digits kept);
      an unlabelled pred never matches.
    """
    gts = [(_label_key(g.label, label_mode), [float(v) for v in g.xyxy])
           for g in gt_items if g.kind == "box" and g.xyxy is not None and not g.ignore]
    ign = [(_label_key(g.label, label_mode), [float(v) for v in g.xyxy])
           for g in gt_items if g.kind == "box" and g.xyxy is not None and g.ignore]
    preds: list[tuple[Optional[str], list[float]]] = []
    for it in pred_items:
        if it.kind != "box":
            continue
        c = item_coords(it, wh)
        if c is not None:
            preds.append((_label_key(it.label, label_mode), c))

    used: set[int] = set()
    matches = _greedy(gts, preds, used, thr)
    n_ign_used = _greedy(ign, preds, used, thr) if ign else 0
    total_gt = len(gts)
    total_pred = len(preds) - n_ign_used
    if total_gt == 0:
        return (1.0, 1.0, 0, 0, total_pred) if total_pred == 0 else (0.0, 0.0, 0, 0, total_pred)
    if total_pred == 0:
        return (0.0, 0.0, 0, total_gt, 0)
    return (matches / total_pred, matches / total_gt, matches, total_gt, total_pred)


# --- aggregation -------------------------------------------------------------------------

def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def thr_key(t: float) -> str:
    return str(round(float(t), 2))


def _find(thrs: Sequence[float], v: float) -> Optional[int]:
    for i, t in enumerate(thrs):
        if round(float(t), 2) == v:
            return i
    return None


def dataset_f1(per_image: Sequence[Sequence[Optional[PR]]], thrs: Sequence[float]) -> dict:
    """Image-macro aggregation of `print_results` (`other_metric.py:1285-1310,1455-1463`).

    per_image[i][t] is an image_pr result or None (image dropped at that threshold).
    P_t, R_t = mean over kept images; F1_t from the averaged P_t and R_t; *_miou = mean over t.
    micro: sum(matches)/sum(total_pred) and sum(matches)/sum(total_gt) per t.
    """
    by_thr: dict[str, dict] = {}
    f1s, ps, rs, micro_f1s = [], [], [], []
    n_dropped = 0
    for ti, t in enumerate(thrs):
        rows = [img[ti] for img in per_image if img[ti] is not None]
        n_dropped = max(n_dropped, len(per_image) - len(rows))
        if rows:
            p = statistics.mean(r[0] for r in rows)
            r = statistics.mean(r[1] for r in rows)
        else:
            p = r = 0.0
        f = f1(p, r)
        m = sum(x[2] for x in rows)
        tg = sum(x[3] for x in rows)
        tp = sum(x[4] for x in rows)
        mp = m / tp if tp else 0.0
        mr = m / tg if tg else 0.0
        mf = f1(mp, mr)
        by_thr[thr_key(t)] = {"P": float(p), "R": float(r), "F1": float(f),
                              "micro_P": mp, "micro_R": mr, "micro_F1": mf}
        f1s.append(f)
        ps.append(p)
        rs.append(r)
        micro_f1s.append(mf)
    i50, i95 = _find(thrs, 0.5), _find(thrs, 0.95)

    def _at(vals: list, i: Optional[int]) -> Optional[float]:
        return None if i is None else float(vals[i])

    mean = (lambda v: float(statistics.mean(v)) if v else 0.0)
    return {
        "f1_50": _at(f1s, i50), "f1_95": _at(f1s, i95), "f1_miou": mean(f1s),
        "p_miou": mean(ps), "r_miou": mean(rs), "by_thr": by_thr,
        "micro": {"f1_50": _at(micro_f1s, i50), "f1_95": _at(micro_f1s, i95),
                  "f1_miou": mean(micro_f1s)},
        "n_images": len(per_image), "n_dropped": n_dropped,
    }
