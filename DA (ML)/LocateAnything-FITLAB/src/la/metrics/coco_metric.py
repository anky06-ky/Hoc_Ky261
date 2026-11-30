"""COCO F1 as LA computes it: `convert_coco_lvis_to_standard_format.py --positive_only`,
FastEvaluate `COCOEval` (`cocoeval.cpp`, bbox, area "all", maxDets 100) and
`coco_lvis_metric.py` (`safe_mean` over categories, F1 of the means).

Port notes (all from the upstream sources):
- Every detection has conf 0.2, so "score order" is the output order (stable merge sort),
  per image and across images (sample order).
- Matching per detection over GT sorted non-ignored first; ties on IoU go to the LAST GT
  (`if iou < best: continue`), a match needs IoU >= t; crowd GT may match many times and
  uses IoU = inter / area(dt); a detection matched to a crowd GT is ignored.
- Per category and threshold: recall = final recall; precision = interpolated precision
  `q[r]` at the highest recall threshold r with q > 0 (recall thresholds 0:0.01:1, indices
  found with "first rc > thr").
- `precision_value_tmp`, `precision50_value`, `precision95_value` are not reset when no
  positive precision exists: they carry the previous value over (across thresholds and
  across categories; uninitialised first use is modelled as 0.0). `replicate_bug=False`
  resets them to 0.0 instead.
- `safe_mean` averages only values > 0, so categories with zero recall leave the recall mean
  while a carried-over precision may still enter the precision mean.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from la.metrics import IOU_THRS
from la.metrics.geometry import iou_xywh_coco, la_clamp_box
from la.metrics.other_metric import f1, thr_key, _find
from la.schemas import DatasetSample, PredItem

COCO_CATEGORIES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)   # instances_val2017.json category order (by id)

_EPS = 2.220446049250313e-16
_REC_THRS = [i * 0.01 for i in range(101)]


def _cat_key(name: str) -> str:
    """`name.lower().replace("_", " ")`, both for GT category names and predicted labels."""
    return str(name).lower().replace("_", " ")


def safe_mean(values: Sequence[float]) -> float:
    vals = [v for v in values if v > 0]
    return float(np.mean(vals)) if vals else 0.0


def _xyxy_to_xywh(b: Sequence[float]) -> list[float]:
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def _match_image(gts: list[tuple[list[float], bool]], dts: list[list[float]],
                 thrs: Sequence[float]) -> tuple[list[list[int]], list[list[int]], list[int]]:
    """evaluateImg for one (image, category). gts: (xywh, iscrowd) in annotation order.

    Returns per threshold dtm (1 = matched), dtIg (1 = ignored) and gtIg (sorted order)."""
    order = sorted(range(len(gts)), key=lambda i: 1 if gts[i][1] else 0)   # stable
    g_sorted = [gts[i] for i in order]
    gt_ig = [1 if c else 0 for _, c in g_sorted]
    iscrowd = gt_ig[:]                       # ignore == iscrowd for area "all"
    D, G = len(dts), len(g_sorted)
    ious = [[iou_xywh_coco(dts[d], g_sorted[g][0], bool(iscrowd[g])) for g in range(G)]
            for d in range(D)] if (D and G) else []
    dtm_all, dtig_all = [], []
    for t in thrs:
        gtm = [0] * G
        dtm = [0] * D
        dtig = [0] * D
        if ious:
            for d in range(D):
                best = t
                m = -1
                for g in range(G):
                    if gtm[g] > 0 and not iscrowd[g]:
                        continue
                    if m > -1 and gt_ig[m] == 0 and gt_ig[g] == 1:
                        break
                    if ious[d][g] < best:
                        continue
                    best = ious[d][g]
                    m = g
                if m == -1:
                    continue
                dtig[d] = gt_ig[m]
                dtm[d] = 1
                gtm[m] = d + 1
        dtm_all.append(dtm)
        dtig_all.append(dtig)
    return dtm_all, dtig_all, gt_ig


def _accumulate(per_img: list[tuple[list[list[int]], list[list[int]], list[int]]], T: int
                ) -> Optional[tuple[list[float], list[list[float]], list[int], list[int], int]]:
    """accumulate for one category (area "all", maxDet already applied).

    Returns (recall[t], q[t][r], tp_final[t], fp_final[t], npig), or None when the category
    is left at -1 upstream (no image had GT or detections, or no non-ignored GT)."""
    if not per_img:
        return None
    gt_ig = [v for _, _, g in per_img for v in g]
    npig = sum(1 for v in gt_ig if v == 0)
    if npig == 0:
        return None
    recall, qs, tpf, fpf = [], [], [], []
    for t in range(T):
        dtm = [v for m, _, _ in per_img for v in m[t]]
        dtig = [v for _, ig, _ in per_img for v in ig[t]]
        tp = np.cumsum([1.0 if (m and not ig) else 0.0 for m, ig in zip(dtm, dtig)])
        fp = np.cumsum([1.0 if (not m and not ig) else 0.0 for m, ig in zip(dtm, dtig)])
        nd = len(tp)
        rc = [float(v) / npig for v in tp]
        pr = [float(a) / (float(b) + float(a) + _EPS) for a, b in zip(tp, fp)]
        recall.append(rc[-1] if nd else 0.0)
        for i in range(nd - 1, 0, -1):
            if pr[i] > pr[i - 1]:
                pr[i - 1] = pr[i]
        inds = []
        p1 = p2 = 0
        R = len(_REC_THRS)
        while p1 < nd and p2 < R:
            if rc[p1] <= _REC_THRS[p2]:
                p1 += 1
            else:
                inds.append(p1)
                p2 += 1
        while p2 < R:
            inds.append(nd)
            p2 += 1
        q = [0.0] * R
        for i in range(R):
            if inds[i] < nd:
                q[i] = pr[inds[i]]
            else:
                break
        qs.append(q)
        tpf.append(int(tp[-1]) if nd else 0)
        fpf.append(int(fp[-1]) if nd else 0)
    return recall, qs, tpf, fpf, npig


def _last_positive(q: Optional[list[float]]) -> Optional[float]:
    if q is None:
        return None
    for v in reversed(q):
        if v > 0:
            return v
    return None


def coco_image_order(samples: Sequence[DatasetSample]) -> list[int]:
    """Indices of `samples` in FastEvaluate image order (see `coco_f1_compat`)."""
    pos = [s.meta.get("coco_img_index") if isinstance(s.meta, dict) else None for s in samples]
    if all(isinstance(p, int) for p in pos):
        return sorted(range(len(samples)), key=lambda i: (pos[i], samples[i].sample_id))
    return sorted(range(len(samples)), key=lambda i: samples[i].sample_id)


def coco_f1_compat(samples: Sequence[DatasetSample], preds: Sequence[list[PredItem]],
                   thrs: Sequence[float] = IOU_THRS, max_dets: int = 100, *,
                   replicate_bug: bool = True, positive_only: bool = True,
                   category_order: Optional[Sequence[str]] = None,
                   wh: Optional[Sequence[tuple[float, float]]] = None,
                   extracted: Optional[Sequence[Optional[dict[str, list]]]] = None) -> dict:
    """FastEvaluate clone. `preds[i]` are the parsed items of `samples[i]`.

    Category set K: categories with at least one GT instance in `samples` (crowd included),
    in `category_order` (default: COCO id order, then first appearance). Detections: LA-
    compatible labelled boxes (points dropped); label key `lower().replace("_", " ")` must be
    a known category; with `positive_only`, categories absent from the image GT are dropped
    (images without any GT keep all). Boxes use the LA clamp from bins with `wh[i]`
    (default: the sample's width/height). `extracted[i]`, when given and not None, replaces
    the items of image i with LA-eval `extracted_predictions` (`la_extracted_predictions`
    with points=False); otherwise items are grouped by raw label, as `parse_prediction`
    does. Output keys as `dataset_f1`.

    Images are evaluated in FastEvaluate's `params.imgIds` order, i.e. the position of each
    image in the `images` array of instances_val2017.json (meta["coco_img_index"], set by
    `attach_coco_crowd`), whatever the input order: with tied scores the precision at the
    last recall step depends on that order. Without the index for every sample, images are
    sorted by sample_id so the result is still order-independent.
    """
    if len(samples) != len(preds) or (extracted is not None and len(extracted) != len(preds)):
        raise ValueError("samples, preds and extracted differ in length")
    T = len(thrs)
    order = list(category_order) if category_order is not None else list(COCO_CATEGORIES)
    known = {_cat_key(c) for c in order}
    present: list[str] = []
    for s in samples:
        for g in s.gt:
            k = _cat_key(g.label)
            known.add(k)
            if k not in present:
                present.append(k)
    rank = {_cat_key(c): i for i, c in enumerate(order)}
    cats = sorted(present, key=lambda k: (rank.get(k, len(rank)), present.index(k)))

    # per category: list of per-image evaluateImg results, images in GT-json order
    per_cat: dict[str, list] = {k: [] for k in cats}
    for i in coco_image_order(samples):
        s, items = samples[i], preds[i]
        w, h = (wh[i] if wh is not None else (s.width, s.height))
        gt_by: dict[str, list[tuple[list[float], bool]]] = {}
        for g in s.gt:
            if g.kind != "box" or g.xyxy is None:
                continue
            gt_by.setdefault(_cat_key(g.label), []).append((_xyxy_to_xywh(g.xyxy), bool(g.ignore)))
        img_cats = {_cat_key(g.label) for g in s.gt}
        if extracted is not None and extracted[i] is not None:
            raw = extracted[i]
        else:
            raw = {}
            for it in items:
                if it.kind == "box" and it.la_compat and it.label is not None \
                        and len(it.bins) == 4:
                    raw.setdefault(it.label, []).append(la_clamp_box(it.bins, w, h))
        # converter order: raw label by raw label, then the boxes of each label
        dt_by: dict[str, list[list[float]]] = {}
        for label, coords in raw.items():
            k = _cat_key(label)
            if k not in known:
                continue
            if positive_only and img_cats and k not in img_cats:
                continue
            for c in coords:
                if len(c) == 4:
                    dt_by.setdefault(k, []).append(_xyxy_to_xywh(c))
        for k in cats:
            g = gt_by.get(k, [])
            d = dt_by.get(k, [])[:max_dets]
            if not g and not d:
                continue
            per_cat[k].append(_match_image(g, d, thrs))

    # accumulate + coco_lvis_metric per category, chains carried as in cocoeval.cpp
    tmp = p50 = p95 = 0.0
    prec_k, rec_k, p50_k, r50_k, p95_k, r95_k = [], [], [], [], [], []
    p_kt: list[list[float]] = []
    r_kt: list[list[float]] = []
    tp_t = [0] * T
    fp_t = [0] * T
    npig_tot = 0
    for k in cats:
        acc = _accumulate(per_cat[k], T)
        if acc is None:
            rec = [-1.0] * T
            qs: list[Optional[list[float]]] = [None] * T
        else:
            rec, qs_, tpf, fpf, npig = acc
            qs = list(qs_)
            npig_tot += npig
            for t in range(T):
                tp_t[t] += tpf[t]
                fp_t[t] += fpf[t]
        if not replicate_bug:
            tmp = p50 = p95 = 0.0
        v = _last_positive(qs[0])
        p50 = v if v is not None else p50
        v = _last_positive(qs[T - 1])
        p95 = v if v is not None else p95
        row = []
        for t in range(T):
            v = _last_positive(qs[t])
            if v is not None:
                tmp = v
            elif not replicate_bug:
                tmp = 0.0
            row.append(tmp)
        p_kt.append(row)
        r_kt.append(list(rec))
        prec_k.append(sum(row) / T)
        rec_k.append(sum(rec) / T)
        p50_k.append(p50)
        r50_k.append(rec[0])
        p95_k.append(p95)
        r95_k.append(rec[T - 1])

    by_thr: dict[str, dict] = {}
    micro_f1s = []
    for t in range(T):
        p = safe_mean([row[t] for row in p_kt])
        r = safe_mean([row[t] for row in r_kt])
        mp = tp_t[t] / (tp_t[t] + fp_t[t]) if (tp_t[t] + fp_t[t]) else 0.0
        mr = tp_t[t] / npig_tot if npig_tot else 0.0
        micro_f1s.append(f1(mp, mr))
        by_thr[thr_key(thrs[t])] = {"P": p, "R": r, "F1": f1(p, r),
                                    "micro_P": mp, "micro_R": mr, "micro_F1": micro_f1s[-1]}
    p_m, r_m = safe_mean(prec_k), safe_mean(rec_k)
    i50, i95 = _find(thrs, 0.5), _find(thrs, 0.95)
    return {
        "f1_50": f1(safe_mean(p50_k), safe_mean(r50_k)) if i50 == 0 else None,
        "f1_95": f1(safe_mean(p95_k), safe_mean(r95_k)) if i95 == T - 1 else None,
        "f1_miou": f1(p_m, r_m), "p_miou": p_m, "r_miou": r_m, "by_thr": by_thr,
        "micro": {"f1_50": None if i50 is None else micro_f1s[i50],
                  "f1_95": None if i95 is None else micro_f1s[i95],
                  "f1_miou": float(np.mean(micro_f1s)) if micro_f1s else 0.0},
        "n_images": len(samples), "n_categories": len(cats),
    }
