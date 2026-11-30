"""preds.jsonl records + dataset samples -> metrics.json groups (SPEC §5.1, §6.4)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Sequence

import numpy as np

from la.metrics import IOU_THRS
from la.metrics.aggregate import aggregate_groups
from la.metrics.coco_metric import coco_f1_compat
from la.metrics.geometry import iou_xyxy, item_coords
from la.metrics.other_metric import (
    build_gt_dict, compat_pred_dict, dataset_f1, image_pr_clean, image_pr_compat,
    la_extracted_predictions, normalize_keys_compat,
)
from la.metrics.point_metric import image_point_pr, image_point_pr_clean
from la.metrics.rec_metric import query_iou, rec_scores
from la.metrics.textnorm import normalize_category_name
from la.schemas import METRICS_SCHEMA, DatasetSample, PredItem, PredRecord

GROUP_FIELDS = ("dataset", "mode", "variant", "seed", "greedy", "pass_idx", "adapter")


def group_key(r: PredRecord) -> tuple:
    return (r.dataset, r.mode, r.variant, r.seed, r.greedy, r.pass_idx, r.adapter)


def _items(r: PredRecord) -> list[PredItem]:
    return [] if r.error else list(r.items)


def _wh(r: PredRecord, s: DatasetSample) -> tuple[float, float]:
    """Original image size used for bins -> pixels: the record's, else the sample's."""
    if r.image_wh and r.image_wh[0] > 0 and r.image_wh[1] > 0:
        return (float(r.image_wh[0]), float(r.image_wh[1]))
    return (float(s.width), float(s.height))


def compat_extracted(r: PredRecord, s: DatasetSample, points: bool = True
                     ) -> dict[str, list[list[float]]]:
    """LA-eval `extracted_predictions` of a record: from `raw_answer` with the upstream
    regexes and raw labels; records without a raw answer fall back to the parsed items."""
    if r.error:
        return {}
    if r.raw_answer:
        return la_extracted_predictions(r.raw_answer, _wh(r, s), points=points)
    items = _items(r) if points else [it for it in _items(r) if it.kind == "box"]
    return compat_pred_dict(items, _wh(r, s))


def _clean_modes(task: str) -> list[str]:
    """SPEC §6.4: text_exact only for OCR, class only for detection and layout."""
    if task == "ocr":
        return ["agnostic", "text_exact"]
    if task in ("detection", "layout"):
        return ["agnostic", "class"]
    return ["agnostic"]


def _score_group(pairs: list[tuple[DatasetSample, PredRecord]], thrs: Sequence[float]
                 ) -> tuple[dict, dict]:
    """(compat, clean) for the records of one group; all samples share one metric kind."""
    metric = pairs[0][0].metric
    task = pairs[0][0].task
    if metric == "coco_fasteval":
        compat = coco_f1_compat([s for s, _ in pairs], [_items(r) for _, r in pairs], thrs,
                                wh=[_wh(r, s) for s, r in pairs],
                                extracted=[compat_extracted(r, s, points=False)
                                           if r.raw_answer and not r.error else None
                                           for s, r in pairs])
    elif metric == "point_metric":
        per = []
        for s, r in pairs:
            pr = image_point_pr(s.gt, _items(r), use_mask=False, wh=_wh(r, s),
                                pred_dict=compat_extracted(r, s))
            per.append([pr] * len(thrs))       # upstream: one pass, same for every thr
        compat = dataset_f1(per, thrs)
    else:
        per = []
        for s, r in pairs:
            gt = build_gt_dict(s)
            pred = compat_extracted(r, s)
            per.append([image_pr_compat(gt, pred, t) for t in thrs])
        compat = dataset_f1(per, thrs)

    clean: dict = {}
    for mode in _clean_modes(task):
        per = []
        for s, r in pairs:
            if metric == "point_metric":
                use_mask = all(g.mask_rle is not None for g in s.gt) and len(s.gt) > 0
                pr = image_point_pr_clean(s.gt, _items(r), use_mask, mode, wh=_wh(r, s))
                per.append([pr] * len(thrs))
            else:
                per.append([image_pr_clean(s.gt, _items(r), t, mode, wh=_wh(r, s))
                            for t in thrs])
        clean[mode] = dataset_f1(per, thrs)
    return compat, clean


def score_records(samples: dict[tuple[str, str], DatasetSample], records: Sequence[PredRecord],
                  thrs: Sequence[float] = IOU_THRS) -> list[dict]:
    """One §6.4 group dict per (dataset, mode, variant, seed, greedy, pass_idx, adapter).

    Errored records score as empty predictions and count in n_errors. A group that lacks
    any sample of its dataset (as present in `samples`) is "complete": false. Records whose
    sample is unknown are ignored (count them with `unknown_records`). If a sample appears
    twice in a group, the last line wins.
    """
    per_dataset: dict[str, set[str]] = {}
    for (ds, sid) in samples:
        per_dataset.setdefault(ds, set()).add(sid)

    groups: "OrderedDict[tuple, OrderedDict[str, PredRecord]]" = OrderedDict()
    for r in records:
        if (r.dataset, r.sample_id) not in samples:
            continue
        groups.setdefault(group_key(r), OrderedDict())[r.sample_id] = r

    slow_index: dict[tuple, dict[str, float]] = {}
    for key, recs in groups.items():
        if key[1] == "slow":
            slow_index[(key[0],) + key[2:]] = {
                sid: r.timing.t_generate_s for sid, r in recs.items()
                if r.timing is not None and not r.error}

    out: list[dict] = []
    for key, recs in groups.items():
        rs = list(recs.values())
        pairs = [(samples[(r.dataset, r.sample_id)], r) for r in rs]
        compat, clean = _score_group(pairs, thrs)
        ref = slow_index.get((key[0],) + key[2:])
        if ref is None and key[2] != "stock":
            ref = slow_index.get((key[0], "stock") + key[3:])
        g = dict(zip(GROUP_FIELDS, key))
        g.update({
            "n_images": len(rs),
            "n_errors": sum(1 for r in rs if r.error),
            "complete": set(recs) >= per_dataset.get(key[0], set()),
            "compat": compat,
            "clean": clean,
            "diag": diagnostics(samples, rs),
            "decode": decode_summary(rs),
            "timing": timing_summary(rs, ref),
            "vram": vram_summary(rs),
        })
        if pairs[0][0].task == "grounding":
            g["rec"] = rec_scores([query_iou(s, _items(r), _wh(r, s)) for s, r in pairs])
        out.append(g)
    return out


def unknown_records(samples: dict[tuple[str, str], DatasetSample],
                    records: Sequence[PredRecord]) -> int:
    """Records whose (dataset, sample_id) is not in `samples`; score_records skips them."""
    return sum(1 for r in records if (r.dataset, r.sample_id) not in samples)


def build_metrics(run_id: str, samples: dict[tuple[str, str], DatasetSample],
                  records: Sequence[PredRecord], thrs: Sequence[float] = IOU_THRS) -> dict:
    """Full metrics.json dict (schema la.metrics/1): groups plus summary rows."""
    groups = score_records(samples, records, thrs)
    return {"schema": METRICS_SCHEMA, "run_id": run_id, "iou_thrs": [float(t) for t in thrs],
            "groups": groups, "summary": aggregate_groups(groups)}


# --- diagnostics -------------------------------------------------------------------------

def _rate(num: float, den: float) -> Optional[float]:
    return float(num) / float(den) if den else None


def diagnostics(samples: dict[tuple[str, str], DatasetSample], records: Sequence[PredRecord]
                ) -> dict:
    """Per-group diagnostics.

    parse_fail_rate = n_malformed / (n_items + n_malformed) over box spans;
    noncompat_rate = items outside an LA ref group / items;
    unlabeled_rate = items without label / items;
    dup_box_rate = boxes that repeat an earlier box of the same record (same label, IoU > 0.95)
      / boxes, so it stays in [0, 1];
    label_miss_rate (OCR only, else None) = LA-compatible boxes whose normalized label is not
      a normalized GT key / LA-compatible boxes;
    points_in_box_task = point items in non-pointing datasets;
    compat_dropped_images = images the LA box metric skips (point under a GT key, R9);
    truncated_rate = terminated == "max_len" / records.
    """
    n_items = n_malformed = n_unlabeled = n_noncompat = 0
    n_boxes = n_dup = 0
    n_compat_boxes = n_label_miss = 0
    points_in_box_task = 0
    dropped = 0
    is_ocr = False
    for r in records:
        s = samples.get((r.dataset, r.sample_id))
        items = [it for it in _items(r) if it.kind in ("box", "point")]
        n_items += len(items)
        n_malformed += int(r.parse.get("n_malformed", 0)) if (r.parse and not r.error) else 0
        n_unlabeled += sum(1 for it in items if it.label is None)
        n_noncompat += sum(1 for it in items if not it.la_compat)
        boxes = [it for it in items if it.kind == "box" and it.xyxy is not None]
        n_boxes += len(boxes)
        for j in range(1, len(boxes)):
            if any(boxes[i].label == boxes[j].label and
                   iou_xyxy(boxes[i].xyxy, boxes[j].xyxy) > 0.95 for i in range(j)):
                n_dup += 1
        if s is None:
            continue
        if s.metric != "point_metric":
            points_in_box_task += sum(1 for it in items if it.kind == "point")
        if s.metric == "other_metric":
            pred = compat_extracted(r, s)
            if image_pr_compat(build_gt_dict(s), pred, 0.5) is None:
                dropped += 1
        if s.task == "ocr":
            is_ocr = True
            keys = set(normalize_keys_compat(build_gt_dict(s)).keys())
            for it in boxes:
                if it.la_compat and it.label is not None:
                    n_compat_boxes += 1
                    if normalize_category_name(it.label) not in keys:
                        n_label_miss += 1
    n_rec = len(records)
    return {
        "parse_fail_rate": _rate(n_malformed, n_items + n_malformed) or 0.0,
        "noncompat_rate": _rate(n_noncompat, n_items) or 0.0,
        "unlabeled_rate": _rate(n_unlabeled, n_items) or 0.0,
        "dup_box_rate": _rate(n_dup, n_boxes) or 0.0,
        "label_miss_rate": (_rate(n_label_miss, n_compat_boxes) or 0.0) if is_ocr else None,
        "points_in_box_task": points_in_box_task,
        "compat_dropped_images": dropped,
        "truncated_rate": _rate(sum(1 for r in records if r.terminated == "max_len"), n_rec)
        or 0.0,
        "n_malformed": n_malformed,
        "n_items": n_items,
    }


def decode_summary(records: Sequence[PredRecord]) -> dict:
    """fallback_rate = sum(switch_to_ar) / sum(num_boxes); block counts summed with accept
    rates; verify rejection rates by type; mean n_forward; tokens per forward."""
    stats = [r.decode_stats for r in records if r.decode_stats is not None and not r.error]
    if not stats:
        return {"fallback_rate": None, "switch_to_ar_mean": None, "ar_premature_stop_rate": None,
                "blocks": {}, "tokens_per_forward": None, "n_forward_mean": None,
                "verify": None, "n_records": 0}
    n_sw = sum(d.switch_to_ar for d in stats)
    n_box = sum(d.num_boxes for d in stats)
    blocks: dict[str, dict] = {}
    for d in stats:
        for name, bc in d.blocks.items():
            b = blocks.setdefault(name, {"drafted": 0, "accepted": 0})
            b["drafted"] += bc.drafted
            b["accepted"] += bc.accepted
    for b in blocks.values():
        b["accept_rate"] = _rate(b["accepted"], b["drafted"])
    n_fwd = sum(d.n_forward for d in stats)
    toks = sum(r.timing.n_new_tokens for r in records
               if r.decode_stats is not None and not r.error and r.timing is not None)
    verify = None
    vs = [d.verify for d in stats if d.verify is not None]
    if vs:
        checked: dict[str, int] = {}
        rejected: dict[str, int] = {}
        for v in vs:
            for k, n in v.checked.items():
                checked[k] = checked.get(k, 0) + n
            for k, n in v.rejected.items():
                rejected[k] = rejected.get(k, 0) + n
        verify = {"checked": checked, "rejected": rejected,
                  "reject_rate": {k: _rate(rejected.get(k, 0), n) for k, n in checked.items()},
                  "corrections": sum(v.corrections for v in vs),
                  "first_slot_rejects": sum(v.first_slot_rejects for v in vs)}
    return {
        "fallback_rate": _rate(n_sw, n_box),
        "switch_to_ar_mean": n_sw / len(stats),
        "ar_premature_stop_rate": sum(1 for d in stats if d.ar_premature_stop) / len(stats),
        "blocks": blocks,
        "tokens_per_forward": _rate(toks, n_fwd),
        "n_forward_mean": n_fwd / len(stats),
        "verify": verify,
        "n_records": len(stats),
    }


def _pct(v: list[float], q: float) -> Optional[float]:
    return float(np.percentile(v, q)) if v else None


def timing_summary(records: Sequence[PredRecord], slow_reference: Optional[dict]) -> dict:
    """Means and p50/p90 of t_generate_s and t_e2e_s; boxes/s and tokens/s over generate time.

    `slow_reference`: {sample_id: t_generate_s} of the slow records of the same run, dataset
    and run key. speedup_vs_slow = sum(slow t) / sum(this t) over the shared samples, else null.
    """
    ok = [r for r in records if r.timing is not None and not r.error]
    tg = [r.timing.t_generate_s for r in ok]
    te = [r.timing.t_e2e_s for r in ok]
    t_sum = float(sum(tg))
    n_box = sum(sum(1 for it in r.items if it.kind == "box") for r in ok)
    n_tok = sum(r.timing.n_new_tokens for r in ok)
    speedup = None
    if slow_reference:
        common = [r for r in ok if r.sample_id in slow_reference]
        mine = sum(r.timing.t_generate_s for r in common)
        if common and mine > 0:
            speedup = float(sum(slow_reference[r.sample_id] for r in common) / mine)
    return {
        "t_generate_mean_s": float(np.mean(tg)) if tg else None,
        "t_generate_p50_s": _pct(tg, 50), "t_generate_p90_s": _pct(tg, 90),
        "t_e2e_mean_s": float(np.mean(te)) if te else None,
        "t_e2e_p50_s": _pct(te, 50), "t_e2e_p90_s": _pct(te, 90),
        "boxes_per_s": n_box / t_sum if t_sum > 0 else None,
        "tokens_per_s": n_tok / t_sum if t_sum > 0 else None,
        "speedup_vs_slow": speedup,
    }


def vram_summary(records: Sequence[PredRecord]) -> dict:
    v = [r.vram for r in records if r.vram is not None]
    return {"peak_alloc_mb_max": max((x.peak_alloc_mb for x in v), default=None),
            "peak_reserved_mb_max": max((x.peak_reserved_mb for x in v), default=None)}
