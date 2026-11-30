"""Rewards and costs for C7 (numpy + the project's metric code; no torch).

Block level (contextual bandit, used by the classifier and the IPS/DR learners)
-----------------------------------------------------------------------------
`block_utility` scores the tokens one action produced for one block, given the GT and the
boxes already emitted in the (logged) prefix. It is a PROXY of the block's contribution to
F1@mIoU:
- each complete box: tp = fraction of IoU thresholds (0.5:0.05:0.95) met by its best
  still-unclaimed GT box; utility += tp - fp_weight * (1 - tp); a match >= 0.5 claims the GT.
  Points: +1 inside an unclaimed GT box, else -fp_weight.
- a box frame without a parsable box: -fp_weight.
- a block without box frames (text / ref / im_end): token agreement with the REDECODE (AR)
  outcome minus 1, i.e. AR is the reference for text (it is what slow mode would emit).
- an outcome that ends the answer: - early_end_weight * (fraction of GT boxes unclaimed).
Class / transcription labels are ignored at block level (they are in the episode reward).
Block reward = utility - lam * cost (cost in forwards).

Episode level (sequential RL, and every offline comparison)
-----------------------------------------------------------
`image_f1_miou`: parse the answer with `la.parse.parse_answer` and score it with the clean
per-image P/R of `la.metrics` (`image_pr_clean` / `image_point_pr_clean`), F1 per threshold,
mean over 0.5:0.05:0.95. Label mode: text_exact for OCR, class for detection / layout,
class for pointing (override with `label_mode`). This is per-image F1, not the dataset-level
image-macro P/R of the official tables.
Constrained cost formulations: `multiplicative` F1 * min(1, budget / cost) ** alpha and
`lagrangian` F1 - mu * (cost / budget - 1) with mu from dual ascent (learn.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from la import tokens as T
from la.control.features import boxes_in, iou_bins
from la.metrics import IOU_THRS


@dataclass
class UtilityCfg:
    fp_weight: float = 1.0
    match_thr: float = 0.5
    early_end_weight: float = 1.0
    thrs: tuple[float, ...] = IOU_THRS


def gt_boxes_bins(sample: Any) -> np.ndarray:
    """Non-ignored GT boxes of a DatasetSample in bin units ([N, 4], bin = px / size * 1000)."""
    W, H = float(sample.width), float(sample.height)
    rows = []
    for g in sample.gt:
        if g.kind == "box" and g.xyxy is not None and not g.ignore:
            x1, y1, x2, y2 = g.xyxy
            rows.append((x1 / W * 1000.0, y1 / H * 1000.0, x2 / W * 1000.0, y2 / H * 1000.0))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def claimed_by(prefix_boxes: Sequence[Sequence[float]], gt: np.ndarray, thr: float = 0.5
               ) -> np.ndarray:
    """Greedy, in emission order: each box claims its best unclaimed GT with IoU >= thr."""
    claimed = np.zeros(len(gt), dtype=bool)
    for b in prefix_boxes:
        _claim(b, gt, claimed, thr)
    return claimed


def _claim(b: Sequence[float], gt: np.ndarray, claimed: np.ndarray, thr: float) -> float:
    """Best IoU of box/point b against unclaimed GT; claims it if it matches. Points return
    1.0 (inside) or 0.0."""
    free = np.flatnonzero(~claimed)
    if len(free) == 0:
        return 0.0
    if len(b) == 2:
        x, y = b
        g = gt[free]
        inside = (g[:, 0] <= x) & (x <= g[:, 2]) & (g[:, 1] <= y) & (y <= g[:, 3])
        if inside.any():
            claimed[free[int(np.argmax(inside))]] = True
            return 1.0
        return 0.0
    ious = iou_bins(b, gt[free])
    j = int(np.argmax(ious))
    best = float(ious[j])
    if best >= thr:
        claimed[free[j]] = True
    return best


def block_utility(tokens: Sequence[int], terminal: bool, claimed: np.ndarray, gt: np.ndarray,
                  ar_tokens: Optional[Sequence[int]], cfg: UtilityCfg = UtilityCfg()) -> float:
    claimed = claimed.copy()
    boxes = boxes_in(tokens)
    u = 0.0
    thrs = np.asarray(cfg.thrs)
    if boxes:
        for b in boxes:
            best = _claim(b, gt, claimed, cfg.match_thr)
            tp = float(best) if len(b) == 2 else float(np.mean(best >= thrs - 1e-12))
            u += tp - cfg.fp_weight * (1.0 - tp)
    elif T.BOX_START in tokens and T.NONE_WORD not in tokens:
        u -= cfg.fp_weight
    elif ar_tokens is not None:
        n = max(len(tokens), len(ar_tokens), 1)
        agree = sum(1 for a, b in zip(tokens, ar_tokens) if a == b) / n
        u += agree - 1.0
    if terminal and len(gt):
        u -= cfg.early_end_weight * float((~claimed).sum()) / len(gt)
    return float(u)


def default_label_mode(task: str) -> str:
    if task == "ocr":
        return "text_exact"
    return "class"


def image_f1_miou(text: str, sample: Any, thrs: Sequence[float] = IOU_THRS,
                  label_mode: Optional[str] = None) -> float:
    from la.metrics.other_metric import f1, image_pr_clean
    from la.metrics.point_metric import image_point_pr_clean
    from la.parse import parse_answer

    mode = label_mode or default_label_mode(sample.task)
    items = parse_answer(text, int(sample.width), int(sample.height)).items
    wh = (float(sample.width), float(sample.height))
    if sample.metric == "point_metric":
        use_mask = len(sample.gt) > 0 and all(g.mask_rle is not None for g in sample.gt)
        p, r, *_ = image_point_pr_clean(sample.gt, items, use_mask, mode, wh=wh)
        return float(f1(p, r))
    vals = []
    for t in thrs:
        p, r, *_ = image_pr_clean(sample.gt, items, t, mode, wh=wh)
        vals.append(f1(p, r))
    return float(np.mean(vals))


def multiplicative_reward(f1: float, cost: float, budget: float, alpha: float) -> float:
    if cost <= 0:
        return float(f1)
    return float(f1 * min(1.0, budget / cost) ** alpha)


def lagrangian_reward(f1: float, cost: float, budget: float, mu: float) -> float:
    return float(f1 - mu * (cost / max(budget, 1e-9) - 1.0))


__all__ = ["UtilityCfg", "gt_boxes_bins", "claimed_by", "block_utility", "image_f1_miou",
           "default_label_mode", "multiplicative_reward", "lagrangian_reward"]
