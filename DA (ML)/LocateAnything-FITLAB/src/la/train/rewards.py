"""C1 Box-GRPO rewards: per-box and per-sequence rewards of one rollout (pure Python + numpy).

A rollout answer is turned into predicted boxes at the token level (`extract_pred_boxes`),
so every box knows which decode blocks carried its coordinate tokens; per-box rewards can
then be credited to exactly those blocks (la.train.grpo).

Matching: one maximum-IoU assignment (Hungarian; scipy if installed, else the numpy
implementation below) between predicted and GT boxes, in bin units, restricted to pairs
whose label keys are compatible (`label_mode`). A pair counts as a true positive at
threshold t when IoU >= t. The sequence reward is F1 averaged over t in 0.5:0.05:0.95
(F1@mIoU-like; the eval's compat matcher is greedy per threshold, so this is an upper
bound of it for the same predictions, not a re-implementation).

Per-box reward (each predicted box, in answer order):
- tp      matched with IoU >= match_thr: credit (soft F1 credit = fraction of thresholds
          passed, or the IoU) + text_weight * transcription similarity (OCR, optional);
- dup     unmatched and IoU >= dup_iou with an earlier predicted box of the same key:
          -dup_penalty;
- franken unmatched and its x-interval matches one GT box while its y-interval matches a
          different one (la.heads.metrics.score_block rule): -franken_penalty;
- fp      any other unmatched box: -fp_penalty.
Unmatched GT boxes only enter through recall in the sequence reward.
Points and <box>None</box> are not rewarded per box (C1 targets box layouts).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Optional, Sequence

from la import tokens as T
from la.heads.metrics import interval_iou, iou
from la.metrics.textnorm import normalize_category_name, normalize_text_exact

LabelMode = Literal["class", "agnostic", "gt_keys"]
F1_THRS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


# --- data types ------------------------------------------------------------------------------

@dataclass(frozen=True)
class PredBox:
    bins: tuple[float, float, float, float]       # x1, y1, x2, y2 in bins [0, 1000]
    label: Optional[str]                          # sticky label of the last <ref>..</ref>
    blocks: tuple[int, ...] = ()                  # decode blocks holding its coord tokens


@dataclass(frozen=True)
class GTBox:
    bins: tuple[float, float, float, float]
    label: str


@dataclass(frozen=True)
class ParsedAnswer:
    boxes: tuple[PredBox, ...]
    n_units: int                                  # ref + box/point/none units seen
    n_malformed: int                              # <box> units that are neither box, point nor None
    n_points: int
    n_none: int
    has_im_end: bool


@dataclass
class RewardCfg:
    label_mode: LabelMode = "class"               # detection / layout
    ocr_label_mode: LabelMode = "agnostic"        # task == "ocr" (labels are transcriptions)
    match_thr: float = 0.5
    box_credit: Literal["soft_f1", "iou"] = "soft_f1"
    seq_metric: Literal["f1_miou", "f1_50"] = "f1_miou"
    dup_iou: float = 0.5
    dup_penalty: float = 0.5
    franken_iou: float = 0.5                      # interval IoU for the Frankenbox test
    franken_penalty: float = 0.5
    fp_penalty: float = 0.0
    text_weight: float = 0.0                      # OCR: + w * normalized edit similarity on tp
    malformed_penalty: float = 0.5                # sequence: - w * malformed / units
    no_end_penalty: float = 0.0                   # sequence: - w if the answer has no <|im_end|>
    fallback_cost: float = 0.0                    # sequence: - w * hybrid-trigger blocks / blocks


@dataclass
class RewardOut:
    seq: float                                    # sequence reward (after penalties)
    box: list[float]                              # one per PredBox, answer order
    kinds: list[str]                              # tp | dup | franken | fp
    match: list[Optional[int]]                    # GT index of each pred (None if unmatched)
    match_iou: list[float]
    f1: dict = field(default_factory=dict)        # f1_50, f1_miou, precision_50, recall_50
    n_pred: int = 0
    n_gt: int = 0


# --- token-level answer parsing --------------------------------------------------------------

def extract_pred_boxes(answer_ids: Sequence[int], block_spans: Sequence[tuple[int, int]],
                       decode: Callable[[Sequence[int]], str]) -> ParsedAnswer:
    """Boxes of a generated answer with the decode blocks that produced their coordinates.

    answer_ids: generated ids (prompt excluded). block_spans: per decode block the answer
    span [start, end) of the tokens it appended. decode: ids -> text (labels). Grammar as
    la.parse: `<ref>..</ref>` sets a sticky label; `<box>` + 4 coords + `</box>` is a box;
    2 coords a point; `None` the empty box; anything else between <box> and </box> (or an
    unterminated <box>) is malformed. Parsing stops at the first <|im_end|>.
    """
    ids = [int(t) for t in answer_ids]
    owner = [-1] * len(ids)
    for b, (s, e) in enumerate(block_spans):
        for i in range(max(0, s), min(e, len(ids))):
            owner[i] = b
    boxes: list[PredBox] = []
    label: Optional[str] = None
    n_units = n_mal = n_pts = n_none = 0
    has_end = False
    i, n = 0, len(ids)
    while i < n:
        t = ids[i]
        if t == T.IM_END:
            has_end = True
            break
        if t == T.REF_START:
            j = i + 1
            while j < n and ids[j] not in (T.REF_END, T.REF_START, T.BOX_START, T.IM_END):
                j += 1
            if j < n and ids[j] == T.REF_END:
                label = decode(ids[i + 1:j]).strip()
                n_units += 1
                i = j + 1
            else:
                i = j
            continue
        if t == T.BOX_START:
            j = i + 1
            while j < n and ids[j] not in (T.BOX_END, T.BOX_START, T.REF_START, T.IM_END):
                j += 1
            n_units += 1
            inner = ids[i + 1:j]
            closed = j < n and ids[j] == T.BOX_END
            if closed and len(inner) == 4 and all(T.is_coord(x) for x in inner):
                bins = tuple(float(T.coord_to_bin(x)) for x in inner)
                blk = tuple(sorted({owner[k] for k in range(i + 1, j) if owner[k] >= 0}))
                boxes.append(PredBox(bins=bins, label=label, blocks=blk))  # type: ignore[arg-type]
            elif closed and len(inner) == 2 and all(T.is_coord(x) for x in inner):
                n_pts += 1
            elif closed and inner == [T.NONE_WORD]:
                n_none += 1
            else:
                n_mal += 1
            i = j + 1 if closed else j
            continue
        i += 1
    return ParsedAnswer(boxes=tuple(boxes), n_units=n_units, n_malformed=n_mal, n_points=n_pts,
                        n_none=n_none, has_im_end=has_end)


# --- assignment ------------------------------------------------------------------------------

def _lsa_numpy(cost):
    """Min-cost assignment for an n x m cost matrix (n <= m), O(n^2 m), numpy inner loop.

    Shortest augmenting path with potentials (the classic e-maxx formulation). Returns
    col_of_row: list of the column assigned to each row.
    """
    import numpy as np
    n, m = cost.shape
    INF = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)          # p[j] = row (1-based) matched to column j
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            upd = free & (cur < minv[1:])
            minv[1:][upd] = cur[upd]
            way[1:][upd] = j0
            masked = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(masked)) + 1
            delta = masked[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col_of_row = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            col_of_row[p[j] - 1] = j - 1
    return col_of_row


def max_score_assignment(score: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Pairs (row, col) maximizing the total score; every row or every column is assigned.

    Uses scipy.optimize.linear_sum_assignment when importable, else `_lsa_numpy`.
    """
    import numpy as np
    s = np.asarray(score, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] == 0 or s.shape[1] == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
        r, c = linear_sum_assignment(-s)
        return sorted(zip(r.tolist(), c.tolist()))
    except ImportError:
        pass
    if s.shape[0] <= s.shape[1]:
        cols = _lsa_numpy(-s)
        return [(i, j) for i, j in enumerate(cols) if j >= 0]
    rows = _lsa_numpy(-s.T)
    return sorted((i, j) for j, i in enumerate(rows) if i >= 0)


# --- helpers ---------------------------------------------------------------------------------

def label_key(label: Optional[str], mode: LabelMode) -> Optional[str]:
    if mode == "agnostic":
        return ""
    if label is None:
        return None
    return normalize_category_name(label)


def edit_similarity(a: str, b: str) -> float:
    """1 - Levenshtein(a, b) / max(len), on `normalize_text_exact` keys; 1.0 for two empties."""
    a, b = normalize_text_exact(a or ""), normalize_text_exact(b or "")
    if not a and not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b))


def soft_credit(v: float, thrs: Sequence[float] = F1_THRS) -> float:
    """Fraction of thresholds passed: the per-box share of F1@mIoU."""
    return sum(1 for t in thrs if v >= t - 1e-12) / len(thrs)


def f1_from_counts(tp: int, n_pred: int, n_gt: int) -> float:
    if n_gt == 0 and n_pred == 0:
        return 1.0
    if tp == 0:
        return 0.0
    p, r = tp / n_pred, tp / n_gt
    return 2 * p * r / (p + r)


def is_franken(pred: Sequence[float], gts: Sequence[Sequence[float]], thr: float = 0.5) -> bool:
    """x-interval matches one GT and y-interval a different one (la.heads.metrics rule)."""
    xs = {i for i, g in enumerate(gts) if interval_iou(pred[0], pred[2], g[0], g[2]) >= thr}
    if not xs:
        return False
    ys = {i for i, g in enumerate(gts) if interval_iou(pred[1], pred[3], g[1], g[3]) >= thr}
    return any(i != j for i in xs for j in ys)


# --- reward ----------------------------------------------------------------------------------

def compute_reward(parsed: ParsedAnswer, gt: Sequence[GTBox], cfg: RewardCfg, task: str = "detection",
                   n_trigger_blocks: int = 0, n_blocks: int = 0) -> RewardOut:
    """Per-box and sequence reward of one rollout (see module docstring)."""
    mode: LabelMode = cfg.ocr_label_mode if task == "ocr" else cfg.label_mode
    preds = list(parsed.boxes)
    pk = [label_key(p.label, mode) for p in preds]
    gk = [label_key(g.label, mode) for g in gt]
    gt_keys = {k for k in (label_key(g.label, "class") for g in gt) if k is not None}

    def allowed(i: int, j: int) -> bool:
        if mode == "gt_keys":
            k = label_key(preds[i].label, "class")
            return k is not None and k in gt_keys
        return pk[i] is not None and pk[i] == gk[j]

    ious = [[iou(p.bins, g.bins) if allowed(i, j) else 0.0 for j, g in enumerate(gt)]
            for i, p in enumerate(preds)]
    match: list[Optional[int]] = [None] * len(preds)
    match_iou = [0.0] * len(preds)
    for i, j in max_score_assignment(ious):
        if ious[i][j] > 0:
            match[i], match_iou[i] = j, ious[i][j]

    n_pred, n_gt = len(preds), len(gt)
    f1s = [f1_from_counts(sum(1 for v in match_iou if v >= t - 1e-12), n_pred, n_gt) for t in F1_THRS]
    tp50 = sum(1 for v in match_iou if v >= 0.5 - 1e-12)
    f1 = {"f1_50": f1s[0], "f1_miou": sum(f1s) / len(f1s),
          "precision_50": tp50 / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0),
          "recall_50": tp50 / n_gt if n_gt else 1.0}

    gt_bins = [g.bins for g in gt]
    box_r: list[float] = []
    kinds: list[str] = []
    for i, p in enumerate(preds):
        if match[i] is not None and match_iou[i] >= cfg.match_thr - 1e-12:
            r = soft_credit(match_iou[i]) if cfg.box_credit == "soft_f1" else match_iou[i]
            if cfg.text_weight and task == "ocr":
                r += cfg.text_weight * edit_similarity(p.label or "", gt[match[i]].label)
            box_r.append(r)
            kinds.append("tp")
            continue
        match[i] = None
        dup = any(pk[k] == pk[i] and iou(preds[k].bins, p.bins) >= cfg.dup_iou for k in range(i))
        if dup:
            box_r.append(-cfg.dup_penalty)
            kinds.append("dup")
            continue
        same = [gt_bins[j] for j in range(n_gt) if mode in ("agnostic", "gt_keys") or gk[j] == pk[i]]
        if is_franken(p.bins, same, cfg.franken_iou):
            box_r.append(-cfg.franken_penalty)
            kinds.append("franken")
        else:
            box_r.append(-cfg.fp_penalty)
            kinds.append("fp")

    seq = f1["f1_miou"] if cfg.seq_metric == "f1_miou" else f1["f1_50"]
    if parsed.n_units:
        seq -= cfg.malformed_penalty * parsed.n_malformed / parsed.n_units
    if not parsed.has_im_end:
        seq -= cfg.no_end_penalty
    if n_blocks:
        seq -= cfg.fallback_cost * n_trigger_blocks / n_blocks
    return RewardOut(seq=seq, box=box_r, kinds=kinds, match=match, match_iou=match_iou, f1=f1,
                     n_pred=n_pred, n_gt=n_gt)


def gt_boxes_in_bins(sample, to_bins: Optional[Callable] = None) -> list[GTBox]:
    """Non-ignored GT boxes of a DatasetSample in bins (la.train.targets.to_bins rounding)."""
    if to_bins is None:
        from la.train.targets import to_bins as _tb
        to_bins = _tb
    out = []
    for g in sample.gt:
        if g.ignore or g.kind != "box" or g.xyxy is None:
            continue
        out.append(GTBox(bins=tuple(float(v) for v in to_bins(g.xyxy, sample.width, sample.height)),  # type: ignore[arg-type]
                         label=g.label))
    return out


def summarize_kinds(kinds: Sequence[str]) -> dict[str, int]:
    out = {"tp": 0, "dup": 0, "franken": 0, "fp": 0}
    for k in kinds:
        out[k] = out.get(k, 0) + 1
    return out
