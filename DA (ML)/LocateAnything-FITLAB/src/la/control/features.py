"""Per-block features for the C7 controller.

Everything here is computed from the MTP forward that produced the draft (no extra forward):

- `DraftStats` (torch, `draft_stats`): block types of the fast-mode draft and of the stock
  hybrid decode of the same probabilities, per-slot raw confidence (top-1 prob, top1-top2
  margin, entropy, coordinate-bin spread of the raw top-5) from softmax of the raw window
  logits, and the exact inputs of the stock hybrid `is_abnormal` rule (first valid coordinate
  prob, number of coordinate candidates and their id spread in the processed top-k) for the
  4 coordinate slots.
- `ContextTracker` (pure Python): what was already emitted (boxes, x / y values, recent
  tokens) for the layout and loop features.
- `BlockFeatures`: both, plus `vector()` in the fixed order `FEATURE_NAMES`.

The stock hybrid trigger is `hybrid_type == "error_box"`. `ThresholdPolicy` recomputes it from
`struct_type`, `box_coord_path` and the per-slot rule inputs, so a grid search over the rule's
thresholds needs no forward.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from la import tokens as T

BLOCK_TYPES: tuple[str, ...] = ("coord_box", "point_box", "empty_box", "error_box", "ref_object", "im_end")
NEAR_CLIP = 50.0            # bins
SPREAD_CLIP = 1000.0
RECENT = 256                # tokens kept for the loop detector
NGRAM = 4
TAIL_CHECK = 16

# Stock hybrid rule (generate_utils.decode_bbox_avg): abnormal if p < 0.9, >1 coordinate
# candidates in the top-k and their id spread > 60.
STOCK_PROB_THR = 0.9
STOCK_SPREAD_THR = 60


@dataclass
class DraftStats:
    fast_type: str
    fast_tokens: list[int]
    hybrid_type: str            # stock hybrid handle_pattern on the hybrid decode (stock trigger)
    hybrid_tokens: list[int]
    struct_type: str            # hybrid handle_pattern on the fast tokens (structure only)
    box_coord_path: bool        # decode_bbox_avg produced a 4-coordinate box
    prob_dtype: str             # dtype of the processed probs (threshold comparisons use it)
    fvp: list[float]            # slots 1..4: processed prob of the first coord candidate in top-k
    vcnt: list[int]             # slots 1..4: number of coord candidates in the processed top-k
    vspread: list[int]          # slots 1..4: max - min coord id among those candidates
    top1: list[float]           # slots 0..5, raw softmax
    margin: list[float]
    entropy: list[float]
    bspread: list[int]          # slots 0..5: coord-bin spread in the raw top-5 (0 if < 2 coords)

    @property
    def stock_trigger(self) -> bool:
        return self.hybrid_type == "error_box"

    def abnormal(self, prob_thr: float = STOCK_PROB_THR, spread_thr: float = STOCK_SPREAD_THR
                 ) -> list[bool]:
        """Per coordinate slot, the stock `is_abnormal` rule with the given thresholds.

        The probability comparison is done in the dtype of the processed probs, as torch does
        for `tensor < python_float`, so stock thresholds reproduce the stock decision exactly.
        """
        if not self.box_coord_path:
            return [False] * 4
        dt = np.dtype(self.prob_dtype) if self.prob_dtype in ("float16", "float32", "float64") \
            else np.dtype("float32")
        thr = dt.type(prob_thr)
        return [bool(dt.type(p) < thr) and c > 1 and s > spread_thr
                for p, c, s in zip(self.fvp, self.vcnt, self.vspread)]


def _dtype_name(t: Any) -> str:
    return str(t.dtype).replace("torch.", "")


def draft_stats(window_logits: Any, probs: Any, fast_new: Any, hybrid_new: Any,
                box_coord_path: bool, handle_pattern: Any, token_ids: dict, keep_k: int
                ) -> DraftStats:
    """window_logits: [1, 6, V] raw window logits; probs: [1, 6, V] processed probs as
    returned by `sample_tokens`; fast_new / hybrid_new: the 6 decoded tokens before
    handle_pattern."""
    import torch

    fast_pat = handle_pattern(fast_new, token_ids, "fast")
    hyb_pat = handle_pattern(hybrid_new, token_ids, "hybrid")
    struct_pat = handle_pattern(fast_new, token_ids, "hybrid")
    p = probs[0]
    fvp, vcnt, vspread = [0.0] * 4, [0] * 4, [0] * 4
    if box_coord_path:
        pp, pid = torch.topk(p[1:5], k=keep_k, dim=-1)
        m = (pid >= T.COORD_START) & (pid <= T.COORD_END)
        first = m.long().argmax(dim=-1, keepdim=True)
        fp = pp.gather(-1, first).squeeze(-1)
        cnt = m.sum(dim=-1)
        big = torch.tensor(10**9, device=pid.device)
        vmax = torch.where(m, pid, -big).max(dim=-1)[0]
        vmin = torch.where(m, pid, big).min(dim=-1)[0]
        has = m.any(dim=-1)
        fvp = [float(v) if h else 0.0 for v, h in zip(fp.tolist(), has.tolist())]
        vcnt = [int(v) for v in cnt.tolist()]
        vspread = [int(a - b) if c > 0 else 0 for a, b, c in zip(vmax.tolist(), vmin.tolist(), vcnt)]
    raw = torch.softmax(window_logits[0].float(), dim=-1)          # [6, V]
    tv, ti = torch.topk(raw, k=5, dim=-1)
    ent = -(raw * torch.log(raw.clamp_min(1e-30))).sum(dim=-1)
    top1 = tv[:, 0].tolist()
    margin = (tv[:, 0] - tv[:, 1]).tolist()
    bspread = []
    for ids in ti.tolist():
        bins = [t - T.COORD_START for t in ids if T.is_coord(t)]
        bspread.append(max(bins) - min(bins) if len(bins) >= 2 else 0)
    return DraftStats(
        fast_type=str(fast_pat["type"]), fast_tokens=[int(t) for t in fast_pat["tokens"]],
        hybrid_type=str(hyb_pat["type"]), hybrid_tokens=[int(t) for t in hyb_pat["tokens"]],
        struct_type=str(struct_pat["type"]), box_coord_path=bool(box_coord_path),
        prob_dtype=_dtype_name(p), fvp=fvp, vcnt=vcnt, vspread=vspread,
        top1=[float(v) for v in top1], margin=[float(v) for v in margin],
        entropy=[float(v) for v in ent.tolist()], bspread=bspread)


# --- emitted context ----------------------------------------------------------------------

def box_of(tokens: Sequence[int]) -> Optional[tuple[int, ...]]:
    """Bins of a complete `<box>c c c c</box>` (4) or `<box>c c</box>` (2) token run."""
    n = len(tokens)
    if n == 6 and tokens[0] == T.BOX_START and tokens[5] == T.BOX_END \
            and all(T.is_coord(t) for t in tokens[1:5]):
        return tuple(T.coord_to_bin(t) for t in tokens[1:5])
    if n == 4 and tokens[0] == T.BOX_START and tokens[3] == T.BOX_END \
            and all(T.is_coord(t) for t in tokens[1:3]):
        return tuple(T.coord_to_bin(t) for t in tokens[1:3])
    return None


def boxes_in(tokens: Sequence[int]) -> list[tuple[int, ...]]:
    """Every complete box / point in a token stream, in order."""
    out = []
    i, n = 0, len(tokens)
    while i < n:
        if tokens[i] == T.BOX_START:
            j = i + 1
            while j < n and j <= i + 5 and tokens[j] != T.BOX_END and tokens[j] != T.BOX_START:
                j += 1
            if j < n and tokens[j] == T.BOX_END:
                b = box_of(tokens[i:j + 1])
                if b is not None:
                    out.append(b)
                i = j + 1
                continue
        i += 1
    return out


def iou_bins(a: Sequence[float], b: np.ndarray) -> np.ndarray:
    """IoU of box a against rows of b ([N, 4]), continuous, no +1."""
    if len(b) == 0:
        return np.zeros(0)
    ix = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = aa + ab - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


@dataclass
class ContextTracker:
    """Incremental view of the emitted answer (new tokens only)."""
    ids: list[int] = field(default_factory=list)
    scan_pos: int = 0
    xs: list[int] = field(default_factory=list)
    ys: list[int] = field(default_factory=list)
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    n_points: int = 0
    n_blocks: int = 0
    recent: deque = field(default_factory=lambda: deque(maxlen=RECENT))

    def sync(self, n_total: int, fetch: Any) -> None:
        """Bring the tracker to an answer of `n_total` tokens; `fetch(start)` returns the
        answer tokens from `start` on. Only the last TAIL_CHECK overlapping tokens are
        compared (the loops only ever rewrite the tail: a verify truncation drops at most one
        block); on a mismatch the tracker is rebuilt from the full answer."""
        L0 = len(self.ids)
        m = min(L0, n_total)
        lo = max(0, m - TAIL_CHECK)
        tail = [int(t) for t in fetch(lo)] if n_total > lo else []
        k = m
        for i in range(lo, m):
            if self.ids[i] != tail[i - lo]:
                k = i
                break
        if k < L0:                                   # rewound: rebuild from scratch
            blocks = self.n_blocks
            full = [int(t) for t in fetch(0)]
            self.__init__()                          # type: ignore[misc]
            self.n_blocks = blocks
            self.extend(full)
            return
        self.extend(tail[L0 - lo:])

    def extend(self, ids: Sequence[int]) -> None:
        for t in ids:
            self.ids.append(int(t))
            self.recent.append(int(t))
        self._scan()

    def _scan(self) -> None:
        ids, i, n = self.ids, self.scan_pos, len(self.ids)
        while i < n:
            if ids[i] != T.BOX_START:
                i += 1
                continue
            j = i + 1
            while j < n and j <= i + 5 and ids[j] != T.BOX_END and ids[j] != T.BOX_START:
                j += 1
            if j >= n:
                if n - i < 7:
                    break                            # incomplete box at the tail: wait
                i += 1
                continue
            if ids[j] == T.BOX_END:
                b = box_of(ids[i:j + 1])
                if b is not None and len(b) == 4:
                    self.boxes.append(b)             # type: ignore[arg-type]
                    for v in (b[0], b[2]):
                        bisect.insort(self.xs, v)
                    for v in (b[1], b[3]):
                        bisect.insort(self.ys, v)
                elif b is not None:
                    self.n_points += 1
                    bisect.insort(self.xs, b[0])
                    bisect.insort(self.ys, b[1])
                i = j + 1
            else:
                i = j
        self.scan_pos = i


def _nearest(sorted_vals: list[int], v: int) -> float:
    if not sorted_vals:
        return NEAR_CLIP
    i = bisect.bisect_left(sorted_vals, v)
    best = math.inf
    if i < len(sorted_vals):
        best = sorted_vals[i] - v
    if i > 0:
        best = min(best, v - sorted_vals[i - 1])
    return float(min(best, NEAR_CLIP))


def loop_features(recent: Sequence[int], draft: Sequence[int]) -> tuple[int, float]:
    """(count of earlier occurrences of the last NGRAM-gram of recent+draft within the recent
    window, fraction of the draft's text tokens already seen in the last 64 tokens)."""
    seq = list(recent) + list(draft)
    rep = 0
    if len(seq) > NGRAM:
        tail = seq[-NGRAM:]
        for i in range(len(seq) - NGRAM):
            if seq[i:i + NGRAM] == tail:
                rep += 1
    last = set(list(recent)[-64:])
    text = [t for t in draft if not T.is_coord(t) and t not in T.STRUCT_TOKENS and t != T.TEXT_MASK]
    frac = (sum(1 for t in text if t in last) / len(text)) if text else 0.0
    return rep, float(frac)


@dataclass
class BlockFeatures:
    draft: DraftStats
    block_idx: int
    n_generated: int
    max_new: int
    n_boxes: int
    near: list[float]           # x1, y1, x2, y2 distance (bins, clipped) to emitted x / y values
    max_iou_prev: float
    rep_ngram: int
    rep_tok_frac: float

    # convenience pass-throughs used by policies
    @property
    def stock_trigger(self) -> bool:
        return self.draft.stock_trigger

    @property
    def min_top1(self) -> float:
        n = max(1, min(6, len(self.draft.fast_tokens)))
        return float(min(self.draft.top1[:n]))

    def vector(self) -> np.ndarray:
        d = self.draft
        n = max(1, min(6, len(d.fast_tokens)))
        ab = d.abnormal()
        v: list[float] = [1.0 if d.hybrid_type == t else 0.0 for t in BLOCK_TYPES]
        v += [1.0 if d.fast_type == "coord_box" else 0.0,
              1.0 if (d.struct_type == "error_box") else 0.0,
              1.0 if d.stock_trigger else 0.0,
              1.0 if any(ab) else 0.0,
              sum(ab) / 4.0,
              len(d.fast_tokens) / 6.0,
              1.0 if d.box_coord_path else 0.0]
        for s in range(6):
            v += [d.top1[s], d.margin[s], min(d.entropy[s], 10.0) / 10.0,
                  min(d.bspread[s], SPREAD_CLIP) / 100.0]
        for s in range(4):
            v += [d.fvp[s], d.vcnt[s] / 5.0, min(d.vspread[s], SPREAD_CLIP) / 100.0]
        v += [min(d.top1[:n]), float(np.mean(d.top1[:n])), min(d.margin[:n]),
              max(d.entropy[:n]) / 10.0]
        v += [math.log1p(self.block_idx) / 8.0, self.n_generated / max(1, self.max_new),
              math.log1p(self.n_boxes) / 8.0, 1.0 if self.n_boxes > 0 else 0.0]
        v += [x / NEAR_CLIP for x in self.near]
        v += [self.max_iou_prev, 1.0 if self.max_iou_prev > 0.9 else 0.0,
              min(self.rep_ngram, 10) / 10.0, self.rep_tok_frac]
        return np.asarray(v, dtype=np.float32)

    def to_json(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "BlockFeatures":
        d = dict(d)
        d["draft"] = DraftStats(**d["draft"])
        return cls(**d)


def _names() -> tuple[str, ...]:
    n = [f"type_{t}" for t in BLOCK_TYPES]
    n += ["fast_is_coord_box", "struct_error", "stock_trigger", "any_abnormal", "n_abnormal",
          "draft_len", "box_coord_path"]
    for s in range(6):
        n += [f"top1_{s}", f"margin_{s}", f"entropy_{s}", f"bin_spread_{s}"]
    for s in range(1, 5):
        n += [f"fvp_{s}", f"vcnt_{s}", f"vspread_{s}"]
    n += ["min_top1", "mean_top1", "min_margin", "max_entropy"]
    n += ["block_idx", "frac_generated", "n_boxes", "has_prev_box"]
    n += ["near_x1", "near_y1", "near_x2", "near_y2"]
    n += ["max_iou_prev", "dup_prev", "rep_ngram", "rep_tok_frac"]
    return tuple(n)


FEATURE_NAMES: tuple[str, ...] = _names()


def block_features(draft: DraftStats, ctx: ContextTracker, max_new: int) -> BlockFeatures:
    toks = draft.fast_tokens
    b = box_of(toks)
    near = [NEAR_CLIP] * 4
    max_iou = 0.0
    if b is not None and len(b) == 4:
        near = [_nearest(ctx.xs, b[0]), _nearest(ctx.ys, b[1]),
                _nearest(ctx.xs, b[2]), _nearest(ctx.ys, b[3])]
        if ctx.boxes:
            arr = np.asarray(ctx.boxes[-512:], dtype=np.float64)
            max_iou = float(iou_bins(b, arr).max())
    elif b is not None:
        near = [_nearest(ctx.xs, b[0]), _nearest(ctx.ys, b[1])] * 2
    rep, frac = loop_features(ctx.recent, toks)
    return BlockFeatures(draft=draft, block_idx=ctx.n_blocks, n_generated=len(ctx.ids),
                         max_new=int(max_new), n_boxes=len(ctx.boxes) + ctx.n_points,
                         near=near, max_iou_prev=max_iou, rep_ngram=rep, rep_tok_frac=frac)


__all__ = ["DraftStats", "draft_stats", "ContextTracker", "BlockFeatures", "block_features",
           "FEATURE_NAMES", "BLOCK_TYPES", "box_of", "boxes_in", "iou_bins", "loop_features",
           "STOCK_PROB_THR", "STOCK_SPREAD_THR"]
