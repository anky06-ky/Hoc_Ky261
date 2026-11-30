"""C3b: draft-conditioned refinement of MTP box blocks (notes/design/c3b_refine.md). No torch.

Fast mode drafts a box block in one forward from the window [t_{n-1}, M, M, M, M, M]
(modeling_locateanything.py:373-396): the five <text_mask> inputs carry no content, so the
four coordinates are predicted independently and can come from different objects
(results/c3_ntp_vs_mtp.md). The refinement pass feeds the DRAFT instead, at the same
positions and with the same block-bidirectional attention:

    refine window  [t_{n-1}, <box>, x1', y1', x2', y2']     positions n-1 .. n+4
    targets        [<box>,   x1,    y1,   x2,   y2, </box>]

Slot i holds the token of position n-1+i (the same input convention as the NTP stream), so
every coordinate row sees all four draft coordinates and re-attends to the image through
the backbone. A LoRA adapter that is switched ON only for this pass learns the refinement;
x0 and the drafting pass run with the adapter OFF, so the base model (slow/hybrid AR, the
KV cache, the draft) is exactly stock (`la.train.gated_lora`).

This module holds the config, the corruption recipe that turns a GT box block into a
training draft, and the pure-Python layout. The torch step is `la.train.refine_step`.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional, Sequence

from la import tokens as T

IGNORE = -100
MODES = ("clean", "self", "jump", "jitter")
SUPERVISE = ("all", "coords")


@dataclass
class RefineCfg:
    """`train.refine` of a training config. Default: off (P4/C2 training unchanged)."""
    enabled: bool = False
    max_blocks: int = 32                    # refine blocks per sample (random subset of box units)
    # Share of refine blocks per input source. clean: GT (learn to keep a right draft); self:
    # the stock MTP draft of this block (on-policy errors); jump: 1..jump_max_slots slots copied
    # from a neighbouring box (Frankenbox); jitter: small offsets.
    modes: dict[str, float] = field(default_factory=lambda: {"clean": 0.2, "self": 0.4,
                                                              "jump": 0.25, "jitter": 0.15})
    self_temperature: float = 0.0           # 0: argmax draft; > 0: sample the stock MTP rows
    jump_max_slots: int = 2
    jump_neighbours: int = 8                # pick the source box among the k nearest centres
    jitter_max: int = 8                     # |offset| <= jitter_max bins
    supervise: str = "all"                  # all six rows, or only the four coordinate rows
    min_boxes: int = 1                      # samples with fewer box units contribute no loss
    # Joint "C2+C3b" (one adapter): the LoRA is active in every pass (switch locked on), the
    # step loss is the usual NTP + MTP (+ distill KL) loss of the training-mask forward plus
    # loss_weight * the refine loss; the adapter is then mergeable like C2's. Default (separate)
    # = adapter only in the refine pass, base model stock.
    joint: bool = False
    loss_weight: float = 1.0

    def probs(self) -> list[tuple[str, float]]:
        tot = sum(self.modes.values())
        return [(k, self.modes[k] / tot) for k in MODES if self.modes.get(k, 0) > 0]


def validate_refine(c: RefineCfg) -> None:
    if not c.enabled:
        return
    bad = [k for k in c.modes if k not in MODES]
    if bad:
        raise ValueError(f"train.refine.modes: unknown {bad} (allowed {list(MODES)})")
    if any(v < 0 or not math.isfinite(v) for v in c.modes.values()) or sum(c.modes.values()) <= 0:
        raise ValueError("train.refine.modes: non-negative weights with a positive sum")
    if c.max_blocks < 1:
        raise ValueError("train.refine.max_blocks must be >= 1")
    if not 1 <= c.jump_max_slots <= 4 or c.jump_neighbours < 1 or c.jitter_max < 1:
        raise ValueError("train.refine: jump_max_slots in 1..4, jump_neighbours >= 1, jitter_max >= 1")
    if c.supervise not in SUPERVISE:
        raise ValueError(f"train.refine.supervise: {c.supervise!r} not in {list(SUPERVISE)}")
    if not c.loss_weight > 0 or not math.isfinite(c.loss_weight):
        raise ValueError("train.refine.loss_weight must be > 0")
    if c.self_temperature < 0:
        raise ValueError("train.refine.self_temperature must be >= 0")


# --- corruption ----------------------------------------------------------------------------

Box = tuple[int, int, int, int]


def _clamp(v: int) -> int:
    return min(1000, max(0, v))


def jitter(box: Box, rng: random.Random, max_off: int) -> Box:
    """Offset each slot with prob 0.5 by +-U{1..max_off} (at least one slot changes)."""
    out = list(box)
    slots = [j for j in range(4) if rng.random() < 0.5] or [rng.randrange(4)]
    for j in slots:
        for _ in range(8):                  # a clamp at 0/1000 may undo the offset: retry
            v = _clamp(box[j] + rng.choice((-1, 1)) * rng.randint(1, max_off))
            if v != box[j]:
                out[j] = v
                break
    return tuple(out)                       # type: ignore[return-value]


def _centre(b: Box) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def jump(box: Box, others: Sequence[Box], rng: random.Random, max_slots: int,
         k_nn: int) -> Optional[Box]:
    """Copy 1..max_slots slots of `box` from one of its k nearest other boxes (Frankenbox).

    The MTP errors are jumps to another object's coordinate, mostly in an aligned layout
    (results/c3_ntp_vs_mtp.md), so the source is a near neighbour and each copied slot keeps
    its role (x1 from x1, ...). None when no other box differs in a chosen slot.
    """
    cand = [o for o in others if tuple(o) != tuple(box)]
    if not cand:
        return None
    cx, cy = _centre(box)
    cand.sort(key=lambda o: (_centre(o)[0] - cx) ** 2 + (_centre(o)[1] - cy) ** 2)
    src = rng.choice(cand[:k_nn])
    diff = [j for j in range(4) if src[j] != box[j]]
    n = min(rng.randint(1, max_slots), len(diff))
    out = list(box)
    for j in rng.sample(diff, n):
        out[j] = src[j]
    return tuple(out)                       # type: ignore[return-value]


def draw_mode(cfg: RefineCfg, rng: random.Random) -> str:
    r, acc = rng.random(), 0.0
    probs = cfg.probs()
    for k, p in probs:
        acc += p
        if r < acc:
            return k
    return probs[-1][0]


# --- layout --------------------------------------------------------------------------------

@dataclass
class RefineBlock:
    anchor: int                  # x0 index of the token before <box> (block positions anchor..+5)
    gt: Box                      # target coordinates (bins)
    mode: str                    # clean | self | jump | jitter (self is filled by the torch step)
    draft: Optional[Box]         # input coordinates; None for `self` until the stock draft is known

    def targets(self, supervise: str = "all") -> list[int]:
        coords = [T.bin_to_coord(b) for b in self.gt]
        if supervise == "coords":
            return [IGNORE] + coords + [IGNORE]
        return [T.BOX_START] + coords + [T.BOX_END]

    def input_ids(self, x0: Sequence[int]) -> list[int]:
        if self.draft is None:
            raise ValueError("refine block without a draft (self mode not resolved)")
        return [int(x0[self.anchor]), T.BOX_START] + [T.bin_to_coord(b) for b in self.draft]

    def mtp_input_ids(self, x0: Sequence[int]) -> list[int]:
        """The stock drafting window of this block (training.md §2.1)."""
        return [int(x0[self.anchor])] + [T.TEXT_MASK] * (T.BLOCK_SIZE - 1)

    def positions(self) -> list[int]:
        return list(range(self.anchor, self.anchor + T.BLOCK_SIZE))


def box_units(x0: Sequence[int], answer_start: int) -> list[tuple[int, Box]]:
    """(x0 index of <box>, bins) of every well-formed 4-coordinate box in x0[answer_start:]."""
    out = []
    i, n = answer_start, len(x0)
    while i + 5 < n:
        if (x0[i] == T.BOX_START and x0[i + 5] == T.BOX_END
                and all(T.is_coord(int(t)) for t in x0[i + 1:i + 5])):
            out.append((i, tuple(T.coord_to_bin(int(t)) for t in x0[i + 1:i + 5])))
            i += 6
        else:
            i += 1
    return out                                  # type: ignore[return-value]


def plan_refine(x0: Sequence[int], answer_start: int, cfg: RefineCfg,
                rng: random.Random) -> list[RefineBlock]:
    """Refine blocks for one training sequence (x0 = prompt + answer), in anchor order.

    Every box unit of the answer is a candidate (not only the MTP blocks the sample keeps);
    up to `cfg.max_blocks` are drawn. `jump` falls back to `jitter` when the answer has a
    single box. `self` blocks get their draft from the stock MTP pass in the torch step.
    """
    units = box_units(x0, answer_start)
    if len(units) < cfg.min_boxes or not units:
        return []
    if answer_start < 1:
        raise ValueError("answer_start must be >= 1 (the anchor precedes <box>)")
    pick = units if len(units) <= cfg.max_blocks else sorted(rng.sample(units, cfg.max_blocks))
    all_boxes = [b for _, b in units]
    out = []
    for start, gt in pick:
        mode = draw_mode(cfg, rng)
        draft: Optional[Box] = None
        if mode == "clean":
            draft = gt
        elif mode == "jump":
            draft = jump(gt, all_boxes, rng, cfg.jump_max_slots, cfg.jump_neighbours)
            if draft is None:
                mode, draft = "jitter", jitter(gt, rng, cfg.jitter_max)
        elif mode == "jitter":
            draft = jitter(gt, rng, cfg.jitter_max)
        out.append(RefineBlock(anchor=start - 1, gt=gt, mode=mode, draft=draft))
    return out


def stage2_layout(blocks: Sequence[RefineBlock], x0: Sequence[int], mtp: bool = False,
                  supervise: str = "all") -> tuple[list[int], list[int], list[int], list[int]]:
    """(input_ids, position_ids, targets, anchors) of the refine (or drafting) blocks, concatenated."""
    ids: list[int] = []
    pos: list[int] = []
    tgt: list[int] = []
    for b in blocks:
        ids += b.mtp_input_ids(x0) if mtp else b.input_ids(x0)
        pos += b.positions()
        tgt += b.targets(supervise)
    return ids, pos, tgt, [b.anchor for b in blocks]


def coords_from_rows(rows: Sequence[int]) -> Optional[Box]:
    """Bins of rows 1..4 of a block prediction (None if any is not a coordinate token)."""
    if len(rows) < 5 or not all(T.is_coord(int(t)) for t in rows[1:5]):
        return None
    return tuple(T.coord_to_bin(int(t)) for t in rows[1:5])   # type: ignore[return-value]


__all__ = ["RefineCfg", "RefineBlock", "MODES", "validate_refine", "jitter", "jump", "draw_mode",
           "box_units", "plan_refine", "stage2_layout", "coords_from_rows", "IGNORE"]
