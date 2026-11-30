"""Teacher-forced box-block records for training and scoring the C3 head (pure Python).

One training sample (la.train.targets.build_sequence with every block kept) gives one
record per box block: the sequence rows whose hidden states predict x1, y1, x2, y2, the
target bins, the unrounded target in bin units, the box's index in the emission order and
its group (the <ref> unit before it). The caller runs the frozen backbone once over the
whole sequence and gathers hidden[row:row + 4] for each record.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from la import tokens as T
from la.schemas import DatasetSample
from la.train.targets import TrainSequence, to_bins

# Version of the scripts/c3_extract.py shard layout and meta.json; c3_train refuses others.
SHARD_FORMAT = "la.c3_shards/2"


@dataclass(frozen=True)
class BoxBlock:
    row: int                                   # sequence index of the x1 row (block start + 1)
    bins: tuple[int, int, int, int]
    k: int                                     # position in the sample's box emission order
    group: int = -1                            # index of the <ref> unit before the box (-1: none)
    # x0 (NTP, causal) row whose logits predict x1: the row of the <box> token itself, since
    # targets[i] = x0[i + 1]. Rows ntp_row..ntp_row+3 predict x1, y1, x2, y2 teacher-forced on
    # the GT prefix (including the earlier GT coordinates of this box). -1: no anchors.
    ntp_row: int = -1


def box_blocks(seq: TrainSequence) -> list[BoxBlock]:
    """Box blocks of `seq` in emission order. Every box unit must have its block (max_blocks=-1).

    group counts <ref> units: the category for detection/layout, the line's transcription
    for OCR. A ref block opens a new unit when it starts with <ref> or follows a non-ref
    block; other ref blocks are continuation chunks of a long unit (block_candidates).
    """
    if seq.block_kinds is None:
        raise ValueError("sequence has no block kinds")
    out: list[BoxBlock] = []
    group, prev = -1, None
    anchors = seq.block_anchors or [None] * len(seq.block_starts)
    for start, kind, anchor in zip(seq.block_starts, seq.block_kinds, anchors):
        if kind == "ref" and (seq.targets[start] == T.REF_START or prev != "ref"):
            group += 1
        prev = kind
        if kind != "box":
            continue
        tg = seq.targets[start:start + T.BLOCK_SIZE]
        if len(tg) != T.BLOCK_SIZE or tg[0] != T.BOX_START or tg[5] != T.BOX_END \
                or not all(T.is_coord(t) for t in tg[1:5]):
            raise ValueError(f"block at {start} is not <box> 4 coords </box>: {tg}")
        bins = tuple(T.coord_to_bin(t) for t in tg[1:5])
        # The block's anchor is the x0 token before <box>; <box> sits at anchor + 1 and its
        # NTP row predicts x1 (not the row of the x1 token, which predicts y1).
        ntp_row = -1 if anchor is None else anchor + 1
        if ntp_row >= 0 and seq.targets[ntp_row:ntp_row + 4] != list(tg[1:5]):
            raise ValueError(f"NTP rows {ntp_row}..+3 do not predict the block's coordinates")
        out.append(BoxBlock(row=start + 1, bins=bins, k=len(out), group=group,  # type: ignore[arg-type]
                            ntp_row=ntp_row))
    return out


def answer_box_bins(answer_ids: Sequence[int]) -> list[tuple[int, int, int, int]]:
    """All 4-coordinate boxes of an answer, in order."""
    ids, out = list(answer_ids), []
    for i, t in enumerate(ids):
        if t == T.BOX_START and i + 5 < len(ids) and ids[i + 5] == T.BOX_END \
                and all(T.is_coord(x) for x in ids[i + 1:i + 5]):
            out.append(tuple(T.coord_to_bin(x) for x in ids[i + 1:i + 5]))
    return out  # type: ignore[return-value]


def to_cont_bins(xyxy: Sequence[float], width: int, height: int) -> tuple[float, float, float, float]:
    """Pixels -> unrounded bin units 1000*x/W, clamped to [0, 1000]."""
    dims = (width, height, width, height)
    return tuple(min(1000.0, max(0.0, 1000.0 * float(v) / d)) for v, d in zip(xyxy, dims))  # type: ignore[return-value]


def continuous_boxes(sample: DatasetSample, bins_list: Sequence[Sequence[int]]
                     ) -> list[tuple[float, float, float, float]]:
    """Unrounded target of each emitted box, matched to the GT instance with the same bins.

    Several instances with identical bins are consumed in GT order; a box with no match
    (should not happen for targets built from `sample`) falls back to its bins.
    """
    W, H = sample.width, sample.height
    table: dict[tuple[int, ...], list[tuple[float, float, float, float]]] = {}
    for g in sample.gt:
        if g.ignore or g.kind != "box" or g.xyxy is None:
            continue
        table.setdefault(to_bins(g.xyxy, W, H), []).append(to_cont_bins(g.xyxy, W, H))
    out = []
    for b in bins_list:
        q = table.get(tuple(b))
        out.append(q.pop(0) if q else tuple(float(v) for v in b))  # type: ignore[arg-type]
    return out  # type: ignore[return-value]


@dataclass
class SampleBoxes:
    dataset: str
    sample_id: str
    blocks: list[BoxBlock]
    cont: list[tuple[float, float, float, float]]   # per block, same order

    @property
    def groups(self) -> list[int]:
        """Per block, same order: la.heads.metrics.remaining_boxes needs it to score."""
        return [b.group for b in self.blocks]


def sample_boxes(sample: DatasetSample, seq: TrainSequence,
                 answer_ids: Optional[Sequence[int]] = None) -> SampleBoxes:
    blocks = box_blocks(seq)
    if answer_ids is not None and [b.bins for b in blocks] != answer_box_bins(answer_ids):
        raise ValueError("box blocks do not cover every box of the answer (max_blocks must be -1)")
    return SampleBoxes(sample.dataset, sample.sample_id, blocks,
                       continuous_boxes(sample, [b.bins for b in blocks]))
