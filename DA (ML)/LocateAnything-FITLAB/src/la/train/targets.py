"""Answer text, unit splitting and the NTP + MTP training layout (training.md §2.1, §4).

No torch. A training sequence is

    x0 = prompt_ids + answer_ids                      positions 0 .. x0_len-1
    block_k = [x0[a_k], <text_mask> x 5]              positions a_k .. a_k+5

which mirrors the inference window of `generate()` (modeling_locateanything.py:373-396):
the last emitted token is copied at its own position and followed by five masks, and the
window's six logits are read as the next six tokens. Targets are UNshifted:
`targets[i]` is the token that the logit at sequence index i must predict.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

from la import tokens as T
from la.schemas import DatasetSample, GTInstance
from la.train.order import order_items

IGNORE = -100
UnitKind = Literal["ref", "box", "point", "none", "end"]
EndStyle = Literal["im_end", "null"]

# The model's empty-box token is id 4064, which decodes to "None" (see la/tokens.py).
NONE_TEXT = "None"


def _round_half_up(v: float) -> int:
    return int(math.floor(v + 0.5))


def to_bins(xyxy: Sequence[float], width: int, height: int) -> tuple[int, ...]:
    """Pixels -> bins: round(1000*x/W), clamped to [0, 1000]. Accepts 4 (box) or 2 (point) values."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    dims = (width, height) * (len(xyxy) // 2)
    if len(xyxy) not in (2, 4):
        raise ValueError(f"expected 2 or 4 coordinates, got {len(xyxy)}")
    return tuple(min(1000, max(0, _round_half_up(1000.0 * float(v) / d))) for v, d in zip(xyxy, dims))


def _coord_text(bins: Sequence[int]) -> str:
    return "".join(f"<{b}>" for b in bins)


def _item_text(g: GTInstance, width: int, height: int) -> str:
    if g.kind == "point":
        assert g.xy is not None
        return f"<box>{_coord_text(to_bins(g.xy, width, height))}</box>"
    assert g.xyxy is not None
    return f"<box>{_coord_text(to_bins(g.xyxy, width, height))}</box>"


def sanitize_text(text: str) -> str:
    """Label text as it appears in the target: stripped, otherwise unchanged.

    Tag-like substrings (a literal "<5>" or "<ref>") are kept; `encode_answer` tokenizes
    label segments with `split_special_tokens=True`, so they never become special tokens.
    """
    return text.strip()


# An answer is a list of (text, is_label) segments: structural text (<ref>, coordinates,
# <box>, <|im_end|>) is tokenized normally, label text (category or OCR transcription) as
# plain text even when it contains a special token's spelling.
Segment = tuple[str, bool]


def build_answer_segments(sample: DatasetSample, policy: str, rng: random.Random, *,
                          tau: float = 0.5, min_overlap: float = 0.5,
                          point_tol_bins: float = 10.0) -> list[Segment]:
    """Target answer for one sample, as segments (see `build_answer_text`)."""
    gt = [g for g in sample.gt if not g.ignore]
    W, H = sample.width, sample.height
    kw = dict(tau=tau, min_overlap=min_overlap, point_tol_bins=point_tol_bins)
    parts: list[Segment] = []

    def ref(label: str) -> None:
        parts.extend([("<ref>", False), (sanitize_text(label), True), ("</ref>", False)])

    if sample.task == "ocr":
        for i in order_items(gt, policy, rng, W, H, group_by_label=False, **kw):  # type: ignore[arg-type]
            ref(gt[i].label)
            parts.append((_item_text(gt[i], W, H), False))
    else:
        idx = order_items(gt, policy, rng, W, H, categories=sample.categories, **kw)  # type: ignore[arg-type]
        by_cat: dict[str, list[int]] = {}
        for i in idx:
            by_cat.setdefault(gt[i].label, []).append(i)
        for cat in dict.fromkeys(sample.categories):
            ref(cat)
            ids = by_cat.get(cat, [])
            if ids:
                parts.extend((_item_text(gt[i], W, H), False) for i in ids)
            else:
                parts.append((f"<box>{NONE_TEXT}</box>", False))
    parts.append(("<|im_end|>", False))
    return parts


def build_answer_text(sample: DatasetSample, policy: str, rng: random.Random, *,
                      tau: float = 0.5, min_overlap: float = 0.5, point_tol_bins: float = 10.0) -> str:
    """Target answer for one sample.

    detection/layout/pointing: per category in query order "<ref>{cat}</ref>" followed by
    its boxes (or points), or "<box>None</box>" when the category has no GT.
    ocr: per text line "<ref>{text}</ref><box>..</box>" in the chosen order.
    Always ends with "<|im_end|>". Ignored (crowd / do-not-care) GT is left out.
    Tokenize with `encode_answer(tokenizer, build_answer_segments(...))`, not with a plain
    encode of this string, so label text is never read as special tokens.
    """
    return "".join(t for t, _ in build_answer_segments(sample, policy, rng, tau=tau,
                                                         min_overlap=min_overlap,
                                                         point_tol_bins=point_tol_bins))


def encode_answer(tokenizer: Any, segments: Sequence[Segment]) -> list[int]:
    """Token ids of an answer; label segments use `split_special_tokens=True`.

    Every label sits between the special tokens <ref> and </ref>, so tokenizing it on its
    own gives the same ids as tokenizing the joined string, unless the label contains a
    special token's spelling, which then stays plain text.
    """
    ids: list[int] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            ids.extend(tokenizer.encode("".join(buf), add_special_tokens=False))
            buf.clear()

    for text, is_label in segments:
        if not is_label:
            buf.append(text)
            continue
        flush()
        if text:
            ids.extend(tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True))
    flush()
    return ids


@dataclass
class Unit:
    kind: str           # ref | box | point | none | end
    start: int          # token span in answer ids, end exclusive
    end: int


def split_units(answer_ids: Sequence[int]) -> list[Unit]:
    """Split answer ids into the block grammar units of `handle_pattern` (generate_utils.py:408-503).

    `<ref>..</ref>` -> ref; `<box>` + 4 coords + `</box>` -> box; 2 coords -> point;
    `<box>None</box>` -> none; `<|im_end|>` -> end. Stray tokens between units form a ref
    unit. A malformed box raises ValueError (targets are built by us, so it is a bug).
    """
    ids = list(answer_ids)
    units: list[Unit] = []
    i, n = 0, len(ids)
    stray: Optional[int] = None

    def flush(upto: int) -> None:
        nonlocal stray
        if stray is not None and upto > stray:
            units.append(Unit("ref", stray, upto))
        stray = None

    while i < n:
        t = ids[i]
        if t == T.REF_START:
            flush(i)
            j = i + 1
            while j < n and ids[j] != T.REF_END:
                j += 1
            end = min(j + 1, n)
            units.append(Unit("ref", i, end))
            i = end
        elif t == T.BOX_START:
            flush(i)
            j = i + 1
            while j < n and ids[j] != T.BOX_END:
                j += 1
            if j >= n:
                raise ValueError(f"unterminated <box> at answer index {i}")
            inner = ids[i + 1:j]
            if len(inner) == 4 and all(T.is_coord(x) for x in inner):
                kind = "box"
            elif len(inner) == 2 and all(T.is_coord(x) for x in inner):
                kind = "point"
            elif inner == [T.NONE_WORD]:
                kind = "none"
            else:
                raise ValueError(f"malformed box at answer index {i}: {inner}")
            units.append(Unit(kind, i, j + 1))
            i = j + 1
        elif t == T.IM_END:
            flush(i)
            units.append(Unit("end", i, i + 1))
            i += 1
        else:
            if stray is None:
                stray = i
            i += 1
    flush(n)
    return units


@dataclass
class TrainSequence:
    input_ids: list[int]
    position_ids: list[int]
    targets: list[int]          # UNshifted, IGNORE (-100) where unsupervised
    x0_len: int
    block_starts: list[int]     # sequence index of each block's first token
    n_answer: int
    block_anchors: Optional[list[int]] = None   # x0 index of each block's anchor token
    block_kinds: Optional[list[str]] = None     # unit kind each block predicts


def block_candidates(prompt_len: int, answer_ids: Sequence[int], units: Sequence[Unit],
                     block_size: int = T.BLOCK_SIZE, end_style: EndStyle = "im_end"
                     ) -> list[tuple[int, list[int], str]]:
    """All (anchor x0 index, block targets, unit kind) a decode of this answer would query.

    A unit longer than one block (long OCR text) is cut into chunks of `block_size`; each
    chunk is anchored on the token before it. The last chunk of a unit is padded with
    <null>. With end_style="null" the end block is all <null> (handle_pattern accepts both).
    """
    out: list[tuple[int, list[int], str]] = []
    for u in units:
        for c in range(u.start, u.end, block_size):
            chunk = list(answer_ids[c:min(c + block_size, u.end)])
            if u.kind == "end" and end_style == "null":
                chunk = []
            chunk = chunk + [T.NULL] * (block_size - len(chunk))
            out.append((prompt_len + c - 1, chunk, u.kind))
    return out


def build_sequence(prompt_ids: Sequence[int], answer_ids: Sequence[int], units: Sequence[Unit],
                   max_blocks: int, rng: random.Random, *, block_size: int = T.BLOCK_SIZE,
                   end_style: EndStyle = "im_end") -> TrainSequence:
    """Layout of one training sample: x0 with NTP targets, then MTP blocks.

    NTP: targets[i] = x0[i+1] for i in [prompt_len-1, x0_len-2]; prompt rows otherwise -100.
    MTP: one block per unit chunk; if there are more than `max_blocks`, a random subset
    (drawn from `rng`) is kept, in anchor order.
    """
    P, A = len(prompt_ids), len(answer_ids)
    if P < 1 or A < 1:
        raise ValueError("prompt and answer must be non-empty")
    x0 = list(prompt_ids) + list(answer_ids)
    L0 = len(x0)
    targets = [IGNORE] * L0
    for i in range(P - 1, L0 - 1):
        targets[i] = x0[i + 1]
    cands = block_candidates(P, answer_ids, units, block_size=block_size, end_style=end_style)
    if max_blocks >= 0 and len(cands) > max_blocks:
        keep = sorted(rng.sample(range(len(cands)), max_blocks))
        cands = [cands[k] for k in keep]
    input_ids, position_ids = list(x0), list(range(L0))
    starts, anchors, kinds = [], [], []
    for a, tgt, kind in cands:
        if not 0 <= a < L0 - 1:
            raise ValueError(f"anchor {a} outside x0 (len {L0})")
        starts.append(len(input_ids))
        anchors.append(a)
        kinds.append(kind)
        input_ids += [x0[a]] + [T.TEXT_MASK] * (block_size - 1)
        position_ids += list(range(a, a + block_size))
        targets += tgt
    return TrainSequence(input_ids=input_ids, position_ids=position_ids, targets=targets,
                         x0_len=L0, block_starts=starts, n_answer=A, block_anchors=anchors,
                         block_kinds=kinds)
