"""Parse raw LocateAnything answers into labelled boxes and points (SPEC §4.3). No torch.

Grammar (io.md §5): `<ref>LABEL</ref>` sets a sticky label; `<box><x1><y1><x2><y2></box>` is a
box, `<box><x><y></box>` a point, `<box>None</box>` an explicit "no instance". Coordinates are
bins in [0, 1000], mapped to pixels with `bin * size / 1000` (LA convention, data.md §2.2).

The released tokenizer decodes the `none` id (4064) as "None" (see `la.tokens`), so the empty
box is matched case-insensitively.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from la.schemas import ParseResult, PredItem

IM_END_TEXT = "<|im_end|>"

# LA-eval regex (inference_grounding_ddp.py:390, data.md §2.2), ported literally.
_LA_GROUP_RE = re.compile(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)")
_LA_BOX_RE = re.compile(r"<box>.*?</box>")
_LA_INT_RE = re.compile(r"<(\d+)>")

# Scanner: a tag `<...>`, a lone '<' that does not open a tag, or a run of text.
_SCAN_RE = re.compile(r"<[^<>]*>|<|[^<]+")
_COORD_RE = re.compile(r"^<(\d+)>$")
_NONE_RE = re.compile(r"^none$", re.IGNORECASE)


@dataclass(frozen=True)
class _Tok:
    text: str        # stripped token text (tags are kept verbatim)
    start: int       # char span in the raw answer
    end: int
    is_tag: bool


def _scan(text: str) -> list[_Tok]:
    toks: list[_Tok] = []
    for m in _SCAN_RE.finditer(text):
        s = m.group(0)
        is_tag = len(s) >= 2 and s[0] == "<" and s[-1] == ">"
        if not is_tag:
            if not s.strip():
                continue                      # whitespace between tags is tolerated
            s = s.strip()
        toks.append(_Tok(s, m.start(), m.end(), is_tag))
    return toks


def la_eval_groups(text: str) -> list[tuple[str, list[list[int]]]]:
    """Literal port of the LA-eval group parser: (label, [ints of each <box>..</box>])."""
    out: list[tuple[str, list[list[int]]]] = []
    for m in _LA_GROUP_RE.finditer(text):
        boxes = [[int(v) for v in _LA_INT_RE.findall(b)] for b in _LA_BOX_RE.findall(m.group(2))]
        out.append((m.group(1), boxes))
    return out


def _la_box_spans(text: str) -> set[tuple[int, int]]:
    """Char spans of every <box>..</box> captured inside an LA-eval ref group."""
    spans: set[tuple[int, int]] = set()
    for m in _LA_GROUP_RE.finditer(text):
        base = m.start(2)
        for b in _LA_BOX_RE.finditer(m.group(2)):
            spans.add((base + b.start(), base + b.end()))
    return spans


def _box_item(content: list[_Tok], label: str | None, width: int, height: int,
              compat: bool) -> PredItem | None:
    """Item for the tokens strictly between <box> and </box>; None if malformed."""
    if len(content) == 1 and not content[0].is_tag and _NONE_RE.match(content[0].text):
        return PredItem(kind="none", label=label, bins=(), la_compat=compat)
    bins: list[int] = []
    for t in content:
        m = _COORD_RE.match(t.text) if t.is_tag else None
        if m is None:
            return None
        b = int(m.group(1))
        if b > 1000:
            return None
        bins.append(b)
    sx, sy = width / 1000.0, height / 1000.0
    if len(bins) == 4:
        x1, y1, x2, y2 = bins
        return PredItem(kind="box", label=label, bins=tuple(bins),
                        xyxy=(x1 * sx, y1 * sy, x2 * sx, y2 * sy), la_compat=compat)
    if len(bins) == 2:
        x, y = bins
        return PredItem(kind="point", label=label, bins=tuple(bins), xy=(x * sx, y * sy),
                        la_compat=compat)
    return None


def parse_answer(text: str, width: int, height: int) -> ParseResult:
    toks = _scan(text)
    la_spans = _la_box_spans(text)
    items: list[PredItem] = []
    label: str | None = None
    n_malformed = n_refs = 0
    has_im_end = False
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t.text == "<ref>":
            j = i + 1
            while j < n and toks[j].text not in ("</ref>", "<ref>", "<box>", IM_END_TEXT):
                j += 1
            if j < n and toks[j].text == "</ref>":
                label = text[t.end:toks[j].start].strip()
                n_refs += 1
                i = j + 1
            else:
                i = j                         # unterminated <ref>: label unchanged
            continue
        if t.text == "<box>":
            j = i + 1
            while j < n and toks[j].text not in ("</box>", "<box>", "<ref>", IM_END_TEXT):
                j += 1
            if j < n and toks[j].text == "</box>":
                compat = (t.start, toks[j].end) in la_spans
                item = _box_item(toks[i + 1:j], label, width, height, compat)
                if item is None:
                    n_malformed += 1
                else:
                    items.append(item)
                i = j + 1
            else:
                n_malformed += 1              # no </box> before the next <box>/<ref>/end
                i = j
            continue
        if t.text == IM_END_TEXT:
            has_im_end = True
        i += 1                                # </c>, <null>, stray tags and text are ignored
    # An item is LA-compatible only if LA-eval would also read it from the same span and with
    # the same number of values (malformed spans never become items here).
    return ParseResult(items=items, n_malformed=n_malformed,
                       n_unlabeled=sum(1 for it in items if it.label is None),
                       has_im_end=has_im_end, n_refs=n_refs)


def items_to_label_dict(items: list[PredItem], compat: bool) -> dict[str, list[list[float]]]:
    """label -> list of xyxy (boxes only), in insertion order.

    compat=True keeps only LA-compatible items with a label; compat=False keeps every box and
    files unlabelled ones under "".

    Known gap with compat=True: labels are stripped (SPEC §4.3 rule 2), while LA-eval keys on
    the raw `<ref>` text, so `<ref> a </ref>` is "a" here and " a " in LA-eval. Use
    `la_eval_groups` when the raw label matters.
    """
    out: dict[str, list[list[float]]] = {}
    for it in items:
        if it.kind != "box" or it.xyxy is None:
            continue
        if compat:
            if not it.la_compat or it.label is None:
                continue
            key = it.label
        else:
            key = it.label if it.label is not None else ""
        out.setdefault(key, []).append([float(v) for v in it.xyxy])
    return out
