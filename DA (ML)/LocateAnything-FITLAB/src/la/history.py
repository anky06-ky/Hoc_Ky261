"""DecodeStats from the stock `generate(verbose=True)` outputs (SPEC §4.5). No torch.

Stock `generate` appends one `(tag, decoded_text)` per forward to `sampling_history`, with
`tag = 'ar' if 'ar' in out_type else 'mtp'` (modeling_locateanything.py:494-495). Two quirks
(decoding.md §2.5): `error_box` blocks are tagged 'mtp', and the terminal token of an AR step
(out_type 'im_end') is tagged 'mtp' too. To know which forwards were AR we therefore replay
the mode state machine of the generate loop (:463-513) instead of trusting the tag.
"""
from __future__ import annotations

import re
import warnings
from typing import Optional

from la.schemas import BlockCounts, DecodeStats, Mode

class HistoryMismatchWarning(UserWarning):
    """The replayed state machine disagrees with the stock out_info counters."""


BLOCK_TYPES = ("coord_box", "point_box", "empty_box", "error_box", "ref_object", "im_end")

IM_END_TEXT = "<|im_end|>"
NULL_TEXT = "<null>"

_OUT_INFO_KEYS = {
    "num_tokens": "num_tokens", "generate_time(s)": "generate_time_s", "tps": "tps",
    "forward_step": "forward_step", "num_boxes": "num_boxes", "bps": "bps",
    "prefill_time": "prefill_time", "switch_to_ar": "switch_to_ar",
}
_OUT_INFO_RE = re.compile(r"([A-Za-z_]+(?:\(s\))?)=([^;\s]+)")
_BOX_RE = re.compile(r"^<box>((?:<\d+>)*)(.*)$", re.DOTALL)
_COORD_RE = re.compile(r"<\d+>")
_NONE_RE = re.compile(r"^none", re.IGNORECASE)


def parse_out_info(out_info: str) -> dict:
    """Parse the stock statistics line into numbers.

    Keys: num_tokens, generate_time_s, tps, forward_step, num_boxes, bps, prefill_time,
    switch_to_ar ("generate_time(s)" is renamed to "generate_time_s"). Unknown keys are kept
    under their own name; values that are not numbers are kept as strings.
    """
    out: dict = {}
    for key, raw in _OUT_INFO_RE.findall(out_info):
        name = _OUT_INFO_KEYS.get(key, key)
        try:
            val: object = int(raw)
        except ValueError:
            try:
                val = float(raw)
            except ValueError:
                val = raw
        out[name] = val
    return out


def classify_block(tag: str, text: str, mode: Mode) -> str:
    """Block type of one history entry, mirroring handle_pattern (generate_utils.py:408-504).

    tag 'ar' -> "ar". Otherwise the decoded block text decides: im_end, empty_box, coord_box,
    point_box, error_box (hybrid; fast mode accepts a malformed box as coord_box) or
    ref_object.

    Stock decides on token ids, starting at x0[0], so the text is matched as is: no strip.
    A block whose first token is whitespace is a ref_object, and whitespace inside a box is a
    non-coordinate token. Special tokens decode without spaces between them.
    """
    if tag == "ar":
        return "ar"
    if text.startswith(IM_END_TEXT) or text.startswith(NULL_TEXT):
        return "im_end"
    m = _BOX_RE.match(text)
    if m is None:
        return "ref_object"
    n_coords = len(_COORD_RE.findall(m.group(1)))
    tail = m.group(2)
    if n_coords == 0 and _NONE_RE.match(tail):
        return "empty_box"
    if n_coords == 4 and tail.startswith("</box>"):
        return "coord_box"
    if n_coords == 2 and tail.startswith("</box>"):         # stock truncates after </box>
        return "point_box"
    return "coord_box" if mode == "fast" else "error_box"


def stats_from_history(history: list[tuple[str, str]], out_info: Optional[str],
                       mode: Mode, answer: str) -> DecodeStats:
    """Rebuild DecodeStats by replaying the generate loop's MTP/AR state machine.

    - fast/hybrid start in MTP; hybrid switches to AR after an error_box and back to MTP after
      an AR `</box>`; slow is AR throughout.
    - An entry produced in AR state counts one AR forward and one AR token, whatever its tag.
      A terminal AR entry is not an MTP block, so it does not appear in `blocks`.
    - ar_premature_stop: hybrid, the final entry was produced in AR state, and it is not
      `<|im_end|>` (the "any other token -> im_end" rule, modeling_locateanything.py:453-454).
    - Stock never rejects a draft, so accepted == drafted for every block type.
    """
    blocks = {k: BlockCounts() for k in BLOCK_TYPES}
    use_mtp = mode in ("fast", "hybrid")
    n_mtp = n_ar = switch = 0
    premature = False
    last = len(history) - 1
    for i, (tag, text) in enumerate(history):
        if use_mtp:
            n_mtp += 1
            kind = classify_block("mtp", text, mode)
            blocks[kind].drafted += 1
            blocks[kind].accepted += 1
            if kind == "error_box" and mode == "hybrid":
                switch += 1
                use_mtp = False
            continue
        n_ar += 1
        if tag == "ar":
            if mode == "hybrid" and text.strip() == "</box>":
                use_mtp = True
        elif mode == "hybrid" and i == last and text.strip() != IM_END_TEXT:
            premature = True
    n_forward = len(history)
    if out_info:
        info = parse_out_info(out_info)
        stock_fwd = info.get("forward_step")
        stock_switch = info.get("switch_to_ar")
        if not history:
            n_forward = int(stock_fwd or 0)
            switch = int(stock_switch or 0)
        else:
            # Stock counts are authoritative; the replay only adds the per-block breakdown.
            mismatch = []
            if isinstance(stock_fwd, int) and stock_fwd != n_forward:
                mismatch.append(f"forward_step {stock_fwd} != len(history) {n_forward}")
                n_forward = stock_fwd
            if isinstance(stock_switch, int) and stock_switch != switch:
                mismatch.append(f"switch_to_ar {stock_switch} != replayed {switch}")
                switch = stock_switch
            if mismatch:
                warnings.warn("history replay disagrees with out_info: " + "; ".join(mismatch),
                              HistoryMismatchWarning, stacklevel=2)
    return DecodeStats(source="history", n_forward=n_forward, n_mtp_forward=n_mtp,
                       n_ar_forward=n_ar, switch_to_ar=switch,
                       num_boxes=answer.count("<box>"), blocks=blocks, ar_tokens=n_ar,
                       ar_premature_stop=premature)
