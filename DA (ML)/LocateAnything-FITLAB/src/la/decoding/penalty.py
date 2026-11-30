"""P2: repetition-penalty variants as a patch of the remote `apply_repetition_penalty`.

The remote `sample_tokens` looks `apply_repetition_penalty` up as a global of the
`generate_utils` module at call time (generate_utils.py:150), so replacing that module
attribute changes the penalty for both MTP ([1,6,V]) and AR ([1,1,V]) calls. The original
signature `(logits, input_ids, repetition_penalty=1.0)` is kept.

No torch import at module import time: `la.config` imports the dataclasses below.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from la import tokens as T
from la.decoding._cfgutil import require_bools, strict_from_dict

DupScope = Literal["category", "all"]

# Tokens exempted by `exempt_struct` (SPEC §8.2): <box> </box> none <null> <|im_end|>.
EXEMPT_STRUCT_IDS: tuple[int, ...] = (T.BOX_START, T.BOX_END, T.NONE_WORD, T.NULL, T.IM_END)


def _cfg_from_dict(cls: type, d: Any, path: str) -> Any:
    """Strict mapping -> dataclass: unknown keys, nulls and wrong types raise ValueError."""
    return strict_from_dict(cls, d, path)


def _parse_strength(v: Any) -> float:
    if isinstance(v, bool):
        raise ValueError(f"dup_box.strength: expected a number or 'inf', got {v!r}")
    if isinstance(v, str):
        if v.strip().lower() in ("inf", "+inf", ".inf", "infinity"):
            return math.inf
        raise ValueError(f"dup_box.strength: expected a number or 'inf', got {v!r}")
    return float(v)


@dataclass
class FuzzyCfg:
    delta_bins: int = 2           # penalize the earlier y2 (or y) +- delta_bins
    iou: float = 0.9              # ... when the prospective box overlaps the earlier one this much

    def __post_init__(self) -> None:
        if self.delta_bins < 0:
            raise ValueError("dup_box.fuzzy.delta_bins: must be >= 0")
        if not 0.0 < self.iou <= 1.0:
            raise ValueError("dup_box.fuzzy.iou: must be in (0, 1]")


@dataclass
class DupBoxCfg:
    enabled: bool = False
    strength: float = 2.0         # HF-style factor on the duplicate-completing coord; inf = ban
    # all: whole answer (P2 spec: penalize a box equal to any earlier box). category:
    # boxes since the last <ref> or </c>; OCR answers open a <ref> per text line, so there it
    # never sees an earlier box and the dup term cannot fire (risk review 2026-10-17).
    scope: DupScope = "all"
    fuzzy: Optional[FuzzyCfg] = None

    def __post_init__(self) -> None:
        require_bools(self, ("enabled",), "dup_box")
        self.strength = _parse_strength(self.strength)
        if self.strength < 1.0:
            raise ValueError("dup_box.strength: must be >= 1.0")
        if self.scope not in ("category", "all"):
            raise ValueError(f"dup_box.scope: {self.scope!r} not in ['category', 'all']")
        if isinstance(self.fuzzy, dict):
            self.fuzzy = _cfg_from_dict(FuzzyCfg, self.fuzzy, "dup_box.fuzzy")


@dataclass
class PenaltyCfg:
    exempt_coords: bool = True    # coord ids 151677..152677 never in the penalized set
    exempt_struct: bool = False   # also exempt <box> </box> none <null> <|im_end|>
    include_prompt: bool = True   # False = only tokens generated after prompt_len
    dup_box: DupBoxCfg = field(default_factory=DupBoxCfg)

    def __post_init__(self) -> None:
        require_bools(self, ("exempt_coords", "exempt_struct", "include_prompt"), "penalty")
        if isinstance(self.dup_box, dict):
            self.dup_box = _cfg_from_dict(DupBoxCfg, self.dup_box, "penalty.dup_box")
        if not isinstance(self.dup_box, DupBoxCfg):
            raise ValueError(f"penalty.dup_box: expected a mapping, got {self.dup_box!r}")

    @classmethod
    def from_dict(cls, d: Any) -> "PenaltyCfg":
        return _cfg_from_dict(cls, d, "penalty")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        if math.isinf(d["dup_box"]["strength"]):
            d["dup_box"]["strength"] = "inf"
        return d

    @property
    def is_stock(self) -> bool:
        """True when the patch reproduces the remote function bit-for-bit."""
        return (not self.exempt_coords and not self.exempt_struct and self.include_prompt
                and not self.dup_box.enabled)


@dataclass
class PenaltyContext:
    """Set by the decoder before each generate call."""
    prompt_len: int
    cfg: PenaltyCfg


# --------------------------------------------------------------------------------------
# penalty function


def penalty_fn(logits: "Any", input_ids: "Any", repetition_penalty: float = 1.0, *,
               ctx: PenaltyContext) -> "Any":
    """Drop-in replacement for the remote `apply_repetition_penalty` (generate_utils.py:79).

    With every switch off it is bit-identical to the remote function: penalized set =
    unique(input_ids), HF rule (positive / rp, negative * rp) on every row.
    """
    import torch

    cfg = ctx.cfg
    dup = cfg.dup_box.enabled
    if repetition_penalty == 1.0 and not dup:
        return logits

    squeeze_back = logits.dim() == 2
    if squeeze_back:
        logits = logits.unsqueeze(1)
    batch_size, seq_len, vocab_size = logits.shape

    if repetition_penalty != 1.0:
        ids = input_ids if cfg.include_prompt else input_ids[:, ctx.prompt_len:]
        token_mask = torch.zeros(batch_size, vocab_size, dtype=torch.bool, device=logits.device)
        for b in range(batch_size):
            unique_tokens = ids[b].unique()
            valid = unique_tokens[(unique_tokens >= 0) & (unique_tokens < vocab_size)]
            if valid.numel() > 0:
                token_mask[b, valid] = True
        if cfg.exempt_coords:
            token_mask[:, T.COORD_START:min(T.COORD_END + 1, vocab_size)] = False
        if cfg.exempt_struct:
            struct = [t for t in EXEMPT_STRUCT_IDS if t < vocab_size]
            token_mask[:, struct] = False
        token_mask = token_mask.unsqueeze(1).expand(-1, seq_len, -1)
        positive = logits > 0
        negative = ~positive
        logits = torch.where(token_mask & positive, logits / repetition_penalty, logits)
        logits = torch.where(token_mask & negative, logits * repetition_penalty, logits)

    if dup:
        logits = _apply_dup_box(logits, input_ids, ctx)

    if squeeze_back:
        logits = logits.squeeze(1)
    return logits


@dataclass
class _ScanState:
    boxes: list[tuple[int, int, int, int]]
    points: list[tuple[int, int]]
    open_coords: Optional[list[int]]      # coords after an unterminated <box>, else None


def scan_answer(gen: list[int], scope: str) -> _ScanState:
    """Completed boxes/points (bins) in scope, plus the coords of the open box if any."""
    boxes: list[tuple[int, int, int, int]] = []
    points: list[tuple[int, int]] = []
    in_box = False
    coords: list[int] = []
    for tok in gen:
        if tok == T.BOX_START:
            in_box, coords = True, []
        elif in_box and T.is_coord(tok):
            coords.append(T.coord_to_bin(tok))
        elif tok == T.BOX_END:
            if in_box:
                if len(coords) == 4:
                    boxes.append((coords[0], coords[1], coords[2], coords[3]))
                elif len(coords) == 2:
                    points.append((coords[0], coords[1]))
            in_box = False
        else:
            in_box = False
            if scope == "category" and tok in (T.REF_START, T.CAT_SEP):
                boxes, points = [], []
    return _ScanState(boxes, points, coords if in_box else None)


def _iou(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def dup_targets_box(prefix: tuple[int, int, int], boxes: list[tuple[int, int, int, int]],
                    fuzzy: Optional[FuzzyCfg]) -> set[int]:
    """y2 bins that would complete a duplicate of an earlier box, given (x1, y1, x2)."""
    out: set[int] = set()
    for e in boxes:
        if e[:3] == prefix:
            out.add(e[3])
            if fuzzy is not None:
                out.update(_window(e[3], fuzzy.delta_bins))
        elif fuzzy is not None and _iou((prefix[0], prefix[1], prefix[2], e[3]), e) >= fuzzy.iou:
            out.update(_window(e[3], fuzzy.delta_bins))
    return out


def dup_targets_point(x: int, points: list[tuple[int, int]], fuzzy: Optional[FuzzyCfg]) -> set[int]:
    """y bins that would complete a duplicate of an earlier point, given x."""
    out: set[int] = set()
    for ex, ey in points:
        if ex == x:
            out.add(ey)
            if fuzzy is not None:
                out.update(_window(ey, fuzzy.delta_bins))
        elif fuzzy is not None and abs(ex - x) <= fuzzy.delta_bins:
            out.update(_window(ey, fuzzy.delta_bins))
    return out


def _window(b: int, delta: int) -> range:
    return range(max(0, b - delta), min(T.N_BINS - 1, b + delta) + 1)


def _apply_dup_box(logits: "Any", input_ids: "Any", ctx: PenaltyContext) -> "Any":
    import torch

    dcfg = ctx.cfg.dup_box
    batch_size, seq_len, vocab_size = logits.shape
    if seq_len not in (1, T.BLOCK_SIZE) or vocab_size <= T.COORD_END:
        return logits
    edits: list[tuple[int, int, list[int]]] = []     # (batch, row, token ids)
    for b in range(batch_size):
        gen = input_ids[b, ctx.prompt_len:].tolist()
        st = scan_answer(gen, dcfg.scope)
        if seq_len == 1:
            # AR: an open box with 3 coords (box) or 1 coord (point) is being completed.
            if st.open_coords is None:
                continue
            if len(st.open_coords) == 3:
                bins = dup_targets_box(tuple(st.open_coords), st.boxes, dcfg.fuzzy)
            elif len(st.open_coords) == 1:
                bins = dup_targets_point(st.open_coords[0], st.points, dcfg.fuzzy)
            else:
                continue
            if bins:
                edits.append((b, 0, sorted(T.bin_to_coord(x) for x in bins)))
        else:
            # MTP window [<box>, x1, y1, x2, y2, </box>]: provisional argmax over coord ids.
            if st.open_coords is not None:
                continue
            rows = logits[b, :, T.COORD_START:T.COORD_END + 1]
            prov = rows.argmax(dim=-1).tolist()          # bins per row
            row3_top = int(logits[b, 3].argmax().item())
            if row3_top == T.BOX_END:
                bins = dup_targets_point(prov[1], st.points, dcfg.fuzzy)
                row = 2
            else:
                bins = dup_targets_box((prov[1], prov[2], prov[3]), st.boxes, dcfg.fuzzy)
                row = 4
            if bins:
                edits.append((b, row, sorted(T.bin_to_coord(x) for x in bins)))
    if not edits:
        return logits
    logits = logits.clone()
    for b, row, toks in edits:
        idx = torch.tensor(toks, dtype=torch.long, device=logits.device)
        vals = logits[b, row, idx]
        if math.isinf(dcfg.strength):
            new = torch.full_like(vals, torch.finfo(logits.dtype).min)
        else:
            new = torch.where(vals > 0, vals / dcfg.strength, vals * dcfg.strength)
        logits[b, row, idx] = new
    return logits


# --------------------------------------------------------------------------------------
# install / restore


class install_penalty:
    """Context manager: replace `handle.gen_utils_mod.apply_repetition_penalty`.

    The context is read through `ctx_getter` at every call, so one installation serves
    many generate calls with different prompt lengths.
    """

    def __init__(self, handle: Any, ctx_getter: Callable[[], PenaltyContext]):
        self.handle = handle
        self.ctx_getter = ctx_getter
        self._mod: Any = None
        self._orig: Any = None

    def __enter__(self) -> "install_penalty":
        mod = self.handle.gen_utils_mod
        orig = mod.apply_repetition_penalty
        if getattr(orig, "_la_penalty_patch", False):
            raise RuntimeError("la penalty patch is already installed on this module")
        getter = self.ctx_getter

        def apply_repetition_penalty(logits, input_ids, repetition_penalty=1.0):
            return penalty_fn(logits, input_ids, repetition_penalty, ctx=getter())

        apply_repetition_penalty._la_penalty_patch = True  # type: ignore[attr-defined]
        apply_repetition_penalty.__wrapped__ = orig        # type: ignore[attr-defined]
        self._mod, self._orig = mod, orig
        mod.apply_repetition_penalty = apply_repetition_penalty
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._mod is not None:
            self._mod.apply_repetition_penalty = self._orig
            self._mod = self._orig = None


# --------------------------------------------------------------------------------------
# decoder: stock loop with the penalty patch


def check_penalty_gen(penalty: Optional[PenaltyCfg], gen: Any, name: str) -> None:
    """The remote sample_tokens skips the penalty hook when rp == 1.0, so dup_box would be a no-op."""
    if (penalty is not None and penalty.dup_box.enabled
            and float(getattr(gen, "repetition_penalty", 1.0)) == 1.0):
        raise ValueError(f"variant {name!r}: penalty.dup_box needs repetition_penalty != 1.0 "
                         "(the remote sample_tokens skips the penalty when it is 1.0)")


class PatchedStockDecoder:
    """The stock `model.generate` with the P2 penalty patch installed (implements Decoder)."""

    def __init__(self, penalty: PenaltyCfg, handle: Any = None, name: str = "penalty"):
        from la.model import StockDecoder  # owner A; imported lazily (torch)

        self.name = name
        self.penalty = penalty
        self.handle = handle
        self._stock = StockDecoder()
        self._ctx = PenaltyContext(prompt_len=0, cfg=penalty)
        self._patch: Optional[install_penalty] = None

    def __enter__(self) -> "PatchedStockDecoder":
        if self.handle is None:
            raise RuntimeError("PatchedStockDecoder needs a handle (use build_decoder)")
        self._patch = install_penalty(self.handle, lambda: self._ctx)
        self._patch.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._patch is not None:
            self._patch.__exit__(*exc)
            self._patch = None

    def generate(self, handle: Any, inputs: Any, gen: Any, seed: Optional[int]) -> Any:
        if self._patch is None:
            raise RuntimeError("PatchedStockDecoder.generate called outside its context")
        check_penalty_gen(self.penalty, gen, self.name)
        self._ctx = PenaltyContext(prompt_len=int(inputs.prompt_len), cfg=self.penalty)
        return self._stock.generate(handle, inputs, gen, seed)


__all__ = ["DupBoxCfg", "FuzzyCfg", "PenaltyCfg", "PenaltyContext", "penalty_fn",
           "install_penalty", "PatchedStockDecoder", "check_penalty_gen", "scan_answer", "EXEMPT_STRUCT_IDS"]
