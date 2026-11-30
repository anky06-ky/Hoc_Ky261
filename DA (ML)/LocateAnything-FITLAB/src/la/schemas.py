"""Shared record types (SPEC §3). Pure dataclasses plus JSON helpers; no torch, no numpy.

The dataclass definitions are verbatim from SPEC §3. The only addition is the `_Record`
mixin, which gives every record `to_json()` and `from_json()` as the spec requires.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Literal, Optional, Any

import dataclasses
import json
import os
import sys
import types
import typing

Mode = Literal["fast", "slow", "hybrid"]
Task = Literal["ocr", "detection", "layout", "pointing", "grounding"]
MetricKind = Literal["other_metric", "coco_fasteval", "point_metric"]
ItemKind = Literal["box", "point", "none"]

PRED_SCHEMA = "la.pred/1"
METRICS_SCHEMA = "la.metrics/1"
META_SCHEMA = "la.meta/1"


class _Record:
    """JSON round-trip for the dataclasses below. Tuples serialize as lists."""

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, d: dict):
        return _decode_dataclass(cls, d)


@dataclass(frozen=True)
class GTInstance(_Record):
    label: str                                    # category name, or transcription for OCR
    kind: Literal["box", "point"]
    xyxy: Optional[tuple[float, float, float, float]] = None   # original-image pixels
    xy: Optional[tuple[float, float]] = None
    mask_rle: Optional[dict] = None               # COCO RLE {"size":[h,w],"counts":str|list}
    ignore: bool = False                          # crowd / do-not-care

@dataclass(frozen=True)
class DatasetSample(_Record):
    dataset: str                                  # "SROIE"|"HierText"|"DocLayNet"|"Dense200"|"COCO"|...
    sample_id: str                                # Rex image_path, unique within dataset
    image_path: str                               # absolute path on FITLAB
    width: int                                    # original image size (no EXIF transpose)
    height: int
    task: Task
    metric: MetricKind
    categories: tuple[str, ...]                   # query categories, prompt order
    gt: tuple[GTInstance, ...]                    # annotation order (Rex dict order flattened)
    split: str = "full"                           # "full"|"dev"|"mini"|"train"|"heldout"|"test"
    meta: dict = field(default_factory=dict)      # n_gt, stratum, source, ...

@dataclass
class GenParams(_Record):
    mode: Mode
    temperature: float = 0.7                      # 0.0 == greedy
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = None
    repetition_penalty: float = 1.1
    max_new_tokens: int = 8192
    keep_k_avg: int = 4

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0

    def to_generate_kwargs(self) -> dict:
        """Kwargs for model.generate / sample_tokens. Never contains do_sample."""
        kw = dict(generation_mode=self.mode, temperature=float(self.temperature),
                  repetition_penalty=float(self.repetition_penalty),
                  max_new_tokens=int(self.max_new_tokens), keep_k_avg=int(self.keep_k_avg),
                  use_cache=True)
        if self.top_p is not None:
            kw["top_p"] = float(self.top_p)
        if self.top_k is not None:
            kw["top_k"] = int(self.top_k)
        return kw

@dataclass
class PredItem(_Record):
    kind: ItemKind
    label: Optional[str]                          # sticky label from the last <ref>..</ref>; None if none seen
    bins: tuple[int, ...]                         # 4 for box, 2 for point, () for none
    xyxy: Optional[tuple[float, float, float, float]] = None   # bin/1000*W (LA convention, not /999)
    xy: Optional[tuple[float, float]] = None
    la_compat: bool = True                        # captured by LA-eval regex (see §4.3)

@dataclass
class ParseResult(_Record):
    items: list[PredItem]
    n_malformed: int                              # <box>...</box> spans not matching box/point/none
    n_unlabeled: int                              # items with label None
    has_im_end: bool
    n_refs: int

@dataclass
class BlockCounts(_Record):
    drafted: int = 0
    accepted: int = 0

@dataclass
class VerifyStats(_Record):
    checked: dict[str, int] = field(default_factory=dict)     # keys: "coord","struct","text"
    rejected: dict[str, int] = field(default_factory=dict)
    corrections: int = 0
    coord_abs_err_hist: dict[str, int] = field(default_factory=dict)  # "0".."8", ">8"
    first_slot_rejects: int = 0

@dataclass
class DecodeStats(_Record):
    source: Literal["history", "instrumented"]
    n_forward: int
    n_mtp_forward: int
    n_ar_forward: int
    switch_to_ar: int                             # hybrid fallbacks (error_box count)
    num_boxes: int                                # count of "<box>" in the answer
    blocks: dict[str, BlockCounts]                # keys: coord_box, point_box, empty_box,
                                                  # error_box, ref_object, im_end
    ar_tokens: int
    ar_premature_stop: bool                       # hybrid AR emitted a non-coord, non-</box> token
    verify: Optional[VerifyStats] = None

@dataclass
class Timing(_Record):
    t_preprocess_s: float                         # processor + host->device copy
    t_generate_s: float                           # model.generate wall time, cuda-synchronized
    t_e2e_s: float                                # image load -> parsed record
    t_prefill_s: Optional[float]                  # first iteration incl. ViT (None if unknown)
    n_new_tokens: int

@dataclass
class VRAM(_Record):
    peak_alloc_mb: float
    peak_reserved_mb: float
    free_before_mb: float

@dataclass
class PredRecord(_Record):
    schema: str
    run_id: str
    dataset: str
    sample_id: str
    mode: Mode
    variant: str                                  # decoding variant name, "stock" by default
    seed: Optional[int]                           # base seed; None for greedy
    greedy: bool
    pass_idx: int
    rng_seed: Optional[int]                       # derived per (seed, pass, dataset, sample)
    image_wh: tuple[int, int]
    model_input_wh: tuple[int, int]               # after processor rescale/round-to-28
    n_visual_tokens: int
    prompt_len: int
    prompt: str
    raw_answer: str                               # decoded with skip_special_tokens=False
    terminated: Literal["im_end", "max_len", "error"]
    items: list[PredItem]
    parse: dict                                   # {"n_malformed","n_unlabeled","n_refs","has_im_end"}
    timing: Optional[Timing]
    vram: Optional[VRAM]
    decode_stats: Optional[DecodeStats]
    error: Optional[str] = None                   # "OOM: ..." / traceback head; items == [] then
    adapter: Optional[str] = None                 # adapter id for P4 evals

    def key(self) -> tuple:
        """Resume key; unique per line in preds.jsonl."""
        return (self.dataset, self.sample_id, self.mode, self.variant,
                self.seed, self.greedy, self.pass_idx, self.adapter)


# --- JSON machinery ---------------------------------------------------------------------

# Records that carry a `schema` field and the value from_json requires.
_EXPECTED_SCHEMA: dict[type, str] = {PredRecord: PRED_SCHEMA}


def _encode(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _encode(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_encode(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _encode(v) for k, v in obj.items()}
    return obj


def _decode_dataclass(cls: type, d: Any) -> Any:
    if not isinstance(d, dict):
        raise ValueError(f"{cls.__name__}.from_json expects a dict, got {type(d).__name__}")
    expected = _EXPECTED_SCHEMA.get(cls)
    if expected is not None and d.get("schema") != expected:
        raise ValueError(f"{cls.__name__}: schema {d.get('schema')!r} != {expected!r}")
    hints = typing.get_type_hints(cls, globalns=vars(sys.modules[__name__]))
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name in d:
            kwargs[f.name] = _decode(hints[f.name], d[f.name])
        elif (f.default is dataclasses.MISSING
              and f.default_factory is dataclasses.MISSING):  # type: ignore[misc]
            raise ValueError(f"{cls.__name__}.from_json: missing field {f.name!r}")
    return cls(**kwargs)  # extra keys in d are ignored


def _decode(tp: Any, v: Any) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp is Any or tp is None or tp is type(None):
        return v
    if origin in (typing.Union, types.UnionType):
        if v is None:
            return None
        non_none = [a for a in args if a is not type(None)]
        return _decode(non_none[0], v) if len(non_none) == 1 else v
    if origin is Literal:
        if v not in args:
            raise ValueError(f"value {v!r} not in {args}")
        return v
    if dataclasses.is_dataclass(tp):
        return _decode_dataclass(tp, v)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(args[0], x) for x in v)
        if len(v) != len(args):
            raise ValueError(f"expected {len(args)} values, got {len(v)}")
        return tuple(_decode(a, x) for a, x in zip(args, v))
    if origin is list:
        return [_decode(args[0], x) for x in v] if args else list(v)
    if origin is dict:
        return {k: _decode(args[1], x) for k, x in v.items()} if args else dict(v)
    if tp is float and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    return v


def dump_jsonl_line(obj) -> str:
    return json.dumps(obj.to_json(), ensure_ascii=False, sort_keys=False)


def read_preds(path: str) -> list[PredRecord]:
    """Read preds.jsonl. A truncated last line (crash mid-write) is skipped."""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    out: list[PredRecord] = []
    last = max((i for i, ln in enumerate(lines) if ln.strip()), default=-1)
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            if i == last:
                break
            raise
        out.append(PredRecord.from_json(d))
    return out


def append_pred(path: str, rec: PredRecord) -> None:
    """Append one record and fsync: the file lives on NFS and runs can be killed."""
    line = dump_jsonl_line(rec) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
