"""Model handle, input preparation and the stock decoder (SPEC §4.2).

torch is imported lazily so that the dataclasses and `Decoder` protocol can be imported (and
faked in tests) without torch.
"""
from __future__ import annotations

import contextlib
import io
import random
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol

from la.history import stats_from_history
from la.parse import parse_answer
from la.schemas import DecodeStats, GenParams, ParseResult
from la.tokens import IM_END, IMG_CONTEXT
from la.turing import TuringPatches

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

IM_END_TEXT = "<|im_end|>"


@dataclass
class ModelHandle:
    model: Any                     # LocateAnythingForConditionalGeneration
    tokenizer: Any
    processor: Any
    dtype: Any                     # torch.float16 | torch.float32
    device: str
    modeling_mod: Any              # sys.modules[type(model).__module__]
    gen_utils_mod: Any             # importlib.import_module(modeling_mod.sample_tokens.__module__)
    vit_mod: Any                   # sys.modules[type(model.vision_model).__module__]
    qwen2_mod: Any                 # sys.modules[type(model.language_model.model).__module__]
    in_token_limit: int
    lm_head_window: int = 6
    patches: TuringPatches = field(default_factory=TuringPatches)
    adapter: Optional[str] = None  # set when an adapter was merged
    backend_report: dict = field(default_factory=dict)


@dataclass
class PreparedInputs:
    pixel_values: Any              # torch tensor, handle.dtype, on device
    input_ids: Any                 # [1, L] long
    image_grid_hws: Any            # numpy [1, 2] as returned by the processor
    prompt: str
    prompt_len: int
    image_wh: tuple[int, int]      # parse frame: image as passed in, or run_one's orig_wh
    model_input_wh: tuple[int, int]
    n_visual_tokens: int           # count of IMG_CONTEXT in input_ids
    t_preprocess_s: float


@dataclass
class RawGeneration:
    new_token_ids: list[int]       # generated ids after the prompt
    text: str                      # tokenizer.decode(new_token_ids, skip_special_tokens=False)
    terminated: Literal["im_end", "max_len"]
    stats: DecodeStats
    t_generate_s: float
    t_prefill_s: Optional[float]
    history: Optional[list[tuple[str, str]]] = None   # stock sampling_history: (tag, text) per step


class Decoder(Protocol):
    name: str
    def __enter__(self) -> "Decoder": ...      # installs patches
    def __exit__(self, *exc: Any) -> None: ...  # removes patches, always
    def generate(self, handle: ModelHandle, inputs: PreparedInputs,
                 gen: GenParams, seed: Optional[int]) -> RawGeneration: ...


# --- loading ------------------------------------------------------------------------------------

def load_model(model_dir: str, dtype: str = "float16", patches: Optional[TuringPatches] = None,
               in_token_limit: Optional[int] = None, adapter_dir: Optional[str] = None,
               device: str = "cuda", gpu_budget_gb: Optional[float] = None,
               offload_reserve_gb: float = 2.0,
               before_place: Optional[Callable[[], None]] = None) -> ModelHandle:
    """Load for inference. dtype is "float16" or "float32"; anything else (bf16 included)
    raises ValueError before torch is touched.

    gpu_budget_gb: if set, offload decoder layers to pinned CPU memory so the model fits this
    budget on the shared GPU (la.offload; same numerics, slower).
    before_place: called with the weights loaded in RAM, right before they move to the device."""
    if dtype not in ("float16", "float32"):
        raise ValueError(f"dtype must be 'float16' or 'float32', got {dtype!r} "
                         f"(bfloat16 is never used on Turing)")
    from la.turing import _load
    return _load(model_dir, dtype, device, patches, in_token_limit, adapter_dir,
                 gpu_budget_gb=gpu_budget_gb, offload_reserve_gb=offload_reserve_gb,
                 before_place=before_place)


# --- inputs ---------------------------------------------------------------------------------------

def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def resize_short_side(image: "Image.Image", short_side: int) -> "Image.Image":
    """Bicubic resize so that min(W, H) == short_side (COCO uses 840, data.md §2.1)."""
    from PIL import Image as PILImage
    w, h = image.size
    s = short_side / min(w, h)
    new = (max(1, round(w * s)), max(1, round(h * s)))
    if new == (w, h):
        return image
    return image.resize(new, PILImage.Resampling.BICUBIC)


def _to_numpy_grid(grid: Any) -> Any:
    import numpy as np
    if grid is None:
        return None
    if hasattr(grid, "detach"):
        grid = grid.detach().cpu().numpy()
    return np.asarray(grid)


def prepare(handle: ModelHandle, image: "Image.Image", prompt: str,
            short_side: Optional[int] = None) -> PreparedInputs:
    """Chat-wrap, run the processor and move tensors to the device.

    Uses processor.py_apply_chat_template (processing_locateanything.py:599-651), never
    tokenizer.apply_chat_template. image_wh is the size of `image` as passed in, before the
    optional short-side resize: outputs are normalized, so they are parsed with it.
    """
    t0 = time.perf_counter()
    image_wh = (int(image.size[0]), int(image.size[1]))
    if short_side is not None:
        image = resize_short_side(image, int(short_side))
    proc = handle.processor
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": prompt}]}]
    text = proc.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = proc.process_vision_info(messages)
    inputs = proc(text=[text], images=images, videos=videos, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(handle.device, dtype=handle.dtype)
    input_ids = inputs["input_ids"].to(handle.device)
    grid = _to_numpy_grid(inputs.get("image_grid_hws", None))
    patch = int(getattr(proc.image_processor, "patch_size", 14))
    if grid is not None and len(grid):
        model_input_wh = (int(grid[0][1]) * patch, int(grid[0][0]) * patch)
    else:
        model_input_wh = (0, 0)
    n_vis = int((input_ids == IMG_CONTEXT).sum().item())
    _sync(handle.device)
    return PreparedInputs(pixel_values=pixel_values, input_ids=input_ids, image_grid_hws=grid,
                          prompt=prompt, prompt_len=int(input_ids.shape[1]), image_wh=image_wh,
                          model_input_wh=model_input_wh, n_visual_tokens=n_vis,
                          t_preprocess_s=time.perf_counter() - t0)


def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --- stock decoder ----------------------------------------------------------------------------------

class _RecordingTokenizer:
    """Delegates to the real tokenizer and records the ids passed to batch_decode.

    Stock generate ends with `tokenizer.batch_decode(generated[:, seq_len:])`
    (modeling_locateanything.py:516-517), so this captures the exact generated ids, which the
    returned string alone does not give.
    """

    def __init__(self, tok: Any) -> None:
        self._tok = tok
        self.last_ids: Optional[list[int]] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)

    def batch_decode(self, sequences: Any, *args: Any, **kwargs: Any) -> Any:
        row = sequences[0]
        self.last_ids = [int(t) for t in (row.tolist() if hasattr(row, "tolist") else row)]
        return self._tok.batch_decode(sequences, *args, **kwargs)


def _is_prefill_none_error(exc: TypeError) -> bool:
    # f"{None:.4f}" -> "unsupported format string passed to NoneType.__format__"
    return "NoneType" in str(exc) and "format" in str(exc)


class StockDecoder:
    """The model's own generate loop, unmodified. Implements Decoder."""

    name = "stock"

    def __enter__(self) -> "StockDecoder":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def generate(self, handle: ModelHandle, inputs: PreparedInputs, gen: GenParams,
                 seed: Optional[int]) -> RawGeneration:
        rec = _RecordingTokenizer(handle.tokenizer)
        kwargs = dict(pixel_values=inputs.pixel_values, input_ids=inputs.input_ids,
                      image_grid_hws=inputs.image_grid_hws, tokenizer=rec,
                      **gen.to_generate_kwargs())
        set_seed(seed)
        _sync(handle.device)
        t0 = time.perf_counter()
        out_info: Optional[str] = None
        history: Optional[list[tuple[str, str]]] = None
        try:
            with contextlib.redirect_stdout(io.StringIO()):   # generate prints its stats line
                answer, history, out_info = handle.model.generate(verbose=True, **kwargs)
        except TypeError as exc:
            # First iteration ended the sequence -> prefill_time is None and the stats
            # f-string raises (modeling_locateanything.py:531). The ids were already decoded.
            if not _is_prefill_none_error(exc):
                raise
            if rec.last_ids is None:
                set_seed(seed)        # defensive: rerun without the stats line
                rec.last_ids = None
                with contextlib.redirect_stdout(io.StringIO()):
                    handle.model.generate(verbose=False, **kwargs)
            ids = list(rec.last_ids or [])
            answer = handle.tokenizer.decode(ids, skip_special_tokens=False)
            history = [("mtp", answer)] if ids else []   # one terminal step, tagged like stock
        _sync(handle.device)
        t_gen = time.perf_counter() - t0

        ids = rec.last_ids
        if ids is None:   # cannot happen with the stock loop; keep a usable fallback
            ids = list(handle.tokenizer.encode(answer, add_special_tokens=False))
        stats = stats_from_history(list(history or []), out_info, gen.mode, answer)
        t_prefill = None
        if out_info:
            from la.history import parse_out_info
            pf = parse_out_info(out_info).get("prefill_time")
            t_prefill = float(pf) if isinstance(pf, (int, float)) else None
        elif ids:
            t_prefill = t_gen     # the single forward was the prefill
        ended = (bool(ids) and ids[-1] == IM_END) or answer.endswith(IM_END_TEXT) \
            or stats.ar_premature_stop
        return RawGeneration(new_token_ids=list(ids), text=answer,
                             terminated="im_end" if ended else "max_len", stats=stats,
                             t_generate_s=t_gen, t_prefill_s=t_prefill,
                             history=[(str(a), str(b)) for a, b in (history or [])])


def run_one(handle: ModelHandle, decoder: Decoder, image: "Image.Image", prompt: str,
            gen: GenParams, seed: Optional[int], short_side: Optional[int] = None,
            orig_wh: Optional[tuple[int, int]] = None
            ) -> tuple[PreparedInputs, RawGeneration, ParseResult]:
    """prepare -> decoder.generate -> parse_answer. The caller enters the decoder context.

    Bins are normalized, so they are mapped to pixels of `orig_wh` (the GT frame, for example
    sample.width/height when `la.data.images.load_image` clipped the image). Without it, the
    size of `image` as passed in is used, which is only right for an unclipped image.
    """
    inputs = prepare(handle, image, prompt, short_side=short_side)
    if orig_wh is not None:
        inputs.image_wh = (int(orig_wh[0]), int(orig_wh[1]))
    raw = decoder.generate(handle, inputs, gen, seed)
    return inputs, raw, parse_answer(raw.text, *inputs.image_wh)
