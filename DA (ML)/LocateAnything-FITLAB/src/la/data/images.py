"""Image I/O: header-only sizes, the per-dataset size cache, and model-safe image loading."""
from __future__ import annotations

import json
import logging
import math
import os
from typing import TYPE_CHECKING

from la.schemas import DatasetSample

if TYPE_CHECKING:
    from PIL import Image as _PILImage

log = logging.getLogger("la.data")

# image_processing_locateanything.py / preprocessor_config.json
PATCH_SIZE = 14
MERGE = 2
IN_TOKEN_LIMIT = 25600
POS_EMB_PATCHES = 512        # processor raises if any side has >= 512 patches
# Largest long side that stays below the limit after the processor's round-up to 28 px:
# 7140 = 255 * 28 -> 510 patches; 7141 rounds up to 7168 -> 512 patches.
MAX_SAFE_SIDE = (POS_EMB_PATCHES - 1) // MERGE * MERGE * PATCH_SIZE


def image_size(path: str) -> tuple[int, int]:
    """(W, H) from the file header. No EXIF transpose (the processor does none either)."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return int(w), int(h)


def exif_orientation(path: str) -> int:
    """EXIF orientation tag (1 = normal; 0 if absent). Used by check_data (SPEC R20)."""
    from PIL import Image
    with Image.open(path) as im:
        try:
            return int(im.getexif().get(0x0112, 0) or 0)
        except Exception:
            return 0


def _cache_path(name: str) -> str:
    from la.data.registry import get_info
    return os.path.join(get_info(name).root, "_cache", "sizes.json")


def size_cache(name: str) -> dict[str, tuple[int, int]]:
    """{sample_id: (W, H)} from $DATA_DIR/<root>/_cache/sizes.json; {} if absent."""
    p = _cache_path(name)
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    return {k: (int(v[0]), int(v[1])) for k, v in d.items()}


def write_size_cache(name: str, sizes: dict[str, tuple[int, int]]) -> str:
    """Merge `sizes` into the cache file (atomic replace). Returns the cache path."""
    p = _cache_path(name)
    merged = size_cache(name)
    merged.update({k: (int(v[0]), int(v[1])) for k, v in sizes.items()})
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({k: list(v) for k, v in sorted(merged.items())}, fh, ensure_ascii=False)
    os.replace(tmp, p)
    return p


def processor_input_size(w: int, h: int, in_token_limit: int = IN_TOKEN_LIMIT
                         ) -> tuple[int, int]:
    """Size the stock processor produces (`rescale`, image_processing_locateanything.py:46-71)."""
    p = PATCH_SIZE
    if (w // p) * (h // p) > in_token_limit:
        scale = math.sqrt(in_token_limit / ((w // p) * (h // p)))
        w, h = int(w * scale), int(h * scale)
    pad = MERGE * p
    return math.ceil(w / pad) * pad, math.ceil(h / pad) * pad


def exceeds_pos_emb(w: int, h: int, in_token_limit: int = IN_TOKEN_LIMIT) -> bool:
    """True if the processor would raise "Exceed pos emb" for a W x H input."""
    tw, th = processor_input_size(w, h, in_token_limit)
    return tw // PATCH_SIZE >= POS_EMB_PATCHES or th // PATCH_SIZE >= POS_EMB_PATCHES


def clip_scale(w: int, h: int, max_side: int = 7000,
               in_token_limit: int = IN_TOKEN_LIMIT) -> float:
    """Scale factor load_image applies (1.0 = untouched). max_side must be <= MAX_SAFE_SIDE."""
    if not 0 < max_side <= MAX_SAFE_SIDE:
        raise ValueError(f"max_side must be in 1..{MAX_SAFE_SIDE} (processor pos-emb limit): "
                         f"{max_side}")
    if not exceeds_pos_emb(w, h, in_token_limit):
        return 1.0
    return max_side / max(w, h)


def to_rgb(im: "_PILImage.Image") -> "_PILImage.Image":
    """Same as the processor's `to_rgb`: RGBA composited on white, everything else convert()."""
    from PIL import Image
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def load_image(sample: DatasetSample, max_side: int = 7000, *,
               in_token_limit: int = IN_TOKEN_LIMIT) -> "_PILImage.Image":
    """RGB image for the model. Clips the long side to `max_side` only when the stock
    processor would otherwise raise "Exceed pos emb" (any side >= 512 patches after its own
    token-limit rescale and round-up to 28 px). Normalised [0,1000] outputs are unaffected by
    the uniform scale, so predictions still map back with the original sample.width/height.
    """
    from PIL import Image
    with Image.open(sample.image_path) as raw:
        raw.load()
        im = to_rgb(raw)
    w, h = im.size
    s = clip_scale(w, h, max_side, in_token_limit)
    if s != 1.0:
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        log.warning("clipping %s/%s from %dx%d to %dx%d (processor pos-emb limit)",
                    sample.dataset, sample.sample_id, w, h, nw, nh)
        im = im.resize((nw, nh), Image.Resampling.BICUBIC)
        if exceeds_pos_emb(nw, nh, in_token_limit):
            raise RuntimeError(f"{sample.sample_id}: {nw}x{nh} still exceeds the pos-emb limit")
    return im
