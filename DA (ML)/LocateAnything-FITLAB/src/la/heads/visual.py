"""Visual-token states for the C3 v2 head: layout, pooling, the vis_XXXXX.pt shard files.

Layout (read from the model's remote code, never modified):
- image_processing_locateanything.py `rescale`: the WHOLE image is resized (no padding, no
  crop) to multiples of 28 px (patch 14 x merge 2), after an optional down-scale to at most
  `in_token_limit` = 25600 patches; COCO additionally goes through our short-side 840 resize
  first (la.model.prepare). So the model input is a plain stretch of the original image.
- `patchify`: patches in row-major order over the (H/14, W/14) grid (image_grid_hws = [gh, gw]).
- modeling_vit.py `patch_merger`: 2x2 merge, output row-major over (gh/2, gw/2).
- The processor writes gh*gw/4 <IMG_CONTEXT> tokens and generate()/our forward fill them in
  that order (masked_scatter). So <IMG_CONTEXT> number i sits at row i // cols, col i % cols
  of a rows x cols = (gh/2) x (gw/2) grid, and its centre in the model's 0..1000 bin space
  (outputs are normalised by the original image size, which maps linearly onto the input) is
  x = 1000 (c + 0.5) / cols, y = 1000 (r + 0.5) / rows.

Shard files (scripts/c3_extract.py --visual-states): next to every shard_XXXXX.pt a
vis_XXXXX.pt with, for the shard's samples in the same order:
  vis [T, D] fp16 (final-norm LM hidden states of the image tokens, optionally P x P
  average-pooled on the grid) · offset [n + 1] int64 (sample i owns vis[offset[i]:offset[i+1]]) ·
  grid [n, 2] int32 (rows, cols after pooling) · src_grid [n, 2] int32 (merged-token grid before
  pooling) · pool int · keys [(dataset, sample_id)] (must equal the shard's samples).
"""
from __future__ import annotations

import math
import os
from typing import Any, Sequence

import torch
import torch.nn.functional as F

VIS_FORMAT = "la.c3_vis/1"
MERGE = 2                                  # patch_merger kernel (2 x 2)


def vis_name(index: int) -> str:
    return f"vis_{index:05d}.pt"


def token_grid(image_grid_hws: Any) -> tuple[int, int]:
    """(rows, cols) of the merged visual tokens of a single image; grid_hws [[gh, gw]]."""
    rows = [list(r) for r in image_grid_hws] if hasattr(image_grid_hws[0], "__len__") else [list(image_grid_hws)]
    if len(rows) != 1:
        raise ValueError(f"expected one image, got grids {rows}")
    g = [int(v) for v in rows[0]]
    if len(g) != 2 or g[0] % MERGE or g[1] % MERGE:
        raise ValueError(f"image grid {g} is not a single [gh, gw] divisible by {MERGE}")
    return g[0] // MERGE, g[1] // MERGE


def pooled_shape(rows: int, cols: int, pool: int) -> tuple[int, int]:
    return math.ceil(rows / pool), math.ceil(cols / pool)


def pool_grid(x: torch.Tensor, rows: int, cols: int, pool: int) -> torch.Tensor:
    """x [rows*cols, D] row-major -> [r'*c', D] with r' = ceil(rows/pool): mean over each
    pool x pool cell; edge cells average only their in-image tokens. pool=1 returns x."""
    if x.shape[0] != rows * cols:
        raise ValueError(f"{x.shape[0]} tokens for a {rows}x{cols} grid")
    if pool == 1:
        return x
    g = x.float().t().reshape(1, -1, rows, cols)
    out = F.avg_pool2d(g, pool, stride=pool, ceil_mode=True)   # divisor = in-image cells (pad 0)
    return out.reshape(x.shape[1], -1).t().to(x.dtype)


def token_centers(src_rows: int, src_cols: int, pool: int = 1) -> torch.Tensor:
    """[r'*c', 2] (x, y) centre of each (pooled) token in bin units 0..1000, row-major."""
    def axis(n: int) -> torch.Tensor:
        lo = torch.arange(0, n, pool, dtype=torch.float32)
        hi = torch.clamp(lo + pool, max=float(n))
        return 1000.0 * (lo + hi) / 2.0 / n
    ys, xs = axis(src_rows), axis(src_cols)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)


def gather_visual(hid: torch.Tensor, input_ids: torch.Tensor, image_token: int,
                  image_grid_hws: Any, pool: int = 1) -> dict:
    """Image-token rows of one sequence's last hidden states. hid [L, D], input_ids [L].
    Returns {"vis": [r'*c', D] fp16 CPU, "grid": (r', c'), "src_grid": (rows, cols)}."""
    rows, cols = token_grid(image_grid_hws)
    pos = (input_ids.reshape(-1) == image_token).nonzero().flatten()
    if pos.numel() != rows * cols:
        raise ValueError(f"{pos.numel()} image tokens for a {rows}x{cols} merged grid")
    if pos.numel() and int(pos[-1] - pos[0]) + 1 != pos.numel():
        raise ValueError("image tokens are not contiguous (more than one image?)")
    v = pool_grid(hid[pos], rows, cols, pool)
    return {"vis": v.to(torch.float16).cpu(), "grid": pooled_shape(rows, cols, pool),
            "src_grid": (rows, cols)}


def pack_vis(items: Sequence[dict], keys: Sequence[tuple[str, str]], pool: int) -> dict:
    """One vis_XXXXX.pt payload from gather_visual() results, in shard sample order."""
    if len(items) != len(keys):
        raise ValueError(f"{len(items)} visual records for {len(keys)} samples")
    sizes = [int(it["vis"].shape[0]) for it in items]
    for it, n in zip(items, sizes):
        if it["grid"][0] * it["grid"][1] != n:
            raise ValueError(f"grid {it['grid']} does not hold {n} tokens")
    offset = torch.zeros(len(items) + 1, dtype=torch.int64)
    if sizes:
        offset[1:] = torch.tensor(sizes, dtype=torch.int64).cumsum(0)
    vis = torch.cat([it["vis"] for it in items]) if items else torch.zeros(0, 0, dtype=torch.float16)
    return {"format": VIS_FORMAT, "vis": vis, "offset": offset,
            "grid": torch.tensor([list(it["grid"]) for it in items], dtype=torch.int32).reshape(-1, 2),
            "src_grid": torch.tensor([list(it["src_grid"]) for it in items], dtype=torch.int32).reshape(-1, 2),
            "pool": int(pool), "keys": [tuple(k) for k in keys]}


def write_vis(out: str, index: int, payload: dict) -> dict:
    """Atomic write of vis_{index:05d}.pt; returns the fields added to the shard's meta entry."""
    name = vis_name(index)
    tmp = os.path.join(out, name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, os.path.join(out, name))
    return {"vis_file": name, "n_vis_tokens": int(payload["vis"].shape[0])}


def check_vis(payload: dict, samples: Sequence[dict], where: str = "") -> None:
    """A vis file must belong to its shard: same samples, in the same order, consistent sizes."""
    if payload.get("format") != VIS_FORMAT:
        raise ValueError(f"{where}: vis format {payload.get('format')!r} != {VIS_FORMAT!r}")
    keys = [tuple(k) for k in payload["keys"]]
    want = [(s["dataset"], s["sample_id"]) for s in samples]
    if keys != want:
        raise ValueError(f"{where}: vis keys do not match the shard's samples")
    off, grid = payload["offset"], payload["grid"]
    if off.shape[0] != len(want) + 1 or int(off[-1]) != payload["vis"].shape[0]:
        raise ValueError(f"{where}: offsets do not cover the {payload['vis'].shape[0]} tokens")
    if not torch.equal(off[1:] - off[:-1], (grid[:, 0] * grid[:, 1]).long()):
        raise ValueError(f"{where}: per-sample token counts differ from the grids")


class VisualBank:
    """Visual states of all samples of a loaded split, indexed by the global sample index
    (shards concatenated in meta.json order, like c3_train.load_shards). The vis files stay
    separate (and may be memory-mapped), so loading never copies the whole bank."""

    def __init__(self, parts: Sequence[dict]) -> None:
        pools = {int(p["pool"]) for p in parts}
        if len(pools) > 1:
            raise ValueError(f"vis files mix pool sizes {sorted(pools)}")
        self.parts = list(parts)
        self.pool = pools.pop() if pools else 1
        self.index: list[tuple[int, int]] = [(pi, i) for pi, p in enumerate(self.parts)
                                             for i in range(int(p["grid"].shape[0]))]
        self._centers: dict[tuple[int, int], torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.index)

    @property
    def dim(self) -> int:
        return int(self.parts[0]["vis"].shape[1])

    def n_tokens(self, i: int) -> int:
        pi, li = self.index[i]
        off = self.parts[pi]["offset"]
        return int(off[li + 1] - off[li])

    def tokens(self, i: int) -> torch.Tensor:
        pi, li = self.index[i]
        p = self.parts[pi]
        return p["vis"][int(p["offset"][li]):int(p["offset"][li + 1])]

    def centers(self, i: int) -> torch.Tensor:
        pi, li = self.index[i]
        g = self.parts[pi]["src_grid"][li]
        key = (int(g[0]), int(g[1]))
        if key not in self._centers:
            self._centers[key] = token_centers(key[0], key[1], self.pool)
        return self._centers[key]

    def batch(self, idx: Sequence[int], device: Any = "cpu"
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Padded memory of samples `idx`: vis [S, T, D] fp16, xy [S, T, 2], valid [S, T] bool."""
        n = [self.n_tokens(i) for i in idx]
        T = max(n) if n else 0
        vis = torch.zeros(len(idx), T, self.dim, dtype=torch.float16)
        xy = torch.zeros(len(idx), T, 2)
        valid = torch.zeros(len(idx), T, dtype=torch.bool)
        for s, (i, m) in enumerate(zip(idx, n)):
            vis[s, :m] = self.tokens(i)
            xy[s, :m] = self.centers(i)
            valid[s, :m] = True
        return vis.to(device), xy.to(device), valid.to(device)
