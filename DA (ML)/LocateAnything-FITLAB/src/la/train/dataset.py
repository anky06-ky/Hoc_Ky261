"""P4 training data: split pools, per-epoch order and sample -> batch conversion.

The pool and ordering helpers are pure Python (tested on CPU). `ItemBuilder` needs a loaded
ModelHandle (A) for the processor and tokenizer; torch is imported lazily there.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from la.schemas import DatasetSample
from la.train.targets import (EndStyle, TrainSequence, build_answer_segments, build_sequence,
                              encode_answer, split_units)


def stable_seed(*parts: object) -> int:
    """Process-independent seed (Python's hash() is salted per process)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def mixture_quotas(sizes: Mapping[str, int], weights: Mapping[str, float],
                   total: Optional[int]) -> dict[str, int]:
    """Per-dataset sample counts for a pool of `total` samples mixed by `weights`.

    `weights` are mixture proportions: quota_k = total * w_k / sum(w), capped at sizes[k];
    what a capped dataset cannot fill is redistributed over the others in proportion to
    their weights (water filling). Integer counts use the largest remainder. With
    `total=None` (or a total at least the sum of the sizes) every dataset with w > 0 is
    used in full. Datasets with w <= 0 or no samples get 0.
    """
    live = {k: int(sizes.get(k, 0)) for k, w in weights.items() if w > 0 and sizes.get(k, 0) > 0}
    out = {k: 0 for k in weights}
    avail = sum(live.values())
    if total is None or total >= avail:
        out.update(live)
        return out
    if total < 0:
        raise ValueError("total must be >= 0")
    share: dict[str, float] = {}
    left, open_ = float(total), dict(live)
    while open_:
        wsum = sum(weights[k] for k in open_)
        q = {k: left * weights[k] / wsum for k in open_}
        full = [k for k in open_ if q[k] >= open_[k]]
        if not full:
            share.update(q)
            break
        for k in full:
            share[k] = float(open_.pop(k))
            left -= share[k]
    alloc = {k: min(live[k], int(math.floor(v + 1e-9))) for k, v in share.items()}
    rest = total - sum(alloc.values())
    for k in sorted(share, key=lambda k: (-(share[k] - alloc[k]), k)):
        if rest <= 0:
            break
        if alloc[k] < live[k]:
            alloc[k] += 1
            rest -= 1
    out.update(alloc)
    return out


def build_train_pool(ids_by_dataset: Mapping[str, Sequence[str]], weights: Mapping[str, float],
                     max_total: Optional[int], seed: int) -> list[tuple[str, str]]:
    """Fixed training pool of (dataset, sample_id).

    `weights` (config `data.datasets`) are mixture proportions over a pool of `max_total`
    samples (see `mixture_quotas`); with `max_total=None` the whole train split of every
    dataset with w > 0 is used. Each dataset keeps its first ids by hash rank with `seed`,
    so the pool is deterministic and independent of the input order.
    """
    ranked = {k: sorted(set(ids_by_dataset.get(k, [])), key=lambda s: _rank(seed, s)) for k in weights}
    quotas = mixture_quotas({k: len(v) for k, v in ranked.items()}, weights, max_total)
    return [(k, s) for k in sorted(ranked) for s in sorted(ranked[k][:quotas[k]])]


def pool_counts(pool: Sequence[tuple[str, str]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, _ in pool:
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def epoch_order(pool: Sequence[tuple[str, str]], seed: int, epoch: int) -> list[tuple[str, str]]:
    order = sorted(pool)
    random.Random(stable_seed("order", seed, epoch)).shuffle(order)
    return order


def sample_rng(seed: int, epoch: int, dataset: str, sample_id: str) -> random.Random:
    """RNG for box order (random policy) and MTP anchor subsampling of one sample in one epoch."""
    return random.Random(stable_seed("sample", seed, epoch, dataset, sample_id))


def pick_gen_subset(ids_by_dataset: Mapping[str, Sequence[str]], n: int, seed: int) -> list[tuple[str, str]]:
    """n held-out ids for generation eval, round-robin over datasets in hash-rank order."""
    queues = {k: sorted(v, key=lambda s: _rank(seed, s)) for k, v in sorted(ids_by_dataset.items()) if v}
    out: list[tuple[str, str]] = []
    pos = {k: 0 for k in queues}
    while len(out) < n and any(pos[k] < len(queues[k]) for k in queues):
        for k in queues:
            if len(out) >= n:
                break
            if pos[k] < len(queues[k]):
                out.append((k, queues[k][pos[k]]))
                pos[k] += 1
    return out


@dataclass
class BuiltItem:
    sample: DatasetSample
    seq: TrainSequence
    answer_text: str
    prepared: Any                  # la.model.PreparedInputs (pixel values on device)


class ItemBuilder:
    """DatasetSample -> TrainSequence (+ prepared image) for one epoch/seed."""

    def __init__(self, handle: Any, *, prompt_style: str = "eval_code",
                 short_side: Optional[Mapping[str, int]] = None, max_seq_len: int = 8192,
                 max_blocks: int = 64, row_order_kw: Optional[Mapping[str, float]] = None,
                 end_style: EndStyle = "im_end") -> None:
        self.handle = handle
        self.prompt_style = prompt_style
        self.short_side = dict(short_side or {})
        self.max_seq_len = max_seq_len
        self.max_blocks = max_blocks
        self.row_order_kw = dict(row_order_kw or {})
        self.end_style = end_style


    def build(self, sample: DatasetSample, policy: str, rng: random.Random) -> Optional[BuiltItem]:
        """None when the sequence is longer than max_seq_len (the caller logs the drop)."""
        from la.data.images import load_image
        from la.model import prepare
        from la.prompts import build_prompt

        segs = build_answer_segments(sample, policy, rng, **self.row_order_kw)
        text = "".join(t for t, _ in segs)
        ans = encode_answer(self.handle.tokenizer, segs)
        units = split_units(ans)
        image = load_image(sample)
        prompt = build_prompt(sample.task, sample.categories, style=self.prompt_style)
        prep = prepare(self.handle, image, prompt, short_side=self.short_side.get(sample.dataset))
        prompt_ids = prep.input_ids[0].tolist()
        seq = build_sequence(prompt_ids, ans, units, self.max_blocks, rng, end_style=self.end_style)
        if len(seq.input_ids) > self.max_seq_len:
            return None
        return BuiltItem(sample=sample, seq=seq, answer_text=text, prepared=prep)


def to_batch(item: BuiltItem, device: str, vit_embeds: Any = None) -> dict:
    import torch
    s = item.seq
    b = {"input_ids": torch.tensor([s.input_ids], dtype=torch.long, device=device),
         "position_ids": torch.tensor([s.position_ids], dtype=torch.long, device=device),
         "targets": torch.tensor([s.targets], dtype=torch.long, device=device),
         "x0_len": s.x0_len, "block_starts": list(s.block_starts), "block_kinds": list(s.block_kinds or []),
         "dataset": item.sample.dataset, "sample_id": item.sample.sample_id}
    if vit_embeds is not None:
        b["vit_embeds"] = vit_embeds
    else:
        b["pixel_values"] = item.prepared.pixel_values
        b["image_grid_hws"] = item.prepared.image_grid_hws
    return b


class VitCache:
    """Optional on-disk cache of frozen ViT + mlp1 outputs (cache_vit_features: true)."""

    def __init__(self, root: str, key_extra: str) -> None:
        self.root = root
        self.key_extra = key_extra
        os.makedirs(root, exist_ok=True)

    def _path(self, dataset: str, sample_id: str) -> str:
        h = hashlib.sha256(f"{dataset}|{sample_id}|{self.key_extra}".encode("utf-8")).hexdigest()
        return os.path.join(self.root, h[:2], h + ".pt")

    def get_or_compute(self, item: BuiltItem, compute) -> Any:
        import torch
        p = self._path(item.sample.dataset, item.sample.sample_id)
        if os.path.exists(p):
            try:
                return torch.load(p, map_location=item.prepared.pixel_values.device)
            except Exception:
                pass
        v = compute()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        torch.save(v.detach().cpu(), tmp)
        os.replace(tmp, p)
        return v
