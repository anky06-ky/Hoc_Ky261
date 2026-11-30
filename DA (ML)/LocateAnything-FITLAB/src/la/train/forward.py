"""Training forward with NTP + MTP loss (training.md §4).

Bypasses the released `forward()` entry points, which cannot train (training.md §1.2):
frozen ViT + mlp1 under no_grad, masked_scatter into the token embeddings, then
`lm.model(inputs_embeds=..., position_ids=...)` in train mode, which builds the (patched)
block mask from the position-id drop. The loss is a chunked fp32 CE over supervised rows
only; each chunk is checkpointed, so full-vocab logits never exist for all rows at once.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from la import tokens as T

IGNORE = -100


@dataclass
class LossOut:
    loss: torch.Tensor
    ntp: float
    mtp: float
    mtp_by_offset: list[float]
    n_ntp: int
    n_mtp: int
    mtp_by_kind: dict[str, float] = field(default_factory=dict)


def _chunk_ce(h: torch.Tensor, weight: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h.to(weight.dtype), weight).float()
    return F.cross_entropy(logits, tgt, reduction="none")


def chunked_ce(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
               chunk: int = 512, use_checkpoint: bool = True) -> torch.Tensor:
    """Per-row CE of `hidden @ weight.T` (fp32) against `targets`, computed `chunk` rows at a time.

    hidden: [N, D]; weight: [V, D]; targets: [N] (no ignore rows). Returns [N] fp32.
    """
    if hidden.shape[0] == 0:
        return hidden.new_zeros(0, dtype=torch.float32)
    outs = []
    for s in range(0, hidden.shape[0], chunk):
        h, t = hidden[s:s + chunk], targets[s:s + chunk]
        if use_checkpoint and torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad):
            outs.append(checkpoint(_chunk_ce, h, weight, t, use_reentrant=False))
        else:
            outs.append(_chunk_ce(h, weight, t))
    return torch.cat(outs)


def reduce_losses(row_loss: torch.Tensor, rows: torch.Tensor, x0_len: int, mtp_weight: float = 1.0,
                  block_size: int = T.BLOCK_SIZE, block_starts: Optional[Sequence[int]] = None,
                  block_kinds: Optional[Sequence[str]] = None) -> LossOut:
    """NTP = mean over rows < x0_len, MTP = mean over rows >= x0_len; loss = ntp + w * mtp.

    A missing group contributes 0. Per-offset MTP losses use (row - x0_len) % block_size.
    """
    is_mtp = rows >= x0_len
    zero = row_loss.sum() * 0.0
    n_ntp, n_mtp = int((~is_mtp).sum()), int(is_mtp.sum())
    ntp = row_loss[~is_mtp].mean() if n_ntp else zero
    mtp = row_loss[is_mtp].mean() if n_mtp else zero
    by_off: list[float] = []
    by_kind: dict[str, float] = {}
    with torch.no_grad():
        off = (rows - x0_len) % block_size
        for j in range(block_size):
            sel = is_mtp & (off == j)
            by_off.append(float(row_loss[sel].mean()) if bool(sel.any()) else math.nan)
        if block_starts is not None and block_kinds is not None and n_mtp:
            starts = torch.as_tensor(list(block_starts), device=rows.device)
            blk = torch.bucketize(rows, starts, right=True) - 1
            acc: dict[str, list[torch.Tensor]] = {}
            for b, kind in enumerate(block_kinds):
                sel = is_mtp & (blk == b)
                if bool(sel.any()):
                    acc.setdefault(kind, []).append(row_loss[sel])
            by_kind = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
    loss = ntp + mtp_weight * mtp
    return LossOut(loss=loss, ntp=float(ntp.detach()), mtp=float(mtp.detach()), mtp_by_offset=by_off,
                   n_ntp=n_ntp, n_mtp=n_mtp, mtp_by_kind=by_kind)


def vision_embeds(handle: Any, pixel_values: torch.Tensor, image_grid_hws: Any) -> torch.Tensor:
    """ViT + mlp1 like generate() (modeling_locateanything.py:316-332), frozen, no grad."""
    model = handle.model
    lm_dtype = model.language_model.dtype
    pv = pixel_values.to(lm_dtype)
    if isinstance(image_grid_hws, np.ndarray):
        image_grid_hws = torch.from_numpy(image_grid_hws).to(pv.device, dtype=torch.int32)
    with torch.no_grad():
        vit = model.extract_feature(pv, image_grid_hws)
        vit = model.mlp1(torch.cat(vit, dim=0))
    return vit


def train_step_forward(handle: Any, peft_lm: Any, batch: dict, ce_chunk: int = 512,
                       mtp_weight: float = 1.0) -> LossOut:
    """One sample (bs=1). `batch` comes from la.train.dataset.to_batch.

    Required keys: input_ids, position_ids, targets ([1, L] long on device), x0_len (int),
    and either vit_embeds or pixel_values + image_grid_hws. Optional: block_starts, block_kinds.
    The LM must be in train mode (training mask); the caller handles autocast and backward.
    """
    lm = peft_lm.base_model.model                    # Qwen2ForCausalLM with LoRA layers
    if not lm.model.training:
        raise RuntimeError("language model must be in train mode (training mask path)")
    ids = batch["input_ids"]
    vit = batch.get("vit_embeds")
    if vit is None:
        vit = vision_embeds(handle, batch["pixel_values"], batch["image_grid_hws"])
    emb = lm.model.embed_tokens(ids)
    sel = ids == T.IMG_CONTEXT
    n_img = int(sel.sum())
    if n_img != vit.shape[0]:
        raise ValueError(f"{n_img} <IMG_CONTEXT> tokens but {vit.shape[0]} visual embeddings")
    emb = emb.masked_scatter(sel.unsqueeze(-1), vit.to(emb.dtype))
    out = lm.model(inputs_embeds=emb, position_ids=batch["position_ids"], use_cache=False,
                   return_dict=True)
    h = out.last_hidden_state[0]
    tgt = batch["targets"][0]
    rows = (tgt != IGNORE).nonzero().squeeze(1)
    row_loss = chunked_ce(h[rows], lm.lm_head.weight, tgt[rows], chunk=ce_chunk)
    return reduce_losses(row_loss, rows, int(batch["x0_len"]), mtp_weight=mtp_weight,
                         block_starts=batch.get("block_starts"), block_kinds=batch.get("block_kinds"))
