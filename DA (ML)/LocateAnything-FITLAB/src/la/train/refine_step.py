"""C3b training step: stock prefix cache, stock drafts, LoRA refinement pass (torch).

One sample (bs=1), three forwards of the language model, all on the inference attention
path (`Qwen2Model` with `training=False`, so modeling_qwen2.py:1331-1332 never builds the
training mask and gradient checkpointing stays off):

1. prefill  x0 = prompt + answer, adapter OFF, no grad, use_cache -> stock KV of x0
   (the same causal cache fast-mode decoding holds when it drafts a block).
2. drafts   (only if some block has mode `self`) the stock MTP windows [x0[a], M x 5] of the
   refine blocks against that cache, adapter OFF, no grad -> per-block stock coordinate draft.
3. refine   the windows [x0[a], <box>, d1..d4] against the same cache, adapter ON, with grad.

Passes 2 and 3 use an explicit 4-D mask: block rows see the x0 keys k < a (the copy of x0[a]
sits in slot 0, as in the inference window, mask_sdpa_utils.py:130-133) and their own block
(bidirectional). That is the training mask rule of `la.train.mask.block_mtp_mask`
(prefix k < position of the block start) and exactly what `la.decoding.refine` builds for
the decode-time window, so training and inference compute the same function.

The base model gets no gradient: x0 keys/values are constants, the LoRA delta exists only in
pass 3, so the backward runs over the refine rows only.
"""
from __future__ import annotations

import contextlib
import math
import random
from typing import Any, Iterator, Optional, Sequence

import torch
import torch.nn.functional as F

from la import tokens as T
from la.train.forward import IGNORE, LossOut, chunked_ce, vision_embeds
from la.train.refine import MODES, RefineBlock, RefineCfg, plan_refine, stage2_layout

BS = T.BLOCK_SIZE


def prefix_block_mask(anchors: Sequence[int], past_len: int, dtype: torch.dtype,
                      device: Any = "cpu", block_size: int = BS) -> torch.Tensor:
    """[1, 1, R*bs, past_len + R*bs] float mask, 1 = may attend, 0 = masked.

    Row block r (anchor a_r) sees cached keys k < a_r and its own block. Passed as a 4-D
    `attention_mask`, `_prepare_4d_causal_attention_mask` turns it into an additive mask
    (transformers modeling_attn_mask_utils.py:340-351).
    """
    R = len(anchors)
    q = R * block_size
    m = torch.zeros(q, past_len + q, dtype=dtype, device=device)
    for r, a in enumerate(anchors):
        if not 0 <= a <= past_len:
            raise ValueError(f"anchor {a} outside the cache (len {past_len})")
        rows = slice(r * block_size, (r + 1) * block_size)
        m[rows, :a] = 1
        m[rows, past_len + r * block_size: past_len + (r + 1) * block_size] = 1
    return m.view(1, 1, q, past_len + q)


@contextlib.contextmanager
def inference_path(qwen2_model: Any) -> Iterator[None]:
    """Run `Qwen2Model` on its inference mask path without touching submodule train flags."""
    prev = qwen2_model.training
    qwen2_model.training = False
    try:
        yield
    finally:
        qwen2_model.training = prev


def prefill_cache(lm: Any, x0_ids: torch.Tensor, vit: Optional[torch.Tensor],
                  switch: Any) -> Any:
    """Stock KV cache of x0 (adapter off, no grad). x0_ids: [1, L0]."""
    qm = lm.model
    pos = torch.arange(x0_ids.shape[1], device=x0_ids.device).unsqueeze(0)
    kw: dict[str, Any] = {}
    if vit is not None:
        kw = {"visual_features": vit, "image_token_index": T.IMG_CONTEXT}
    with torch.no_grad(), switch.enabled(False), inference_path(qm):
        out = qm(input_ids=x0_ids, position_ids=pos, use_cache=True, return_dict=True, **kw)
    return out.past_key_values


def window_hidden(lm: Any, ids: Sequence[int], pos: Sequence[int], anchors: Sequence[int],
                  past: Any, past_len: int, dtype: torch.dtype, device: Any) -> torch.Tensor:
    """Final hidden states [R*6, D] of R windows against the cached prefix."""
    qm = lm.model
    ids_t = torch.tensor([list(ids)], dtype=torch.long, device=device)
    pos_t = torch.tensor([list(pos)], dtype=torch.long, device=device)
    mask = prefix_block_mask(anchors, past_len, dtype, device)
    with inference_path(qm):
        out = qm(input_ids=ids_t, position_ids=pos_t, past_key_values=past, attention_mask=mask,
                 use_cache=True, return_dict=True)
    return out.last_hidden_state[0]


def coord_pick(logits: torch.Tensor, temperature: float = 0.0,
               generator: Optional[torch.Generator] = None) -> list[int]:
    """Coordinate bin per row of `logits` [N, V] (restricted to <0>..<1000>)."""
    lc = logits[:, T.COORD_START:T.COORD_END + 1].float()
    if temperature > 0:
        p = torch.softmax(lc / temperature, dim=-1)
        return torch.multinomial(p, 1, generator=generator).squeeze(1).tolist()
    return lc.argmax(-1).tolist()


def fill_self_drafts(lm: Any, blocks: Sequence[RefineBlock], x0: Sequence[int], past: Any,
                     past_len: int, dtype: torch.dtype, device: Any, switch: Any,
                     temperature: float, rng: random.Random) -> int:
    """Stock MTP drafts for the `self` blocks; returns how many blocks were filled."""
    todo = [b for b in blocks if b.mode == "self" and b.draft is None]
    if not todo:
        return 0
    ids, pos, _, anchors = stage2_layout(todo, x0, mtp=True)
    with torch.no_grad(), switch.enabled(False):
        h = window_hidden(lm, ids, pos, anchors, past, past_len, dtype, device)
        rows = torch.tensor([r * BS + j for r in range(len(todo)) for j in (1, 2, 3, 4)], device=device)
        logits = F.linear(h[rows].to(lm.lm_head.weight.dtype), lm.lm_head.weight)
        g = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63)) if temperature > 0 else None
        bins = coord_pick(logits.cpu(), temperature, g)
    for r, b in enumerate(todo):
        b.draft = tuple(bins[4 * r:4 * r + 4])      # type: ignore[assignment]
    return len(todo)


def _zero_loss(peft_lm: Any) -> torch.Tensor:
    p = next(p for p in peft_lm.parameters() if p.requires_grad)
    return p.sum() * 0.0


def refine_step_forward(handle: Any, peft_lm: Any, switch: Any, batch: dict, seq: Any,
                        cfg: RefineCfg, rng: random.Random, ce_chunk: int = 512) -> LossOut:
    """C3b loss of one sample. `seq` is the item's TrainSequence (x0 = input_ids[:x0_len]).

    Returns a LossOut whose `loss` is the mean CE over the supervised refine rows (ntp/mtp
    are nan), `mtp_by_offset` the refine CE per slot, plus an attribute `refine` with
    per-mode statistics (`refine_stats`).
    """
    lm = peft_lm.base_model.model
    x0 = list(seq.input_ids[:seq.x0_len])
    answer_start = seq.x0_len - seq.n_answer
    blocks = plan_refine(x0, answer_start, cfg, rng)
    nan6 = [math.nan] * BS
    if not blocks:
        out = LossOut(loss=_zero_loss(peft_lm), ntp=math.nan, mtp=math.nan, mtp_by_offset=nan6,
                      n_ntp=0, n_mtp=0)
        out.refine = {"n_blocks": 0}                       # type: ignore[attr-defined]
        return out
    device = batch["input_ids"].device
    dtype = lm.model.embed_tokens.weight.dtype
    vit = batch.get("vit_embeds")
    if vit is None and "pixel_values" in batch:
        vit = vision_embeds(handle, batch["pixel_values"], batch["image_grid_hws"])
    x0_ids = batch["input_ids"][:, :seq.x0_len]
    n_img = int((x0_ids == T.IMG_CONTEXT).sum())
    if vit is not None and n_img != vit.shape[0]:
        raise ValueError(f"{n_img} <IMG_CONTEXT> tokens but {vit.shape[0]} visual embeddings")
    past = prefill_cache(lm, x0_ids, vit, switch)
    L0 = seq.x0_len
    fill_self_drafts(lm, blocks, x0, past, L0, dtype, device, switch, cfg.self_temperature, rng)

    ids, pos, tgt, anchors = stage2_layout(blocks, x0, supervise=cfg.supervise)
    with switch.enabled(True):
        h = window_hidden(lm, ids, pos, anchors, past, L0, dtype, device)
    tgt_t = torch.tensor(tgt, dtype=torch.long, device=device)
    rows = (tgt_t != IGNORE).nonzero().squeeze(1)
    row_loss = chunked_ce(h[rows], lm.lm_head.weight, tgt_t[rows], chunk=ce_chunk)
    loss = row_loss.mean()
    with torch.no_grad():
        crow = torch.tensor([r * BS + j for r in range(len(blocks)) for j in (1, 2, 3, 4)], device=device)
        pred = coord_pick(F.linear(h[crow].detach().to(lm.lm_head.weight.dtype), lm.lm_head.weight))
        per_row = torch.full((len(tgt),), math.nan, dtype=torch.float32, device=device)
        per_row[rows] = row_loss.detach().float()
        stats = refine_stats(blocks, pred, per_row.view(len(blocks), BS).cpu().tolist())
    by_off = stats.pop("ce_by_slot")
    out = LossOut(loss=loss, ntp=math.nan, mtp=math.nan, mtp_by_offset=by_off, n_ntp=0,
                  n_mtp=int(rows.numel()))
    out.refine = stats                                     # type: ignore[attr-defined]
    return out


def refine_stats(blocks: Sequence[RefineBlock], pred_bins: Sequence[int],
                 ce_rows: Sequence[Sequence[float]]) -> dict:
    """Per-mode counts and rates of one sample (pure Python on CPU lists).

    pred_bins: 4 predicted bins per block (refine argmax); ce_rows: [R][6] CE (nan = unsupervised).
    fix = share of corrupted slots (draft != GT) the refine argmax sets to GT;
    keep = share of right slots (draft == GT) it keeps; exact = all 4 slots right.
    """
    st: dict[str, Any] = {"n_blocks": len(blocks)}
    slot_ce: list[list[float]] = [[] for _ in range(BS)]
    acc = {m: {"n": 0, "ce": [], "bad": 0, "fixed": 0, "good": 0, "kept": 0, "exact": 0, "draft_exact": 0}
           for m in MODES}
    for r, b in enumerate(blocks):
        a = acc[b.mode]
        a["n"] += 1
        p = pred_bins[4 * r:4 * r + 4]
        d = b.draft or b.gt
        for j in range(4):
            if d[j] != b.gt[j]:
                a["bad"] += 1
                a["fixed"] += int(p[j] == b.gt[j])
            else:
                a["good"] += 1
                a["kept"] += int(p[j] == b.gt[j])
        a["exact"] += int(tuple(p) == tuple(b.gt))
        a["draft_exact"] += int(tuple(d) == tuple(b.gt))
        for j, v in enumerate(ce_rows[r]):
            if not math.isnan(v):
                slot_ce[j].append(v)
                if 1 <= j <= 4:
                    a["ce"].append(v)
    st["ce_by_slot"] = [sum(v) / len(v) if v else math.nan for v in slot_ce]
    for m, a in acc.items():
        if not a["n"]:
            continue
        st[m] = {"n": a["n"], "ce": sum(a["ce"]) / len(a["ce"]) if a["ce"] else math.nan,
                 "n_bad": a["bad"], "n_good": a["good"], "fixed": a["fixed"], "kept": a["kept"],
                 "exact": a["exact"], "draft_exact": a["draft_exact"]}
    return st


def merge_refine_stats(stats: Sequence[dict]) -> dict:
    """Sum counts over samples; rates fix/keep/exact and mean coord CE per mode."""
    out: dict[str, Any] = {"n_blocks": sum(int(s.get("n_blocks", 0)) for s in stats)}
    for m in MODES:
        parts = [s[m] for s in stats if m in s]
        if not parts:
            continue
        n = sum(p["n"] for p in parts)
        bad = sum(p["n_bad"] for p in parts)
        good = sum(p["n_good"] for p in parts)
        ces = [(p["ce"], p["n"]) for p in parts if not math.isnan(p["ce"])]
        out[m] = {"n": n,
                  "ce": sum(c * k for c, k in ces) / sum(k for _, k in ces) if ces else None,
                  "fix_rate": sum(p["fixed"] for p in parts) / bad if bad else None,
                  "keep_rate": sum(p["kept"] for p in parts) / good if good else None,
                  "exact": sum(p["exact"] for p in parts) / n,
                  "draft_exact": sum(p["draft_exact"] for p in parts) / n}
    return out


__all__ = ["prefix_block_mask", "inference_path", "prefill_cache", "window_hidden", "coord_pick",
           "fill_self_drafts", "refine_step_forward", "refine_stats", "merge_refine_stats"]
