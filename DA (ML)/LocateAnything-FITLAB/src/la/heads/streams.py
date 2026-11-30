"""NTP (AR stream) vs MTP (parallel block) coordinate logits of the same box blocks.

One teacher-forced forward under the dual training mask (la.train.mask) gives both streams:
- MTP: block rows block_start+1..+4 (BoxBlock.row), which see the x0 prefix up to the
  block's anchor and the block's own <text_mask> tokens, never the GT coordinates.
- NTP: x0 rows BoxBlock.ntp_row..+3 (the row of <box>, then of x1, y1, x2), causal over x0.
  Slot j is conditioned on the GT coordinates 0..j-1 of the same box, so only slot x1 is a
  like-for-like comparison; y1..y2 give the AR stream its teacher-forced advantage.

Per stream and slot we keep, instead of 1001-way logits: the coordinate argmax, the log-prob
of the GT bin, a window of 2R+1 coordinate log-probs centred on the MTP argmax (same centre
for both streams, so NTP re-scoring of the MTP draft can be replayed offline) and, when the
full lm_head is given, the probability mass the full vocabulary puts on coordinate tokens.
All log-probs are log_softmax over the 1001 coordinate logits only (stock decode also picks
the top valid coordinate). Out-of-range window cells are -inf.
"""
from __future__ import annotations

from typing import Optional

import torch

from la import tokens as T

STREAMS = ("mtp", "ntp")
# Optional shard keys written by scripts/c3_extract.py --ntp-window R (R > 0).
STREAM_KEYS = tuple(f"{s}_{k}" for s in STREAMS for k in ("argmax", "win", "gt_lp")) \
    + tuple(f"{s}_coord_mass" for s in STREAMS)


def coord_window(logp: torch.Tensor, center: torch.Tensor, radius: int) -> torch.Tensor:
    """logp [n, 4, V] and center [n, 4] -> [n, 4, 2R+1] with cell r = logp at center - R + r,
    -inf where that bin is outside [0, V)."""
    V = logp.shape[-1]
    off = torch.arange(-radius, radius + 1, device=logp.device)
    idx = center.long().unsqueeze(-1) + off                                  # [n, 4, 2R+1]
    valid = (idx >= 0) & (idx < V)
    out = logp.gather(-1, idx.clamp(0, V - 1))
    return out.masked_fill(~valid, float("-inf"))


def _coord_mass(h: torch.Tensor, w_full: torch.Tensor, chunk: int) -> torch.Tensor:
    """h [m, D] -> softmax mass of the coordinate tokens over the full vocabulary, [m]."""
    out = []
    for i in range(0, h.shape[0], chunk):
        lg = (h[i:i + chunk] @ w_full.t()).float()
        lse = torch.logsumexp(lg, -1)
        lse_c = torch.logsumexp(lg[:, T.COORD_START:T.COORD_END + 1], -1)
        out.append((lse_c - lse).exp())
    return torch.cat(out) if out else h.new_zeros(0, dtype=torch.float32)


def stream_records(hid: torch.Tensor, w_coord: torch.Tensor, mtp_rows: torch.Tensor,
                   ntp_rows: torch.Tensor, bins: torch.Tensor, radius: int,
                   w_full: Optional[torch.Tensor] = None, chunk: int = 512) -> dict[str, torch.Tensor]:
    """hid [L, D] last hidden states of one sequence, w_coord [1001, D] (lm_head rows <0>..<1000>),
    mtp_rows / ntp_rows [n] the x1 row of each box block in each stream, bins [n, 4] GT bins.
    Returns CPU tensors keyed by STREAM_KEYS (the *_coord_mass keys only with w_full)."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    if bool((ntp_rows < 0).any()):
        raise ValueError("box blocks without NTP rows (sequence built without block anchors)")
    dev = hid.device
    ar = torch.arange(4, device=dev)
    rows = {"mtp": mtp_rows.to(dev).long(), "ntp": ntp_rows.to(dev).long()}
    gt = bins.to(dev).long()
    wc = w_coord.float()
    hs = {s: hid[r.unsqueeze(1) + ar] for s, r in rows.items()}            # [n, 4, D]
    logp = {s: torch.log_softmax(h.float() @ wc.t(), -1) for s, h in hs.items()}
    center = logp["mtp"].argmax(-1)
    out: dict[str, torch.Tensor] = {}
    for s in STREAMS:
        out[f"{s}_argmax"] = logp[s].argmax(-1).to(torch.int16).cpu()
        out[f"{s}_win"] = coord_window(logp[s], center, radius).to(torch.float16).cpu()
        out[f"{s}_gt_lp"] = logp[s].gather(-1, gt.unsqueeze(-1)).squeeze(-1).float().cpu()
        if w_full is not None:
            h = hs[s].reshape(-1, hs[s].shape[-1])
            out[f"{s}_coord_mass"] = _coord_mass(h, w_full, chunk).view(-1, 4).to(torch.float16).cpu()
    return out
