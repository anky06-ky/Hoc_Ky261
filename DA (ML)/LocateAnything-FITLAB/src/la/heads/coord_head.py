"""Intra-block dependency coordinate head (C3).

PBD fills the four coordinate slots of a box block in one forward, so the stock fast mode
samples them from independent marginals q(x1)q(y1)q(x2)q(y2). In grid layouts the next box
has several candidates and the marginals can mix them ("Frankenbox"). This head keeps the
single backbone forward but decodes the four slots sequentially:

    logits_j = h_j @ W_coord^T            (frozen: the model's own tied lm_head rows <0>..<1000>)
             + delta(u_j)                  (zero-initialised, so the head starts as stock fast)
    u_j      = causal transformer over [proj(h_i) + emb(prev bin_i) + pos_i]_{i<=j}
    offset_j = 0.5 * tanh(g(u_j, emb(bin_j)))   sub-bin refinement in bin units, [-0.5, 0.5]

h_j is the final-norm hidden state of block row j+1 (row 0 predicts <box>, rows 1..4 the
coordinates, see la.train.targets.block_candidates). The backbone stays frozen.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from la import tokens as T

N_SLOTS = 4                     # x1, y1, x2, y2
START = T.N_BINS                # extra embedding index for "no previous coordinate"


@dataclass
class CoordHeadCfg:
    d_model: int = 512
    n_layers: int = 2
    n_heads: int = 8
    dropout: float = 0.1
    offset_weight: float = 1.0      # weight of the sub-bin offset loss
    offset_beta: float = 0.05       # SmoothL1 beta, in bins


class CoordHead(nn.Module):
    def __init__(self, coord_weight: torch.Tensor, cfg: Optional[CoordHeadCfg] = None) -> None:
        """coord_weight: [N_BINS, D] rows of the (tied) lm_head for tokens <0>..<1000>."""
        super().__init__()
        cfg = cfg or CoordHeadCfg()
        if coord_weight.dim() != 2 or coord_weight.shape[0] != T.N_BINS:
            raise ValueError(f"coord_weight must be [{T.N_BINS}, D], got {tuple(coord_weight.shape)}")
        self.cfg = cfg
        d, D = cfg.d_model, coord_weight.shape[1]
        self.register_buffer("w_coord", coord_weight.detach().clone(), persistent=False)
        self.proj = nn.Linear(D, d)
        self.prev_emb = nn.Embedding(T.N_BINS + 1, d)
        self.pos = nn.Parameter(torch.zeros(N_SLOTS, d))
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.delta = nn.Linear(d, T.N_BINS)
        self.bin_emb = nn.Embedding(T.N_BINS, d)
        self.off1 = nn.Linear(2 * d, d)
        self.off2 = nn.Linear(d, 1)
        nn.init.normal_(self.prev_emb.weight, std=0.02)
        nn.init.normal_(self.bin_emb.weight, std=0.02)
        for lin in (self.delta, self.off2):        # start exactly at the stock marginals, offset 0
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        causal = torch.triu(torch.ones(N_SLOTS, N_SLOTS, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", causal, persistent=False)

    # --- pieces --------------------------------------------------------------------------

    def base_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Stock MTP coordinate logits restricted to the bin tokens: [B, 4, N_BINS] fp32."""
        return h.float() @ self.w_coord.float().t()

    def encode(self, h: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """u: [B, n, d] for the first n slots; prev[:, j] = bin of slot j-1 (START for j=0)."""
        n = h.shape[1]
        x = self.proj(h.float()) + self.prev_emb(prev) + self.pos[:n]
        u = self.blocks(x, mask=self.causal[:n, :n])
        return self.norm(u)

    def offsets(self, u: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
        z = torch.cat([u, self.bin_emb(bins)], dim=-1)
        return 0.5 * torch.tanh(self.off2(F.gelu(self.off1(z)))).squeeze(-1)

    @staticmethod
    def teacher_prev(bins: torch.Tensor) -> torch.Tensor:
        start = torch.full_like(bins[:, :1], START)
        return torch.cat([start, bins[:, :-1]], dim=1)

    def forward(self, h: torch.Tensor, bins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced: logits [B, 4, N_BINS] and offsets [B, 4] for the given bins."""
        u = self.encode(h, self.teacher_prev(bins))
        return self.base_logits(h) + self.delta(u), self.offsets(u, bins)

    def loss(self, h: torch.Tensor, bins: torch.Tensor, cont: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """CE on bins + SmoothL1 on the sub-bin offset (cont - bins, clamped to [-0.5, 0.5])."""
        logits, off = self(h, bins)
        ce = F.cross_entropy(logits.reshape(-1, T.N_BINS), bins.reshape(-1).long())
        tgt = (cont.float() - bins.float()).clamp(-0.5, 0.5)
        reg = F.smooth_l1_loss(off, tgt, beta=self.cfg.offset_beta)
        total = ce + self.cfg.offset_weight * reg
        return total, {"ce": float(ce.detach()), "offset": float(reg.detach())}

    # --- decoding --------------------------------------------------------------------------

    @torch.no_grad()
    def decode(self, h: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0,
               ordered: bool = True, generator: Optional[torch.Generator] = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequential x1 -> y1 -> x2 -> y2. Returns bins [B, 4] (long) and continuous bins [B, 4].

        ordered: forbid x2 < x1 and y2 < y1 (a box is never inverted).
        """
        B = h.shape[0]
        base = self.base_logits(h)
        prev = torch.full((B, N_SLOTS), START, dtype=torch.long, device=h.device)
        bins = torch.zeros((B, N_SLOTS), dtype=torch.long, device=h.device)
        for j in range(N_SLOTS):
            u = self.encode(h[:, :j + 1], prev[:, :j + 1])
            logits = base[:, j] + self.delta(u[:, j])
            if ordered and j >= 2:
                logits = mask_below(logits, bins[:, j - 2])
            bins[:, j] = sample_bins(logits, temperature, top_p, generator)
            if j + 1 < N_SLOTS:
                prev[:, j + 1] = bins[:, j]
        u = self.encode(h, prev)
        cont = (bins.float() + self.offsets(u, bins)).clamp(0.0, float(T.N_BINS - 1))
        return bins, cont

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def sample_bins(logits: torch.Tensor, temperature: float, top_p: float,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Greedy when temperature <= 0, else temperature + nucleus sampling. logits: [B, V]."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = probs.sort(-1, descending=True)
        keep = sp.cumsum(-1) - sp < top_p          # always keeps the top token
        sp = sp * keep
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def mask_below(logits: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    """-inf on every bin < lower (per row). With lower = x1 (y1) for the x2 (y2) slot, the
    box is never inverted. logits [B, V], lower [B]."""
    grid = torch.arange(logits.shape[-1], device=logits.device)
    return logits.masked_fill(grid.unsqueeze(0) < lower.unsqueeze(-1), float("-inf"))


def independent_decode(base_logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Stock-fast proxy: each slot from its own marginal. base_logits [B, 4, V] -> bins [B, 4]."""
    B, S, V = base_logits.shape
    return sample_bins(base_logits.reshape(B * S, V), temperature, top_p, generator).view(B, S)


def ordered_independent_decode(base_logits: torch.Tensor, temperature: float = 0.0,
                               top_p: float = 1.0, generator: Optional[torch.Generator] = None
                               ) -> torch.Tensor:
    """The stock marginals under the same x2 >= x1, y2 >= y1 rule as decode(ordered=True):
    the matched baseline that keeps the training-free ordering gain out of the head's credit.
    base_logits [B, 4, V] -> bins [B, 4]."""
    bins = torch.zeros(base_logits.shape[:2], dtype=torch.long, device=base_logits.device)
    for j in range(N_SLOTS):
        logits = base_logits[:, j]
        if j >= 2:
            logits = mask_below(logits, bins[:, j - 2])
        bins[:, j] = sample_bins(logits, temperature, top_p, generator)
    return bins


def coord_weight_from_model(handle) -> torch.Tensor:
    """Rows <0>..<1000> of the language model's (tied) lm_head."""
    w = handle.model.language_model.lm_head.weight
    return w[T.COORD_START:T.COORD_END + 1].detach()
