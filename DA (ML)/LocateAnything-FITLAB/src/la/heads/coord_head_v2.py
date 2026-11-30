"""C3 v2: dependent coordinate head with cross-attention to the visual tokens.

Why (results/c3_ntp_vs_mtp.md): given the true prefix, the AR stream predicts y1..y2 with mean
|err| 20 bins vs 47 for the parallel block, but at x1 (no prefix) both are equal, and re-scoring
the MTP draft locally recovers nothing. The AR gain comes from conditioning the later
coordinates on the earlier ones THROUGH the backbone, which re-attends to the image. The v1 head
(coord_head.py) conditioned on the previous bins but had no image access. This head keeps v1's
contract and adds that access:

    logits_j = h_j @ W_coord^T                  frozen stock MTP logits (tied lm_head rows)
             + delta(u_j)                       zero-initialised: the head starts as stock fast
    u_j      = L x [causal self-attn over slots <= j
                    -> cross-attn to the projected visual tokens (+ 2D Fourier position)
                    -> FFN]
    slot token j = proj(h_j) + slot_pos_j + coord_mlp(Fourier(prefix_i), i < j ; Fourier(draft))
    cross-attn bias (per head, per slot): -a_jh |x_t - AX_j| - b_jh |y_t - AY_j| (in 100-bin
    units), anchors from the already-chosen coordinates and the stock draft (`anchors`), so the
    y1 step can scan the column at the chosen x1, the x2 step the row at the chosen y1, etc.

prefix = the coordinates the head conditions on: the GT bins when teacher-forced, its own
previous choices when free-running (decode) or under scheduled sampling (mix_prefix).
draft  = the stock argmax of each slot (a function of h only, so causal-safe).
Slot j never sees prefix_i for i >= j (masked in the coord features and anchors) nor h_i for
i > j (causal self-attention); tests/test_heads_v2.py checks both.

Batches are packed per image: h [S, M, 4, D] for M blocks of each of S samples, visual memory
[S, T, Dv] shared by the blocks of one sample (one image's tokens are projected once).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from la import tokens as T
from la.heads.coord_head import N_SLOTS, mask_below, sample_bins

GEO_SCALE = 100.0                  # anchor distance unit of the attention bias, in bins


@dataclass
class CoordHeadV2Cfg:
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 4
    n_freqs: int = 16               # Fourier frequencies per coordinate
    dropout: float = 0.1
    offset_weight: float = 1.0      # sub-bin offset SmoothL1 weight
    offset_beta: float = 0.05
    kl_weight: float = 0.5          # KL(stock || head) trust-region weight (see loss())
    label_sigma: float = 0.0        # > 0: Gaussian soft target over bins (annotation noise)
    geo_init: float = 0.0           # softplus^-1 of the initial anchor-bias slope


class Memory(NamedTuple):
    m: torch.Tensor                 # [S, T, d] projected visual tokens (+ position)
    xy: torch.Tensor                # [S, T, 2] token centres, bins
    valid: torch.Tensor             # [S, T] bool


def fourier(v: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """v [...] in bin units (0..1000) -> [..., 2F] sin/cos features."""
    ph = (v.float() / 1000.0).unsqueeze(-1) * freqs * (2 * math.pi)
    return torch.cat([ph.sin(), ph.cos()], dim=-1)


def anchors(prefix: torch.Tensor, draft: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention anchors per slot, [..., 4] each. Slot j only uses prefix[..., i] for i < j.
      x1: (draft x1, draft y-centre)      y1: (chosen x1, draft y1)
      x2: (draft x2, chosen y1)           y2: ((chosen x1 + chosen x2) / 2, draft y2)"""
    p, d = prefix.float(), draft.float()
    ax = torch.stack([d[..., 0], p[..., 0], d[..., 2], (p[..., 0] + p[..., 2]) / 2], dim=-1)
    ay = torch.stack([(d[..., 1] + d[..., 3]) / 2, d[..., 1], p[..., 1], d[..., 3]], dim=-1)
    return ax, ay


class _Layer(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.h = n_heads

    def forward(self, x: torch.Tensor, mem: torch.Tensor, bias: torch.Tensor,
                causal: torch.Tensor) -> torch.Tensor:
        """x [S, M, 4, d], mem [S, T, d], bias [S, H, M*4, T] (incl. -inf on padding)."""
        S, M, n, d = x.shape
        y = self.n1(x).reshape(S * M, n, d)
        a, _ = self.self_attn(y, y, y, attn_mask=causal[:n, :n], need_weights=False)
        x = x + self.drop(a).reshape(S, M, n, d)
        H, dh = self.h, d // self.h
        q = self.q(self.n2(x)).reshape(S, M * n, H, dh).transpose(1, 2)
        k = self.k(mem).reshape(S, -1, H, dh).transpose(1, 2)
        v = self.v(mem).reshape(S, -1, H, dh).transpose(1, 2)
        c = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.drop(self.o(c.transpose(1, 2).reshape(S, M, n, d)))
        return x + self.drop(self.ff(self.n3(x)))


class CoordHeadV2(nn.Module):
    def __init__(self, coord_weight: torch.Tensor, d_vis: int, cfg: Optional[CoordHeadV2Cfg] = None) -> None:
        """coord_weight [N_BINS, D]: lm_head rows <0>..<1000>; d_vis: width of the visual states."""
        super().__init__()
        cfg = cfg or CoordHeadV2Cfg()
        if coord_weight.dim() != 2 or coord_weight.shape[0] != T.N_BINS:
            raise ValueError(f"coord_weight must be [{T.N_BINS}, D], got {tuple(coord_weight.shape)}")
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.cfg = cfg
        d, D, Fq = cfg.d_model, coord_weight.shape[1], cfg.n_freqs
        self.register_buffer("w_coord", coord_weight.detach().clone(), persistent=False)
        freqs = torch.logspace(math.log10(0.5), math.log10(300.0), Fq)   # periods 2000 .. 3.3 bins
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(D, d)
        self.slot_pos = nn.Parameter(torch.zeros(N_SLOTS, d))
        self.coord_in = nn.Linear(2 * N_SLOTS * 2 * Fq + N_SLOTS, d)    # prefix + mask + draft
        self.mem_proj = nn.Sequential(nn.Linear(d_vis, d), nn.LayerNorm(d))
        self.mem_pos = nn.Linear(2 * 2 * Fq, d)
        self.layers = nn.ModuleList(_Layer(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers))
        self.geo = nn.Parameter(torch.full((2, N_SLOTS, cfg.n_heads), float(cfg.geo_init)))
        self.norm = nn.LayerNorm(d)
        self.delta = nn.Linear(d, T.N_BINS)
        self.bin_emb = nn.Embedding(T.N_BINS, d)
        self.off1 = nn.Linear(2 * d, d)
        self.off2 = nn.Linear(d, 1)
        nn.init.normal_(self.slot_pos, std=0.02)
        nn.init.normal_(self.bin_emb.weight, std=0.02)
        for lin in (self.delta, self.off2):          # start exactly at the stock marginals, offset 0
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        causal = torch.triu(torch.ones(N_SLOTS, N_SLOTS, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", causal, persistent=False)
        known = torch.tril(torch.ones(N_SLOTS, N_SLOTS), diagonal=-1)        # known[j, i] = i < j
        self.register_buffer("known", known, persistent=False)

    # --- pieces --------------------------------------------------------------------------

    def base_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Stock MTP coordinate logits: h [..., 4, D] -> [..., 4, N_BINS] fp32."""
        return h.float() @ self.w_coord.float().t()

    def memory(self, vis: torch.Tensor, xy: torch.Tensor, valid: torch.Tensor) -> Memory:
        """Project the visual states once per batch: vis [S, T, Dv], xy [S, T, 2], valid [S, T]."""
        if not bool(valid.any(-1).all()):
            raise ValueError("every sample needs at least one visual token")
        pos = fourier(xy, self.freqs).flatten(-2)                               # [S, T, 4F]
        m = self.mem_proj(vis.float()) + self.mem_pos(pos)
        return Memory(m, xy.float(), valid)

    def _slot_tokens(self, h: torch.Tensor, prefix: torch.Tensor, draft: torch.Tensor) -> torch.Tensor:
        known = self.known.to(h.device)                                         # [4 (j), 4 (i)]
        fp = fourier(prefix, self.freqs)                                        # [S, M, 4, 2F]
        fp = fp.unsqueeze(-3) * known.unsqueeze(-1)                             # [S, M, 4j, 4i, 2F]
        fd = fourier(draft, self.freqs).flatten(-2)                             # [S, M, 8F]
        feats = torch.cat([fp.flatten(-2), known.expand(*fp.shape[:-1]),
                           fd.unsqueeze(-2).expand(*fp.shape[:-3], N_SLOTS, fd.shape[-1])], dim=-1)
        return self.proj(h.float()) + self.slot_pos + self.coord_in(feats)

    def _bias(self, mem: Memory, prefix: torch.Tensor, draft: torch.Tensor) -> torch.Tensor:
        """[S, H, M*4, T]: anchor distance penalty, -inf on padded visual tokens."""
        S, M = prefix.shape[:2]
        ax, ay = anchors(prefix, draft)                                         # [S, M, 4]
        dx = (mem.xy[:, None, :, 0] - ax.reshape(S, -1, 1)).abs() / GEO_SCALE   # [S, Q, T]
        dy = (mem.xy[:, None, :, 1] - ay.reshape(S, -1, 1)).abs() / GEO_SCALE
        w = F.softplus(self.geo)                                                # [2, 4, H]
        wx = w[0].t().repeat(1, M)[None, :, :, None]                            # [1, H, Q, 1]
        wy = w[1].t().repeat(1, M)[None, :, :, None]
        bias = -(wx * dx[:, None] + wy * dy[:, None])
        return bias.masked_fill(~mem.valid[:, None, None, :], float("-inf"))

    def encode(self, h: torch.Tensor, mem: Memory, prefix: torch.Tensor,
               draft: Optional[torch.Tensor] = None) -> torch.Tensor:
        """u [S, M, 4, d]. h [S, M, 4, D], prefix [S, M, 4] (bins; slot j uses i < j only)."""
        if draft is None:
            draft = self.base_logits(h).argmax(-1)
        x = self._slot_tokens(h, prefix, draft)
        bias = self._bias(mem, prefix, draft)
        causal = self.causal.to(h.device)
        for layer in self.layers:
            x = layer(x, mem.m, bias, causal)
        return self.norm(x)

    def offsets(self, u: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
        z = torch.cat([u, self.bin_emb(bins.long())], dim=-1)
        return 0.5 * torch.tanh(self.off2(F.gelu(self.off1(z)))).squeeze(-1)

    def forward(self, h: torch.Tensor, mem: Memory, prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits [S, M, 4, N_BINS] conditioned on `prefix`, and u (for offsets)."""
        base = self.base_logits(h)
        u = self.encode(h, mem, prefix, base.argmax(-1))
        return base + self.delta(u), u

    def loss(self, h: torch.Tensor, mem: Memory, prefix: torch.Tensor, bins: torch.Tensor,
             cont: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """weight [S, M]: per-block weight (0 on padding), sums to 1 over the batch.

        CE(target) + kl_weight * KL(p_stock || p_head) + offset_weight * SmoothL1(offset).
        The KL is a trust region around the frozen stock distribution: where stock already puts
        its mass on the target the CE gradient is ~0 and the KL keeps the head at stock (v1's
        failure: moving near-correct blocks, results/c3_v1_diagnosis.md §3); where stock is far
        off, the CE outweighs it. Forward KL (stock first) only penalises dropping stock's
        modes, so the head may still ADD mass elsewhere (far blocks need that)."""
        logits, u = self(h, mem, prefix)
        logp = torch.log_softmax(logits, -1)
        tgt = bins.long()
        if self.cfg.label_sigma > 0:
            grid = torch.arange(T.N_BINS, device=h.device, dtype=torch.float32)
            q = torch.softmax(-0.5 * ((grid - tgt.unsqueeze(-1).float()) / self.cfg.label_sigma) ** 2, -1)
            ce = -(q * logp).sum(-1)
        else:
            ce = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)                # [S, M, 4]
        ps = torch.log_softmax(self.base_logits(h), -1)
        kl = (ps.exp() * (ps - logp)).sum(-1)
        off = self.offsets(u, tgt)
        reg = F.smooth_l1_loss(off, (cont.float() - tgt.float()).clamp(-0.5, 0.5),
                               beta=self.cfg.offset_beta, reduction="none")
        w = weight.unsqueeze(-1) / N_SLOTS
        ce_m, kl_m, reg_m = (w * ce).sum(), (w * kl).sum(), (w * reg).sum()
        total = ce_m + self.cfg.kl_weight * kl_m + self.cfg.offset_weight * reg_m
        return total, {"ce": float(ce_m.detach()), "kl": float(kl_m.detach()),
                       "offset": float(reg_m.detach())}

    # --- decoding --------------------------------------------------------------------------

    @torch.no_grad()
    def predict_tf(self, h: torch.Tensor, mem: Memory, bins: torch.Tensor) -> torch.Tensor:
        """Teacher-forced argmax of every slot given the GT prefix: [S, M, 4] long."""
        return self(h, mem, bins.long())[0].argmax(-1)

    @torch.no_grad()
    def decode(self, h: torch.Tensor, mem: Memory, temperature: float = 0.0, top_p: float = 1.0,
               ordered: bool = True, generator: Optional[torch.Generator] = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """Free-running within the block: x1 -> y1 -> x2 -> y2 on its own choices.
        Returns bins [S, M, 4] long and continuous bins [S, M, 4]."""
        base = self.base_logits(h)
        draft = base.argmax(-1)
        prefix = torch.zeros(draft.shape, dtype=torch.long, device=h.device)
        lead = draft.shape[:-1]
        for j in range(N_SLOTS):
            u = self.encode(h, mem, prefix, draft)
            logits = (base[..., j, :] + self.delta(u[..., j, :])).reshape(-1, T.N_BINS)
            if ordered and j >= 2:
                logits = mask_below(logits, prefix[..., j - 2].reshape(-1))
            prefix[..., j] = sample_bins(logits, temperature, top_p, generator).view(lead)
        u = self.encode(h, mem, prefix, draft)
        cont = (prefix.float() + self.offsets(u, prefix)).clamp(0.0, float(T.N_BINS - 1))
        return prefix, cont

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def mix_prefix(gt: torch.Tensor, own: torch.Tensor, p: float,
               generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Scheduled sampling, per block: with probability p the whole block's prefix is the
    head's own free-running choice, else the GT bins. gt, own [S, M, 4]."""
    if p <= 0:
        return gt
    r = torch.rand(gt.shape[:-1], generator=generator, device="cpu").to(gt.device)
    return torch.where((r < p).unsqueeze(-1), own.to(gt.dtype), gt)
