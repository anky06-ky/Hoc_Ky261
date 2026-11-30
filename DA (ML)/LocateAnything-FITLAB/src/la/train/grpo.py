"""C1 Box-GRPO: group-relative policy optimization of the parallel (MTP) block policy.

Policy. One action = one decode block: the 6 tokens drafted from the MTP window
[anchor, <text_mask> x 5] in FAST mode. Rollouts (`rollout`) reuse the instrumented
decoder's loop state (`la.decoding.loop._Loop`: same prefill, positions and KV handling)
with LoRA active, under no_grad. `rollout_policy`:
- "sampled": the 6 tokens are the per-row samples `x0` of the remote `sample_tokens`
  (temperature / top-p), so the group has real diversity and log-probs are on-policy;
- "stock":   exactly what stock fast mode keeps (top-k box/ref decoding when the frame is
  valid, the sample otherwise); nearly deterministic, so groups often have zero variance.
Each block's tokens go through the remote `handle_pattern` like stock decoding.

Log-prob of a rollout. Rebuilt teacher-forced in ONE training forward
(`build_rollout_sequence`): x0 = prompt + rollout answer, then one 6-row MTP block per
decode block, anchored on the token the decoder had last appended, with the 6 drafted
tokens as targets. This is the layout of la.train.targets.build_sequence, but the blocks
follow the decoder's real block boundaries (which may straddle grammar units), and rows
whose token had no effect on the output are masked (`active_rows`). Log-probs use
log_softmax(logits / temperature) without top-p or repetition penalty (rollouts default
to repetition_penalty 1.0 to stay on-policy).

Advantages. A_seq = group-normalized sequence reward; A_box = box reward minus the mean
over all boxes of the group, divided by their std; block advantage = A_seq + beta_box *
mean(A_box of the boxes whose coordinate tokens the block emitted). Blocks without a box
(ref/text/None/end) get A_seq.

Loss. Clipped PPO objective per active block row + kl_beta * k3(ref || policy) with the
reference = LoRA disabled (the base model). Rows are averaged over the whole group (token
mean, DAPO style). With ppo_epochs = 1 the old log-prob is the detached current one (ratio
1, plain policy gradient); ppo_epochs > 1 re-uses the first pass as "old".

Everything above the "GPU driver" section is CPU-testable (tests/test_train_grpo.py).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import statistics
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import yaml

from la import tokens as T
from la.config import ModelCfg, PatchesCfg, build_dataclass, expand_env
from la.train.loop import (LoraCfg, OptimCfg, TrainDataCfg, TrainRuntimeCfg, _append_jsonl, _log,
                           _write_json)
from la.train.rewards import RewardCfg
from la.train.targets import IGNORE, TrainSequence

GRPO_METRICS_SCHEMA = "la.grpo_metrics/1"
_JOB_RE = re.compile(r"^[a-z0-9_]+$")


# --- config ----------------------------------------------------------------------------------

@dataclass
class GrpoAlgoCfg:
    group_size: int = 4                           # G rollouts per image
    rollout_policy: Literal["sampled", "stock"] = "sampled"
    temperature: float = 0.7
    top_p: Optional[float] = 0.9
    repetition_penalty: float = 1.0               # 1.0 keeps the update on-policy
    max_new_tokens: int = 4096
    beta_box: float = 1.0
    std_normalize: bool = True
    adv_eps: float = 1.0e-4
    clip: float = 0.2
    clip_high: Optional[float] = None             # None = clip
    kl_beta: float = 0.02                         # 0 disables the reference forward
    ppo_epochs: int = 1
    images_per_step: int = 4                      # gradient accumulation over images
    max_blocks_per_rollout: int = 96              # random subset (re-weighted) above this
    max_seq_len: int = 8192                       # rollouts whose training sequence is longer are skipped
    count_fallback: bool = True                   # stock hybrid trigger per rollout block


@dataclass
class GrpoEvalCfg:
    every_steps: int = 25                         # optimizer steps; 0 = only at the end
    at_start: bool = True                         # baseline eval before the first update
    gen_modes: tuple[str, ...] = ("fast", "hybrid")
    gen_greedy: bool = True
    gen_seeds: tuple[int, ...] = ()
    monitor_mode: str = "fast"                    # best adapter = max mean compat F1@mIoU of this mode


@dataclass
class GrpoCkptCfg:
    dir: str = "/var/tmp/${USER}/la/ckpt"
    every_steps: int = 25
    keep_last: int = 2


@dataclass
class GrpoTrainCfg:
    seed: int = 0
    epochs: int = 1
    lora: LoraCfg = field(default_factory=lambda: LoraCfg(dropout=0.0))
    optim: OptimCfg = field(default_factory=lambda: OptimCfg(lr=1.0e-5, warmup_frac=0.0, schedule="constant"))
    max_grad_norm: float = 1.0
    logprob_chunk: int = 512
    grad_checkpointing: bool = True
    amp: Literal["fp16", "off"] = "fp16"
    grpo: GrpoAlgoCfg = field(default_factory=GrpoAlgoCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    eval: GrpoEvalCfg = field(default_factory=GrpoEvalCfg)
    checkpoint: GrpoCkptCfg = field(default_factory=GrpoCkptCfg)
    resume: bool = True


def _grpo_model_default() -> ModelCfg:
    return ModelCfg(patches=PatchesCfg(slice_lm_head=False))


@dataclass
class GrpoConfig:
    job: str
    phase: str = "C1"
    model: ModelCfg = field(default_factory=_grpo_model_default)
    data: TrainDataCfg = field(default_factory=TrainDataCfg)
    train: GrpoTrainCfg = field(default_factory=GrpoTrainCfg)
    runtime: TrainRuntimeCfg = field(default_factory=TrainRuntimeCfg)


def grpo_config_from_dict(raw: Any) -> GrpoConfig:
    if not isinstance(raw, dict):
        raise ValueError("config: top level must be a mapping")
    raw = expand_env(raw)
    model_raw = raw.get("model") or {}
    if "patches" not in model_raw:
        raw = {**raw, "model": {**model_raw, "patches": {"slice_lm_head": False}}}
    cfg = build_dataclass(GrpoConfig, raw)
    validate_grpo(cfg)
    return cfg


def load_grpo_config(path: str) -> GrpoConfig:
    with open(path, "r", encoding="utf-8") as fh:
        return grpo_config_from_dict(yaml.safe_load(fh))


def validate_grpo(cfg: GrpoConfig) -> None:
    t, g, r = cfg.train, cfg.train.grpo, cfg.train.reward
    if not _JOB_RE.match(cfg.job):
        raise ValueError(f"job {cfg.job!r} must match [a-z0-9_]+")
    if cfg.phase != "C1":
        raise ValueError("phase must be C1 for a Box-GRPO config")
    if cfg.model.dir is None:
        cfg.model.dir = os.environ.get("LA_MODEL_DIR")
        if not cfg.model.dir:
            raise ValueError("model.dir is null and $LA_MODEL_DIR is unset")
    if cfg.model.dtype not in ("float16", "float32"):
        raise ValueError(f"model.dtype {cfg.model.dtype!r}: float16 or float32 (never bfloat16)")
    if t.amp == "fp16" and cfg.model.dtype != "float16":
        raise ValueError("train.amp fp16 needs model.dtype float16")
    if t.amp == "off" and cfg.model.dtype != "float32":
        raise ValueError("train.amp off means an fp32 base: set model.dtype float32")
    if cfg.model.adapter is not None:
        raise ValueError("model.adapter must be null (LoRA is attached fresh)")
    if g.group_size < 2:
        raise ValueError("train.grpo.group_size must be >= 2 (group-relative advantages)")
    if not g.temperature > 0:
        raise ValueError("train.grpo.temperature must be > 0 (rollouts are sampled)")
    if g.top_p is not None and not 0 < g.top_p <= 1:
        raise ValueError("train.grpo.top_p must be in (0, 1]")
    for name, v in (("ppo_epochs", g.ppo_epochs), ("images_per_step", g.images_per_step),
                    ("max_blocks_per_rollout", g.max_blocks_per_rollout),
                    ("max_new_tokens", g.max_new_tokens), ("max_seq_len", g.max_seq_len),
                    ("epochs", t.epochs), ("logprob_chunk", t.logprob_chunk),
                    ("checkpoint.every_steps", t.checkpoint.every_steps),
                    ("checkpoint.keep_last", t.checkpoint.keep_last)):
        if v < 1:
            raise ValueError(f"train.{name} must be >= 1")
    if g.ppo_epochs > 1 and g.images_per_step != 1:
        raise ValueError("train.grpo.ppo_epochs > 1 needs images_per_step 1")
    if not 0 < g.clip < 1 or (g.clip_high is not None and not g.clip_high > 0):
        raise ValueError("train.grpo.clip must be in (0, 1); clip_high > 0")
    if g.kl_beta < 0 or g.beta_box < 0 or g.adv_eps <= 0:
        raise ValueError("train.grpo: kl_beta >= 0, beta_box >= 0, adv_eps > 0")
    if not 0 < r.match_thr <= 1 or not 0 < r.dup_iou <= 1:
        raise ValueError("train.reward: match_thr and dup_iou in (0, 1]")
    for m in t.eval.gen_modes:
        if m not in ("fast", "hybrid", "slow"):
            raise ValueError(f"train.eval.gen_modes: {m!r}")
    if t.eval.every_steps < 0:
        raise ValueError("train.eval.every_steps must be >= 0")
    if t.eval.monitor_mode not in t.eval.gen_modes:
        raise ValueError("train.eval.monitor_mode must be one of gen_modes")
    if not (t.eval.gen_greedy or t.eval.gen_seeds):
        raise ValueError("train.eval needs gen_greedy or gen_seeds")
    if not t.optim.lr > 0 or not t.max_grad_norm > 0:
        raise ValueError("train.optim.lr > 0 and train.max_grad_norm > 0")
    if not cfg.data.datasets or not any(w > 0 for w in cfg.data.datasets.values()):
        raise ValueError("data.datasets needs at least one weight > 0")


def resolved_grpo_dict(cfg: GrpoConfig) -> dict:
    from la.train.loop import _plain
    return _plain(cfg)


# --- rollout records (pure) ------------------------------------------------------------------

@dataclass
class RolloutBlock:
    start: int                    # answer index of the first token this block appended
    n_kept: int                   # tokens appended (handle_pattern output)
    raw: list[int]                # the 6 drafted tokens (the action)
    btype: str                    # handle_pattern type
    active: int                   # rows 0..active-1 carry the action's effect
    behav_lp: list[float] = field(default_factory=list)  # rollout-time log p(raw) at temperature
    trigger: bool = False         # stock hybrid would fall back to AR on this window


@dataclass
class Rollout:
    answer_ids: list[int]
    blocks: list[RolloutBlock]
    terminated: str               # im_end | max_len
    t_s: float = 0.0

    def spans(self) -> list[tuple[int, int]]:
        return [(b.start, b.start + b.n_kept) for b in self.blocks]

    def n_active(self) -> int:
        return sum(b.active for b in self.blocks)


def active_rows(raw: Sequence[int], btype: str, n_kept: int) -> int:
    """How many leading rows of a 6-token draft influenced what was appended.

    im_end: row 0 (<null> or <|im_end|>); empty_box: rows 0-1 (`<box>None`, the rest is
    forced); coord_box: all 6 (fast keeps the raw block); point_box: rows 0-3;
    ref_object: the kept rows plus the <null> that cut the block (if any); error_box
    (hybrid only): kept rows plus the offending row.
    """
    n = len(raw)
    if btype == "im_end":
        return 1
    if btype == "empty_box":
        return 2
    if btype == "coord_box":
        return n
    if btype == "point_box":
        return min(4, n)
    if btype == "ref_object":
        for i, t in enumerate(raw):
            if int(t) == T.NULL:
                return min(n, i + 1)
        return n
    return min(n, n_kept + 1)


@dataclass
class RolloutSequence:
    seq: TrainSequence
    block_ids: list[int]          # rollout block index of each sequence block
    weight: float                 # n_blocks / len(block_ids) (subsampling correction)


def build_rollout_sequence(prompt_ids: Sequence[int], ro: Rollout, max_blocks: int,
                           rng: random.Random, block_size: int = T.BLOCK_SIZE) -> RolloutSequence:
    """Teacher-forced layout of one rollout (see module docstring).

    x0 rows are unsupervised (IGNORE). Block k: input [x0[a_k]] + <text_mask> x 5 at
    positions a_k..a_k+5 with a_k = prompt_len + start_k - 1; targets = raw tokens on the
    active rows, IGNORE elsewhere. Above `max_blocks`, a uniform random subset is kept.
    """
    P = len(prompt_ids)
    x0 = list(prompt_ids) + list(ro.answer_ids)
    L0 = len(x0)
    idx = list(range(len(ro.blocks)))
    if max_blocks >= 0 and len(idx) > max_blocks:
        idx = sorted(rng.sample(idx, max_blocks))
    input_ids, position_ids = list(x0), list(range(L0))
    targets = [IGNORE] * L0
    starts, anchors, kinds = [], [], []
    for k in idx:
        b = ro.blocks[k]
        if len(b.raw) != block_size:
            raise ValueError(f"block {k}: raw has {len(b.raw)} tokens, expected {block_size}")
        a = P + b.start - 1
        if not 0 <= a < L0:
            raise ValueError(f"block {k}: anchor {a} outside x0 (len {L0})")
        starts.append(len(input_ids))
        anchors.append(a)
        kinds.append(b.btype)
        input_ids += [x0[a]] + [T.TEXT_MASK] * (block_size - 1)
        position_ids += list(range(a, a + block_size))
        targets += [int(t) for t in b.raw[:b.active]] + [IGNORE] * (block_size - b.active)
    seq = TrainSequence(input_ids=input_ids, position_ids=position_ids, targets=targets, x0_len=L0,
                        block_starts=starts, n_answer=len(ro.answer_ids), block_anchors=anchors,
                        block_kinds=kinds)
    w = len(ro.blocks) / len(idx) if idx else 0.0
    return RolloutSequence(seq=seq, block_ids=idx, weight=w)


def supervised_rows(seq: TrainSequence) -> tuple[list[int], list[int]]:
    """(row index, sequence-block index) of every supervised MTP row, in order."""
    rows, blk = [], []
    for b, s in enumerate(seq.block_starts):
        for j in range(T.BLOCK_SIZE):
            if seq.targets[s + j] != IGNORE:
                rows.append(s + j)
                blk.append(b)
    return rows, blk


# --- advantages (pure) -----------------------------------------------------------------------

def group_normalize(x: Sequence[float], eps: float = 1e-4, std_normalize: bool = True) -> list[float]:
    """(x - mean) / (std + eps) with the population std; zeros for a constant group."""
    if not x:
        return []
    m = sum(x) / len(x)
    d = [v - m for v in x]
    if not std_normalize:
        return d
    sd = math.sqrt(sum(v * v for v in d) / len(d))
    if sd < 1e-12:
        return [0.0] * len(x)
    return [v / (sd + eps) for v in d]


def box_advantages(box_rewards: Sequence[Sequence[float]], eps: float = 1e-4,
                   std_normalize: bool = True) -> list[list[float]]:
    """Box rewards of all rollouts of a group, normalized over the group's boxes."""
    flat = [v for r in box_rewards for v in r]
    norm = group_normalize(flat, eps, std_normalize)
    out, k = [], 0
    for r in box_rewards:
        out.append(norm[k:k + len(r)])
        k += len(r)
    return out


def block_advantages(n_blocks: int, a_seq: float, box_blocks: Sequence[Sequence[int]],
                     a_box: Sequence[float], beta: float) -> list[float]:
    """Per decode block: a_seq + beta * mean(A_box of the boxes the block emitted)."""
    acc: list[list[float]] = [[] for _ in range(n_blocks)]
    for blocks, a in zip(box_blocks, a_box):
        for b in blocks:
            if 0 <= b < n_blocks:
                acc[b].append(a)
    return [a_seq + (beta * sum(v) / len(v) if v else 0.0) for v in acc]


def row_values(rs: RolloutSequence, per_block: Sequence[float]) -> list[float]:
    """Expand a per-rollout-block value onto the supervised rows of `rs.seq`."""
    _, blk = supervised_rows(rs.seq)
    return [float(per_block[rs.block_ids[b]]) for b in blk]


# --- torch parts (CPU-testable) --------------------------------------------------------------

def _chunk_logprob(h, weight, tgt, inv_t: float):
    import torch.nn.functional as F
    logits = F.linear(h.to(weight.dtype), weight).float() * inv_t
    return -F.cross_entropy(logits, tgt, reduction="none")


def row_logprobs(hidden_rows, weight, targets, chunk: int = 512, temperature: float = 1.0,
                 use_checkpoint: bool = True):
    """log softmax(hidden @ weight.T / temperature)[target], fp32, `chunk` rows at a time.

    hidden_rows: [N, D]; weight: [V, D]; targets: [N]. Each chunk is checkpointed when grad
    is on, so full-vocab logits exist for one chunk only (like la.train.forward.chunked_ce).
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    if hidden_rows.shape[0] == 0:
        return hidden_rows.new_zeros(0, dtype=torch.float32)
    inv_t = 1.0 / float(temperature)
    outs = []
    for s in range(0, hidden_rows.shape[0], chunk):
        h, t = hidden_rows[s:s + chunk], targets[s:s + chunk]
        if use_checkpoint and torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad):
            outs.append(checkpoint(_chunk_logprob, h, weight, t, inv_t, use_reentrant=False))
        else:
            outs.append(_chunk_logprob(h, weight, t, inv_t))
    return torch.cat(outs)


def block_logprobs(hidden, lm_head_weight, seq: TrainSequence, chunk: int = 512,
                   temperature: float = 1.0):
    """Sum of the supervised rows' log-probs per sequence block -> tensor [n_blocks] (fp32).

    hidden: [L, D] last hidden states of the sequence `seq`.
    """
    import torch
    rows, blk = supervised_rows(seq)
    dev = hidden.device
    n = len(seq.block_starts)
    if not rows:
        return torch.zeros(n, dtype=torch.float32, device=dev)
    r = torch.as_tensor(rows, device=dev)
    tgt = torch.as_tensor([seq.targets[i] for i in rows], device=dev)
    lp = row_logprobs(hidden[r], lm_head_weight, tgt, chunk=chunk, temperature=temperature)
    return torch.zeros(n, dtype=torch.float32, device=dev).index_add(0, torch.as_tensor(blk, device=dev), lp)


def ppo_loss(logp, old_logp, adv, weights, clip: float = 0.2, clip_high: Optional[float] = None,
             ref_logp=None, kl_beta: float = 0.0):
    """Weighted sum over rows of the clipped surrogate loss + kl_beta * k3 KL.

    pg_row = -min(r A, clip(r, 1 - clip, 1 + clip_high) A), r = exp(logp - old_logp);
    kl_row = exp(ref - logp) - (ref - logp) - 1 (k3, >= 0, unbiased for KL(policy || ref)
    under policy samples). Returns (loss, stats). The caller sets `weights` so the sum is
    the group token mean.
    """
    import torch
    ch = clip if clip_high is None else clip_high
    ratio = torch.exp(logp - old_logp)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 1.0 - clip, 1.0 + ch) * adv
    pg = -torch.minimum(s1, s2)
    loss_rows = pg
    kl = None
    if ref_logp is not None and kl_beta > 0:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1.0
        loss_rows = loss_rows + kl_beta * kl
    loss = (loss_rows * weights).sum()
    with torch.no_grad():
        clipped = ((ratio < 1.0 - clip) | (ratio > 1.0 + ch)).float()
        stats = {"clipfrac": float(clipped.mean()) if clipped.numel() else 0.0,
                 "ratio_mean": float(ratio.mean()) if ratio.numel() else 1.0,
                 "kl_mean": float(kl.mean()) if kl is not None and kl.numel() else 0.0,
                 "pg": float((pg * weights).sum())}
    return loss, stats


def hybrid_would_fallback(gen_utils: Any, window_logits, probs, x0, token_ids: dict,
                          keep_k: int = 4) -> bool:
    """Would stock HYBRID mode switch to AR on this MTP window (same probs, same sample x0)?

    Mirrors `sample_tokens` + `_sample_token_in_mtp` with generation_mode="hybrid": top-k box
    decoding (is_abnormal coords become 0 -> error_box), else top-k ref decoding, else the
    sample; then handle_pattern(..., "hybrid") == error_box. window_logits/probs: [6, V].
    """
    import torch
    box = gen_utils.decode_bbox_avg(window_logits, probs, token_ids, keep_k=keep_k, generation_mode="hybrid")
    toks = box
    if toks is None:
        ref = gen_utils.decode_ref(window_logits, probs, token_ids)
        toks = None if ref is None else torch.as_tensor(ref)
    if toks is None or bool((toks == 0).all()):
        toks = x0
    return gen_utils.handle_pattern(toks, token_ids, "hybrid")["type"] == "error_box"


def rollout(handle: Any, inputs: Any, gen: Any, policy: str = "sampled", lp_temperature: float = 0.7,
            count_fallback: bool = True) -> Rollout:
    """One fast-mode rollout recording each block's raw draft (see module docstring).

    `gen` is a GenParams with mode "fast". The caller sets the seed and the generation view
    (LoRA active, eval mode, lm_head window).
    """
    import torch
    import torch.nn.functional as F
    from la.decoding.loop import N_FUTURE, _Loop
    if gen.mode != "fast":
        raise ValueError("rollouts use fast mode (the parallel block policy)")
    if policy not in ("sampled", "stock"):
        raise ValueError(policy)
    t0 = time.time()
    with torch.no_grad():
        lp = _Loop(handle, inputs, gen, None)
        kw = dict(lp.kw, generation_mode="fast")
        gu = getattr(handle, "gen_utils_mod", None) or handle.modeling_mod
        keep_k = int(kw.get("keep_k_avg", 4))
        blocks: list[RolloutBlock] = []
        ended = False
        while lp.generated.size(1) < lp.total:
            out = lp.forward(True)
            lp.truncate_cache(out, lp.generated.shape[1])
            win = out.logits[:, -N_FUTURE:, :]
            probs, _, x0, box_avg = lp.sample_tokens(win, lp.generated, lp.token_ids, keep_k=5, **kw)
            if policy == "stock" and box_avg is not None and not bool((box_avg[0] == 0).all()):
                raw = box_avg[0]
            else:
                raw = x0[0]
            pat = lp.handle_pattern(raw, lp.token_ids, "fast")
            toks = [int(t) for t in pat["tokens"]]
            raw_l = [int(t) for t in raw.tolist()]
            lsm = F.log_softmax(win[0].float() / float(lp_temperature), dim=-1)
            behav = lsm.gather(-1, raw.view(-1, 1).to(lsm.device).long()).squeeze(-1).tolist()
            trig = False
            if count_fallback:
                trig = hybrid_would_fallback(gu, win[0], probs[0], x0[0], lp.token_ids, keep_k)
            blocks.append(RolloutBlock(start=lp.generated.size(1) - lp.seq_len, n_kept=len(toks), raw=raw_l,
                                       btype=pat["type"], active=active_rows(raw_l, pat["type"], len(toks)),
                                       behav_lp=[float(v) for v in behav], trigger=bool(trig)))
            lp.append(toks)
            if pat["type"] == "im_end":
                ended = True
                break
        ids = lp.new_ids()
    return Rollout(answer_ids=ids, blocks=blocks, terminated="im_end" if ended else "max_len",
                   t_s=time.time() - t0)


# --- held-out summary (pure) -----------------------------------------------------------------

def summarize_eval(metrics: dict) -> dict:
    """Per mode: mean compat F1@mIoU / F1@0.5 over groups, per dataset, fallback rate."""
    out: dict[str, Any] = {}
    by_mode: dict[str, list[dict]] = {}
    for g in metrics.get("groups", []):
        by_mode.setdefault(g.get("mode"), []).append(g)
    for mode, gs in by_mode.items():
        def mean(vals):
            vals = [float(v) for v in vals if v is not None]
            return statistics.fmean(vals) if vals else None
        ds: dict[str, list[float]] = {}
        for g in gs:
            v = (g.get("compat") or {}).get("f1_miou")
            if v is not None:
                ds.setdefault(g.get("dataset"), []).append(float(v))
        out[mode] = {"compat_f1_miou": mean((g.get("compat") or {}).get("f1_miou") for g in gs),
                     "compat_f1_50": mean((g.get("compat") or {}).get("f1_50") for g in gs),
                     "fallback_rate": mean((g.get("decode") or {}).get("fallback_rate") for g in gs),
                     "by_dataset": {k: statistics.fmean(v) for k, v in sorted(ds.items())},
                     "n_errors": sum(int(g.get("n_errors", 0)) for g in gs)}
    return out


# --- estimate (pure) -------------------------------------------------------------------------

def estimate(cfg: GrpoConfig, n_images: Optional[int] = None, s_rollout: Optional[float] = None,
             s_update: Optional[float] = None, s_per_gen: float = 15.0) -> dict:
    """Wall time / VRAM before launching (project rule: announce jobs > 30 min).

    Forward counts per image: G rollouts = G prefills + G * n_blocks incremental MTP
    forwards (no grad); update = G * ppo_epochs training forwards + backwards on
    prompt + answer + 6 * min(n_blocks, max_blocks) tokens, plus G reference forwards
    (no grad) when kl_beta > 0. Without measured values (grpo_smoke.json) it assumes
    4-12 s per fast rollout (dense documents, Turing, shared GPU) and 1.5-2.5 s per
    training forward+backward (training.md §7); a reference forward costs ~1/3 of that.
    """
    t, g = cfg.train, cfg.train.grpo
    n = n_images if n_images is not None else (cfg.data.max_train_samples or 7500)
    n = n * t.epochs
    ro = (s_rollout, s_rollout) if s_rollout else (4.0, 12.0)
    up = (s_update, s_update) if s_update else (1.5, 2.5)
    kl = 1.0 / 3.0 if g.kl_beta > 0 else 0.0
    per_img = [g.group_size * (r + g.ppo_epochs * u + kl * u) for r, u in zip(ro, up)]
    steps = math.ceil(n / g.images_per_step)
    n_evals = (steps // t.eval.every_steps if t.eval.every_steps else 0) + int(t.eval.at_start) + 1
    gens = n_evals * cfg.data.heldout_gen_subset * len(t.eval.gen_modes) * \
        (int(t.eval.gen_greedy) + len(t.eval.gen_seeds))
    hours = [(n * p + gens * s_per_gen) / 3600 for p in per_img]
    return {"n_images": n, "group_size": g.group_size, "optimizer_steps": steps,
            "s_per_image": {"low": round(per_img[0], 1), "high": round(per_img[1], 1)},
            "n_heldout_evals": n_evals, "heldout_generations": gens,
            "est_hours": {"low": round(hours[0], 1), "high": round(hours[1], 1)},
            "est_peak_vram_gb": 14.0 if g.max_seq_len > 4096 else 12.0,
            "assumptions": ("measured s/rollout and s/update from grpo_smoke.json" if s_rollout and s_update
                            else "4-12 s per fast rollout, 1.5-2.5 s per train fwd+bwd (unmeasured)")
                           + f"; {s_per_gen:.0f} s per held-out generation"}


# =============================================================================================
# GPU driver (not unit-tested; run --smoke first)
# =============================================================================================

def lm_hidden(handle: Any, peft_lm: Any, input_ids, position_ids, vit):
    """Last hidden states [L, D] of the training forward (la.train.forward.train_step_forward)."""
    lm = peft_lm.base_model.model
    if not lm.model.training:
        raise RuntimeError("language model must be in train mode (training mask path)")
    emb = lm.model.embed_tokens(input_ids)
    sel = input_ids == T.IMG_CONTEXT
    if int(sel.sum()) != vit.shape[0]:
        raise ValueError(f"{int(sel.sum())} <IMG_CONTEXT> tokens but {vit.shape[0]} visual embeddings")
    emb = emb.masked_scatter(sel.unsqueeze(-1), vit.to(emb.dtype))
    out = lm.model(inputs_embeds=emb, position_ids=position_ids, use_cache=False, return_dict=True)
    return out.last_hidden_state[0]


@dataclass
class ImageResult:
    log: dict
    n_rows: int
    updated: bool


class GrpoTrainer:
    """Loaded model + LoRA + optimizer for one Box-GRPO run (one seed)."""

    def __init__(self, cfg: GrpoConfig, run_dir: str) -> None:
        import torch
        from la.train.loop import _load_handle
        from la.train.lora import attach_lora, trainable_parameters
        from la.train.mask import install_training_mask
        self.cfg, self.run_dir = cfg, run_dir
        t = cfg.train
        torch.manual_seed(t.seed)
        self.handle = _load_handle(cfg)
        self.uninstall_mask = install_training_mask(self.handle)
        lc = t.lora
        self.peft_lm = attach_lora(self.handle, lc.r, lc.alpha, lc.dropout, lc.targets, t.seed, backend=lc.backend)
        lm = self.handle.model.language_model
        if t.grad_checkpointing:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.handle.model.eval()
        lm.train()
        self.amp = t.amp == "fp16"
        self.device = cfg.runtime.device
        self.device_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
        torch.backends.cuda.matmul.allow_tf32 = False
        self.params = [p for _, p in trainable_parameters(self.peft_lm)]
        self.opt = torch.optim.AdamW(self.params, lr=t.optim.lr, betas=tuple(t.optim.betas),
                                     eps=t.optim.eps, weight_decay=t.optim.weight_decay)
        self.scaler = torch.amp.GradScaler(self.device_type, enabled=self.amp)
        self.sched = None
        self.opt_step = 0

    def setup_schedule(self, total_steps: int) -> None:
        import torch
        from la.train.loop import lr_factor
        o = self.cfg.train.optim
        warm = int(o.warmup_frac * total_steps)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, total_steps, warm, o.schedule))

    def autocast(self):
        import torch
        return torch.autocast(self.device_type, dtype=torch.float16, enabled=self.amp)

    def gen_params(self) -> Any:
        from la.schemas import GenParams
        g = self.cfg.train.grpo
        return GenParams(mode="fast", temperature=g.temperature, top_p=g.top_p,
                         repetition_penalty=g.repetition_penalty, max_new_tokens=g.max_new_tokens)

    def prepare(self, sample: Any) -> Any:
        from la.data.images import load_image
        from la.model import prepare
        from la.prompts import build_prompt
        d = self.cfg.data
        prompt = build_prompt(sample.task, sample.categories, style=d.prompt_style)
        return prepare(self.handle, load_image(sample), prompt, short_side=d.short_side.get(sample.dataset))

    def rollouts(self, prep: Any, seed: int) -> list[Rollout]:
        from la.model import set_seed
        from la.train.dataset import stable_seed
        from la.train.lora import generation_view
        g = self.cfg.train.grpo
        out = []
        with generation_view(self.handle, self.peft_lm) as h:
            for k in range(g.group_size):
                set_seed(stable_seed("grpo", seed, k) % 2**31)
                out.append(rollout(h, prep, self.gen_params(), g.rollout_policy, g.temperature,
                                   g.count_fallback))
        return out

    def _row_tensors(self, rs: RolloutSequence):
        import torch
        s = rs.seq
        rows, _ = supervised_rows(s)
        dev = self.device
        return (torch.tensor([s.input_ids], dtype=torch.long, device=dev),
                torch.tensor([s.position_ids], dtype=torch.long, device=dev),
                torch.as_tensor(rows, dtype=torch.long, device=dev),
                torch.as_tensor([s.targets[i] for i in rows], dtype=torch.long, device=dev))

    def _logprobs(self, ids, pos, rows, tgt, vit):
        h = lm_hidden(self.handle, self.peft_lm, ids, pos, vit)
        w = self.peft_lm.base_model.model.lm_head.weight
        return row_logprobs(h[rows], w, tgt, chunk=self.cfg.train.logprob_chunk,
                            temperature=self.cfg.train.grpo.temperature)

    def process_image(self, sample: Any, seed: int, accum_div: int) -> ImageResult:
        """Rollouts, rewards, advantages and backward for one image (grads accumulate)."""
        import torch
        from la.train.forward import vision_embeds
        from la.train.lora import lora_disabled
        from la.train.rewards import compute_reward, extract_pred_boxes, gt_boxes_in_bins, summarize_kinds
        t, g = self.cfg.train, self.cfg.train.grpo
        t0 = time.time()
        prep = self.prepare(sample)
        prompt_ids = prep.input_ids[0].tolist()
        ros = self.rollouts(prep, seed)
        t_roll = time.time() - t0
        gt = gt_boxes_in_bins(sample)
        dec = lambda ids: self.handle.tokenizer.decode(list(ids), skip_special_tokens=False)  # noqa: E731
        rewards, parsed_all = [], []
        for ro in ros:
            parsed = extract_pred_boxes(ro.answer_ids, ro.spans(), dec)
            n_trig = sum(b.trigger for b in ro.blocks)
            rewards.append(compute_reward(parsed, gt, t.reward, sample.task, n_trig, len(ro.blocks)))
            parsed_all.append(parsed)
        a_seq = group_normalize([r.seq for r in rewards], g.adv_eps, g.std_normalize)
        a_box = box_advantages([r.box for r in rewards], g.adv_eps, g.std_normalize)
        blk_adv = [block_advantages(len(ro.blocks), a_seq[k], [b.blocks for b in parsed_all[k].boxes],
                                    a_box[k], g.beta_box) for k, ro in enumerate(ros)]
        log: dict[str, Any] = {
            "dataset": sample.dataset, "sample_id": sample.sample_id, "n_gt": len(gt),
            "seq_reward": [round(r.seq, 4) for r in rewards],
            "f1_miou": [round(r.f1["f1_miou"], 4) for r in rewards],
            "n_pred": [r.n_pred for r in rewards],
            "kinds": summarize_kinds([k for r in rewards for k in r.kinds]),
            "n_blocks": [len(ro.blocks) for ro in ros],
            "trigger_rate": [round(sum(b.trigger for b in ro.blocks) / max(1, len(ro.blocks)), 4) for ro in ros],
            "terminated": [ro.terminated for ro in ros], "t_rollout_s": round(t_roll, 2)}
        if all(abs(a) < 1e-12 for adv in blk_adv for a in adv):
            log.update(skipped="zero_advantage", t_image_s=round(time.time() - t0, 2))
            return ImageResult(log, 0, False)

        rng = random.Random(seed)
        seqs = [build_rollout_sequence(prompt_ids, ro, g.max_blocks_per_rollout, rng) for ro in ros]
        keep = [k for k, rs in enumerate(seqs) if len(rs.seq.input_ids) <= g.max_seq_len]
        log["n_too_long"] = len(seqs) - len(keep)
        denom = sum(ros[k].n_active() for k in keep)
        if not keep or denom == 0:
            log.update(skipped="too_long", t_image_s=round(time.time() - t0, 2))
            return ImageResult(log, 0, False)
        vit = vision_embeds(self.handle, prep.pixel_values, prep.image_grid_hws)
        stats_acc: dict[str, list[float]] = {"clipfrac": [], "kl_mean": [], "ratio_mean": [], "lp_mismatch": []}
        old_lp: dict[int, Any] = {}
        n_rows = 0
        for epoch in range(g.ppo_epochs):
            for k in keep:
                rs = seqs[k]
                ids, pos, rows, tgt = self._row_tensors(rs)
                adv = torch.tensor(row_values(rs, blk_adv[k]), dtype=torch.float32, device=self.device)
                wts = torch.full_like(adv, rs.weight / denom / accum_div)
                ref = None
                with self.autocast():
                    if g.kl_beta > 0:
                        with torch.no_grad(), lora_disabled(self.peft_lm):
                            ref = self._logprobs(ids, pos, rows, tgt, vit)
                    lp = self._logprobs(ids, pos, rows, tgt, vit)
                if epoch == 0:
                    old_lp[k] = lp.detach()
                    behav = [ros[k].blocks[rs.block_ids[b]].behav_lp[j]
                             for b, s in enumerate(rs.seq.block_starts) for j in range(T.BLOCK_SIZE)
                             if rs.seq.targets[s + j] != IGNORE]
                    if behav:
                        bt = torch.tensor(behav, dtype=torch.float32, device=lp.device)
                        stats_acc["lp_mismatch"].append(float((lp.detach() - bt).abs().mean()))
                loss, st = ppo_loss(lp, old_lp[k], adv, wts, g.clip, g.clip_high, ref, g.kl_beta)
                self.scaler.scale(loss).backward()
                for key in ("clipfrac", "kl_mean", "ratio_mean"):
                    stats_acc[key].append(st[key])
                n_rows += int(rows.numel())
            if g.ppo_epochs > 1 and epoch < g.ppo_epochs - 1:
                log.setdefault("inner_steps", []).append(self.optimizer_step())
        log.update({k: (round(statistics.fmean(v), 5) if v else None) for k, v in stats_acc.items()})
        log.update(n_rows=n_rows, t_image_s=round(time.time() - t0, 2))
        return ImageResult(log, n_rows, True)

    def optimizer_step(self) -> dict:
        import torch
        t = self.cfg.train
        self.scaler.unscale_(self.opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.params, t.max_grad_norm))
        scale_before = float(self.scaler.get_scale()) if self.amp else 1.0
        self.scaler.step(self.opt)
        self.scaler.update()
        skipped = self.amp and float(self.scaler.get_scale()) < scale_before
        self.opt.zero_grad(set_to_none=True)
        lr = self.sched.get_last_lr()[0] if self.sched is not None else t.optim.lr
        if self.sched is not None:
            self.sched.step()
        self.opt_step += 1
        return {"opt_step": self.opt_step, "grad_norm": gnorm, "scale": scale_before,
                "skipped": bool(skipped), "lr": lr}

    def heldout_eval(self, samples: Sequence[Any], tag: str) -> dict:
        from la.config import RunSpec, VariantCfg
        from la.runner.eval import evaluate
        from la.schemas import GenParams
        from la.train.lora import generation_view
        ev, d = self.cfg.train.eval, self.cfg.data
        runs = []
        for mode in ev.gen_modes:
            if ev.gen_greedy:
                runs.append(RunSpec(mode=mode, variant="stock", seed=None, greedy=True, pass_idx=0,
                                    gen=GenParams(mode=mode, temperature=0.0)))
            for s in ev.gen_seeds:
                runs.append(RunSpec(mode=mode, variant="stock", seed=int(s), greedy=False, pass_idx=0,
                                    gen=GenParams(mode=mode)))
        out_dir = os.path.join(self.run_dir, "train", "heldout_eval", tag)
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir)
        with generation_view(self.handle, self.peft_lm) as h:
            metrics = evaluate(h, list(samples), runs, {"stock": VariantCfg()}, out_dir,
                               prompt_style=d.prompt_style, short_side=d.short_side, adapter=tag,
                               resume=False, min_free_vram_gb=0.0, wait_free_vram_max_min=0.0)
        return summarize_eval(metrics)

    def close(self) -> None:
        import gc
        import torch
        self.uninstall_mask()
        self.handle = None
        self.peft_lm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _empty_cache() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ckpt_dir(cfg: GrpoConfig, run_dir: str) -> str:
    from la.train.loop import _run_id
    return os.path.join(cfg.train.checkpoint.dir, _run_id(run_dir).replace("/", "__"), f"grpo_seed{cfg.train.seed}")


def train_grpo(cfg: GrpoConfig, run_dir: str, max_images: Optional[int] = None) -> dict:
    """Box-GRPO over the training pool (epochs x pool, images_per_step images per update).

    Logs train/grpo_log.jsonl (one row per image, plus one per optimizer step) and
    train/evals.jsonl; checkpoints (adapter + optimizer + position) to the ckpt dir;
    writes run_dir/metrics.json (la.grpo_metrics/1) and train/best_adapter (fp16).
    """
    import torch
    from la.train.dataset import epoch_order, pool_counts
    from la.train.loop import (_load_data, export_adapter_fp16, latest_checkpoint, load_checkpoint,
                               save_best, save_checkpoint)
    t, g = cfg.train, cfg.train.grpo
    data = _load_data(cfg)  # type: ignore[arg-type]
    order: list[tuple[str, str]] = []
    for ep in range(t.epochs):
        order += epoch_order(data.train_pool, t.seed, ep)
    if max_images is not None:
        order = order[:max_images]
    _write_json(os.path.join(run_dir, "train", "pool.json"),
                {"train_pool": pool_counts(data.train_pool), "n_train": len(data.train_pool),
                 "n_images_total": len(order), "heldout_gen": pool_counts(data.heldout_gen),
                 "weights": dict(cfg.data.datasets)})
    total_steps = math.ceil(len(order) / g.images_per_step) * g.ppo_epochs
    tr = GrpoTrainer(cfg, run_dir)
    tr.setup_schedule(total_steps)
    ckpt = _ckpt_dir(cfg, run_dir)
    if not t.resume:
        shutil.rmtree(ckpt, ignore_errors=True)
    os.makedirs(ckpt, exist_ok=True)
    pos, best, best_step = 0, None, None
    last = latest_checkpoint(ckpt) if t.resume else None
    if last:
        st = load_checkpoint(last, tr.peft_lm, tr.opt, tr.scaler, tr.sched)
        pos = int(st["extra"]["pos"])
        tr.opt_step = int(st["extra"]["opt_step"])
        best, best_step = st["extra"].get("best"), st["extra"].get("best_step")
        _log(f"resumed from {last}: image {pos}/{len(order)}, opt step {tr.opt_step}")
    log_path = os.path.join(run_dir, "train", "grpo_log.jsonl")
    ev_path = os.path.join(run_dir, "train", "evals.jsonl")
    held = [data.samples[k] for k in data.heldout_gen]
    mon = t.eval.monitor_mode

    def do_eval(tag: str) -> None:
        nonlocal best, best_step
        try:
            res = tr.heldout_eval(held, tag)
        except torch.cuda.OutOfMemoryError as e:
            _empty_cache()
            res = {"error": f"OutOfMemoryError: {str(e)[:300]}"}
        v = (res.get(mon) or {}).get("compat_f1_miou") if "error" not in res else None
        is_best = v is not None and (best is None or v > best)
        if is_best:
            best, best_step = v, tr.opt_step
            save_best(ckpt, tr.peft_lm, tr.opt_step, v)
        _append_jsonl(ev_path, {"tag": tag, "opt_step": tr.opt_step, "is_best": is_best, **res})
        _log(f"eval {tag}: {json.dumps(res, default=str)[:600]}")

    if pos == 0 and t.eval.at_start and held:
        do_eval("step0")
    t_start = time.time()
    while pos < len(order):
        group = order[pos:pos + g.images_per_step]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        n_upd = 0
        for j, key in enumerate(group):
            seed = t.seed * 1_000_003 + pos + j
            oom = ""
            try:
                res = tr.process_image(data.samples[key], seed, len(group))
            except torch.cuda.OutOfMemoryError as e:
                oom = str(e)[:200]
            if oom:                            # drop the whole accumulation group
                res = None
                tr.opt.zero_grad(set_to_none=True)
                _empty_cache()
                _append_jsonl(log_path, {"pos": pos + j, "dataset": key[0], "sample_id": key[1],
                                         "skipped": "oom", "error": oom})
                n_upd = 0
                break
            n_upd += int(res.updated)
            _append_jsonl(log_path, {"pos": pos + j, **res.log})
        if n_upd > 0:
            st = tr.optimizer_step()
            st["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
            _append_jsonl(log_path, {"pos": pos + len(group) - 1, "step": st})
        else:
            tr.opt.zero_grad(set_to_none=True)
            if tr.sched is not None:
                tr.sched.step()
            tr.opt_step += 1
        pos += len(group)
        el = time.time() - t_start
        _log(f"image {pos}/{len(order)} opt step {tr.opt_step} ({el / 60:.1f} min)")
        if t.eval.every_steps and tr.opt_step % t.eval.every_steps == 0 and held and pos < len(order):
            do_eval(f"step{tr.opt_step}")
        if tr.opt_step % t.checkpoint.every_steps == 0 or pos >= len(order):
            save_checkpoint(ckpt, tr.opt_step, tr.peft_lm, tr.opt, tr.scaler, tr.sched,
                            extra={"pos": pos, "opt_step": tr.opt_step, "best": best, "best_step": best_step},
                            keep_last=t.checkpoint.keep_last)
    if held:
        do_eval(f"final_step{tr.opt_step}")
    best_src = os.path.join(ckpt, "best")
    if not os.path.isdir(best_src):
        best_src = save_best(ckpt, tr.peft_lm, tr.opt_step, None)
    out = os.path.join(run_dir, "train", "best_adapter")
    shutil.rmtree(out, ignore_errors=True)
    export_adapter_fp16(best_src, out)
    metrics = {"schema": GRPO_METRICS_SCHEMA, "run_dir": run_dir, "n_images": len(order),
               "opt_steps": tr.opt_step, "monitor": f"{mon}.compat_f1_miou", "best": best,
               "best_step": best_step, "adapter_path": out}
    _write_json(os.path.join(run_dir, "metrics.json"), metrics)
    tr.close()
    return metrics


def smoke(cfg: GrpoConfig, run_dir: str, n_images: int = 2) -> dict:
    """A few GRPO images on the GPU: timings, peak VRAM, step-0 checks. Writes train/grpo_smoke.json.

    Checks: KL(policy || ref) ~ 0 and ratio == 1 at step 0 (LoRA B = 0); the teacher-forced
    log-probs match the rollout-time ones (`lp_mismatch`, mean |diff| per row; large values
    mean the block layout or the mask disagrees with decoding).
    """
    import torch
    from la.train.dataset import epoch_order
    from la.train.loop import _load_data
    data = _load_data(cfg)  # type: ignore[arg-type]
    tr = GrpoTrainer(cfg, run_dir)
    tr.setup_schedule(max(1, n_images))
    out: dict[str, Any] = {"n_images": n_images, "group_size": cfg.train.grpo.group_size, "images": []}
    try:
        for i, key in enumerate(epoch_order(data.train_pool, cfg.train.seed, 0)[:n_images]):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            res = tr.process_image(data.samples[key], 1000 + i, 1)
            t_img = time.time() - t0
            step = tr.optimizer_step() if res.updated else None
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rec = {**res.log, "step": step, "t_total_s": round(time.time() - t0, 2), "t_image_s": round(t_img, 2),
                   "peak_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None}
            out["images"].append(rec)
            _log(f"smoke image {i}: {json.dumps(rec, default=str)[:800]}")
        imgs = out["images"]
        G = cfg.train.grpo.group_size
        ro = [x["t_rollout_s"] / G for x in imgs if x.get("t_rollout_s")]
        up = [(x["t_image_s"] - x["t_rollout_s"]) / G for x in imgs if x.get("n_rows")]
        out["s_per_rollout"] = statistics.fmean(ro) if ro else None
        out["s_update_per_rollout"] = statistics.fmean(up) if up else None
        out["peak_mb_max"] = max((x["peak_mb"] or 0) for x in imgs) if imgs else None
        first = next((x for x in imgs if x.get("n_rows")), None)
        if first:
            out["step0_kl_mean"] = first.get("kl_mean")
            out["step0_ratio_mean"] = first.get("ratio_mean")
            out["step0_lp_mismatch"] = first.get("lp_mismatch")
    except Exception:
        out["error"] = traceback.format_exc()[-3000:]
        raise
    finally:
        _write_json(os.path.join(run_dir, "train", "grpo_smoke.json"), out)
        tr.close()
    return out
