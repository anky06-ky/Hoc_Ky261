"""Controlled decoding loop (inference) built on `la.decoding.loop._Loop` (not modified).

`ControlLoop` adds to `_Loop`:
- `draft_info`: one `sample_tokens` call on the 6 window rows with generation_mode="fast"
  (same RNG draws as the stock MTP step), then the stock hybrid decode of the SAME processed
  probs via the remote `decode_bbox_avg(..., generation_mode="hybrid")`, which is
  deterministic. So the fast draft, the stock hybrid draft and the stock trigger all come
  from one forward and one set of random draws.
- `ar_step`: one stock AR step.
- `verify_check`: the P3 accept/reject of one drafted slot against an exact AR row
  (`la.decoding.verify.decide`).

`run_controlled` executes a policy:
- ACCEPT appends the fast-mode draft (stock fast block).
- REDECODE, on a box frame, keeps the stock hybrid error prefix (or just `<box>` if the stock
  rule did not fire) and decodes AR until `</box>` with the stock hybrid AR rule (a token that
  is not a coordinate / none / `</box>` ends the answer). On any other block it decodes
  `len(draft)` tokens AR (slow-mode rule: `<|im_end|>` ends the answer).
  With the stock hybrid policy this loop is token-identical to stock hybrid, and with
  FixedPolicy("accept") to stock fast (tests/test_control_policy.py).
- VERIFY_k is pipelined exactly like `_verify_loop`: slot 0 is checked against the exact AR
  row of the last real token in the same forward; slots 1.. are checked in the next forward
  (whose window then drafts the next block). A rejection keeps the verified prefix, appends
  the AR correction and discards that forward's draft.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

from la import tokens as T
from la.control.actions import ActionSpec
from la.control.features import BlockFeatures, ContextTracker, block_features, draft_stats
from la.decoding.loop import N_FUTURE, _Loop
from la.control.params import VerifyParams
from la.decoding.verify import Slot, block_slots, decide, hist_key, should_check
from la.schemas import BlockCounts, DecodeStats

MAX_REDECODE_TOKENS = 64


def make_slots(tokens: list[int], btype: str, spec: ActionSpec, vp: VerifyParams) -> list[Slot]:
    """P3 slots of a draft; a fixed-k action sets k on every coordinate slot."""
    slots = block_slots(tokens, btype, vp.cfg())
    if spec.k is not None:
        for s in slots:
            if s.type == "coord":
                s.k = int(spec.k)
    return slots


class ControlLoop(_Loop):
    """`_Loop` plus the controller's draft / AR / verify helpers."""

    def __init__(self, handle: Any, inputs: Any, gen: Any, timing_out: Optional[dict],
                 vparams: Optional[VerifyParams] = None):
        super().__init__(handle, inputs, gen, timing_out)
        self.gu = handle.gen_utils_mod
        self.keep_k = int(self.kw.get("keep_k_avg", 4))
        self.max_new = int(self.kw.get("max_new_tokens", 2048))
        self.vparams = vparams or VerifyParams()
        self.vcfg = self.vparams.cfg()
        self.ctx = ContextTracker()

    # --- drafting --------------------------------------------------------------------------
    def draft_info(self, window_logits: Any):
        kw = dict(self.kw, generation_mode="fast")
        probs, _conf, x0, box_avg = self.sample_tokens(window_logits, self.generated,
                                                       self.token_ids, keep_k=5, **kw)
        is_empty = bool((box_avg[0] == 0).all())
        fast_new = x0[0] if is_empty else box_avg[0]
        hybrid_new = fast_new
        p0 = probs[0]
        fb = self.gu.decode_bbox_avg(p0, p0, self.token_ids, keep_k=self.keep_k,
                                     generation_mode="fast")
        box_coord_path = fb is not None and int(fb[1]) != T.NONE_WORD
        if fb is not None:
            hb = self.gu.decode_bbox_avg(p0, p0, self.token_ids, keep_k=self.keep_k,
                                         generation_mode="hybrid")
            hybrid_new = hb.to(fast_new.device)
        return draft_stats(window_logits, probs, fast_new, hybrid_new, box_coord_path,
                           self.handle_pattern, self.token_ids, self.keep_k)

    def features(self, draft: Any) -> BlockFeatures:
        n = self.generated.size(1) - self.seq_len
        self.ctx.sync(n, lambda s: self.generated[0, self.seq_len + s:].tolist())
        f = block_features(draft, self.ctx, self.max_new)
        self.ctx.n_blocks += 1
        return f

    # --- AR ----------------------------------------------------------------------------------
    def ar_step(self) -> int:
        """One stock AR step: forward the uncached tokens, sample from the last row, append."""
        outputs = self.forward(False)
        self.truncate_cache(outputs, self.generated.shape[1])
        _p, _c, x0, _ = self.sample_tokens(outputs.logits[:, -1:, :], self.generated,
                                           self.token_ids, **self.kw)
        tok = int(x0[0][0].item())
        self.append([tok])
        return tok

    def sample_row(self, row: Any) -> int:
        """Sample the next token from an exact AR row of the last real token (no forward)."""
        _p, _c, x0, _ = self.sample_tokens(row.unsqueeze(1), self.generated, self.token_ids,
                                           **self.kw)
        return int(x0[0][0].item())

    # --- verify ------------------------------------------------------------------------------
    def verify_check(self, slot: Slot, row: Any, ctx_len: int, vs: Any = None
                     ) -> tuple[bool, Optional[int]]:
        if not should_check(slot, self.vcfg):
            return True, None
        probs, _c, x0, _ = self.sample_tokens(row.unsqueeze(1), self.generated[:, :ctx_len],
                                              self.token_ids, **self.kw)
        d = decide(slot, probs[0, 0], int(x0[0][0].item()), self.vcfg, self.greedy)
        if vs is not None:
            vs.checked[slot.type] += 1
            if d.abs_err is not None:
                key = hist_key(d.abs_err)
                vs.coord_abs_err_hist[key] = vs.coord_abs_err_hist.get(key, 0) + 1
            if not d.accept:
                vs.rejected[slot.type] += 1
        return d.accept, d.correction


def redecode_plan(draft: Any) -> tuple[list[int], str, int]:
    """(prefix to append, AR rule 'box'|'generic', generic token budget) for REDECODE."""
    toks = draft.fast_tokens
    if toks and toks[0] == T.BOX_START:
        prefix = list(draft.hybrid_tokens) if draft.hybrid_type == "error_box" else [T.BOX_START]
        return prefix, "box", MAX_REDECODE_TOKENS
    return [], "generic", max(1, len(toks))


@dataclass
class ControlTrace:
    """Per-block decisions of one controlled generation (optional, for debugging/analysis)."""
    actions: list[str] = field(default_factory=list)
    block_types: list[str] = field(default_factory=list)
    features: list[Any] = field(default_factory=list)


def run_controlled(lp: ControlLoop, policy: Any, stats: DecodeStats,
                   trace: Optional[ControlTrace] = None, keep_features: bool = False) -> list[int]:
    from la.decoding.loop import new_verify_stats

    acts: tuple[ActionSpec, ...] = policy.actions
    vs = new_verify_stats()
    used_verify = False
    lp.history = None
    pending: list[Slot] = []
    pending_type: Optional[str] = None
    phase = "mtp"
    ar_rule, ar_left = "box", 0
    while True:
        L = lp.generated.size(1)
        if phase == "ar":
            if L >= lp.total:
                break
            tok = lp.ar_step()
            stats.n_ar_forward += 1
            stats.ar_tokens += 1
            lp.mark_prefill()
            ar_left -= 1
            if ar_rule == "box":
                if tok == T.BOX_END:
                    phase = "mtp"
                elif T.is_coord(tok) or tok == T.NONE_WORD:
                    if ar_left <= 0:
                        phase = "mtp"
                else:
                    stats.ar_premature_stop = tok != T.IM_END
                    break
            else:
                if tok == T.IM_END:
                    break
                if ar_left <= 0:
                    phase = "mtp"
            continue

        if pending and L > lp.total:                  # a verified draft overshot the cap
            trim = L - lp.total
            lp.generated = lp.generated[:, :lp.total]
            pending = pending[:max(0, len(pending) - trim)]
            L = lp.total
        if L >= lp.total and len(pending) <= 1:
            if pending_type is not None:
                stats.blocks[pending_type].accepted += 1
            break
        mtp = L < lp.total
        outputs = lp.forward(mtp)
        if mtp:
            stats.n_mtp_forward += 1
        else:
            stats.n_ar_forward += 1
        logits = outputs.logits
        tail = N_FUTURE if mtp else 0
        m = len(pending)
        if logits.shape[1] < max(m, 1) + tail:
            raise RuntimeError(f"controller needs {max(m, 1) + tail} logit rows, got "
                               f"{logits.shape[1]}; raise handle.lm_head_window")
        # pending verification (VERIFY action of the previous block)
        reject: Optional[tuple[int, int]] = None
        end_at: Optional[int] = None
        for i in range(1, m):
            ok, corr = lp.verify_check(pending[i], logits[:, -(tail + m - i + 1)], L - m + i, vs)
            if not ok:
                reject = (i, int(corr))
                break
            if int(lp.generated[0, L - m + i].item()) == T.IM_END:
                end_at = i
                break
        if end_at is not None:
            lp.generated = lp.generated[:, :L - m + end_at + 1]
            stats.blocks[pending_type].accepted += 1
            break
        if reject is not None:
            i, corr = reject
            keep = L - m + i
            lp.truncate_cache(outputs, keep)
            lp.generated = lp.generated[:, :keep]
            lp.append([corr])
            vs.corrections += 1
            stats.ar_tokens += 1
            pending, pending_type = [], None
            lp.mark_prefill()
            if corr == T.IM_END:
                break
            continue
        lp.truncate_cache(outputs, L)
        if pending_type is not None:
            stats.blocks[pending_type].accepted += 1
        pending, pending_type = [], None
        if not mtp:
            break

        draft = lp.draft_info(logits[:, -N_FUTURE:, :])
        feats = lp.features(draft)
        ai, _p = policy.act(feats)
        spec = acts[ai]
        akey = f"c7:{spec.name}"
        stats.blocks.setdefault(akey, BlockCounts()).drafted += 1
        btype = draft.fast_type
        block = stats.blocks.setdefault(btype, BlockCounts())
        block.drafted += 1
        if trace is not None:
            trace.actions.append(spec.name)
            trace.block_types.append(btype)
            if keep_features:
                trace.features.append(feats)
        toks = draft.fast_tokens
        if not toks:
            raise RuntimeError(f"empty draft block of type {btype}")

        if spec.kind == "accept":
            lp.append(toks)
            block.accepted += 1
            stats.blocks[akey].accepted += 1
            lp.mark_prefill()
            if btype == "im_end":
                break
            continue

        if spec.kind == "redecode":
            stats.switch_to_ar += 1
            prefix, ar_rule, ar_left = redecode_plan(draft)
            lp.mark_prefill()
            if prefix:
                lp.append(prefix)
                phase = "ar"
                continue
            # No prefix: the first token comes from the exact AR row of the last real token
            # of this forward (every real token is cached, so there is nothing to re-feed).
            tok = lp.sample_row(logits[:, -(N_FUTURE + 1)])
            lp.append([tok])
            stats.ar_tokens += 1
            ar_left -= 1
            if tok == T.IM_END:
                break
            if ar_left > 0:
                phase = "ar"
            continue

        # verify
        used_verify = True
        slots = make_slots(toks, btype, spec, lp.vparams)
        ok, corr = lp.verify_check(slots[0], logits[:, -(N_FUTURE + 1)], L, vs)
        if not ok:
            vs.first_slot_rejects += 1
            vs.corrections += 1
            stats.ar_tokens += 1
            lp.append([int(corr)])
            lp.mark_prefill()
            if int(corr) == T.IM_END:
                break
            continue
        lp.append(toks)
        lp.mark_prefill()
        if btype == "im_end" or toks[0] == T.IM_END:
            lp.generated = lp.generated[:, :L + 1]
            block.accepted += 1
            break
        if len(slots) == 1:
            block.accepted += 1
        else:
            pending, pending_type = slots, btype
    if used_verify:
        stats.verify = vs
    return lp.finish(stats)


__all__ = ["ControlLoop", "VerifyParams", "make_slots", "redecode_plan", "run_controlled",
           "ControlTrace", "MAX_REDECODE_TOKENS"]
