"""Offline counterfactual collection for C7 (GPU; runs through scripts/c7_collect.py).

Contextual bandit with a fixed prefix
-------------------------------------
At every MTP block the prefix (all tokens emitted so far) follows a BEHAVIOUR policy. For the
current block, the outcome of every action is computed from that same prefix:

- accept      the fast-mode draft; cost 1 forward (the drafting MTP forward).
- verify_k*   slot 0 is checked against the exact AR row of the last real token (same
              forward); slots 1.. against the rows of ONE extra AR-shaped "branch" forward over
              the drafted tokens, shared by every k. Outcome = verified prefix (+ the AR
              correction on a reject). Cost as the pipelined inference loop pays it: 1, plus 1
              if a slot >= 1 was rejected (that forward's own draft is lost).
- redecode    AR from the prefix (stock hybrid rule on box frames, `len(draft)` tokens
              otherwise); cost 1 + number of AR forwards.

Branches save and restore `generated` and the KV cache (`_Loop.pkv` is a tuple of sliced
tensors; forwards build new tensors, so restoring the saved tuple restores the prefix).
The behaviour action's outcome is then appended and the next MTP forward consumes it, so the
logged trajectory is exactly "behaviour policy with these outcomes".

What this is NOT: the outcomes of later blocks under a different earlier action. Offline
sequential learning (`la.control.learn`) replays per-block outcomes along the logged
prefixes, which is approximate. `behaviour: {kind: mlp, path: ...}` (optionally wrapped in
epsilon) collects on-policy data for a DAgger-style refresh.

Notes: sampled decoding gives ONE sample per action outcome; branch forwards consume torch
RNG, so a collection trajectory is not seed-identical to an eval run with the same seed
(greedy collection is). `cf_fraction < 1` computes the full counterfactual set only on a
random fraction of blocks (the rest log the behaviour action only, for IPS/DR).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from la import tokens as T
from la.control.actions import ActionSpec
from la.control.loop import (MAX_REDECODE_TOKENS, ControlLoop, VerifyParams, make_slots,
                             redecode_plan)
from la.decoding.loop import N_FUTURE, VERIFY_LM_HEAD_WINDOW, _sync

COLLECT_SCHEMA = "la.c7.episode/1"


@dataclass
class Outcome:
    tokens: list[int]
    cost: int                    # forwards attributable to this block in the inference loop
    terminal: bool               # the answer ends with this block
    rejected_at: Optional[int] = None   # verify: slot index of the first rejection
    n_ar: int = 0                # redecode: AR forwards

    def to_json(self) -> dict:
        return {"tokens": self.tokens, "cost": self.cost, "terminal": self.terminal,
                "rejected_at": self.rejected_at, "n_ar": self.n_ar}


class CounterfactualLoop(ControlLoop):
    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self.n_branch_forwards = 0

    # --- branch state ------------------------------------------------------------------------
    def _save(self) -> tuple:
        return (self.generated, self.pkv)

    def _restore(self, st: tuple) -> None:
        self.generated, self.pkv = st

    def _fwd(self, mtp: bool) -> Any:
        self.n_branch_forwards += 1
        return self.forward(mtp)

    # --- outcomes ------------------------------------------------------------------------------
    def outcome_accept(self, draft: Any) -> Outcome:
        toks = list(draft.fast_tokens)
        return Outcome(toks, 1, draft.fast_type == "im_end")

    def outcome_redecode(self, draft: Any, row0: Any) -> Outcome:
        st = self._save()
        prefix, rule, budget = redecode_plan(draft)
        L0 = self.generated.size(1)
        out = list(prefix)
        n_ar, n_tok, terminal = 0, 0, False
        try:
            if prefix:
                self.append(prefix)
            else:                                # first token from the exact row (no forward)
                tok = self.sample_row(row0)
                self.append([tok])
                out.append(tok)
                n_tok = 1
                terminal = tok == T.IM_END
            while (not terminal and self.generated.size(1) < self.total
                   and n_ar + n_tok < budget):
                outputs = self._fwd(False)
                self.truncate_cache(outputs, self.generated.shape[1])
                _p, _c, x0, _ = self.sample_tokens(outputs.logits[:, -1:, :], self.generated,
                                                   self.token_ids, **self.kw)
                tok = int(x0[0][0].item())
                self.append([tok])
                out.append(tok)
                n_ar += 1
                if rule == "box":
                    if tok == T.BOX_END:
                        break
                    if not (T.is_coord(tok) or tok == T.NONE_WORD):
                        terminal = True          # stock hybrid AR rule: the answer ends
                        break
                elif tok == T.IM_END:
                    terminal = True
                    break
            if self.generated.size(1) >= self.total and not terminal:
                terminal = True                  # hit the length cap
        finally:
            self._restore(st)
        assert self.generated.size(1) == L0
        return Outcome(out, 1 + n_ar, terminal, n_ar=n_ar)

    def outcomes_verify(self, draft: Any, specs: list[ActionSpec], row0: Any, L: int
                        ) -> dict[str, Outcome]:
        """All VERIFY actions from one branch forward (computed lazily, only if needed)."""
        toks = list(draft.fast_tokens)
        btype = draft.fast_type
        res: dict[str, Outcome] = {}
        branch: dict[str, Any] = {}

        def rows():
            if "logits" not in branch:
                st = self._save()
                self.append(toks)
                outputs = self._fwd(False)
                n = len(toks)
                lg = outputs.logits
                if lg.shape[1] < n:
                    self._restore(st)
                    raise RuntimeError(f"branch verify needs {n} rows, got {lg.shape[1]}; "
                                       f"raise handle.lm_head_window")
                branch["logits"] = lg[:, -n:, :]
                branch["generated"] = self.generated
                self._restore(st)
            return branch["logits"]

        for spec in specs:
            slots = make_slots(toks, btype, spec, self.vparams)
            ok, corr = self.verify_check(slots[0], row0, L)
            if not ok:
                res[spec.name] = Outcome([int(corr)], 1, int(corr) == T.IM_END, rejected_at=0)
                continue
            if btype == "im_end" or toks[0] == T.IM_END:
                res[spec.name] = Outcome([T.IM_END], 1, True)
                continue
            if len(slots) == 1:
                res[spec.name] = Outcome(toks, 1, False)
                continue
            lg = rows()
            saved = self.generated
            self.generated = branch["generated"]          # penalty context = prefix + draft
            try:
                out: Optional[Outcome] = None
                for i in range(1, len(slots)):
                    ok, corr = self.verify_check(slots[i], lg[:, i - 1], L + i)
                    if not ok:
                        c = int(corr)
                        out = Outcome(toks[:i] + [c], 2, c == T.IM_END, rejected_at=i)
                        break
                    if toks[i] == T.IM_END:
                        out = Outcome(toks[:i + 1], 1, True)
                        break
                if out is None:
                    out = Outcome(toks, 1, False)
            finally:
                self.generated = saved
            res[spec.name] = out
        return res


@dataclass
class EpisodeLog:
    meta: dict
    blocks: list[dict] = field(default_factory=list)
    final_tokens: list[int] = field(default_factory=list)
    final_text: str = ""
    terminated: str = "max_len"
    n_forward_main: int = 0
    n_forward_branch: int = 0
    t_s: float = 0.0

    def to_json(self) -> dict:
        return {"schema": COLLECT_SCHEMA, "meta": self.meta, "blocks": self.blocks,
                "final_tokens": self.final_tokens, "final_text": self.final_text,
                "terminated": self.terminated, "n_forward_main": self.n_forward_main,
                "n_forward_branch": self.n_forward_branch, "t_s": self.t_s}


def collect_episode(handle: Any, inputs: Any, gen: Any, behaviour: Any, *,
                    vparams: Optional[VerifyParams] = None, cf_fraction: float = 1.0,
                    rng: Optional[np.random.Generator] = None, decode: Any = None,
                    meta: Optional[dict] = None, store_features: bool = True) -> EpisodeLog:
    """One image. `behaviour`: a Policy over the collection action set. The caller seeds torch
    (la.model.set_seed) and raises `handle.lm_head_window` to >= VERIFY_LM_HEAD_WINDOW.
    `decode(ids) -> str` (the tokenizer) is used to store per-outcome text for offline
    scoring; it defaults to `handle.tokenizer.decode`."""
    if gen.mode not in ("fast", "hybrid"):
        raise ValueError("collection drafts with MTP: mode must be fast or hybrid")
    if handle.lm_head_window is not None and handle.lm_head_window < VERIFY_LM_HEAD_WINDOW:
        raise ValueError(f"set handle.lm_head_window >= {VERIFY_LM_HEAD_WINDOW} for collection")
    rng = rng or np.random.default_rng(0)
    if decode is None:
        def decode(ids):  # noqa: E306
            return handle.tokenizer.decode(ids, skip_special_tokens=False)
    acts: tuple[ActionSpec, ...] = behaviour.actions
    verify_specs = [a for a in acts if a.kind == "verify"]
    t0 = time.time()
    log = EpisodeLog(meta=dict(meta or {}))
    with torch.no_grad():
        lp = CounterfactualLoop(handle, inputs, gen, None, vparams=vparams)
        n_main = 0
        last_terminal = False
        while lp.generated.size(1) < lp.total:
            L = lp.generated.size(1)
            outputs = lp.forward(True)
            n_main += 1
            lp.truncate_cache(outputs, L)
            logits = outputs.logits
            if logits.shape[1] < N_FUTURE + 1:
                raise RuntimeError("collection needs the AR row before the window; raise "
                                   "handle.lm_head_window")
            row0 = logits[:, -(N_FUTURE + 1)]
            draft = lp.draft_info(logits[:, -N_FUTURE:, :])
            prefix_len = L - lp.seq_len
            feats = lp.features(draft)
            ai, probs = behaviour.act(feats)
            beh = acts[ai]
            full = cf_fraction >= 1.0 or float(rng.random()) < cf_fraction
            todo = list(acts) if full else [beh]
            outs: dict[str, Outcome] = {}
            vs = [a for a in todo if a.kind == "verify"]
            if vs:
                outs.update(lp.outcomes_verify(draft, vs, row0, L))
            for a in todo:
                if a.kind == "accept":
                    outs[a.name] = lp.outcome_accept(draft)
                elif a.kind == "redecode":
                    outs[a.name] = lp.outcome_redecode(draft, row0)
            chosen = outs[beh.name]
            rec = {"t": len(log.blocks), "prefix_len": prefix_len, "full_cf": bool(full),
                   "fast_type": draft.fast_type, "hybrid_type": draft.hybrid_type,
                   "stock_trigger": draft.stock_trigger,
                   "behaviour": beh.name, "propensity": [float(x) for x in probs],
                   "outcomes": {k: dict(v.to_json(), text=decode(v.tokens)) for k, v in outs.items()}}
            if store_features:
                rec["features"] = feats.to_json()
            rec["x"] = [round(float(v), 6) for v in feats.vector()]
            log.blocks.append(rec)
            lp.append(chosen.tokens)
            last_terminal = chosen.terminal
            if chosen.terminal:
                break
        _sync(lp.generated.device)
        ids = lp.new_ids()
        log.final_tokens = ids
        log.final_text = decode(ids)
        # Same rule as the decoders: <|im_end|>, or the stock hybrid AR premature stop.
        ended = bool(ids) and (ids[-1] == T.IM_END or (last_terminal and lp.generated.size(1) < lp.total))
        log.terminated = "im_end" if ended else "max_len"
        log.n_forward_main = n_main
        log.n_forward_branch = lp.n_branch_forwards
        log.t_s = time.time() - t0
        log.meta.setdefault("actions", [a.name for a in acts])
        log.meta.setdefault("behaviour", behaviour.describe())
        log.meta.setdefault("cf_fraction", cf_fraction)
    return log


__all__ = ["Outcome", "CounterfactualLoop", "EpisodeLog", "collect_episode", "COLLECT_SCHEMA",
           "MAX_REDECODE_TOKENS"]
