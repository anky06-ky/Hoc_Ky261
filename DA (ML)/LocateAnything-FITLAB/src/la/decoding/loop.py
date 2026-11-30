"""Instrumented generate loop (stock-equivalent) and the P3 verify loop (SPEC §8.3).

`generate_instrumented` is a function-form copy of the remote
`LocateAnythingForConditionalGeneration.generate` (modeling_locateanything.py:304-537):
same ViT + mlp1 prefill (:336-345), same MTP/AR input and position-id preparation
(:370-410), same KV truncation (:483-486), and the remote `sample_tokens` / `handle_pattern`
taken from `handle.modeling_mod`. With `verify=None` it produces the same tokens as stock
(same RNG draws in the same order) and fills `DecodeStats` directly instead of parsing
`sampling_history`. With a `VerifyCfg` it runs the verification algorithm of
`decoding.md` §5.2.
"""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import torch

from la import tokens as T
from la.decoding.penalty import PenaltyCfg, PenaltyContext, check_penalty_gen, install_penalty
from la.decoding.verify import HIST_KEYS, Slot, VerifyCfg, block_slots, decide, hist_key, should_check
from la.schemas import BlockCounts, DecodeStats, GenParams, VerifyStats

BLOCK_TYPES: tuple[str, ...] = ("coord_box", "point_box", "empty_box", "error_box", "ref_object", "im_end")
N_FUTURE = T.BLOCK_SIZE
# Pending block (<= 6 rows) + duplicate + 5 masks = 12 rows; one spare.
VERIFY_LM_HEAD_WINDOW = 13


def new_decode_stats() -> DecodeStats:
    return DecodeStats(source="instrumented", n_forward=0, n_mtp_forward=0, n_ar_forward=0,
                       switch_to_ar=0, num_boxes=0,
                       blocks={k: BlockCounts() for k in BLOCK_TYPES},
                       ar_tokens=0, ar_premature_stop=False, verify=None)


def new_verify_stats() -> VerifyStats:
    return VerifyStats(checked={k: 0 for k in ("coord", "struct", "text")},
                       rejected={k: 0 for k in ("coord", "struct", "text")},
                       corrections=0, coord_abs_err_hist={k: 0 for k in HIST_KEYS},
                       first_slot_rejects=0)


def _sync(device: Any) -> None:
    if torch.cuda.is_available() and getattr(device, "type", str(device)).startswith("cuda"):
        torch.cuda.synchronize()


class _Loop:
    """State shared by the stock-equivalent loop and the verify loop."""

    def __init__(self, handle: Any, inputs: Any, gen: GenParams, timing_out: Optional[dict]):
        self.t_start = time.time()
        self.handle = handle
        self.model = handle.model
        self.lm = self.model.language_model
        self.token_ids = self.model.token_ids
        self.sample_tokens = handle.modeling_mod.sample_tokens
        self.handle_pattern = handle.modeling_mod.handle_pattern
        self.mode = gen.mode
        self.kw = gen.to_generate_kwargs()
        self.greedy = not (float(self.kw["temperature"]) > 0)
        self.timing_out = timing_out

        pixel_values = inputs.pixel_values.to(self.lm.dtype)
        grid = inputs.image_grid_hws
        if isinstance(grid, np.ndarray):
            grid = torch.from_numpy(grid).to(pixel_values.device, dtype=torch.int32)
        input_ids = inputs.input_ids
        if input_ids.shape[0] != 1:
            raise ValueError("only batch size 1 is supported")
        self.seq_len = input_ids.shape[1]
        self.generated = input_ids.clone()
        self.total = min(handle.tokenizer.model_max_length,
                         self.seq_len + int(self.kw.get("max_new_tokens", 2048)))

        vit = self.model.extract_feature(pixel_values, grid)
        if grid is not None:
            vit = torch.cat(vit, dim=0)
            vit = self.model.mlp1(vit)
        self.vit_embeds = vit

        dev = self.generated.device
        self.pre_mask = torch.full((1, N_FUTURE - 1), self.token_ids["default_mask_token_id"],
                                   dtype=self.generated.dtype, device=dev)
        self.full_pos = torch.arange(0, self.total + N_FUTURE, device=dev).unsqueeze(0)
        self.pkv: Any = None
        self.iter_round = 0
        self.prefill_s: Optional[float] = None
        # Stock `sampling_history` (modeling_locateanything.py:495); filled by the stock loop only.
        self.history: Optional[list[tuple[str, str]]] = None

    # --- forward ------------------------------------------------------------------------

    def _cache_len(self) -> int:
        return self.pkv[0][0].size(2) if self.pkv is not None else 0

    def forward(self, mtp: bool) -> Any:
        """One forward on the uncached tokens (+ duplicate + masks if mtp)."""
        self.iter_round += 1
        start = self._cache_len()
        if mtp:
            seq = torch.cat((self.generated, self.generated[:, -1].unsqueeze(1), self.pre_mask), dim=1)
            pos = self.full_pos[:, start:seq.size(1)].clone()
            pos[0, -N_FUTURE:] -= 1
        else:
            seq = self.generated
            pos = self.full_pos[:, start:seq.size(1)]
        prep = self.lm.prepare_inputs_for_generation(seq, self.pkv, None, inputs_embeds=None,
                                                      use_cache=True, position_ids=pos)
        if self.iter_round == 1:
            prep.update({"visual_features": self.vit_embeds,
                         "image_token_index": self.model.config.image_token_index})
        with torch.no_grad():
            return self.lm(**prep)

    def truncate_cache(self, outputs: Any, n: int) -> None:
        self.pkv = tuple((kv[0][:, :, :n, :], kv[1][:, :, :n, :]) for kv in outputs.past_key_values)

    def mark_prefill(self) -> None:
        if self.prefill_s is None:
            _sync(self.generated.device)
            self.prefill_s = time.time() - self.t_start

    def append(self, toks: Any) -> None:
        if not torch.is_tensor(toks):
            toks = torch.tensor(list(toks), dtype=self.generated.dtype, device=self.generated.device)
        self.generated = torch.cat([self.generated, toks.view(1, -1).to(self.generated.dtype)], dim=1)

    def draft(self, window_logits: Any, mode: str) -> tuple[str, list[int]]:
        """Stock `_sample_token_in_mtp` (modeling_locateanything.py:413-427)."""
        kw = dict(self.kw, generation_mode=mode)
        probs, confidence, x0, box_avg = self.sample_tokens(window_logits, self.generated,
                                                            self.token_ids, keep_k=5, **kw)
        is_box_empty = (box_avg[0] == 0).all()
        new_tokens = x0[0] if is_box_empty else box_avg[0]
        pat = self.handle_pattern(new_tokens, self.token_ids, mode)
        return pat["type"], [int(t) for t in pat["tokens"]]

    def new_ids(self) -> list[int]:
        return [int(t) for t in self.generated[0, self.seq_len:].tolist()]

    def finish(self, stats: DecodeStats) -> list[int]:
        ids = self.new_ids()
        stats.n_forward = self.iter_round
        stats.num_boxes = sum(1 for t in ids if t == T.BOX_START)
        if self.timing_out is not None:
            self.timing_out["prefill_s"] = self.prefill_s
            self.timing_out["history"] = self.history
        return ids


# --- stock-equivalent loop ---------------------------------------------------------------

def _stock_loop(lp: _Loop, stats: DecodeStats, on_draft: Optional[Any] = None) -> list[int]:
    """Stock fast/hybrid/slow loop. `on_draft(outputs, out_type, toks) -> (out_type, toks)`,
    if given, may replace an MTP draft before it is appended (C3b refinement,
    la.decoding.refine); the cache is already truncated to the real tokens when it runs."""
    mode = lp.mode
    use_mtp = mode in ("fast", "hybrid")
    lp.history = []
    while lp.generated.size(1) < lp.total:
        outputs = lp.forward(use_mtp)
        lp.truncate_cache(outputs, lp.generated.shape[1])
        if use_mtp:
            stats.n_mtp_forward += 1
            out_type, toks = lp.draft(outputs.logits[:, -N_FUTURE:, :], mode)
            if on_draft is not None:
                out_type, toks = on_draft(outputs, out_type, toks)
            block = stats.blocks.setdefault(out_type, BlockCounts())
            block.drafted += 1
            block.accepted += 1
        else:
            stats.n_ar_forward += 1
            probs, confidence, x0, _ = lp.sample_tokens(outputs.logits[:, -1:, :], lp.generated,
                                                        lp.token_ids, **lp.kw)
            tok = int(x0[0][0].item())
            toks = [tok]
            stats.ar_tokens += 1
            out_type = "continue_ar"
            if mode == "hybrid":
                if tok == T.BOX_END:
                    out_type = "box_end_ar"
                elif T.is_coord(tok) or tok == T.NONE_WORD:
                    out_type = "coord_ar"
                else:
                    out_type = "im_end"
                    stats.ar_premature_stop = tok != T.IM_END
            elif tok == T.IM_END:
                out_type = "im_end"
        lp.append(toks)
        lp.history.append(("ar" if "ar" in out_type else "mtp",
                           lp.handle.tokenizer.decode(toks, skip_special_tokens=False)))
        if out_type == "im_end":
            lp.mark_prefill()
            break
        if mode == "hybrid":
            if out_type == "error_box":
                use_mtp = False
                stats.switch_to_ar += 1
            elif out_type == "box_end_ar":
                use_mtp = True
        lp.mark_prefill()
    return lp.finish(stats)


# --- verify loop -------------------------------------------------------------------------

def _verify_loop(lp: _Loop, cfg: VerifyCfg, stats: DecodeStats) -> list[int]:
    vs = new_verify_stats()
    stats.verify = vs
    draft_mode = cfg.draft_mode

    def check(slot: Slot, row: Any, ctx_len: int) -> tuple[bool, Optional[int]]:
        if not should_check(slot, cfg):
            return True, None
        probs, confidence, x0, _ = lp.sample_tokens(row.unsqueeze(1), lp.generated[:, :ctx_len],
                                                    lp.token_ids, **lp.kw)
        d = decide(slot, probs[0, 0], int(x0[0][0].item()), cfg, lp.greedy)
        vs.checked[slot.type] += 1
        if d.abs_err is not None:
            key = hist_key(d.abs_err)
            vs.coord_abs_err_hist[key] = vs.coord_abs_err_hist.get(key, 0) + 1
        if not d.accept:
            vs.rejected[slot.type] += 1
        return d.accept, d.correction

    # pending: tokens at the tail of `generated` whose verification is not finished.
    # pending[0] was verified in the pass that drafted it; the cache always ends exactly
    # before pending[0], so the uncached real tokens of the next forward are `pending`
    # (or a single token after a correction / single-token block).
    # Termination matches slow mode: the answer ends at the first <|im_end|> that is kept,
    # whether it is a drafted im_end block, an AR correction or a verified slot inside a
    # longer block (handle_pattern keeps <|im_end|> inside ref_object drafts).
    pending: list[Slot] = []
    pending_type: Optional[str] = None
    while True:
        L = lp.generated.size(1)
        if L > lp.total:                       # a draft overshot the length cap
            trim = L - lp.total
            lp.generated = lp.generated[:, :lp.total]
            pending = pending[:max(0, len(pending) - trim)]
            L = lp.total
        if L >= lp.total and len(pending) <= 1:
            if pending_type is not None:
                stats.blocks[pending_type].accepted += 1
            break

        mtp = L < lp.total                     # at the cap: AR-shaped pass that only verifies
        outputs = lp.forward(mtp)
        if mtp:
            stats.n_mtp_forward += 1
        else:
            stats.n_ar_forward += 1
        logits = outputs.logits
        tail = N_FUTURE if mtp else 0
        m = len(pending)
        if logits.shape[1] < max(m, 1) + tail:
            raise RuntimeError(
                f"verify needs {max(m, 1) + tail} logit rows, got {logits.shape[1]}; "
                f"raise handle.lm_head_window (>= {VERIFY_LM_HEAD_WINDOW})")

        # Step 2: verify pending[1..m-1]; the row of pending[i-1] is -(tail + m - i + 1).
        reject: Optional[tuple[int, int]] = None
        end_at: Optional[int] = None           # index of an accepted <|im_end|> in pending
        for i in range(1, m):
            ok, corr = check(pending[i], logits[:, -(tail + m - i + 1)], L - m + i)
            if not ok:
                reject = (i, int(corr))
                break
            if int(lp.generated[0, L - m + i].item()) == T.IM_END:
                end_at = i
                break
        if end_at is not None:
            # The answer ends inside this block: drop the drafted tokens after <|im_end|>.
            lp.generated = lp.generated[:, :L - m + end_at + 1]
            stats.blocks[pending_type].accepted += 1
            break
        if reject is not None:
            # Step 3: keep the verified prefix, append the AR correction, drop this draft.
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

        # Step 4: draft as stock (fast-mode decode), verify its first token against row -7.
        btype, toks = lp.draft(logits[:, -N_FUTURE:, :], draft_mode)
        block = stats.blocks.setdefault(btype, BlockCounts())
        block.drafted += 1
        if not toks:
            raise RuntimeError(f"empty draft block of type {btype}")
        slots = block_slots(toks, btype, cfg)
        ok, corr = check(slots[0], logits[:, -(N_FUTURE + 1)], L)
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
        if btype == "im_end" or toks[0] == T.IM_END:   # terminates only once verified
            lp.generated = lp.generated[:, :L + 1]
            block.accepted += 1
            break
        if len(slots) == 1:
            block.accepted += 1
        else:
            pending, pending_type = slots, btype
    return lp.finish(stats)


# --- public API --------------------------------------------------------------------------

def generate_instrumented(handle: Any, inputs: Any, gen: GenParams, verify: Optional[VerifyCfg],
                          stats_out: DecodeStats, timing_out: Optional[dict] = None) -> list[int]:
    """Run one generation and return the new token ids (prompt excluded).

    stats_out is filled in place. timing_out, if given, receives {"prefill_s": float|None}
    (first iteration, including the ViT) and "history": the stock-format
    `sampling_history` list for verify=None, None for the verify loop. The penalty patch, if any, must already be
    installed (InstrumentedDecoder does that).
    """
    if gen.mode not in ("fast", "slow", "hybrid"):
        raise ValueError(f"unsupported mode {gen.mode!r}")
    if verify is not None and gen.mode == "slow":
        raise ValueError("verify requires mode fast or hybrid")
    stats_out.source = "instrumented"
    with torch.no_grad():
        lp = _Loop(handle, inputs, gen, timing_out)
        if verify is None:
            return _stock_loop(lp, stats_out)
        return _verify_loop(lp, verify, stats_out)


class InstrumentedDecoder:
    """Decoder running `generate_instrumented`, optionally with a P2 penalty and P3 verify."""

    def __init__(self, penalty: Optional[PenaltyCfg], verify: Optional[VerifyCfg],
                 handle: Any = None, name: str = "instrumented"):
        self.name = name
        self.penalty = penalty
        self.verify = verify
        self.handle = handle
        self._ctx = PenaltyContext(prompt_len=0, cfg=penalty or PenaltyCfg())
        self._patch: Optional[install_penalty] = None
        self._saved_window: Optional[int] = None
        self._entered = False

    def __enter__(self) -> "InstrumentedDecoder":
        if self.handle is None:
            raise RuntimeError("InstrumentedDecoder needs a handle (use build_decoder)")
        if self.penalty is not None:
            self._patch = install_penalty(self.handle, lambda: self._ctx)
            self._patch.__enter__()
        if self.verify is not None:
            self._saved_window = self.handle.lm_head_window
            self.handle.lm_head_window = max(VERIFY_LM_HEAD_WINDOW, int(self._saved_window))
        self._entered = True
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._patch is not None:
            self._patch.__exit__(*exc)
            self._patch = None
        if self._saved_window is not None:
            self.handle.lm_head_window = self._saved_window
            self._saved_window = None
        self._entered = False

    def generate(self, handle: Any, inputs: Any, gen: GenParams, seed: Optional[int]) -> Any:
        from la.model import RawGeneration, set_seed  # owner A

        if not self._entered:
            raise RuntimeError("InstrumentedDecoder.generate called outside its context")
        if self.verify is not None and gen.mode == "slow":
            raise ValueError(f"variant {self.name!r}: verify requires mode fast or hybrid")
        check_penalty_gen(self.penalty, gen, self.name)
        self._ctx = PenaltyContext(prompt_len=int(inputs.prompt_len), cfg=self.penalty or PenaltyCfg())
        stats = new_decode_stats()
        timing: dict = {}
        set_seed(seed)
        dev = inputs.input_ids.device
        _sync(dev)
        t0 = time.time()
        ids = generate_instrumented(handle, inputs, gen, self.verify, stats, timing_out=timing)
        _sync(dev)
        t_gen = time.time() - t0
        text = handle.tokenizer.decode(ids, skip_special_tokens=False)
        # Same rule as la.model.StockDecoder: a hybrid AR premature stop also ends the answer.
        ended = (bool(ids) and ids[-1] == T.IM_END) or stats.ar_premature_stop
        terminated = "im_end" if ended else "max_len"
        return RawGeneration(new_token_ids=ids, text=text, terminated=terminated, stats=stats,
                             t_generate_s=t_gen, t_prefill_s=timing.get("prefill_s"),
                             history=timing.get("history"))


__all__ = ["generate_instrumented", "InstrumentedDecoder", "new_decode_stats", "new_verify_stats",
           "VERIFY_LM_HEAD_WINDOW", "BLOCK_TYPES"]
