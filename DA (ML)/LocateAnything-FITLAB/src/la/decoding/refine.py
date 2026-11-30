"""C3b decode mode: fast/hybrid drafting + a draft-conditioned refinement pass per box block.

After the stock loop drafts a well-formed box block [<box>, x1, y1, x2, y2, </box>] from the
window [t_{n-1}, M x 5], one more forward feeds the draft itself,

    [t_{n-1}, <box>, x1, y1, x2, y2]   positions n-1 .. n+4, block-bidirectional,

with the C3b LoRA switched on (`la.train.gated_lora`), and the block is re-decoded from
those six rows with the stock rule (`sample_tokens` + `handle_pattern`, so sampling,
repetition penalty and box averaging stay as in fast mode). The refined block replaces the
draft only if it is again a well-formed box; otherwise the draft is kept. The KV cache is
never extended by the refine window (it stays at the real tokens), and every other forward
runs with the adapter off, so drafting, the AR stream and the cache are exactly stock.

The 4-D mask (`la.train.refine_step.prefix_block_mask` with anchor n-1) reproduces the
stock window mask (mask_sdpa_utils.py:104-135: cached keys before t_{n-1} + the whole
window); it has to be passed explicitly because the remote mask code only makes the window
bidirectional when its last token is <text_mask> (modeling_qwen2.py:1279-1280).

Registration follows `la.control.decoder`: `refine_builder(specs)` is a `_build_decoder`
hook for `la.runner.eval.evaluate` (scripts/c3b_eval.py); nothing in la.config changes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import torch

from la import tokens as T
from la.schemas import BlockCounts, DecodeStats

WHEN = ("always", "uncertain")
GATES = ("top1", "margin", "entropy")


@dataclass
class RefineDecodeCfg:
    adapter: Optional[str] = None   # adapter dir; None = use the switchable LoRA already in the LM;
                                    # "merged" = joint C2+C3b adapter merged at load (model.adapter)
    n_iter: int = 1                 # refinement passes per block (each feeds the previous result)
    when: str = "always"            # always | uncertain (gate below on the 4 coordinate rows)
    gate: str = "top1"              # top1: min top-1 prob < tau; margin: min (p1 - p2) < tau;
                                    # entropy: max entropy (nats) > tau
    tau: float = 0.9
    rescue_error_boxes: bool = True # hybrid: refine an error_box draft (coords forced to the
                                    # per-row coordinate argmax) before the AR fallback; AR stays
                                    # the last resort when the refined block is still rejected

    @classmethod
    def from_dict(cls, d: Optional[Mapping]) -> "RefineDecodeCfg":
        d = dict(d or {})
        bad = set(d) - {"adapter", "n_iter", "when", "gate", "tau", "rescue_error_boxes"}
        if bad:
            raise ValueError(f"refine: unknown keys {sorted(bad)}")
        c = cls(adapter=d.get("adapter"), n_iter=int(d.get("n_iter", 1)),
                when=str(d.get("when", "always")), gate=str(d.get("gate", "top1")),
                tau=float(d.get("tau", 0.9)), rescue_error_boxes=bool(d.get("rescue_error_boxes", True)))
        if c.n_iter < 1:
            raise ValueError("refine.n_iter must be >= 1")
        if c.when not in WHEN:
            raise ValueError(f"refine.when: {c.when!r} not in {list(WHEN)}")
        if c.gate not in GATES:
            raise ValueError(f"refine.gate: {c.gate!r} not in {list(GATES)}")
        if not c.tau > 0 or (c.gate != "entropy" and c.tau > 1):
            raise ValueError("refine.tau must be in (0, 1] (top1/margin) or > 0 (entropy)")
        return c


def well_formed_box(toks: Any) -> bool:
    t = [int(x) for x in toks]
    return (len(t) == 6 and t[0] == T.BOX_START and t[5] == T.BOX_END
            and all(T.is_coord(x) for x in t[1:5]))


def draft_uncertain(window_logits: torch.Tensor, tau: float, gate: str = "top1") -> bool:
    """Uncertainty gate on the coordinate rows (1..4) of the drafting window [1, 6, V].

    top1: some row has top-1 prob < tau; margin: some row has p1 - p2 < tau; entropy: some
    row has entropy > tau nats (full-vocabulary softmax, before temperature/top-p).
    """
    p = torch.softmax(window_logits[0, 1:5].float(), dim=-1)
    if gate == "top1":
        return bool((p.max(dim=-1).values < tau).any())
    if gate == "margin":
        top2 = p.topk(2, dim=-1).values
        return bool(((top2[:, 0] - top2[:, 1]) < tau).any())
    if gate == "entropy":
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
        return bool((ent > tau).any())
    raise ValueError(gate)


def forced_box(window_logits: torch.Tensor) -> list[int]:
    """[<box>, 4 x per-row coordinate argmax, </box>] from a drafting window [1, 6, V]."""
    lc = window_logits[0, 1:5, T.COORD_START:T.COORD_END + 1]
    return [T.BOX_START] + [T.COORD_START + int(i) for i in lc.argmax(-1).tolist()] + [T.BOX_END]


def refine_forward(lp: Any, toks: Any, switch: Any) -> Any:
    """One refinement forward of the 6-token block `toks` drafted after lp.generated."""
    from la.train.refine_step import prefix_block_mask
    L = lp.generated.size(1)
    dev = lp.generated.device
    if lp._cache_len() != L:
        raise RuntimeError(f"refine needs the cache at the real tokens ({lp._cache_len()} != {L})")
    window = torch.tensor([[int(lp.generated[0, -1])] + [int(x) for x in toks[:5]]],
                          dtype=lp.generated.dtype, device=dev)
    pos = lp.full_pos[:, L - 1:L + T.BLOCK_SIZE - 1].clone()
    dtype = getattr(lp.lm, "dtype", torch.float32)
    mask = prefix_block_mask([L - 1], L, dtype=dtype, device=dev)
    lp.iter_round += 1
    with torch.no_grad(), switch.enabled(True):
        return lp.lm(input_ids=window, position_ids=pos, past_key_values=lp.pkv,
                     attention_mask=mask, use_cache=True)


def make_on_draft(lp: Any, cfg: RefineDecodeCfg, switch: Any, stats: DecodeStats) -> Callable:
    rb = stats.blocks.setdefault("refine", BlockCounts())   # drafted = refine passes, accepted = changed blocks
    rescue = stats.blocks.setdefault("refine_rescue", BlockCounts())   # error_box refined / kept as box

    def on_draft(outputs: Any, out_type: str, toks: list[int]) -> tuple[str, list[int]]:
        win = outputs.logits[:, -T.BLOCK_SIZE:, :]
        if (out_type == "error_box" and cfg.rescue_error_boxes and lp.mode == "hybrid"
                and toks and int(toks[0]) == T.BOX_START):
            # Hybrid: refine before falling back to AR. The refined block goes through the
            # stock hybrid rule again (is_abnormal included); still rejected -> AR as stock.
            out = refine_forward(lp, forced_box(win), switch)
            rescue.drafted += 1
            t2, new = lp.draft(out.logits[:, -T.BLOCK_SIZE:, :], lp.mode)
            if t2 == "coord_box" and well_formed_box(new):
                rescue.accepted += 1
                return "coord_box", list(new)
            return out_type, toks
        if out_type != "coord_box" or not well_formed_box(toks):
            return out_type, toks
        if cfg.when == "uncertain" and not draft_uncertain(win, cfg.tau, cfg.gate):
            return out_type, toks
        cur = list(toks)
        for _ in range(cfg.n_iter):
            out = refine_forward(lp, cur, switch)
            rb.drafted += 1
            t2, new = lp.draft(out.logits[:, -T.BLOCK_SIZE:, :], lp.mode)
            if t2 != "coord_box" or not well_formed_box(new) or list(new) == cur:
                break
            cur = list(new)
        if cur != list(toks):
            rb.accepted += 1
        return out_type, cur

    return on_draft


def generate_refined(handle: Any, inputs: Any, gen: Any, cfg: RefineDecodeCfg, switch: Any,
                     stats_out: DecodeStats, timing_out: Optional[dict] = None) -> list[int]:
    from la.decoding.loop import _Loop, _stock_loop
    if gen.mode not in ("fast", "hybrid"):
        raise ValueError(f"refine decoding needs mode fast or hybrid, got {gen.mode!r}")
    stats_out.source = "instrumented"
    with torch.no_grad():
        lp = _Loop(handle, inputs, gen, timing_out)
        return _stock_loop(lp, stats_out, on_draft=make_on_draft(lp, cfg, switch, stats_out))


class RefineDecoder:
    """`la.model.Decoder` for a C3b variant. Loads the adapter unmerged (switch off) on enter
    unless the LM already carries a switchable LoRA (training-time held-out generation)."""

    def __init__(self, cfg: RefineDecodeCfg, handle: Any = None, name: str = "refine"):
        self.cfg = cfg
        self.handle = handle
        self.name = name
        self.switch: Any = None
        self._owns = False
        self._entered = False

    def __enter__(self) -> "RefineDecoder":
        from la.train.gated_lora import find_switch, load_switchable_adapter
        if self.handle is None:
            raise RuntimeError("RefineDecoder needs a handle")
        lm = self.handle.model.language_model
        sw = find_switch(lm)
        if self.cfg.adapter == "merged":
            # joint C2+C3b adapter merged into the weights at load (model.adapter): every pass,
            # the refine window included, already runs with it.
            from la.train.gated_lora import LoraSwitch
            if sw is not None:
                raise ValueError(f"variant {self.name!r}: adapter 'merged' but the LM has a switchable LoRA")
            sw = LoraSwitch(locked_on=True)
        elif sw is None:
            if not self.cfg.adapter:
                raise ValueError(f"variant {self.name!r}: refine.adapter is required "
                                 "(no switchable LoRA in the model)")
            sw = load_switchable_adapter(lm, self.cfg.adapter)
            self._owns = True
        self.switch = sw
        self._entered = True
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._owns:
            from la.train.gated_lora import remove_switchable
            remove_switchable(self.handle.model.language_model)
            self._owns = False
        self.switch = None
        self._entered = False

    def generate(self, handle: Any, inputs: Any, gen: Any, seed: Optional[int]) -> Any:
        from la.decoding.loop import _sync, new_decode_stats
        from la.model import RawGeneration, set_seed
        if not self._entered:
            raise RuntimeError("RefineDecoder.generate called outside its context")
        stats = new_decode_stats()
        timing: dict = {}
        set_seed(seed)
        dev = inputs.input_ids.device
        _sync(dev)
        t0 = time.time()
        ids = generate_refined(handle, inputs, gen, self.cfg, self.switch, stats, timing_out=timing)
        _sync(dev)
        t_gen = time.time() - t0
        text = handle.tokenizer.decode(ids, skip_special_tokens=False)
        ended = (bool(ids) and ids[-1] == T.IM_END) or stats.ar_premature_stop
        return RawGeneration(new_token_ids=ids, text=text, terminated="im_end" if ended else "max_len",
                             stats=stats, t_generate_s=t_gen, t_prefill_s=timing.get("prefill_s"),
                             history=timing.get("history"))


def refine_builder(specs: Mapping[str, Any],
                   fallback: Optional[Callable[[Any, Any], Any]] = None) -> Callable[[Any, Any], Any]:
    """`_build_decoder` hook: variants named in `specs` become RefineDecoders."""
    cfgs = {k: v if isinstance(v, RefineDecodeCfg) else RefineDecodeCfg.from_dict(v)
            for k, v in (specs or {}).items()}
    if fallback is None:
        from la.runner.eval import _default_build_decoder as fallback

    def build(variant: Any, handle: Any) -> Any:
        name = getattr(variant, "name", "")
        if name in cfgs:
            if getattr(variant, "penalty", None) is not None or getattr(variant, "verify", None) is not None:
                raise ValueError(f"variant {name!r}: a refine variant takes no penalty/verify block")
            return RefineDecoder(cfgs[name], handle=handle, name=name)
        return fallback(variant, handle)

    return build


__all__ = ["RefineDecodeCfg", "RefineDecoder", "refine_builder", "generate_refined",
           "refine_forward", "well_formed_box", "draft_uncertain", "forced_box", "make_on_draft"]
