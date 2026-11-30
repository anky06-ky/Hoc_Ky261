#!/usr/bin/env python
"""C3b CPU smoke: the real remote code on a tiny random config (no weights, no GPU).

    CUDA_VISIBLE_DEVICES="" .venv312/bin/python scripts/c3b_smoke_cpu.py [--steps 30]

1. switchable LoRA on a 2-layer tiny `Qwen2ForCausalLM` (la.train.tiny_remote);
2. `--steps` AdamW steps of the refine loss (la.train.refine_step) on synthetic aligned-box
   answers with all corruption modes: forward/backward run, only LoRA gets gradients, and the
   loss goes down (the tiny model memorises the toy layout);
3. adapter save -> load into a fresh tiny model (unmerged, switch off) -> same refine logits;
4. fast and hybrid decoding with the refine pass (la.decoding.refine) end to end.
Prints one JSON line per stage and exits non-zero on a failed check.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _answer(boxes):
    from la import tokens as T
    ids = []
    for b in boxes:
        ids += [T.REF_START, 1000, T.REF_END, T.BOX_START] + [T.bin_to_coord(v) for v in b] + [T.BOX_END]
    return ids + [T.IM_END]


def _boxes(rng: random.Random, n: int):
    x1, x2 = rng.randint(50, 400), rng.randint(500, 900)
    y = rng.randint(20, 100)
    out = []
    for _ in range(n):
        h = rng.randint(15, 30)
        out.append((x1, y, x2, y + h))
        y += h + rng.randint(5, 15)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--model-dir", default=os.environ.get("LA_MODEL_DIR", str(ROOT / "models" / "LocateAnything-3B")))
    a = ap.parse_args(argv)

    import numpy as np
    import torch

    from la import tokens as T
    from la.decoding.loop import new_decode_stats
    from la.decoding.refine import RefineDecodeCfg, generate_refined
    from la.schemas import GenParams
    from la.train.gated_lora import attach_switchable_lora, load_switchable_adapter
    from la.train.lora import save_adapter, trainable_parameters
    from la.train.refine import RefineCfg
    from la.train.refine_step import merge_refine_stats, refine_step_forward
    from la.train.targets import build_sequence, split_units
    from la.train.tiny_remote import import_remote, tiny_handle, tiny_lm

    torch.manual_seed(0)
    scratch = tempfile.mkdtemp(prefix="c3b_smoke_")
    _, _, gu = import_remote(a.model_dir, scratch)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lm = tiny_lm(a.model_dir, scratch)
    handle = SimpleNamespace(model=SimpleNamespace(language_model=lm, parameters=lm.parameters))
    peft, sw = attach_switchable_lora(handle, 8, 16, 0.0, targets, seed=0)
    params = [p for _, p in trainable_parameters(peft)]
    opt = torch.optim.AdamW(params, lr=3e-3)
    cfg = RefineCfg(enabled=True, max_blocks=8)
    prompt = [11, 12, 13, 14, 15, 16]
    rng = random.Random(0)
    data = []
    for _ in range(4):
        ans = _answer(_boxes(rng, 5))
        data.append(build_sequence(prompt, ans, split_units(ans), 64, rng))
    losses, stats, t0 = [], [], time.time()
    for step in range(a.steps):
        seq = data[step % len(data)]
        out = refine_step_forward(handle, peft, sw, {"input_ids": torch.tensor([seq.input_ids])}, seq, cfg,
                                  random.Random(step))
        opt.zero_grad()
        out.loss.backward()
        bad = [n for n, p in lm.named_parameters() if ".lora_" not in n and p.grad is not None]
        if bad:
            print(json.dumps({"stage": "train", "error": f"base params got grads: {bad[:3]}"}))
            return 1
        opt.step()
        losses.append(float(out.loss.detach()))
        stats.append(out.refine)
    first, last = sum(losses[:4]) / 4, sum(losses[-4:]) / 4
    print(json.dumps({"stage": "train", "steps": a.steps, "loss_first4": round(first, 4),
                      "loss_last4": round(last, 4), "s_per_step": round((time.time() - t0) / a.steps, 3),
                      "refine": merge_refine_stats(stats[-4:])}, default=str))
    if not last < first:
        print(json.dumps({"stage": "train", "error": "loss did not decrease"}))
        return 1

    ad = os.path.join(scratch, "adapter")
    save_adapter(peft, ad)
    lm2 = tiny_lm(a.model_dir, scratch)                       # same seed -> same base weights
    sw2 = load_switchable_adapter(lm2, ad)
    seq = data[0]
    o1 = refine_step_forward(handle, peft, sw, {"input_ids": torch.tensor([seq.input_ids])}, seq, cfg,
                             random.Random(99))
    h2 = SimpleNamespace(model=SimpleNamespace(language_model=lm2, parameters=lm2.parameters))
    from la.train.lora import MiniPeftModel
    p2 = MiniPeftModel(lm2, {})
    for p in p2.parameters():                                  # refine_step needs one trainable param
        if p.dtype == torch.float32 and p.dim() == 2:
            p.requires_grad_(True)
            break
    o2 = refine_step_forward(h2, p2, sw2, {"input_ids": torch.tensor([seq.input_ids])}, seq, cfg,
                             random.Random(99))
    same = abs(float(o1.loss.detach()) - float(o2.loss.detach())) < 1e-4
    print(json.dumps({"stage": "adapter_round_trip", "loss_train_model": float(o1.loss.detach()),
                      "loss_loaded": float(o2.loss.detach()), "ok": same}))
    if not same:
        return 1

    vit = torch.randn(4, lm.config.hidden_size)
    th = tiny_handle(lm, gu, vit)
    p_ids = [11, 12] + [T.IMG_CONTEXT] * 4 + [13, 14]
    inputs = SimpleNamespace(pixel_values=torch.zeros(1, 3), input_ids=torch.tensor([p_ids]),
                             image_grid_hws=np.array([[2, 2]]), prompt_len=len(p_ids))
    for mode in ("fast", "hybrid"):
        st = new_decode_stats()
        ids = generate_refined(th, inputs, GenParams(mode=mode, temperature=0.0, max_new_tokens=60),
                               RefineDecodeCfg(), sw, st)
        print(json.dumps({"stage": f"decode_{mode}", "n_new": len(ids), "n_forward": st.n_forward,
                          "refine_passes": st.blocks["refine"].drafted,
                          "refine_changed": st.blocks["refine"].accepted}))
    print(json.dumps({"stage": "done", "ok": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
