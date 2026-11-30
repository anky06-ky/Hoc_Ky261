#!/usr/bin/env python
"""C3b held-out check (GPU, inference only): stock MTP draft vs refined box, teacher-forced prefix.

    python scripts/c3b_heldout.py --config configs/c3b_refine.yaml \
        --adapter runs/<host>/<run>/train/seed0/best_adapter --per-dataset 200 --out DIR

For held-out samples of the training config's split (disjoint from its train pool), with the
GT answer as prefix (box_order original): stock prefill, the stock MTP draft of EVERY box block
(per-row coordinate argmax, la.train.refine_step.fill_self_drafts), then `--n-iter` refine
passes with the adapter on. Reports per dataset (and ALL) for draft and refined: mIoU to GT,
hit@0.5, hit@0.95, slot exact / <=1 bin, plus changed / improved / worsened shares and the
near (max slot error <= 2) / mid (3..20) / far (> 20) breakdown of results/c3_v2_head.md.
Without --adapter only the draft (stock) is measured. Writes DIR/metrics.json and DIR/table.md.
This is the "teacher-forced" analogue of the C3 head tables; the end-to-end number is the bal
eval through scripts/c3b_eval.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CLASSES = (("near", 0, 2), ("mid", 3, 20), ("far", 21, 10**9))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else float(tuple(a) == tuple(b))


def block_class(draft, gt) -> str:
    e = max(abs(x - y) for x, y in zip(draft, gt))
    return next(n for n, lo, hi in CLASSES if lo <= e <= hi)


def summarize(rows: list[dict], arms: list[str]) -> dict:
    """rows: {gt, draft, refined?} per block -> metrics per arm (+ changed/improved, classes)."""
    out: dict = {"n": len(rows)}
    if not rows:
        return out
    for arm in arms:
        ious = [iou(r[arm], r["gt"]) for r in rows]
        slots = [abs(x - y) for r in rows for x, y in zip(r[arm], r["gt"])]
        out[arm] = {"miou": sum(ious) / len(ious), "hit50": sum(i >= 0.5 for i in ious) / len(ious),
                    "hit95": sum(i >= 0.95 for i in ious) / len(ious),
                    "exact": sum(s == 0 for s in slots) / len(slots),
                    "le1": sum(s <= 1 for s in slots) / len(slots)}
    if "refined" in arms:
        d = [iou(r["draft"], r["gt"]) for r in rows]
        f = [iou(r["refined"], r["gt"]) for r in rows]
        out["changed"] = sum(tuple(r["draft"]) != tuple(r["refined"]) for r in rows) / len(rows)
        out["improved"] = sum(y > x + 1e-9 for x, y in zip(d, f)) / len(rows)
        out["worsened"] = sum(y < x - 1e-9 for x, y in zip(d, f)) / len(rows)
    cls: dict = {}
    for name, _, _ in CLASSES:
        sub = [r for r in rows if block_class(r["draft"], r["gt"]) == name]
        if sub:
            cls[name] = {"share": len(sub) / len(rows),
                         **{arm: sum(iou(r[arm], r["gt"]) for r in sub) / len(sub) for arm in arms}}
    out["classes"] = cls
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="training config (data split, model, patches)")
    ap.add_argument("--adapter", help="C3b adapter dir (switchable, unmerged); omit = stock only")
    ap.add_argument("--per-dataset", type=int, default=200)
    ap.add_argument("--max-blocks", type=int, default=64, help="box blocks per sample (random subset)")
    ap.add_argument("--n-iter", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F

    from la.data.splits import load_split
    from la.train import loop
    from la.train.dataset import _rank, sample_rng
    from la.train.gated_lora import LoraSwitch, load_switchable_adapter
    from la.train.refine import RefineBlock, box_units, stage2_layout
    from la.train.refine_step import coord_pick, fill_self_drafts, prefill_cache, vision_embeds, window_hidden

    cfg = loop.load_train_config(a.config)
    os.makedirs(a.out, exist_ok=True)
    handle = loop._load_handle(cfg)
    handle.model.eval()
    lm = handle.model.language_model
    sw = load_switchable_adapter(lm, a.adapter) if a.adapter else LoraSwitch()
    builder = loop._builder(cfg, handle)
    arms = ["draft", "refined"] if a.adapter else ["draft"]
    dev, dtype = cfg.runtime.device, lm.model.embed_tokens.weight.dtype
    rows_by: dict[str, list[dict]] = {}
    t0 = time.time()
    for name in cfg.data.datasets:
        held = load_split(name, cfg.data.source, "heldout", cfg.data.split_seed)
        held = sorted(held, key=lambda s: _rank(cfg.data.split_seed + 7, s.sample_id))[:a.per_dataset]
        rows = rows_by.setdefault(name, [])
        for i, s in enumerate(held):
            try:
                item = builder.build(s, "original", sample_rng(0, -1, name, s.sample_id))
                if item is None:
                    continue
                seq = item.seq
                x0 = list(seq.input_ids[:seq.x0_len])
                units = box_units(x0, seq.x0_len - seq.n_answer)
                if len(units) > a.max_blocks:
                    units = sorted(random.Random(s.sample_id).sample(units, a.max_blocks))
                if not units:
                    continue
                blocks = [RefineBlock(anchor=st - 1, gt=b, mode="self", draft=None) for st, b in units]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dtype == torch.float16):
                    vit = vision_embeds(handle, item.prepared.pixel_values, item.prepared.image_grid_hws)
                    x0_t = torch.tensor([x0], device=dev)
                    past = prefill_cache(lm, x0_t, vit, sw)
                    fill_self_drafts(lm, blocks, x0, past, len(x0), dtype, dev, sw, 0.0, random.Random(0))
                    drafts = [tuple(b.draft) for b in blocks]
                    if a.adapter:
                        for _ in range(a.n_iter):
                            ids, pos, _, anchors = stage2_layout(blocks, x0)
                            with sw.enabled(True):
                                h = window_hidden(lm, ids, pos, anchors, past, len(x0), dtype, dev)
                            crow = torch.tensor([r * 6 + j for r in range(len(blocks)) for j in (1, 2, 3, 4)],
                                                device=dev)
                            bins = coord_pick(F.linear(h[crow].to(lm.lm_head.weight.dtype), lm.lm_head.weight))
                            for r, b in enumerate(blocks):
                                b.draft = tuple(bins[4 * r:4 * r + 4])
                for b, d in zip(blocks, drafts):
                    r = {"gt": b.gt, "draft": d}
                    if a.adapter:
                        r["refined"] = b.draft
                    rows.append(r)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[c3b_heldout] OOM, skipped {name}/{s.sample_id}", flush=True)
            if (i + 1) % 25 == 0:
                print(f"[c3b_heldout {time.strftime('%H:%M:%S')}] {name} {i + 1}/{len(held)} "
                      f"blocks {len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    res = {k: summarize(v, arms) for k, v in rows_by.items()}
    res["ALL"] = summarize([r for v in rows_by.values() for r in v], arms)
    meta = {"config": a.config, "adapter": a.adapter, "per_dataset": a.per_dataset, "n_iter": a.n_iter,
            "t_s": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump({"meta": meta, "results": res}, f, indent=1)
    lines = ["| dataset | n | " + " | ".join(f"{x} mIoU / hit@.95 / ≤1" for x in arms)
             + (" | changed / improved / worsened" if a.adapter else "") + " |",
             "|---|---|" + "---|" * len(arms) + ("---|" if a.adapter else "")]
    for k, v in res.items():
        if not v.get("n"):
            continue
        cells = [f"{100 * v[x]['miou']:.1f} / {100 * v[x]['hit95']:.1f} / {100 * v[x]['le1']:.1f}" for x in arms]
        if a.adapter:
            cells.append(f"{100 * v['changed']:.1f} / {100 * v['improved']:.1f} / {100 * v['worsened']:.1f}")
        lines.append(f"| {k} | {v['n']} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out, "table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
