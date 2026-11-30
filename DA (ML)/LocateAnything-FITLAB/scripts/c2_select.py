#!/usr/bin/env python
"""C2 v2 checkpoint selection that sees forgetting (D3 of notes/design/c2_v2.md), post hoc.

    python scripts/c2_select.py --config configs/c2_v2.yaml --stock          # baseline, once
    python scripts/c2_select.py --run-dir RUNS/..._c2_v2_s0 --seed 0         # epochs of one arm

Evaluates every epoch checkpoint of a finished C2 run (and, with --stock, the model without an
adapter) on N held-out COCO images of the training split (official_train heldout, never the eval
subsets), greedy, in the config's train.eval.gen_modes. An epoch is eligible when, in every mode,
  - its loop rate (runs not ending in <|im_end|>, or with > 3x the stock box count and > 20 boxes)
    is not above stock's, and
  - its COCO compat F1@mIoU is at least stock's minus --max-coco-drop (0.01).
Among eligible epochs the one with the best in-loop held-out monitor (epochs.jsonl, the mixed
OCR + COCO generation eval) wins; it is exported fp16 to <run>/train/seed<s>/selected_adapter.
Output: <run>/train/seed<s>/selection.json (per-epoch numbers, eligibility, choice).
Exit 0: an epoch was selected; 4: no epoch passes the guard (gate G1 failed, nothing exported);
3: not enough free VRAM after waiting (rerun resumes: finished evals are reused).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _log(msg: str) -> None:
    print(f"[c2_select {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def coco_heldout(cfg, n: int) -> list:
    from la.data.splits import load_split
    from la.train.dataset import pick_gen_subset
    held = load_split("COCO", cfg.data.source, "heldout", cfg.data.split_seed)
    by_id = {s.sample_id: s for s in held}
    keys = pick_gen_subset({"COCO": list(by_id)}, n, cfg.data.split_seed + 2)
    return [by_id[sid] for _, sid in keys]


def is_loop(row: dict, stock_boxes: int | None) -> bool:
    if row.get("terminated") != "im_end":
        return True
    n = sum(1 for it in row.get("items") or [] if it.get("kind") == "box")
    return stock_boxes is not None and n > 20 and n > 3 * stock_boxes


def summarize(out_dir: str, stock_boxes: dict | None) -> dict:
    """Per mode: compat F1@mIoU, loop rate, mean boxes, from <out_dir>/metrics.json + preds.jsonl."""
    m = json.load(open(os.path.join(out_dir, "metrics.json")))
    res: dict[str, dict] = {}
    for g in m["groups"]:
        res[g["mode"]] = {"f1_miou": g["compat"]["f1_miou"], "n_errors": g.get("n_errors", 0)}
    rows = [json.loads(l) for l in open(os.path.join(out_dir, "preds.jsonl"))]
    for mode in res:
        rs = [r for r in rows if r["mode"] == mode and r.get("error") is None]
        boxes = [sum(1 for it in r.get("items") or [] if it.get("kind") == "box") for r in rs]
        loops = [is_loop(r, (stock_boxes or {}).get((mode, r["sample_id"]))) for r in rs]
        res[mode].update(n=len(rs), loops=sum(loops), loop_rate=sum(loops) / max(len(rs), 1),
                         boxes_mean=sum(boxes) / max(len(boxes), 1))
    return res


def box_counts(out_dir: str) -> dict:
    out = {}
    for l in open(os.path.join(out_dir, "preds.jsonl")):
        r = json.loads(l)
        if r.get("error") is None:
            out[(r["mode"], r["sample_id"])] = sum(1 for it in r.get("items") or [] if it.get("kind") == "box")
    return out


def run_eval(cfg, samples: list, adapter_dir: str | None, name: str, out_dir: str, a) -> bool:
    """Greedy eval of the model (+ adapter) on samples into out_dir; False if no VRAM."""
    if os.path.exists(os.path.join(out_dir, "metrics.json")):
        _log(f"{name}: reusing {out_dir}")
        return True
    from la.config import RunSpec, VariantCfg
    from la.model import load_model
    from la.runner import gpu
    from la.runner.eval import evaluate
    from la.schemas import GenParams
    from la.turing import TuringPatches

    def wait() -> None:
        if not gpu.wait_for_free_vram(a.min_free_vram_gb, a.wait_free_vram_max_min, a.poll_s, log=_log):
            raise TimeoutError("NO_VRAM")
        gpu.reserve_vram(a.min_free_vram_gb, log=_log)   # grab before the move, not after

    try:
        handle = load_model(cfg.model.dir or os.environ["LA_MODEL_DIR"], "float16", patches=TuringPatches(),
                            adapter_dir=adapter_dir, before_place=wait)
    except TimeoutError:
        return False
    gpu.reserve_vram(a.min_free_vram_gb, log=_log)
    runs = [RunSpec(mode=mode, variant="stock", seed=None, greedy=True, pass_idx=0,
                    gen=GenParams(mode=mode, temperature=0.0)) for mode in cfg.train.eval.gen_modes]
    os.makedirs(out_dir, exist_ok=True)
    _log(f"{name}: {len(samples)} COCO held-out images x {len(runs)} runs -> {out_dir}")
    evaluate(handle, samples, runs, {"stock": VariantCfg()}, out_dir, prompt_style=cfg.data.prompt_style,
             short_side=cfg.data.short_side, adapter=None if adapter_dir is None else name, resume=True,
             min_free_vram_gb=0.0, wait_free_vram_max_min=0.0)
    del handle
    gpu.empty_cache()
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", help="C2 training config (default: <run-dir>/config.yaml)")
    ap.add_argument("--run-dir", help="finished C2 training run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stock", action="store_true", help="only the stock baseline")
    ap.add_argument("--stock-dir", default=os.path.expandvars("${SHARED}/cache/c2/select_stock"))
    ap.add_argument("--n-coco", type=int, default=30)
    ap.add_argument("--max-coco-drop", type=float, default=0.01)
    ap.add_argument("--min-free-vram-gb", type=float, default=9.5)
    ap.add_argument("--wait-free-vram-max-min", type=float, default=1440.0)
    ap.add_argument("--poll-s", type=float, default=5.0)
    a = ap.parse_args(argv)
    if not a.stock and not a.run_dir:
        ap.error("--run-dir or --stock is required")
    from la.train import loop
    cfg = loop.load_train_config(a.config or os.path.join(a.run_dir, "config.yaml"))
    samples = coco_heldout(cfg, a.n_coco)
    stock_dir = os.path.join(a.stock_dir, f"split{cfg.data.split_seed}_n{a.n_coco}")
    if not run_eval(cfg, samples, None, "stock", stock_dir, a):
        return 3
    stock = summarize(stock_dir, None)
    _log(f"stock: {json.dumps(stock)}")
    if a.stock:
        return 0

    seed_run = os.path.join(a.run_dir, "train", f"seed{a.seed}")
    ckpt_dir = loop._ckpt_seed_dir(cfg, a.run_dir, a.seed)
    ckpts = loop.list_checkpoints(ckpt_dir)
    if not ckpts:
        raise SystemExit(f"no epoch checkpoints in {ckpt_dir}")
    monitor = {}
    for l in open(os.path.join(seed_run, "epochs.jsonl")):
        r = json.loads(l)
        monitor[r["epoch"]] = (r.get("heldout_metrics") or {}).get("compat_f1_miou")
    sb = box_counts(stock_dir)
    epochs = {}
    for ep, path in ckpts:
        fp16 = os.path.join(seed_run, "select", f"epoch{ep}", "adapter")
        if not os.path.exists(os.path.join(fp16, "adapter_config.json")):
            loop.export_adapter_fp16(path, fp16)
        out = os.path.join(seed_run, "select", f"epoch{ep}", f"eval_n{a.n_coco}")
        if not run_eval(cfg, samples, fp16, f"seed{a.seed}_epoch{ep}", out, a):
            return 3
        res = summarize(out, sb)
        why = []
        for mode, st in stock.items():
            r = res.get(mode)
            if r is None:
                why.append(f"{mode}: missing")
                continue
            if r["loop_rate"] > st["loop_rate"]:
                why.append(f"{mode}: loop rate {r['loop_rate']:.3f} > stock {st['loop_rate']:.3f}")
            if r["f1_miou"] < st["f1_miou"] - a.max_coco_drop:
                why.append(f"{mode}: COCO F1 {r['f1_miou']:.3f} < stock {st['f1_miou']:.3f} - {a.max_coco_drop}")
        epochs[ep] = {"coco": res, "monitor": monitor.get(ep), "eligible": not why, "why_not": why,
                      "adapter_fp16": fp16}
        _log(f"epoch {ep}: monitor {monitor.get(ep)} {json.dumps(res)} -> {'eligible' if not why else why}")
    ok = [ep for ep, e in epochs.items() if e["eligible"]]
    chosen = max(ok, key=lambda ep: (epochs[ep]["monitor"] if epochs[ep]["monitor"] is not None else -1, ep)) \
        if ok else None
    sel = {"schema": "la.c2_select/1", "run_dir": a.run_dir, "seed": a.seed, "n_coco": a.n_coco,
           "max_coco_drop": a.max_coco_drop, "stock_dir": stock_dir, "stock": stock,
           "epochs": {str(k): v for k, v in epochs.items()}, "selected_epoch": chosen,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out_adapter = os.path.join(seed_run, "selected_adapter")
    loop._rm_dir(out_adapter)
    if chosen is not None:
        loop.export_adapter_fp16(dict(ckpts)[chosen], out_adapter)
        sel["selected_adapter"] = out_adapter
    loop._write_json(os.path.join(seed_run, "selection.json"), sel)
    _log(f"selected epoch {chosen}" if chosen is not None else "no epoch passes the COCO guard (G1 failed)")
    return 0 if chosen is not None else 4


if __name__ == "__main__":
    sys.exit(main())
