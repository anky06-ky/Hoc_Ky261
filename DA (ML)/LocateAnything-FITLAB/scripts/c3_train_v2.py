#!/usr/bin/env python
"""Train the C3 v2 head (coordinate head + visual cross-attention) on --visual-states shards.

    python scripts/c3_train_v2.py --train "$SHARED/cache/c3/train_v2" --val "$SHARED/cache/c3/heldout_v2" \
        --v1-head runs/coder-2474802010304/20261029-1540_c3_head/head.pt

Inputs: two complete scripts/c3_extract.py --visual-states extractions (train / heldout side of
one split, checked like scripts/c3_train.py). The backbone is never loaded; the frozen
coordinate rows of lm_head are read from $LA_MODEL_DIR.

What changes vs v1 (results/c3_v1_diagnosis.md, results/c3_ntp_vs_mtp.md):
- the head sees the image (la.heads.coord_head_v2: cross-attention to the visual tokens with
  anchors from the already-chosen coordinates);
- loss = CE + kl_weight * KL(p_stock || p_head) (trust region: near-correct blocks stay stock);
- dataset-balanced sampling: each step draws --samples-per-step images, the dataset of each
  uniformly (or by --ds-weights), at most --blocks-per-sample blocks of each, and every image
  weighs the same in the loss, so HierText (53% of v1's blocks) no longer dominates;
- scheduled sampling: per block, with probability p(epoch) = ss_max * min(1, epoch / ss_ramp)
  the prefix is the head's own greedy free-running choice instead of the GT bins;
- early stopping: patience on the 'select' half, metric = free-running mean IoU to the target.

Validation (greedy) arms, each [N, 4] in bin units, scored as in c3_train (la.heads.metrics):
  stock / stock_ordered      independent marginals (without / with x2 >= x1, y2 >= y1)
  v1_tf / v1_free            the v1 head (--v1-head): GT prefix / own prefix (ordered)
  v2_tf                      v2, every slot's argmax given the GT prefix (teacher-forced)
  v2_free_unordered, v2_free v2 free-running within the block (without / with the order rule)
  v2_free_offset             v2_free + the sub-bin offset
At epoch 0 the zero-initialised head must equal stock (v2_tf, v2_free_unordered) and
stock_ordered (v2_free) on every block, or the run stops. Also reported per block class of the
stock error (near <= 2 bins, mid 3-20, far > 20) to show whether near blocks are hurt.

Writes runs/<host>/<stamp>_c3_head_v2/: config.json, metrics.jsonl, head.pt (selected epoch),
final.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import c3_train as v1t  # noqa: E402  (read_meta, check_pair, load_shards, score_arms, ...)

ARMS = ("stock", "stock_ordered", "v1_tf", "v1_free", "v2_tf", "v2_free_unordered", "v2_free",
        "v2_free_offset")
PAIRS = {"v2_tf-stock": ("v2_tf", "stock"),                       # (a, b): a - b
         "v2_free-stock_ordered": ("v2_free", "stock_ordered"),
         "v2_free_unordered-stock": ("v2_free_unordered", "stock"),
         "v2_tf-v1_tf": ("v2_tf", "v1_tf"),
         "v2_free-v1_free": ("v2_free", "v1_free"),
         "offset": ("v2_free_offset", "v2_free")}
SELECT_ARM, SELECT_METRIC = "v2_free", "mean_iou_target"
CLASSES = (("near", 0, 2), ("mid", 3, 20), ("far", 21, 10**9))


# --- data --------------------------------------------------------------------------------

def check_visual(meta: dict, path: str) -> None:
    if not meta.get("visual_states"):
        raise ValueError(f"{path}: extracted without --visual-states")
    missing = [s["file"] for s in meta["shards"] if not s.get("vis_file")]
    if missing:
        raise ValueError(f"{path}: shards without vis files: {missing[:3]}")


def load_split(path: str, meta: dict, mmap: bool = True) -> dict:
    """c3_train.load_shards + the VisualBank (same global sample order) + blocks per sample."""
    import torch
    from la.heads.visual import VisualBank, check_vis
    check_visual(meta, path)
    data = v1t.load_shards(path, meta)
    parts, n = [], 0
    for s in meta["shards"]:
        sh = torch.load(os.path.join(path, s["file"]), map_location="cpu", mmap=True)
        vp = os.path.join(path, s["vis_file"])
        vis = torch.load(vp, map_location="cpu", mmap=mmap)
        check_vis(vis, sh["samples"], vp)
        parts.append(vis)
        n += len(sh["samples"])
    bank = VisualBank(parts)
    if len(bank) != len(data["samples"]) or n != len(data["samples"]):
        raise ValueError(f"{path}: {len(bank)} visual records for {len(data['samples'])} samples")
    blocks: list[list[int]] = [[] for _ in data["samples"]]
    for i, si in enumerate(data["sample"].tolist()):
        blocks[si].append(i)
    data["bank"] = bank
    data["blocks"] = [torch.tensor(b, dtype=torch.long) for b in blocks]
    return data


def pack(data: dict, sample_idx, block_lists, device) -> dict:
    """Packed batch: h [S, M, 4, D], bins, cont [S, M, 4], weight [S, M] (each sample 1/S,
    spread over its blocks; 0 on padding), rec [S, M] record index (-1 on padding), memory."""
    import torch
    S, M = len(sample_idx), max(len(b) for b in block_lists)
    D = data["h"].shape[-1]
    h = torch.zeros(S, M, 4, D, dtype=data["h"].dtype)
    bins = torch.zeros(S, M, 4, dtype=torch.long)
    cont = torch.zeros(S, M, 4)
    weight = torch.zeros(S, M)
    rec = torch.full((S, M), -1, dtype=torch.long)
    for s, b in enumerate(block_lists):
        m = len(b)
        h[s, :m] = data["h"][b]
        bins[s, :m] = data["bins"][b].long()
        cont[s, :m] = data["cont"][b]
        weight[s, :m] = 1.0 / (S * m)
        rec[s, :m] = b
    vis, xy, valid = data["bank"].batch(list(sample_idx), device)
    return {"h": h.to(device), "bins": bins.to(device), "cont": cont.to(device),
            "weight": weight.to(device), "rec": rec, "vis": vis, "xy": xy, "valid": valid}


def ds_index(data: dict) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for si, s in enumerate(data["samples"]):
        if len(data["blocks"][si]):
            out.setdefault(s["dataset"], []).append(si)
    return out


def parse_weights(spec: str, names) -> dict[str, float]:
    w = {n: 1.0 for n in names}
    for part in filter(None, spec.split(",")):
        k, v = part.split("=")
        if k not in w:
            raise ValueError(f"--ds-weights: unknown dataset {k!r} (have {sorted(w)})")
        w[k] = float(v)
    if not any(v > 0 for v in w.values()):
        raise ValueError("--ds-weights: all zero")
    return w


def draw_step(rng: random.Random, by_ds: dict[str, list[int]], weights: dict[str, float],
              blocks: list, n_samples: int, max_blocks: int) -> tuple[list[int], list]:
    """Dataset-balanced draw: dataset by weight, image uniform within it, <= max_blocks blocks."""
    names = sorted(by_ds)
    ws = [weights[n] for n in names]
    sidx, blists = [], []
    for _ in range(n_samples):
        ds = rng.choices(names, ws)[0]
        si = rng.choice(by_ds[ds])
        b = blocks[si]
        if len(b) > max_blocks:
            b = b[sorted(rng.sample(range(len(b)), max_blocks))]
        sidx.append(si)
        blists.append(b)
    return sidx, blists


def ss_prob(epoch: int, ss_max: float, ss_ramp: int) -> float:
    if ss_max <= 0:
        return 0.0
    return ss_max * min(1.0, epoch / max(1, ss_ramp))


# --- evaluation --------------------------------------------------------------------------

def predict_arms(head, data: dict, device: str, v1=None, max_blocks: int = 256) -> dict:
    """Greedy predictions of every arm, [N, 4] float in record order (v1 arms need `v1`)."""
    import torch
    from la.heads.coord_head import independent_decode, ordered_independent_decode
    head.eval()
    N = data["h"].shape[0]
    arms = [a for a in ARMS if v1 is not None or not a.startswith("v1_")]
    out = {a: torch.zeros(N, 4) for a in arms}
    with torch.no_grad():
        for si, b in enumerate(data["blocks"]):
            for c in range(0, len(b), max_blocks):
                bb = b[c:c + max_blocks]
                p = pack(data, [si], [bb], device)
                h, gt = p["h"], p["bins"]
                mem = head.memory(p["vis"], p["xy"], p["valid"])
                base = head.base_logits(h)[0]
                out["stock"][bb] = independent_decode(base).float().cpu()
                out["stock_ordered"][bb] = ordered_independent_decode(base).float().cpu()
                out["v2_tf"][bb] = head.predict_tf(h, mem, gt)[0].float().cpu()
                out["v2_free_unordered"][bb] = head.decode(h, mem, ordered=False)[0][0].float().cpu()
                fb, fc = head.decode(h, mem)
                out["v2_free"][bb] = fb[0].float().cpu()
                out["v2_free_offset"][bb] = fc[0].cpu()
                if v1 is not None:
                    v1.eval()
                    out["v1_tf"][bb] = v1(h[0], gt[0])[0].argmax(-1).float().cpu()
                    out["v1_free"][bb] = v1.decode(h[0])[0].float().cpu()
    return out


def stock_class(data: dict, stock) -> list[str]:
    """near / mid / far by the largest slot error of the stock marginals vs the GT bins."""
    err = (stock - data["bins"].float()).abs().amax(-1).tolist()
    return [next(n for n, lo, hi in CLASSES if lo <= e <= hi) for e in err]


def class_breakdown(preds: dict, data: dict, halves: list[str], half: str = "report") -> dict:
    """{class: {"share": .., arm: mean IoU to target}} over the blocks of `half`."""
    from la.heads.metrics import iou
    cls = stock_class(data, preds["stock"])
    rows = {a: v.tolist() for a, v in preds.items()}
    acc: dict[str, dict[str, list]] = {}
    n_half = 0
    for i, (si, k) in enumerate(zip(data["sample"].tolist(), data["k"].tolist())):
        if halves[si] != half:
            continue
        n_half += 1
        tgt = data["samples"][si]["cont"][k]
        per = acc.setdefault(cls[i], {a: [] for a in rows})
        for a in rows:
            per[a].append(iou(rows[a][i], tgt))
    return {c: {"share": len(per["stock"]) / max(1, n_half),
                **{a: sum(v) / len(v) for a, v in per.items()}} for c, per in acc.items()}


def evaluate(head, data: dict, device: str, halves: list[str], v1=None) -> dict:
    preds = predict_arms(head, data, device, v1)
    out = v1t.score_arms(preds, data, halves)
    out["classes"] = class_breakdown(preds, data, halves)
    out["changed"] = {
        "n_blocks": int(preds["stock"].shape[0]),
        "v2_tf_vs_stock": int((preds["v2_tf"] != preds["stock"]).any(-1).sum()),
        "v2_free_unordered_vs_stock": int((preds["v2_free_unordered"] != preds["stock"]).any(-1).sum()),
        "v2_free_vs_stock_ordered": int((preds["v2_free"] != preds["stock_ordered"]).any(-1).sum())}
    return out


def check_epoch0(ev: dict) -> None:
    ch = ev["changed"]
    if ch["v2_tf_vs_stock"] or ch["v2_free_unordered_vs_stock"] or ch["v2_free_vs_stock_ordered"]:
        raise RuntimeError(f"epoch 0: the zero-initialised v2 head differs from its stock arms: {ch}")


def deltas(by_arm: dict) -> dict:
    from la.heads.metrics import PRIMARY_KEYS
    out = {}
    for name, (a, b) in PAIRS.items():
        sa, sb = by_arm.get(a, {}), by_arm.get(b, {})
        keys = PRIMARY_KEYS + ("rate_franken",)
        out[name] = {m: sa[m] - sb[m] for m in keys if m in sa and m in sb}
    return out


def arms_line(by_arm: dict, key: str) -> str:
    return " ".join(f"{a} {by_arm[a][key]:.4f}" for a in ARMS if key in by_arm.get(a, {}))


def load_v1(path: str, w_coord, device: str):
    import torch
    from la.heads.coord_head import CoordHead, CoordHeadCfg
    ck = torch.load(path, map_location="cpu")
    v1 = CoordHead(w_coord.float(), CoordHeadCfg(**ck["cfg"]))
    v1.load_state_dict(ck["state_dict"])
    return v1.to(device).eval()


def read_w_coord():
    import torch  # noqa: F401
    from safetensors import safe_open
    from la import tokens as T
    key = "language_model.lm_head.weight"
    with open(os.path.join(os.environ["LA_MODEL_DIR"], "model.safetensors.index.json")) as f:
        shard_file = json.load(f)["weight_map"][key]
    with safe_open(os.path.join(os.environ["LA_MODEL_DIR"], shard_file), "pt") as sf:
        return sf.get_slice(key)[T.COORD_START:T.COORD_END + 1]


# --- training ----------------------------------------------------------------------------

def train_step(head, opt, data: dict, sidx, blists, device: str, p_ss: float,
               gen=None) -> dict:
    """One optimiser step; returns the loss parts. With p_ss > 0, the blocks drawn for
    scheduled sampling condition on the head's own greedy free-running prefix."""
    import torch
    from la.heads.coord_head_v2 import mix_prefix
    b = pack(data, sidx, blists, device)
    mem = head.memory(b["vis"], b["xy"], b["valid"])
    prefix = b["bins"]
    if p_ss > 0:
        head.eval()
        with torch.no_grad():
            own = head.decode(b["h"], mem)[0]
        head.train()
        prefix = mix_prefix(b["bins"], own, p_ss, gen)
    loss, parts = head.loss(b["h"], mem, prefix, b["bins"], b["cont"], b["weight"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.step()
    return {"loss": float(loss.detach()), **parts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--v1-head", default="", help="v1 head.pt to report next to v2 (optional)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = train images / samples-per-step")
    ap.add_argument("--samples-per-step", type=int, default=16)
    ap.add_argument("--blocks-per-sample", type=int, default=32)
    ap.add_argument("--ds-weights", default="", help="e.g. 'COCO=0.5,HierText=1' (default: uniform)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--label-sigma", type=float, default=0.0)
    ap.add_argument("--offset-weight", type=float, default=1.0)
    ap.add_argument("--ss-max", type=float, default=0.5, help="max scheduled-sampling probability")
    ap.add_argument("--ss-ramp", type=int, default=3, help="epochs to reach --ss-max")
    ap.add_argument("--patience", type=int, default=3, help="epochs without a select gain")
    ap.add_argument("--min-delta", type=float, default=0.001)
    ap.add_argument("--no-mmap", action="store_true", help="read the vis files fully into RAM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--run-dir", default="", help="default: runs/<host>/<stamp>_c3_head_v2")
    args = ap.parse_args(argv)
    if args.epochs < 1:
        ap.error("--epochs must be >= 1")

    import torch
    from la.data.splits import assert_disjoint
    from la.heads.coord_head_v2 import CoordHeadV2, CoordHeadV2Cfg
    from la.runner.rundir import create_run_dir, git_info, hostname_short

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    meta_tr, meta_va = v1t.read_meta(args.train), v1t.read_meta(args.val)
    v1t.check_pair(meta_tr, meta_va)
    if meta_tr.get("vis_pool", 1) != meta_va.get("vis_pool", 1):
        raise ValueError("train and val visual states use different --vis-pool")
    tr = load_split(args.train, meta_tr, mmap=not args.no_mmap)
    va = load_split(args.val, meta_va, mmap=not args.no_mmap)
    assert_disjoint({"train": v1t.sample_keys(tr), "heldout": v1t.sample_keys(va)})
    halves = v1t.val_halves(va["samples"])
    for hf in v1t.HALVES:
        if not any(halves[si] == hf for si in va["sample"].tolist()):
            raise ValueError(f"val too small: no block in the {hf!r} half")
    by_ds = ds_index(tr)
    weights = parse_weights(args.ds_weights, by_ds)
    run_dir = args.run_dir or create_run_dir("c3_head_v2")
    os.makedirs(run_dir, exist_ok=True)
    print(f"[c3_v2] run dir {run_dir}", flush=True)
    print(f"[c3_v2] train {tr['h'].shape[0]} boxes / {len(tr['samples'])} images "
          f"({ {k: len(v) for k, v in by_ds.items()} }), val {va['h'].shape[0]} / {len(va['samples'])}",
          flush=True)

    w_coord = read_w_coord()
    if w_coord.shape[1] != tr["h"].shape[2]:
        raise RuntimeError(f"hidden size mismatch: weights {w_coord.shape[1]} vs shards {tr['h'].shape[2]}")
    cfg = CoordHeadV2Cfg(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                         dropout=args.dropout, kl_weight=args.kl_weight, label_sigma=args.label_sigma,
                         offset_weight=args.offset_weight)
    head = CoordHeadV2(w_coord.float(), tr["bank"].dim, cfg).to(args.device)
    v1 = load_v1(args.v1_head, w_coord, args.device) if args.v1_head else None
    n_params = sum(p.numel() for p in head.parameters())
    steps = args.steps_per_epoch or max(1, len(tr["samples"]) // args.samples_per_step)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps,
                                                pct_start=0.05)
    select = {"half": "select", "arm": SELECT_ARM, "metric": SELECT_METRIC}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"args": vars(args), "head": asdict(cfg), "n_params": n_params, "steps_per_epoch": steps,
                   "ds_weights": weights, "n_train": tr["h"].shape[0], "n_val": va["h"].shape[0],
                   "select": select, "hostname": hostname_short(), **git_info(),
                   "train_meta": {k: v for k, v in meta_tr.items() if k != "shards"},
                   "val_meta": {k: v for k, v in meta_va.items() if k != "shards"}}, f, indent=2)
    print(f"[c3_v2] head {n_params / 1e6:.2f} M params, {steps} steps/epoch", flush=True)

    base = evaluate(head, va, args.device, halves, v1)
    check_epoch0(base)
    print(f"[c3_v2] epoch 0 check passed ({base['changed']['n_blocks']} val blocks)", flush=True)
    print(f"[c3_v2] epoch 0 report mIoU: {arms_line(base['report']['ALL'], 'mean_iou_target')}", flush=True)
    best, best_ep, best_val, bad = -math.inf, 0, base, 0
    log = open(os.path.join(run_dir, "metrics.jsonl"), "w")
    log.write(json.dumps({"epoch": 0, "val": base}) + "\n")
    log.flush()
    for ep in range(1, args.epochs + 1):
        head.train()
        p_ss = ss_prob(ep, args.ss_max, args.ss_ramp)
        t0, acc = time.time(), {}
        for _ in range(steps):
            sidx, blists = draw_step(rng, by_ds, weights, tr["blocks"], args.samples_per_step,
                                     args.blocks_per_sample)
            parts = train_step(head, opt, tr, sidx, blists, args.device, p_ss, gen)
            sched.step()
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + v / steps
        val = evaluate(head, va, args.device, halves, v1)
        sel = val["select"]["ALL"][SELECT_ARM][SELECT_METRIC]
        rec = {"epoch": ep, "p_ss": p_ss, **{f"train_{k}": v for k, v in acc.items()},
               "seconds": round(time.time() - t0, 1), "select": sel, "val": val}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if sel > best + args.min_delta or best_ep == 0:
            best, best_ep, best_val, bad = sel, ep, val, 0
            torch.save({"state_dict": head.state_dict(), "cfg": asdict(cfg), "d_vis": tr["bank"].dim,
                        "vis_pool": meta_tr.get("vis_pool", 1), "epoch": ep, "select": select,
                        "select_value": sel}, os.path.join(run_dir, "head.pt"))
        else:
            bad += 1
        r = val["report"]["ALL"]
        print(f"[c3_v2] epoch {ep} p_ss {p_ss:.2f} loss {acc['loss']:.4f} (ce {acc['ce']:.4f} kl "
              f"{acc['kl']:.4f}) | select {sel:.4f} (best {best:.4f} @ {best_ep}) | {val['changed']}\n"
              f"[c3_v2]   report mIoU: {arms_line(r, 'mean_iou_target')}\n"
              f"[c3_v2]   report hit@0.95: {arms_line(r, 'hit_target@0.95')}\n"
              f"[c3_v2]   report franken: {arms_line(r, 'rate_franken')}", flush=True)
        if bad >= args.patience:
            print(f"[c3_v2] early stop: {bad} epochs without a gain > {args.min_delta}", flush=True)
            break
    log.close()
    final = {"select": {**select, "best_epoch": best_ep, "best": best,
                        "epoch0": base["select"]["ALL"][SELECT_ARM][SELECT_METRIC]},
             "report_epoch0": base["report"], "report_best": best_val["report"],
             "classes_epoch0": base["classes"], "classes_best": best_val["classes"],
             "deltas_best": {ds: deltas(by_arm) for ds, by_arm in best_val["report"].items()},
             "changed_best": best_val["changed"]}
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    d = final["deltas_best"]["ALL"]
    print(f"[c3_v2] done: best epoch {best_ep} (select {best:.4f}); report deltas mIoU: "
          + " ".join(f"{k} {v.get('mean_iou_target', math.nan):+.4f}" for k, v in d.items())
          + f"; {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
