#!/usr/bin/env python
"""Train the C3 coordinate head on shards from scripts/c3_extract.py (backbone never loaded).

    python scripts/c3_train.py --train "$SHARED/cache/c3/train_v1" --val "$SHARED/cache/c3/heldout_v1"

Both dirs must be complete extractions (meta.json "complete": true) with split train and
heldout, the same split rule (split_seed, heldout_frac), box order and max_seq_len, and no
sample in common. Only the shards listed in meta.json are loaded.

Writes runs/<host>/<stamp>_c3_head/: config.json (args, provenance, both meta.json),
metrics.jsonl (one line per epoch), head.pt (selected epoch), final.json.

Validation is teacher-forced and greedy. Every box block is decoded by five arms:
  stock                independent argmax per slot (what stock fast does)
  stock_ordered        the same marginals under x2 >= x1, y2 >= y1
  head_bins_unordered  the head's sequential bins without that rule
  head_bins            the head's sequential bins with it
  head                 head_bins + the learned sub-bin offset
so head_bins_unordered - stock and head_bins - stock_ordered measure the intra-block
dependency, stock_ordered - stock the training-free ordering rule and head - head_bins the
offset (PAIRS). At epoch 0 the zero-initialised head must equal its stock arms exactly, or
the run stops. Each block is scored against its target (primary metrics) and against the
boxes of its own <ref> group from its position on (la.heads.metrics). A fixed hash splits
the val samples into a 'select' half, where the epoch with the best head_bins mean IoU to
the target is chosen, and a 'report' half, where every arm is reported without that
selection bias.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

ARMS = ("stock", "stock_ordered", "head_bins_unordered", "head_bins", "head")
PAIRS = {"dependency": ("head_bins_unordered", "stock"),         # (a, b): a - b isolates one effect
         "dependency_ordered": ("head_bins", "stock_ordered"),
         "ordering": ("stock_ordered", "stock"),
         "offset": ("head", "head_bins")}
# Selected on the head's bins, so the epoch is not picked for its offset or ordering gain.
SELECT_ARM, SELECT_METRIC = "head_bins", "mean_iou_target"
PAIR_ARGS = ("split_seed", "heldout_frac", "order", "max_seq_len")   # train and val must agree
HALVES = ("select", "report")


def read_meta(path: str) -> dict:
    """meta.json of a finished c3_extract run, checked for format and internal consistency."""
    from la.heads.features import SHARD_FORMAT
    p = os.path.join(path, "meta.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing: not a c3_extract output, or one that never started")
    with open(p, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != SHARD_FORMAT:
        raise ValueError(f"{p}: format {meta.get('format')!r} != {SHARD_FORMAT!r}; re-extract")
    if meta.get("complete") is not True:
        raise ValueError(f"{p}: extraction not complete ({meta.get('n_shards')} shards so far); "
                         f"finish it with c3_extract.py <same args> --resume")
    shards = meta.get("shards") or []
    if len(shards) != meta.get("n_shards") or sum(s["n_records"] for s in shards) != meta.get("n_records"):
        raise ValueError(f"{p}: shard list does not add up to n_shards={meta.get('n_shards')}, "
                         f"n_records={meta.get('n_records')}")
    return meta


def check_pair(train_meta: dict, val_meta: dict) -> None:
    """--train and --val must be the train and heldout side of one split and one layout."""
    ta, va = train_meta.get("args") or {}, val_meta.get("args") or {}
    problems = []
    if ta.get("split") != "train":
        problems.append(f"--train has split {ta.get('split')!r}, not 'train'")
    if va.get("split") != "heldout":
        problems.append(f"--val has split {va.get('split')!r}, not 'heldout'")
    problems += [f"{k}: train {ta.get(k)!r} != val {va.get(k)!r}" for k in PAIR_ARGS if ta.get(k) != va.get(k)]
    if train_meta.get("hidden_size") != val_meta.get("hidden_size"):
        problems.append(f"hidden_size: train {train_meta.get('hidden_size')} != val {val_meta.get('hidden_size')}")
    if problems:
        raise ValueError("train/val shards do not match: " + "; ".join(problems))


def load_shards(path: str, meta: dict) -> dict:
    """Exactly the shards listed in meta.json, with record counts and groups checked."""
    import torch
    listed = [s["file"] for s in meta["shards"]]
    if not listed:
        raise ValueError(f"{path}: meta.json lists no shards")
    stray = sorted({os.path.basename(f) for f in glob.glob(os.path.join(path, "shard_*.pt"))} - set(listed))
    if stray:
        print(f"[c3_train] WARNING: {path}: ignoring {len(stray)} shard files not in meta.json, "
              f"e.g. {stray[:3]}", flush=True)
    parts = []
    for s in meta["shards"]:
        p = torch.load(os.path.join(path, s["file"]), map_location="cpu")
        if int(p["k"].shape[0]) != s["n_records"] or len(p["samples"]) != s["n_samples"]:
            raise ValueError(f"{path}/{s['file']}: {p['k'].shape[0]} records / {len(p['samples'])} "
                             f"samples, meta.json says {s['n_records']} / {s['n_samples']}")
        parts.append(p)
    samples, offs = [], []
    for p in parts:
        offs.append(len(samples))
        samples.extend(p["samples"])
    out = {k: torch.cat([p[k] for p in parts]) for k in ("h", "bins", "cont", "k", "group")}
    out["sample"] = torch.cat([p["sample"].long() + o for p, o in zip(parts, offs)])
    out["samples"] = samples
    for i, (si, k, g) in enumerate(zip(out["sample"].tolist(), out["k"].tolist(), out["group"].tolist())):
        smp = samples[si]
        if not 0 <= k < len(smp["cont"]) or smp["group"][k] != g:
            raise ValueError(f"{path}: record {i} (k={k}, group={g}) does not fit sample "
                             f"{smp['dataset']}/{smp['sample_id']}")
    return out


def sample_keys(data: dict) -> list[str]:
    return [f"{s['dataset']}/{s['sample_id']}" for s in data["samples"]]


def val_halves(samples: list[dict]) -> list[str]:
    """'select' or 'report' per val sample, from a fixed hash of (dataset, sample_id)."""
    out = []
    for s in samples:
        h = hashlib.sha256(f"c3_val_half:{s['dataset']}:{s['sample_id']}".encode()).digest()
        out.append(HALVES[h[0] >> 7])
    return out


def predict_arms(head, h_all, device: str, batch: int = 1024) -> dict:
    """Greedy predictions [N, 4] (bin units, CPU fp32) of every arm in ARMS."""
    import torch
    from la.heads.coord_head import independent_decode, ordered_independent_decode
    head.eval()
    out: dict[str, list] = {a: [] for a in ARMS}
    with torch.no_grad():
        for s in range(0, h_all.shape[0], batch):
            h = h_all[s:s + batch].to(device)
            base = head.base_logits(h)
            out["stock"].append(independent_decode(base).cpu())
            out["stock_ordered"].append(ordered_independent_decode(base).cpu())
            out["head_bins_unordered"].append(head.decode(h, ordered=False)[0].cpu())
            bins, cont = head.decode(h)
            out["head_bins"].append(bins.cpu())
            out["head"].append(cont.cpu())
    return {a: torch.cat(v).float() for a, v in out.items()}


def score_arms(preds: dict, data: dict, halves: list[str]) -> dict:
    """{half: {dataset | "ALL": {arm: summary}}}; remaining = same-group boxes from k on."""
    from la.heads.metrics import remaining_boxes, score_block, summarize
    rows = {a: v.tolist() for a, v in preds.items()}
    scores: dict[str, dict[str, dict[str, list]]] = {}
    for i, (si, k) in enumerate(zip(data["sample"].tolist(), data["k"].tolist())):
        smp = data["samples"][si]
        remaining = remaining_boxes(smp["cont"], smp["group"], k)
        per = scores.setdefault(halves[si], {}).setdefault(smp["dataset"], {a: [] for a in rows})
        for a in rows:
            per[a].append(score_block(rows[a][i], remaining))
    out: dict[str, dict] = {}
    for half, by_ds in scores.items():
        o = {ds: {a: summarize(v) for a, v in per.items()} for ds, per in sorted(by_ds.items())}
        o["ALL"] = {a: summarize([x for per in by_ds.values() for x in per[a]]) for a in rows}
        out[half] = o
    return out


def evaluate(head, data: dict, device: str, halves: list[str], batch: int = 1024) -> dict:
    """score_arms per half, plus "changed": blocks whose head bins differ from the matched
    stock arm (all 0 at epoch 0 by construction; later, how often the head overrides stock)."""
    preds = predict_arms(head, data["h"], device, batch)
    out = score_arms(preds, data, halves)
    out["changed"] = {
        "n_blocks": int(preds["stock"].shape[0]),
        "head_bins_unordered_vs_stock": int((preds["head_bins_unordered"] != preds["stock"]).any(-1).sum()),
        "head_bins_vs_stock_ordered": int((preds["head_bins"] != preds["stock_ordered"]).any(-1).sum())}
    return out


def check_epoch0(ev: dict) -> None:
    """The zero-initialised head must reproduce its stock arms exactly, else the matched
    comparison (and the head's starting point) is broken."""
    ch = ev["changed"]
    if ch["head_bins_unordered_vs_stock"] or ch["head_bins_vs_stock_ordered"]:
        raise RuntimeError(f"epoch 0: the zero-initialised head differs from its stock arm: {ch}")


def deltas(by_arm: dict) -> dict:
    """{pair: {metric: a - b}} over the primary (target-based) metrics, for PAIRS."""
    from la.heads.metrics import PRIMARY_KEYS
    out = {}
    for name, (a, b) in PAIRS.items():
        sa, sb = by_arm.get(a, {}), by_arm.get(b, {})
        out[name] = {m: sa[m] - sb[m] for m in PRIMARY_KEYS if m in sa and m in sb}
    return out


def arms_line(by_arm: dict, key: str) -> str:
    return " ".join(f"{a} {by_arm[a][key]:.4f}" for a in ARMS if key in by_arm.get(a, {}))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--offset-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be >= 1")

    import torch
    from la.data.splits import assert_disjoint
    from la.heads.coord_head import CoordHead, CoordHeadCfg
    from la.runner.rundir import create_run_dir, git_info, hostname_short
    from la import tokens as T
    from safetensors import safe_open

    torch.manual_seed(args.seed)
    meta_tr, meta_va = read_meta(args.train), read_meta(args.val)
    check_pair(meta_tr, meta_va)
    tr, va = load_shards(args.train, meta_tr), load_shards(args.val, meta_va)
    assert_disjoint({"train": sample_keys(tr), "heldout": sample_keys(va)})
    halves = val_halves(va["samples"])
    sizes = {hf: {"samples": halves.count(hf), "blocks": 0} for hf in HALVES}
    for si in va["sample"].tolist():
        sizes[halves[si]]["blocks"] += 1
    if any(v["blocks"] == 0 for v in sizes.values()):
        raise ValueError(f"val too small for a select/report split: {sizes}")
    run_dir = create_run_dir("c3_head")
    print(f"[c3_train] run dir {run_dir}", flush=True)
    print(f"[c3_train] train {tr['h'].shape[0]} boxes / {len(tr['samples'])} samples, "
          f"val {va['h'].shape[0]} / {len(va['samples'])} (halves {sizes})", flush=True)

    # Rows <0>..<1000> of the lm_head that produced the shards' stock logits (read directly,
    # so training never loads the 3B backbone).
    key = "language_model.lm_head.weight"
    with open(os.path.join(os.environ["LA_MODEL_DIR"], "model.safetensors.index.json")) as f:
        shard_file = json.load(f)["weight_map"][key]
    with safe_open(os.path.join(os.environ["LA_MODEL_DIR"], shard_file), "pt") as sf:
        w_coord = sf.get_slice(key)[T.COORD_START:T.COORD_END + 1]
    if w_coord.shape[1] != tr["h"].shape[2]:
        raise RuntimeError(f"hidden size mismatch: weights {w_coord.shape[1]} vs shards {tr['h'].shape[2]}")

    cfg = CoordHeadCfg(d_model=args.d_model, n_layers=args.layers, offset_weight=args.offset_weight)
    head = CoordHead(w_coord.float(), cfg).to(args.device)
    n_params = sum(p.numel() for p in head.parameters())
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n = tr["h"].shape[0]
    steps = args.epochs * ((n + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    select = {"half": "select", "arm": SELECT_ARM, "metric": SELECT_METRIC}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"args": vars(args), "head": asdict(cfg), "n_params": n_params, "n_train": n,
                   "n_val": va["h"].shape[0], "val_halves": sizes, "select": select,
                   "hostname": hostname_short(), **git_info(),
                   "train_meta": meta_tr, "val_meta": meta_va}, f, indent=2)

    base = evaluate(head, va, args.device, halves)
    check_epoch0(base)
    print(f"[c3_train] epoch 0 check passed: head_bins_unordered == stock and head_bins == "
          f"stock_ordered on all {base['changed']['n_blocks']} val blocks", flush=True)
    print(f"[c3_train] epoch 0 report mIoU: {arms_line(base['report']['ALL'], 'mean_iou_target')}", flush=True)
    best, best_ep, best_val = -math.inf, 0, base
    log = open(os.path.join(run_dir, "metrics.jsonl"), "w")
    log.write(json.dumps({"epoch": 0, "val": base}) + "\n")
    for ep in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(n)
        t0, tot, parts = time.time(), 0.0, {"ce": 0.0, "offset": 0.0}
        for s in range(0, n, args.batch):
            idx = perm[s:s + args.batch]
            loss, p = head.loss(tr["h"][idx].to(args.device), tr["bins"][idx].long().to(args.device),
                                tr["cont"][idx].to(args.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
            for k in parts:
                parts[k] += p[k] * len(idx)
        val = evaluate(head, va, args.device, halves)
        sel = val["select"]["ALL"][SELECT_ARM][SELECT_METRIC]
        rec = {"epoch": ep, "train_loss": tot / n, **{f"train_{k}": v / n for k, v in parts.items()},
               "seconds": round(time.time() - t0, 1), "select": sel, "val": val}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if sel > best:
            best, best_ep, best_val = sel, ep, val
            torch.save({"state_dict": head.state_dict(), "cfg": asdict(cfg), "epoch": ep, "select": select,
                        "select_value": sel}, os.path.join(run_dir, "head.pt"))
        r = val["report"]["ALL"]
        print(f"[c3_train] epoch {ep} loss {rec['train_loss']:.4f} | select {SELECT_ARM} {SELECT_METRIC} "
              f"{sel:.4f} (best {best:.4f} @ {best_ep}) | changed vs stock {val['changed']}", flush=True)
        print(f"[c3_train]   report mIoU: {arms_line(r, 'mean_iou_target')}\n"
              f"[c3_train]   report hit@0.95: {arms_line(r, 'hit_target@0.95')}\n"
              f"[c3_train]   report franken: {arms_line(r, 'rate_franken')}", flush=True)
    log.close()
    final = {"select": {**select, "best_epoch": best_ep, "best": best,
                        "epoch0": base["select"]["ALL"][SELECT_ARM][SELECT_METRIC]},
             "val_halves": sizes,
             "report_epoch0": base["report"], "report_best": best_val["report"],
             "deltas_best": {ds: deltas(by_arm) for ds, by_arm in best_val["report"].items()},
             "changed_best": best_val["changed"]}
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    d = final["deltas_best"]["ALL"]
    print(f"[c3_train] done: best epoch {best_ep} (select {SELECT_ARM} {SELECT_METRIC} {best:.4f}); "
          f"report deltas mIoU: " + " ".join(f"{k} {v.get('mean_iou_target', math.nan):+.4f}" for k, v in d.items())
          + f"; {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
