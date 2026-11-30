#!/usr/bin/env python
"""NTP (AR stream) vs MTP (parallel block) coordinate precision on C3 shards (CPU only).

    python scripts/c3_ntp_vs_mtp.py --shards "$SHARED/cache/c3/heldout_ntp_v1" \
        --out-md results/c3_ntp_vs_mtp.md --out-json results/c3_ntp_vs_mtp.json

Needs shards written by scripts/c3_extract.py --ntp-window R (keys la.heads.streams.STREAM_KEYS).
All numbers are teacher-forced: MTP slots see the prefix up to the block anchor only; NTP slot
j also sees the GT coordinates 0..j-1 of the same box, so the x1 column is the like-for-like
comparison and y1..y2 favour NTP. Arms, each decoded per slot over the 1001 coordinates:
- mtp: stock fast (independent argmax of the block marginals).
- ntp: AR argmax per slot (teacher-forced).
- ntp@±r: keep the MTP draft, replace each slot by the NTP argmax within ±r bins of it
  (training-free C4-style re-scoring; NTP still teacher-forced on the GT previous slots).
- sum@±r: argmax of MTP + NTP log-probs within ±r bins of the MTP draft.
Metrics: slot accuracy exact / within 1 / within 2 bins (all slots and x1 only), mean |error|,
box mean IoU to the unrounded target and hit@0.5 / hit@0.95 (as results/c3_v1_diagnosis.md),
mean GT log-prob and mean coordinate mass (stream arms only), and the fraction of slots whose
GT bin lies within ±r of the MTP draft (the ceiling of any ±r re-scoring).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DATASET_ORDER = ("SROIE", "HierText", "DocLayNet", "COCO")
RESCORE_RADII = (1, 2)
NEED = ("bins", "cont", "sample", "mtp_argmax", "ntp_argmax", "mtp_win", "ntp_win",
        "mtp_gt_lp", "ntp_gt_lp")


def load(path: str) -> tuple[dict, dict]:
    """meta.json and the concatenated stream fields (+ per-record dataset) of a complete
    --ntp-window extraction."""
    import torch
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if not meta.get("complete"):
        raise ValueError(f"{path}: extraction not complete")
    R = int(meta.get("ntp_window") or (meta.get("args") or {}).get("ntp_window") or 0)
    if R < 1:
        raise ValueError(f"{path}: shards have no NTP stream (extract with --ntp-window R)")
    parts, datasets = [], []
    for e in meta["shards"]:
        sh = torch.load(os.path.join(path, e["file"]), map_location="cpu", mmap=True)
        missing = [k for k in NEED if k not in sh]
        if missing:
            raise ValueError(f"{e['file']}: missing {missing}")
        parts.append({k: sh[k] for k in NEED + tuple(k for k in ("mtp_coord_mass", "ntp_coord_mass")
                                                     if k in sh)})
        names = [s["dataset"] for s in sh["samples"]]
        datasets += [names[i] for i in sh["sample"].tolist()]
    data = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "sample"}
    data["dataset"] = datasets
    data["radius"] = R
    if data["mtp_win"].shape[-1] != 2 * R + 1:
        raise ValueError(f"window width {data['mtp_win'].shape[-1]} != 2R+1 for R={R}")
    return meta, data


def box_iou(a, b):
    """Row-wise IoU of [n, 4] boxes (same formula as la.heads.metrics.iou)."""
    import torch
    ix = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp(min=0)
    iy = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp(min=0)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]).clamp(min=0) * (x[:, 3] - x[:, 1]).clamp(min=0)  # noqa: E731
    union = area(a) + area(b) - inter
    return torch.where(union > 0, inter / union.clamp(min=1e-12), torch.zeros_like(union))


def window_pick(scores, draft, R: int, r: int):
    """scores [n, 4, 2R+1] centred on draft [n, 4]: argmax within ±r of the centre -> bins."""
    sub = scores[..., R - r:R + r + 1].float()
    return draft.long() + sub.argmax(-1) - r


def arms(d: dict) -> dict:
    R = d["radius"]
    out = {"mtp": d["mtp_argmax"].long(), "ntp": d["ntp_argmax"].long()}
    for r in RESCORE_RADII + ((R,) if R not in RESCORE_RADII else ()):
        if r > R:
            continue
        out[f"ntp@±{r}"] = window_pick(d["ntp_win"], d["mtp_argmax"], R, r)
        out[f"sum@±{r}"] = window_pick(d["mtp_win"].float() + d["ntp_win"].float(), d["mtp_argmax"], R, r)
    return out


def score(pred, bins, cont) -> dict:
    err = (pred - bins.long()).abs()
    iou = box_iou(pred.float(), cont.float())
    return {"n_boxes": int(pred.shape[0]),
            "slot_exact": float((err == 0).float().mean()),
            "slot_le1": float((err <= 1).float().mean()),
            "slot_le2": float((err <= 2).float().mean()),
            "x1_le1": float((err[:, 0] <= 1).float().mean()),
            "mean_abs_err": float(err.float().mean()),
            "miou": float(iou.mean()),
            "hit@0.5": float((iou >= 0.5).float().mean()),
            "hit@0.95": float((iou >= 0.95).float().mean())}


def analyze(d: dict) -> dict:
    import torch
    R = d["radius"]
    preds = arms(d)
    names = [n for n in DATASET_ORDER if n in set(d["dataset"])] + \
        sorted(set(d["dataset"]) - set(DATASET_ORDER))
    groups = {n: torch.tensor([x == n for x in d["dataset"]]) for n in names}
    groups["ALL"] = torch.ones(len(d["dataset"]), dtype=torch.bool)
    res: dict = {"radius": R, "datasets": {}}
    gt_err = (d["bins"].long() - d["mtp_argmax"].long()).abs()
    for n, m in groups.items():
        o: dict = {"arms": {}}
        for a, p in preds.items():
            o["arms"][a] = score(p[m], d["bins"][m], d["cont"][m])
        for s in ("mtp", "ntp"):
            o["arms"][s]["gt_logprob"] = float(d[f"{s}_gt_lp"][m].float().mean())
            if f"{s}_coord_mass" in d:
                o["arms"][s]["coord_mass"] = float(d[f"{s}_coord_mass"][m].float().mean())
        o["gt_in_mtp_window"] = {f"±{r}": float((gt_err[m] <= r).float().mean())
                                 for r in sorted({1, 2, R})}
        res["datasets"][n] = o
    return res


def fmt_md(res: dict, meta: dict, path: str) -> str:
    R = res["radius"]
    cols = ("slot_exact", "slot_le1", "slot_le2", "x1_le1", "mean_abs_err", "miou", "hit@0.5", "hit@0.95")
    hdr = ("exact", "≤1", "≤2", "x1 ≤1", "mean |err|", "mIoU", "hit@0.5", "hit@0.95")
    lines = ["# C3 check: NTP vs MTP coordinate precision (teacher-forced)", "",
             f"Shards: `{path}` (git {str(meta.get('git_commit', '?'))[:7]}"
             f"{' dirty' if meta.get('git_dirty') else ''}, {meta.get('n_records')} box blocks, "
             f"window R={R}). Script: `scripts/c3_ntp_vs_mtp.py`.", "",
             "NTP slot j sees the GT coordinates 0..j-1 of its box: the x1 column is the fair "
             "comparison, y1..y2 favour NTP. `ntp@±r` / `sum@±r` keep the MTP draft and re-pick "
             "each slot within ±r bins by NTP log-prob / by MTP + NTP log-prob.", "",
             "| Dataset | arm | n | " + " | ".join(hdr) + " | GT logp | coord mass |",
             "|---|---|---|" + "---|" * (len(hdr) + 2)]
    for n, o in res["datasets"].items():
        for a, s in o["arms"].items():
            vals = [f"{s[c]:.3f}" if c != "mean_abs_err" else f"{s[c]:.2f}" for c in cols]
            gl = f"{s['gt_logprob']:.2f}" if "gt_logprob" in s else ""
            cm = f"{s['coord_mass']:.3f}" if "coord_mass" in s else ""
            lines.append(f"| {n} | {a} | {s['n_boxes']} | " + " | ".join(vals) + f" | {gl} | {cm} |")
    lines += ["", "GT bin within ±r of the MTP draft (ceiling of ±r re-scoring), share of slots:", "",
              "| Dataset | " + " | ".join(next(iter(res["datasets"].values()))["gt_in_mtp_window"]) + " |",
              "|---|" + "---|" * len(next(iter(res["datasets"].values()))["gt_in_mtp_window"])]
    for n, o in res["datasets"].items():
        lines.append(f"| {n} | " + " | ".join(f"{v:.3f}" for v in o["gt_in_mtp_window"].values()) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards", required=True, help="c3_extract --ntp-window output dir")
    ap.add_argument("--out-md", help="write the markdown table here (e.g. results/c3_ntp_vs_mtp.md)")
    ap.add_argument("--out-json", help="write the full numbers here")
    args = ap.parse_args()
    meta, d = load(args.shards)
    res = analyze(d)
    md = fmt_md(res, meta, args.shards)
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
