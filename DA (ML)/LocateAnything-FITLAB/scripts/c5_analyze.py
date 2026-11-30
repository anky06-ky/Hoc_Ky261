#!/usr/bin/env python
"""C5 error analysis of box predictions (CPU only): what kind of false positive each mode makes.

  python scripts/c5_analyze.py --runs RUN_DIR [...] [--out results/c5_dev.md]

Each run's samples come from its config.yaml (datasets, subset, limit), as scripts/score.py
does. Records: pass_idx 0, the config's seeds plus greedy; errored records score as empty.
Predictions are the LA-eval groups of `raw_answer` (`la.parse.la_eval_groups`), clamped to
pixels like LA-eval. Ignored GT is dropped. OCR is matched class-agnostic (labels are
transcriptions); other tasks within the normalized category. For OCR, `F1@0.5 +text` also
requires the alpha-normalized transcription to match (as LA-eval's compat keys do), so the
gap between it and F1@0.5 is the recognition error, not a localization one.

Per image, predictions are matched one-to-one to GT greedily by IoU (>= 0.5). Every
prediction gets one kind:
  tp     matched;
  dup    IoU >= 0.5 with a GT that a better prediction already took;
  franken  no GT at IoU >= 0.5, but its x-interval matches one GT and its y-interval another,
         with no single GT matching both (`la.heads.metrics.score_block`);
  loc    best IoU in [0.1, 0.5): a badly placed box of a real object;
  bg     best IoU < 0.1.
F1 here is this one-to-one F1 at 0.5 and 0.95 (`f1_50`, `f1_95`), not the LA-eval compat
metric of results/p1_dev.md; it is used to split the fast-vs-slow gap by error kind. The gap
split replaces, in fast's counts, one FP kind (or FN) by slow's rate per GT and reports the
F1@0.5 recovered.

Bin error: for TPs, |pred bin - GT bin| per coordinate with GT bins = px * 1000 / size.
`snap2` is the F1@0.95 after moving every TP coordinate within 2 bins of its GT onto the GT,
i.e. the ceiling of a perfect sub-bin refinement (C3) and of P3's k=2 acceptance.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from la.heads.metrics import iou, score_block  # noqa: E402
from la.metrics.geometry import la_clamp_box  # noqa: E402
from la.metrics.textnorm import normalize_category_name  # noqa: E402
from la.parse import la_eval_groups  # noqa: E402

KINDS = ("tp", "dup", "franken", "loc", "bg")
MODE_ORDER = {"fast": 0, "hybrid": 1, "slow": 2}


def match_image(preds: Sequence[tuple[str, list[float]]], gts: Sequence[tuple[str, list[float]]],
                agnostic: bool) -> tuple[list[str], list[Optional[int]], list[float]]:
    """(kind per pred, matched GT index per pred or None, IoU with that GT or best IoU).

    preds/gts are (label, xyxy). Greedy one-to-one at IoU >= 0.5, highest IoU first.
    """
    key = (lambda s: "") if agnostic else normalize_category_name
    pk = [key(l) for l, _ in preds]
    gk = [key(l) for l, _ in gts]
    pairs = []
    best = [0.0] * len(preds)
    for i, (_, p) in enumerate(preds):
        for j, (_, g) in enumerate(gts):
            if pk[i] != gk[j]:
                continue
            v = iou(p, g)
            best[i] = max(best[i], v)
            if v >= 0.5:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    kind: list[Optional[str]] = [None] * len(preds)
    gt_of: list[Optional[int]] = [None] * len(preds)
    taken = set()
    for v, i, j in pairs:
        if kind[i] is None and j not in taken:
            kind[i], gt_of[i] = "tp", j
            taken.add(j)
            best[i] = v
    for i, (_, p) in enumerate(preds):
        if kind[i] is not None:
            continue
        if best[i] >= 0.5:
            kind[i] = "dup"
            continue
        same = [g for (_, g), k in zip(gts, gk) if k == pk[i]]
        if same and score_block(p, same).kind == "franken":
            kind[i] = "franken"
        else:
            kind[i] = "loc" if best[i] >= 0.1 else "bg"
    return kind, gt_of, best  # type: ignore[return-value]


def _f1(tp: float, n_pred: float, n_gt: float) -> float:
    d = n_pred + n_gt
    return 2 * tp / d if d > 0 else math.nan


def _to_bins(b: Sequence[float], w: float, h: float) -> list[float]:
    return [b[0] * 1000 / w, b[1] * 1000 / h, b[2] * 1000 / w, b[3] * 1000 / h]


def _from_bins(b: Sequence[float], w: float, h: float) -> list[float]:
    return [b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000]


def analyze_record(raw: Optional[str], wh: tuple[float, float], gts, agnostic: bool) -> dict:
    """Counts of one prediction record against its GT list [(label, xyxy px)]."""
    w, h = wh
    preds = []
    if raw:
        for label, boxes in la_eval_groups(raw):
            for b in boxes:
                if len(b) == 4:
                    preds.append((label, la_clamp_box(b, w, h)))
    kind, gt_of, best = match_image(preds, gts, agnostic)
    c = defaultdict(float)
    c["n_pred"], c["n_gt"] = len(preds), len(gts)
    for k in kind:
        c[k] += 1
    errs = []
    for i, j in enumerate(gt_of):
        if j is None:
            continue
        p, g = preds[i][1], gts[j][1]
        v = iou(p, g)
        c["tp_text"] += normalize_category_name(preds[i][0]) == normalize_category_name(gts[j][0])
        c["tp95"] += v >= 0.95
        pb, gb = _to_bins(p, w, h), _to_bins(g, w, h)
        e = [abs(a - b) for a, b in zip(pb, gb)]
        errs.extend(e)
        snapped = [gb[k] if e[k] <= 2.0 else pb[k] for k in range(4)]
        c["tp95_snap2"] += iou(_from_bins(snapped, w, h), g) >= 0.95
        if v < 0.95:
            c["tp_lt95"] += 1
            c["tp_lt95_within2"] += max(e) <= 2.0
    # Near-duplicate predictions: pairs of predictions with IoU >= 0.8 (any label).
    nd = 0
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            if iou(preds[i][1], preds[j][1]) >= 0.8:
                nd += 1
                break
    c["near_dup"] = nd
    c["err_n"] = len(errs)
    c["err_le1"] = sum(e <= 1.0 for e in errs)
    c["err_le2"] = sum(e <= 2.0 for e in errs)
    c["err_le5"] = sum(e <= 5.0 for e in errs)
    return c


def _load(run_dir: str):
    from la.config import load_config
    from la.data.registry import load_dataset
    from la.schemas import read_preds

    cfg = load_config(str(Path(run_dir) / "config.yaml"))
    samples = {}
    for name in cfg.data.datasets:
        for s in load_dataset(name, cfg.data.subset, cfg.data.limit, require_images=False):
            samples[(s.dataset, s.sample_id)] = s
    seeds = set(cfg.generation.seeds)
    recs = {}
    for r in read_preds(str(Path(run_dir) / "preds.jsonl")):
        if (r.dataset, r.sample_id) not in samples or r.pass_idx != 0:
            continue
        if not r.greedy and r.seed not in seeds:
            continue
        recs[(r.dataset, r.mode, r.variant, r.seed, r.greedy, r.sample_id)] = r   # last wins
    return samples, recs


def analyze_runs(run_dirs: Sequence[str]) -> dict[tuple, dict]:
    """(dataset, mode, greedy) -> summed counts plus n_runs (seeds) and n_images."""
    out: dict[tuple, dict] = {}
    for rd in run_dirs:
        samples, recs = _load(rd)
        for (ds, mode, variant, seed, greedy, sid), r in recs.items():
            if variant != "stock":
                continue
            s = samples[(ds, sid)]
            gts = [(g.label, [float(v) for v in g.xyxy]) for g in s.gt
                   if g.kind == "box" and g.xyxy is not None and not g.ignore]
            wh = (float(r.image_wh[0]), float(r.image_wh[1])) if r.image_wh and r.image_wh[0] > 0 \
                else (float(s.width), float(s.height))
            c = analyze_record(None if r.error else r.raw_answer, wh, gts, s.task == "ocr")
            acc = out.setdefault((ds, mode, greedy), defaultdict(float))
            for k, v in c.items():
                acc[k] += v
            acc["n_records"] += 1
            acc.setdefault("_seeds", set()).add(seed)
    return out


def _rates(c: dict) -> dict:
    g = c["n_gt"] or math.nan
    p = c["n_pred"] or math.nan
    fn = c["n_gt"] - c["tp"]
    r = {
        "f1_50": 100 * _f1(c["tp"], c["n_pred"], c["n_gt"]),
        "f1_95": 100 * _f1(c["tp95"], c["n_pred"], c["n_gt"]),
        "f1_95_snap2": 100 * _f1(c["tp95_snap2"], c["n_pred"], c["n_gt"]),
        "pred_per_gt": c["n_pred"] / g,
        "fn_per_100gt": 100 * fn / g,
        "text_ok_pct": 100 * c["tp_text"] / (c["tp"] or math.nan),
        "f1_50_text": 100 * _f1(c["tp_text"], c["n_pred"], c["n_gt"]),
        "near_dup_pct": 100 * c["near_dup"] / p,
        "lt95_within2_pct": 100 * c["tp_lt95_within2"] / (c["tp_lt95"] or math.nan),
        "err_le1_pct": 100 * c["err_le1"] / (c["err_n"] or math.nan),
        "err_le2_pct": 100 * c["err_le2"] / (c["err_n"] or math.nan),
        "err_le5_pct": 100 * c["err_le5"] / (c["err_n"] or math.nan),
    }
    for k in KINDS:
        r[f"{k}_pct_pred"] = 100 * c[k] / p
        r[f"{k}_per_100gt"] = 100 * c[k] / g
    return r


def gap_split(fast: dict, slow: dict) -> dict:
    """F1@0.5 points of the fast-vs-slow gap recovered by giving fast slow's rate per GT of
    one error kind (FPs: dup/franken/loc/bg; FN: missed GT, recovered as TPs)."""
    base = _f1(fast["tp"], fast["n_pred"], fast["n_gt"])
    scale = fast["n_gt"] / slow["n_gt"]
    out = {"gap": 100 * (_f1(slow["tp"], slow["n_pred"], slow["n_gt"]) - base)}
    for k in ("dup", "franken", "loc", "bg"):
        delta = fast[k] - slow[k] * scale
        out[k] = 100 * (_f1(fast["tp"], fast["n_pred"] - delta, fast["n_gt"]) - base)
    fn_f = fast["n_gt"] - fast["tp"]
    fn_s = (slow["n_gt"] - slow["tp"]) * scale
    gain = max(0.0, fn_f - fn_s)
    out["fn"] = 100 * (_f1(fast["tp"] + gain, fast["n_pred"] + gain, fast["n_gt"]) - base)
    return out


def _fmt(v: float, d: int = 1) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def render(res: dict[tuple, dict], run_dirs: Sequence[str]) -> str:
    lines = ["# c5_dev — error kinds of box predictions (P1 dev, stock checkpoint)", "",
             "Runs: " + ", ".join(run_dirs), "",
             "Sampled rows pool seeds 0-2 (config seeds); greedy rows are one run. "
             "F1 is one-to-one greedy-match F1 x100 (not the LA-eval compat metric of "
             "results/p1_dev.md). Kinds as % of predictions; see scripts/c5_analyze.py.", "",
             "| dataset | mode | greedy | imgs | pred/GT | F1@0.5 | F1@0.95 | F1@0.95 snap≤2 | "
             "F1@0.5 +text | TP text ok % | tp % | dup % | franken % | loc % | bg % | missed GT % | near-dup % | "
             "TP coord err ≤1 / ≤2 / ≤5 bin % | TP<0.95 fixable ≤2 bin % |",
             "|" + "---|" * 19]
    keys = sorted(res, key=lambda k: (k[0], k[2], MODE_ORDER.get(k[1], 9)))
    for k in keys:
        c = res[k]
        r = _rates(c)
        n_img = int(c["n_records"] / max(1, len(c["_seeds"])))
        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]} | {n_img} | {_fmt(r['pred_per_gt'], 2)} | "
            f"{_fmt(r['f1_50'])} | {_fmt(r['f1_95'])} | {_fmt(r['f1_95_snap2'])} | "
            f"{_fmt(r['f1_50_text'])} | {_fmt(r['text_ok_pct'])} | "
            + " | ".join(_fmt(r[f'{x}_pct_pred']) for x in KINDS)
            + f" | {_fmt(r['fn_per_100gt'])} | {_fmt(r['near_dup_pct'])} | "
            f"{_fmt(r['err_le1_pct'], 0)} / {_fmt(r['err_le2_pct'], 0)} / {_fmt(r['err_le5_pct'], 0)} | "
            f"{_fmt(r['lt95_within2_pct'])} |")
    lines += ["", "## Fast-vs-slow F1@0.5 gap split (sampled seeds)", "",
              "Points of F1@0.5 fast would gain by having slow's rate per GT of one error kind "
              "(not additive).", "",
              "| dataset | gap slow−fast | dup | franken | loc | bg | missed GT |",
              "|---|---|---|---|---|---|---|"]
    for ds in sorted({k[0] for k in res}):
        f, s = res.get((ds, "fast", False)), res.get((ds, "slow", False))
        if not f or not s:
            continue
        g = gap_split(f, s)
        lines.append(f"| {ds} | {_fmt(g['gap'])} | " + " | ".join(
            _fmt(g[x]) for x in ("dup", "franken", "loc", "bg", "fn")) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    md = render(analyze_runs(a.runs), a.runs)
    if a.out:
        Path(a.out).write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
