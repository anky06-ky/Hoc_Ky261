#!/usr/bin/env python
"""Snapshot of partial P1 dev scores while the runs are still going.

Re-scores every `*p1_dev*` run dir offline (scripts/score.py, the runner's own metric code) and writes
a dated snapshot next to them, without touching the run dirs:

    runs/<host>/p1_partial/<YYYYmmdd-HHMM>/{metrics_<run>.json, summary.md}

Usage: python scripts/p1_partial.py [--runs-root runs/<host>] [--paper]
CPU only; safe to run while the GPU job is writing preds.jsonl (score.py reads whole lines only).
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Table 12, F1@mIoU x100: fast / hybrid / slow
PAPER = {"SROIE": (38.8, 39.3, 64.4), "HierText": (28.8, 29.1, 43.2), "DocLayNet": (67.2, 77.7, 80.4),
         "Dense200": (46.8, 61.3, 61.5), "COCO": (52.2, 54.7, 55.1)}
MODES = ("fast", "hybrid", "slow")


def _pct(x: dict | None, key: str = "mean") -> float | None:
    return None if not x or x.get(key) is None else 100 * x[key]


def _fmt(v: float | None, sd: float | None = None) -> str:
    if v is None:
        return "–"
    return f"{v:.1f}" if sd is None else f"{v:.1f} ± {sd:.1f}"


def summarize(metrics: dict, status: dict) -> list[str]:
    n_img = collections.defaultdict(set)
    for g in metrics["groups"]:
        n_img[g["dataset"]].add(g["n_images"])
    rows = {(s["dataset"], s["mode"], s["greedy"]): s for s in metrics["summary"]}
    out = [f"Progress {status.get('done')}/{status.get('total')} runs, updated {status.get('updated')}", "",
           "| dataset (images) | mode | F1@mIoU (5 seeds) | greedy | F1@0.95 | box-only | fallback | paper |",
           "|---|---|---|---|---|---|---|---|"]
    for ds in sorted({k[0] for k in rows}):
        for i, m in enumerate(MODES):
            s, g = rows.get((ds, m, False)), rows.get((ds, m, True))
            if not s and not g:
                continue
            base = s or g
            imgs = "/".join(str(n) for n in sorted(n_img[ds]))
            out.append(
                f"| {ds} ({imgs}) | {m} | {_fmt(_pct(base.get('compat_f1_miou')), _pct(base.get('compat_f1_miou'), 'std') if s else None)} "
                f"| {_fmt(_pct(g.get('compat_f1_miou')) if g else None)} | {_fmt(_pct(base.get('compat_f1_95')))} "
                f"| {_fmt(_pct(base.get('clean_agnostic_f1_miou')))} "
                f"| {_fmt(_pct(base.get('fallback_rate')))}% | {PAPER.get(ds, ('–',) * 3)[i]} |")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=ROOT / "runs" / socket.gethostname().split(".")[0])
    a = ap.parse_args()
    run_dirs = sorted(d for d in a.runs_root.glob("*p1_dev*") if (d / "preds.jsonl").exists())
    if not run_dirs:
        print(f"no p1_dev runs under {a.runs_root}", file=sys.stderr)
        return 1
    snap = a.runs_root / "p1_partial" / dt.datetime.now().strftime("%Y%m%d-%H%M")
    snap.mkdir(parents=True, exist_ok=True)
    lines = [f"# P1 dev partial scores — {dt.datetime.now():%Y-%m-%d %H:%M}", "",
             "F1 x100, compat scoring (scripts/score.py). Partial runs: trend only, not results.", ""]
    for d in run_dirs:
        out = snap / f"metrics_{d.name}.json"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "score.py"), "--run-dir", str(d), "--out", str(out)],
                           capture_output=True, text=True)
        lines.append(f"## {d.name}")
        lines.append("")
        if r.returncode != 0:
            lines += ["score.py failed:", "", "```", (r.stderr or r.stdout)[-1500:], "```", ""]
            continue
        status = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        lines += summarize(json.loads(out.read_text()), status) + [""]
    (snap / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(snap / "summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
