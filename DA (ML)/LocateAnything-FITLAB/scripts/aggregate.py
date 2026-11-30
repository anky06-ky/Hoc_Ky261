#!/usr/bin/env python
"""Build results tables from run dirs (SPEC §6.7).

  python scripts/aggregate.py --runs runs/FITLAB-01/20261017-1530_p1_dev [...] --out results/p1_dev.md

Reads metrics.json["summary"] of each run and writes a markdown table plus a CSV next to
it: F1@mIoU, F1@0.5, F1@0.95 (mean ± std over seeds, x100), hybrid fallback rate, mean
generate time and speed relative to slow in the same run, and the paper Table 12 value.
Rows that are not trustworthy as a full-subset number are flagged: `n_errors` (errored lines,
which score as empty predictions) and `complete` (false when a group misses samples, e.g. a
run scored after an interrupt). Such rows get a `*` after the dataset name.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Optional

# Paper Table 12 (F1@mIoU, H100), arXiv:2605.27365.
PAPER_TABLE12: dict[str, dict[str, float]] = {
    "SROIE": {"fast": 38.8, "hybrid": 39.3, "slow": 64.4},
    "HierText": {"fast": 28.8, "hybrid": 29.1, "slow": 43.2},
    "DocLayNet": {"fast": 67.2, "hybrid": 77.7, "slow": 80.4},
    "Dense200": {"fast": 46.8, "hybrid": 61.3, "slow": 61.5},
    "COCO": {"fast": 52.2, "hybrid": 54.7, "slow": 55.1},
}
MODE_ORDER = {"fast": 0, "hybrid": 1, "slow": 2}
SUMMARY_KEY = ("dataset", "mode", "variant", "greedy", "adapter")
COLUMNS = ["run", "dataset", "mode", "variant", "greedy", "adapter", "n_seeds", "passes",
           "f1_miou", "f1_50", "f1_95", "fallback_rate", "t_generate_s", "speed_vs_slow",
           "n_errors", "complete", "paper_f1_miou"]
REC_COLUMNS = ["rec_acc50", "rec_miou"]     # only when a row has them (RefCOCOg)


def columns_for(table: list[dict]) -> list[str]:
    has_rec = any(row.get(c, "-") != "-" for row in table for c in REC_COLUMNS)
    return COLUMNS[:-1] + REC_COLUMNS + COLUMNS[-1:] if has_rec else list(COLUMNS)


def _stat(row: dict, key: str) -> tuple[Optional[float], Optional[float]]:
    v = row.get(key)
    if v is None:
        return None, None
    if isinstance(v, dict):
        return v.get("mean"), v.get("std")
    return float(v), None


def fmt_pm(mean: Optional[float], std: Optional[float], scale: float = 100.0,
           digits: int = 1) -> str:
    if mean is None:
        return "-"
    s = f"{mean * scale:.{digits}f}"
    if std is not None:
        s += f" ± {std * scale:.{digits}f}"
    return s


def load_rows(run_dirs: list[str]) -> list[dict]:
    rows: list[dict] = []
    for rd in run_dirs:
        path = Path(rd) / "metrics.json"
        with open(path, "r", encoding="utf-8") as fh:
            m = json.load(fh)
        run_id = m.get("run_id") or Path(rd).name
        errors: dict[tuple, int] = {}
        complete: dict[tuple, bool] = {}
        for g in m.get("groups", []):
            k = tuple(g.get(f) for f in SUMMARY_KEY)
            errors[k] = errors.get(k, 0) + int(g.get("n_errors") or 0)
            complete[k] = complete.get(k, True) and bool(g.get("complete", True))
        for row in m.get("summary", []):
            k = tuple(row.get(f) for f in SUMMARY_KEY)
            rows.append({**row, "_run": run_id,
                         "_n_errors": row.get("n_errors", errors.get(k)),
                         "_complete": bool(row.get("complete", True)) and complete.get(k, True)})
    return rows


def build_table(rows: list[dict]) -> list[dict]:
    slow_t: dict[tuple, float] = {}
    for r in rows:
        if r.get("mode") == "slow":
            t, _ = _stat(r, "t_generate_mean_s")
            if t:
                slow_t[(r["_run"], r["dataset"], r.get("variant"), r.get("greedy"),
                        r.get("adapter"))] = t
    out = []
    for r in sorted(rows, key=lambda r: (r["_run"], r["dataset"], str(r.get("variant")),
                                         bool(r.get("greedy")), MODE_ORDER.get(r["mode"], 9))):
        t, _ = _stat(r, "t_generate_mean_s")
        ref = slow_t.get((r["_run"], r["dataset"], r.get("variant"), r.get("greedy"),
                          r.get("adapter")))
        if ref is None:
            ref = slow_t.get((r["_run"], r["dataset"], "stock", r.get("greedy"), r.get("adapter")))
        fr_m, fr_s = _stat(r, "fallback_rate")
        paper = PAPER_TABLE12.get(r["dataset"], {}).get(r["mode"])
        n_err = r.get("_n_errors")
        complete = r.get("_complete", True)
        flagged = (not complete) or bool(n_err)
        out.append({
            "run": r["_run"], "dataset": r["dataset"] + ("*" if flagged else ""),
            "mode": r["mode"],
            "variant": r.get("variant"), "greedy": bool(r.get("greedy")),
            "adapter": r.get("adapter"), "n_seeds": r.get("n_seeds"), "passes": r.get("passes"),
            "f1_miou": fmt_pm(*_stat(r, "compat_f1_miou")),
            "f1_50": fmt_pm(*_stat(r, "compat_f1_50")),
            "f1_95": fmt_pm(*_stat(r, "compat_f1_95")),
            "fallback_rate": fmt_pm(fr_m, fr_s) if r["mode"] == "hybrid" else "-",
            "t_generate_s": "-" if t is None else f"{t:.2f}",
            "speed_vs_slow": "-" if (t is None or not ref) else f"{ref / t:.2f}x",
            "n_errors": "-" if n_err is None else n_err,
            "complete": "yes" if complete else "NO",
            "paper_f1_miou": "-" if paper is None else f"{paper:.1f}",
            "rec_acc50": fmt_pm(*_stat(r, "rec_acc_50")),
            "rec_miou": fmt_pm(*_stat(r, "rec_miou")),
        })
    return out


def to_markdown(table: list[dict]) -> str:
    cols = columns_for(table)
    head = ("| " + " | ".join(cols) + " |\n"
            + "|" + "|".join("---" for _ in cols) + "|\n")
    body = "".join("| " + " | ".join("" if row[c] is None else str(row[c]) for c in cols)
                   + " |\n" for row in table)
    note = ("\nF1 values are compat (LA-eval) F1 x100, mean ± std over sampling seeds "
            "(greedy rows: one run). Speed is slow t_generate / this t_generate within the "
            "same run. Paper column: Table 12, H100, not comparable for speed.\n"
            "\n* Not a clean full-subset number: errored lines (OOM, NO_VRAM, exceptions; they "
            "score as empty predictions) and/or missing samples (complete = NO). Resume the run "
            "(with --retry-errors) before comparing it with the paper.\n")
    return head + body + note


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="results/<name>.md (a .csv is written next to it)")
    a = ap.parse_args(argv)
    table = build_table(load_rows(a.runs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# {out.stem}\n\nRuns: " + ", ".join(a.runs) + "\n\n" + to_markdown(table),
                   encoding="utf-8")
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns_for(table), extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    print(f"wrote {out} and {out.with_suffix('.csv')} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
