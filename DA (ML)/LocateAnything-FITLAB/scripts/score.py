#!/usr/bin/env python
"""Re-score an existing run dir offline: preds.jsonl -> metrics.json (SPEC §5.2).

Usage: python scripts/score.py --run-dir DIR [--thrs 0.5 0.75 ...] [--out PATH]

Samples come from the run's config.yaml (datasets, subset, limit) through la.data; images
are not needed. Run dirs without config.yaml (P4 held-out evals) rebuild their samples from
the (dataset, sample_id) pairs in preds.jsonl. IoU thresholds: --thrs, else the config's
metrics.iou_thrs, else the existing metrics.json's iou_thrs, else the SPEC default. Uses
la.metrics.score.build_metrics, the same function as the runner, so offline and in-run
scoring agree.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from la.metrics import IOU_THRS  # noqa: E402
from la.metrics.score import build_metrics, unknown_records  # noqa: E402
from la.schemas import PredRecord, read_preds  # noqa: E402


def _load_samples(run_dir: str, records: list[PredRecord]) -> tuple[dict, tuple | None]:
    """(samples by (dataset, sample_id), configured IoU thresholds or None)."""
    from la.data.registry import load_dataset

    cfg_path = os.path.join(run_dir, "config.yaml")
    out = {}
    if os.path.exists(cfg_path):
        from la.config import load_config

        cfg = load_config(cfg_path)
        for name in cfg.data.datasets:
            for s in load_dataset(name, cfg.data.subset, cfg.data.limit, require_images=False):
                out[(s.dataset, s.sample_id)] = s
        return out, tuple(cfg.metrics.thrs())
    wanted: dict[str, set[str]] = {}
    for r in records:
        wanted.setdefault(r.dataset, set()).add(r.sample_id)
    for name, ids in wanted.items():
        for s in load_dataset(name, "full", None, require_images=False):
            if s.sample_id in ids:
                out[(s.dataset, s.sample_id)] = s
    return out, None


def _previous_thrs(path: str) -> tuple | None:
    try:
        with open(path, encoding="utf-8") as fh:
            t = json.load(fh).get("iou_thrs")
    except (OSError, ValueError, AttributeError):
        return None
    return tuple(float(x) for x in t) if t else None


def _run_id(run_dir: str) -> str:
    try:
        with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)["run_id"]
    except (OSError, KeyError, ValueError):
        p = Path(run_dir).resolve()
        return f"{p.parent.name}/{p.name}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--thrs", type=float, nargs="+", default=None)
    ap.add_argument("--out", default=None, help="default: <run-dir>/metrics.json")
    a = ap.parse_args(argv)

    records = read_preds(os.path.join(a.run_dir, "preds.jsonl"))
    samples, cfg_thrs = _load_samples(a.run_dir, records)
    out = a.out or os.path.join(a.run_dir, "metrics.json")
    if a.thrs:
        thrs = tuple(round(t, 2) for t in a.thrs)
    else:
        thrs = cfg_thrs or _previous_thrs(os.path.join(a.run_dir, "metrics.json")) or IOU_THRS
    n_unknown = unknown_records(samples, records)
    if n_unknown:
        print(f"warning: {n_unknown} of {len(records)} records have no matching sample "
              "(subset or limit changed?) and are not scored", file=sys.stderr)
    metrics = build_metrics(_run_id(a.run_dir), samples, records, thrs)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)
    print(f"{len(records) - n_unknown}/{len(records)} records scored, "
          f"{len(metrics['groups'])} groups, iou_thrs {list(thrs)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
