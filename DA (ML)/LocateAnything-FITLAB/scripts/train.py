#!/usr/bin/env python
"""CLI around la.train.loop (SPEC §9.5).

  python scripts/train.py --config configs/p4_row.yaml --estimate
  python scripts/train.py --config configs/p4_smoke.yaml --run-dir DIR --smoke
  python scripts/train.py --config configs/p4_row.yaml --run-dir DIR --sanity-only
  python scripts/train.py --config configs/p4_row.yaml --run-dir DIR      # train (resumes)
  python scripts/train.py --run-dir DIR                                   # resume from DIR/config.yaml

Normally launched through scripts/run_train.sh (tmux, estimate first, exit_code file).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import yaml  # noqa: E402

from la.train import loop  # noqa: E402


def _smoke_s_per_sample() -> float | None:
    """Mean s/step of the longest length in the newest smoke.json, if any."""
    files = sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "train" / "smoke.json")), key=os.path.getmtime)
    for f in reversed(files):
        try:
            d = json.load(open(f))
            by = d.get("by_length") or {}
            if by:
                k = max(by, key=lambda x: int(x))
                return float(by[k]["t_step_mean_s"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--run-dir")
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--field", help="print one top-level config field (e.g. job) and exit")
    a = ap.parse_args(argv)

    cfg_path = a.config
    if cfg_path is None and a.run_dir:
        cfg_path = os.path.join(a.run_dir, "config.yaml")
    if cfg_path is None:
        ap.error("--config or --run-dir is required")
    cfg = loop.load_train_config(cfg_path)

    if a.field:
        print(getattr(cfg, a.field))
        return 0
    if a.estimate:
        if a.smoke:
            est = {"smoke": True, "est_minutes": 15, "est_peak_vram_gb": 14.0}
            max_min, vram = 15, 14.0
        else:
            est = loop.estimate(cfg, s_per_sample=_smoke_s_per_sample())
            max_min = int(est["est_hours_total_max"]["high"] * 60)
            vram = est["est_peak_vram_gb"]
        print(json.dumps(est, indent=1))
        print(f"ESTIMATE_MAX_MIN={max_min}")
        print(f"ESTIMATE_VRAM_GB={vram}")
        return 0

    run_dir = a.run_dir
    if run_dir is None:
        from la.runner.rundir import create_run_dir
        run_dir = create_run_dir(cfg.job)
    os.makedirs(os.path.join(run_dir, "train"), exist_ok=True)
    resolved = loop.resolved_train_dict(cfg)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)
    try:
        from la.runner.rundir import update_meta, write_meta
        write_meta(run_dir, resolved, {"cmdline": " ".join(sys.argv), "train_mode":
                                       "smoke" if a.smoke else "sanity" if a.sanity_only else "train"})
    except ImportError:
        update_meta = None
    print(f"run dir: {run_dir}", flush=True)

    status = "ok"
    try:
        if a.smoke:
            res = loop.smoke(cfg, run_dir)
            print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "steps"}
                              for k, v in res["by_length"].items()}, indent=1, default=str))
        elif a.sanity_only:
            print(json.dumps(loop.sanity_gate(cfg, run_dir), indent=1, default=str))
        else:
            print(json.dumps(loop.train(cfg, run_dir)["summary"], indent=1, default=str))
    except KeyboardInterrupt:
        status = "interrupted"
        return 130
    except Exception:
        status = "error"
        raise
    finally:
        if update_meta is not None:
            try:
                from la.runner.rundir import now_iso
                update_meta(run_dir, end_time=now_iso(), exit_status=status)
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
