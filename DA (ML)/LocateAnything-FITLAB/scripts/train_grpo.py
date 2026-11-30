#!/usr/bin/env python
"""CLI around la.train.grpo (C1 Box-GRPO).

  python scripts/train_grpo.py --config configs/c1_doc.yaml --estimate
  python scripts/train_grpo.py --config configs/c1_doc.yaml --run-dir DIR --smoke
  python scripts/train_grpo.py --config configs/c1_doc.yaml --run-dir DIR     # train (resumes)
  python scripts/train_grpo.py --run-dir DIR                                  # resume from DIR/config.yaml

Normally launched through scripts/run_grpo.sh (tmux, estimate first, exit_code file).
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

from la.train import grpo  # noqa: E402

SMOKE_IMAGES = 2


def _smoke_timings() -> tuple[float | None, float | None]:
    """(s per rollout, s per rollout update) from the newest grpo_smoke.json, if any."""
    files = sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "train" / "grpo_smoke.json")), key=os.path.getmtime)
    for f in reversed(files):
        try:
            d = json.load(open(f))
            if d.get("s_per_rollout") and d.get("s_update_per_rollout"):
                return float(d["s_per_rollout"]), float(d["s_update_per_rollout"])
        except (OSError, ValueError, TypeError):
            continue
    return None, None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--run-dir")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--max-images", type=int, default=None, help="stop after this many images (debug)")
    ap.add_argument("--field", help="print one top-level config field (e.g. job) and exit")
    a = ap.parse_args(argv)

    cfg_path = a.config
    if cfg_path is None and a.run_dir:
        cfg_path = os.path.join(a.run_dir, "config.yaml")
    if cfg_path is None:
        ap.error("--config or --run-dir is required")
    cfg = grpo.load_grpo_config(cfg_path)

    if a.field:
        print(getattr(cfg, a.field))
        return 0
    if a.estimate:
        if a.smoke:
            g = cfg.train.grpo.group_size
            est = {"smoke": True, "n_images": SMOKE_IMAGES, "group_size": g,
                   "est_minutes": 15, "est_peak_vram_gb": 15.0}
            max_min, vram = 15, 15.0
        else:
            s_ro, s_up = _smoke_timings()
            est = grpo.estimate(cfg, n_images=a.max_images, s_rollout=s_ro, s_update=s_up)
            max_min = int(est["est_hours"]["high"] * 60)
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
    resolved = grpo.resolved_grpo_dict(cfg)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)
    try:
        from la.runner.rundir import update_meta, write_meta
        write_meta(run_dir, resolved, {"cmdline": " ".join(sys.argv),
                                       "train_mode": "grpo_smoke" if a.smoke else "grpo"})
    except ImportError:
        update_meta = None
    print(f"run dir: {run_dir}", flush=True)

    status = "ok"
    try:
        if a.smoke:
            res = grpo.smoke(cfg, run_dir, n_images=SMOKE_IMAGES)
            print(json.dumps({k: v for k, v in res.items() if k != "images"}, indent=1, default=str))
        else:
            print(json.dumps(grpo.train_grpo(cfg, run_dir, max_images=a.max_images), indent=1, default=str))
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
