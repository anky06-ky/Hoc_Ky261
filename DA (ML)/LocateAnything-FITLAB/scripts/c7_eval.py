#!/usr/bin/env python
"""Eval with C7 controllers: scripts/eval.py plus `c7.controllers` (same runner, preds, metrics).

    python scripts/c7_eval.py --config configs/c7_eval_mini.yaml --dry-run
    python scripts/c7_eval.py --config configs/c7_eval_mini.yaml --estimate
    python scripts/c7_eval.py --config configs/c7_eval_mini.yaml --run-dir RUN_DIR [--limit N]

The YAML is an ordinary eval config plus a top-level `c7:` block. This script writes the
eval part to <run_dir>/base_config.yaml, the controllers to <run_dir>/c7_controllers.yaml,
installs `la.control.decoder.c7_builder` as the runner's decoder builder and calls
`la.runner.eval.main`. Nothing in la.runner / la.decoding is modified. Long job: start it in
tmux (session la-c7_eval_mini) with log and exit_code in the run dir, as run_eval.sh does.
--estimate uses the eval estimator, which knows nothing about controllers (treat controlled
variants as hybrid-to-slow cost).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args(argv)

    import la.runner.eval as ev
    from la.control.config import load_c7_yaml
    from la.control.decoder import c7_builder
    from la.runner.rundir import create_run_dir

    cfg, c7, base = load_c7_yaml(args.config)
    controllers = c7.get("controllers") or {}
    names = {v.name for v in cfg.decoding.variants}
    missing = sorted(set(controllers) - names)
    if missing:
        raise SystemExit(f"c7.controllers {missing} are not listed in decoding.variants")
    for v in cfg.decoding.variants:
        if v.name in controllers:
            modes = v.modes or cfg.generation.modes
            if any(m not in ("fast", "hybrid") for m in modes):
                raise SystemExit(f"controlled variant {v.name!r}: set modes to [hybrid]")
            if v.penalty is not None or v.verify is not None or v.loop != "stock":
                raise SystemExit(f"controlled variant {v.name!r}: use loop: stock, no penalty/verify")
    c7_builder(controllers)              # validate the controller specs before any GPU work

    if args.dry_run or args.estimate:
        import tempfile
        run_dir = Path(tempfile.mkdtemp(prefix="c7_eval_"))
    else:
        run_dir = Path(args.run_dir or create_run_dir(cfg.job))
    run_dir.mkdir(parents=True, exist_ok=True)
    base_path = run_dir / "base_config.yaml"
    base_path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (run_dir / "c7_controllers.yaml").write_text(
        yaml.safe_dump(controllers, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # the runner's decoder hook; other variants go to the original builder
    ev._default_build_decoder = c7_builder(controllers, fallback=ev._default_build_decoder)
    argv2 = ["--config", str(base_path)]
    if args.dry_run:
        argv2.append("--dry-run")
    elif args.estimate:
        argv2.append("--estimate")
    else:
        argv2 += ["--run-dir", str(run_dir)]
    if args.limit:
        argv2 += ["--limit", str(args.limit)]
    if args.retry_errors:
        argv2.append("--retry-errors")
    return ev.main(argv2)


if __name__ == "__main__":
    raise SystemExit(main())
