#!/usr/bin/env python
"""Eval with C3b refine variants: scripts/eval.py plus `c3b.refiners` (same runner, preds, metrics).

    python scripts/c3b_eval.py --config configs/c3b_eval_bal.yaml --dry-run
    P4_RUN_DIR=... SEED=0 python scripts/c3b_eval.py --config configs/c3b_eval_bal.yaml --run-dir DIR

The YAML is an ordinary eval config plus a top-level `c3b:` block:
    c3b:
      refiners:
        <variant name>: {adapter: DIR | merged, n_iter: 1, when: always | uncertain,
                         gate: top1 | margin | entropy, tau: 0.9, rescue_error_boxes: true}
This script writes the eval part to <run_dir>/base_config.yaml and the refiners (env expanded)
to <run_dir>/c3b_refiners.yaml, installs `la.decoding.refine.refine_builder` as the runner's
decoder builder and calls `la.runner.eval.main` (pattern of scripts/c7_eval.py). Variants not
named under `c3b.refiners` run as usual. Long job: start it in tmux with log and exit_code in
the run dir, as run_eval.sh does.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def split_c3b(raw: dict) -> tuple[dict, dict]:
    """(eval mapping without `c3b`, refiners mapping with env vars expanded)."""
    from la.config import expand_env
    if not isinstance(raw, dict):
        raise ValueError("config: top level must be a mapping")
    raw = copy.deepcopy(raw)
    c3b = raw.pop("c3b", None) or {}
    bad = set(c3b) - {"refiners"}
    if bad:
        raise ValueError(f"c3b: unknown keys {sorted(bad)}")
    refiners = expand_env(c3b.get("refiners") or {})
    return raw, refiners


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
    from la.config import config_from_dict
    from la.decoding.refine import RefineDecodeCfg, refine_builder
    from la.runner.rundir import create_run_dir

    with open(args.config, "r", encoding="utf-8") as fh:
        base, refiners = split_c3b(yaml.safe_load(fh))
    cfg = config_from_dict(copy.deepcopy(base))
    names = {v.name for v in cfg.decoding.variants}
    missing = sorted(set(refiners) - names)
    if missing:
        raise SystemExit(f"c3b.refiners {missing} are not listed in decoding.variants")
    for v in cfg.decoding.variants:
        if v.name in refiners:
            modes = v.modes or cfg.generation.modes
            if any(m not in ("fast", "hybrid") for m in modes):
                raise SystemExit(f"refine variant {v.name!r}: modes must be fast/hybrid")
            if v.penalty is not None or v.verify is not None or v.loop != "stock":
                raise SystemExit(f"refine variant {v.name!r}: use loop: stock, no penalty/verify")
            rc = RefineDecodeCfg.from_dict(refiners[v.name])
            if rc.adapter == "merged":
                if not cfg.model.adapter:
                    raise SystemExit(f"refine variant {v.name!r}: adapter 'merged' needs model.adapter")
            elif not rc.adapter or not (Path(rc.adapter) / "adapter_model.safetensors").exists():
                if not (args.dry_run or args.estimate):
                    raise SystemExit(f"refine variant {v.name!r}: adapter not found: {rc.adapter}")

    if args.dry_run or args.estimate:
        import tempfile
        run_dir = Path(tempfile.mkdtemp(prefix="c3b_eval_"))
    else:
        run_dir = Path(args.run_dir or create_run_dir(cfg.job))
    run_dir.mkdir(parents=True, exist_ok=True)
    base_path = run_dir / "base_config.yaml"
    base_path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (run_dir / "c3b_refiners.yaml").write_text(
        yaml.safe_dump(refiners, sort_keys=False, allow_unicode=True), encoding="utf-8")

    ev._default_build_decoder = refine_builder(refiners, fallback=ev._default_build_decoder)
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
