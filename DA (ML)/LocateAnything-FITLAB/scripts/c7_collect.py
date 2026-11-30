#!/usr/bin/env python
r"""C7 counterfactual collection (GPU). One JSON line per (sample, run) in <run_dir>/episodes.jsonl.

    python scripts/c7_collect.py --config configs/c7_mini.yaml --dry-run       # counts, no GPU
    python scripts/c7_collect.py --config configs/c7_mini.yaml --estimate      # forward budget
    python scripts/c7_collect.py --config configs/c7_mini.yaml [--run-dir DIR] [--limit N]

Long job: run it inside tmux, e.g.
    tmux new -d -s la-c7_collect "source env/fitlab.env && python scripts/c7_collect.py \
        --config configs/c7_mini.yaml --run-dir RUN_DIR > RUN_DIR/log.txt 2>&1; echo \$? > RUN_DIR/exit_code"
Resume = same command with the same --run-dir (finished (dataset, sample, seed, greedy) keys
are skipped). Each episode stores the sample (GT), per-block features, the behaviour action
and propensities, and every action's outcome (tokens, decoded text, cost in forwards).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _key(d: dict) -> tuple:
    return (d["dataset"], d["sample_id"], d["seed"], d["greedy"])


def done_keys(path: Path) -> set:
    out = set()
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.add(_key(json.loads(line)["meta"]))
                except (json.JSONDecodeError, KeyError):
                    continue          # a torn last line from an interrupted run
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--limit", type=int, default=None, help="first N samples per dataset")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--estimate", action="store_true",
                    help="print the forward budget for an assumed answer length")
    ap.add_argument("--assume-tokens", type=float, default=600.0,
                    help="--estimate: mean answer tokens per image (take it from a P1 run)")
    ap.add_argument("--assume-redecode-ar", type=float, default=5.0,
                    help="--estimate: mean AR forwards of one REDECODE outcome")
    args = ap.parse_args(argv)

    from la.config import expand_runs
    from la.control.config import CollectCfg, load_c7_yaml

    cfg, c7, raw_base = load_c7_yaml(args.config)
    ccfg = CollectCfg.from_dict(c7.get("collect"))
    if args.limit is not None:
        cfg.data.limit = args.limit
    runs = expand_runs(cfg)
    for r in runs:
        if r.mode not in ("fast", "hybrid"):
            raise SystemExit(f"collection drafts with MTP: generation.modes must be fast/hybrid, got {r.mode}")
    # One run per (seed, greedy): variants are irrelevant for collection.
    seen, uniq = set(), []
    for r in runs:
        k = (r.seed, r.greedy, r.pass_idx)
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    runs = uniq

    from la.runner.eval import load_samples
    samples_by = load_samples(cfg)
    samples = [s for n in cfg.data.datasets for s in samples_by[n]]
    n_ep = len(samples) * len(runs)
    print(f"[c7] {len(samples)} samples x {len(runs)} runs = {n_ep} episodes; "
          f"actions={list(ccfg.actions or ['all'])} cf_fraction={ccfg.cf_fraction}")
    if args.dry_run:
        for n in cfg.data.datasets:
            print(f"  {n:<10} samples={len(samples_by[n])}")
        return 0
    if args.estimate:
        blocks = args.assume_tokens / 4.0          # ~4 tokens per accepted block (boxes: 6, text: less)
        per_block = 1 + ccfg.cf_fraction * (1 + args.assume_redecode_ar)
        fwd = n_ep * blocks * per_block
        slow = n_ep * args.assume_tokens
        print(f"[c7] assumed {args.assume_tokens:.0f} tokens/image, ~{blocks:.0f} blocks/image")
        print(f"[c7] forwards per block ~{per_block:.1f} (1 MTP + 1 shared verify branch + "
              f"{args.assume_redecode_ar:.0f} AR for redecode, times cf_fraction)")
        print(f"[c7] total forwards ~{fwd:,.0f} vs ~{slow:,.0f} for slow mode on the same "
              f"episodes (ratio {fwd / max(1, slow):.2f}); time it as that ratio x a slow-mode run")
        return 0

    import numpy as np
    import torch

    from la.control.collect import collect_episode
    from la.control.params import VerifyParams
    from la.control.policies import build_policy
    from la.decoding.loop import VERIFY_LM_HEAD_WINDOW
    from la.model import load_model, prepare, set_seed
    from la.prompts import build_prompt
    from la.runner import gpu
    from la.runner.eval import _default_load_image
    from la.runner.rundir import create_run_dir, git_info, hostname_short, software_info
    from la.runner.seeding import derive_seed
    from la.turing import TuringPatches
    import yaml

    run_dir = Path(args.run_dir or create_run_dir(cfg.job))
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "episodes.jsonl"
    errs = run_dir / "errors.jsonl"
    if not (run_dir / "config.yaml").exists():
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(dict(raw_base, c7=c7), sort_keys=False, allow_unicode=True), encoding="utf-8")
    done = done_keys(out)
    print(f"[c7] run dir {run_dir}; {len(done)} episodes already done")

    if cfg.runtime.device.startswith("cuda"):
        if not gpu.wait_for_free_vram(cfg.runtime.min_free_vram_gb, cfg.runtime.wait_free_vram_max_min):
            print("[c7] not enough free VRAM; giving up", file=sys.stderr)
            return 3
    handle = load_model(cfg.model.dir, dtype=cfg.model.dtype,
                        patches=TuringPatches.from_any(cfg.model.patches),
                        in_token_limit=cfg.model.in_token_limit, adapter_dir=cfg.model.adapter,
                        device=cfg.runtime.device, gpu_budget_gb=cfg.model.gpu_budget_gb)
    if handle.lm_head_window is not None:
        handle.lm_head_window = max(VERIFY_LM_HEAD_WINDOW, int(handle.lm_head_window))
    vparams = VerifyParams(**ccfg.verify)
    common = {"host": hostname_short(), "dtype": cfg.model.dtype, **git_info(), **software_info(),
              "config": os.path.abspath(args.config)}
    (run_dir / "meta.json").write_text(json.dumps(common, indent=1), encoding="utf-8")

    t_all = time.time()
    n_new = 0
    for si, sample in enumerate(samples):
        todo = [r for r in runs if (sample.dataset, sample.sample_id, r.seed, r.greedy) not in done]
        if not todo:
            continue
        try:
            prompt = build_prompt(sample.task, sample.categories, style=cfg.data.prompt_style)
            image = _default_load_image(sample, cfg.model.in_token_limit)
            inputs = prepare(handle, image, prompt, cfg.data.short_side.get(sample.dataset))
            inputs.image_wh = (int(sample.width), int(sample.height))
        except Exception as exc:  # noqa: BLE001
            with open(errs, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"dataset": sample.dataset, "sample_id": sample.sample_id,
                                     "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            continue
        for r in todo:
            seed = None if r.greedy else derive_seed(r.seed, r.pass_idx, sample.dataset, sample.sample_id)
            beh = build_policy(ccfg.behaviour, ccfg.actions, seed=seed or 0)
            meta = {"dataset": sample.dataset, "sample_id": sample.sample_id, "seed": r.seed,
                    "greedy": r.greedy, "rng_seed": seed, "mode": r.mode, "gen": r.gen.to_json(),
                    "prompt": prompt, "image_wh": list(inputs.image_wh),
                    "model_input_wh": list(inputs.model_input_wh), "sample": sample.to_json(),
                    "verify": vparams.__dict__, **common}
            try:
                set_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                log = collect_episode(handle, inputs, r.gen, beh, vparams=vparams,
                                      cf_fraction=ccfg.cf_fraction,
                                      rng=np.random.default_rng((seed or 0) + 17), meta=meta,
                                      store_features=ccfg.store_features)
                if torch.cuda.is_available():
                    log.meta["peak_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
            except Exception as exc:  # noqa: BLE001
                oom = gpu.is_oom(exc)
                with open(errs, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"dataset": sample.dataset, "sample_id": sample.sample_id,
                                         "seed": r.seed, "greedy": r.greedy, "oom": oom,
                                         "error": traceback.format_exc()[-2000:]}) + "\n")
                del exc
                if oom:
                    gpu.empty_cache()
                continue
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(log.to_json(), ensure_ascii=False) + "\n")
            n_new += 1
            el = time.time() - t_all
            print(f"[c7] {si + 1}/{len(samples)} {sample.dataset}/{sample.sample_id} seed={r.seed} "
                  f"blocks={len(log.blocks)} fwd main={log.n_forward_main} branch={log.n_forward_branch} "
                  f"t={log.t_s:.1f}s (elapsed {el / 60:.1f} min)", flush=True)
    print(f"[c7] done: {n_new} new episodes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
