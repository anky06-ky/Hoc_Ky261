"""Time and VRAM estimate before launching a job (SPEC §6.6, data.md §4.2-4.3).

Rough by design. Without calibration.json the speeds are assumptions and are reported as
such. No torch import.
"""
from __future__ import annotations

import glob
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Optional, Sequence

from la.config import EvalConfig, expand_runs
from la.runner.rundir import RUNS_ROOT, hostname_short, read_json
from la.schemas import DatasetSample

# Assumptions used without calibration (data.md §4.3, SPEC §10).
SLOW_TOK_S = (20.0, 30.0)               # (low, high) AR tokens/s, fp16, batch 1
MTP_TOKENS_PER_FORWARD = (3.0, 5.0)     # fast/hybrid tokens per forward
PREFILL_S = (0.3, 1.5)                  # per generation, ViT + prompt prefill
WEIGHTS_GB = {"float16": 7.7, "float32": 15.0}
ACT_GB_NO_CALIB = 3.0                   # activations + KV + SDPA mask headroom (guess)
PATCH = 14
MERGE = 2
DEFAULT_IN_TOKEN_LIMIT = 25600

# data.md §4.2: mean est. output tokens per image and subset sizes (fallback when the
# dataset files are not on disk yet).
FALLBACK_TOKENS_PER_IMAGE = {"SROIE": 544, "HierText": 476, "DocLayNet": 106,
                             "Dense200": 521, "COCO": 53}
FALLBACK_N = {"mini": {"SROIE": 20, "HierText": 30, "DocLayNet": 40, "Dense200": 20, "COCO": 50},
              "dev": {"SROIE": 60, "HierText": 100, "DocLayNet": 150, "Dense200": 50, "COCO": 200},
              "full": {"SROIE": 360, "HierText": 1723, "DocLayNet": 6480, "Dense200": 200,
                       "COCO": 4952}}
FALLBACK_VIS_TOKENS = 1500


def tokens_for_sample(sample: DatasetSample) -> int:
    """data.md §4.2: per label 2 + len(label)/4 tokens, plus 6 per box, plus <|im_end|>."""
    by_label: dict[str, int] = defaultdict(int)
    for g in sample.gt:
        if not g.ignore:
            by_label[g.label] += 1
    n = 1.0
    for label, count in by_label.items():
        n += 2 + len(label) / 4 + 6 * count
    if not by_label:
        n += 6  # "<box>none</box>"-style answer
    return int(math.ceil(n))


def visual_tokens(width: int, height: int, short_side: Optional[int] = None,
                  in_token_limit: Optional[int] = None) -> int:
    """Approximate LLM visual tokens: patches capped at in_token_limit, merged 2x2."""
    w, h = float(width), float(height)
    if short_side:
        s = short_side / min(w, h)
        w, h = w * s, h * s
    limit = in_token_limit or DEFAULT_IN_TOKEN_LIMIT
    patches = (w // PATCH) * (h // PATCH)
    if patches > limit:
        s = math.sqrt(limit / patches)
        w, h = w * s, h * s
    unit = PATCH * MERGE
    return max(1, int(round(w / unit)) * int(round(h / unit)))


def find_calibration(cfg: EvalConfig, root: str | os.PathLike | None = None) -> Optional[str]:
    if cfg.runtime.calibration:
        return cfg.runtime.calibration
    host_dir = Path(root) if root is not None else RUNS_ROOT / hostname_short()
    cands = sorted(glob.glob(str(host_dir / "*_smoke*" / "calibration.json")))
    return cands[-1] if cands else None


def load_calibration(cfg: EvalConfig) -> Optional[dict]:
    path = find_calibration(cfg)
    if not path or not os.path.exists(path):
        return None
    d = read_json(path)
    if d.get("schema") != "la.calib/1":
        return None
    if d.get("dtype") and d["dtype"] != cfg.model.dtype:
        return None
    if bool(d.get("offloaded")) != (cfg.model.gpu_budget_gb is not None):
        return None                      # offloaded timings only calibrate offloaded runs
    return d


def _interp(points: Sequence[Sequence[float]], x: float) -> Optional[float]:
    pts = sorted((float(a), float(b)) for a, b in points)
    if not pts:
        return None
    if len(pts) == 1 or x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return max(y0, y1) if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]   # linear extrapolation past the last point
    return y1 if x1 == x0 else y1 + max(0.0, (y1 - y0) / (x1 - x0)) * (x - x1)


def _load_samples(cfg: EvalConfig) -> tuple[dict[str, list[DatasetSample]], list[str]]:
    notes: list[str] = []
    out: dict[str, list[DatasetSample]] = {}
    try:
        from la.data.registry import load_dataset  # owner C
    except ImportError as e:
        return {}, [f"la.data.registry unavailable ({e}); using data.md averages"]
    for name in cfg.data.datasets:
        try:
            out[name] = load_dataset(name, subset=cfg.data.subset, limit=cfg.data.limit)
        except Exception as e:  # noqa: BLE001 - files may not be downloaded yet
            notes.append(f"{name}: could not load samples ({type(e).__name__}: {e}); "
                         "using data.md averages")
    return out, notes


def estimate(cfg: EvalConfig, calib: dict | None,
             samples: Mapping[str, Sequence[DatasetSample]] | None = None,
             done_fraction: float = 0.0) -> dict:
    notes: list[str] = []
    if samples is None:
        samples, notes = _load_samples(cfg)
    runs = expand_runs(cfg)
    runs_per_mode: dict[str, int] = defaultdict(int)
    for r in runs:
        runs_per_mode[r.mode] += 1

    per_ds: dict[str, dict] = {}
    for name in cfg.data.datasets:
        ss = cfg.data.short_side.get(name)
        if name in samples:
            lst = list(samples[name])
            tokens = sum(tokens_for_sample(s) for s in lst)
            vis = [visual_tokens(s.width, s.height, ss, cfg.model.in_token_limit) for s in lst]
            per_ds[name] = {"n": len(lst), "tokens": tokens,
                            "vis_mean": sum(vis) / max(len(vis), 1), "vis_max": max(vis, default=0),
                            "source": "samples"}
        else:
            tier = cfg.data.subset if cfg.data.subset in FALLBACK_N else "dev"
            n = FALLBACK_N[tier].get(name, 50)
            if cfg.data.limit:
                n = min(n, cfg.data.limit)
            per_ds[name] = {"n": n, "tokens": n * FALLBACK_TOKENS_PER_IMAGE.get(name, 300),
                            "vis_mean": FALLBACK_VIS_TOKENS, "vis_max": FALLBACK_VIS_TOKENS,
                            "source": "data.md"}

    rows = []
    tot_gen = tot_tok = 0
    lo_h = hi_h = 0.0
    for name, d in per_ds.items():
        for mode, nruns in runs_per_mode.items():
            n_gen = d["n"] * nruns
            n_tok = d["tokens"] * nruns
            if calib and mode in calib.get("per_mode", {}) and calib["per_mode"][mode].get("tokens_per_s"):
                pm = calib["per_mode"][mode]
                tps = float(pm["tokens_per_s"])
                pre = float(pm.get("prefill_s_per_1k_vis_tokens") or 0.0) * d["vis_mean"] / 1000
                t = n_tok / tps + n_gen * pre
                t_lo, t_hi = 0.8 * t, 1.25 * t
            else:
                if mode == "slow":
                    t_lo = n_tok / SLOW_TOK_S[1]
                    t_hi = n_tok / SLOW_TOK_S[0]
                else:
                    t_lo = n_tok / (SLOW_TOK_S[1] * MTP_TOKENS_PER_FORWARD[1])
                    t_hi = n_tok / (SLOW_TOK_S[0] * MTP_TOKENS_PER_FORWARD[0])
                t_lo += n_gen * PREFILL_S[0]
                t_hi += n_gen * PREFILL_S[1]
            rows.append({"dataset": name, "mode": mode, "n_generations": n_gen,
                         "est_tokens": int(n_tok), "est_hours_low": t_lo / 3600,
                         "est_hours_high": t_hi / 3600, "source": d["source"]})
            tot_gen += n_gen
            tot_tok += n_tok
            lo_h += t_lo / 3600
            hi_h += t_hi / 3600

    remaining = max(0.0, 1.0 - float(done_fraction))
    vis_max = max((d["vis_max"] for d in per_ds.values()), default=0)
    vram = None
    if calib and calib.get("peak_vram_mb_vs_vis_tokens"):
        mb = _interp(calib["peak_vram_mb_vs_vis_tokens"], vis_max)
        vram = None if mb is None else mb / 1024
    if vram is None:
        vram = WEIGHTS_GB.get(cfg.model.dtype, 7.7) + ACT_GB_NO_CALIB
        notes.append(f"peak VRAM is a guess: weights + {ACT_GB_NO_CALIB} GB (no calibration)")
    if not calib:
        notes.append(f"no calibration.json: assumed slow {SLOW_TOK_S[0]:.0f}-{SLOW_TOK_S[1]:.0f} "
                     f"tok/s, fast/hybrid {MTP_TOKENS_PER_FORWARD[0]:.0f}-"
                     f"{MTP_TOKENS_PER_FORWARD[1]:.0f} tokens/forward, prefill "
                     f"{PREFILL_S[0]}-{PREFILL_S[1]} s/generation")
    return {"n_generations": int(tot_gen), "est_tokens": int(tot_tok),
            "est_hours": {"low": lo_h * remaining, "high": hi_h * remaining},
            "est_peak_vram_gb": round(vram, 2), "max_visual_tokens": int(vis_max),
            "done_fraction": float(done_fraction), "calibrated": bool(calib),
            "by_dataset_mode": rows, "notes": notes}


def format_estimate(est: dict) -> str:
    lines = [f"generations: {est['n_generations']}  est. output tokens: {est['est_tokens']}",
             f"time: {est['est_hours']['low']:.2f}-{est['est_hours']['high']:.2f} h"
             + (f" (remaining after {est['done_fraction']:.0%} done)" if est["done_fraction"] else ""),
             f"peak VRAM: ~{est['est_peak_vram_gb']:.1f} GB (max visual tokens {est['max_visual_tokens']})"]
    for r in est["by_dataset_mode"]:
        lines.append(f"  {r['dataset']:<10} {r['mode']:<6} gens={r['n_generations']:<6} "
                     f"tok={r['est_tokens']:<8} {r['est_hours_low']:.2f}-{r['est_hours_high']:.2f} h"
                     f" [{r['source']}]")
    lines += [f"note: {n}" for n in est["notes"]]
    return "\n".join(lines)
