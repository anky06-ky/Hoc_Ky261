"""Seeds x passes -> mean ± std summary rows (SPEC §5.1, §6.4 "summary")."""
from __future__ import annotations

import statistics
from typing import Any, Callable, Optional, Sequence

SUMMARY_FIELDS = ("dataset", "mode", "variant", "greedy", "adapter")


def _get(path: Sequence[str]) -> Callable[[dict], Optional[float]]:
    def f(g: dict) -> Optional[float]:
        cur: Any = g
        for p in path:
            if not isinstance(cur, dict) or cur.get(p) is None:
                return None
            cur = cur[p]
        return float(cur)
    return f


METRICS: dict[str, Callable[[dict], Optional[float]]] = {
    "compat_f1_miou": _get(("compat", "f1_miou")),
    "compat_f1_50": _get(("compat", "f1_50")),
    "compat_f1_95": _get(("compat", "f1_95")),
    "clean_text_exact_f1_miou": _get(("clean", "text_exact", "f1_miou")),
    "clean_class_f1_miou": _get(("clean", "class", "f1_miou")),
    "clean_agnostic_f1_miou": _get(("clean", "agnostic", "f1_miou")),
    "rec_acc_50": _get(("rec", "acc_50")),
    "rec_miou": _get(("rec", "miou")),
    "fallback_rate": _get(("decode", "fallback_rate")),
    "t_generate_mean_s": _get(("timing", "t_generate_mean_s")),
}


def _std(v: Sequence[float]) -> Optional[float]:
    return float(statistics.stdev(v)) if len(v) >= 2 else None


def summarize(per_seed: Sequence[Sequence[float]]) -> Optional[dict]:
    """per_seed[i] = values of seed i over its passes (Nones already removed).

    mean, std: over seed means (pass-averaged first), std with ddof=1;
    within_seed_std_mean: mean over seeds of the ddof=1 std over passes (only when some seed
    has more than one pass); all_runs_std: ddof=1 std over every (seed, pass) value.
    """
    per_seed = [list(v) for v in per_seed if len(v) > 0]
    if not per_seed:
        return None
    seed_means = [float(statistics.mean(v)) for v in per_seed]
    flat = [x for v in per_seed for x in v]
    within = [statistics.stdev(v) for v in per_seed if len(v) >= 2]
    return {
        "mean": float(statistics.mean(seed_means)),
        "std": _std(seed_means),
        "n": len(seed_means),
        "within_seed_std_mean": float(statistics.mean(within)) if within else None,
        "all_runs_std": _std(flat),
    }


def aggregate_groups(groups: Sequence[dict]) -> list[dict]:
    """One row per (dataset, mode, variant, greedy, adapter), in first-appearance order.

    Greedy groups (seed None) form a single "seed" whose passes are the greedy passes.
    """
    rows: dict[tuple, dict[Any, list[dict]]] = {}
    for g in groups:
        key = tuple(g.get(f) for f in SUMMARY_FIELDS)
        rows.setdefault(key, {}).setdefault(g.get("seed"), []).append(g)

    out: list[dict] = []
    for key, by_seed in rows.items():
        row: dict[str, Any] = dict(zip(SUMMARY_FIELDS, key))
        row["n_seeds"] = len(by_seed)
        row["passes"] = max(len(v) for v in by_seed.values())
        row["n_runs"] = sum(len(v) for v in by_seed.values())
        row["complete"] = all(g.get("complete", True) for v in by_seed.values() for g in v)
        for name, get in METRICS.items():
            per_seed = []
            for gs in by_seed.values():
                gs = sorted(gs, key=lambda g: g.get("pass_idx") or 0)
                per_seed.append([x for x in (get(g) for g in gs) if x is not None])
            row[name] = summarize(per_seed)
        out.append(row)
    return out
