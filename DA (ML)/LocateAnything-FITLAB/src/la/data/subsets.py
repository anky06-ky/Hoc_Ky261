"""Deterministic stratified hash subsets (data.md §4.1) and the committed subset files."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

from la.data.rex import n_gt_boxes

# data.md §4.2 / SPEC §7.2. Dense200Point reuses the Dense200 files (same images).
# bal: 50 images per dataset, stratified like the other tiers (so bal ⊂ dev). Replaces
# `dev` + `data.limit: 50`, whose rows[:50] keeps only the sparsest strata (2026-10-29).
SUBSET_SIZES: dict[str, dict[str, int]] = {
    "SROIE": {"mini": 20, "bal": 50, "dev": 60},
    "HierText": {"mini": 30, "bal": 50, "dev": 100},
    "DocLayNet": {"mini": 40, "bal": 50, "dev": 150},
    "Dense200": {"mini": 20, "bal": 50, "dev": 50},
    "COCO": {"mini": 50, "bal": 50, "dev": 200},
}
SUBSET_ALIAS: dict[str, str] = {"Dense200Point": "Dense200"}


def _rank_key(seed: int, image_path: str) -> str:
    return hashlib.sha256(f"{seed}:{image_path}".encode("utf-8")).hexdigest()


def strata(rows: Sequence[dict], n_strata: int = 4) -> list[list[dict]]:
    """Rows sorted by (n_gt_boxes, image_path), cut into `n_strata` contiguous equal-count
    strata (sizes differ by at most one)."""
    srt = sorted(rows, key=lambda r: (n_gt_boxes(r), r["image_path"]))
    n = len(srt)
    return [srt[i * n // n_strata:(i + 1) * n // n_strata] for i in range(n_strata)]


def _quotas(sizes: Sequence[int], n: int) -> list[int]:
    """Deal `n` picks round-robin over strata ordered larger-first (ties: lower index),
    skipping full strata. Gives ceil/floor(n/k) per stratum and is monotone in n."""
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))
    q = [0] * len(sizes)
    left = min(n, sum(sizes))
    while left > 0:
        for i in order:
            if left == 0:
                break
            if q[i] < sizes[i]:
                q[i] += 1
                left -= 1
    return q


def _ranked_strata(rows: Sequence[dict], seed: int, n_strata: int) -> list[list[str]]:
    ids = [r["image_path"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image_path in rows")
    return [sorted((r["image_path"] for r in s), key=lambda p: _rank_key(seed, p))
            for s in strata(rows, n_strata)]


def stratified_hash_subset(rows: Sequence[dict], n: int, seed: int = 0, n_strata: int = 4
                           ) -> list[str]:
    """`n` image_paths in (stratum, rank) order. n >= len(rows) returns every row."""
    ranked = _ranked_strata(rows, seed, n_strata)
    q = _quotas([len(s) for s in ranked], n)
    return [p for s, k in zip(ranked, q) for p in s[:k]]


def nested_subsets(rows: Sequence[dict], sizes: Mapping[str, int], seed: int = 0,
                   n_strata: int = 4) -> dict[str, list[str]]:
    """Several tiers from one ranking; a smaller tier is the per-stratum rank prefix of a
    larger one (e.g. mini ⊂ dev)."""
    ranked = _ranked_strata(rows, seed, n_strata)
    lens = [len(s) for s in ranked]
    out: dict[str, list[str]] = {}
    for tier, n in sizes.items():
        q = _quotas(lens, n)
        out[tier] = [p for s, k in zip(ranked, q) for p in s[:k]]
    return out


def strata_edges(rows: Sequence[dict], n_strata: int = 4) -> list[tuple[int, int]]:
    """(min, max) GT box count per stratum, for subset file headers."""
    return [(n_gt_boxes(s[0]), n_gt_boxes(s[-1])) if s else (0, 0)
            for s in strata(rows, n_strata)]


def subset_filename(name: str, tier: str, n: int, seed: int = 0) -> str:
    return f"{name}_{tier}{n}_s{seed}.txt"


def write_subset_file(path: str | Path, ids: Sequence[str], header: Mapping[str, object]
                      ) -> None:
    """One image_path per line, preceded by `# key: value` header comments."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in ids:
        if "\n" in i or i.startswith("#") or i != i.strip():
            raise ValueError(f"id not representable in a subset file: {i!r}")
    lines = [f"# {k}: {v}" for k, v in header.items()] + list(ids)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_subset_file(path: str | Path) -> tuple[list[str], dict[str, str]]:
    """(ids in file order, header dict). Blank lines are skipped; '#' lines are header."""
    ids: list[str] = []
    header: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                k, v = body.split(":", 1)
                header[k.strip()] = v.strip()
            continue
        ids.append(line)
    return ids, header
