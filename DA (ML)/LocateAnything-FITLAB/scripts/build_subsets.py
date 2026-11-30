#!/usr/bin/env python
"""Build the committed subset files configs/subsets/<Name>_<tier><n>_s<seed>.txt
(SPEC §7.2) and, optionally, the P4 split files configs/splits/*.json (SPEC §7.3).

Needs only the Rex JSONL files under $DATA_DIR, not the images.

  python scripts/build_subsets.py                       # all five box datasets
  python scripts/build_subsets.py --check               # verify committed files reproduce
  python scripts/build_subsets.py --splits rex_internal --datasets SROIE HierText
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from la.data import registry  # noqa: E402
from la.data.rex import file_sha256, read_rex_jsonl  # noqa: E402
from la.data.subsets import (SUBSET_SIZES, nested_subsets, read_subset_file,  # noqa: E402
                             strata_edges, subset_filename, write_subset_file)


def build(name: str, seed: int, n_strata: int, out_dir: Path, check: bool) -> bool:
    info = registry.get_info(name)
    rows = read_rex_jsonl(info.jsonl)
    sha = file_sha256(info.jsonl)
    expected = registry.JSONL_SHA256.get(name)
    if expected and sha != expected:
        print(f"WARNING {name}: JSONL sha256 {sha[:12]} != pinned {expected[:12]} "
              f"(revision {registry.REX_REVISION[:8]})", file=sys.stderr)
    sizes = SUBSET_SIZES[name]
    tiers = nested_subsets(rows, sizes, seed=seed, n_strata=n_strata)
    edges = strata_edges(rows, n_strata)
    ok = True
    for tier, ids in tiers.items():
        path = out_dir / subset_filename(name, tier, sizes[tier], seed)
        if check:
            if not path.exists():
                print(f"MISSING {path}")
                ok = False
                continue
            old, hdr = read_subset_file(path)
            same = old == ids and hdr.get("jsonl_sha256") == sha
            print(f"{'OK     ' if same else 'DIFFERS'} {path.name}")
            ok &= same
            continue
        header = {"dataset": name, "tier": tier, "n": len(ids), "seed": seed,
                  "n_strata": n_strata,
                  "strata_edges_n_gt": " ".join(f"{a}-{b}" for a, b in edges),
                  "jsonl": os.path.relpath(info.jsonl, registry.data_dir()),
                  "jsonl_sha256": sha, "rex_revision": registry.REX_REVISION,
                  "rule": "data.md §4.1 stratified sha256 hash; mini is a prefix of dev per stratum",
                  "generated_by": "scripts/build_subsets.py"}
        write_subset_file(path, ids, header)
        print(f"wrote {path} ({len(ids)} ids)")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(SUBSET_SIZES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-strata", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None, help="default: configs/subsets")
    ap.add_argument("--check", action="store_true", help="verify instead of writing")
    ap.add_argument("--splits", choices=["rex_internal", "official_train"], default=None,
                    help="also (re)build P4 split files for --datasets")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--heldout-frac", type=float, default=0.15)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--skip-subsets", action="store_true")
    ap.add_argument("--overwrite-splits", action="store_true",
                    help="replace a split file built with other heldout/max-train settings")
    args = ap.parse_args()

    out = args.out or registry.configs_dir() / "subsets"
    ok = True
    if not args.skip_subsets:
        for name in args.datasets:
            if name not in SUBSET_SIZES:
                print(f"no subset sizes for {name}", file=sys.stderr)
                return 2
            ok &= build(name, args.seed, args.n_strata, out, args.check)
    if args.splits:
        from la.data.splits import make_splits, splits_path
        for name in args.datasets:
            sp = make_splits(name, args.splits, args.split_seed, args.heldout_frac,
                             args.max_train, overwrite=args.overwrite_splits)
            print(f"wrote {splits_path(name, args.splits, args.split_seed)} "
                  + " ".join(f"{k}={len(v)}" for k, v in sp.items()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
