#!/usr/bin/env python
"""Check the extracted eval data under $DATA_DIR (SPEC §7.2, R20) and fill the size cache.

Per dataset: JSONL present and sha256 vs the pinned Rex revision, row count vs n_expected,
every image_path resolves (incl. the non-ASCII Dense200 names), subset-file headers match
the JSONL, EXIF orientation != 1 count. Sizes go to $DATA_DIR/<root>/_cache/sizes.json.

  python scripts/check_data.py [--datasets SROIE ...] [--json out.json] [--split-content]
Exit code 0 = all checked datasets OK, 1 = a problem, 2 = usage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from la.data import registry  # noqa: E402
from la.data.images import exif_orientation, image_size, size_cache, write_size_cache  # noqa: E402
from la.data.rex import file_sha256, read_rex_jsonl  # noqa: E402
from la.data.subsets import SUBSET_ALIAS, read_subset_file  # noqa: E402


def check(name: str, split_content: bool) -> dict:
    info = registry.get_info(name)
    rep: dict = {"dataset": name, "ok": True, "problems": [], "warnings": []}
    if not os.path.exists(info.jsonl):
        rep.update(ok=False, problems=[f"JSONL missing: {info.jsonl}"])
        return rep
    sha = file_sha256(info.jsonl)
    rep["jsonl_sha256"] = sha
    if registry.JSONL_SHA256.get(name) not in (None, sha):
        rep["warnings"].append("JSONL sha256 differs from the pinned Rex revision")
    rows = read_rex_jsonl(info.jsonl)
    rep["n_rows"] = len(rows)
    if len(rows) != info.n_expected:
        rep["problems"].append(f"{len(rows)} rows, expected {info.n_expected}")

    cache = size_cache(name)
    new_sizes: dict[str, tuple[int, int]] = {}
    missing: list[str] = []
    non_ascii = [r["image_path"] for r in rows if not r["image_path"].isascii()]
    exif_rot = 0
    for r in rows:
        rel = r["image_path"]
        p = os.path.join(info.root, rel)
        if not os.path.exists(p):
            missing.append(rel)
            continue
        if rel not in cache:
            new_sizes[rel] = image_size(p)
        if exif_orientation(p) not in (0, 1):
            exif_rot += 1
    rep["n_missing_images"] = len(missing)
    rep["missing_examples"] = missing[:5]
    rep["n_non_ascii"] = len(non_ascii)
    rep["n_non_ascii_missing"] = len(set(non_ascii) & set(missing))
    rep["n_exif_rotated"] = exif_rot
    if missing:
        rep["problems"].append(f"{len(missing)} images missing")
    if exif_rot:
        rep["warnings"].append(f"{exif_rot} images have EXIF orientation != 1 (not transposed)")
    if new_sizes:
        rep["size_cache"] = write_size_cache(name, new_sizes)
        rep["n_sizes_added"] = len(new_sizes)

    # Subset files are built from the box JSONL of the base dataset (Dense200Point -> Dense200).
    base = SUBSET_ALIAS.get(name, name)
    base_jsonl = registry.get_info(base).jsonl
    base_sha = sha if base == name else (file_sha256(base_jsonl)
                                         if os.path.exists(base_jsonl) else None)
    for tier in ("mini", "bal", "dev"):
        try:
            f = registry.subset_file(name, tier)
        except FileNotFoundError:
            rep["warnings"].append(f"no {tier} subset file")
            continue
        ids, hdr = read_subset_file(f)
        if base_sha is not None and hdr.get("jsonl_sha256") != base_sha:
            rep["problems"].append(f"{f.name} was built from a different JSONL")
        ids_set = {r["image_path"] for r in rows}
        if not set(ids) <= ids_set:
            rep["problems"].append(f"{f.name} has ids not in the JSONL")

    if split_content:
        from la.data.splits import splits_path, verify_splits_file
        p = splits_path(name, "rex_internal")
        rep["split_content_ok"] = False
        if not p.exists():
            rep["warnings"].append(f"split content check skipped: {p.name} not found")
        elif missing:
            rep["warnings"].append(f"split content check skipped: {len(missing)} images missing")
        else:
            try:
                verify_splits_file(name, "rex_internal", check_content=True)
                rep["split_content_ok"] = True
            except (ValueError, FileNotFoundError) as e:
                rep["problems"].append(f"split check failed: {e}")
    rep["ok"] = not rep["problems"]
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+",
                    default=[n for n in registry.DATASETS if n not in registry.QUERY_DATASETS],
                    help="default: every image-per-row dataset (RefCOCOg: "
                         "scripts/build_refcocog_subset.py --check)")
    ap.add_argument("--json", type=Path, default=None, help="write the report here")
    ap.add_argument("--split-content", action="store_true",
                    help="verify the committed rex_internal split file (inputs, ids, image "
                         "bytes; slow on NFS)")
    args = ap.parse_args()
    reports = []
    for name in args.datasets:
        if name not in registry.DATASETS:
            print(f"unknown dataset {name}", file=sys.stderr)
            return 2
        if name in registry.QUERY_DATASETS:
            print(f"{name}: not checked here; use scripts/build_refcocog_subset.py --check",
                  file=sys.stderr)
            return 2
        rep = check(name, args.split_content)
        reports.append(rep)
        flag = "OK  " if rep["ok"] else "FAIL"
        print(f"{flag} {name}: rows={rep.get('n_rows')} missing={rep.get('n_missing_images')} "
              f"non_ascii={rep.get('n_non_ascii')} exif_rotated={rep.get('n_exif_rotated')}"
              + "".join(f"\n     problem: {p}" for p in rep["problems"])
              + "".join(f"\n     warning: {w}" for w in rep["warnings"]))
    if args.json:
        args.json.write_text(json.dumps(reports, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
    return 0 if all(r["ok"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
