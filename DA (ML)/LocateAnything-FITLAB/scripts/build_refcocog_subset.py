#!/usr/bin/env python
"""Build the RefCOCOg (umd val) train-overlap exclusion list and the eval subset. CPU only.

    python scripts/build_refcocog_subset.py            # writes the two files below
    python scripts/build_refcocog_subset.py --check    # recompute, compare, check images

1. Exclusion (configs/splits/RefCOCOg_train_overlap.json): every COCO train2017 image that a
   training config with `data.source: official_train` (default: all of configs/*.yaml, i.e.
   C2 v1/v2 arms and C1) touches - train pool, held-out loss and generation images, and the
   first 200 of c2_select.py's COCO held-out ranking - recomputed with the training code's own
   rules from the committed split files (la.data.refcoco.used_coco_keys), plus the COCO ids of
   the C2 pseudo-label files (cache/c2/pseudo_*.jsonl, read only). The pool depends on
   split_seed only, so training seeds 0-2 share it; recorded runs/*/*/train/pool.json counts
   are compared as a cross-check.
2. Subset (configs/subsets/RefCOCOg_bal<N>_s0.txt): RefCOCOg val queries whose image is not
   excluded, one query per image, stratified by GT box area (la.data.refcoco.subset_ids).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from la.data import refcoco, registry  # noqa: E402
from la.data.rex import file_sha256, read_rex_jsonl  # noqa: E402
from la.data.subsets import read_subset_file, subset_filename, write_subset_file  # noqa: E402

NAME = "RefCOCOg"
DEFAULT_N = 400


def _rel(p: str | Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def train_configs(paths: list[str] | None) -> list[Path]:
    import yaml
    cands = [Path(p) for p in paths] if paths else sorted((ROOT / "configs").glob("*.yaml"))
    out = []
    for p in cands:
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        d = doc.get("data") or {}
        if d.get("source") == "official_train" and "COCO" in (d.get("datasets") or {}):
            out.append(p)
    return out


def build_exclusion(cfg_paths: list[Path], pseudo_paths: list[str]) -> dict:
    import yaml
    from la.data.splits import read_splits_file, splits_path
    per_cfg: dict[str, dict] = {}
    keys: set[str] = set()
    split_files: dict[str, str] = {}
    for p in cfg_paths:
        d = yaml.safe_load(p.read_text(encoding="utf-8"))["data"]
        seed = int(d.get("split_seed", 0))
        docs = {}
        for name in d["datasets"]:
            docs[name] = read_splits_file(name, "official_train", seed)
            sp = splits_path(name, "official_train", seed)
            split_files[_rel(sp)] = file_sha256(str(sp))
        roles = refcoco.used_coco_keys(d, docs)
        per_cfg[_rel(p)] = {"sha256": file_sha256(str(p)), "split_seed": seed,
                            "weights": dict(d["datasets"]),
                            "max_train_samples": d.get("max_train_samples"),
                            "counts": {k: len(v) for k, v in roles.items()}}
        for v in roles.values():
            keys.update(v)
    pseudo = refcoco.pseudo_coco_keys(pseudo_paths)
    pseudo_new = pseudo - keys
    keys |= pseudo
    return {"schema": refcoco.EXCLUDE_SCHEMA,
            "rule": "COCO official keys touched by official_train configs (train pool, "
                    "heldout loss/gen, c2_select prefix) + pseudo-label COCO ids",
            "select_prefix": refcoco.SELECT_PREFIX,
            "configs": per_cfg, "split_files": split_files,
            "pseudo_files": {_rel(p): file_sha256(p) for p in pseudo_paths if os.path.exists(p)},
            "n_pseudo_keys": len(pseudo), "n_pseudo_keys_outside_pools": len(pseudo_new),
            "n_keys": len(keys), "keys": sorted(keys)}


def check_recorded_pools(excl: dict) -> list[str]:
    """Compare COCO counts of recorded runs/*/*/train/pool.json with the recomputed configs."""
    msgs = []
    by_mix = {(json.dumps(c["weights"], sort_keys=True), c["max_train_samples"]): (k, c)
              for k, c in excl["configs"].items()}
    for f in sorted(glob.glob(str(ROOT / "runs" / "*" / "*" / "train" / "pool.json"))):
        with open(f, encoding="utf-8") as fh:
            rec = json.load(fh)
        k = (json.dumps(rec.get("weights"), sort_keys=True), rec.get("max_train_samples"))
        if k not in by_mix:
            msgs.append(f"?? {_rel(f)}: no config with this mixture")
            continue
        name, c = by_mix[k]
        want = {r: c["counts"][r] for r in ("train_pool", "heldout_loss", "heldout_gen")}
        got = {r: (rec.get(r) or {}).get("COCO", 0) for r in want}
        msgs.append(f"{'OK' if got == want else 'MISMATCH'} {_rel(f)} vs {name}: {got}")
    return msgs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--configs", nargs="*", default=None,
                    help="training configs (default: every configs/*.yaml with "
                         "data.source official_train and COCO in the mixture)")
    ap.add_argument("--pseudo", nargs="*", default=None,
                    help="pseudo-label JSONL files (default: cache/c2/pseudo_*.jsonl)")
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)

    info = registry.get_info(NAME)
    sha = file_sha256(info.jsonl)
    if sha != registry.JSONL_SHA256[NAME]:
        print(f"WARNING: {info.jsonl} sha256 {sha[:12]} != pinned", file=sys.stderr)
    rows = refcoco.with_query_ids(read_rex_jsonl(info.jsonl))
    cfgs = train_configs(a.configs)
    pseudo = a.pseudo if a.pseudo is not None else sorted(
        glob.glob(str(ROOT / "cache" / "c2" / "pseudo_*.jsonl")))
    excl = build_exclusion(cfgs, pseudo)
    exclude = set(excl["keys"])
    kept = refcoco.filter_rows(rows, exclude)
    n_img = len({r["rex_image_path"] for r in rows})
    n_img_kept = len({r["rex_image_path"] for r in kept})
    excl["refcocog"] = {"jsonl": os.path.relpath(info.jsonl, registry.data_dir()),
                        "jsonl_sha256": sha, "refs_before": len(rows), "refs_after": len(kept),
                        "images_before": n_img, "images_after": n_img_kept}
    ids = refcoco.subset_ids(kept, a.n, seed=a.seed)
    excl_path = ROOT / "configs" / "splits" / f"{NAME}_train_overlap.json"
    sub_path = ROOT / "configs" / "subsets" / subset_filename(NAME, "bal", a.n, a.seed)

    for c, v in excl["configs"].items():
        print(f"{c}: {v['counts']}")
    print(f"exclusion: {excl['n_keys']} COCO keys ({excl['n_pseudo_keys']} pseudo, "
          f"{excl['n_pseudo_keys_outside_pools']} of them outside the recomputed pools)")
    print(f"RefCOCOg val: {len(rows)} refs / {n_img} images -> {len(kept)} refs / "
          f"{n_img_kept} images after the filter "
          f"(dropped {len(rows) - len(kept)} refs, {n_img - n_img_kept} images)")
    for m in check_recorded_pools(excl):
        print("pool check:", m)

    ok = True
    if a.check:
        old = json.loads(excl_path.read_text(encoding="utf-8"))
        same = old.get("keys") == excl["keys"]
        print(f"{'OK     ' if same else 'DIFFERS'} {_rel(excl_path)}")
        old_ids, hdr = read_subset_file(sub_path)
        same_sub = old_ids == ids and hdr.get("jsonl_sha256") == sha
        print(f"{'OK     ' if same_sub else 'DIFFERS'} {_rel(sub_path)}")
        leak = [i for i in old_ids
                if refcoco.official_key(refcoco.coco_id(i.split("#")[0])) in exclude]
        missing = [i for i in old_ids
                   if not os.path.exists(refcoco.image_file(info.root, i.split("#")[0]))]
        print(f"subset: {len(leak)} ids in the exclusion, {len(missing)} images missing")
        ok = same and same_sub and not leak and not missing
        return 0 if ok else 1

    excl_path.write_text(json.dumps(excl, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {_rel(excl_path)}")
    edges = refcoco.area_edges(kept, seed=a.seed)
    header = {"dataset": NAME, "tier": "bal", "n": len(ids), "seed": a.seed, "n_strata": 4,
              "strata_edges_gt_area_px": " ".join(f"{x}-{y}" for x, y in edges),
              "jsonl": os.path.relpath(info.jsonl, registry.data_dir()),
              "jsonl_sha256": sha, "rex_revision": registry.REX_REVISION,
              "exclusion_file": _rel(excl_path),
              "exclusion_sha256": hashlib.sha256(excl_path.read_bytes()).hexdigest(),
              "pool_after_filter": f"{len(kept)} refs / {n_img_kept} images",
              "rule": "train-overlap filter, then one query per image (lowest sha256 rank), "
                      "4 GT-area strata, sha256 rank within stratum",
              "generated_by": "scripts/build_refcocog_subset.py"}
    write_subset_file(sub_path, ids, header)
    print(f"wrote {_rel(sub_path)} ({len(ids)} ids)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
