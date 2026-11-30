"""RefCOCOg (umd) referring-expression eval: Rex-Omni-EvalData JSONL -> one sample per query,
the train-overlap filter against the C2/C1 training pools, and the eval subset.

Source: `_annotations/box_eval/RefCOCOg_val.jsonl` of Rex-Omni-EvalData at the pinned
revision (scripts/download_refcocog.sh). Each row is one (ref, sentence) query with exactly
one category (the expression) and one GT box in original pixels; `image_path` is
`coco/train2014/COCO_train2014_<id12>.jpg`, so several rows share an image. The images are
read from the COCO train2017 folder (COCO 2017 keeps the 2014 ids).

sample_id = `<image_path>#<k>`, k = occurrence index of that image_path in file order, so ids
are unique per query and stable for the pinned JSONL.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional, Sequence

from la.schemas import DatasetSample, GTInstance

if TYPE_CHECKING:
    from la.data.registry import DatasetInfo

_REX_IMG_RE = re.compile(r"^coco/train2014/COCO_train2014_(\d{12})\.jpg$")

# c2_select.py ranks the COCO held-out split with split_seed + 2 and takes a prefix of
# --n-coco images (30 in the chain, 100 for v2 seed 0); every n <= this is covered.
SELECT_PREFIX = 200

EXCLUDE_SCHEMA = "la.refcocog_exclude/1"


def coco_id(rex_image_path: str) -> int:
    m = _REX_IMG_RE.match(rex_image_path)
    if m is None:
        raise ValueError(f"not a COCO train2014 Rex path: {rex_image_path!r}")
    return int(m.group(1))


def official_key(cid: int) -> str:
    """The COCO official-train sample_id of image `cid` (la.data.official)."""
    return f"official:{cid:012d}"


def image_file(root: str, rex_image_path: str) -> str:
    return os.path.join(root, f"{coco_id(rex_image_path):012d}.jpg")


def with_query_ids(rows: Sequence[dict]) -> list[dict]:
    """Copies of `rows` with "sample_id" = "<image_path>#<k>" and "rex_image_path".

    Checks the shape REC scoring relies on: one category, one GT key equal to it, one box.
    """
    seen: dict[str, int] = {}
    out = []
    for i, r in enumerate(rows):
        rel = r["image_path"]
        coco_id(rel)
        cats = r.get("categories") or []
        gt = r.get("gt") or {}
        boxes = [b for v in gt.values() for b in v]
        if len(cats) != 1 or list(gt) != cats or len(boxes) != 1 or len(boxes[0]) != 4:
            raise ValueError(f"RefCOCOg row {i} ({rel}): want one expression and one box, got "
                             f"categories={cats!r}, gt keys={list(gt)!r}, {len(boxes)} boxes")
        k = seen.get(rel, 0)
        seen[rel] = k + 1
        out.append(dict(r, sample_id=f"{rel}#{k}", rex_image_path=rel))
    return out


def gt_box(row: dict) -> tuple[float, float, float, float]:
    b = next(iter(row["gt"].values()))[0]
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))


def row_to_sample(row: dict, info: "DatasetInfo", size: tuple[int, int], split: str = "full",
                  meta: Optional[dict[str, Any]] = None) -> DatasetSample:
    expr = row["categories"][0]
    rel = row["rex_image_path"]
    m: dict[str, Any] = {"n_gt": 1, "source": "rex", "coco_id": coco_id(rel),
                         "rex_image_path": rel}
    if meta:
        m.update(meta)
    w, h = size
    return DatasetSample(dataset=info.name, sample_id=row["sample_id"],
                         image_path=image_file(info.root, rel), width=int(w), height=int(h),
                         task=info.task, metric=info.metric, categories=(expr,),
                         gt=(GTInstance(label=expr, kind="box", xyxy=gt_box(row)),),
                         split=split, meta=m)


def samples_for_rows(info: "DatasetInfo", rows: Sequence[dict], split: str = "full",
                     require_images: bool = True) -> list[DatasetSample]:
    """Rows (with query ids) -> samples; sizes from the image header (one read per image)."""
    from la.data.images import image_size
    sizes: dict[str, tuple[int, int]] = {}
    out = []
    for r in rows:
        path = image_file(info.root, r["rex_image_path"])
        extra: dict = {}
        if path not in sizes:
            if os.path.exists(path):
                sizes[path] = image_size(path)
            elif require_images:
                raise FileNotFoundError(f"{info.name}: image not found: {path} (COCO train2017 "
                                        f"not extracted? see scripts/download_train_data.sh)")
            else:
                sizes[path] = (0, 0)
        if sizes[path] == (0, 0):
            extra = {"size_known": False}
        out.append(row_to_sample(r, info, sizes[path], split=split, meta=extra))
    return out


# --- train-overlap filter -------------------------------------------------------------------

def _rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def used_coco_keys(data_cfg: Mapping[str, Any], split_docs: Mapping[str, dict],
                   select_prefix: int = SELECT_PREFIX) -> dict[str, list[str]]:
    """COCO official keys a training config touches, per role, recomputed with the training
    code's own rules (la.train.loop._load_data, scripts/c2_select.py).

    data_cfg: the config's `data` section (datasets weights, max_train_samples, split_seed,
    heldout_loss_samples, heldout_gen_subset). split_docs: dataset -> official_train split doc
    (configs/splits/<name>_official_train_s<seed>.json) for every dataset in the mixture.
    The pool depends on split_seed only, not on the training seed, so seeds 0-2 share it.
    Roles: train_pool, heldout_loss, heldout_gen, select (prefix of `select_prefix`).
    """
    from la.train.dataset import build_train_pool, pick_gen_subset
    weights = dict(data_cfg["datasets"])
    seed = int(data_cfg.get("split_seed", 0))
    train_ids = {k: list(split_docs[k]["splits"]["train"]) for k in weights}
    held_ids = {k: list(split_docs[k]["splits"]["heldout"]) for k in weights}
    pool = build_train_pool(train_ids, weights, data_cfg.get("max_train_samples"), seed)
    held_all = pick_gen_subset(held_ids, sum(len(v) for v in held_ids.values()), seed)
    n_loss = data_cfg.get("heldout_loss_samples", 100)
    held_loss = held_all if n_loss is None else held_all[:int(n_loss)]
    held_gen = pick_gen_subset(held_ids, int(data_cfg.get("heldout_gen_subset", 0)), seed + 1)
    out = {"train_pool": [s for k, s in pool if k == "COCO"],
           "heldout_loss": [s for k, s in held_loss if k == "COCO"],
           "heldout_gen": [s for k, s in held_gen if k == "COCO"],
           "select": []}
    if "COCO" in held_ids:
        sel = pick_gen_subset({"COCO": held_ids["COCO"]}, select_prefix, seed + 2)
        out["select"] = [s for _, s in sel]
    return out


def pseudo_coco_keys(paths: Iterable[str]) -> set[str]:
    """COCO sample_ids in C2 pseudo-label files (la.c2_pseudo/1 JSONL); missing files skipped."""
    keys: set[str] = set()
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("dataset") == "COCO":
                        keys.add(str(r["sample_id"]))
    return keys


def read_exclude(path: str | Path) -> set[str]:
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != EXCLUDE_SCHEMA:
        raise ValueError(f"{path}: schema {doc.get('schema')!r} != {EXCLUDE_SCHEMA!r}")
    return set(doc["keys"])


def filter_rows(rows: Sequence[dict], exclude: set[str]) -> list[dict]:
    """Rows whose COCO image is not in `exclude` (official keys)."""
    return [r for r in rows if official_key(coco_id(r["rex_image_path"])) not in exclude]


# --- subset ---------------------------------------------------------------------------------

def _area(row: dict) -> float:
    x1, y1, x2, y2 = gt_box(row)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def one_query_per_image(rows: Sequence[dict], seed: int = 0) -> list[dict]:
    """For each image, the query with the lowest sha256 rank (seeded); image order kept."""
    best: dict[str, dict] = {}
    for r in rows:
        rel = r["rex_image_path"]
        if rel not in best or _rank(seed, r["sample_id"]) < _rank(seed, best[rel]["sample_id"]):
            best[rel] = r
    return list(best.values())


def subset_ids(rows: Sequence[dict], n: int, seed: int = 0, n_strata: int = 4) -> list[str]:
    """`n` query ids: one query per image, stratified by GT box area (pixels; COCO images are
    all ~640 px, so this tracks the relative size) into `n_strata` equal-count strata, hash
    ranked within each stratum, quotas as la.data.subsets._quotas. Output in (stratum, rank)
    order; a smaller n is a per-stratum prefix of a larger one."""
    from la.data.subsets import _quotas
    per_img = sorted(one_query_per_image(rows, seed), key=lambda r: (_area(r), r["sample_id"]))
    m = len(per_img)
    strata = [per_img[i * m // n_strata:(i + 1) * m // n_strata] for i in range(n_strata)]
    ranked = [sorted((r["sample_id"] for r in s), key=lambda i: _rank(seed, i)) for s in strata]
    q = _quotas([len(s) for s in ranked], n)
    return [i for s, k in zip(ranked, q) for i in s[:k]]


def area_edges(rows: Sequence[dict], seed: int = 0, n_strata: int = 4) -> list[tuple[int, int]]:
    per_img = sorted(one_query_per_image(rows, seed), key=lambda r: (_area(r), r["sample_id"]))
    m = len(per_img)
    out = []
    for i in range(n_strata):
        s = per_img[i * m // n_strata:(i + 1) * m // n_strata]
        out.append((int(_area(s[0])), int(_area(s[-1]))) if s else (0, 0))
    return out
