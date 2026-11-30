"""Dataset registry and `load_dataset` (SPEC §7.1).

Paths in DATASETS keep the literal `$DATA_DIR` prefix so the module imports without the
environment; `get_info(name)` returns a copy with `$DATA_DIR` resolved.
"""
from __future__ import annotations

import dataclasses
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from la.schemas import DatasetSample, MetricKind, Task
from la.data.images import image_size, size_cache
from la.data.rex import read_rex_jsonl, rex_row_to_sample
from la.data.subsets import SUBSET_ALIAS, read_subset_file

_DD = "$DATA_DIR"


@dataclass(frozen=True)
class DatasetInfo:
    name: str                 # "SROIE","HierText","DocLayNet","Dense200","COCO","Dense200Point","RefCOCOg"
    task: Task                # ocr | ocr | layout | detection | detection | pointing | grounding
    metric: MetricKind        # other_metric x4 | coco_fasteval | point_metric
    root: str                 # $DATA_DIR/<Name>   (image_root; JSONL image_path is relative to it)
    jsonl: str                # $DATA_DIR/<Name>/_annotations/box_eval/<Name>.jsonl (point_eval for points)
    n_expected: int           # 360, 1723, 6480, 200, 4952, 200, 4889


def _box(name: str, task: Task, metric: MetricKind, n: int) -> DatasetInfo:
    return DatasetInfo(name, task, metric, f"{_DD}/{name}",
                       f"{_DD}/{name}/_annotations/box_eval/{name}.jsonl", n)


DATASETS: dict[str, DatasetInfo] = {
    "SROIE": _box("SROIE", "ocr", "other_metric", 360),
    "HierText": _box("HierText", "ocr", "other_metric", 1723),
    "DocLayNet": _box("DocLayNet", "layout", "other_metric", 6480),
    "Dense200": _box("Dense200", "detection", "other_metric", 200),
    "COCO": _box("COCO", "detection", "coco_fasteval", 4952),
    # Same images and download as Dense200 (point_eval JSONL ships in the Dense200 folder).
    "Dense200Point": DatasetInfo("Dense200Point", "pointing", "point_metric", f"{_DD}/Dense200",
                                 f"{_DD}/Dense200/_annotations/point_eval/Dense200.jsonl", 200),
    # RefCOCOg umd val (Rex-Omni-EvalData RefCOCOg_val.jsonl, one row per query): images are COCO
    # train2014 ids read from the train2017 folder; rows -> samples in la.data.refcoco.
    "RefCOCOg": DatasetInfo("RefCOCOg", "grounding", "other_metric",
                            f"{_DD}/COCO/official/train2017",
                            f"{_DD}/RefCOCOg/_annotations/box_eval/RefCOCOg_val.jsonl", 4889),
}

# Datasets whose rows are not one image each (la.data.refcoco); generic Rex tooling
# (check_data.py, build_subsets.py, rex_internal splits) does not apply to them.
QUERY_DATASETS = frozenset({"RefCOCOg"})

# sha256 of the JSONL files at Rex-Omni-EvalData revision daff862b (checked 2026-10-17;
# sizes match the HF tree API, DocLayNet also matches its LFS oid).
REX_REVISION = "daff862ba483f56ccaba9af5a12e118a9372ede8"
JSONL_SHA256: dict[str, str] = {
    "SROIE": "5da3956120c95571ab6cda120c174cf0c763e87444fde529d20bbae08c3ebe51",
    "HierText": "1ced2c6f2e6fbdc0e5c86af7399af26bea461145a2dea02be0a3a8cb3c73a985",
    "DocLayNet": "69311ccd20cad160985687e36a702f13396b1be9f83bac79effa53936217ab4b",
    "Dense200": "c10545c598fbd14f757fc55953bdf5de3acd692f755a2df9fb626641ad840ba6",
    "COCO": "29950dcff149b6cc21abdee001bbd54af7c18d77bc641f8a3f23a93d8d797f34",
    "Dense200Point": "8073bdcfc9343c160cb55ab3b15700fd80a11a7b41d204f3f5ca457b5c32a4ae",
    # 2026-11-04, scripts/download_refcocog.sh (size + git blob sha1 match the HF tree).
    "RefCOCOg": "9f7ecd3fc2d11a554ebd5ddafd13d62231796bf53a21a6dd70e6bcbe7d997d3c",
}

SPLIT_SUBSETS = ("train", "heldout", "test")

# COCO crowd GT is not in the Rex JSONL; FastEvaluate reads it from the official json, so
# predictions on crowd regions must be ignored rather than counted as FP (IMPL_B, B -> C).
COCO_INSTANCES = "coco/instances_val2017.json"     # relative to the COCO root


def data_dir() -> str:
    """$DATA_DIR; raises if unset (source env/fitlab.env)."""
    d = os.environ.get("DATA_DIR")
    if not d:
        raise RuntimeError("DATA_DIR is not set; run `source env/fitlab.env`")
    return d


def project_root() -> Path:
    """Repo root ($LA_PROJECT_ROOT, else derived from this file: src/la/data/ -> root)."""
    env = os.environ.get("LA_PROJECT_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[3]


def configs_dir() -> Path:
    return project_root() / "configs"


def _expand(p: str) -> str:
    return data_dir() + p[len(_DD):] if p.startswith(_DD) else p


def get_info(name: str) -> DatasetInfo:
    """DatasetInfo with `$DATA_DIR` resolved."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    info = DATASETS[name]
    return dataclasses.replace(info, root=_expand(info.root), jsonl=_expand(info.jsonl))


def subset_file(name: str, tier: str, seed: int = 0) -> Path:
    """configs/subsets/<Name>_<tier><n>_s<seed>.txt (Dense200Point uses Dense200's)."""
    base = SUBSET_ALIAS.get(name, name)
    hits = sorted((configs_dir() / "subsets").glob(f"{base}_{tier}[0-9]*_s{seed}.txt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one subset file for {base}/{tier}/s{seed} in "
                                f"{configs_dir() / 'subsets'}, found {len(hits)}; run "
                                f"scripts/build_subsets.py")
    return hits[0]


def _resolve_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else project_root() / q


def resolve_subset(name: str, subset: str) -> tuple[Optional[list[str]], str]:
    """(ids in subset order or None for "full", split label for DatasetSample.split).

    subset: "full" | "mini" | "bal" | "dev" | "train" | "heldout" | "test" | "file:<path>" |
    "split:<source>:<split>[:<seed>]". Bare "train"/"heldout"/"test" mean the
    rex_internal splits with split_seed 0.
    """
    if subset == "full":
        return None, "full"
    if subset in ("mini", "bal", "dev"):
        return read_subset_file(subset_file(name, subset))[0], subset
    if subset.startswith("file:"):
        return read_subset_file(_resolve_path(subset[5:]))[0], "full"
    if subset in SPLIT_SUBSETS or subset.startswith("split:"):
        from la.data.splits import split_ids
        if subset.startswith("split:"):
            parts = subset.split(":")
            if len(parts) not in (3, 4):
                raise ValueError(f"bad subset {subset!r}; want split:<source>:<split>[:<seed>]")
            source, split = parts[1], parts[2]
            seed = int(parts[3]) if len(parts) == 4 else 0
        else:
            source, split, seed = "rex_internal", subset, 0
        ids, id_source = split_ids(name, source, split, seed)
        if id_source != "rex":
            raise ValueError(f"{name} {source}/{split} holds official-train ids; "
                             f"use la.data.splits.load_split")
        return ids, split
    raise ValueError(f"unknown subset {subset!r}")


def samples_for_rows(name: str, rows: Sequence[dict], split: str = "full",
                     require_images: bool = True) -> list[DatasetSample]:
    """Rex rows -> samples, sizes from the size cache or the image header.

    With require_images=True every image file must exist, even when the size comes from
    the cache (one stat per row). With require_images=False a missing image gives width=height=0 and
    meta["size_known"]=False (enough for subset/split bookkeeping, not for scoring).
    """
    info = get_info(name)
    cache = size_cache(name)
    out: list[DatasetSample] = []
    for row in rows:
        rel = row["image_path"]
        size = cache.get(rel)
        extra: dict = {}
        path = os.path.join(info.root, rel)
        exists = os.path.exists(path) if (require_images or size is None) else True
        if require_images and not exists:
            raise FileNotFoundError(f"{name}: image not found: {path} (images not "
                                    f"extracted yet? see env/MAC_DOWNLOAD_DATA.md)")
        if size is None:
            if exists:
                size = image_size(path)
            else:
                size, extra = (0, 0), {"size_known": False}
        out.append(rex_row_to_sample(row, info, size, split=split, meta=extra))
    if name == "COCO":
        out = attach_coco_crowd(out, os.path.join(info.root, COCO_INSTANCES))
    return out


_CROWD_CACHE: dict[tuple[str, float], dict[str, list[tuple[str, tuple[float, ...]]]]] = {}
_IMG_POS_CACHE: dict[tuple[str, float], dict[str, int]] = {}


def _coco_crowd_index(path: str) -> dict[str, list[tuple[str, tuple[float, ...]]]]:
    """file_name -> [(category name, xyxy)] of iscrowd=1 annotations, annotation order.
    Also fills `_IMG_POS_CACHE`: file_name -> position in the json `images` array."""
    key = (path, os.path.getmtime(path))
    if key not in _CROWD_CACHE:
        with open(path, "r", encoding="utf-8") as fh:
            ann = json.load(fh)
        names = {int(c["id"]): str(c["name"]) for c in ann["categories"]}
        files = {int(im["id"]): str(im["file_name"]) for im in ann["images"]}
        idx: dict[str, list[tuple[str, tuple[float, ...]]]] = {}
        for a in ann["annotations"]:
            if not a.get("iscrowd", 0):
                continue
            x, y, w, h = (float(v) for v in a["bbox"])
            idx.setdefault(files[int(a["image_id"])], []).append(
                (names[int(a["category_id"])], (x, y, x + w, y + h)))
        _CROWD_CACHE.clear()
        _CROWD_CACHE[key] = idx
        _IMG_POS_CACHE.clear()
        _IMG_POS_CACHE[key] = {str(im["file_name"]): i for i, im in enumerate(ann["images"])}
    return _CROWD_CACHE[key]


def attach_coco_crowd(samples: list[DatasetSample], instances_json: str) -> list[DatasetSample]:
    """Append the official crowd boxes as GTInstance(ignore=True) (meta["crowd"] = count)
    and record meta["coco_img_index"], the image's position in the json `images` array.

    Without the json, samples are returned unchanged with meta["crowd"] = None and one
    warning; COCO precision is then slightly pessimistic on crowd regions.
    """
    from la.schemas import GTInstance
    if not os.path.exists(instances_json):
        if samples:
            warnings.warn(f"COCO: {instances_json} not found; crowd GT not attached "
                          "(predictions on crowd regions count as FP)", stacklevel=3)
        for s in samples:
            s.meta["crowd"] = None
        return samples
    idx = _coco_crowd_index(instances_json)
    pos = _IMG_POS_CACHE[(instances_json, os.path.getmtime(instances_json))]
    out: list[DatasetSample] = []
    for s in samples:
        name = os.path.basename(s.sample_id)
        crowd = idx.get(name, [])
        extra = tuple(GTInstance(label=lab, kind="box", xyxy=xyxy, ignore=True)  # type: ignore[arg-type]
                      for lab, xyxy in crowd)
        meta = dict(s.meta, crowd=len(extra))
        if name in pos:
            meta["coco_img_index"] = pos[name]       # FastEvaluate image order (coco_metric)
        out.append(dataclasses.replace(s, gt=s.gt + extra, meta=meta))
    return out


def load_dataset(name: str, subset: str = "full", limit: int | None = None, *,
                 require_images: bool = True) -> list[DatasetSample]:
    """Samples of `name`, in subset-file order ("full" = JSONL order); first `limit` only."""
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0 or None: {limit}")
    info = get_info(name)
    rows = read_rex_jsonl(info.jsonl)
    if name in QUERY_DATASETS:
        return _load_query_dataset(info, rows, subset, limit, require_images)
    ids, label = resolve_subset(name, subset)
    if ids is not None:
        by_id = {r["image_path"]: r for r in rows}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise KeyError(f"{name}/{subset}: {len(missing)} ids not in {info.jsonl}, "
                           f"e.g. {missing[:3]}")
        rows = [by_id[i] for i in ids]
    if limit is not None:
        rows = rows[:limit]
    return samples_for_rows(name, rows, split=label, require_images=require_images)


def _load_query_dataset(info: DatasetInfo, rows: list[dict], subset: str, limit: int | None,
                        require_images: bool) -> list[DatasetSample]:
    """RefCOCOg: rows get per-query ids (la.data.refcoco); subsets list those ids."""
    from la.data import refcoco
    rows = refcoco.with_query_ids(rows)
    if subset.startswith("split:") or subset in SPLIT_SUBSETS:
        raise ValueError(f"{info.name}: eval-only dataset, no train/heldout/test splits")
    ids, label = resolve_subset(info.name, subset)
    if ids is not None:
        by_id = {r["sample_id"]: r for r in rows}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise KeyError(f"{info.name}/{subset}: {len(missing)} ids not in {info.jsonl}, "
                           f"e.g. {missing[:3]}")
        rows = [by_id[i] for i in ids]
    if limit is not None:
        rows = rows[:limit]
    return refcoco.samples_for_rows(info, rows, split=label, require_images=require_images)
