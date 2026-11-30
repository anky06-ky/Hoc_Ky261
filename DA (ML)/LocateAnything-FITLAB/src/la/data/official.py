"""Loaders for official *train* splits, used only by P4 (`source: official_train`).

Every loader returns DatasetSample with split="train" and sample_id "official:<key>",
so ids can never collide with Rex eval ids. GT follows the Rex conventions: xyxy in
original pixels; OCR labels are stripped transcriptions (whitespace-only lines dropped)
with categories ("text line",); GT boxes are grouped by label in first-appearance order,
like the flattened Rex `gt` dict; detection and layout query the GT-present classes in
first-appearance order (as in the Rex JSONL, where `categories == list(gt)`).

Parquet sources need `pyarrow` (imported lazily; `pip install pyarrow`, small).
Images embedded in parquet are extracted once to `<root>/images/`.
"""
from __future__ import annotations

import glob
import gzip
import json
import logging
import os
import random
from typing import Any, Iterable, Iterator, Optional, Sequence

from la.schemas import DatasetSample, GTInstance

log = logging.getLogger("la.data")

OFFICIAL_PREFIX = "official:"
OCR_CATEGORIES = ("text line",)
DOCLAYNET_CLASSES = ("Caption", "Footnote", "Formula", "List-item", "Page-footer",
                     "Page-header", "Picture", "Section-header", "Table", "Text", "Title")


def default_official_root(name: str) -> str:
    from la.data.registry import data_dir
    return os.path.join(data_dir(), name, "official")


def official_key(sample_id: str) -> str:
    return sample_id[len(OFFICIAL_PREFIX):] if sample_id.startswith(OFFICIAL_PREFIX) else sample_id


def _sample(dataset: str, key: str, path: str, w: int, h: int, task: str, metric: str,
            categories: Sequence[str], gt: Sequence[GTInstance], source: str) -> DatasetSample:
    return DatasetSample(dataset=dataset, sample_id=OFFICIAL_PREFIX + key, image_path=path,
                         width=int(w), height=int(h), task=task, metric=metric,  # type: ignore[arg-type]
                         categories=tuple(categories), gt=tuple(gt), split="train",
                         meta={"n_gt": len(gt), "source": source})


def _grouped(pairs: Iterable[tuple[str, tuple[float, float, float, float]]]
             ) -> tuple[list[str], list[GTInstance]]:
    """Group boxes by label in first-appearance order (Rex dict-order semantics)."""
    order: list[str] = []
    by: dict[str, list[tuple[float, float, float, float]]] = {}
    for label, xyxy in pairs:
        if label not in by:
            by[label] = []
            order.append(label)
        by[label].append(xyxy)
    return order, [GTInstance(label=c, kind="box", xyxy=b) for c in order for b in by[c]]


def _ocr_grouped(pairs: Iterable[tuple[Any, tuple[float, float, float, float]]]
                 ) -> list[GTInstance]:
    """OCR GT as Rex stores it: text stripped, empty text dropped, grouped by text."""
    return _grouped((t, b) for t, b in ((str(t).strip(), b) for t, b in pairs) if t)[1]


def _xyxy(b: Sequence[float]) -> tuple[float, float, float, float]:
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))


def _xywh_to_xyxy(b: Sequence[float]) -> tuple[float, float, float, float]:
    return (float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3]))


def _hull(vertices: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(v[0]) for v in vertices]
    ys = [float(v[1]) for v in vertices]
    return (min(xs), min(ys), max(xs), max(ys))


def _iter_parquet(paths: Sequence[str], columns: Sequence[str]) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - depends on env
        raise ImportError("parquet sources need pyarrow: pip install pyarrow") from e
    for p in paths:
        f = pq.ParquetFile(p)
        for batch in f.iter_batches(columns=list(columns), batch_size=64):
            yield from batch.to_pylist()


def _save_image(img: Any, out_dir: str, key: str, default_ext: str) -> str:
    """Write an HF `image` struct ({bytes, path}) once; returns the file path."""
    src = (img or {}).get("path") or ""
    ext = os.path.splitext(src)[1].lower() or default_ext
    path = os.path.join(out_dir, key + ext)
    if not os.path.exists(path):
        data = (img or {}).get("bytes")
        if not data:
            raise ValueError(f"no image bytes for {key}")
        os.makedirs(out_dir, exist_ok=True)
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    return path


# --- SROIE ----------------------------------------------------------------------------------

def sroie_rows_to_samples(rows: Iterable[dict[str, Any]], image_dir: str) -> list[DatasetSample]:
    """Rows of the `jsdnrs/ICDAR2019-SROIE` parquet: key, image, image_size, words, bboxes
    (bboxes are already xyxy pixels, one per text line, aligned with words)."""
    out: list[DatasetSample] = []
    for r in rows:
        key = str(r["key"])
        words, boxes = list(r["words"]), list(r["bboxes"])
        if len(words) != len(boxes):
            raise ValueError(f"SROIE {key}: {len(words)} words vs {len(boxes)} boxes")
        path = _save_image(r.get("image"), image_dir, key, ".jpg")
        size = r.get("image_size") or {}
        w, h = size.get("width"), size.get("height")
        if not w or not h:
            from la.data.images import image_size
            w, h = image_size(path)
        gt = _ocr_grouped((t, _xyxy(b)) for t, b in zip(words, boxes))
        if not gt:
            continue
        out.append(_sample("SROIE", key, path, w, h, "ocr", "other_metric", OCR_CATEGORIES,
                           gt, "official:jsdnrs/ICDAR2019-SROIE"))
    return out


def load_sroie_official(root: Optional[str] = None) -> list[DatasetSample]:
    """626 trainval receipts from `<root>/data/train-*.parquet` (HF layout)."""
    root = root or default_official_root("SROIE")
    paths = sorted(glob.glob(os.path.join(root, "data", "train-*.parquet")))
    if not paths:
        raise FileNotFoundError(f"no SROIE train parquet under {root}/data")
    rows = _iter_parquet(paths, ["key", "image", "image_size", "words", "bboxes"])
    return sroie_rows_to_samples(rows, os.path.join(root, "images"))


# --- HierText -------------------------------------------------------------------------------

def _read_hiertext_gt(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
        text = fh.read()
    try:
        d = json.loads(text)
        return list(d["annotations"]) if isinstance(d, dict) else list(d)
    except json.JSONDecodeError:
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def hiertext_annotations_to_samples(anns: Iterable[dict], image_dir: str
                                    ) -> list[DatasetSample]:
    """Line-level GT, legible lines only, xyxy hull of each line polygon, grouped by
    stripped text in first-appearance order (reading order of paragraphs then lines).
    Images without legible lines are skipped."""
    out: list[DatasetSample] = []
    for a in anns:
        iid = str(a["image_id"])
        gt = _ocr_grouped((ln["text"], _hull(ln["vertices"]))
                          for para in a.get("paragraphs", []) for ln in para.get("lines", [])
                          if ln.get("legible", True) and ln.get("vertices"))
        if not gt:
            continue
        out.append(_sample("HierText", iid, os.path.join(image_dir, iid + ".jpg"),
                           a["image_width"], a["image_height"], "ocr", "other_metric",
                           OCR_CATEGORIES, gt, "official:hiertext"))
    return out


def load_hiertext_official(root: Optional[str] = None, split: str = "train"
                           ) -> list[DatasetSample]:
    """`<root>/gt/<split>.jsonl.gz` + images in `<root>/<split>/<image_id>.jpg`."""
    root = root or default_official_root("HierText")
    gt_path = os.path.join(root, "gt", f"{split}.jsonl.gz")
    if not os.path.exists(gt_path):
        gt_path = gt_path[:-3]
    return hiertext_annotations_to_samples(_read_hiertext_gt(gt_path),
                                           os.path.join(root, split))


# --- DocLayNet ------------------------------------------------------------------------------

def _doclaynet_class(c: Any, key: str) -> str:
    """1-based category_id -> class name; anything outside 1..11 is an error (a 0-based
    source would otherwise shift every label silently)."""
    i = int(c)
    if not 1 <= i <= len(DOCLAYNET_CLASSES):
        raise ValueError(f"DocLayNet {key}: category_id {c!r} outside 1..{len(DOCLAYNET_CLASSES)}")
    return DOCLAYNET_CLASSES[i - 1]


def doclaynet_rows_to_samples(rows: Iterable[dict[str, Any]], image_dir: str
                              ) -> list[DatasetSample]:
    """Rows of `docling-project/DocLayNet-v1.1`: image, bboxes (COCO xywh), category_id
    (1-based, DOCLAYNET_CLASSES), metadata (page_hash, coco_width, coco_height)."""
    out: list[DatasetSample] = []
    for r in rows:
        md = r.get("metadata") or {}
        key = str(md.get("page_hash") or md["image_id"])
        boxes, cats = list(r["bboxes"]), list(r["category_id"])
        if len(boxes) != len(cats):
            raise ValueError(f"DocLayNet {key}: {len(boxes)} boxes vs {len(cats)} ids")
        if not boxes:
            continue
        path = _save_image(r.get("image"), image_dir, key, ".png")
        order, gt = _grouped((_doclaynet_class(c, key), _xywh_to_xyxy(b))
                             for b, c in zip(boxes, cats))
        w, h = md.get("coco_width"), md.get("coco_height")
        if not w or not h:
            from la.data.images import image_size
            w, h = image_size(path)
        out.append(_sample("DocLayNet", key, path, w, h, "layout", "other_metric", order, gt,
                           "official:docling-project/DocLayNet-v1.1"))
    return out


def load_doclaynet_parquet(paths: Sequence[str], image_dir: Optional[str] = None
                           ) -> list[DatasetSample]:
    """A few train shards; images go to `image_dir` (default `<shard dir>/../images`)."""
    paths = sorted(paths)
    if not paths:
        raise FileNotFoundError("no DocLayNet parquet paths given")
    image_dir = image_dir or os.path.join(os.path.dirname(os.path.dirname(paths[0])), "images")
    rows = _iter_parquet(paths, ["image", "bboxes", "category_id", "metadata"])
    return doclaynet_rows_to_samples(rows, image_dir)


# --- COCO -----------------------------------------------------------------------------------

def coco_json_to_samples(ann: dict, img_root: str, ids: Optional[Iterable[int]] = None,
                         require_files: bool = True) -> list[DatasetSample]:
    """Non-crowd boxes only (Rex keeps images with >= 1 non-crowd box); categories are the
    GT-present names in first-appearance order. `ids=None` keeps images whose file exists
    (only a small sample of train2017 is downloaded) when `require_files` is set."""
    names = {c["id"]: c["name"] for c in ann["categories"]}
    by_img: dict[int, list[dict]] = {}
    for a in ann["annotations"]:
        if not a.get("iscrowd", 0):
            by_img.setdefault(int(a["image_id"]), []).append(a)
    want = None if ids is None else {int(i) for i in ids}
    out: list[DatasetSample] = []
    for im in ann["images"]:
        iid = int(im["id"])
        if want is not None and iid not in want:
            continue
        anns = by_img.get(iid)
        if not anns:
            continue
        path = os.path.join(img_root, im["file_name"])
        if require_files and not os.path.exists(path):
            if want is not None:
                raise FileNotFoundError(path)
            continue
        order, gt = _grouped((names[a["category_id"]], _xywh_to_xyxy(a["bbox"])) for a in anns)
        out.append(_sample("COCO", os.path.splitext(im["file_name"])[0], path, im["width"],
                           im["height"], "detection", "coco_fasteval", order, gt,
                           "official:coco/train2017"))
    return out


def load_coco_official(ann_json: Optional[str] = None, img_root: Optional[str] = None,
                       ids: Optional[Iterable[int]] = None) -> list[DatasetSample]:
    root = default_official_root("COCO") if ann_json is None or img_root is None else ""
    ann_json = ann_json or os.path.join(root, "annotations", "instances_train2017.json")
    img_root = img_root or os.path.join(root, "train2017")
    with open(ann_json, "r", encoding="utf-8") as fh:
        ann = json.load(fh)
    return coco_json_to_samples(ann, img_root, ids)


def write_coco_url_list(ann_json: str, out_txt: str, n: int = 2000, seed: int = 0) -> int:
    """Pick `n` train2017 images with >= 1 non-crowd box (seeded) and write their
    `coco_url`s, one per line, for `xargs curl`. Returns the count written."""
    with open(ann_json, "r", encoding="utf-8") as fh:
        ann = json.load(fh)
    has_box = {int(a["image_id"]) for a in ann["annotations"] if not a.get("iscrowd", 0)}
    imgs = sorted((im for im in ann["images"] if int(im["id"]) in has_box),
                  key=lambda im: int(im["id"]))
    pick = random.Random(seed).sample(imgs, min(n, len(imgs)))
    with open(out_txt, "w", encoding="utf-8") as fh:
        for im in sorted(pick, key=lambda im: int(im["id"])):
            fh.write(im["coco_url"] + "\n")
    return len(pick)


# --- dispatch -------------------------------------------------------------------------------

def load_official(name: str, root: Optional[str] = None) -> list[DatasetSample]:
    """Official train pool for `name` at its default location under $DATA_DIR/<name>/official."""
    if name == "SROIE":
        return load_sroie_official(root)
    if name == "HierText":
        return load_hiertext_official(root)
    if name == "DocLayNet":
        r = root or default_official_root("DocLayNet")
        return load_doclaynet_parquet(glob.glob(os.path.join(r, "data", "train-*.parquet")),
                                      os.path.join(r, "images"))
    if name == "COCO":
        if root is None:
            return load_coco_official()
        return load_coco_official(os.path.join(root, "annotations", "instances_train2017.json"),
                                  os.path.join(root, "train2017"))
    raise ValueError(f"no official train source for {name!r}")


def pixel_dup_keys(name: str, path: Optional[str] = None) -> set[str]:
    """Official keys whose image equals a Rex eval image under another name (re-encoded, so
    neither the stem nor the byte hash catches them); committed in configs/splits."""
    if path is None:
        from la.data.registry import configs_dir
        path = str(configs_dir() / "splits" / "eval_pixel_dups.json")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return set(json.load(fh).get(name, []))


def eval_overlap_keys(name: str, rex_ids: Iterable[str]) -> set[str]:
    """Keys that identify Rex eval images in the official namespace, to drop leaks:
    file stem for SROIE/HierText/COCO, page sha256 for DocLayNet (Rex names pages by it),
    plus the known pixel duplicates (`pixel_dup_keys`)."""
    return {os.path.splitext(os.path.basename(i))[0] for i in rex_ids} | pixel_dup_keys(name)
