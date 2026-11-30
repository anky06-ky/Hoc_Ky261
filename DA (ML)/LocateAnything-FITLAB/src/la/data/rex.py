"""Rex-Omni-EvalData JSONL reader and row -> DatasetSample mapping (data.md §1.2)."""
from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING, Any, Optional

from la.schemas import DatasetSample, GTInstance

if TYPE_CHECKING:
    from la.data.registry import DatasetInfo


def read_rex_jsonl(path: str) -> list[dict]:
    """One JSON object per non-empty line, file order. UTF-8 (Dense200 has non-ASCII paths)."""
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: bad JSON ({e})") from e
    return rows


def n_gt_boxes(row: dict) -> int:
    """Raw GT instance count of a Rex row (before any metric-side key normalisation)."""
    return sum(len(v) for v in row["gt"].values())


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _masks_for(row: dict, label: str, n: int) -> list[Optional[dict]]:
    """Per-instance RLE list for `label` from a point_eval row's sibling `gt_mask`, if usable."""
    gm = row.get("gt_mask")
    if not isinstance(gm, dict):
        return [None] * n
    m = gm.get(label)
    if isinstance(m, list) and len(m) == n and all(isinstance(x, dict) for x in m):
        return list(m)
    if isinstance(m, dict) and n == 1:
        return [m]
    return [None] * n


def rex_row_to_sample(row: dict, info: "DatasetInfo", size: tuple[int, int],
                      split: str = "full", meta: Optional[dict[str, Any]] = None
                      ) -> DatasetSample:
    """Map one Rex row to a DatasetSample.

    GT instances are the `gt` dict flattened in dict (= JSON) order, boxes in list order.
    4-value entries become boxes, 2-value entries points. For point datasets the GT stays
    boxes (LA scores points against boxes, data.md §2.6); `gt_mask` is attached per instance
    as `mask_rle` only when present and aligned. The `predict` field is ignored.
    """
    use_masks = info.metric == "point_metric"
    gt: list[GTInstance] = []
    for label, entries in row["gt"].items():
        masks = _masks_for(row, label, len(entries)) if use_masks else [None] * len(entries)
        for b, rle in zip(entries, masks):
            if len(b) == 4:
                gt.append(GTInstance(label=label, kind="box",
                                     xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                                     mask_rle=rle))
            elif len(b) == 2:
                gt.append(GTInstance(label=label, kind="point", xy=(float(b[0]), float(b[1])),
                                     mask_rle=rle))
            else:
                raise ValueError(f"{info.name} {row.get('image_path')}: GT entry of length "
                                 f"{len(b)} for {label!r}")
    rel = row["image_path"]
    m: dict[str, Any] = {"n_gt": len(gt), "source": "rex"}
    if meta:
        m.update(meta)
    w, h = size
    return DatasetSample(dataset=info.name, sample_id=rel,
                         image_path=os.path.join(info.root, rel), width=int(w), height=int(h),
                         task=info.task, metric=info.metric,
                         categories=tuple(row["categories"]), gt=tuple(gt), split=split, meta=m)
