"""Detection, OCR-spotting and pointing metrics (SPEC §5). numpy only; no torch.

Two families:
- compat: literal ports of the LocateAnything / Rex-Omni eval code (`other_metric.py`,
  FastEvaluate `cocoeval.cpp` + `coco_lvis_metric.py`), quirks included. Use only to compare
  with the paper's Table 12.
- clean: same greedy geometry, without key collapsing, with explicit label modes.
"""
from __future__ import annotations

IOU_THRS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))

__all__ = ["IOU_THRS"]
