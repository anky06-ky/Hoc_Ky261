"""Task prompts (SPEC §4.4). No torch.

`eval_code` reproduces the strings of the LocateAnything eval scripts (Table 12 setting,
data.md §2.7); `readme` uses the model card templates (io.md §3.1).
"""
from __future__ import annotations

from typing import Sequence

from la.schemas import Task

PROMPT_STYLES = ("eval_code", "readme")

OCR_PREFIX = "Detect all the text in box format."
DETECT_PREFIX = "Locate all the instances that matches the following description: "
POINT_PREFIX = "Point to: "
# Referring-expression grounding, one box: README `ground_single` (io.md §3.1). Used for both
# styles; the paper's eval code for RefCOCOg is not in our reference copy.
GROUND_SINGLE_PREFIX = "Locate a single instance that matches the following description: "
CAT_JOIN = "</c>"


def build_prompt(task: Task, categories: Sequence[str], style: str = "eval_code") -> str:
    if style not in PROMPT_STYLES:
        raise ValueError(f"unknown prompt style {style!r}; expected one of {PROMPT_STYLES}")
    cats = [str(c) for c in categories]
    if task == "ocr":
        if style == "readme":
            return OCR_PREFIX
        if not cats:
            raise ValueError("eval_code OCR prompt needs at least one category (e.g. 'text line')")
        return OCR_PREFIX + ", ".join(cats) + "."
    if task in ("detection", "layout"):
        if not cats:
            raise ValueError(f"{task} prompt needs at least one category")
        return DETECT_PREFIX + CAT_JOIN.join(cats) + "."
    if task == "grounding":
        if len(cats) != 1:
            raise ValueError(f"grounding takes exactly one expression per call, got {len(cats)}")
        return GROUND_SINGLE_PREFIX + cats[0] + "."
    if task == "pointing":
        if len(cats) != 1:
            raise ValueError(f"pointing takes exactly one category per call, got {len(cats)}")
        return POINT_PREFIX + cats[0] + "."
    raise ValueError(f"unknown task {task!r}")
