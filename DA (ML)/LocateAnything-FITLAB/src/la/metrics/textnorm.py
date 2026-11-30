"""Label normalization used by the LA/Rex eval code."""
from __future__ import annotations


def normalize_category_name(s: str) -> str:
    """Lowercase and keep alphabetic characters only.

    Port of `normalize_category_name` for task `common_object_detection` (LA-eval
    `other_metric.py:370-378`). `str.isalpha` is Unicode-aware, exactly as upstream, so
    "Café 12.50" -> "café" and purely numeric strings -> "".
    """
    return "".join(c.lower() for c in s if c.isalpha())


def normalize_text_exact(s: str) -> str:
    """Key of clean.text_exact (OCR spotting): lowercase, letters AND digits kept.

    Only case, whitespace and punctuation are ignored. Unlike `normalize_category_name`,
    digits count, so "12.50" and "99.99" differ (risk review 2026-10-17: the letters-only key
    made every numeric SROIE line match any other numeric line).
    """
    return "".join(c.lower() for c in s if c.isalnum())


def lower_key(s: str) -> str:
    """Key transform of the pointing branch and the first pass of every branch (`k.lower()`)."""
    return s.lower()
