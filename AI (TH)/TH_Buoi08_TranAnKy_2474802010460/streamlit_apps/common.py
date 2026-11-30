"""Sparse content recommendation utilities shared by the three assignments."""
from __future__ import annotations

import html
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
if not (ROOT / "Data").is_dir() and (ROOT.parent / "Data").is_dir():
    ROOT = ROOT.parent
DATA = ROOT / "Data"
SEED = 42


def clean_text(value):
    """Keep Unicode words; remove HTML tags, URLs and redundant punctuation."""
    if pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]*>|https?://\S+", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def split_values(value):
    if pd.isna(value) or not str(value).strip():
        return []
    return sorted(set(clean_text(x) for x in str(value).split(",") if clean_text(x)))


def token(value):
    """Preserve a multi-word entity as one vectorizer token."""
    return clean_text(value).replace(" ", "_")


def entity_soup(values, prefix=""):
    return " ".join(prefix + token(v) for v in values if token(v))


class TextModel:
    def __init__(self, texts, kind="tfidf", ngram=(1, 1), stop_words="english", **kwargs):
        cls = TfidfVectorizer if kind == "tfidf" else CountVectorizer
        self.vectorizer = cls(stop_words=stop_words, ngram_range=ngram,
                              dtype=np.float32, **kwargs)
        start = perf_counter()
        self.matrix = self.vectorizer.fit_transform(texts).tocsr()
        self.fit_seconds = perf_counter() - start

    def scores(self, row=None, query=None, vector=None):
        if vector is None:
            vector = self.matrix[row] if row is not None else self.vectorizer.transform([clean_text(query)])
        return cosine_similarity(vector, self.matrix).ravel()

    @property
    def memory_mb(self):
        m = self.matrix
        return (m.data.nbytes + m.indices.nbytes + m.indptr.nbytes) / 1024**2


def rank(df, scores, top_n=10, exclude=(), mask=None, min_score=1e-9):
    """Return positive matches only with deterministic catalog-order tie breaks."""
    if int(top_n) < 1:
        raise ValueError("top_n must be positive")
    scores = np.asarray(scores, dtype=float).ravel()
    valid = np.isfinite(scores) & (scores > min_score)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if len(exclude):
        valid[np.asarray(list(exclude), dtype=int)] = False
    candidates = np.flatnonzero(valid)
    order = candidates[np.argsort(-scores[candidates], kind="stable")[:int(top_n)]]
    out = df.iloc[order].copy()
    out["score"] = scores[order]
    return out.reset_index(drop=True)


def resolve(df, value, name_col, id_col, year=None):
    ids = df.index[df[id_col].astype(str).eq(str(value))].tolist()
    if ids:
        return ids[0]
    hits = df.index[df[name_col].map(clean_text).eq(clean_text(value))].tolist()
    if year is not None and "release_year" in df:
        hits = [i for i in hits if df.at[i, "release_year"] == year]
    if not hits:
        raise ValueError(f"No item found for {value!r}")
    if len(hits) > 1:
        raise ValueError(f"Ambiguous title {value!r}; use the unique {id_col} instead")
    return hits[0]


def overlap(a, b):
    a, b = set(a), set(b)
    return {"overlap_at_10": len(a & b) / max(1, min(10, len(a), len(b))),
            "jaccard_at_10": len(a & b) / max(1, len(a | b))}


def mean_query_ms(model, rows, repeats=5):
    rows = list(rows)
    model.scores(row=rows[0])
    start = perf_counter()
    for _ in range(repeats):
        for row in rows:
            model.scores(row=row)
    return (perf_counter() - start) * 1000 / (repeats * len(rows))


def model_comparison(df, texts, id_col, rows, ngram=(1, 1)):
    models = {kind: TextModel(texts, kind, ngram=ngram) for kind in ["count", "tfidf"]}
    timing = pd.DataFrame([{"model": name, "fit_seconds": m.fit_seconds,
                            "mean_query_ms": mean_query_ms(m, rows),
                            "features": m.matrix.shape[1], "sparse_memory_MB": m.memory_mb}
                           for name, m in models.items()])
    records = []
    for i in rows:
        results = {k: rank(df, m.scores(row=i), exclude=[i]) for k, m in models.items()}
        records.append({"query_id": df.at[i, id_col],
                        **overlap(results["count"][id_col], results["tfidf"][id_col])})
    return models, timing, pd.DataFrame(records)


def word_counts(texts):
    analyzer = CountVectorizer(stop_words="english").build_analyzer()
    return Counter(word for text in texts for word in analyzer(str(text)))


def jaccard_scores(matrix, row):
    """Jaccard on a binary sparse matrix, without densifying the catalog."""
    binary = matrix.astype(np.float32).tocsr()
    intersections = (binary @ binary[row].T).toarray().ravel()
    sizes = np.asarray(binary.sum(axis=1)).ravel()
    unions = sizes + sizes[row] - intersections
    return np.divide(intersections, unions, out=np.zeros_like(intersections), where=unions > 0)


def diversity(df, list_col):
    """Mean pairwise genre Jaccard distance; higher means more diverse."""
    sets = [set(v) for v in df[list_col]]
    values = [1 - len(a & b) / max(1, len(a | b))
              for i, a in enumerate(sets) for b in sets[i+1:]]
    return float(np.mean(values)) if values else 0.0
