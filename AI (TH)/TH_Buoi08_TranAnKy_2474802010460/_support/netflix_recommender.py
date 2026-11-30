"""Netflix content models, conditional ranking and duration-aware retrieval."""
from __future__ import annotations

import html
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import MultiLabelBinarizer

from common import DATA, TextModel, clean_text, entity_soup, jaccard_scores, rank, resolve, split_values, token


def preprocess_netflix():
    original = pd.read_csv(DATA / "netflix_titles.csv", dtype={"show_id": str})
    df = original.drop_duplicates("show_id", keep="last").copy()
    missing = original.isna().sum()
    for c in ["title", "director", "cast", "country", "rating", "listed_in", "description"]:
        df[c] = df[c].fillna("").map(lambda x: html.unescape(str(x)).strip())
    df["rating"] = df.rating.replace("", "Unknown")
    df["date_added"] = pd.to_datetime(df.date_added.str.strip(), errors="coerce", format="mixed")
    for col in ["title", "listed_in", "description"]:
        df[col + "_clean"] = df[col].map(clean_text)
    for col in ["director", "cast", "country", "listed_in"]:
        df[col + "_list"] = df[col].map(split_values)
    df["decade"] = (df.release_year // 10 * 10).astype(int)
    values = pd.to_numeric(df.duration.str.extract(r"(\d+)", expand=False), errors="coerce")
    df["minutes"] = values.where(df.type.eq("Movie"))
    df["seasons"] = values.where(df.type.eq("TV Show"))
    df["duration_band"] = np.where(df.type.eq("Movie"),
                                    np.where(df.minutes <= 90, "short_movie", np.where(df.minutes <= 120, "medium_movie", "long_movie")),
                                    np.where(df.seasons <= 1, "one_season", np.where(df.seasons <= 3, "few_seasons", "many_seasons")))
    df["metadata_soup"] = df.apply(lambda r: " ".join([
        entity_soup(r.director_list, "director_"), entity_soup(r.cast_list, "cast_"),
        entity_soup(r.country_list, "country_"), entity_soup(r.listed_in_list, "genre_"),
        "type_" + token(r.type)]), axis=1)
    report = pd.DataFrame({"missing_before": missing, "missing_after": df[original.columns].isna().sum()})
    summary = {"source_rows": len(original), "clean_rows": len(df), "removed_rows": len(original)-len(df),
               "duplicate_show_ids": int(original.duplicated("show_id").sum()),
               "duplicate_titles": int(original.title.map(clean_text).duplicated().sum()),
               "invalid_dates_after_parse": int(df.date_added.isna().sum())}
    return df.reset_index(drop=True), report, summary


class NetflixRecommender:
    def __init__(self):
        self.df, self.missing, self.cleaning = preprocess_netflix()
        self.description_model = TextModel(self.df.description_clean)
        self.bigram_model = TextModel(self.df.description_clean, ngram=(1, 2))
        self.metadata_model = TextModel(self.df.metadata_soup, "count", stop_words=None)
        self.genre_model = TextModel(self.df.listed_in_list.map(entity_soup), stop_words=None)
        self.mlb_genre = MultiLabelBinarizer(sparse_output=True)
        self.genre_matrix = self.mlb_genre.fit_transform(self.df.listed_in_list).astype(np.float32)
        self.mlb_cast = MultiLabelBinarizer(sparse_output=True)
        self.cast_matrix = self.mlb_cast.fit_transform(self.df.cast_list).astype(np.float32)
        # Retain original billing order for the first-three-actors experiment.
        self.cast3_matrix = self.mlb_cast.transform(self.df["cast"].map(
            lambda x: [clean_text(v) for v in x.split(",")[:3] if clean_text(v)])).astype(np.float32)
        self.director_model = TextModel(self.df.director_list.map(lambda x: entity_soup(x, "director_")),
                                        "count", stop_words=None)
        self.country_model = TextModel(self.df.country_list.map(entity_soup), "count", stop_words=None)

    def row(self, title, year=None):
        return resolve(self.df, title, "title", "show_id", year)

    def recommend_by_description(self, title, top_n=10, ngram=(1, 1)):
        i = self.row(title)
        model = self.description_model if ngram == (1, 1) else self.bigram_model
        return rank(self.df, model.scores(row=i), top_n, exclude=[i])

    def recommend_by_query(self, query, top_n=10):
        return rank(self.df, self.description_model.scores(query=query), top_n)

    def recommend_by_genre(self, title, top_n=10, metric="jaccard"):
        i = self.row(title)
        scores = jaccard_scores(self.genre_matrix, i) if metric == "jaccard" else self.genre_model.scores(row=i)
        return rank(self.df, scores, top_n, exclude=[i])

    def cast_scores(self, i, first_three=False):
        from sklearn.metrics.pairwise import cosine_similarity
        matrix = self.cast3_matrix if first_three else self.cast_matrix
        return cosine_similarity(matrix[i], matrix).ravel()

    def recommend_by_cast(self, title, top_n=10, first_three=False):
        i = self.row(title)
        return rank(self.df, self.cast_scores(i, first_three), top_n, exclude=[i])

    def recommend_by_people(self, title, top_n=10, director_weight=.7):
        if not 0 <= director_weight <= 1:
            raise ValueError("director_weight must be in [0, 1]")
        i = self.row(title)
        scores = director_weight * self.director_model.scores(row=i) + (1-director_weight) * self.cast_scores(i)
        return rank(self.df, scores, top_n, exclude=[i])

    def recommend_by_country_year(self, title, top_n=10, year_weight=.3):
        i = self.row(title)
        countries = self.country_model.scores(row=i)
        # Decades are metadata; continuous year distance prevents boundary artifacts.
        time_scores = np.exp(-np.abs(self.df.release_year.to_numpy()-self.df.at[i, "release_year"])/10)
        scores = (1-year_weight)*countries + year_weight*time_scores
        return rank(self.df, scores, top_n, exclude=[i], mask=countries > 0)

    def recommend_by_metadata(self, title, top_n=10):
        i = self.row(title)
        return rank(self.df, self.metadata_model.scores(row=i), top_n, exclude=[i])

    def filter_conditions(self, preferences):
        conditions = {}
        for key, col in [("genres", "listed_in_list"), ("countries", "country_list")]:
            selected = preferences.get(key, [])
            if selected:
                values = {clean_text(v) for v in selected}
                conditions[key] = self.df[col].map(lambda x: bool(set(x) & values)).to_numpy()
        if preferences.get("year_range") is not None:
            start, end = preferences["year_range"]
            conditions["years"] = self.df.release_year.between(start, end).to_numpy()
        for key in ["type", "rating"]:
            if preferences.get(key):
                conditions[key] = self.df[key].eq(preferences[key]).to_numpy()
        return conditions

    def recommend_with_filters(self, preferences, top_n=10, soft=False):
        conditions = self.filter_conditions(preferences)
        query = preferences.get("query", " ".join(preferences.get("genres", [])))
        content = self.description_model.scores(query=query) if query.strip() else np.ones(len(self.df))
        masks = list(conditions.values())
        matched = np.mean(masks, axis=0) if masks else np.ones(len(self.df))
        hard_mask = np.logical_and.reduce(masks) if masks else np.ones(len(self.df), dtype=bool)
        scores = .7*content + .3*matched if soft and masks else content
        out = rank(self.df, scores, top_n, mask=None if soft else hard_mask)
        if len(out):
            rows = out.show_id.map(pd.Series(self.df.index, index=self.df.show_id)).to_numpy()
            out["content_score"] = content[rows]
            out["matched_fraction"] = matched[rows]
            out["explanation"] = ["; ".join(f"{k}: {'đạt' if v[i] else 'nới lỏng'}" for k, v in conditions.items())
                                  + f"; tương đồng mô tả={content[i]:.3f}" for i in rows]
        return out

    def recommend_by_duration(self, title, min_duration=None, max_duration=None, top_n=10):
        i = self.row(title)
        content_type = self.df.at[i, "type"]
        col = "minutes" if content_type == "Movie" else "seasons"
        values = self.df[col]
        mask = self.df.type.eq(content_type) & values.notna()
        if min_duration is not None:
            mask &= values.ge(min_duration)
        if max_duration is not None:
            mask &= values.le(max_duration)
        scale = 30 if content_type == "Movie" else 1
        duration_scores = np.exp(-np.abs(values.to_numpy()-self.df.at[i, col])/scale)
        scores = .8*self.description_model.scores(row=i) + .2*duration_scores
        return rank(self.df, scores, top_n, exclude=[i], mask=mask)

    def recommend_from_favorites(self, favorite_titles, top_n=10, method="mean"):
        rows = list(dict.fromkeys(self.row(title) for title in favorite_titles))
        if not rows:
            raise ValueError("Select at least one favorite")
        if method == "mean":
            vector = sparse.csr_matrix(self.description_model.matrix[rows].mean(axis=0))
            scores = self.description_model.scores(vector=vector)
        elif method == "max":
            scores = np.max([self.description_model.scores(row=i) for i in rows], axis=0)
        else:
            raise ValueError("method must be mean or max")
        return rank(self.df, scores, top_n, exclude=rows)

    def explain(self, source, results):
        i = self.row(source)
        out = results.copy()
        def describe(row):
            reasons = []
            for label, col in [("thể loại", "listed_in_list"), ("diễn viên", "cast_list"), ("đạo diễn", "director_list")]:
                shared = sorted(set(self.df.at[i, col]) & set(row[col]))
                if shared:
                    reasons.append(f"Chung {label}: {', '.join(shared[:3])}")
            if not reasons:
                reasons.append("Xếp hạng theo độ tương đồng nội dung mô tả")
            return "; ".join(reasons)
        out["explanation"] = out.apply(describe, axis=1)
        return out
