"""Solutions to the twelve Anime exercises, using all supplied rating rows."""
from __future__ import annotations

import html
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from common import DATA, SEED, TextModel, clean_text, diversity, entity_soup, rank, resolve, split_values, token


def load_anime():
    original = pd.read_csv(DATA / "anime.csv")
    df = original.copy()
    duplicate_ids = int(df.duplicated("anime_id").sum())
    df = df.drop_duplicates("anime_id", keep="last").copy()
    df["name"] = df["name"].map(lambda x: html.unescape(str(x)).strip())
    df["episodes"] = pd.to_numeric(df["episodes"], errors="coerce")
    df.loc[df["episodes"] <= 0, "episodes"] = np.nan
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df.loc[~df["rating"].between(0, 10), "rating"] = np.nan
    df["genre"] = df["genre"].fillna("")
    df["type"] = df["type"].fillna("Unknown")
    df["genres"] = df["genre"].map(split_values)
    df["genre_text"] = df["genres"].map(entity_soup)
    df["episode_band"] = np.select([df.episodes.isna(), df.episodes <= 12, df.episodes <= 50],
                                     ["unknown_length", "short", "medium_length"], default="long")
    df["rating_band"] = np.select([df.rating.isna(), df.rating < 6, df.rating < 8],
                                    ["unknown_rating", "low_rating", "medium_rating"], default="high_rating")
    q1, q3 = df.members.quantile([.25, .75])
    df["member_band"] = np.select([df.members <= q1, df.members <= q3],
                                    ["niche", "moderately_popular"], default="popular")
    df["metadata_soup"] = df.apply(lambda r: " ".join([r.genre_text, "type_" + token(r.type),
                                                r.episode_band, r.rating_band, r.member_band]), axis=1)
    report = {"source_anime": len(original), "clean_anime": len(df), "removed_anime": len(original)-len(df),
              "duplicate_anime_ids": duplicate_ids, "unknown_episodes": int(df.episodes.isna().sum()),
              "missing_genre": int(df.genre.eq("").sum()), "missing_rating": int(df.rating.isna().sum()),
              "members_q25": float(q1), "members_q75": float(q3)}
    return df.reset_index(drop=True), report


def load_ratings(anime_ids):
    df = pd.read_csv(DATA / "rating.csv", dtype={"user_id": "int32", "anime_id": "int32", "rating": "int8"})
    source_rows = len(df)
    source_users = df.user_id.nunique()
    unrated_rows = int(df.rating.eq(-1).sum())
    bad_rows = int((~(df.rating.eq(-1) | df.rating.between(1, 10)) | df.user_id.le(0)).sum())
    orphan_rows = int((~df.anime_id.isin(anime_ids)).sum())
    df = df[(df.rating.eq(-1) | df.rating.between(1, 10)) & df.user_id.gt(0)
            & df.anime_id.isin(anime_ids)].copy()
    duplicate_pairs = int(df.duplicated(["user_id", "anime_id"]).sum())
    # There is no timestamp: "last" means file order, never a claim about chronology.
    df = df.drop_duplicates(["user_id", "anime_id"], keep="last")
    seen = df[["user_id", "anime_id"]].copy()
    valid = df[df.rating.between(1, 10)].copy().reset_index(drop=True)
    report = {"source_rating_rows": source_rows, "source_users": int(source_users),
              "unrated_minus_one": unrated_rows, "invalid_rating_or_user_rows": bad_rows,
              "orphan_rows": orphan_rows, "duplicate_user_anime_pairs": duplicate_pairs,
              "valid_rating_rows": len(valid), "valid_users": int(valid.user_id.nunique()),
              "removed_from_explicit_ratings": source_rows-len(valid)}
    return valid, seen, report


class AnimeRecommender:
    def __init__(self, include_ratings=True):
        self.df, self.cleaning = load_anime()
        self.genre_model = TextModel(self.df.genre_text, stop_words=None)
        self.count_model = TextModel(self.df.genre_text, "count", stop_words=None)
        self.metadata_model = TextModel(self.df.metadata_soup, "count", stop_words=None)
        if include_ratings:
            self.ratings, self.seen, report = load_ratings(self.df.anime_id)
            self.cleaning.update(report)
        self.id_to_row = pd.Series(self.df.index, index=self.df.anime_id)

    def row(self, value):
        return resolve(self.df, value, "name", "anime_id")

    def recommend_by_genre(self, anime_name, top_n=10, kind="tfidf"):
        i = self.row(anime_name)
        model = self.genre_model if kind == "tfidf" else self.count_model
        return rank(self.df, model.scores(row=i), top_n, exclude=[i])

    def recommend_by_genres(self, favorite_genres, top_n=10, excluded_genres=(),
                            min_episodes=None, max_episodes=None, anime_type=None):
        available = {g for groups in self.df.genres for g in groups}
        favorite_genres = [clean_text(g) for g in favorite_genres]
        unknown = set(favorite_genres) - available
        if unknown:
            raise ValueError(f"Unknown genres: {sorted(unknown)}")
        unwanted = {clean_text(g) for g in excluded_genres}
        mask = ~self.df.genres.map(lambda g: bool(set(g) & unwanted))
        if min_episodes is not None:
            mask &= self.df.episodes.ge(min_episodes)
        if max_episodes is not None:
            mask &= self.df.episodes.le(max_episodes)
        if anime_type:
            mask &= self.df.type.str.casefold().eq(str(anime_type).casefold())
        scores = self.genre_model.scores(query=entity_soup(favorite_genres))
        return rank(self.df, scores, top_n, mask=mask)

    def recommend_by_metadata(self, anime, top_n=10):
        i = self.row(anime)
        return rank(self.df, self.metadata_model.scores(row=i), top_n, exclude=[i])

    def user_history(self, user_id):
        history = self.ratings[self.ratings.user_id.eq(user_id)].copy()
        if history.empty:
            raise ValueError(f"User {user_id} has no valid explicit ratings")
        return history

    def profile(self, user_id, method="weighted", positive_only=True):
        history = self.user_history(user_id)
        if positive_only:
            history = history[history.rating.ge(8)]
        if history.empty:
            raise ValueError("No ratings at least 8; use genre-based cold start")
        rows = self.id_to_row.loc[history.anime_id].to_numpy()
        ratings = history.rating.to_numpy(dtype=float)
        if method == "unweighted":
            weights = np.ones(len(rows))
        elif method == "centered":
            # Center on the user's complete explicit history, keeping dislikes negative.
            weights = ratings - self.user_history(user_id).rating.mean()
        elif method == "weighted":
            weights = ratings / 10.0
        else:
            raise ValueError("method must be weighted, unweighted or centered")
        denominator = np.abs(weights).sum()
        if denominator <= 0:
            raise ValueError("The centered profile is zero; use an unweighted profile")
        vector = sparse.csr_matrix(weights.reshape(1, -1)) @ self.genre_model.matrix[rows]
        return vector / denominator, history

    def profile_genres(self, vector, top_n=12):
        weights = np.asarray(vector.toarray()).ravel()
        names = self.genre_model.vectorizer.get_feature_names_out()
        order = np.argsort(-weights, kind="stable")[:top_n]
        return pd.DataFrame({"genre": names[order], "weight": weights[order]})

    def seen_rows(self, user_id):
        ids = self.seen.loc[self.seen.user_id.eq(user_id), "anime_id"]
        return self.id_to_row.loc[ids].to_numpy()

    def recommend_for_user(self, user_id, top_n=10, method="weighted", positive_only=True):
        vector, _ = self.profile(user_id, method, positive_only)
        return rank(self.df, self.genre_model.scores(vector=vector), top_n, exclude=self.seen_rows(user_id))

    def recommend_multi_interest(self, user_id, clusters=2, per_cluster=5):
        history = self.user_history(user_id)
        history = history[history.rating.ge(8)]
        if len(history) < clusters:
            raise ValueError("Not enough positive ratings for the requested clusters")
        rows = self.id_to_row.loc[history.anime_id].to_numpy()
        matrix = self.genre_model.matrix[rows]
        model = KMeans(n_clusters=clusters, random_state=SEED, n_init=10).fit(matrix)
        groups, profiles, used = [], [], list(self.seen_rows(user_id))
        for cluster in range(clusters):
            count = int(np.sum(model.labels_ == cluster))
            if count == 0:
                continue
            vector = sparse.csr_matrix(model.cluster_centers_[cluster].reshape(1, -1))
            result = rank(self.df, self.genre_model.scores(vector=vector), per_cluster, exclude=used)
            used.extend(self.id_to_row.loc[result.anime_id].tolist())
            result["cluster"] = cluster
            groups.append(result)
            profiles.append({"cluster": cluster, "liked_anime": count,
                             "top_genres": ", ".join(self.profile_genres(vector, 5).genre)})
        result = pd.concat(groups, ignore_index=True)
        return result, pd.DataFrame(profiles), diversity(result, "genres")

    def cold_start(self, favorite_genres, anime_type=None, min_episodes=None,
                   max_episodes=None, new_ratings=None, top_n=10):
        """Blend initial genre preferences with 3-5 explicit feedback items."""
        favorite_genres = [clean_text(g) for g in favorite_genres]
        vector = self.genre_model.vectorizer.transform([entity_soup(favorite_genres)])
        exclude = []
        if new_ratings is not None:
            if not 3 <= len(new_ratings) <= 5:
                raise ValueError("Supply 3 to 5 feedback ratings")
            exclude = [self.row(item) for item, _ in new_ratings]
            values = np.array([float(value) for _, value in new_ratings])
            if not np.all((values >= 1) & (values <= 10)):
                raise ValueError("Feedback ratings must be between 1 and 10")
            weights = (values - 5.5) / 4.5
            feedback = sparse.csr_matrix(weights.reshape(1, -1)) @ self.genre_model.matrix[exclude]
            vector = .5 * vector + .5 * feedback / max(np.abs(weights).sum(), 1e-9)
        mask = np.ones(len(self.df), dtype=bool)
        if anime_type:
            mask &= self.df.type.str.casefold().eq(str(anime_type).casefold())
        if min_episodes is not None:
            mask &= self.df.episodes.ge(min_episodes)
        if max_episodes is not None:
            mask &= self.df.episodes.le(max_episodes)
        return rank(self.df, self.genre_model.scores(vector=vector), top_n, exclude=exclude, mask=mask)
