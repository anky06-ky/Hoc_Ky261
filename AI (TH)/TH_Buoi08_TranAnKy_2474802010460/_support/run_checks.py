"""Behavior checks on real catalogs and Streamlit branches; no network needed."""
from __future__ import annotations

import gc
import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from common import ROOT, TextModel, jaccard_scores, overlap, rank
from anime_recommender import AnimeRecommender
from netflix_recommender import NetflixRecommender
from myntra_recommender import MyntraRecommender, colors_from_text, compatible_genders

checks = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    checks.append(name)
    print("PASS", name, flush=True)


def rejects(name, function):
    try:
        function()
    except ValueError:
        check(name, True)
    else:
        check(name, False)


def check_catalogs():
    toy = pd.DataFrame({"id": [1, 2, 3]})
    check("ranking excludes source, zero and NaN scores", rank(toy, [1, 0, np.nan], exclude=[0]).empty)
    check("ranking ties are deterministic", rank(toy, [1, 1, 1], 2).id.tolist() == [1, 2])
    binary = TextModel(["a b", "a", "c"], "count", stop_words=None, token_pattern=r"(?u)\b\w+\b", binary=True)
    check("Jaccard matches hand calculation", np.allclose(jaccard_scores(binary.matrix, 0), [1, .5, 0]))

    a = AnimeRecommender(include_ratings=False)
    source = a.df.iloc[a.row("Naruto")].anime_id
    out = a.recommend_by_genre("Naruto")
    check("anime excludes the query item", source not in set(out.anime_id))
    check("anime uses all catalog rows", len(a.df) == 12294)
    out = a.recommend_by_genres(["Action", "Adventure", "Fantasy"], excluded_genres=["Horror"], max_episodes=12, anime_type="TV")
    check("anime filters type, episodes and unwanted genre", (out.type.eq("TV") & out.episodes.le(12)).all() and not any("horror" in g for g in out.genres))
    check("cold start feedback excludes rated titles", not set([20, 1735, 1535]) & set(a.cold_start(["Action", "Adventure", "Fantasy"], new_ratings=[(20, 9), (1735, 8), (1535, 4)]).anime_id))
    rejects("unknown genre gives useful error", lambda: a.recommend_by_genres(["not a real genre"]))
    rejects("invalid cold start rating rejected", lambda: a.cold_start(["action"], new_ratings=[(20, 11), (1735, 8), (1535, 4)]))
    del a
    gc.collect()

    n = NetflixRecommender()
    source = n.df.iloc[0].show_id
    check("Netflix excludes source item", source not in set(n.recommend_by_description(source).show_id))
    check("unseen vocabulary produces no fake matches", n.recommend_by_query("zzzxxyyqqq").empty)
    dupe = n.df[n.df.title.map(str).duplicated(False)].iloc[0].title
    rejects("ambiguous Netflix titles require ID", lambda: n.row(dupe))
    prefs = {"genres": ["comedies"], "type": "Movie", "year_range": (2000, 2020), "rating": "TV-PG", "query": "family adventure"}
    out = n.recommend_with_filters(prefs)
    check("hard Netflix filters are respected", not out.empty and out.type.eq("Movie").all() and out.release_year.between(2000, 2020).all() and out.rating.eq("TV-PG").all() and all("comedies" in v for v in out.listed_in_list))
    impossible = {"countries": ["not a country"], "query": "family adventure"}
    check("impossible hard filters return no results", n.recommend_with_filters(impossible).empty)
    relaxed = n.recommend_with_filters(impossible, soft=True)
    check("soft Netflix results disclose relaxation", not relaxed.empty and relaxed.explanation.str.contains("nới lỏng").all())
    tv = n.df[n.df.type.eq("TV Show")].iloc[0].show_id
    out = n.recommend_by_duration(tv, max_duration=3)
    check("TV seasons are never mixed with movie minutes", out.type.eq("TV Show").all() and out.seasons.le(3).all() and out.minutes.isna().all())
    favorites = n.df.show_id.iloc[:3].tolist()
    check("favorite movies excluded", not set(favorites) & set(n.recommend_from_favorites(favorites).show_id))
    del n
    gc.collect()

    m = MyntraRecommender()
    check("color synonyms normalize", colors_from_text("Navy Blue & Grey") == ["blue", "gray"])
    check("children and adult audiences stay separate", "unisex" not in compatible_genders("boys") and "unisex kids" in compatible_genders("boys"))
    source = int(m.df.iloc[0].ProductID)
    check("Myntra excludes source", source not in set(m.recommend_by_description(source).ProductID))
    out = m.recommend_by_price(source, .2)
    original_price = m.df.iloc[0]["Price (INR)"]
    check("price tolerance is enforced", not out.empty and (np.abs(out["Price (INR)"]-original_price)/original_price <= .2+1e-12).all())
    out = m.recommend_cheaper(source)
    check("cheaper replacements save at least ten percent", not out.empty and out.savings_pct.ge(10-1e-9).all())
    prefs = {"gender": "Men", "budget": (0, 3000), "product_type": "shirt", "brand": "no such brand", "query": "cotton shirt"}
    check("impossible brand hard-filter returns empty", m.recommend_by_preferences(prefs).empty)
    out = m.recommend_by_preferences(prefs, soft=True)
    check("soft Myntra preserves mandatory budget, audience and type", not out.empty and out["Price (INR)"].le(3000).all() and out.gender_clean.isin(["men", "unisex"]).all() and out.product_type.eq("shirt").all())
    check("soft Myntra explicitly discloses brand relaxation", out.explanation.str.contains("brand: nới lỏng").all())
    favorites = m.df.ProductID.iloc[:3].tolist()
    check("favorite products excluded", not set(favorites) & set(m.recommend_from_favorites(favorites).ProductID))
    rejects("zero favorite weights rejected", lambda: m.recommend_from_favorites(favorites, [0, 0, 0]))
    rejects("negative price tolerance rejected", lambda: m.recommend_by_price(source, -.1))
    del m
    gc.collect()


def check_apps():
    from streamlit.testing.v1 import AppTest
    for filename, modes in [
        ("netflix_app.py", ["Theo mô tả phim", "Theo metadata", "Từ nhiều phim yêu thích", "Từ mô tả tự do", "Theo điều kiện"]),
        ("myntra_app.py", ["Theo mô tả sản phẩm", "Theo metadata", "Tương tự nhưng rẻ hơn", "Theo ngân sách và sở thích", "Từ nhiều sản phẩm yêu thích", "Từ mô tả tự do"]),
    ]:
        app = AppTest.from_file(str(ROOT / 'streamlit_apps' / filename), default_timeout=120).run()
        check(f"{filename}: initial render", len(app.exception) == 0 and len(app.dataframe) > 0)
        for mode in modes[1:]:
            app.sidebar.selectbox[0].select(mode).run(timeout=120)
            check(f"{filename}: {mode}", len(app.exception) == 0 and len(app.dataframe) > 0)
        del app
        gc.collect()


if __name__ == "__main__":
    check_catalogs()
    check_apps()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "checks.json").write_text(json.dumps({
        "time": datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(),
        "passed": len(checks), "checks": checks}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"All {len(checks)} checks passed.")
