"""Myntra content, color, audience and budget recommendation models."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer, OneHotEncoder, RobustScaler

from common import DATA, TextModel, clean_text, entity_soup, jaccard_scores, rank, resolve, token

COLOR_ALIASES = {"navy blue": "blue", "navy": "blue", "dark blue": "blue", "light blue": "blue",
                 "grey": "gray", "charcoal": "gray", "off white": "white", "cream": "beige",
                 "burgundy": "maroon", "teal": "green", "turquoise": "blue", "olive": "green"}
COLORS = {"black", "white", "blue", "gray", "red", "green", "yellow", "pink", "purple", "orange",
          "brown", "beige", "maroon", "gold", "silver", "peach", "mustard", "lavender", "mauve",
                 "rust", "tan", "khaki", "copper", "bronze", "multi", "magenta", "rose", "platinum"}
PRODUCT_TYPES = [
    ("kurta_set", r"kurta.*(?:set|churidar)|suit.*set"),
    ("tshirt", r"\bt\s*shirts?\b|\btee\b"), ("shirt", r"\bshirts?\b"),
    ("jeans", r"\bjeans\b"), ("trousers", r"\btrousers?\b|\bchinos?\b|\bpants?\b"),
    ("shoes", r"\bshoes?\b|\bsneakers?\b|\btrainers?\b|\bboots?\b|\bloafers?\b|\boxfords?\b|\bderbys?\b|\bslip ons?\b"),
    ("sandals", r"\bsandals?\b|\bheels?\b|\bflats?\b|\bflip flops?\b|\bslippers?\b|\bmules?\b"),
    ("dress", r"\bdress(?:es)?\b|\bgowns?\b"), ("kurta", r"\bkurtas?\b|\bkurtis?\b"),
    ("saree", r"\bsarees?\b|\bsaris?\b"),
    ("bag", r"\bbags?\b|\bbackpacks?\b|\btrolley\b|\bhandbags?\b|\bclutch\b|\bsuitcase\b"),
    ("top", r"\btops?\b|\bblouses?\b|\btunics?\b"),
    ("jacket", r"\bjackets?\b|\bblazers?\b|\bcoats?\b"),
    ("sweater", r"\bsweaters?\b|\bsweatshirts?\b|\bhoodies?\b|\bcardigans?\b"),
    ("shorts", r"\bshorts\b"), ("skirt", r"\bskirts?\b"),
    ("watch", r"\bwatch(?:es)?\b"), ("jewellery", r"\bearrings?\b|\bnecklaces?\b|\bbangles?\b|\bbracelets?\b|\brings?\b|\bcufflinks?\b|\btikka\b"),
    ("beauty", r"\blipsticks?\b|\bshampoo\b|\bperfume\b|\bfragrance\b|\bcleanser\b|\bfoundation\b|\bmascara\b|\beau\b|\bedt\b|\bedp\b"),
    ("home", r"\bbedsheets?\b|\bcurtains?\b|\bcushions?\b|\btowels?\b|\bpillows?\b|\blamps?\b|\bplacemats?\b|\bbowls?\b|\bjars?\b|\bbins?\b|\bkulladhs?\b"),
    ("accessory", r"\bbelts?\b|\bwallets?\b|\bcaps?\b|\bhats?\b|\bscarves?\b|\bsunglasses\b"),
    ("innerwear", r"\bbras?\b|\bbriefs?\b|\btrunks?\b|\bboxers?\b|\bpanties\b"),
    ("sportswear", r"\btracksuits?\b|\btrack\s*pants\b|\btights?\b|\bleggings?\b"),
    ("suit", r"\bsuits?\b"), ("socks", r"\bsocks?\b"),
    ("nightwear", r"\bnightdress\b|\bnight suit\b|\bpyjamas?\b|\blounge\b"),
]


def colors_from_text(value):
    text = clean_text(value)
    for old, new in COLOR_ALIASES.items():
        text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)
    return sorted(set(text.split()) & COLORS)


def product_type(name):
    name = clean_text(name)
    return next((label for label, pattern in PRODUCT_TYPES if re.search(pattern, name)), "unknown")


def compatible_genders(gender):
    gender = clean_text(gender)
    return {"men": {"men", "unisex"}, "women": {"women", "unisex"},
            "unisex": {"men", "women", "unisex"}, "boys": {"boys", "unisex kids"},
            "girls": {"girls", "unisex kids"}, "unisex kids": {"boys", "girls", "unisex kids"}}.get(gender, {gender})


def preprocess_myntra():
    original = pd.read_csv(DATA / "myntra_products_catalog.csv")
    df = original.drop_duplicates("ProductID", keep="last").copy()
    df["Price (INR)"] = pd.to_numeric(df["Price (INR)"], errors="coerce")
    bad_price = df["Price (INR)"].isna() | df["Price (INR)"].le(0)
    removed_price = int(bad_price.sum())
    df = df[~bad_price].copy()
    for col in ["ProductName", "ProductBrand", "Gender", "Description", "PrimaryColor"]:
        df[col] = df[col].fillna("").map(lambda x: str(x).strip())
    df["description_clean"] = df.Description.map(clean_text)
    df["name_clean"] = df.ProductName.map(clean_text)
    df["brand_clean"] = df.ProductBrand.map(clean_text)
    df["gender_clean"] = df.Gender.map(clean_text)
    df["primary_colors"] = df.PrimaryColor.map(colors_from_text)
    df["name_colors"] = df.ProductName.map(colors_from_text)
    df["colors"] = [sorted(set(a) | set(b)) for a, b in zip(df.primary_colors, df.name_colors)]
    df["color_source"] = np.select([df.primary_colors.map(bool), df.name_colors.map(bool)],
                                     ["primary", "name_inference"], default="unknown")
    df["primary_color_clean"] = df.primary_colors.map(lambda x: ", ".join(x))
    df["product_type"] = df.ProductName.map(product_type)
    p = df["Price (INR)"]
    q1, q3 = p.quantile([.25, .75])
    df["price_outlier"] = (p < q1-1.5*(q3-q1)) | (p > q3+1.5*(q3-q1))
    low, high = p.quantile([1/3, 2/3])
    df["price_band"] = np.select([p <= low, p <= high], ["low_price", "medium_price"], default="high_price")
    df["price_minmax"] = MinMaxScaler().fit_transform(p.to_numpy().reshape(-1, 1)).ravel()
    df["price_robust"] = RobustScaler().fit_transform(p.to_numpy().reshape(-1, 1)).ravel()
    df["metadata_soup"] = df.apply(lambda r: " ".join([
        "brand_"+token(r.brand_clean), "gender_"+token(r.gender_clean), entity_soup(r.colors, "color_"),
        "product_"+r.product_type, r.name_clean, r.price_band]), axis=1)
    report = {"source_rows": len(original), "clean_rows": len(df), "removed_rows": len(original)-len(df),
              "duplicate_ids": int(original.duplicated("ProductID").sum()), "invalid_prices": removed_price,
              "missing_primary_color_before": int(original.PrimaryColor.isna().sum()),
              "inferred_color_rows": int(df.color_source.eq("name_inference").sum()),
              "unknown_color_rows": int(df.color_source.eq("unknown").sum()),
              "iqr_outlier_rows_retained": int(df.price_outlier.sum()),
              "unknown_product_type": int(df.product_type.eq("unknown").sum()),
              "price_q33": float(low), "price_q67": float(high)}
    return df.reset_index(drop=True), report


class MyntraRecommender:
    def __init__(self):
        self.df, self.cleaning = preprocess_myntra()
        self.description_model = TextModel(self.df.description_clean)
        self.bigram_model = TextModel(self.df.description_clean, ngram=(1, 2))
        self.metadata_model = TextModel(self.df.metadata_soup, "count", stop_words=None)
        self.brand_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        self.brand_matrix = self.brand_encoder.fit_transform(self.df[["brand_clean"]])
        # Remove the brand phrase so the no-brand ablation really excludes it.
        no_brand_names = [re.sub(r"\b"+re.escape(b)+r"\b", " ", n).strip() if b else n
                          for n, b in zip(self.df.name_clean, self.df.brand_clean)]
        self.name_model = TextModel(no_brand_names)
        self.color_encoder = MultiLabelBinarizer(sparse_output=True)
        self.color_matrix = self.color_encoder.fit_transform(self.df.colors).astype(np.float32)
        self.primary_color_matrix = self.color_encoder.transform(self.df.primary_colors).astype(np.float32)

    def row(self, product_id):
        return resolve(self.df, product_id, "ProductName", "ProductID")

    def recommend_by_description(self, product_id, top_n=10, ngram=(1, 1)):
        i = self.row(product_id)
        model = self.description_model if ngram == (1, 1) else self.bigram_model
        return rank(self.df, model.scores(row=i), top_n, exclude=[i])

    def recommend_by_query(self, query, top_n=10):
        return rank(self.df, self.description_model.scores(query=query), top_n)

    def recommend_by_brand(self, product_id, top_n=10, include_brand=True):
        i = self.row(product_id)
        name_scores = self.name_model.scores(row=i)
        if include_brand:
            brand_scores = cosine_similarity(self.brand_matrix[i], self.brand_matrix).ravel()
            scores = .5*brand_scores + .5*name_scores
            mask = brand_scores > 0
        else:
            scores, mask = name_scores, None
        return rank(self.df, scores, top_n, exclude=[i], mask=mask)

    def recommend_by_color(self, product_id, top_n=10, include_name=True, metric="jaccard"):
        i = self.row(product_id)
        matrix = self.color_matrix if include_name else self.primary_color_matrix
        scores = jaccard_scores(matrix, i) if metric == "jaccard" else cosine_similarity(matrix[i], matrix).ravel()
        return rank(self.df, scores, top_n, exclude=[i])

    def audience_mask(self, i):
        return self.df.gender_clean.isin(compatible_genders(self.df.at[i, "gender_clean"]))

    def recommend_by_audience(self, product_id, top_n=10, filter_gender=True):
        i = self.row(product_id)
        same_type = self.df.product_type.eq(self.df.at[i, "product_type"])
        mask = same_type & self.audience_mask(i) if filter_gender else same_type
        scores = self.name_model.scores(row=i)
        return rank(self.df, scores, top_n, exclude=[i], mask=mask)

    def recommend_by_price(self, product_id, tolerance=.2, top_n=10):
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        i = self.row(product_id)
        price = self.df.at[i, "Price (INR)"]
        distance = np.abs(self.df["Price (INR)"].to_numpy()-price)/price
        price_scores = np.exp(-distance/.2)
        scores = .75*self.description_model.scores(row=i) + .25*price_scores
        out = rank(self.df, scores, top_n, exclude=[i], mask=distance <= tolerance)
        out["price_difference_pct"] = 100*(out["Price (INR)"]-price)/price
        return out

    def recommend_by_metadata(self, product_id, top_n=10):
        i = self.row(product_id)
        return rank(self.df, self.metadata_model.scores(row=i), top_n, exclude=[i])

    def recommend_by_preferences(self, preferences, top_n=10, soft=False):
        required, optional = {}, {}
        if preferences.get("gender"):
            required["gender"] = self.df.gender_clean.isin(compatible_genders(preferences["gender"])).to_numpy()
        if preferences.get("budget") is not None:
            low, high = preferences["budget"]
            required["budget"] = self.df["Price (INR)"].between(low, high).to_numpy()
        if preferences.get("product_type"):
            required["product_type"] = self.df.product_type.eq(preferences["product_type"]).to_numpy()
        if preferences.get("brand"):
            optional["brand"] = self.df.brand_clean.eq(clean_text(preferences["brand"])).to_numpy()
        if preferences.get("color"):
            colors = set(colors_from_text(preferences["color"]))
            optional["color"] = self.df.colors.map(lambda x: bool(set(x) & colors)).to_numpy()
        query = preferences.get("query", " ".join(str(preferences.get(k, "")) for k in ["color", "product_type"]))
        content = self.description_model.scores(query=query) if query.strip() else np.ones(len(self.df))
        conditions = {**required, **optional}
        active = required if soft else conditions
        mask = np.logical_and.reduce(list(active.values())) if active else np.ones(len(self.df), dtype=bool)
        matched = np.mean(list(optional.values()), axis=0) if optional else np.ones(len(self.df))
        scores = .8*content+.2*matched if soft and optional else content
        out = rank(self.df, scores, top_n, mask=mask)
        if len(out):
            rows = out.ProductID.map(pd.Series(self.df.index, index=self.df.ProductID)).to_numpy()
            out["content_score"] = content[rows]
            out["explanation"] = ["; ".join(f"{key}: {'đạt' if value[i] else 'nới lỏng'}"
                                                   for key, value in conditions.items())
                                  + f"; tương đồng mô tả={content[i]:.3f}" for i in rows]
        return out

    def recommend_cheaper(self, product_id, top_n=10, savings_weight=.3):
        if not 0 <= savings_weight <= 1:
            raise ValueError("savings_weight must be in [0, 1]")
        i = self.row(product_id)
        content = self.description_model.scores(row=i)
        candidates = rank(self.df, content, 50, exclude=[i])
        indices = candidates.ProductID.map(pd.Series(self.df.index, index=self.df.ProductID)).to_numpy()
        mask = np.zeros(len(self.df), dtype=bool)
        mask[indices] = True
        price = self.df.at[i, "Price (INR)"]
        savings = 1-self.df["Price (INR)"].to_numpy()/price
        mask &= savings >= .1-1e-12
        mask &= self.audience_mask(i).to_numpy()
        mask &= self.df.product_type.eq(self.df.at[i, "product_type"]).to_numpy()
        scores = (1-savings_weight)*content+savings_weight*savings
        out = rank(self.df, scores, top_n, exclude=[i], mask=mask)
        if len(out):
            rows = out.ProductID.map(pd.Series(self.df.index, index=self.df.ProductID)).to_numpy()
            out["content_score"] = content[rows]
            out["savings_pct"] = savings[rows]*100
        return out

    def recommend_from_favorites(self, product_ids, weights=None, top_n=10):
        if not product_ids or len(set(product_ids)) != len(product_ids):
            raise ValueError("Supply a nonempty list of distinct favorite IDs")
        rows = [self.row(item) for item in product_ids]
        weights = np.ones(len(rows)) if weights is None else np.asarray(weights, dtype=float)
        if len(weights) != len(rows) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("Weights must be finite, nonnegative, match the IDs and sum to a positive value")
        vector = sparse.csr_matrix((weights/weights.sum()).reshape(1, -1)) @ self.description_model.matrix[rows]
        return rank(self.df, self.description_model.scores(vector=vector), top_n, exclude=rows)

    def explain(self, product_id, results):
        i = self.row(product_id)
        source = self.df.loc[i]
        out = results.copy()
        def describe(row):
            reasons = []
            if row.brand_clean == source.brand_clean:
                reasons.append("Cùng thương hiệu")
            if row.product_type == source.product_type:
                reasons.append("Cùng loại sản phẩm")
            shared = sorted(set(row.colors) & set(source.colors))
            if shared:
                reasons.append("Chung màu: " + ", ".join(shared))
            reasons.append("So sánh nội dung mô tả và metadata")
            return "; ".join(reasons)
        out["explanation"] = out.apply(describe, axis=1)
        return out
