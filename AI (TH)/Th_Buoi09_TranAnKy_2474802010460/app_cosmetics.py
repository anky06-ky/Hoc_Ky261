import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Cosmetics Recommender", layout="wide")
st.title("Hệ Khuyến Nghị Mỹ Phẩm Cá Nhân Hóa")

@st.cache_data
def load_data():
    df = pd.read_csv("cosmetics.csv")
    df["Ingredients"] = df["Ingredients"].fillna("")
    skin_cols = ["Combination", "Dry", "Normal", "Oily", "Sensitive"]
    df["skin_soup"] = df.apply(lambda r: " ".join([c.lower() for c in skin_cols if r[c] == 1]), axis=1)
    df["meta_soup"] = df["Brand"].str.lower().str.replace(" ", "_") + " " + df["Label"].str.lower().str.replace(" ", "_") + " " + df["skin_soup"]
    return df

df = load_data()

st.sidebar.header("Tùy chỉnh khuyến nghị")
product_name = st.sidebar.selectbox("Tìm & chọn sản phẩm yêu thích:", df["Name"].unique())
skin_type = st.sidebar.selectbox("Loại da:", ["All", "Combination", "Dry", "Normal", "Oily", "Sensitive"])
max_price = st.sidebar.slider("Mức giá tối đa ($):", int(df["Price"].min()), int(df["Price"].max()), 150)
min_rank = st.sidebar.slider("Điểm đánh giá tối thiểu:", 0.0, 5.0, 4.0, 0.1)
vec_type = st.sidebar.radio("Mô hình biểu diễn:", ["TF-IDF", "CountVectorizer"])
w_content = st.sidebar.slider("Trọng số Content (Ingredients):", 0.0, 1.0, 0.7, 0.1)
w_meta = round(1.0 - w_content, 2)
st.sidebar.caption(f"Trọng số Metadata (Brand + Label + Skin): {w_meta}")
top_n = st.sidebar.slider("Số lượng sản phẩm (top_n):", 5, 20, 10)

VecClass = TfidfVectorizer if vec_type == "TF-IDF" else CountVectorizer
mat_ing = VecClass().fit_transform(df["Ingredients"])
mat_meta = CountVectorizer().fit_transform(df["meta_soup"])

idx = df.index[df["Name"] == product_name][0]
sim_ing = cosine_similarity(mat_ing[idx], mat_ing).flatten()
sim_meta = cosine_similarity(mat_meta[idx], mat_meta).flatten()
sim_total = w_content * sim_ing + w_meta * sim_meta

cand = df.copy()
cand["Similarity Score"] = np.round(sim_total, 4)
cand = cand[cand.index != idx]
if skin_type != "All":
    cand = cand[cand[skin_type] == 1]
cand = cand[(cand["Price"] <= max_price) & (cand["Rank"] >= min_rank)]
cand = cand.sort_values(by="Similarity Score", ascending=False).head(top_n)

base_ing = set([x.strip().lower() for x in df.loc[idx, "Ingredients"].split(",") if x.strip()])
common_list = []
for ing_str in cand["Ingredients"]:
    ings = set([x.strip().lower() for x in str(ing_str).split(",") if x.strip()])
    common = list(base_ing.intersection(ings))[:4]
    common_list.append(", ".join(common))
cand["Common Ingredients"] = common_list

st.subheader(f"Top-{len(cand)} sản phẩm khuyến nghị cho: {product_name}")
st.dataframe(cand[["Name", "Brand", "Label", "Price", "Rank", "Similarity Score", "Common Ingredients"]].reset_index(drop=True))

if len(cand) > 0:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(cand["Name"][::-1], cand["Similarity Score"][::-1], color="#4C72B0")
    ax.set_xlabel("Similarity Score")
    ax.set_title("Biểu đồ phân tích điểm tương đồng")
    st.pyplot(fig)
