import os
import pandas as pd
import streamlit as st
from recsys_core import (basic_recommender, get_mC, load_movies, load_amazon, load_books)

st.set_page_config(page_title="Hệ khuyến nghị cơ bản", layout="wide")
st.title("Hệ khuyến nghị cơ bản - Weighted Rating")

dataset = st.sidebar.selectbox("Bộ dữ liệu", ["Movies (IMDB)", "All_Beauty", "Amazon_Fashion",
                                              "Appliances", "book1-100k"])
default_names = {"Movies (IMDB)": "movies_metadata.csv", "All_Beauty": "All_Beauty.csv",
                 "Amazon_Fashion": "Amazon_Fashion.csv", "Appliances": "Appliances.csv",
                 "book1-100k": "book1-100k.csv"}

up = st.sidebar.file_uploader("Upload file CSV", type=["csv"])
path_txt = st.sidebar.text_input("...hoặc đường dẫn file", default_names[dataset])
meta_txt = ""
if dataset in ("All_Beauty", "Amazon_Fashion", "Appliances"):
    meta_txt = st.sidebar.text_input("File metadata (tuỳ chọn, meta_*.json.gz)", "")

@st.cache_data(show_spinner="Đang nạp dữ liệu...")
def load(dataset, path, meta):
    if dataset.startswith("Movies"):
        return load_movies(path)
    if dataset == "book1-100k":
        return load_books(path)
    return load_amazon(path, meta or None)

path = path_txt
if up is not None:                       # lưu file upload ra đĩa để các loader đọc
    path = "_uploaded_" + up.name
    with open(path, "wb") as f:
        f.write(up.getbuffer())

if not os.path.exists(path):
    st.warning(f"Chưa tìm thấy file '{path}'. Hãy upload file hoặc nhập đúng đường dẫn.")
    st.stop()

items = load(dataset, path, meta_txt)
label = {"Movies (IMDB)": "Thể loại (vd: Comedy)", "book1-100k": "Tác giả (chứa chuỗi)"}.get(
    dataset, "Danh mục (chứa chuỗi)")
quantile = st.sidebar.slider("Phân vị tính m", 0.50, 0.99, 0.80, 0.01)
m, C = get_mC(items, quantile)
st.caption(f"{len(items):,} item | m (phân vị {quantile:.0%}) = {m:.1f} | C = {C:.3f}")

category = st.sidebar.text_input(label, "")
ymin = int(items["year"].min()) if items["year"].notna().any() else 1900
ymax = int(items["year"].max()) if items["year"].notna().any() else 2030
years = st.sidebar.slider("Khoảng năm", ymin, ymax, (ymin, ymax))
runtime = None
if "runtime" in items.columns:
    runtime = st.sidebar.slider("Thời lượng (phút)", 30, 300, (45, 300))
top_n = st.sidebar.number_input("Số kết quả", 1, 100, 10)

res = basic_recommender(items, quantile, category or None, years, runtime, int(top_n))
cols = [c for c in ["title", "vote_count", "vote_average", "score", "year", "runtime", "category"]
        if c in res.columns]
if res.empty:
    st.info("Không có kết quả phù hợp với các bộ lọc hiện tại.")
else:
    st.dataframe(res[cols].reset_index(drop=True), use_container_width=True)
