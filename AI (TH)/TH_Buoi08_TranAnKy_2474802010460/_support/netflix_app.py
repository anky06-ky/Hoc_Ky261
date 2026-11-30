"""Run: python -m streamlit run netflix_app.py"""
from time import perf_counter

import streamlit as st

from netflix_recommender import NetflixRecommender

st.set_page_config(page_title="Netflix | TH08", page_icon="N", layout="wide")


@st.cache_resource
def load_model():
    return NetflixRecommender()


st.title("Khám phá phim Netflix")
st.caption("Trần An Kỳ · 2474802010460 · Bài thực hành 08")
with st.spinner("Đang chuẩn bị danh mục phim…"):
    model = load_model()
df = model.df
mode = st.sidebar.selectbox("Cách khuyến nghị", ["Theo mô tả phim", "Theo metadata", "Từ nhiều phim yêu thích", "Từ mô tả tự do", "Theo điều kiện"])
top_n = st.sidebar.slider("Số kết quả", 1, 20, 10)
st.sidebar.caption(f"{len(df):,} nội dung · TF-IDF và metadata · mô hình được lưu trong cache")
labels = {str(r.show_id): f"{r.title} ({r.release_year}) · {r.show_id}" for r in df.itertuples()}
result = None
source = None
query = ""
start = perf_counter()

try:
    if mode in ["Theo mô tả phim", "Theo metadata"]:
        source = st.selectbox("Tìm phim theo tên hoặc mã", list(labels), format_func=labels.get)
        item = df.iloc[model.row(source)]
        st.subheader(item.title)
        st.write(item.description)
        st.caption(f"{item.type} · {item.release_year} · {item.listed_in} · {item.rating} · {item.duration}")
        start = perf_counter()
        result = model.recommend_by_description(source, top_n) if mode == "Theo mô tả phim" else model.recommend_by_metadata(source, top_n)
        result = model.explain(source, result)
    elif mode == "Từ nhiều phim yêu thích":
        favorites = st.multiselect("Chọn 3–5 phim yêu thích", list(labels), default=list(labels)[:3], format_func=labels.get, max_selections=5)
        method_label = st.radio("Kết hợp sở thích", ["Vector trung bình", "Tương đồng lớn nhất"], horizontal=True)
        if len(favorites) >= 3:
            start = perf_counter()
            result = model.recommend_from_favorites(favorites, top_n, "mean" if method_label == "Vector trung bình" else "max")
            result["explanation"] = "Xếp hạng theo nội dung của các phim yêu thích đã chọn"
        else:
            st.info("Chọn ít nhất 3 phim để tạo hồ sơ sở thích.")
    elif mode == "Từ mô tả tự do":
        query = st.text_area("Bạn muốn xem nội dung gì?", "A science fiction movie about space exploration and artificial intelligence")
        start = perf_counter()
        result = model.recommend_by_query(query, top_n)
        result["explanation"] = "Tương đồng TF-IDF giữa mô tả phim và yêu cầu của bạn"
    else:
        left, right = st.columns(2)
        genres = sorted({v for values in df.listed_in_list for v in values})
        countries = sorted({v for values in df.country_list for v in values})
        with left:
            selected_genres = st.multiselect("Thể loại", genres)
            selected_countries = st.multiselect("Quốc gia", countries)
            content_type = st.selectbox("Loại nội dung", ["Tất cả", "Movie", "TV Show"])
        with right:
            years = st.slider("Năm phát hành", int(df.release_year.min()), int(df.release_year.max()),
                              (int(df.release_year.min()), int(df.release_year.max())))
            age = st.selectbox("Phân loại độ tuổi", ["Tất cả"] + sorted(df.rating.unique()))
            soft = st.checkbox("Cho phép nới lỏng các điều kiện", value=False)
        query = st.text_input("Từ khóa nội dung", "family adventure")
        preferences = {"genres": selected_genres, "countries": selected_countries,
                       "year_range": years, "query": query}
        if content_type != "Tất cả":
            preferences["type"] = content_type
        if age != "Tất cả":
            preferences["rating"] = age
        start = perf_counter()
        result = model.recommend_with_filters(preferences, top_n, soft)
        if soft:
            st.caption("Chế độ mềm: từng kết quả ghi rõ điều kiện đạt hoặc đã nới lỏng; hãy kiểm tra phân loại độ tuổi.")
    elapsed = (perf_counter()-start)*1000
    if result is not None:
        st.subheader(f"{len(result)} nội dung được đề xuất")
        st.caption(f"Thời gian truy vấn và giải thích: {elapsed:.1f} ms · Điểm càng cao càng phù hợp theo phương pháp đã chọn.")
        if result.empty:
            st.info("Không có kết quả phù hợp. Hãy đổi từ khóa, giảm điều kiện lọc hoặc chọn chế độ lọc mềm.")
        else:
            columns = ["title", "type", "release_year", "listed_in", "country", "rating", "duration", "score", "explanation"]
            st.dataframe(result[columns], hide_index=True, width="stretch")
            st.download_button("Tải kết quả CSV", result[columns].to_csv(index=False).encode("utf-8-sig"), "netflix_recommendations.csv", "text/csv")
            with st.expander("Đọc mô tả các phim được đề xuất"):
                for row in result.itertuples():
                    st.markdown(f"**{row.title} ({row.release_year})**")
                    st.write(row.description)
except ValueError as error:
    st.warning(str(error))
