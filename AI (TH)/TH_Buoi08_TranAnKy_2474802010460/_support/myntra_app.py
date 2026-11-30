"""Run: python -m streamlit run myntra_app.py"""
from time import perf_counter

import streamlit as st

from myntra_recommender import MyntraRecommender

st.set_page_config(page_title="Myntra | TH08", page_icon="M", layout="wide")


@st.cache_resource
def load_model():
    return MyntraRecommender()


st.title("Tìm sản phẩm phù hợp với bạn")
st.caption("Trần An Kỳ · 2474802010460 · Bài thực hành 08 · Giá theo INR")
with st.spinner("Đang chuẩn bị danh mục sản phẩm…"):
    model = load_model()
df = model.df
mode = st.sidebar.selectbox("Cách khuyến nghị", ["Theo mô tả sản phẩm", "Theo metadata", "Tương tự nhưng rẻ hơn", "Theo ngân sách và sở thích", "Từ nhiều sản phẩm yêu thích", "Từ mô tả tự do"])
top_n = st.sidebar.slider("Số kết quả", 1, 20, 10)
st.sidebar.caption(f"{len(df):,} sản phẩm · mô hình được lưu trong cache")
labels = {int(r.ProductID): f"{r.ProductName} · {r.ProductID}" for r in df.itertuples()}
result = None
start = perf_counter()

try:
    if mode in ["Theo mô tả sản phẩm", "Theo metadata", "Tương tự nhưng rẻ hơn"]:
        source = st.selectbox("Tìm theo tên hoặc mã sản phẩm", list(labels), format_func=labels.get)
        item = df.iloc[model.row(source)]
        st.subheader(item.ProductName)
        a, b, c = st.columns(3)
        a.metric("Giá (INR)", f"{item['Price (INR)']:,.0f}")
        b.metric("Thương hiệu", item.ProductBrand)
        c.metric("Màu sắc", ", ".join(item.colors) or "Chưa xác định")
        st.write(item.Description)
        savings_weight = st.slider("Ưu tiên tiết kiệm", 0., 1., .3, .1) if mode == "Tương tự nhưng rẻ hơn" else .3
        start = perf_counter()
        if mode == "Theo mô tả sản phẩm":
            result = model.recommend_by_description(source, top_n)
        elif mode == "Theo metadata":
            result = model.recommend_by_metadata(source, top_n)
        else:
            result = model.recommend_cheaper(source, top_n, savings_weight)
            st.caption("Tìm trong 50 sản phẩm giống nhất; giữ cùng loại và nhóm đối tượng phù hợp, giá thấp hơn ít nhất 10%.")
        result = model.explain(source, result)
    elif mode == "Theo ngân sách và sở thích":
        left, right = st.columns(2)
        with left:
            gender = st.selectbox("Nhóm đối tượng", ["Tất cả"] + sorted(df.Gender.unique()))
            brand = st.selectbox("Thương hiệu", ["Tất cả"] + sorted(df.ProductBrand.unique()))
            color = st.selectbox("Màu sắc", ["Tất cả"] + list(model.color_encoder.classes_))
        with right:
            low = st.number_input("Ngân sách tối thiểu (INR)", min_value=0, value=0, step=100)
            high = st.number_input("Ngân sách tối đa (INR)", min_value=0, value=5000, step=100)
            category = st.selectbox("Loại sản phẩm", ["Tất cả"] + sorted(df.product_type.unique()))
        query = st.text_input("Mô tả nhu cầu", "cotton casual shirt")
        soft = st.checkbox("Linh hoạt thương hiệu và màu sắc", value=False)
        preferences = {"budget": (low, high), "query": query}
        for key, value in [("gender", gender), ("brand", brand), ("color", color), ("product_type", category)]:
            if value != "Tất cả":
                preferences[key] = value
        start = perf_counter()
        if low > high:
            st.warning("Ngân sách tối thiểu phải nhỏ hơn hoặc bằng ngân sách tối đa.")
        else:
            result = model.recommend_by_preferences(preferences, top_n, soft)
    elif mode == "Từ nhiều sản phẩm yêu thích":
        favorites = st.multiselect("Chọn 3–5 sản phẩm", list(labels), default=list(labels)[:3], format_func=labels.get, max_selections=5)
        weights = [st.number_input(f"Mức ưu tiên sản phẩm {product_id}", min_value=.0, value=1., step=.5, key=f"weight_{product_id}") for product_id in favorites]
        if len(favorites) >= 3:
            start = perf_counter()
            result = model.recommend_from_favorites(favorites, weights, top_n)
            result["explanation"] = "Hồ sơ TF-IDF từ các sản phẩm yêu thích và mức ưu tiên bạn chọn"
        else:
            st.info("Chọn ít nhất 3 sản phẩm để tạo hồ sơ sở thích.")
    else:
        query = st.text_area("Bạn muốn tìm sản phẩm gì?", "Blue slim fit casual cotton shirt for men")
        start = perf_counter()
        result = model.recommend_by_query(query, top_n)
        result["explanation"] = "Tương đồng TF-IDF với yêu cầu bằng văn bản"
    elapsed = (perf_counter()-start)*1000
    if result is not None:
        st.subheader(f"{len(result)} sản phẩm được đề xuất")
        st.caption(f"Thời gian truy vấn và giải thích: {elapsed:.1f} ms · Điểm được tính theo phương pháp đã chọn.")
        if result.empty:
            st.info("Không tìm thấy sản phẩm thỏa điều kiện. Hãy đổi sản phẩm gốc, từ khóa hoặc mở rộng lựa chọn.")
        else:
            display_result = result.copy()
            display_result["colors"] = display_result.colors.map(lambda x: ", ".join(x) or "Chưa xác định")
            columns = ["ProductID", "ProductName", "ProductBrand", "Gender", "Price (INR)", "colors", "score", "explanation"]
            if "savings_pct" in result:
                columns.insert(-1, "savings_pct")
            st.dataframe(display_result[columns], hide_index=True, width="stretch")
            st.download_button("Tải kết quả CSV", display_result[columns].to_csv(index=False).encode("utf-8-sig"), "myntra_recommendations.csv", "text/csv")
            with st.expander("Xem mô tả sản phẩm"):
                for row in result.itertuples():
                    st.markdown(f"**{row.ProductName}**")
                    st.write(row.Description)
except ValueError as error:
    st.warning(str(error))
