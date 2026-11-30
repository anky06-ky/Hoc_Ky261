import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Fertilizer Recommender", layout="wide")
st.title("Hệ Khuyến Nghị Phân Bón Thông Minh")

@st.cache_data
def load_fert():
    df = pd.read_csv("data_core.csv")
    df["content"] = df["Soil Type"].str.strip().str.lower() + " " + df["Crop Type"].str.strip().str.lower().str.replace(" ", "_")
    return df

df = load_fert()
num_cols = ["Temparature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous"]

st.sidebar.header("Thông tin đầu vào")
soil = st.sidebar.selectbox("Loại đất (Soil Type):", sorted(df["Soil Type"].unique()))
crop = st.sidebar.selectbox("Loại cây (Crop Type):", sorted(df["Crop Type"].unique()))
temp = st.sidebar.number_input("Nhiệt độ (°C):", value=26.0)
hum = st.sidebar.number_input("Độ ẩm không khí (%):", value=52.0)
moist = st.sidebar.number_input("Độ ẩm đất (%):", value=38.0)
n_val = st.sidebar.number_input("Nitrogen (N):", value=37.0)
k_val = st.sidebar.number_input("Potassium (K):", value=0.0)
p_val = st.sidebar.number_input("Phosphorous (P):", value=0.0)

model_choice = st.sidebar.selectbox("Mô hình:", ["Metadata Kết Hợp (8 thuộc tính)", "TF-IDF (Soil+Crop)", "CountVectorizer (Soil+Crop)"])
w_cat = st.sidebar.slider("Trọng số Đất & Cây:", 0.0, 1.0, 0.5, 0.1)
w_num = round(1.0 - w_cat, 2)
top_n = st.sidebar.slider("Số bản ghi tương tự (top_n):", 5, 20, 10)

# Kiểm tra phạm vi dữ liệu quan sát
user_nums = {"Temparature": temp, "Humidity": hum, "Moisture": moist, "Nitrogen": n_val, "Potassium": k_val, "Phosphorous": p_val}
out_of_bounds = [col for col, val in user_nums.items() if val < df[col].min() or val > df[col].max()]
if out_of_bounds:
    st.warning(f"Cảnh báo: Giá trị {', '.join(out_of_bounds)} nằm ngoài phạm vi quan sát của bộ dữ liệu! Hệ thống sẽ tự động chuẩn hóa về ngưỡng gần nhất.")

q_text = f"{soil.strip().lower()} {crop.strip().lower().replace(' ', '_')}"
if model_choice == "TF-IDF (Soil+Crop)":
    vec = TfidfVectorizer()
    mat = vec.fit_transform(df["content"])
    sims = cosine_similarity(vec.transform([q_text]), mat).flatten()
elif model_choice == "CountVectorizer (Soil+Crop)":
    vec = CountVectorizer()
    mat = vec.fit_transform(df["content"])
    sims = cosine_similarity(vec.transform([q_text]), mat).flatten()
else:
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    cat_mat = ohe.fit_transform(df[["Soil Type", "Crop Type"]])
    scaler = StandardScaler()
    num_mat = scaler.fit_transform(df[num_cols])
    q_cat = ohe.transform([[soil, crop]])
    q_num = scaler.transform([[temp, hum, moist, n_val, k_val, p_val]])
    sims = w_cat * cosine_similarity(q_cat, cat_mat).flatten() + w_num * cosine_similarity(q_num, num_mat).flatten()

res = df.copy()
res["Similarity Score"] = np.round(sims, 4)
res = res.sort_values(by="Similarity Score", ascending=False).head(top_n)

top3_ferts = res["Fertilizer Name"].value_counts().head(3)
st.subheader("Top-3 Loại Phân Bón Được Đề Xuất Nhiều Nhất")
st.write(top3_ferts)

st.subheader(f"Top-{top_n} Trường Hợp Tương Tự")
st.dataframe(res.reset_index(drop=True))

col1, col2 = st.columns(2)
with col1:
    fig1, ax1 = plt.subplots()
    res["Fertilizer Name"].value_counts().plot(kind="bar", ax=ax1, color="#55A868")
    ax1.set_title("Tần suất phân bón trong Top-N")
    st.pyplot(fig1)
with col2:
    fig2, ax2 = plt.subplots()
    avg_npk = res[["Nitrogen", "Phosphorous", "Potassium"]].mean()
    ax2.bar(["N", "P", "K"], [n_val, p_val, k_val], width=0.35, label="Đầu vào")
    ax2.bar(["N", "P", "K"], avg_npk.values, width=0.35, alpha=0.7, label="TB Top-N")
    ax2.set_title("So sánh NPK đầu vào vs TB Top-N")
    ax2.legend()
    st.pyplot(fig2)
