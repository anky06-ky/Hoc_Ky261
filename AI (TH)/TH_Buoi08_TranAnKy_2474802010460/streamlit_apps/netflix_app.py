
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import streamlit as st
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title='Khuyến nghị Netflix', layout='wide')

@st.cache_resource
def doc_du_lieu():
    # Dữ liệu và vector do notebook lưu; chỉ đọc lại khi chưa có cache
    return joblib.load(Path(__file__).with_name('netflix_data.joblib'))

du_lieu = doc_du_lieu()
df = du_lieu['df']
vectorizer = du_lieu['vectorizer']
vectors = du_lieu['vectors']
metadata = du_lieu['metadata']

st.title('Khám phá phim Netflix')
st.caption('Trần An Kỳ · 2474802010460 · Bài thực hành 08')
cach = st.sidebar.selectbox('Cách khuyến nghị', ['Theo mô tả phim', 'Theo metadata',
    'Từ nhiều phim yêu thích', 'Từ mô tả tự do', 'Theo điều kiện'])
top_n = st.sidebar.slider('Số kết quả', 1, 20, 10)
nhan = df['title'] + ' (' + df['release_year'].astype(str) + ') · ' + df['show_id']
bo_qua = []
nguon = None
dieu_kien = {}
co_the_chay = True

# Mỗi nhánh đọc lựa chọn rồi tính một vector điểm cho toàn bộ danh mục
if cach in ['Theo mô tả phim', 'Theo metadata']:
    nguon = st.selectbox('Tìm phim theo tên hoặc mã', df.index, format_func=lambda i: nhan.loc[i])
    st.write(df.loc[nguon, 'description'])
    ma_tran = vectors if cach == 'Theo mô tả phim' else metadata
    bat_dau = perf_counter()
    diem = cosine_similarity(ma_tran[nguon], ma_tran).ravel()
    bo_qua = [nguon]
elif cach == 'Từ nhiều phim yêu thích':
    cac_phim = st.multiselect('Chọn 3–5 phim', df.index, default=df.index[:3].tolist(),
                              max_selections=5, format_func=lambda i: nhan.loc[i])
    bat_dau = perf_counter()
    co_the_chay = len(cac_phim) >= 3
    if co_the_chay:
        ho_so = sparse.csr_matrix(vectors[cac_phim].mean(axis=0))
        diem = cosine_similarity(ho_so, vectors).ravel()
        bo_qua = cac_phim
else:
    query = st.text_input('Nội dung mong muốn', 'family adventure')
    soft = False
    if cach == 'Theo điều kiện':
        genres = sorted(set(x for ds in df['listed_in_list'] for x in ds))
        countries = sorted(set(x for ds in df['country_list'] for x in ds))
        the_loai = st.multiselect('Thể loại', genres)
        quoc_gia = st.multiselect('Quốc gia', countries)
        nam = st.slider('Năm phát hành', int(df['release_year'].min()), int(df['release_year'].max()),
                        (int(df['release_year'].min()), int(df['release_year'].max())))
        loai = st.selectbox('Loại nội dung', ['Tất cả', 'Movie', 'TV Show'])
        do_tuoi = st.selectbox('Phân loại độ tuổi', ['Tất cả'] + sorted(df['rating'].unique()))
        soft = st.checkbox('Cho phép nới lỏng điều kiện')
        if the_loai:
            dieu_kien['Thể loại'] = df['listed_in_list'].map(lambda ds: bool(set(ds) & set(the_loai)))
        if quoc_gia:
            dieu_kien['Quốc gia'] = df['country_list'].map(lambda ds: bool(set(ds) & set(quoc_gia)))
        dieu_kien['Năm'] = df['release_year'].between(*nam)
        if loai != 'Tất cả':
            dieu_kien['Loại'] = df['type'] == loai
        if do_tuoi != 'Tất cả':
            dieu_kien['Độ tuổi'] = df['rating'] == do_tuoi
    bat_dau = perf_counter()
    truy_van = vectorizer.transform([query])
    diem = cosine_similarity(truy_van, vectors).ravel() if query.strip() else np.ones(len(df))
    if cach == 'Theo điều kiện' and soft:
        ty_le_dat = np.mean(list(dieu_kien.values()), axis=0)
        diem = .7 * diem + .3 * ty_le_dat

if co_the_chay:
    # Lọc trước rồi sắp xếp; không đưa lại phim người dùng vừa chọn
    top = df.copy()
    top['score'] = diem
    top = top.drop(index=bo_qua)
    if cach == 'Theo điều kiện' and not soft:
        for cot in dieu_kien.values():
            top = top.loc[cot.loc[top.index]]
    top = top[top['score'] > 0].sort_values('score', ascending=False, kind='stable').head(top_n)
    ly_do = []
    for i in top.index:
        if dieu_kien:
            ly_do.append('; '.join(ten + (': đạt' if cot.loc[i] else ': nới lỏng') for ten, cot in dieu_kien.items()))
        elif nguon is not None:
            chung = set(df.loc[nguon, 'listed_in_list']) & set(df.loc[i, 'listed_in_list'])
            ly_do.append('Chung thể loại: ' + ', '.join(sorted(chung)) if chung else 'Tương đồng nội dung theo mô hình đã chọn')
        else:
            ly_do.append('Tương đồng với mô tả hoặc hồ sơ phim yêu thích')
    top['Giải thích'] = ly_do
    st.caption(f'Thời gian truy vấn và giải thích: {(perf_counter()-bat_dau)*1000:.1f} ms')
    if top.empty:
        st.info('Không có kết quả. Hãy đổi từ khóa hoặc mở rộng điều kiện.')
    else:
        cot_hien_thi = ['title', 'type', 'listed_in', 'country', 'release_year', 'rating', 'score', 'Giải thích']
        st.dataframe(top[cot_hien_thi], hide_index=True, width='stretch')
        st.download_button('Tải CSV', top[cot_hien_thi].to_csv(index=False).encode('utf-8-sig'), 'netflix.csv')
else:
    st.info('Hãy chọn ít nhất 3 phim để tạo hồ sơ sở thích.')
