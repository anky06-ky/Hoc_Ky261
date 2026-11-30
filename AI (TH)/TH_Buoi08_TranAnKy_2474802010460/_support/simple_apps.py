"""Mã Streamlit đơn giản, được chèn trực tiếp vào notebook ở bài 14."""

NETFLIX = r'''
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
'''

MYNTRA = r'''
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import streamlit as st
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title='Khuyến nghị Myntra', layout='wide')

@st.cache_resource
def doc_du_lieu():
    # Chỉ nạp mô hình một lần, dùng lại sau mỗi thao tác giao diện
    return joblib.load(Path(__file__).with_name('myntra_data.joblib'))

def nhom_phu_hop(gender):
    cac_nhom = {'men': ['men', 'unisex'], 'women': ['women', 'unisex'],
        'unisex': ['men', 'women', 'unisex'], 'boys': ['boys', 'unisex kids'],
        'girls': ['girls', 'unisex kids'], 'unisex kids': ['boys', 'girls', 'unisex kids']}
    return cac_nhom.get(gender.lower(), [gender.lower()])

du_lieu = doc_du_lieu()
df = du_lieu['df']
vectorizer = du_lieu['vectorizer']
vectors = du_lieu['vectors']
metadata = du_lieu['metadata']

st.title('Tìm sản phẩm phù hợp với bạn')
st.caption('Trần An Kỳ · 2474802010460 · Giá theo INR')
cach = st.sidebar.selectbox('Cách khuyến nghị', ['Theo mô tả sản phẩm', 'Theo metadata',
    'Tương tự nhưng rẻ hơn', 'Theo ngân sách và sở thích', 'Từ nhiều sản phẩm yêu thích', 'Từ mô tả tự do'])
top_n = st.sidebar.slider('Số kết quả', 1, 20, 10)
nhan = df['ProductName'] + ' · ' + df['ProductID'].astype(str)
bo_qua = []
nguon = None
mat_na = np.ones(len(df), dtype=bool)
co_the_chay = True
diem_tiet_kiem = None
ly_do_loc = {}

if cach in ['Theo mô tả sản phẩm', 'Theo metadata', 'Tương tự nhưng rẻ hơn']:
    nguon = st.selectbox('Tìm theo tên hoặc mã', df.index, format_func=lambda i: nhan.loc[i])
    san_pham = df.loc[nguon]
    st.write(san_pham['Description'])
    st.metric('Giá (INR)', f"{san_pham['Price (INR)']:,.0f}")
    trong_so = st.slider('Ưu tiên tiết kiệm', 0., 1., .3, .1) if cach == 'Tương tự nhưng rẻ hơn' else .3
    bat_dau = perf_counter()
    ma_tran = metadata if cach == 'Theo metadata' else vectors
    diem = cosine_similarity(ma_tran[nguon], ma_tran).ravel()
    bo_qua = [nguon]
    if cach == 'Tương tự nhưng rẻ hơn':
        # Chọn Top 50 theo nội dung trước khi xét giá và đối tượng
        xep_hang = df.assign(score=diem).drop(index=nguon)
        top_50 = xep_hang[xep_hang['score'] > 0].sort_values('score', ascending=False, kind='stable').head(50)
        diem_tiet_kiem = 1 - df['Price (INR)'] / san_pham['Price (INR)']
        mat_na = df.index.isin(top_50.index) & (diem_tiet_kiem >= .1-1e-12)
        mat_na = mat_na & (df['product_type'] == san_pham['product_type'])
        mat_na = mat_na & df['gender_clean'].isin(nhom_phu_hop(san_pham['gender_clean']))
        diem = (1-trong_so) * diem + trong_so * diem_tiet_kiem
elif cach == 'Từ nhiều sản phẩm yêu thích':
    cac_ma = st.multiselect('Chọn 3–5 sản phẩm', df.index, default=df.index[:3].tolist(),
                            max_selections=5, format_func=lambda i: nhan.loc[i])
    trong_so = [st.number_input('Mức ưu tiên sản phẩm ' + str(df.loc[i, 'ProductID']),
                                min_value=0., value=1., step=.5, key=str(i)) for i in cac_ma]
    bat_dau = perf_counter()
    co_the_chay = len(cac_ma) >= 3 and sum(trong_so) > 0
    if co_the_chay:
        trong_so = np.array(trong_so) / sum(trong_so)
        ho_so = sparse.csr_matrix(trong_so.reshape(1, -1)) @ vectors[cac_ma]
        diem = cosine_similarity(ho_so, vectors).ravel()
        bo_qua = cac_ma
else:
    query = st.text_input('Mô tả nhu cầu', 'blue cotton casual shirt')
    soft = False
    if cach == 'Theo ngân sách và sở thích':
        gender = st.selectbox('Nhóm đối tượng', ['Tất cả'] + sorted(df['Gender'].unique()))
        brand = st.selectbox('Thương hiệu', ['Tất cả'] + sorted(df['ProductBrand'].unique()))
        mau = st.selectbox('Màu sắc', ['Tất cả'] + sorted(set(x for ds in df['colors'] for x in ds)))
        loai = st.selectbox('Loại sản phẩm', ['Tất cả'] + sorted(df['product_type'].unique()))
        gia_min = st.number_input('Giá tối thiểu (INR)', min_value=0, value=0)
        gia_max = st.number_input('Giá tối đa (INR)', min_value=0, value=5000)
        soft = st.checkbox('Linh hoạt thương hiệu và màu sắc')
        mat_na = df['Price (INR)'].between(gia_min, gia_max)
        if gender != 'Tất cả':
            mat_na = mat_na & df['gender_clean'].isin(nhom_phu_hop(gender))
        if loai != 'Tất cả':
            mat_na = mat_na & (df['product_type'] == loai)
        if brand != 'Tất cả':
            ly_do_loc['Thương hiệu'] = df['ProductBrand'] == brand
        if mau != 'Tất cả':
            ly_do_loc['Màu'] = df['colors'].map(lambda ds: mau in ds)
    bat_dau = perf_counter()
    truy_van = vectorizer.transform([query])
    diem = cosine_similarity(truy_van, vectors).ravel() if query.strip() else np.ones(len(df))
    if cach == 'Theo ngân sách và sở thích':
        if soft and ly_do_loc:
            diem = .8 * diem + .2 * np.mean(list(ly_do_loc.values()), axis=0)
        elif not soft:
            for cot in ly_do_loc.values():
                mat_na = mat_na & cot

if co_the_chay:
    top = df.assign(score=diem)
    top = top.loc[mat_na].drop(index=bo_qua, errors='ignore')
    top = top[top['score'] > 0].sort_values('score', ascending=False, kind='stable').head(top_n)
    if diem_tiet_kiem is not None:
        top['Tiết kiệm (%)'] = diem_tiet_kiem.loc[top.index] * 100
    cac_ly_do = []
    for i in top.index:
        if cach == 'Tương tự nhưng rẻ hơn':
            cac_ly_do.append('Cùng loại, đúng đối tượng, rẻ hơn ít nhất 10%')
        elif ly_do_loc:
            cac_ly_do.append('Đạt ngân sách/đối tượng/loại; ' + '; '.join(
                ten + (': đạt' if cot.loc[i] else ': nới lỏng') for ten, cot in ly_do_loc.items()))
        else:
            cac_ly_do.append('Xếp hạng theo độ tương đồng với nội dung hoặc sở thích đã chọn')
    top['Giải thích'] = cac_ly_do
    st.caption(f'Thời gian truy vấn và giải thích: {(perf_counter()-bat_dau)*1000:.1f} ms')
    if top.empty:
        st.info('Không có sản phẩm thỏa điều kiện. Hãy đổi từ khóa hoặc mở rộng lựa chọn.')
    else:
        cac_cot = ['ProductID', 'ProductName', 'ProductBrand', 'Gender', 'Price (INR)', 'colors', 'score', 'Giải thích']
        if diem_tiet_kiem is not None:
            cac_cot.append('Tiết kiệm (%)')
        st.dataframe(top[cac_cot], hide_index=True, width='stretch')
        st.download_button('Tải CSV', top[cac_cot].to_csv(index=False).encode('utf-8-sig'), 'myntra.csv')
else:
    st.info('Hãy chọn ít nhất 3 sản phẩm và tổng mức ưu tiên lớn hơn 0.')
'''


def notebook_code(ten, ma_nguon):
    """Ghép đoạn ghi file ứng dụng và phép đo giao diện vào bài 14."""
    df = 'df_netflix' if ten == 'netflix' else 'df_myntra'
    tfidf = 'tfidf_netflix[1]' if ten == 'netflix' else 'tfidf_myntra[1]'
    vector = 'vector_netflix[1]' if ten == 'netflix' else 'vector_myntra[1]'
    metadata = 'vector_metadata_netflix' if ten == 'netflix' else 'vector_metadata_myntra'
    return f'''# Lưu các vector đã tính để app không phải học lại mô hình
import joblib
THU_MUC_APP = THU_MUC / 'streamlit_apps'
THU_MUC_APP.mkdir(exist_ok=True)
du_lieu_app = {{'df': {df}, 'vectorizer': {tfidf}, 'vectors': {vector}, 'metadata': {metadata}}}
joblib.dump(du_lieu_app, THU_MUC_APP / '{ten}_data.joblib', compress=3)

# Đây là toàn bộ code ứng dụng, đã nằm sẵn trong notebook
code_app_{ten} = r"""{ma_nguon}"""
(THU_MUC_APP / '{ten}_app.py').write_text(code_app_{ten}, encoding='utf-8')

# Chạy giao diện thử và đo cả lần đầu lẫn lần dùng cache
from streamlit.testing.v1 import AppTest
bat_dau = perf_counter()
app = AppTest.from_file(str(THU_MUC_APP / '{ten}_app.py'), default_timeout=120).run()
lan_dau = (perf_counter()-bat_dau)*1000
assert not app.exception, [loi.message for loi in app.exception]
bat_dau = perf_counter()
app.run(timeout=120)
lan_co_cache = (perf_counter()-bat_dau)*1000
assert not app.exception
display(pd.DataFrame({{'Lần chạy': ['Lần đầu', 'Dùng cache'], 'Thời gian (ms)': [lan_dau, lan_co_cache]}}))
print('Mở web: python -m streamlit run streamlit_apps/{ten}_app.py')
del app
'''
