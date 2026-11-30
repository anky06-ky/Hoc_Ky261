"""Các đoạn code cơ bản để tạo notebook dễ đọc."""

SETUP = r'''
# 1. Nạp các thư viện cần dùng
from pathlib import Path
from time import perf_counter
from collections import Counter
import html
import re
import gc
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from wordcloud import WordCloud
from IPython.display import display

# 2. Notebook cần nằm cạnh thư mục Data chứa bốn file CSV
THU_MUC = Path.cwd()
if not (THU_MUC / 'Data').exists():
    THU_MUC = THU_MUC / 'TH_Buoi08_TranAnKy_2474802010460'
DATA = THU_MUC / 'Data'
KET_QUA = THU_MUC / 'results'
KET_QUA.mkdir(exist_ok=True)
assert DATA.exists(), 'Hãy đặt notebook cạnh thư mục Data.'

# 3. Cố định số ngẫu nhiên để có thể chạy lại cùng kết quả
np.random.seed(42)
rng = np.random.default_rng(42)
pd.set_option('display.max_colwidth', 90)
pd.set_option('display.max_columns', 12)
plt.rcParams.update({'figure.dpi': 100, 'font.size': 10})
ket_qua_so_sanh = {}
'''

HELPERS = r'''
def lam_sach_chuoi(chuoi):
    """Đưa văn bản về chữ thường, bỏ HTML và khoảng trắng dư."""
    if pd.isna(chuoi):
        return ''
    chuoi = html.unescape(str(chuoi))
    chuoi = re.sub(r'<[^>]+>|https?://\S+', ' ', chuoi)
    chuoi = re.sub(r'[^\w\s]', ' ', chuoi.lower())
    return ' '.join(chuoi.split())


def tach_danh_sach(chuoi):
    """Tách các nhãn được ngăn cách bằng dấu phẩy; giữ nguyên thứ tự."""
    if pd.isna(chuoi):
        return []
    danh_sach = []
    for phan_tu in str(chuoi).split(','):
        nhan = lam_sach_chuoi(phan_tu)
        if nhan and nhan not in danh_sach:
            danh_sach.append(nhan)
    return danh_sach


def ghep_nhan(danh_sach):
    """Giữ nhãn nhiều từ thành một từ khóa, ví dụ slice_of_life."""
    return ' '.join(nhan.replace(' ', '_') for nhan in danh_sach)


def tim_vi_tri(df, gia_tri, cot_id, cot_ten):
    """Tìm theo mã hoặc tên; tên trùng thì yêu cầu dùng mã."""
    vi_tri = df.index[df[cot_id].astype(str) == str(gia_tri)]
    if len(vi_tri) == 0:
        ten = lam_sach_chuoi(gia_tri)
        vi_tri = df.index[df[cot_ten].map(lam_sach_chuoi) == ten]
    if len(vi_tri) == 0:
        raise ValueError('Không tìm thấy: ' + str(gia_tri))
    if len(vi_tri) > 1:
        raise ValueError('Tên bị trùng. Hãy dùng ' + cot_id + ' để chọn chính xác.')
    return vi_tri[0]


def lay_top(df, diem, top_n=10, bo_qua=None, dieu_kien=None):
    """Lọc điều kiện, bỏ mục đầu vào rồi lấy các điểm dương cao nhất."""
    bang = df.copy()
    bang['score'] = np.asarray(diem).ravel()
    if dieu_kien is not None:
        bang = bang.loc[dieu_kien]
    if bo_qua is not None:
        bang = bang.drop(index=bo_qua, errors='ignore')
    bang = bang[np.isfinite(bang['score']) & (bang['score'] > 0)]
    return bang.sort_values('score', ascending=False, kind='stable').head(top_n)


def do_trung(danh_sach_a, danh_sach_b):
    """Đo mức trùng Top 10 và Jaccard giữa hai danh sách."""
    a, b = set(danh_sach_a), set(danh_sach_b)
    if not a or not b:
        return {'overlap_at_10': 0., 'jaccard_at_10': 0.}
    return {'overlap_at_10': len(a & b) / min(10, len(a), len(b)),
            'jaccard_at_10': len(a & b) / len(a | b)}


def hien_thi(ten, bang):
    """Hiển thị bảng và lưu thêm CSV để dễ kiểm tra."""
    display(bang)
    bang.to_csv(KET_QUA / (ten + '.csv'), index=False, encoding='utf-8-sig')


def luu_hinh(ten):
    """Lưu biểu đồ trước khi hiển thị trong notebook."""
    plt.tight_layout()
    plt.savefig(KET_QUA / (ten + '.png'), dpi=130, bbox_inches='tight')
    plt.show()
    plt.close()


def dem_tu(cac_van_ban):
    """Đếm từ sau khi bỏ stop words tiếng Anh."""
    tach_tu = CountVectorizer(stop_words='english').build_analyzer()
    tan_suat = Counter()
    for van_ban in cac_van_ban:
        tan_suat.update(tach_tu(van_ban))
    return tan_suat


def so_sanh_hai_vector(df, van_ban, cot_id):
    """So Count và TF-IDF trên cùng 20 truy vấn, không tạo ma trận vuông."""
    cac_vi_tri = rng.choice(df.index, size=20, replace=False)
    mo_hinh, thoi_gian, cac_top = {}, [], {}
    for ten in ['Count', 'TF-IDF']:
        bat_dau = perf_counter()
        if ten == 'Count':
            vectorizer = CountVectorizer(stop_words='english', dtype=np.float32)
        else:
            vectorizer = TfidfVectorizer(stop_words='english', dtype=np.float32)
        ma_tran = vectorizer.fit_transform(van_ban)
        giay_hoc = perf_counter() - bat_dau
        cac_top[ten] = []
        # Chạy thử một truy vấn trước khi đo thời gian
        cosine_similarity(ma_tran[0], ma_tran)
        bat_dau = perf_counter()
        cac_diem = []
        for vi_tri in cac_vi_tri:
            cac_diem.append(cosine_similarity(ma_tran[vi_tri], ma_tran).ravel())
        mili_giay = (perf_counter() - bat_dau) * 1000 / len(cac_vi_tri)
        for vi_tri, diem in zip(cac_vi_tri, cac_diem):
            cac_top[ten].append(lay_top(df, diem, bo_qua=[vi_tri])[cot_id].tolist())
        thoi_gian.append({'model': ten, 'fit_seconds': giay_hoc,
                         'query_ms': mili_giay, 'features': ma_tran.shape[1]})
        mo_hinh[ten] = ma_tran
    so_sanh = []
    for vi_tri, top_a, top_b in zip(cac_vi_tri, cac_top['Count'], cac_top['TF-IDF']):
        so_sanh.append({'query_id': df.loc[vi_tri, cot_id], **do_trung(top_a, top_b)})
    return mo_hinh, pd.DataFrame(thoi_gian), pd.DataFrame(so_sanh)
'''
