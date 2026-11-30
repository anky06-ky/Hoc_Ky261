"""Code từng bài Anime, dùng hàm và biến thông thường thay cho class."""

CODE = {}
CODE[1] = r'''
# Đọc thông tin anime và kiểm tra dữ liệu ban đầu
df_anime = pd.read_csv(DATA / 'anime.csv')
display(df_anime.head(10))
display(df_anime.isna().sum().to_frame('Số ô thiếu'))
so_anime_goc = len(df_anime)
print('Số dòng trùng mã anime:', df_anime.duplicated('anime_id').sum())

# Chuẩn hóa tên, số tập, thể loại và điểm tổng hợp
df_anime = df_anime.drop_duplicates('anime_id', keep='last').reset_index(drop=True)
df_anime['name'] = df_anime['name'].map(html.unescape)
df_anime['episodes'] = pd.to_numeric(df_anime['episodes'], errors='coerce')
df_anime.loc[df_anime['episodes'] <= 0, 'episodes'] = np.nan
df_anime['rating'] = pd.to_numeric(df_anime['rating'], errors='coerce')
df_anime.loc[~df_anime['rating'].between(0, 10), 'rating'] = np.nan
df_anime['genre'] = df_anime['genre'].fillna('')
df_anime['type'] = df_anime['type'].fillna('Unknown')
df_anime['genres'] = df_anime['genre'].map(tach_danh_sach)
df_anime['genre_text'] = df_anime['genres'].map(ghep_nhan)

# Dùng kiểu số nhỏ để đọc toàn bộ lượt đánh giá mà tiết kiệm RAM
df_rating = pd.read_csv(DATA / 'rating.csv',
                        dtype={'user_id': 'int32', 'anime_id': 'int32', 'rating': 'int8'})
so_rating_goc = len(df_rating)
so_user_goc = df_rating['user_id'].nunique()
so_diem_am_mot = (df_rating['rating'] == -1).sum()
so_dong_khong_co_anime = (~df_rating['anime_id'].isin(df_anime['anime_id'])).sum()
print('Ô thiếu trong bảng đánh giá:', df_rating.isna().sum().to_dict())

# Bỏ mã anime không tồn tại và giữ dòng cuối nếu trùng user–anime
dieu_kien = df_rating['anime_id'].isin(df_anime['anime_id']) & (df_rating['user_id'] > 0)
df_rating = df_rating[dieu_kien].copy()
so_cap_trung = df_rating.duplicated(['user_id', 'anime_id']).sum()
df_rating = df_rating.drop_duplicates(['user_id', 'anime_id'], keep='last')

# Giữ lịch sử cả điểm -1 để không gợi ý lại anime người dùng đã tương tác
df_da_xem = df_rating[['user_id', 'anime_id']].copy()
df_rating = df_rating[df_rating['rating'].between(1, 10)].reset_index(drop=True)
thong_ke_anime = pd.DataFrame({
    'Nội dung': ['Anime ban đầu', 'Anime sau xử lý', 'User ban đầu', 'Rating ban đầu',
                'Điểm -1', 'Dòng không có metadata anime', 'Cặp user–anime trùng', 'Rating hợp lệ', 'Dòng rating bị loại'],
    'Số lượng': [so_anime_goc, len(df_anime), so_user_goc, so_rating_goc, so_diem_am_mot,
                so_dong_khong_co_anime, so_cap_trung, len(df_rating), so_rating_goc-len(df_rating)]})
hien_thi('anime_01_thong_ke', thong_ke_anime)
display(df_anime.head())
display(df_rating.head())
assert df_rating['rating'].between(1, 10).all()
assert not df_rating.duplicated(['user_id', 'anime_id']).any()
'''

CODE[2] = r'''
# Mỗi dòng sau explode ứng với một anime và một thể loại
bang_genre = df_anime[['anime_id', 'genres', 'rating']].explode('genres').dropna(subset=['genres'])
thong_ke_genre = bang_genre.groupby('genres').agg(
    so_anime=('anime_id', 'nunique'), diem_trung_binh=('rating', 'mean'))
thong_ke_genre = thong_ke_genre.sort_values('so_anime', ascending=False)
hien_thi('anime_02_the_loai', thong_ke_genre.head(20).reset_index())

# Biểu đồ 1: số anime thuộc 20 thể loại phổ biến nhất
plt.figure(figsize=(10, 6))
thong_ke_genre.head(20)['so_anime'].sort_values().plot.barh()
plt.title('20 thể loại Anime phổ biến nhất')
plt.xlabel('Số lượng anime')
plt.ylabel('Thể loại')
luu_hinh('anime_genre_frequency')

# Biểu đồ 2: mức độ phổ biến và điểm trung bình của mỗi thể loại
plt.figure(figsize=(9, 5))
plt.scatter(thong_ke_genre['so_anime'], thong_ke_genre['diem_trung_binh'], alpha=.7)
plt.title('Mối liên hệ giữa số anime và điểm theo thể loại')
plt.xlabel('Số lượng anime')
plt.ylabel('Điểm trung bình (0–10)')
luu_hinh('anime_genre_rating')
print('Thể loại phổ biến nhất:', thong_ke_genre.index[0])
'''

CODE[3] = r'''
# Học từ vựng thể loại một lần, dùng lại cho các truy vấn sau
tfidf_anime = TfidfVectorizer(dtype=np.float32)
vector_anime = tfidf_anime.fit_transform(df_anime['genre_text'])

def recommend_by_genre(anime_name, top_n=10):
    """Tìm anime có tập thể loại giống anime đầu vào."""
    vi_tri = tim_vi_tri(df_anime, anime_name, 'anime_id', 'name')
    diem = cosine_similarity(vector_anime[vi_tri], vector_anime).ravel()
    return lay_top(df_anime, diem, top_n, bo_qua=[vi_tri])

for ten_anime in ['Naruto', 'One Piece', 'Death Note']:
    print('Anime đầu vào:', ten_anime)
    hien_thi('anime_03_' + ten_anime.replace(' ', '_'),
             recommend_by_genre(ten_anime)[['anime_id', 'name', 'genre', 'score']])
'''

CODE[4] = r'''
# Hai mô hình cùng dùng một cột thể loại và cùng tập truy vấn
model_anime, toc_do_anime, trung_anime = so_sanh_hai_vector(df_anime, df_anime['genre_text'], 'anime_id')
hien_thi('anime_04_thoi_gian', toc_do_anime)
hien_thi('anime_04_do_trung', trung_anime)
vi_tri = tim_vi_tri(df_anime, 'Naruto', 'anime_id', 'name')
for ten, ma_tran in model_anime.items():
    print('Mô hình:', ten)
    diem = cosine_similarity(ma_tran[vi_tri], ma_tran).ravel()
    display(lay_top(df_anime, diem, bo_qua=[vi_tri])[['name', 'genre', 'score']])
print('Overlap trung bình:', trung_anime['overlap_at_10'].mean())
ket_qua_so_sanh['Anime'] = toc_do_anime.to_dict('records')
'''

CODE[5] = r'''
def recommend_by_genres(favorite_genres, top_n=10, excluded_genres=None):
    """Khuyến nghị từ nhiều thể loại và loại các thể loại không thích."""
    the_loai = [lam_sach_chuoi(ten) for ten in favorite_genres]
    truy_van = tfidf_anime.transform([ghep_nhan(the_loai)])
    diem = cosine_similarity(truy_van, vector_anime).ravel()
    dieu_kien = pd.Series(True, index=df_anime.index)
    if excluded_genres:
        can_loai = set(lam_sach_chuoi(ten) for ten in excluded_genres)
        dieu_kien = ~df_anime['genres'].map(lambda ds: bool(set(ds) & can_loai))
    return lay_top(df_anime, diem, top_n, dieu_kien=dieu_kien)

the_loai_thich = ['Action', 'Adventure', 'Fantasy']
cac_truong_hop = [
    ('ban_dau', the_loai_thich, []),
    ('them_romance', the_loai_thich + ['Romance'], []),
    ('bo_fantasy', ['Action', 'Adventure'], []),
    ('khong_horror', the_loai_thich, ['Horror'])]
top_the_loai = {}
for ten, yeu_thich, khong_thich in cac_truong_hop:
    top = recommend_by_genres(yeu_thich, excluded_genres=khong_thich)
    top_the_loai[ten] = top
    print('Trường hợp:', ten)
    hien_thi('anime_05_' + ten, top[['name', 'genre', 'score']])
display(pd.DataFrame([{'Trường hợp': ten, **do_trung(top_the_loai['ban_dau']['anime_id'], top['anime_id'])}
                      for ten, top in top_the_loai.items()]))
'''

CODE[6] = r'''
def nhom_so_tap(so_tap):
    if pd.isna(so_tap):
        return 'unknown_length'
    if so_tap <= 12:
        return 'short'
    if so_tap <= 50:
        return 'medium_length'
    return 'long'

def nhom_diem(diem):
    if pd.isna(diem):
        return 'unknown_rating'
    if diem < 6:
        return 'low_rating'
    if diem < 8:
        return 'medium_rating'
    return 'high_rating'

# Phân nhóm độ phổ biến bằng phân vị 25% và 75%
q25, q75 = df_anime['members'].quantile([.25, .75])
def nhom_pho_bien(so_thanh_vien):
    if so_thanh_vien <= q25:
        return 'niche'
    if so_thanh_vien <= q75:
        return 'moderately_popular'
    return 'popular'

df_anime['episode_band'] = df_anime['episodes'].map(nhom_so_tap)
df_anime['rating_band'] = df_anime['rating'].map(nhom_diem)
df_anime['member_band'] = df_anime['members'].map(nhom_pho_bien)
df_anime['metadata_soup'] = (df_anime['genre_text'] + ' type_' + df_anime['type'].str.lower()
    + ' ' + df_anime['episode_band'] + ' ' + df_anime['rating_band'] + ' ' + df_anime['member_band'])
print('Ngưỡng độ phổ biến Q25 và Q75:', q25, q75)
hien_thi('anime_06_metadata', df_anime[['name', 'episodes', 'rating', 'members', 'metadata_soup']].head(15))
'''

CODE[7] = r'''
# Biểu diễn metadata bằng CountVectorizer
count_anime = CountVectorizer(dtype=np.float32)
vector_metadata_anime = count_anime.fit_transform(df_anime['metadata_soup'])

def recommend_anime_metadata(anime_name, top_n=10):
    vi_tri = tim_vi_tri(df_anime, anime_name, 'anime_id', 'name')
    diem = cosine_similarity(vector_metadata_anime[vi_tri], vector_metadata_anime).ravel()
    return lay_top(df_anime, diem, top_n, bo_qua=[vi_tri])

top_genre = recommend_by_genre('Naruto')
top_metadata = recommend_anime_metadata('Naruto')
for ten, top in [('genre', top_genre), ('metadata', top_metadata)]:
    print('Cách khuyến nghị:', ten)
    hien_thi('anime_07_' + ten, top[['name', 'genre', 'type', 'episodes', 'rating', 'score']])
display(pd.DataFrame([do_trung(top_genre['anime_id'], top_metadata['anime_id'])]))
'''

CODE[8] = r'''
def recommend_anime_so_tap(favorite_genres, min_episodes=1, max_episodes=None, anime_type='TV', top_n=10):
    """Xếp hạng theo thể loại trong các anime đúng loại và số tập yêu cầu."""
    the_loai = [lam_sach_chuoi(ten) for ten in favorite_genres]
    truy_van = tfidf_anime.transform([ghep_nhan(the_loai)])
    diem = cosine_similarity(truy_van, vector_anime).ravel()
    dieu_kien = (df_anime['type'] == anime_type) & (df_anime['episodes'] >= min_episodes)
    if max_episodes is not None:
        dieu_kien = dieu_kien & (df_anime['episodes'] <= max_episodes)
    return lay_top(df_anime, diem, top_n, dieu_kien=dieu_kien)

anime_ngan = recommend_anime_so_tap(the_loai_thich, max_episodes=12)
anime_dai = recommend_anime_so_tap(the_loai_thich, min_episodes=50)
for ten, top in [('ngan', anime_ngan), ('dai', anime_dai)]:
    hien_thi('anime_08_' + ten, top[['name', 'genre', 'type', 'episodes', 'score']])
assert anime_ngan['episodes'].le(12).all()
assert anime_dai['episodes'].ge(50).all()
'''

CODE[9] = r'''
# Bảng tra giúp lấy đúng vị trí vector từ mã anime
id_sang_vi_tri = pd.Series(df_anime.index, index=df_anime['anime_id'])

def tao_ho_so(user_id, cach='weighted', chi_diem_cao=True):
    """Lấy trung bình vector anime theo trọng số điểm của người dùng."""
    lich_su = df_rating[df_rating['user_id'] == user_id]
    if lich_su.empty:
        raise ValueError('Người dùng chưa có đánh giá hợp lệ.')
    diem_trung_binh = lich_su['rating'].mean()
    if chi_diem_cao:
        lich_su = lich_su[lich_su['rating'] >= 8]
    if lich_su.empty:
        raise ValueError('Chưa có điểm từ 8 trở lên; hãy dùng khuyến nghị theo thể loại.')
    vi_tri = id_sang_vi_tri.loc[lich_su['anime_id']].to_numpy()
    if cach == 'unweighted':
        trong_so = np.ones(len(lich_su))
    elif cach == 'centered':
        trong_so = lich_su['rating'].to_numpy(dtype=float) - diem_trung_binh
    else:
        trong_so = lich_su['rating'].to_numpy(dtype=float) / 10
    tong_trong_so = np.abs(trong_so).sum()
    if tong_trong_so == 0:
        raise ValueError('Hồ sơ bằng 0; hãy chọn trung bình không trọng số.')
    ho_so = sparse.csr_matrix(trong_so.reshape(1, -1)) @ vector_anime[vi_tri]
    return ho_so / tong_trong_so

def recommend_for_user(user_id, top_n=10, cach='weighted', chi_diem_cao=True):
    ho_so = tao_ho_so(user_id, cach, chi_diem_cao)
    diem = cosine_similarity(ho_so, vector_anime).ravel()
    da_xem = df_da_xem.loc[df_da_xem['user_id'] == user_id, 'anime_id']
    bo_qua = df_anime.index[df_anime['anime_id'].isin(da_xem)]
    return lay_top(df_anime, diem, top_n, bo_qua=bo_qua)

# Chọn ba user có lượng lịch sử yêu thích khác nhau
so_luot_thich = df_rating[df_rating['rating'] >= 8].groupby('user_id').size().sort_values()
user_du_diem = so_luot_thich[so_luot_thich >= 5]
anime_users = [int(user_du_diem.index[int((len(user_du_diem)-1)*q)]) for q in [.1, .5, .9]]
for user_id in anime_users:
    ho_so = tao_ho_so(user_id)
    bang_ho_so = pd.DataFrame({'Thể loại': tfidf_anime.get_feature_names_out(),
                              'Trọng số': ho_so.toarray().ravel()})
    print('Người dùng:', user_id, '— số đánh giá >= 8:', so_luot_thich.loc[user_id])
    display(bang_ho_so.sort_values('Trọng số', ascending=False).head(10))
    top = recommend_for_user(user_id)
    hien_thi('anime_09_user_' + str(user_id), top[['anime_id', 'name', 'genre', 'score']])
    da_xem = df_da_xem.loc[df_da_xem['user_id'] == user_id, 'anime_id']
    assert not set(da_xem) & set(top['anime_id'])
'''

CODE[10] = r'''
# Dùng cùng toàn bộ lịch sử để so sánh công bằng ba cách gán trọng số
user_thu_nghiem = anime_users[1]
top_trong_so = {}
for cach in ['unweighted', 'weighted', 'centered']:
    top = recommend_for_user(user_thu_nghiem, cach=cach, chi_diem_cao=False)
    top_trong_so[cach] = top
    print('Cách tạo hồ sơ:', cach)
    hien_thi('anime_10_' + cach, top[['name', 'genre', 'score']])
display(pd.DataFrame([{'Phương pháp': cach, **do_trung(top_trong_so['unweighted']['anime_id'], top['anime_id'])}
                      for cach, top in top_trong_so.items()]))
display(df_rating[df_rating['user_id'] == user_thu_nghiem]['rating'].value_counts().sort_index())
'''

CODE[11] = r'''
def do_da_dang(top):
    """Trung bình khoảng cách Jaccard của các cặp thể loại trong danh sách."""
    cac_the_loai = [set(ds) for ds in top['genres']]
    cac_khoang_cach = []
    for i in range(len(cac_the_loai)):
        for j in range(i+1, len(cac_the_loai)):
            a, b = cac_the_loai[i], cac_the_loai[j]
            cac_khoang_cach.append(1 - len(a & b) / max(1, len(a | b)))
    return np.mean(cac_khoang_cach) if cac_khoang_cach else 0.

# Phân cụm những anime được user đánh giá cao
lich_su_thich = df_rating[(df_rating['user_id'] == user_thu_nghiem) & (df_rating['rating'] >= 8)]
vi_tri_thich = id_sang_vi_tri.loc[lich_su_thich['anime_id']].to_numpy()
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(vector_anime[vi_tri_thich])
da_xem = df_da_xem.loc[df_da_xem['user_id'] == user_thu_nghiem, 'anime_id']
bo_qua = df_anime.index[df_anime['anime_id'].isin(da_xem)].tolist()
top_tung_cum = []
for cum in range(2):
    tam_cum = kmeans.cluster_centers_[cum].reshape(1, -1)
    diem = cosine_similarity(tam_cum, vector_anime).ravel()
    top = lay_top(df_anime, diem, top_n=5, bo_qua=bo_qua)
    top['cluster'] = cum
    top_tung_cum.append(top)
    bo_qua.extend(top.index.tolist())
    cac_tu = np.argsort(-tam_cum.ravel())[:5]
    print('Cụm', cum, ':', tfidf_anime.get_feature_names_out()[cac_tu].tolist(),
          '— số anime đã thích:', int((kmeans.labels_ == cum).sum()))
top_nhieu_so_thich = pd.concat(top_tung_cum)
top_mot_so_thich = recommend_for_user(user_thu_nghiem)
hien_thi('anime_11_nhieu_cum', top_nhieu_so_thich[['name', 'genre', 'cluster', 'score']])
hien_thi('anime_11_mot_ho_so', top_mot_so_thich[['name', 'genre', 'score']])
display(pd.DataFrame({'Cách làm': ['Một hồ sơ', 'Hai cụm sở thích'],
                      'Độ đa dạng': [do_da_dang(top_mot_so_thich), do_da_dang(top_nhieu_so_thich)]}))
'''

CODE[12] = r'''
def recommend_cold_start(favorite_genres, feedback=None, top_n=10):
    """Khởi tạo từ thể loại rồi cập nhật bằng 3–5 phản hồi mới."""
    the_loai = [lam_sach_chuoi(ten) for ten in favorite_genres]
    ho_so = tfidf_anime.transform([ghep_nhan(the_loai)])
    bo_qua = []
    if feedback is not None:
        if not 3 <= len(feedback) <= 5:
            raise ValueError('Cần từ 3 đến 5 phản hồi.')
        cac_ma = [ma for ma, diem in feedback]
        cac_diem = np.array([diem for ma, diem in feedback], dtype=float)
        if not np.all((cac_diem >= 1) & (cac_diem <= 10)):
            raise ValueError('Điểm phản hồi phải từ 1 đến 10.')
        bo_qua = id_sang_vi_tri.loc[cac_ma].tolist()
        trong_so = (cac_diem - 5.5) / 4.5
        ho_so_moi = sparse.csr_matrix(trong_so.reshape(1, -1)) @ vector_anime[bo_qua]
        ho_so_moi = ho_so_moi / max(np.abs(trong_so).sum(), 1e-9)
        ho_so = .5 * ho_so + .5 * ho_so_moi
    diem = cosine_similarity(ho_so, vector_anime).ravel()
    # Người dùng ban đầu chọn TV và từ 1 đến 50 tập
    dieu_kien = (df_anime['type'] == 'TV') & df_anime['episodes'].between(1, 50)
    return lay_top(df_anime, diem, top_n, bo_qua=bo_qua, dieu_kien=dieu_kien)

# Đây là phản hồi mô phỏng, không sửa bảng rating gốc
phan_hoi_mo_phong = [(20, 9), (1735, 8), (1535, 4)]
top_truoc = recommend_cold_start(the_loai_thich)
top_sau = recommend_cold_start(the_loai_thich, feedback=phan_hoi_mo_phong)
display(pd.DataFrame(phan_hoi_mo_phong, columns=['anime_id', 'Điểm mô phỏng']))
hien_thi('anime_12_truoc', top_truoc[['anime_id', 'name', 'type', 'episodes', 'score']])
hien_thi('anime_12_sau', top_sau[['anime_id', 'name', 'type', 'episodes', 'score']])
display(pd.DataFrame([do_trung(top_truoc['anime_id'], top_sau['anime_id'])]))
assert not {ma for ma, diem in phan_hoi_mo_phong} & set(top_sau['anime_id'])
'''
