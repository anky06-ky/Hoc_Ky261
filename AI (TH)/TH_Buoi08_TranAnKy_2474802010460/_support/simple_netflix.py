"""Code Netflix theo từng bài, có chú thích tiếng Việt."""

CODE = {}
CODE[1] = r'''
# Xem dữ liệu trước khi làm sạch
df_netflix = pd.read_csv(DATA / 'netflix_titles.csv', dtype={'show_id': str})
display(df_netflix.head(10))
display(df_netflix['type'].value_counts().to_frame('Số lượng'))
display(df_netflix.isna().sum().to_frame('Ô thiếu trước xử lý'))
print('Trùng show_id:', df_netflix.duplicated('show_id').sum())
print('Trùng title:', df_netflix['title'].map(lam_sach_chuoi).duplicated().sum())

# Chỉ xóa ID trùng; hai nội dung khác nhau vẫn có thể trùng tên
df_netflix = df_netflix.drop_duplicates('show_id', keep='last').reset_index(drop=True)
for cot in ['title', 'director', 'cast', 'country', 'rating', 'listed_in', 'description']:
    df_netflix[cot] = df_netflix[cot].fillna('').map(lambda x: html.unescape(str(x)).strip())
df_netflix['rating'] = df_netflix['rating'].replace('', 'Unknown')
df_netflix['date_added'] = pd.to_datetime(df_netflix['date_added'].str.strip(), errors='coerce', format='mixed')

# Giữ riêng tên gốc để hiển thị và cột chuẩn hóa để tính toán
for cot in ['title', 'listed_in', 'description']:
    df_netflix[cot + '_clean'] = df_netflix[cot].map(lam_sach_chuoi)
for cot in ['director', 'cast', 'country', 'listed_in']:
    df_netflix[cot + '_list'] = df_netflix[cot].map(tach_danh_sach)
display(df_netflix.isna().sum().to_frame('Ô thiếu sau xử lý'))
hien_thi('netflix_01_sau_xu_ly', df_netflix.head(10))
assert df_netflix['show_id'].is_unique
'''

CODE[2] = r'''
# Đếm số từ trong mô tả và so sánh hai loại nội dung
df_netflix['word_count'] = df_netflix['description_clean'].str.split().str.len()
tan_suat_netflix = dem_tu(df_netflix['description_clean'])
hien_thi('netflix_02_tu_pho_bien', pd.DataFrame(tan_suat_netflix.most_common(20), columns=['Từ', 'Số lần']))
hien_thi('netflix_02_do_dai', df_netflix.groupby('type')['word_count'].agg(['count', 'mean', 'median']).reset_index())

# Dùng chung khoảng chia để so sánh histogram công bằng
plt.figure(figsize=(9, 5))
cac_moc = np.arange(0, df_netflix['word_count'].max()+3, 2)
for loai in ['Movie', 'TV Show']:
    do_dai = df_netflix.loc[df_netflix['type'] == loai, 'word_count']
    plt.hist(do_dai, bins=cac_moc, alpha=.6, label=loai)
plt.title('Phân bố độ dài mô tả Netflix')
plt.xlabel('Số từ trong mô tả')
plt.ylabel('Số nội dung')
plt.legend(title='Loại nội dung')
luu_hinh('netflix_description_lengths')

# Tạo Word Cloud từ tần suất sau khi bỏ stop words
wordcloud = WordCloud(width=1000, height=450, background_color='white', random_state=42)
wordcloud.generate_from_frequencies(tan_suat_netflix)
plt.figure(figsize=(11, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.title('Các từ phổ biến trong mô tả Netflix')
plt.axis('off')
luu_hinh('netflix_wordcloud')
'''

CODE[3] = r'''
# Học hai cách biểu diễn: một từ và tối đa hai từ liên tiếp
vector_netflix = {}
tfidf_netflix = {}
thoi_gian_ngram = []
for so_tu in [1, 2]:
    bat_dau = perf_counter()
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, so_tu), dtype=np.float32)
    ma_tran = tfidf.fit_transform(df_netflix['description_clean'])
    tfidf_netflix[so_tu] = tfidf
    vector_netflix[so_tu] = ma_tran
    thoi_gian_ngram.append({'ngram': str((1, so_tu)), 'Số đặc trưng': ma_tran.shape[1],
                           'Giây tạo vector': perf_counter()-bat_dau})

def recommend_by_description(title, top_n=10, so_tu=1):
    """Khuyến nghị Netflix bằng mô tả của phim đầu vào."""
    vi_tri = tim_vi_tri(df_netflix, title, 'show_id', 'title')
    ma_tran = vector_netflix[so_tu]
    diem = cosine_similarity(ma_tran[vi_tri], ma_tran).ravel()
    return lay_top(df_netflix, diem, top_n, bo_qua=[vi_tri])

# Đặt thêm tên riêng để không nhầm với hàm cùng tên ở phần Myntra
recommend_netflix_by_description = recommend_by_description
netflix_source = df_netflix.loc[df_netflix['description_clean'].str.contains('space'), 'show_id'].iloc[0]
print('Phim đầu vào:', df_netflix.loc[df_netflix['show_id'] == netflix_source, 'title'].iloc[0])
for so_tu in [1, 2]:
    hien_thi('netflix_03_ngram_' + str(so_tu),
             recommend_netflix_by_description(netflix_source, so_tu=so_tu)[['title', 'listed_in', 'score']])
display(pd.DataFrame(thoi_gian_ngram))
'''

CODE[4] = r'''
# So sánh Count và TF-IDF trên cùng cột mô tả
model_netflix, toc_do_netflix, trung_netflix = so_sanh_hai_vector(
    df_netflix, df_netflix['description_clean'], 'show_id')
hien_thi('netflix_04_thoi_gian', toc_do_netflix)
hien_thi('netflix_04_do_trung', trung_netflix)
vi_tri = tim_vi_tri(df_netflix, netflix_source, 'show_id', 'title')
for ten, ma_tran in model_netflix.items():
    print('Mô hình:', ten)
    diem = cosine_similarity(ma_tran[vi_tri], ma_tran).ravel()
    display(lay_top(df_netflix, diem, bo_qua=[vi_tri])[['title', 'listed_in', 'score']])
print('Overlap trung bình:', trung_netflix['overlap_at_10'].mean())
ket_qua_so_sanh['Netflix'] = toc_do_netflix.to_dict('records')
'''

CODE[5] = r'''
def recommend_by_query(query, top_n=10):
    """Đổi mô tả mong muốn thành vector bằng từ vựng đã học."""
    truy_van = tfidf_netflix[1].transform([lam_sach_chuoi(query)])
    diem = cosine_similarity(truy_van, vector_netflix[1]).ravel()
    return lay_top(df_netflix, diem, top_n)

recommend_netflix_by_query = recommend_by_query
cau_hoi_netflix = [
    'A science fiction movie about space exploration and artificial intelligence',
    'A romantic comedy about friendship love and marriage',
    'A detective investigating a mysterious murder and crime',
    'A documentary about wildlife nature and the ocean',
    'A family adventure about children magic and fantasy']
for i, cau_hoi in enumerate(cau_hoi_netflix, 1):
    print('Nhu cầu:', cau_hoi)
    hien_thi('netflix_05_truy_van_' + str(i),
             recommend_netflix_by_query(cau_hoi)[['title', 'listed_in', 'description', 'score']])
'''

CODE[6] = r'''
def tinh_jaccard(ma_tran, vi_tri):
    """Jaccard bằng số nhãn chung chia cho số nhãn trong hợp."""
    giao = (ma_tran @ ma_tran[vi_tri].T).toarray().ravel()
    so_nhan = np.asarray(ma_tran.sum(axis=1)).ravel()
    hop = so_nhan + so_nhan[vi_tri] - giao
    return np.divide(giao, hop, out=np.zeros_like(giao), where=hop > 0)

# Mỗi thể loại là một cột nhị phân, không tách nhỏ tên thể loại
mlb_genre = MultiLabelBinarizer(sparse_output=True)
vector_genre_netflix = mlb_genre.fit_transform(df_netflix['listed_in_list']).astype(np.float32)
tfidf_genre_netflix = TfidfVectorizer(dtype=np.float32)
vector_genre_tfidf = tfidf_genre_netflix.fit_transform(df_netflix['listed_in_list'].map(ghep_nhan))

def recommend_netflix_by_genre(title, top_n=10, cach='jaccard'):
    vi_tri = tim_vi_tri(df_netflix, title, 'show_id', 'title')
    if cach == 'jaccard':
        diem = tinh_jaccard(vector_genre_netflix, vi_tri)
    else:
        diem = cosine_similarity(vector_genre_tfidf[vi_tri], vector_genre_tfidf).ravel()
    return lay_top(df_netflix, diem, top_n, bo_qua=[vi_tri])

top_jaccard = recommend_netflix_by_genre(netflix_source)
top_tfidf = recommend_netflix_by_genre(netflix_source, cach='tfidf')
hien_thi('netflix_06_jaccard', top_jaccard[['title', 'listed_in', 'score']])
hien_thi('netflix_06_tfidf', top_tfidf[['title', 'listed_in', 'score']])
display(pd.DataFrame([do_trung(top_jaccard['show_id'], top_tfidf['show_id'])]))
'''

CODE[7] = r'''
# Danh sách đã giữ thứ tự nên [:3] lấy đúng ba diễn viên đầu tiên
mlb_cast = MultiLabelBinarizer(sparse_output=True)
vector_cast_day_du = mlb_cast.fit_transform(df_netflix['cast_list']).astype(np.float32)
vector_cast_ba_nguoi = mlb_cast.transform(df_netflix['cast_list'].map(lambda ds: ds[:3])).astype(np.float32)

def recommend_by_cast(title, top_n=10, chi_ba_nguoi=False):
    vi_tri = tim_vi_tri(df_netflix, title, 'show_id', 'title')
    ma_tran = vector_cast_ba_nguoi if chi_ba_nguoi else vector_cast_day_du
    diem = cosine_similarity(ma_tran[vi_tri], ma_tran).ravel()
    return lay_top(df_netflix, diem, top_n, bo_qua=[vi_tri])

du_dien_vien = df_netflix['cast_list'].map(len) >= 4
co_dao_dien = df_netflix['director_list'].map(len) > 0
people_source = df_netflix.loc[du_dien_vien & co_dao_dien, 'show_id'].iloc[0]
top_ba = recommend_by_cast(people_source, chi_ba_nguoi=True)
top_du = recommend_by_cast(people_source)
hien_thi('netflix_07_ba_dien_vien', top_ba[['title', 'cast', 'score']])
hien_thi('netflix_07_day_du', top_du[['title', 'cast', 'score']])
display(pd.DataFrame([do_trung(top_ba['show_id'], top_du['show_id'])]))
'''

CODE[8] = r'''
# Mỗi tên đạo diễn được giữ thành một nhãn đầy đủ
count_dao_dien = CountVectorizer(dtype=np.float32)
vector_dao_dien = count_dao_dien.fit_transform(df_netflix['director_list'].map(ghep_nhan))

def recommend_netflix_people(title, top_n=10, trong_so_dao_dien=.7):
    vi_tri = tim_vi_tri(df_netflix, title, 'show_id', 'title')
    diem_dao_dien = cosine_similarity(vector_dao_dien[vi_tri], vector_dao_dien).ravel()
    diem_dien_vien = cosine_similarity(vector_cast_day_du[vi_tri], vector_cast_day_du).ravel()
    diem = trong_so_dao_dien * diem_dao_dien + (1-trong_so_dao_dien) * diem_dien_vien
    return lay_top(df_netflix, diem, top_n, bo_qua=[vi_tri])

for ten, trong_so in [('dao_dien', 1.), ('dien_vien', 0.), ('ket_hop', .7)]:
    hien_thi('netflix_08_' + ten,
             recommend_netflix_people(people_source, trong_so_dao_dien=trong_so)[['title', 'director', 'cast', 'score']])
print('Số phim thiếu đạo diễn:', (df_netflix['director_list'].map(len) == 0).sum())
phim_thieu_dao_dien = df_netflix.loc[df_netflix['director_list'].map(len) == 0, 'show_id'].iloc[0]
print('Số kết quả chỉ dùng đạo diễn khi đầu vào thiếu đạo diễn:',
      len(recommend_netflix_people(phim_thieu_dao_dien, trong_so_dao_dien=1.)))
'''

CODE[9] = r'''
df_netflix['decade'] = df_netflix['release_year'] // 10 * 10
count_quoc_gia = CountVectorizer(dtype=np.float32)
vector_quoc_gia = count_quoc_gia.fit_transform(df_netflix['country_list'].map(ghep_nhan))

def recommend_netflix_country_year(title, top_n=10, trong_so_nam=.3):
    vi_tri = tim_vi_tri(df_netflix, title, 'show_id', 'title')
    diem_quoc_gia = cosine_similarity(vector_quoc_gia[vi_tri], vector_quoc_gia).ravel()
    chenh_nam = abs(df_netflix['release_year'] - df_netflix.loc[vi_tri, 'release_year'])
    diem_nam = np.exp(-chenh_nam / 10)
    diem = (1-trong_so_nam) * diem_quoc_gia + trong_so_nam * diem_nam
    return lay_top(df_netflix, diem, top_n, bo_qua=[vi_tri], dieu_kien=diem_quoc_gia > 0)

country_source = df_netflix.loc[df_netflix['country_list'].map(len) > 0, 'show_id'].iloc[0]
for ten, trong_so in [('chi_quoc_gia', 0.), ('them_nam', .3)]:
    hien_thi('netflix_09_' + ten,
             recommend_netflix_country_year(country_source, trong_so_nam=trong_so)[['title', 'country', 'release_year', 'decade', 'score']])
'''

CODE[10] = r'''
def tao_soup_netflix(dong):
    """Thêm tiền tố để phân biệt đạo diễn, diễn viên, quốc gia và thể loại."""
    cac_tu = []
    for cot, tien_to in [('director_list', 'director_'), ('cast_list', 'cast_'),
                         ('country_list', 'country_'), ('listed_in_list', 'genre_')]:
        for nhan in dong[cot]:
            cac_tu.append(tien_to + nhan.replace(' ', '_'))
    cac_tu.append('type_' + dong['type'].replace(' ', '_').lower())
    return ' '.join(cac_tu)

df_netflix['metadata_soup'] = df_netflix.apply(tao_soup_netflix, axis=1)
count_metadata_netflix = CountVectorizer(dtype=np.float32)
vector_metadata_netflix = count_metadata_netflix.fit_transform(df_netflix['metadata_soup'])

def recommend_netflix_by_metadata(title, top_n=10):
    vi_tri = tim_vi_tri(df_netflix, title, 'show_id', 'title')
    diem = cosine_similarity(vector_metadata_netflix[vi_tri], vector_metadata_netflix).ravel()
    return lay_top(df_netflix, diem, top_n, bo_qua=[vi_tri])

display(df_netflix[['title', 'metadata_soup']].head())
top_netflix_metadata = recommend_netflix_by_metadata(netflix_source)
top_netflix_description = recommend_netflix_by_description(netflix_source)
hien_thi('netflix_10_metadata', top_netflix_metadata[['title', 'director', 'listed_in', 'score']])
hien_thi('netflix_10_description', top_netflix_description[['title', 'description', 'score']])
display(pd.DataFrame([do_trung(top_netflix_metadata['show_id'], top_netflix_description['show_id'])]))
'''

CODE[11] = r'''
def recommend_with_filters(preferences, top_n=10, soft=False):
    """Lọc điều kiện cứng hoặc cộng điểm theo tỷ lệ điều kiện đáp ứng."""
    dieu_kien = {}
    for ten, cot in [('genres', 'listed_in_list'), ('countries', 'country_list')]:
        if preferences.get(ten):
            cac_nhan = set(lam_sach_chuoi(x) for x in preferences[ten])
            dieu_kien[ten] = df_netflix[cot].map(lambda ds: bool(set(ds) & cac_nhan))
    if preferences.get('year_range'):
        dieu_kien['year'] = df_netflix['release_year'].between(*preferences['year_range'])
    for ten in ['type', 'rating']:
        if preferences.get(ten):
            dieu_kien[ten] = df_netflix[ten] == preferences[ten]
    truy_van = preferences.get('query', ' '.join(preferences.get('genres', [])))
    vector = tfidf_netflix[1].transform([lam_sach_chuoi(truy_van)])
    diem_noi_dung = cosine_similarity(vector, vector_netflix[1]).ravel()
    if not truy_van.strip():
        diem_noi_dung = np.ones(len(df_netflix))
    bang_loc = pd.DataFrame(dieu_kien, index=df_netflix.index)
    ty_le_dat = bang_loc.mean(axis=1) if dieu_kien else pd.Series(1., index=df_netflix.index)
    if soft:
        diem = .7 * diem_noi_dung + .3 * ty_le_dat
        top = lay_top(df_netflix, diem, top_n)
    else:
        top = lay_top(df_netflix, diem_noi_dung, top_n, dieu_kien=bang_loc.all(axis=1))
    top['matched_fraction'] = ty_le_dat.loc[top.index]
    top['explanation'] = ['; '.join(ten + (': đạt' if cot.loc[i] else ': nới lỏng')
                                   for ten, cot in dieu_kien.items()) for i in top.index]
    return top

recommend_netflix_with_filters = recommend_with_filters
netflix_preferences = {'genres': ['comedies'], 'countries': ['united states'],
    'year_range': (2000, 2020), 'type': 'Movie', 'rating': 'TV-PG', 'query': 'family adventure'}
for ten, soft in [('hard', False), ('soft', True)]:
    hien_thi('netflix_11_' + ten, recommend_netflix_with_filters(netflix_preferences, soft=soft)[
        ['title', 'type', 'rating', 'release_year', 'score', 'matched_fraction', 'explanation']])
khong_ton_tai = {'countries': ['not a real country'], 'query': 'family adventure'}
print('Số kết quả khi điều kiện cứng không tồn tại:', len(recommend_netflix_with_filters(khong_ton_tai)))
'''

CODE[12] = r'''
# Cột duration có hai đơn vị khác nhau nên phải tách riêng
so_thoi_luong = pd.to_numeric(df_netflix['duration'].str.extract(r'(\d+)', expand=False), errors='coerce')
df_netflix['minutes'] = so_thoi_luong.where(df_netflix['type'] == 'Movie')
df_netflix['seasons'] = so_thoi_luong.where(df_netflix['type'] == 'TV Show')
df_netflix['duration_band'] = np.where(df_netflix['type'] == 'Movie',
    np.where(df_netflix['minutes'] <= 90, 'short_movie', np.where(df_netflix['minutes'] <= 120, 'medium_movie', 'long_movie')),
    np.where(df_netflix['seasons'] <= 1, 'one_season', np.where(df_netflix['seasons'] <= 3, 'few_seasons', 'many_seasons')))

def recommend_netflix_duration(title, min_duration=None, max_duration=None, top_n=10):
    vi_tri = tim_vi_tri(df_netflix, title, 'show_id', 'title')
    loai = df_netflix.loc[vi_tri, 'type']
    cot = 'minutes' if loai == 'Movie' else 'seasons'
    don_vi = 30 if loai == 'Movie' else 1
    dieu_kien = (df_netflix['type'] == loai) & df_netflix[cot].notna()
    if min_duration is not None:
        dieu_kien = dieu_kien & (df_netflix[cot] >= min_duration)
    if max_duration is not None:
        dieu_kien = dieu_kien & (df_netflix[cot] <= max_duration)
    diem_noi_dung = cosine_similarity(vector_netflix[1][vi_tri], vector_netflix[1]).ravel()
    diem_thoi_luong = np.exp(-abs(df_netflix[cot] - df_netflix.loc[vi_tri, cot]) / don_vi)
    diem = .8 * diem_noi_dung + .2 * diem_thoi_luong
    return lay_top(df_netflix, diem, top_n, bo_qua=[vi_tri], dieu_kien=dieu_kien)

phim_movie = df_netflix.loc[df_netflix['type'] == 'Movie', 'show_id'].iloc[0]
phim_tv = df_netflix.loc[df_netflix['type'] == 'TV Show', 'show_id'].iloc[0]
for ten, phim, toi_thieu, toi_da in [('movie_ngan', phim_movie, None, 90), ('movie_dai', phim_movie, 120, None),
                                    ('tv_ngan', phim_tv, None, 1), ('tv_dai', phim_tv, 3, None)]:
    hien_thi('netflix_12_' + ten, recommend_netflix_duration(phim, toi_thieu, toi_da)[
        ['title', 'type', 'duration', 'minutes', 'seasons', 'duration_band', 'score']])
'''

CODE[13] = r'''
def recommend_from_favorites(favorite_titles, top_n=10, cach='mean'):
    """Gộp sở thích bằng vector trung bình hoặc điểm giống lớn nhất."""
    cac_vi_tri = [tim_vi_tri(df_netflix, ten, 'show_id', 'title') for ten in favorite_titles]
    cac_vi_tri = list(dict.fromkeys(cac_vi_tri))
    if not cac_vi_tri:
        raise ValueError('Hãy chọn ít nhất một phim yêu thích.')
    if cach == 'mean':
        ho_so = sparse.csr_matrix(vector_netflix[1][cac_vi_tri].mean(axis=0))
        diem = cosine_similarity(ho_so, vector_netflix[1]).ravel()
    else:
        cac_diem = cosine_similarity(vector_netflix[1][cac_vi_tri], vector_netflix[1])
        diem = cac_diem.max(axis=0)
    return lay_top(df_netflix, diem, top_n, bo_qua=cac_vi_tri)

recommend_netflix_from_favorites = recommend_from_favorites
netflix_favorites = [recommend_netflix_by_query(cau, 1)['show_id'].iloc[0] for cau in cau_hoi_netflix[:3]]
display(df_netflix[df_netflix['show_id'].isin(netflix_favorites)][['title', 'description']])
top_netflix_mean = recommend_netflix_from_favorites(netflix_favorites)
top_netflix_max = recommend_netflix_from_favorites(netflix_favorites, cach='max')
hien_thi('netflix_13_mean', top_netflix_mean[['title', 'listed_in', 'score']])
hien_thi('netflix_13_max', top_netflix_max[['title', 'listed_in', 'score']])
display(pd.DataFrame([do_trung(top_netflix_mean['show_id'], top_netflix_max['show_id'])]))
assert not set(netflix_favorites) & set(top_netflix_mean['show_id'])
'''
