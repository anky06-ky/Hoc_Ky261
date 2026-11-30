"""Code Myntra theo từng bài, ưu tiên thao tác Pandas dễ đọc."""

CODE = {}
CODE[1] = r'''
# Đọc dữ liệu, thống kê thiếu và trùng
df_myntra = pd.read_csv(DATA / 'myntra_products_catalog.csv')
display(df_myntra.head(10))
display(df_myntra.isna().sum().to_frame('Số ô thiếu'))
print('Số ID trùng:', df_myntra.duplicated('ProductID').sum())
df_myntra = df_myntra.drop_duplicates('ProductID', keep='last').reset_index(drop=True)
for cot in ['ProductName', 'ProductBrand', 'Gender', 'Description', 'PrimaryColor']:
    df_myntra[cot] = df_myntra[cot].fillna('').str.strip()
df_myntra['Price (INR)'] = pd.to_numeric(df_myntra['Price (INR)'], errors='coerce')
df_myntra = df_myntra[df_myntra['Price (INR)'] > 0].reset_index(drop=True)
df_myntra['description_clean'] = df_myntra['Description'].map(lam_sach_chuoi)
df_myntra['name_clean'] = df_myntra['ProductName'].map(lam_sach_chuoi)
df_myntra['brand_clean'] = df_myntra['ProductBrand'].map(lam_sach_chuoi)
df_myntra['gender_clean'] = df_myntra['Gender'].map(lam_sach_chuoi)

def lay_mau(chuoi):
    """Nhận diện màu có trong tên hoặc cột màu chính."""
    chuoi = lam_sach_chuoi(chuoi)
    thay_the = {'navy blue': 'blue', 'dark blue': 'blue', 'light blue': 'blue',
                'navy': 'blue', 'grey': 'gray', 'off white': 'white', 'charcoal': 'gray',
                'cream': 'beige', 'burgundy': 'maroon', 'teal': 'green', 'olive': 'green', 'turquoise': 'blue'}
    for cu, moi in thay_the.items():
        chuoi = re.sub(r'\b' + cu + r'\b', moi, chuoi)
    cac_mau = set('black white blue gray red green yellow pink purple orange brown beige maroon gold silver peach mustard lavender mauve rust tan khaki copper bronze magenta rose platinum'.split())
    return sorted(set(chuoi.split()) & cac_mau)

# Màu trong tên bổ sung thông tin khi cột màu chính thiếu
df_myntra['PrimaryColor'] = df_myntra['PrimaryColor'].str.lower()
df_myntra['primary_colors'] = df_myntra['PrimaryColor'].map(lay_mau)
df_myntra['name_colors'] = df_myntra['ProductName'].map(lay_mau)
df_myntra['colors'] = [sorted(set(a) | set(b)) for a, b in zip(df_myntra['primary_colors'], df_myntra['name_colors'])]
df_myntra['color_source'] = np.where(df_myntra['primary_colors'].map(len) > 0, 'primary',
    np.where(df_myntra['name_colors'].map(len) > 0, 'name_inference', 'unknown'))

# Giá ngoại lệ có thể là hàng cao cấp thật, chỉ đánh dấu chứ không xóa
q1, q3 = df_myntra['Price (INR)'].quantile([.25, .75])
iqr = q3 - q1
df_myntra['price_outlier'] = ~df_myntra['Price (INR)'].between(q1-1.5*iqr, q3+1.5*iqr)
for cot in ['ProductBrand', 'Gender', 'PrimaryColor']:
    display(df_myntra[cot].replace('', 'Unknown').value_counts().head(20).to_frame('Số sản phẩm'))
print('Giá ngoại lệ theo IQR:', df_myntra['price_outlier'].sum())
print('Màu được bổ sung từ tên:', (df_myntra['color_source'] == 'name_inference').sum())
print('Sản phẩm vẫn chưa biết màu:', (df_myntra['color_source'] == 'unknown').sum())
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df_myntra['Price (INR)'], bins=40)
axes[0].set(title='Phân bố giá Myntra', xlabel='Giá (INR)', ylabel='Số sản phẩm')
axes[1].boxplot(df_myntra['Price (INR)'], orientation='horizontal')
axes[1].set(title='Giá ngoại lệ theo IQR', xlabel='Giá (INR)', yticks=[])
luu_hinh('myntra_price_distribution')
'''

CODE[2] = r'''
# Độ dài Description theo thương hiệu
df_myntra['word_count'] = df_myntra['description_clean'].str.split().str.len()
do_dai_brand = df_myntra.groupby('ProductBrand')['word_count'].agg(['count', 'mean', 'median'])
hien_thi('myntra_02_do_dai', do_dai_brand[do_dai_brand['count'] >= 10].sort_values('mean', ascending=False).head(20).reset_index())
tan_suat_myntra = dem_tu(df_myntra['name_clean'] + ' ' + df_myntra['description_clean'])
hien_thi('myntra_02_tu_pho_bien', pd.DataFrame(tan_suat_myntra.most_common(30), columns=['Từ', 'Số lần']))

# Các nhóm từ khóa dùng để nhận xét chất liệu, kiểu dáng, màu và loại
nhom_tu = {'Chất liệu': ['cotton', 'leather', 'polyester', 'silk', 'denim'],
           'Kiểu dáng': ['slim', 'casual', 'formal', 'printed', 'solid'],
           'Màu sắc': ['blue', 'black', 'white', 'red', 'green'],
           'Loại': ['shirt', 'shoes', 'dress', 'bag', 'jeans']}
bang_tu_khoa = []
for nhom, cac_tu in nhom_tu.items():
    for tu in cac_tu:
        bang_tu_khoa.append({'Nhóm': nhom, 'Từ': tu, 'Số lần': tan_suat_myntra[tu]})
display(pd.DataFrame(bang_tu_khoa))

plt.figure(figsize=(10, 7))
pd.Series(dict(tan_suat_myntra.most_common(30))).sort_values().plot.barh()
plt.title('30 từ phổ biến trong tên và mô tả Myntra')
plt.xlabel('Số lần xuất hiện')
plt.ylabel('Từ')
luu_hinh('myntra_word_frequency')
wordcloud = WordCloud(width=1000, height=450, background_color='white', random_state=42)
wordcloud.generate_from_frequencies(tan_suat_myntra)
plt.figure(figsize=(11, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.title('Các từ phổ biến của sản phẩm Myntra')
plt.axis('off')
luu_hinh('myntra_wordcloud')
print('Mô tả dưới 10 từ:', (df_myntra['word_count'] < 10).sum())
print('Mô tả chuẩn hóa trùng nhau:', df_myntra['description_clean'].duplicated().sum())
'''

CODE[3] = r'''
# Lưu hai ma trận để so unigram và bigram mà không học lại khi truy vấn
tfidf_myntra, vector_myntra = {}, {}
for so_tu in [1, 2]:
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, so_tu), dtype=np.float32)
    vector_myntra[so_tu] = tfidf.fit_transform(df_myntra['description_clean'])
    tfidf_myntra[so_tu] = tfidf

def recommend_by_description(product_id, top_n=10, so_tu=1):
    """Tìm sản phẩm có Description giống sản phẩm đầu vào."""
    vi_tri = tim_vi_tri(df_myntra, product_id, 'ProductID', 'ProductName')
    ma_tran = vector_myntra[so_tu]
    diem = cosine_similarity(ma_tran[vi_tri], ma_tran).ravel()
    return lay_top(df_myntra, diem, top_n, bo_qua=[vi_tri])

recommend_myntra_by_description = recommend_by_description
san_pham_mau = df_myntra.drop_duplicates('ProductBrand').head(5)['ProductID'].tolist()
for ma in san_pham_mau:
    for so_tu in [1, 2]:
        print('Mã sản phẩm:', ma, '— ngram:', (1, so_tu))
        hien_thi('myntra_03_' + str(ma) + '_' + str(so_tu),
                 recommend_myntra_by_description(ma, so_tu=so_tu)[['ProductID', 'ProductName', 'ProductBrand', 'Price (INR)', 'score']])
myntra_source = san_pham_mau[0]
'''

CODE[4] = r'''
model_myntra, toc_do_myntra, trung_myntra = so_sanh_hai_vector(df_myntra, df_myntra['description_clean'], 'ProductID')
hien_thi('myntra_04_thoi_gian', toc_do_myntra)
hien_thi('myntra_04_do_trung', trung_myntra)
vi_tri = tim_vi_tri(df_myntra, myntra_source, 'ProductID', 'ProductName')
for ten, ma_tran in model_myntra.items():
    print('Mô hình:', ten)
    diem = cosine_similarity(ma_tran[vi_tri], ma_tran).ravel()
    display(lay_top(df_myntra, diem, bo_qua=[vi_tri])[['ProductName', 'Price (INR)', 'score']])

# Xem cụ thể các từ đóng góp nhiều nhất trong vector sản phẩm đầu vào
trong_so = vector_myntra[1][vi_tri].toarray().ravel()
cac_vi_tri = np.argsort(-trong_so)[:15]
bang_tu = pd.DataFrame({'Từ': tfidf_myntra[1].get_feature_names_out()[cac_vi_tri],
                        'Trọng số TF-IDF': trong_so[cac_vi_tri]})
hien_thi('myntra_04_tu_quan_trong', bang_tu)
print('Overlap trung bình:', trung_myntra['overlap_at_10'].mean())
ket_qua_so_sanh['Myntra'] = toc_do_myntra.to_dict('records')
'''

CODE[5] = r'''
def recommend_by_query(query, top_n=10):
    """Tìm sản phẩm từ yêu cầu mô tả bằng văn bản."""
    truy_van = tfidf_myntra[1].transform([lam_sach_chuoi(query)])
    diem = cosine_similarity(truy_van, vector_myntra[1]).ravel()
    return lay_top(df_myntra, diem, top_n)

recommend_myntra_by_query = recommend_by_query
cau_hoi_myntra = ['Blue slim fit casual cotton shirt for men',
    'Black leather formal shoes for men', 'Red floral summer dress for women',
    'Lightweight running sports shoes with cushioning', 'Waterproof travel trolley bag with wheels']
tach_tu = tfidf_myntra[1].build_analyzer()
for i, cau_hoi in enumerate(cau_hoi_myntra, 1):
    print('Yêu cầu:', cau_hoi)
    tu_chua_hoc = set(tach_tu(lam_sach_chuoi(cau_hoi))) - set(tfidf_myntra[1].vocabulary_)
    print('Từ chưa có trong từ vựng:', sorted(tu_chua_hoc))
    hien_thi('myntra_05_truy_van_' + str(i), recommend_myntra_by_query(cau_hoi)[
        ['ProductName', 'ProductBrand', 'Gender', 'Price (INR)', 'score']])
'''

CODE[6] = r'''
# Mỗi thương hiệu là một cột one-hot
onehot_brand = OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float32)
vector_brand = onehot_brand.fit_transform(df_myntra[['brand_clean']])

# Bỏ thương hiệu ra khỏi tên để phép so có/không brand không bị lẫn
ten_khong_brand = []
for ten, brand in zip(df_myntra['name_clean'], df_myntra['brand_clean']):
    ten_khong_brand.append(re.sub(r'\b' + re.escape(brand) + r'\b', ' ', ten))
tfidf_ten = TfidfVectorizer(stop_words='english', dtype=np.float32)
vector_ten = tfidf_ten.fit_transform(ten_khong_brand)

def recommend_by_brand(product_id, top_n=10, dung_brand=True):
    vi_tri = tim_vi_tri(df_myntra, product_id, 'ProductID', 'ProductName')
    diem_ten = cosine_similarity(vector_ten[vi_tri], vector_ten).ravel()
    diem_brand = cosine_similarity(vector_brand[vi_tri], vector_brand).ravel()
    if dung_brand:
        diem = .5 * diem_brand + .5 * diem_ten
        return lay_top(df_myntra, diem, top_n, bo_qua=[vi_tri], dieu_kien=diem_brand > 0)
    return lay_top(df_myntra, diem_ten, top_n, bo_qua=[vi_tri])

vi_tri = tim_vi_tri(df_myntra, myntra_source, 'ProductID', 'ProductName')
diem_brand = cosine_similarity(vector_brand[vi_tri], vector_brand).ravel()
display(lay_top(df_myntra, diem_brand, bo_qua=[vi_tri])[['ProductName', 'ProductBrand', 'score']])
for ten, dung_brand in [('co_brand', True), ('khong_brand', False)]:
    hien_thi('myntra_06_' + ten, recommend_by_brand(myntra_source, dung_brand=dung_brand)[
        ['ProductName', 'ProductBrand', 'score']])
'''

CODE[7] = r'''
# Mỗi sản phẩm có thể có nhiều màu nên dùng MultiLabelBinarizer
mlb_mau = MultiLabelBinarizer(sparse_output=True)
vector_mau = mlb_mau.fit_transform(df_myntra['colors']).astype(np.float32)
vector_mau_chinh = mlb_mau.transform(df_myntra['primary_colors']).astype(np.float32)

def recommend_by_color(product_id, top_n=10, them_mau_ten=True, cach='jaccard'):
    vi_tri = tim_vi_tri(df_myntra, product_id, 'ProductID', 'ProductName')
    ma_tran = vector_mau if them_mau_ten else vector_mau_chinh
    if cach == 'jaccard':
        diem = tinh_jaccard(ma_tran, vi_tri)
    else:
        diem = cosine_similarity(ma_tran[vi_tri], ma_tran).ravel()
    return lay_top(df_myntra, diem, top_n, bo_qua=[vi_tri])

display(df_myntra[['ProductName', 'PrimaryColor', 'colors', 'color_source']].head(10))
for ten, them_ten, cach in [('mau_chinh', False, 'jaccard'), ('them_ten', True, 'jaccard'), ('cosine', True, 'cosine')]:
    hien_thi('myntra_07_' + ten, recommend_by_color(myntra_source, them_mau_ten=them_ten, cach=cach)[
        ['ProductName', 'PrimaryColor', 'colors', 'score']])
display(df_myntra['color_source'].value_counts().to_frame('Số sản phẩm'))
'''

CODE[8] = r'''
def lay_loai_san_pham(ten):
    """Dò từ khóa trong tên; không đoán được thì giữ unknown."""
    ten = lam_sach_chuoi(ten)
    quy_tac = [
        ('kurta_set', r'kurta.*(?:set|churidar)'), ('tshirt', r'\bt\s*shirts?\b'),
        ('shirt', r'\bshirts?\b'), ('jeans', r'\bjeans\b'),
        ('shoes', r'\bshoes?\b|\bsneakers?\b|\bboots?\b|\bloafers?\b|\boxfords?\b|\bslip ons?\b'),
        ('dress', r'\bdress(?:es)?\b|\bgowns?\b'), ('kurta', r'\bkurtas?\b|\bkurtis?\b'),
        ('bag', r'\bbags?\b|\bbackpacks?\b|\btrolley\b|\bhandbags?\b'),
        ('trousers', r'\btrousers?\b|\bchinos?\b|\bpants?\b'),
        ('top', r'\btops?\b|\bblouses?\b|\btunics?\b'),
        ('jacket', r'\bjackets?\b|\bblazers?\b|\bcoats?\b'),
        ('sweater', r'\bsweaters?\b|\bsweatshirts?\b|\bhoodies?\b'),
        ('sandals', r'\bsandals?\b|\bheels?\b|\bflats?\b|\bslippers?\b|\bmules?\b'),
        ('saree', r'\bsarees?\b'), ('watch', r'\bwatch(?:es)?\b'),
        ('shorts', r'\bshorts\b'), ('skirt', r'\bskirts?\b')]
    for loai, mau in quy_tac:
        if re.search(mau, ten):
            return loai
    return 'unknown'

def nhom_gender_phu_hop(gender):
    """Unisex dành cho người lớn, Unisex Kids dành cho trẻ em."""
    cac_nhom = {'men': ['men', 'unisex'], 'women': ['women', 'unisex'],
        'unisex': ['men', 'women', 'unisex'], 'boys': ['boys', 'unisex kids'],
        'girls': ['girls', 'unisex kids'], 'unisex kids': ['boys', 'girls', 'unisex kids']}
    gender = lam_sach_chuoi(gender)
    return cac_nhom.get(gender, [gender])

df_myntra['product_type'] = df_myntra['ProductName'].map(lay_loai_san_pham)
display(df_myntra['Gender'].value_counts().to_frame('Số sản phẩm'))
display(df_myntra['product_type'].value_counts().to_frame('Số sản phẩm'))

def recommend_by_audience(product_id, top_n=10, loc_gender=True):
    vi_tri = tim_vi_tri(df_myntra, product_id, 'ProductID', 'ProductName')
    san_pham = df_myntra.loc[vi_tri]
    dieu_kien = df_myntra['product_type'] == san_pham['product_type']
    if loc_gender:
        dieu_kien = dieu_kien & df_myntra['gender_clean'].isin(nhom_gender_phu_hop(san_pham['gender_clean']))
    diem = cosine_similarity(vector_ten[vi_tri], vector_ten).ravel()
    return lay_top(df_myntra, diem, top_n, bo_qua=[vi_tri], dieu_kien=dieu_kien)

shirt_source = df_myntra.loc[(df_myntra['product_type'] == 'shirt') & (df_myntra['gender_clean'] == 'men'), 'ProductID'].iloc[0]
for ten, loc_gender in [('bat_loc', True), ('tat_loc', False)]:
    hien_thi('myntra_08_' + ten, recommend_by_audience(shirt_source, loc_gender=loc_gender)[
        ['ProductName', 'Gender', 'product_type', 'score']])
'''

CODE[9] = r'''
# Hai cách chuẩn hóa cùng được học từ cột giá gốc
gia = df_myntra[['Price (INR)']]
df_myntra['price_minmax'] = MinMaxScaler().fit_transform(gia).ravel()
df_myntra['price_robust'] = RobustScaler().fit_transform(gia).ravel()
q33, q67 = df_myntra['Price (INR)'].quantile([1/3, 2/3])
df_myntra['price_band'] = pd.cut(df_myntra['Price (INR)'],
    bins=[0, q33, q67, np.inf], labels=['low_price', 'medium_price', 'high_price']).astype(str)
display(df_myntra[['Price (INR)', 'price_minmax', 'price_robust']].describe())
display(df_myntra['price_band'].value_counts())

def recommend_by_price(product_id, tolerance=.2, top_n=10):
    if tolerance < 0:
        raise ValueError('Tỷ lệ chênh lệch không được âm.')
    vi_tri = tim_vi_tri(df_myntra, product_id, 'ProductID', 'ProductName')
    gia_goc = df_myntra.loc[vi_tri, 'Price (INR)']
    chenh_lech = abs(df_myntra['Price (INR)'] - gia_goc) / gia_goc
    diem_gia = np.exp(-chenh_lech / .2)
    diem_noi_dung = cosine_similarity(vector_myntra[1][vi_tri], vector_myntra[1]).ravel()
    diem = .75 * diem_noi_dung + .25 * diem_gia
    top = lay_top(df_myntra, diem, top_n, bo_qua=[vi_tri], dieu_kien=chenh_lech <= tolerance)
    top['price_difference_pct'] = (top['Price (INR)'] - gia_goc) / gia_goc * 100
    return top

for ty_le in [.2, .5]:
    hien_thi('myntra_09_gia_' + str(int(ty_le*100)), recommend_by_price(myntra_source, ty_le)[
        ['ProductName', 'Price (INR)', 'price_difference_pct', 'score']])
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, cot in zip(axes, ['price_minmax', 'price_robust']):
    ax.hist(df_myntra[cot], bins=40)
    ax.set(title=cot, xlabel='Giá sau chuẩn hóa (không đơn vị)', ylabel='Số sản phẩm')
luu_hinh('myntra_price_scaling')
'''

CODE[10] = r'''
def tao_soup_myntra(dong):
    cac_tu = ['brand_' + dong['brand_clean'].replace(' ', '_'),
              'gender_' + dong['gender_clean'].replace(' ', '_'),
              'product_' + dong['product_type'], dong['price_band'], dong['name_clean']]
    for mau in dong['colors']:
        cac_tu.append('color_' + mau)
    return ' '.join(cac_tu)

df_myntra['metadata_soup'] = df_myntra.apply(tao_soup_myntra, axis=1)
count_metadata_myntra = CountVectorizer(dtype=np.float32)
vector_metadata_myntra = count_metadata_myntra.fit_transform(df_myntra['metadata_soup'])

def recommend_myntra_by_metadata(product_id, top_n=10):
    vi_tri = tim_vi_tri(df_myntra, product_id, 'ProductID', 'ProductName')
    diem = cosine_similarity(vector_metadata_myntra[vi_tri], vector_metadata_myntra).ravel()
    return lay_top(df_myntra, diem, top_n, bo_qua=[vi_tri])

print('Ngưỡng nhóm giá:', q33, 'và', q67, 'INR')
display(df_myntra[['ProductName', 'metadata_soup']].head(10))
top_myntra_metadata = recommend_myntra_by_metadata(myntra_source)
top_myntra_description = recommend_myntra_by_description(myntra_source)
hien_thi('myntra_10_metadata', top_myntra_metadata[['ProductName', 'ProductBrand', 'Gender', 'Price (INR)', 'score']])
hien_thi('myntra_10_description', top_myntra_description[['ProductName', 'ProductBrand', 'Gender', 'Price (INR)', 'score']])
display(pd.DataFrame([do_trung(top_myntra_metadata['ProductID'], top_myntra_description['ProductID'])]))
'''

CODE[11] = r'''
def recommend_by_preferences(preferences, top_n=10, soft=False):
    """Luôn giữ ngân sách, loại và đối tượng; chỉ nới brand/màu khi chọn soft."""
    bat_buoc = pd.Series(True, index=df_myntra.index)
    if preferences.get('gender'):
        bat_buoc = bat_buoc & df_myntra['gender_clean'].isin(nhom_gender_phu_hop(preferences['gender']))
    if preferences.get('budget'):
        bat_buoc = bat_buoc & df_myntra['Price (INR)'].between(*preferences['budget'])
    if preferences.get('product_type'):
        bat_buoc = bat_buoc & (df_myntra['product_type'] == preferences['product_type'])
    linh_hoat = {}
    if preferences.get('brand'):
        linh_hoat['brand'] = df_myntra['brand_clean'] == lam_sach_chuoi(preferences['brand'])
    if preferences.get('color'):
        cac_mau = set(lay_mau(preferences['color']))
        linh_hoat['color'] = df_myntra['colors'].map(lambda ds: bool(set(ds) & cac_mau))
    bang_mem = pd.DataFrame(linh_hoat, index=df_myntra.index)
    query = preferences.get('query', preferences.get('product_type', ''))
    vector = tfidf_myntra[1].transform([lam_sach_chuoi(query)])
    diem = cosine_similarity(vector, vector_myntra[1]).ravel()
    if not query.strip():
        diem = np.ones(len(df_myntra))
    if soft and linh_hoat:
        diem = .8 * diem + .2 * bang_mem.mean(axis=1)
    elif not soft:
        bat_buoc = bat_buoc & bang_mem.all(axis=1)
    top = lay_top(df_myntra, diem, top_n, dieu_kien=bat_buoc)
    top['explanation'] = ['Đạt ngân sách/đối tượng/loại đã chọn; ' + '; '.join(
        ten + (': đạt' if cot.loc[i] else ': nới lỏng') for ten, cot in linh_hoat.items()) for i in top.index]
    return top

myntra_preferences = {'gender': 'Men', 'budget': (0, 5000), 'product_type': 'shirt',
    'brand': df_myntra.loc[df_myntra['ProductID'] == shirt_source, 'ProductBrand'].iloc[0],
    'color': 'blue', 'query': 'blue cotton casual shirt'}
for ten, soft in [('hard', False), ('soft', True)]:
    hien_thi('myntra_11_' + ten, recommend_by_preferences(myntra_preferences, soft=soft)[
        ['ProductID', 'ProductName', 'Gender', 'Price (INR)', 'score', 'explanation']])
khong_ton_tai = dict(myntra_preferences, brand='a brand that does not exist')
print('Brand không tồn tại — hard:', len(recommend_by_preferences(khong_ton_tai)),
      '; soft:', len(recommend_by_preferences(khong_ton_tai, soft=True)))
'''

CODE[12] = r'''
def recommend_cheaper(product_id, top_n=10, savings_weight=.3):
    vi_tri = tim_vi_tri(df_myntra, product_id, 'ProductID', 'ProductName')
    san_pham = df_myntra.loc[vi_tri]
    diem_noi_dung = cosine_similarity(vector_myntra[1][vi_tri], vector_myntra[1]).ravel()
    top_50 = lay_top(df_myntra, diem_noi_dung, top_n=50, bo_qua=[vi_tri])
    tiet_kiem = 1 - df_myntra['Price (INR)'] / san_pham['Price (INR)']
    # Giữ trong Top 50, rẻ hơn ít nhất 10%, cùng loại và đúng đối tượng
    dieu_kien = df_myntra.index.isin(top_50.index) & (tiet_kiem >= .1-1e-12)
    dieu_kien = dieu_kien & (df_myntra['product_type'] == san_pham['product_type'])
    dieu_kien = dieu_kien & df_myntra['gender_clean'].isin(nhom_gender_phu_hop(san_pham['gender_clean']))
    diem = (1-savings_weight) * diem_noi_dung + savings_weight * tiet_kiem
    top = lay_top(df_myntra, diem, top_n, bo_qua=[vi_tri], dieu_kien=dieu_kien)
    top['savings_pct'] = tiet_kiem.loc[top.index] * 100
    top['content_score'] = diem_noi_dung[top.index]
    return top

for ten, trong_so in [('uu_tien_giong', .2), ('uu_tien_tiet_kiem', .7)]:
    top = recommend_cheaper(myntra_source, savings_weight=trong_so)
    hien_thi('myntra_12_' + ten, top[['ProductName', 'Gender', 'Price (INR)', 'content_score', 'savings_pct', 'score']])
    assert top['savings_pct'].ge(10-1e-9).all()
'''

CODE[13] = r'''
def recommend_from_favorites(product_ids, weights=None, top_n=10):
    """Gộp vector theo mức ưu tiên rồi bỏ sản phẩm đã chọn khỏi Top 10."""
    cac_vi_tri = [tim_vi_tri(df_myntra, ma, 'ProductID', 'ProductName') for ma in product_ids]
    if not cac_vi_tri or len(set(cac_vi_tri)) != len(cac_vi_tri):
        raise ValueError('Cần danh sách sản phẩm khác nhau và không rỗng.')
    if weights is None:
        weights = np.ones(len(cac_vi_tri))
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(cac_vi_tri) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Trọng số phải không âm, đúng số lượng và có tổng lớn hơn 0.')
    weights = weights / weights.sum()
    ho_so = sparse.csr_matrix(weights.reshape(1, -1)) @ vector_myntra[1][cac_vi_tri]
    diem = cosine_similarity(ho_so, vector_myntra[1]).ravel()
    return lay_top(df_myntra, diem, top_n, bo_qua=cac_vi_tri)

recommend_myntra_from_favorites = recommend_from_favorites
myntra_favorites = [myntra_source] + recommend_myntra_by_description(myntra_source, 2)['ProductID'].tolist()
display(df_myntra[df_myntra['ProductID'].isin(myntra_favorites)][['ProductID', 'ProductName']])
top_deu = recommend_myntra_from_favorites(myntra_favorites)
top_uu_tien = recommend_myntra_from_favorites(myntra_favorites, weights=[3, 1, 1])
hien_thi('myntra_13_trung_binh', top_deu[['ProductID', 'ProductName', 'Price (INR)', 'score']])
hien_thi('myntra_13_co_trong_so', top_uu_tien[['ProductID', 'ProductName', 'Price (INR)', 'score']])
display(pd.DataFrame([do_trung(top_deu['ProductID'], top_uu_tien['ProductID'])]))
assert not set(myntra_favorites) & set(top_deu['ProductID'])
'''
