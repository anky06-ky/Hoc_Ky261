"""Build all fourteen Myntra exercises in the single notebook."""


def add_myntra(nb):
    nb.md("""# PHẦN III. MYNTRA_PRODUCTS_CATALOG.CSV — 14 BÀI

Giá là **INR**, không phải VND. Catalog không có URL ảnh nên giao diện dùng văn bản
đúng theo lưu ý cuối đề. `NumImages` là số ảnh, không được dùng làm địa chỉ ảnh giả.
Màu/loại sản phẩm suy ra từ tên là heuristic và được phân biệt với dữ liệu có sẵn.

## Cài đặt các hàm dùng cho phần Myntra
""")
    nb.module("myntra_recommender.py")
    nb.exercise("Myntra", 1, "Phân tích và làm sạch dữ liệu Myntra", """
Hiển thị 10 sản phẩm; thống kê brand/gender/color; thiếu/trùng; chuẩn hóa màu;
IQR giá; giữ mô tả khi thiếu màu. Giữ sản phẩm giá hợp lệ dù là ngoại lệ IQR, thêm cờ để phân tích.
""", r"""
m = MyntraRecommender()
myntra_df = m.df
display(myntra_df.head(10))
table('myntra_01_cleaning', pd.DataFrame(m.cleaning.items(), columns=['metric', 'value']))
for column in ['ProductBrand', 'Gender', 'primary_color_clean']:
    print(column)
    display(myntra_df[column].replace('', 'Unknown').value_counts().head(20).to_frame('count'))
display(pd.read_csv(DATA / 'myntra_products_catalog.csv').isna().sum().to_frame('missing_before'))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(myntra_df['Price (INR)'], bins=50, color='#38618c')
axes[0].set(title='Myntra price distribution', xlabel='Price (INR)', ylabel='Products')
axes[1].boxplot(myntra_df['Price (INR)'], orientation='horizontal')
axes[1].set(title='Myntra price outliers by IQR', xlabel='Price (INR)', yticks=[])
finish_figure('myntra_price_distribution')
assert myntra_df.ProductID.is_unique and myntra_df['Price (INR)'].gt(0).all()
myntra_df.to_csv(RESULTS / 'myntra_clean.csv', index=False, encoding='utf-8-sig')
metrics['myntra_cleaning'] = m.cleaning
""", """Giá cao có thể là sản phẩm xa xỉ thật nên không tự động xóa. Màu thiếu được tìm trong tên;
nếu vẫn không biết thì giữ tập màu rỗng cùng mô tả đầy đủ. Các cột `color_source` cho biết
nguồn màu; không thể khẳng định màu suy diễn đúng khi chưa có nhãn kiểm định thủ công.""")
    nb.exercise("Myntra", 2, "Phân tích ProductName và Description", """
Đếm độ dài Description, Top 30 từ trên tên+mô tả sau bỏ stop words;
độ dài theo brand; từ khóa chất liệu/kiểu dáng/màu/loại; biểu đồ và Word Cloud;
phân tích mô tả ngắn/trùng lặp.
""", r"""
myntra_df['description_words'] = myntra_df.description_clean.str.split().str.len()
myntra_words = word_counts(myntra_df.name_clean + ' ' + myntra_df.description_clean)
table('myntra_02_words', pd.DataFrame(myntra_words.most_common(30), columns=['word', 'frequency']))
brand_lengths = myntra_df.groupby('ProductBrand').description_words.agg(['count', 'mean', 'median'])
table('myntra_02_brand_lengths', brand_lengths[brand_lengths['count'].ge(10)].sort_values('mean', ascending=False).head(20).reset_index())
keyword_groups = {'material': ['cotton', 'leather', 'polyester', 'silk', 'denim'],
                  'style': ['slim', 'casual', 'formal', 'printed', 'solid'],
                  'color': ['blue', 'black', 'white', 'red', 'green'],
                  'type': ['shirt', 'shoes', 'dress', 'bag', 'jeans']}
keyword_table = pd.DataFrame([{'group': group, 'keyword': word, 'frequency': myntra_words[word]}
                              for group, words in keyword_groups.items() for word in words])
table('myntra_02_keyword_groups', keyword_table)
fig, ax = plt.subplots(figsize=(10, 6))
pd.Series(dict(myntra_words.most_common(30))).sort_values().plot.barh(ax=ax, color='#38618c')
ax.set(title='Top 30 words in Myntra names and descriptions', xlabel='Word frequency', ylabel='Word')
finish_figure('myntra_word_frequency')
cloud = WordCloud(width=1100, height=500, background_color='white', random_state=42,
                  collocations=False).generate_from_frequencies(myntra_words)
fig, ax = plt.subplots(figsize=(11, 5))
ax.imshow(cloud, interpolation='bilinear')
ax.set_title('Myntra product vocabulary after English stop-word removal')
ax.axis('off')
finish_figure('myntra_wordcloud')
print('Mô tả ngắn dưới 10 từ:', int(myntra_df.description_words.lt(10).sum()))
print('Mô tả chuẩn hóa trùng hoàn toàn:', int(myntra_df.description_clean.duplicated().sum()))
print('Số mô tả chứa từ lặp liên tiếp:', int(myntra_df.description_clean.map(
    lambda value: bool(re.search(r'\b(\w+)\s+\1\b', value))).sum()))
""", """Cùng một mẫu mô tả có thể dùng cho nhiều biến thể, làm điểm mô tả rất cao dù khác màu/giới tính.
Mô tả ngắn có ít tín hiệu nên cần bổ sung metadata. Các từ chất liệu và kiểu dáng có thể hữu ích
hơn những từ chung như product hoặc warranty; TF-IDF chỉ giảm độ phổ biến, chưa tự hiểu ý nghĩa.""")
    nb.exercise("Myntra", 3, "Khuyến nghị Description bằng TF-IDF", """
TF-IDF stop_words='english', thử unigram/bigram, Cosine; hàm
`recommend_by_description(product_id, top_n=10)`. Chọn 5 sản phẩm thuộc 5 brand khác nhau.
""", r"""
myntra_seeds = myntra_df.drop_duplicates('ProductBrand').head(5).ProductID.astype(int).tolist()
display(myntra_df[myntra_df.ProductID.isin(myntra_seeds)][['ProductID', 'ProductName', 'ProductBrand']])
for source in myntra_seeds:
    for ngram in [(1,1), (1,2)]:
        result = m.recommend_by_description(source, ngram=ngram)
        print('ProductID:', source, '— ngram:', ngram)
        table(f'myntra_03_{source}_ngram_{ngram[1]}', result[['ProductID', 'ProductName', 'ProductBrand', 'Price (INR)', 'score']])
display(pd.DataFrame([{'ngram': label, 'features': model.matrix.shape[1], 'fit_seconds': model.fit_seconds,
                       'sparse_MB': model.memory_mb} for label, model in [('unigram', m.description_model), ('bigram', m.bigram_model)]]))
""", """Không tạo ma trận 12.491 × 12.491; mỗi truy vấn chỉ tính một hàng điểm Cosine.
Các bảng hiển thị cả giá/brand để thấy mô tả gần giống không đảm bảo phù hợp ngân sách.
Bigram phân biệt cụm như slim fit nhưng không giải quyết mọi từ đồng nghĩa hoặc mô tả mẫu lặp lại.""")
    nb.exercise("Myntra", 4, "CountVectorizer và TF-IDF trên mô tả", """
So cùng dữ liệu, Top 10/overlap/thời gian; phân tích từ TF-IDF trọng số cao và các từ chung lĩnh vực.
Chọn 20 truy vấn cố định bằng seed 42.
""", r"""
myntra_queries = rng.choice(myntra_df.index, 20, replace=False)
myntra_models, myntra_timing, myntra_agreement = model_comparison(myntra_df, myntra_df.description_clean, 'ProductID', myntra_queries)
table('myntra_04_timing', myntra_timing)
table('myntra_04_agreement', myntra_agreement)
myntra_source = myntra_seeds[0]
source_row = m.row(myntra_source)
for kind, model in myntra_models.items():
    print(kind)
    display(rank(myntra_df, model.scores(row=source_row), exclude=[source_row])[['ProductName', 'Price (INR)', 'score']])
weights = m.description_model.matrix[source_row].toarray().ravel()
names = m.description_model.vectorizer.get_feature_names_out()
order = np.argsort(-weights, kind='stable')[:15]
table('myntra_04_tfidf_keywords', pd.DataFrame({'word': names[order], 'tfidf_weight': weights[order]}))
print('Overlap@10 trung bình:', round(myntra_agreement.overlap_at_10.mean(), 4))
metrics['myntra_models'] = myntra_timing.to_dict('records')
metrics['myntra_mean_overlap_at_10'] = float(myntra_agreement.overlap_at_10.mean())
""", """Các từ xuất hiện trong nhiều mô tả bị giảm IDF, còn từ hiếm như loại khóa/chất liệu riêng
có thể lên đầu. Từ hiếm vẫn có thể là nhiễu; danh sách từ trọng số cao là cách kiểm tra cụ thể.
So sánh này đo cấu trúc kết quả và chi phí, chưa chứng minh doanh số hay độ hài lòng của khách hàng.""")
    nb.exercise("Myntra", 5, "Khuyến nghị từ câu mô tả tự do", """
Transform câu nhu cầu bằng mô hình đã fit; chạy 5 truy vấn về màu, kiểu dáng/chất liệu;
trả Top 10 và công bố từ đầu vào nằm ngoài vocabulary.
""", r"""
myntra_text_queries = [
    'Blue slim fit casual cotton shirt for men',
    'Black leather formal shoes for men',
    'Red floral summer dress for women',
    'Lightweight running sports shoes with cushioning',
    'Waterproof travel trolley bag with wheels',
]
analyzer = m.description_model.vectorizer.build_analyzer()
vocabulary = m.description_model.vectorizer.vocabulary_
for j, query in enumerate(myntra_text_queries, 1):
    print('Truy vấn:', query)
    print('Từ chưa có trong vocabulary:', sorted(set(analyzer(clean_text(query))) - set(vocabulary)))
    table(f'myntra_05_query_{j}', m.recommend_by_query(query)[['ProductID', 'ProductName', 'ProductBrand', 'Gender', 'Price (INR)', 'score']])
""", """Khi màu/kiểu dáng quan trọng không xuất hiện trong Description, TF-IDF không thể tận dụng
thuộc tính đó dù ProductName có ghi. Bài 7 và 11 bổ sung metadata. Truy vấn tự do đơn thuần
không bảo đảm giới tính hoặc ngân sách; dùng bộ lọc khi các tiêu chí này là bắt buộc.""")
    nb.exercise("Myntra", 6, "Khuyến nghị theo thương hiệu", """
Chuẩn hóa brand, OneHotEncoder; brand-only, brand + tên sản phẩm, và tên không brand.
Loại cụm brand khỏi tên trong ablation để so sánh có/không brand thực sự.
""", r"""
print('Ma trận one-hot thương hiệu:', m.brand_matrix.shape)
brand_scores = cosine_similarity(m.brand_matrix[source_row], m.brand_matrix).ravel()
brand_only = rank(myntra_df, brand_scores, exclude=[source_row])
table('myntra_06_brand_only', brand_only[['ProductID', 'ProductName', 'ProductBrand', 'score']])
brand_results = {}
for label, include_brand in [('brand_and_name', True), ('name_without_brand', False)]:
    result = m.recommend_by_brand(myntra_source, include_brand=include_brand)
    brand_results[label] = result
    table('myntra_06_' + label, result[['ProductName', 'ProductBrand', 'product_type', 'score']])
display(pd.DataFrame([overlap(brand_results['brand_and_name'].ProductID, brand_results['name_without_brand'].ProductID)]))
""", """Brand-only cho mọi sản phẩm cùng hãng điểm 1 nên không phân biệt loại/mẫu. Kết hợp
0.5 Cosine brand + 0.5 Cosine tên và lọc cùng hãng tạo xếp hạng chi tiết hơn. Bỏ brand khỏi
tên khi ablation tránh kết luận sai vì tên sản phẩm vốn đã chứa tên hãng.""")
    nb.exercise("Myntra", 7, "Khuyến nghị theo màu sắc", """
Chuẩn hóa navy/navy blue/dark blue → blue, grey → gray; giữ nhãn màu khác hợp lệ;
Multi-Hot trên màu chính hoặc màu chính ∪ màu trong tên. So Jaccard và Cosine.
""", r"""
display(myntra_df[['ProductName', 'PrimaryColor', 'primary_colors', 'name_colors', 'colors', 'color_source']].head(12))
color_results = {}
for label, include_name, metric in [('primary_jaccard', False, 'jaccard'),
                                    ('combined_jaccard', True, 'jaccard'), ('combined_cosine', True, 'cosine')]:
    result = m.recommend_by_color(myntra_source, include_name=include_name, metric=metric)
    color_results[label] = result
    table('myntra_07_' + label, result[['ProductName', 'PrimaryColor', 'colors', 'score']])
display(pd.DataFrame([{'comparison': key, **overlap(color_results['combined_jaccard'].ProductID, result.ProductID)}
                      for key, result in color_results.items()]))
print('Nguồn màu:')
display(myntra_df.color_source.value_counts().to_frame('count'))
""", """Hợp màu từ tên giúp nhận sản phẩm nhiều màu nhưng có thể bắt nhầm từ trong tên brand.
Các tên sắc độ được quy về màu gốc làm tăng khả năng khớp nhưng mất chi tiết. Màu thiếu
hoàn toàn cho vector 0 và không được xem là giống với mọi sản phẩm khác cũng thiếu màu.""")
    nb.exercise("Myntra", 8, "Gender và loại sản phẩm", """
Phân tích đủ 6 nhóm Gender; trích xuất loại bằng bộ quy tắc tên; kết hợp metadata type
và bộ lọc đối tượng; so bật/tắt lọc. Người lớn dùng Unisex, trẻ em dùng Unisex Kids.
""", r"""
table('myntra_08_gender', myntra_df.Gender.value_counts().rename_axis('Gender').reset_index(name='products'))
table('myntra_08_product_types', myntra_df.product_type.value_counts().rename_axis('product_type').reset_index(name='products'))
shirt_source = int(myntra_df.loc[myntra_df.product_type.eq('shirt') & myntra_df.gender_clean.eq('men'), 'ProductID'].iloc[0])
audience_results = {}
for label, filter_gender in [('gender_on', True), ('gender_off', False)]:
    result = m.recommend_by_audience(shirt_source, filter_gender=filter_gender)
    audience_results[label] = result
    table('myntra_08_' + label, result[['ProductName', 'Gender', 'product_type', 'score']])
display(pd.DataFrame([overlap(audience_results['gender_on'].ProductID, audience_results['gender_off'].ProductID)]))
print('Số loại chưa suy ra được:', int(myntra_df.product_type.eq('unknown').sum()))
""", """Các quy tắc dùng tên như shirt/jeans/shoes/dress/bag, không phải nhãn chuẩn do dataset cung cấp.
Giữ unknown để không bịa loại sản phẩm; cần kiểm tra thủ công trước khi dùng ngoài bài tập.
Phân biệt Unisex và Unisex Kids tránh đưa đồ người lớn vào danh sách dành cho trẻ em.""")
    nb.exercise("Myntra", 9, "Khuyến nghị theo khoảng giá", """
Phân phối giá; Min-Max/RobustScaler; nhóm phân vị; độ tương đồng giá exp(−|Δprice|/(0.2p)).
Lọc chênh lệch tương đối ≤ tolerance; điểm = 0.75 description + 0.25 giá.
""", r"""
table('myntra_09_scaled_summary', myntra_df[['Price (INR)', 'price_minmax', 'price_robust']].describe().reset_index(names='statistic'))
display(myntra_df[['ProductID', 'Price (INR)', 'price_minmax', 'price_robust', 'price_band']].head(10))
display(myntra_df.price_band.value_counts().to_frame('products'))
for tolerance in [.2, .5]:
    result = m.recommend_by_price(myntra_source, tolerance=tolerance)
    table(f'myntra_09_tolerance_{int(tolerance*100)}', result[['ProductName', 'Price (INR)', 'price_difference_pct', 'score']])
    assert result.price_difference_pct.abs().le(100*tolerance+1e-9).all()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(myntra_df.price_minmax, bins=50, color='#38618c')
axes[0].set(title='Min-Max scaled catalog prices', xlabel='Scaled price (unitless)', ylabel='Products')
axes[1].hist(myntra_df.price_robust, bins=50, color='#38618c')
axes[1].set(title='Robust scaled catalog prices', xlabel='Median/IQR scaled price (unitless)', ylabel='Products')
finish_figure('myntra_price_scaling')
""", """Min-Max chịu ảnh hưởng của giá cực cao nên nhiều sản phẩm bị dồn gần 0. RobustScaler dùng
median/IQR, không bị buộc trong [0,1]. Điểm giá sử dụng chênh lệch tương đối so sản phẩm đầu
vào để tolerance có ý nghĩa rõ ràng, không cộng trực tiếp giá INR với điểm Cosine.""")
    nb.exercise("Myntra", 10, "Metadata Soup cho sản phẩm Myntra", """
Ghép brand/gender/màu/tên/loại và nhóm giá Q33/Q67; CountVectorizer; Cosine Top 10.
So sánh với chỉ Description và giải thích các thuộc tính chung.
""", r"""
print('Ngưỡng nhóm giá:', m.cleaning['price_q33'], 'và', m.cleaning['price_q67'], 'INR')
table('myntra_10_soup', myntra_df[['ProductName', 'ProductBrand', 'Gender', 'colors', 'price_band', 'metadata_soup']].head(10))
myntra_metadata = m.recommend_by_metadata(myntra_source)
myntra_description = m.recommend_by_description(myntra_source)
for label, result in [('metadata', myntra_metadata), ('description', myntra_description)]:
    table('myntra_10_' + label, m.explain(myntra_source, result)[['ProductName', 'ProductBrand', 'Gender', 'Price (INR)', 'score', 'explanation']])
display(pd.DataFrame([overlap(myntra_metadata.ProductID, myntra_description.ProductID)]))
""", """Metadata làm rõ nhóm đối tượng, màu và mức giá mà Description có thể bỏ sót.
Nhóm giá cùng mức không đồng nghĩa chênh lệch dưới một ngưỡng cố định; nếu ngân sách là
bắt buộc phải dùng bộ lọc giá. Token có prefix giúp phân biệt màu với từ cùng tên trong vai trò khác.""")
    nb.exercise("Myntra", 11, "Ngân sách và sở thích: hard/soft", """
Nhận gender/brand/color/budget/type/query; hard lọc toàn bộ, soft chỉ linh hoạt
brand và màu, giữ bắt buộc gender/budget/type. Xếp hạng bằng TF-IDF và giải thích từng tiêu chí.
""", r"""
shirt_brand = myntra_df.iloc[m.row(shirt_source)].ProductBrand
myntra_preferences = {'gender': 'Men', 'brand': shirt_brand, 'color': 'blue',
    'budget': (0, 5000), 'product_type': 'shirt', 'query': 'blue cotton casual shirt'}
print('Sở thích:', myntra_preferences)
for label, soft in [('hard', False), ('soft', True)]:
    result = m.recommend_by_preferences(myntra_preferences, soft=soft)
    table('myntra_11_' + label, result[['ProductID', 'ProductName', 'Gender', 'ProductBrand', 'Price (INR)', 'colors', 'score', 'explanation']])
impossible = {**myntra_preferences, 'brand': 'a brand that does not exist'}
print('Thử nhãn brand không tồn tại — hard:', len(m.recommend_by_preferences(impossible)),
      'kết quả; soft:', len(m.recommend_by_preferences(impossible, soft=True)), 'kết quả')
""", """Không có kết quả hard được báo rõ thay vì lặng lẽ bỏ ngân sách. Chế độ mềm công bố màu/brand
nào được nới lỏng; điểm tổng hợp 0.8 content + 0.2 tỉ lệ tiêu chí mềm đạt không phải Cosine thuần.
Từ khóa tự do giúp xếp hạng trong các sản phẩm đã đáp ứng những điều kiện bắt buộc.""")
    nb.exercise("Myntra", 12, "Sản phẩm tương tự nhưng rẻ hơn", """
Tìm 50 sản phẩm giống nhất theo mô tả; lọc rẻ hơn ít nhất 10%, cùng loại và nhóm đối tượng
phù hợp. So ưu tiên nội dung với ưu tiên tiết kiệm bằng trọng số 0.2/0.7 cho phần tiết kiệm.
""", r"""
cheaper_results = {}
for label, savings_weight in [('content_priority', .2), ('savings_priority', .7)]:
    result = m.recommend_cheaper(myntra_source, savings_weight=savings_weight)
    cheaper_results[label] = result
    table('myntra_12_' + label, result[['ProductID', 'ProductName', 'Gender', 'product_type', 'Price (INR)', 'content_score', 'savings_pct', 'score']])
    assert result.savings_pct.ge(10-1e-9).all()
display(pd.DataFrame([overlap(cheaper_results['content_priority'].ProductID, cheaper_results['savings_priority'].ProductID)]))
""", """Điểm = (1−w) Cosine + w tỷ lệ tiết kiệm. Trọng số cao ưu tiên giảm giá mạnh nhưng có thể
chọn nội dung kém giống hơn; đọc cả content_score và savings_pct để đánh giá. Tập ứng viên
giới hạn ở Top 50 theo đề nên có thể trả ít hơn 10 hoặc rỗng, không chèn sản phẩm vi phạm điều kiện.""")
    nb.exercise("Myntra", 13, "Nhiều sản phẩm yêu thích có trọng số", """
Nhận 3–5 ProductID; vector trung bình và có trọng số; loại sản phẩm đã chọn;
so Top 10 với w=(3,1,1) ưu tiên sản phẩm đầu.
""", r"""
myntra_favorites = [myntra_source] + m.recommend_by_description(myntra_source, 2).ProductID.astype(int).tolist()
display(myntra_df[myntra_df.ProductID.isin(myntra_favorites)][['ProductID', 'ProductName', 'Price (INR)']])
product_favorite_results = {}
for label, weights in [('uniform', None), ('weighted_3_1_1', [3, 1, 1])]:
    result = m.recommend_from_favorites(myntra_favorites, weights=weights)
    product_favorite_results[label] = result
    table('myntra_13_' + label, result[['ProductID', 'ProductName', 'ProductBrand', 'Price (INR)', 'score']])
    assert not set(myntra_favorites) & set(result.ProductID)
display(pd.DataFrame([overlap(product_favorite_results['uniform'].ProductID, product_favorite_results['weighted_3_1_1'].ProductID)]))
""", """Các trọng số được chuẩn hóa về tổng 1 trước khi gộp vector. Nếu ba sản phẩm có mô tả gần
giống nhau, thay trọng số có thể không làm đổi Top 10; không suy diễn luôn có cải thiện.
Trọng số âm, NaN, độ dài không khớp hoặc tổng 0 được từ chối rõ ràng.""")
    nb.exercise("Myntra", 14, "Ứng dụng Streamlit Myntra hoàn chỉnh", """
Tìm tên/ID; description/metadata; ngân sách, brand/color/gender/type; thay thế rẻ hơn;
đa sản phẩm yêu thích; Top 10 có điểm/giá/giải thích; caching và đo phản hồi.
Mã app đã nhúng trong notebook và xuất bằng `export_apps()`, không phụ thuộc file `.py` có sẵn.
""", r"""
export_apps()
start = perf_counter()
myntra_app_test = AppTest.from_file(str(APP_DIR / 'myntra_app.py'), default_timeout=120).run()
cold_ms = (perf_counter()-start)*1000
assert not myntra_app_test.exception, [e.message for e in myntra_app_test.exception]
start = perf_counter()
myntra_app_test.run(timeout=120)
warm_ms = (perf_counter()-start)*1000
assert not myntra_app_test.exception
table('myntra_14_app_timings', pd.DataFrame({'run': ['initial_render_including_model', 'cached_rerender'],
                                            'wall_ms': [cold_ms, warm_ms]}))
print('Giao diện đã chạy qua AppTest; bảng kết quả:', len(myntra_app_test.dataframe))
print('Chạy web: python -m streamlit run streamlit_apps/myntra_app.py')
metrics['myntra_app_ms'] = {'initial': cold_ms, 'cached': warm_ms}
del myntra_app_test
gc.collect()
""", """Ứng dụng sử dụng thông tin văn bản vì dataset không chứa ảnh/URL ảnh. Không dùng NumImages
làm ảnh minh họa sai. Cache tránh fit lại TF-IDF sau mỗi tương tác; thời gian hiển thị trong UI
chỉ đo truy vấn và giải thích sau khi lấy mô hình, còn bảng AppTest đo toàn bộ lượt render.
Chạy Windows: `.venv/Scripts/python.exe -m streamlit run streamlit_apps/myntra_app.py`.""")
