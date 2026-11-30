"""Build the Netflix chapter, all fourteen exercises."""


def add_netflix(nb):
    nb.md("""# PHẦN II. NETFLIX_TITLES.CSV — 14 BÀI

Không suy đoán tên đạo diễn/diễn viên còn thiếu. Chuỗi rỗng tạo vector rỗng; thời điểm
chưa biết giữ `NaT`. `rating` của Netflix là **phân loại độ tuổi**, không phải điểm đánh giá.
Tên phim trùng phải dùng `show_id` để phân biệt, tránh ngầm chọn nhầm phiên bản.

## Cài đặt các hàm dùng cho phần Netflix
""")
    nb.module("netflix_recommender.py")
    nb.exercise("Netflix", 1, "Phân tích và tiền xử lý dữ liệu", """
Hiển thị 10 dòng đầu; đếm Movie/TV Show; kiểm tra thiếu và trùng theo ID/tên;
chuẩn hóa title/listed_in/description. Ngày thiếu giữ NaT; rating thiếu đặt Unknown;
metadata văn bản thiếu giữ chuỗi rỗng. Không xóa chỉ vì trùng title.
""", r"""
n = NetflixRecommender()
netflix_df = n.df
display(netflix_df.head(10))
table('netflix_01_missing', n.missing.reset_index(names='column'))
table('netflix_01_cleaning', pd.DataFrame(n.cleaning.items(), columns=['metric', 'value']))
display(netflix_df.type.value_counts().to_frame('count'))
display(netflix_df[netflix_df.title.map(clean_text).duplicated(False)][['show_id', 'title', 'release_year', 'type']].head(15))
assert netflix_df.show_id.is_unique
netflix_df.to_csv(RESULTS / 'netflix_clean.csv', index=False, encoding='utf-8-sig')
metrics['netflix_cleaning'] = n.cleaning
""", """Giá trị thiếu văn bản đã được mã hóa thành chuỗi rỗng nên số NaN giảm không có nghĩa
metadata đã được khôi phục. Các tên trùng có thể là nội dung khác năm/type; giữ ID duy nhất
và yêu cầu định danh chính xác khi tên không duy nhất. Không thêm token `unknown` giả làm đạo diễn chung.""")
    nb.exercise("Netflix", 2, "Phân tích nội dung mô tả", """
Đếm từ; Top 20 sau bỏ stop words; so độ dài Movie/TV Show; histogram và Word Cloud;
thảo luận hạn chế mô tả ngắn. Chỉ dùng dữ liệu description được cung cấp.
""", r"""
netflix_df['description_word_count'] = netflix_df.description_clean.str.split().str.len()
netflix_words = word_counts(netflix_df.description_clean)
table('netflix_02_words', pd.DataFrame(netflix_words.most_common(20), columns=['word', 'frequency']))
table('netflix_02_lengths', netflix_df.groupby('type').description_word_count.agg(['count', 'mean', 'median', 'min', 'max']).reset_index())
fig, ax = plt.subplots(figsize=(9, 5))
shared_bins = np.arange(0, netflix_df.description_word_count.max()+3, 2)
for content_type, group in netflix_df.groupby('type'):
    ax.hist(group.description_word_count, bins=shared_bins, alpha=.55, label=content_type)
ax.set(title='Netflix description lengths by content type', xlabel='Words per description', ylabel='Number of titles')
ax.legend(title='Content type')
finish_figure('netflix_description_lengths')
cloud = WordCloud(width=1100, height=500, background_color='white', random_state=42,
                  collocations=False).generate_from_frequencies(netflix_words)
fig, ax = plt.subplots(figsize=(11, 5))
ax.imshow(cloud, interpolation='bilinear')
ax.set_title('Netflix description vocabulary after English stop-word removal')
ax.axis('off')
finish_figure('netflix_wordcloud')
""", """Mô tả ngắn thiếu diễn biến, sắc thái và quan hệ nhân vật; hai phim cùng từ khóa có thể rất khác.
Word Cloud phản ánh tần suất từ, không phải mức ảnh hưởng đến quyết định của người xem.
Nội dung không phải tiếng Anh có thể cần stop words/ngôn ngữ riêng; ở đây giữ cấu hình tiếng Anh theo bài.""")
    nb.exercise("Netflix", 3, "Khuyến nghị Description bằng TF-IDF", """
Hai cấu hình ngram (1,1)/(1,2), Cosine, hàm `recommend_by_description(title, top_n=10)`.
Chọn một phim thực sự có trong dữ liệu và hiển thị tên, thể loại, điểm.
""", r"""
netflix_source = str(netflix_df.loc[netflix_df.description_clean.str.contains('space').idxmax(), 'show_id'])
print('Phim truy vấn:', netflix_df.iloc[n.row(netflix_source)].title, '— ID', netflix_source)
for ngram in [(1, 1), (1, 2)]:
    result = n.recommend_by_description(netflix_source, ngram=ngram)
    print('ngram_range =', ngram)
    table(f'netflix_03_ngram_{ngram[1]}', result[['show_id', 'title', 'listed_in', 'description', 'score']])
display(pd.DataFrame([{'ngram': str(ngram), 'features': model.matrix.shape[1],
                       'fit_seconds': model.fit_seconds, 'query_ms': mean_query_ms(model, [n.row(netflix_source)])}
                      for ngram, model in [((1,1), n.description_model), ((1,2), n.bigram_model)]]))
""", """Bigram giữ một phần ngữ cảnh hai từ nhưng tăng số đặc trưng và độ thưa. Các số thời gian là
đo thực tế trên máy hiện tại. Cosine chỉ đo tương đồng trong không gian biểu diễn, không phải
đánh giá chất lượng phim. Các phép tính chỉ tạo vector truy vấn × catalog.""")
    nb.exercise("Netflix", 4, "CountVectorizer và TF-IDF trên Description", """
Hai mô hình cùng mô tả đã xử lý; so Top 10, overlap/Jaccard và thời gian fit/query.
Lấy 20 truy vấn cố định bằng seed 42 và hiển thị một cặp kết quả cụ thể.
""", r"""
netflix_queries = rng.choice(netflix_df.index, 20, replace=False)
netflix_models, netflix_timing, netflix_agreement = model_comparison(netflix_df, netflix_df.description_clean, 'show_id', netflix_queries)
table('netflix_04_timing', netflix_timing)
table('netflix_04_agreement', netflix_agreement)
for kind, model in netflix_models.items():
    print(kind)
    i = n.row(netflix_source)
    display(rank(netflix_df, model.scores(row=i), exclude=[i])[['title', 'listed_in', 'score']])
print('Overlap@10 trung bình:', round(netflix_agreement.overlap_at_10.mean(), 4))
metrics['netflix_models'] = netflix_timing.to_dict('records')
metrics['netflix_mean_overlap_at_10'] = float(netflix_agreement.overlap_at_10.mean())
""", """Đọc nội dung của các phim chỉ xuất hiện trong một danh sách để tìm từ hiếm đóng góp nhiều.
Count chịu ảnh hưởng của số lần lặp; TF-IDF hạ vai trò từ phổ biến toàn tập. Các danh sách khác
nhau không đủ để kết luận cái nào chính xác hơn khi chưa có relevance do người xem cung cấp.""")
    nb.exercise("Netflix", 5, "Khuyến nghị từ mô tả tự do", """
Tiền xử lý truy vấn, transform bằng TF-IDF đã fit và trả Top 10.
Thử ít nhất 5 chủ đề khác nhau; không fit lại vectorizer trên truy vấn.
""", r"""
netflix_text_queries = [
    'A science fiction movie about space exploration artificial intelligence and survival',
    'A romantic comedy about friendship love and marriage',
    'A crime investigation about a detective and a mysterious murder',
    'A documentary about wildlife nature and the ocean',
    'A family adventure about children magic and fantasy',
]
for j, query in enumerate(netflix_text_queries, 1):
    print('Truy vấn', j, ':', query)
    table(f'netflix_05_query_{j}', n.recommend_by_query(query)[['title', 'listed_in', 'description', 'score']])
""", """Từ chưa có trong từ vựng bị bỏ qua; câu hoàn toàn không có từ đã học trả danh sách rỗng.
TF-IDF không hiểu đồng nghĩa nếu không có từ chung. Các kết quả phải được đọc cùng mô tả
thay vì chỉ nhìn điểm. Hàm ở phần cài đặt là `recommend_by_query(query, top_n=10)`.""")
    nb.exercise("Netflix", 6, "Khuyến nghị theo Genre", """
Tách listed_in thành tập nhãn; dùng MultiLabelBinarizer và Jaccard; so với TF-IDF + Cosine.
Mỗi thể loại nhiều từ được giữ là một nhãn, không tách rời thành các từ độc lập.
""", r"""
print('Ma trận multi-hot thể loại:', n.genre_matrix.shape)
netflix_genre_results = {}
for metric in ['jaccard', 'tfidf']:
    result = n.recommend_by_genre(netflix_source, metric=metric)
    netflix_genre_results[metric] = result
    print(metric)
    table('netflix_06_' + metric, result[['title', 'listed_in', 'score']])
display(pd.DataFrame([overlap(netflix_genre_results['jaccard'].show_id, netflix_genre_results['tfidf'].show_id)]))
""", """Jaccard = |A∩B|/|A∪B| dùng sự có mặt nhãn; TF-IDF còn xét độ hiếm nhãn.
Jaccard của tập rỗng được định nghĩa là 0 trong triển khai này. Một phim có nhiều nhãn không
tự động đứng đầu vì mẫu số hợp cũng tăng; các điểm bằng nhau dùng thứ tự catalog cố định.""")
    nb.exercise("Netflix", 7, "Khuyến nghị theo Cast", """
Tách diễn viên, chuẩn hóa tên đầy đủ, biểu diễn multi-hot; Cosine; so sánh 3 người đầu
với toàn bộ danh sách. Giữ thứ tự cast gốc để chọn đúng 3 diễn viên được liệt kê đầu tiên.
""", r"""
people_source = str(netflix_df.loc[netflix_df.cast_list.map(len).ge(4) & netflix_df.director_list.map(bool), 'show_id'].iloc[0])
print('Phim đầu vào:', netflix_df.iloc[n.row(people_source)].title)
cast_results = {}
for label, first_three in [('first_3', True), ('all_cast', False)]:
    result = n.recommend_by_cast(people_source, first_three=first_three)
    cast_results[label] = result
    table('netflix_07_' + label, result[['title', 'cast', 'score']])
display(pd.DataFrame([overlap(cast_results['first_3'].show_id, cast_results['all_cast'].show_id)]))
""", """Tên người được giữ nguyên theo cụm từ để tránh gộp hai người chỉ vì cùng tên hoặc họ.
Giới hạn 3 người giảm số đặc trưng và tập trung diễn viên chính, nhưng có thể mất liên kết
qua diễn viên phụ. Thiếu cast không được xem là có chung một diễn viên tên Unknown.""")
    nb.exercise("Netflix", 8, "Đạo diễn và diễn viên với trọng số", """
Ba cấu hình: chỉ đạo diễn, chỉ cast, kết hợp 0.7 đạo diễn + 0.3 cast.
So sánh Top 10 và phân tích dữ liệu thiếu đạo diễn.
""", r"""
people_results = {}
for label, weight in [('director_only', 1.), ('cast_only', 0.), ('combined', .7)]:
    result = n.recommend_by_people(people_source, director_weight=weight)
    people_results[label] = result
    table('netflix_08_' + label, result[['title', 'director', 'cast', 'score']])
display(pd.DataFrame([{'comparison': key, **overlap(people_results['combined'].show_id, result.show_id)}
                      for key, result in people_results.items()]))
print('Số phim thiếu đạo diễn:', int(netflix_df.director_list.map(len).eq(0).sum()))
missing_director_id = str(netflix_df.loc[netflix_df.director_list.map(len).eq(0), 'show_id'].iloc[0])
print('Ví dụ thiếu đạo diễn:', netflix_df.iloc[n.row(missing_director_id)].title,
      '— số kết quả chỉ đạo diễn:', len(n.recommend_by_people(missing_director_id, director_weight=1.)))
""", """Late fusion tách không gian đạo diễn và cast rồi cộng điểm; trọng số không bị chi phối bởi
số diễn viên nhiều hơn số đạo diễn. Khi thiếu đạo diễn, nhánh đạo diễn cho 0; có thể dùng cast
hoặc description làm fallback. Không gán cùng một đạo diễn giả cho các phim thiếu dữ liệu.""")
    nb.exercise("Netflix", 9, "Quốc gia và năm phát hành", """
Chuẩn hóa tập quốc gia; tạo decade; tính Cosine quốc gia và khoảng cách năm.
Điểm kết hợp = 0.7 country + 0.3 exp(−|Δyear|/10); chỉ giữ phim có chung ít nhất một quốc gia.
""", r"""
country_source = str(netflix_df.loc[netflix_df.country_list.map(bool), 'show_id'].iloc[0])
country_results = {}
for label, weight in [('country_only', 0.), ('country_and_year', .3)]:
    result = n.recommend_by_country_year(country_source, year_weight=weight)
    country_results[label] = result
    table('netflix_09_' + label, result[['title', 'country', 'release_year', 'decade', 'score']])
display(pd.DataFrame([overlap(country_results['country_only'].show_id, country_results['country_and_year'].show_id)]))
""", """Phân nhóm thập niên hữu ích để mô tả, nhưng hai phim 1999/2000 chỉ cách một năm.
Do đó điểm thời gian dùng khoảng cách năm liên tục để tránh bước nhảy tại biên thập niên.
Quốc gia/năm tương tự không bảo đảm nội dung giống; nên kết hợp thêm mô tả trong ứng dụng thực tế.""")
    nb.exercise("Netflix", 10, "Metadata Soup hoàn chỉnh", """
Ghép director/cast/country/listed_in/type; chuẩn hóa token tên đầy đủ;
CountVectorizer + Cosine; so với description. Prefix tách rõ vai trò từng thuộc tính.
""", r"""
display(netflix_df[['title', 'metadata_soup']].head(10))
netflix_metadata = n.recommend_by_metadata(netflix_source)
netflix_description = n.recommend_by_description(netflix_source)
for label, result in [('metadata', netflix_metadata), ('description', netflix_description)]:
    table('netflix_10_' + label, n.explain(netflix_source, result)[['title', 'director', 'listed_in', 'score', 'explanation']])
display(pd.DataFrame([overlap(netflix_metadata.show_id, netflix_description.show_id)]))
""", """Prefix như `director_`/`cast_` ngăn cùng chuỗi tên ở hai vai trò bị xem là cùng đặc trưng.
Metadata ưu tiên quan hệ ekip/thể loại, trong khi description đo từ ngữ cốt truyện. Soup đơn
giản vẫn có thể bị nhóm nhiều cast lấn át, nên late fusion ở bài 8 là một lựa chọn kiểm soát trọng số tốt hơn.""")
    nb.exercise("Netflix", 11, "Sở thích có điều kiện: hard và soft", """
Nhập genres, countries, khoảng năm, Movie/TV Show, rating phân loại tuổi và query.
Hard giữ toàn bộ điều kiện; soft = 0.7 content + 0.3 tỉ lệ điều kiện đạt, ghi rõ điều kiện nới lỏng.
Không có kết quả hard thì trả rỗng; người dùng chủ động chọn soft.
""", r"""
netflix_preferences = {'genres': ['comedies'], 'countries': ['united states'],
    'year_range': (2000, 2020), 'type': 'Movie', 'rating': 'TV-PG', 'query': 'family adventure'}
print('Điều kiện:', netflix_preferences)
for label, soft in [('hard', False), ('soft', True)]:
    result = n.recommend_with_filters(netflix_preferences, soft=soft)
    table('netflix_11_' + label, result[['title', 'type', 'release_year', 'rating', 'country', 'score', 'matched_fraction', 'explanation']])
print('Ví dụ điều kiện không tồn tại — số kết quả hard:', len(n.recommend_with_filters(
    {'countries': ['not a real country'], 'query': 'family adventure'})))
""", """Phân loại tuổi được so như nhãn, không phải thang điểm liên tục. Chế độ soft có thể nới
rating/type/năm và phải hiển thị điều đó trong giải thích; khi đây là ràng buộc bắt buộc,
người dùng nên chọn hard. Điểm tổng hợp của soft không còn là Cosine thuần.""")
    nb.exercise("Netflix", 12, "Thời lượng và loại nội dung", """
Tách phút Movie và số mùa TV Show; phân nhóm riêng. Kết hợp 0.8 Cosine mô tả
+ 0.2 exp(−|Δduration|/scale), scale 30 phút hoặc 1 mùa. Luôn cùng type với phim đầu vào.
""", r"""
display(netflix_df[['title', 'type', 'duration', 'minutes', 'seasons', 'duration_band']].head(10))
movie_id = str(netflix_df.loc[netflix_df.type.eq('Movie'), 'show_id'].iloc[0])
tv_id = str(netflix_df.loc[netflix_df.type.eq('TV Show'), 'show_id'].iloc[0])
for label, source, low, high in [('short_movie', movie_id, None, 90), ('long_movie', movie_id, 120, None),
                                 ('short_tv', tv_id, None, 1), ('long_tv', tv_id, 3, None)]:
    result = n.recommend_by_duration(source, min_duration=low, max_duration=high)
    table('netflix_12_' + label, result[['title', 'type', 'duration', 'minutes', 'seasons', 'duration_band', 'score']])
""", """Một mùa không tương đương một phút; số tập và độ dài tập cũng khác nhau giữa các series.
Vì vậy hai nhánh được lọc/xếp hạng trong từng loại riêng. Điểm thời lượng là ưu tiên mềm
trong nhóm ứng viên đã đáp ứng khoảng thời lượng cứng, không bù cho việc sai loại nội dung.""")
    nb.exercise("Netflix", 13, "Khuyến nghị từ nhiều phim yêu thích", """
Nhận 3–5 phim; so vector TF-IDF trung bình với điểm tương đồng lớn nhất;
loại tất cả phim yêu thích khỏi kết quả. Chọn ba phim có ID duy nhất từ ba chủ đề.
""", r"""
netflix_favorites = list(dict.fromkeys(str(n.recommend_by_query(q, 1).iloc[0].show_id)
                                     for q in netflix_text_queries[:3]))
assert len(netflix_favorites) == 3
display(netflix_df[netflix_df.show_id.isin(netflix_favorites)][['show_id', 'title', 'description']])
favorite_results = {}
for method in ['mean', 'max']:
    result = n.recommend_from_favorites(netflix_favorites, method=method)
    favorite_results[method] = result
    table('netflix_13_' + method, result[['title', 'listed_in', 'score']])
    assert not set(netflix_favorites) & set(result.show_id)
display(pd.DataFrame([overlap(favorite_results['mean'].show_id, favorite_results['max'].show_id)]))
""", """Vector trung bình tìm nội dung gần hồ sơ chung; max cho phép một phim rất giống bất kỳ
sở thích riêng lẻ nào được ưu tiên. Khi các phim yêu thích thuộc nhiều chủ đề khác nhau,
trung bình có thể làm loãng chủ đề hiếm, còn max dễ tập trung vào một sở thích nổi bật.""")
    nb.exercise("Netflix", 14, "Ứng dụng Streamlit hoàn chỉnh", """
Tìm theo title/ID; description, metadata, nhiều phim, mô tả tự do, lọc thể loại/quốc gia/năm/
type/rating; Top 10 có giải thích; caching; đo thời gian. **Toàn bộ mã nguồn app đã được nhúng
trong notebook**, cell sau xuất ra `streamlit_apps/` để chạy web.
""", r"""
export_apps()
import logging
logging.getLogger('streamlit.runtime.scriptrunner_utils.script_run_context').setLevel(logging.ERROR)
from streamlit.testing.v1 import AppTest
start = perf_counter()
netflix_app_test = AppTest.from_file(str(APP_DIR / 'netflix_app.py'), default_timeout=120).run()
cold_ms = (perf_counter()-start)*1000
assert not netflix_app_test.exception, [e.message for e in netflix_app_test.exception]
start = perf_counter()
netflix_app_test.run(timeout=120)
warm_ms = (perf_counter()-start)*1000
assert not netflix_app_test.exception
table('netflix_14_app_timings', pd.DataFrame({'run': ['initial_render_including_model', 'cached_rerender'],
                                             'wall_ms': [cold_ms, warm_ms]}))
print('Giao diện đã chạy qua AppTest; bảng kết quả:', len(netflix_app_test.dataframe))
print('Chạy web: python -m streamlit run streamlit_apps/netflix_app.py')
metrics['netflix_app_ms'] = {'initial': cold_ms, 'cached': warm_ms}
del netflix_app_test
gc.collect()
""", """Cache dùng `st.cache_resource` cho mô hình và ma trận chỉ đọc; mỗi truy vấn tạo kết quả mới.
UI tự đo thời gian truy vấn sau khi tải mô hình. Hai số AppTest ở trên là toàn bộ lần render,
bao gồm dựng bảng/giao diện, nên không được so trực tiếp với thời gian Cosine ở bài 4.
Để chạy bằng môi trường dự án trên Windows: `.venv/Scripts/python.exe -m streamlit run streamlit_apps/netflix_app.py`.""")
