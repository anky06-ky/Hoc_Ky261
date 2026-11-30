"""Build the educational Anime chapter of the single TH08 notebook."""


def add_anime(nb):
    nb.md("""# PHẦN I. ANIME VÀ RATING.CSV — 12 BÀI

`anime.csv` chứa metadata; `rating.csv` chứa tương tác người dùng–anime. Điểm tổng hợp
`anime.rating` khác với điểm từng người dùng trong `rating.csv`. Điểm **-1 nghĩa là
không có đánh giá**, không phải điểm không thích. Các kết quả bên dưới dùng toàn bộ
dữ liệu cung cấp. Những phản hồi được mô phỏng ở bài 12 được ghi rõ, không chèn vào CSV gốc.

## Cài đặt các hàm dùng cho phần Anime
Các hàm bên dưới nằm trực tiếp trong notebook. Các bài tiếp theo gọi lại chúng để tránh lặp code.
""")
    nb.module("anime_recommender.py")
    nb.exercise("Anime", 1, "Phân tích và làm sạch dữ liệu Anime", """
Đọc hai bảng; thống kê anime/users/ratings; kiểm tra thiếu, trùng và không hợp lệ;
chuyển `episodes` sang số; loại `-1` khỏi điểm tường minh; giải mã HTML trong tên.
Giữ `NaN` cho số tập/điểm tổng hợp chưa biết, giữ anime thiếu thể loại với vector rỗng.
Trùng cặp user–anime giữ dòng cuối **theo thứ tự file** vì không có timestamp.
Các anime đã xuất hiện với `-1` vẫn được tính là đã tương tác để tránh gợi ý lại.
""", r"""
a = AnimeRecommender()
anime_df, rating_df = a.df, a.ratings
table('anime_01_cleaning', pd.DataFrame(a.cleaning.items(), columns=['metric', 'value']))
display(anime_df[['anime_id', 'name', 'genre', 'type', 'episodes', 'rating', 'members']].head(10))
display(rating_df.head(10))
assert rating_df.rating.between(1, 10).all()
assert not rating_df.duplicated(['user_id', 'anime_id']).any()
print('Số ô thiếu sau xử lý:')
display(anime_df[['genre', 'type', 'episodes', 'rating']].isna().sum().to_frame('missing'))
anime_df.to_csv(RESULTS / 'anime_clean.csv', index=False, encoding='utf-8-sig')
metrics['anime_cleaning'] = a.cleaning
""", """Không biến điểm -1 thành 0 để tránh làm lệch sở thích. `episodes` chưa biết không
được mặc định là một tập. Bảng thống kê ghi rõ số dòng đầu vào và số đánh giá hợp lệ;
các nhóm loại bỏ có thể giao nhau nên không cộng các cột lỗi như các nhóm độc lập.""")
    nb.exercise("Anime", 2, "Phân tích phân bố thể loại Anime", """
Tách đa nhãn thể loại; thống kê số anime và rating trung bình theo thể loại;
hiển thị Top 20 và hai biểu đồ. Rating ở đây là điểm tổng hợp trong `anime.csv`.
""", r"""
genre_stats = anime_df[['anime_id', 'genres', 'rating']].explode('genres').dropna(subset=['genres'])
genre_stats = genre_stats.groupby('genres').agg(anime_count=('anime_id', 'nunique'),
                                               average_rating=('rating', 'mean')).sort_values('anime_count', ascending=False)
table('anime_02_genres', genre_stats.head(20).reset_index())
fig, ax = plt.subplots(figsize=(10, 6))
genre_stats.head(20).anime_count.sort_values().plot.barh(ax=ax, color='#38618c')
ax.set(title='Top 20 anime genres in the supplied catalog', xlabel='Number of anime', ylabel='Genre')
finish_figure('anime_genre_frequency')
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(genre_stats.anime_count, genre_stats.average_rating, alpha=.7, color='#38618c')
for genre in genre_stats.head(6).index:
    ax.annotate(genre, (genre_stats.at[genre, 'anime_count'], genre_stats.at[genre, 'average_rating']))
ax.set(title='Genre popularity and mean catalog rating', xlabel='Number of anime', ylabel='Mean rating (0–10)')
finish_figure('anime_genre_rating')
print(f'Thể loại xuất hiện nhiều nhất: {genre_stats.index[0]} ({genre_stats.iloc[0].anime_count:.0f} anime).')
""", """Một anime có nhiều thể loại nên tổng số lần xuất hiện thể loại có thể lớn hơn số anime.
Điểm trung bình bỏ qua điểm tổng hợp bị thiếu; tương quan quan sát được không chứng minh
thể loại là nguyên nhân của chất lượng. Thể loại hiếm có ít quan sát nên cần đọc cùng số lượng.""")
    nb.exercise("Anime", 3, "Hệ khuyến nghị Genre bằng TF-IDF", """
Chuẩn hóa từng nhãn thành một token (ví dụ `slice_of_life`), biểu diễn TF-IDF, tính
Cosine theo từng anime truy vấn. Hàm `recommend_by_genre(anime_name, top_n=10)` trả
về Top 10, loại chính anime đầu vào. Chạy Naruto, One Piece và Death Note.
""", r"""
print('Ma trận TF-IDF thưa:', a.genre_model.matrix.shape)
for title in ['Naruto', 'One Piece', 'Death Note']:
    result = a.recommend_by_genre(title)
    print('Anime đầu vào:', title)
    table('anime_03_' + clean_text(title).replace(' ', '_'), result[['anime_id', 'name', 'genre', 'rating', 'score']])
""", """Hai anime có cùng tập nhãn có thể đạt Cosine = 1 dù cốt truyện khác nhau.
Đây là giới hạn của biểu diễn chỉ bằng genre; không diễn giải điểm này thành xác suất yêu thích.
Vector không có nhãn không được tạo khuyến nghị giả có điểm tương đồng bằng 0.""")
    nb.exercise("Anime", 4, "So sánh CountVectorizer và TF-IDF", """
Huấn luyện hai mô hình trên cùng genre; so sánh Top 10, overlap, Jaccard, thời gian
xây dựng và truy vấn. Chọn 20 anime có thể loại bằng seed 42, không chọn theo kết quả.
""", r"""
anime_queries = rng.choice(anime_df.index[anime_df.genre_text.ne('')], size=20, replace=False)
anime_models, anime_timing, anime_agreement = model_comparison(anime_df, anime_df.genre_text, 'anime_id', anime_queries)
table('anime_04_timing', anime_timing)
table('anime_04_agreement', anime_agreement)
for kind, model in anime_models.items():
    i = a.row('Naruto')
    print(kind)
    display(rank(anime_df, model.scores(row=i), exclude=[i])[['name', 'genre', 'score']])
print('Overlap@10 trung bình:', round(anime_agreement.overlap_at_10.mean(), 4))
print('Jaccard@10 trung bình:', round(anime_agreement.jaccard_at_10.mean(), 4))
metrics['anime_models'] = anime_timing.to_dict('records')
metrics['anime_mean_overlap_at_10'] = float(anime_agreement.overlap_at_10.mean())
""", """TF-IDF giảm trọng số các thể loại phổ biến và tăng vai trò nhãn hiếm; Count chủ yếu
đo số nhãn chung đã chuẩn hóa theo độ dài vector. Overlap là mức đồng thuận giữa hai mô hình,
không phải độ chính xác. Chưa có nhãn relevance/validation để kết luận mô hình nào tốt hơn.""")
    nb.exercise("Anime", 5, "Khuyến nghị theo nhiều thể loại yêu thích", """
Hàm `recommend_by_genres(favorite_genres, top_n=10)` biến đổi danh sách thể loại
bằng vectorizer đã học. Cho phép loại thể loại không mong muốn và so sánh việc thêm/bớt nhãn.
""", r"""
favorite_genres = ['Action', 'Adventure', 'Fantasy']
genre_scenarios = {
    'base': (favorite_genres, []),
    'add_romance': (favorite_genres + ['Romance'], []),
    'remove_fantasy': (['Action', 'Adventure'], []),
    'exclude_horror': (favorite_genres, ['Horror']),
}
genre_results = {}
for label, (favorite, excluded) in genre_scenarios.items():
    result = a.recommend_by_genres(favorite, excluded_genres=excluded)
    genre_results[label] = result
    print(label, '— yêu thích:', favorite, '— loại:', excluded)
    table('anime_05_' + label, result[['name', 'genre', 'episodes', 'score']])
display(pd.DataFrame([{'scenario': key, **overlap(genre_results['base'].anime_id, result.anime_id)}
                      for key, result in genre_results.items()]))
""", """Thêm một thể loại làm đổi cả hướng lẫn chuẩn của vector truy vấn; Top 10 có thể thay đổi
ngay cả khi các anime vẫn chia sẻ nhiều nhãn cũ. Loại thể loại là bộ lọc cứng và được áp dụng
trước khi lấy Top N. Nhãn đầu vào không có trong dữ liệu được báo lỗi rõ ràng.""")
    nb.exercise("Anime", 6, "Xây dựng Metadata Soup cho Anime", """
Ghép `genre`, `type`, nhóm episodes/rating/members. Ngắn ≤12 tập, trung bình 13–50,
dài >50; điểm thấp <6, trung bình [6,8), cao ≥8; độ phổ biến theo Q25/Q75 của members.
Dữ liệu chưa biết có token riêng, không giả định là điểm thấp hay anime ngắn.
""", r"""
display(pd.DataFrame({'group': ['episodes', 'rating', 'members'],
    'rule': ['<=12: short; 13–50: medium; >50: long; missing: unknown',
             '<6: low; [6,8): medium; >=8: high; missing: unknown',
             f"Q25={a.cleaning['members_q25']:.0f}; Q75={a.cleaning['members_q75']:.0f}"]}))
table('anime_06_metadata', anime_df[['name', 'genre', 'type', 'episodes', 'rating', 'members',
                                     'episode_band', 'rating_band', 'member_band', 'metadata_soup']].head(15))
""", """Các ngưỡng được đề xuất minh bạch để có thể thay đổi và chạy lại. Nhóm members dựa trên
phân vị giúp thích ứng với độ lệch của phân phối, nhưng làm mất chi tiết chênh lệch trong cùng nhóm.
Đưa rating/members vào nội dung sẽ ưu tiên anime có chất lượng/phổ biến gần nhau, khác với mô hình genre thuần.""")
    nb.exercise("Anime", 7, "Khuyến nghị bằng Metadata và CountVectorizer", """
Vector hóa soup; nhận `anime_id` hoặc tên; tính Cosine và so sánh với mô hình genre bài 3.
""", r"""
anime_source = int(anime_df.iloc[a.row('Naruto')].anime_id)
metadata_recs = a.recommend_by_metadata(anime_source)
genre_recs = a.recommend_by_genre(anime_source)
for label, result in [('metadata', metadata_recs), ('genre', genre_recs)]:
    print(label)
    table('anime_07_' + label, result[['anime_id', 'name', 'genre', 'type', 'episodes', 'rating', 'members', 'score']])
display(pd.DataFrame([overlap(metadata_recs.anime_id, genre_recs.anime_id)]))
""", """So sánh cả số tập, loại và độ phổ biến trong hai bảng để giải thích khác biệt thực tế.
Cosine trên soup tính cả những thuộc tính đã phân nhóm, nên hai anime không trùng hoàn toàn
genre vẫn có thể được đề xuất nhờ cùng type và độ dài. Điểm giữa hai không gian không so trực tiếp.""")
    nb.exercise("Anime", 8, "Khuyến nghị theo thể loại và số tập", """
Dùng genre làm điểm tương đồng; type và số tập là metadata lọc ứng viên. Nhóm A chọn TV
≤12 tập; nhóm B chọn TV ≥50 tập, cùng sở thích Action–Adventure–Fantasy.
""", r"""
short_anime = a.recommend_by_genres(favorite_genres, max_episodes=12, anime_type='TV')
long_anime = a.recommend_by_genres(favorite_genres, min_episodes=50, anime_type='TV')
for label, result in [('short', short_anime), ('long', long_anime)]:
    print('Nhóm', label)
    table('anime_08_' + label, result[['name', 'genre', 'type', 'episodes', 'score']])
assert short_anime.episodes.le(12).all() and short_anime.type.eq('TV').all()
assert long_anime.episodes.ge(50).all() and long_anime.type.eq('TV').all()
""", """Bộ lọc đảm bảo thời lượng phù hợp ngay cả khi anime ngoài khoảng có điểm genre cao hơn.
Anime chưa biết số tập không thỏa ràng buộc số tập. Không dùng `episodes` như số phút xem;
đây chỉ là thước đo gần đúng về mức cam kết thời gian.""")
    nb.exercise("Anime", 9, "Hồ sơ sở thích từ lịch sử Rating", """
Ghép user–anime qua anime_id; dùng điểm ≥8 tạo hồ sơ bằng trung bình có trọng số
`w=r/10` của vector TF-IDF. Khuyến nghị Top 10 chưa từng xuất hiện trong lịch sử.
Chọn ba users có lượng đánh giá tích cực khác nhau, công bố ID và số lượng thực tế.
""", r"""
positive_counts = rating_df.loc[rating_df.rating.ge(8)].groupby('user_id').size().sort_values(kind='stable')
eligible = positive_counts[positive_counts.ge(5)]
anime_users = [int(eligible.index[int((len(eligible)-1)*q)]) for q in [.1, .5, .9]]
print('Ba user được chọn:', anime_users)
for uid in anime_users:
    vector, history = a.profile(uid)
    print(f'User {uid}: {len(a.user_history(uid))} đánh giá hợp lệ, {len(history)} đánh giá >=8')
    display(a.profile_genres(vector))
    result = a.recommend_for_user(uid)
    table(f'anime_09_user_{uid}', result[['anime_id', 'name', 'genre', 'rating', 'score']])
    seen_ids = set(a.seen.loc[a.seen.user_id.eq(uid), 'anime_id'])
    assert not seen_ids & set(result.anime_id)
""", """Đặc trưng anime được tra theo anime_id tương đương ghép bảng, tránh nhân bản metadata
trên hàng triệu dòng. User chưa có điểm ≥8 được hướng sang cold-start thay vì ngầm dùng
điểm -1. Việc chọn người dùng dựa trên lượng lịch sử, không dựa trên kết quả khuyến nghị.""")
    nb.exercise("Anime", 10, "Trọng số theo mức Rating", """
So sánh ba hồ sơ trên **cùng toàn bộ lịch sử hợp lệ**: trọng số đều; w=r/10;
và w=r−mean_user. Hồ sơ có trọng số chia cho tổng |w|; centered giữ ảnh hưởng âm của điểm thấp.
""", r"""
profile_user = anime_users[1]
weighted_results = {}
for method in ['unweighted', 'weighted', 'centered']:
    vector, history = a.profile(profile_user, method=method, positive_only=False)
    result = a.recommend_for_user(profile_user, method=method, positive_only=False)
    weighted_results[method] = result
    print('Phương pháp:', method, '— số đánh giá:', len(history))
    display(a.profile_genres(vector, 8))
    table('anime_10_' + method, result[['name', 'genre', 'score']])
display(pd.DataFrame([{'method': method, **overlap(weighted_results['unweighted'].anime_id, result.anime_id)}
                      for method, result in weighted_results.items()]))
display(a.user_history(profile_user).rating.value_counts().sort_index().to_frame('rating_count'))
""", """w=r/10 vẫn coi điểm thấp là tín hiệu dương yếu; centered cho điểm dưới trung bình tác động âm,
phù hợp khi user có thói quen chấm cao/thấp riêng. Nếu mọi điểm bằng nhau, centered cho vector 0
và cần dùng hồ sơ đều/cold-start; code báo rõ trường hợp này. Cosine của hồ sơ âm chỉ trả ứng viên có điểm dương.""")
    nb.exercise("Anime", 11, "Người dùng có nhiều nhóm sở thích", """
K-Means (k=2, n_init=10, random_state=42) trên vector anime được chấm ≥8;
Top 5 mỗi cụm, không trùng nhau; so sánh hồ sơ chung với hồ sơ nhiều cụm bằng độ đa dạng thể loại.
""", r"""
multi_recs, interest_profiles, multi_diversity = a.recommend_multi_interest(profile_user)
single_recs = a.recommend_for_user(profile_user)
table('anime_11_clusters', interest_profiles)
table('anime_11_multi', multi_recs[['name', 'genre', 'cluster', 'score']])
table('anime_11_single', single_recs[['name', 'genre', 'score']])
diversity_table = pd.DataFrame({'method': ['single_profile', 'multi_interest'],
                              'genre_jaccard_distance': [diversity(single_recs, 'genres'), multi_diversity],
                              'recommendation_count': [len(single_recs), len(multi_recs)]})
table('anime_11_diversity', diversity_table)
assert not multi_recs.anime_id.duplicated().any()
metrics['anime_diversity'] = diversity_table.to_dict('records')
print('Chênh lệch đa dạng (nhiều cụm − hồ sơ chung):', round(multi_diversity-diversity(single_recs, 'genres'), 4))
""", """Độ đa dạng là trung bình khoảng cách Jaccard giữa các cặp tập genre trong danh sách,
nằm trong [0,1]; cao hơn nghĩa là khác nhau nhiều hơn. Nhiều cụm không bảo đảm cải thiện
độ đa dạng cho mọi user, và đa dạng cao hơn cũng không tự động có nghĩa là chính xác hơn.""")
    nb.exercise("Anime", 12, "Cold-start và cập nhật hồ sơ", """
Khởi tạo từ ba genre, loại TV và khoảng 1–50 tập. Sau 3 phản hồi mô phỏng, trộn 50%
hồ sơ ban đầu với 50% hồ sơ phản hồi, w=(r−5.5)/4.5. Giữ bộ lọc, loại anime đã phản hồi;
đo thay đổi Top 10 bằng overlap và Jaccard.
""", r"""
cold_before = a.cold_start(favorite_genres, anime_type='TV', min_episodes=1, max_episodes=50)
simulated_feedback = [(20, 9), (1735, 8), (1535, 4)]
print('PHẢN HỒI MÔ PHỎNG, không phải dữ liệu đánh giá quan sát được:')
display(pd.DataFrame([{'anime_id': item, 'name': anime_df.iloc[a.row(item)]['name'], 'simulated_rating': value}
                      for item, value in simulated_feedback]))
cold_after = a.cold_start(favorite_genres, anime_type='TV', min_episodes=1, max_episodes=50,
                          new_ratings=simulated_feedback)
table('anime_12_before', cold_before[['anime_id', 'name', 'genre', 'type', 'episodes', 'score']])
table('anime_12_after', cold_after[['anime_id', 'name', 'genre', 'type', 'episodes', 'score']])
cold_change = overlap(cold_before.anime_id, cold_after.anime_id)
display(pd.DataFrame([cold_change]))
print('Số mục mới xuất hiện:', len(set(cold_after.anime_id)-set(cold_before.anime_id)))
assert not {x[0] for x in simulated_feedback} & set(cold_after.anime_id)
metrics['anime_cold_start_change'] = cold_change
# Release the largest interaction tables before moving to the next chapter.
del rating_df, a
gc.collect()
""", """Phản hồi làm đổi hồ sơ mà không fit lại vectorizer. Điểm thấp tạo hướng âm, giúp giảm
ảnh hưởng của thể loại user vừa không thích. Ràng buộc số tập/type tiếp tục có hiệu lực sau cập nhật.
Đây là mô phỏng thích ứng, chưa có đánh giá trên người dùng thật hay test set tách riêng.""")
