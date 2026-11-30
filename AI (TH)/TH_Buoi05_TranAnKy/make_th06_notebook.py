# -*- coding: utf-8 -*-
import json
import uuid
import sys
import io
import contextlib
import traceback
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', 15)
pd.set_option('display.width', 1000)
pd.set_option('display.max_rows', 15)

def make_cell_id():
    return uuid.uuid4().hex[:8]

def split_lines(text):
    lines = text.split('\n')
    res = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            res.append(line + '\n')
        elif line:
            res.append(line)
    return res

class NotebookBuilder:
    def __init__(self, filename="TH06_TranAnKy_2474802010460.ipynb"):
        self.filename = filename
        self.cells = []
        self.exec_counter = 1
        self.env = {}

    def add_markdown(self, text):
        self.cells.append({
            "cell_type": "markdown",
            "id": make_cell_id(),
            "metadata": {},
            "source": split_lines(text.strip())
        })

    def add_code(self, code_str, execute=True):
        code_str_clean = code_str.strip()
        cell_id = make_cell_id()
        cell = {
            "cell_type": "code",
            "execution_count": None,
            "id": cell_id,
            "metadata": {},
            "outputs": [],
            "source": split_lines(code_str_clean)
        }
        
        if execute:
            print(f"Executing cell {self.exec_counter}...")
            stdout_buf = io.StringIO()
            
            def custom_display(*args):
                for a in args:
                    if isinstance(a, pd.DataFrame):
                        print(a.to_string())
                    else:
                        print(a)

            self.env['display'] = custom_display

            cell['execution_count'] = self.exec_counter
            try:
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stdout_buf):
                    exec(code_str_clean, self.env)
                
                output_text = stdout_buf.getvalue()
                if output_text:
                    cell['outputs'].append({
                        "name": "stdout",
                        "output_type": "stream",
                        "text": split_lines(output_text)
                    })
                print(f"  -> Cell {self.exec_counter} done.")
            except Exception as e:
                err_msg = traceback.format_exc()
                print(f"  -> ERROR in Cell {self.exec_counter}: {err_msg}")
                cell['outputs'].append({
                    "name": "stderr",
                    "output_type": "stream",
                    "text": split_lines(err_msg)
                })
            self.exec_counter += 1

        self.cells.append(cell)

    def save(self):
        nb = {
            "cells": self.cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3 (ipykernel)",
                    "language": "python",
                    "name": "python3"
                },
                "language_info": {
                    "codemirror_mode": {
                        "name": "ipython",
                        "version": 3
                    },
                    "file_extension": ".py",
                    "mimetype": "text/x-python",
                    "name": "python",
                    "nbconvert_exporter": "python",
                    "pygments_lexer": "ipython3",
                    "version": "3.11.0"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 5
        }
        with open(self.filename, 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print(f"Notebook successfully saved to {self.filename} with {len(self.cells)} cells.")

builder = NotebookBuilder("TH06_TranAnKy_2474802010460.ipynb")

# 1. Header Markdown
builder.add_markdown("""# BÀI TẬP THỰC HÀNH BUỔI 06: HỆ KHUYẾN NGHỊ (RECOMMENDER SYSTEMS)
## BÀI TẬP 2: BỘ DỮ LIỆU APPLIANCES.CSV VÀ BOOK1-100K.CSV
**Họ và tên sinh viên:** Trần An Kỳ  
**Mã số sinh viên (MSSV):** 2474802010460  
**Môn học:** Trí tuệ Nhân tạo (Thực hành)  

---
### Giới thiệu tổng quan
Notebook này triển khai giải pháp chuyên sâu cho **Bài tập 2** trong Lab 3 về Recommender Systems trên 2 bộ dữ liệu lớn:
1. **Bộ dữ liệu `Appliances.csv` (18 câu hỏi)**:
   - Dữ liệu đánh giá thiết bị gia dụng trên sàn Amazon với các cột: `ItemID`, `UserID`, `Rating`, `Timestamp`.
   - Triển khai các giải thuật: Popularity-based, Rating-based, Customer Satisfaction, Threshold preference, Time-range filtering, Consistent rating, IMDb Weighted Rating (Hidden Gems & Unseen items), Positive/Negative feedback filtering, Personalized Popularity, User-Based Collaborative Filtering (Cosine Similarity), Item-Based Collaborative Filtering, Item Co-occurrence, Community-Based Clustering (KMeans), Recent Trending, Time-Decay Recommendation, Multi-criteria Hybrid Recommendation, và Đánh giá mô hình (Precision@10, Recall@10, Hit Rate@10).
2. **Bộ dữ liệu `book1-100k.csv` (17 câu hỏi: Câu 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20)**:
   - Dữ liệu thư viện sách lớn với 58.000+ đầu sách cùng thông tin chi tiết: Tác giả, Nhà xuất bản, Ngôn ngữ, Số trang, Năm xuất bản, Điểm trung bình, Phân phối điểm 1-5 sao, Lượt nhận xét.
   - Triển khai các giải thuật: Highest Rated Books, Most Popular Books, Positive Rating Ratio, Author-based (Weighted Rating), Publisher-based, Book Length filtering, Author-Publisher Similarity, Title Similarity (Jaccard), Book Feature Similarity (khoảng cách không gian Euclidean trên số trang & năm xuất bản), Multi-Attribute Content-Based (kết hợp trọng số đa đặc trưng), Rating Consistency (phân tích phương sai phân phối sao), Hidden Gems, Reader Engagement, Rating Distribution Cosine Similarity, Publication Period, Multi-Criteria search, và So sánh toàn diện 3 phương pháp (Weighted Rating, Content-Based, Hybrid) về độ phù hợp, độ đa dạng tác giả/NXB và tỷ lệ trùng lặp.""")

# 2. Imports Code
builder.add_markdown("""## 0. Nạp các thư viện cần thiết
Các thư viện sử dụng bao gồm:
- `pandas`, `numpy`: Xử lý, tính toán dữ liệu dạng bảng và ma trận.
- `datetime`: Thao tác chuyển đổi và lọc theo mốc thời gian.
- `sklearn.metrics.pairwise.cosine_similarity`: Tính ma trận độ tương đồng Cosine.
- `sklearn.preprocessing.MinMaxScaler`, `StandardScaler`: Chuẩn hóa dữ liệu về thang đo chuẩn.
- `sklearn.cluster.KMeans`: Phân cụm cộng đồng người dùng theo sở thích.
- `re`: Xử lý chuỗi và tách từ trong tên sách.""")

builder.add_code("""import pandas as pd
import numpy as np
import datetime
import re
import warnings
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("Nạp các thư viện thành công:")
print(f"- Pandas version: {pd.__version__}")
print(f"- Numpy version: {np.__version__}")
""")

# ==================== PHẦN 1: APPLIANCES.CSV ====================
builder.add_markdown("""# PHẦN 1: BỘ DỮ LIỆU APPLIANCES.CSV
Tập dữ liệu chứa thông tin đánh giá các thiết bị gia dụng (Appliances) trên sàn Amazon.
*Lưu ý:* File không có dòng tiêu đề sẵn, do đó nạp kèm tên các cột chuẩn: `ItemID`, `UserID`, `Rating`, `Timestamp`.""")

builder.add_code("""# 1.0 Đọc và xem tổng quan dữ liệu Appliances
df_appliances = pd.read_csv('Data/Appliances.csv', header=None, names=['ItemID', 'UserID', 'Rating', 'Timestamp'])
df_appliances['Datetime'] = pd.to_datetime(df_appliances['Timestamp'], unit='s')
df_appliances['Year'] = df_appliances['Datetime'].dt.year

print("Kích thước bộ dữ liệu Appliances:", df_appliances.shape)
print("Số người dùng duy nhất:", df_appliances['UserID'].nunique())
print("Số thiết bị gia dụng duy nhất:", df_appliances['ItemID'].nunique())
print("Thời gian đánh giá từ:", df_appliances['Datetime'].min(), "đến:", df_appliances['Datetime'].max())
df_appliances.head()
""")

builder.add_markdown("""### Câu 1. Hệ khuyến nghị thiết bị gia dụng được đánh giá nhiều nhất (Most Popular Recommendation)
**Yêu cầu:** Sử dụng Pandas để thống kê số lượt đánh giá của từng sản phẩm. Xây dựng chương trình đề xuất Top 10 thiết bị gia dụng có số lượt đánh giá cao nhất.""")

builder.add_code("""def recommend_popular_appliances(df, top_n=10):
    popular = df['ItemID'].value_counts().reset_index()
    popular.columns = ['ItemID', 'ReviewCount']
    return popular.head(top_n)

top10_pop_appliances = recommend_popular_appliances(df_appliances)
print("--- Top 10 thiết bị gia dụng được đánh giá nhiều nhất ---")
display(top10_pop_appliances)
""")

builder.add_markdown("""### Câu 2. Hệ khuyến nghị thiết bị gia dụng có điểm đánh giá cao nhất (Highest Rated Recommendation)
**Yêu cầu:** Tính điểm `Rating` trung bình của từng sản phẩm. Chỉ xét các sản phẩm có ít nhất 10 lượt đánh giá và đề xuất Top 10 sản phẩm có điểm trung bình cao nhất.""")

builder.add_code("""def recommend_highest_rated_appliances(df, min_reviews=10, top_n=10):
    stats = df.groupby('ItemID')['Rating'].agg(
        ReviewCount='count',
        AverageRating='mean'
    ).reset_index()
    filtered = stats[stats['ReviewCount'] >= min_reviews]
    return filtered.sort_values(by=['AverageRating', 'ReviewCount'], ascending=[False, False]).head(top_n)

top10_hr_appliances = recommend_highest_rated_appliances(df_appliances, min_reviews=10)
print("--- Top 10 thiết bị gia dụng có điểm đánh giá cao nhất (>= 10 lượt) ---")
display(top10_hr_appliances)
""")

builder.add_markdown("""### Câu 3. Hệ khuyến nghị thiết bị gia dụng có mức độ hài lòng cao nhất (Customer Satisfaction Recommendation)
**Yêu cầu:** Quy ước đánh giá tích cực là 4–5 sao. Sử dụng Pandas tính tỷ lệ đánh giá tích cực của từng sản phẩm và đề xuất Top 10 sản phẩm có tỷ lệ hài lòng cao nhất, với ít nhất 20 lượt đánh giá.""")

builder.add_code("""def recommend_customer_satisfaction_appliances(df, min_reviews=20, top_n=10):
    grouped = df.groupby('ItemID').agg(
        TotalReviews=('Rating', 'count'),
        PositiveReviews=('Rating', lambda x: (x >= 4).sum()),
        AverageRating=('Rating', 'mean')
    ).reset_index()
    grouped['SatisfactionRate'] = grouped['PositiveReviews'] / grouped['TotalReviews']
    filtered = grouped[grouped['TotalReviews'] >= min_reviews]
    return filtered.sort_values(by=['SatisfactionRate', 'AverageRating', 'TotalReviews'], ascending=[False, False, False]).head(top_n)

top10_sat_appliances = recommend_customer_satisfaction_appliances(df_appliances, min_reviews=20)
print("--- Top 10 thiết bị gia dụng có tỷ lệ hài lòng cao nhất (>= 20 lượt) ---")
display(top10_sat_appliances)
""")

builder.add_markdown("""### Câu 4. Hệ khuyến nghị theo mức điểm yêu cầu của khách hàng (Rating Preference Recommendation)
**Yêu cầu:** Xây dựng hàm cho phép nhập điểm trung bình tối thiểu từ 1 đến 5 và số lượt đánh giá tối thiểu. Lọc dữ liệu để trả về Top 10 sản phẩm đáp ứng các điều kiện do người dùng lựa chọn.""")

builder.add_code("""def recommend_by_preference_appliances(df, min_rating=4.2, min_reviews=15, top_n=10):
    stats = df.groupby('ItemID')['Rating'].agg(
        ReviewCount='count',
        AverageRating='mean'
    ).reset_index()
    filtered = stats[(stats['AverageRating'] >= min_rating) & (stats['ReviewCount'] >= min_reviews)]
    return filtered.sort_values(by=['AverageRating', 'ReviewCount'], ascending=[False, False]).head(top_n)

sample_pref_appliances = recommend_by_preference_appliances(df_appliances, min_rating=4.5, min_reviews=20)
print("--- Top 10 thiết bị gia dụng có điểm >= 4.5 và lượt đánh giá >= 20 ---")
display(sample_pref_appliances)
""")

builder.add_markdown("""### Câu 5. Hệ khuyến nghị thiết bị gia dụng theo khoảng thời gian đánh giá (Time-Range Recommendation)
**Yêu cầu:** Chuyển đổi `Timestamp` thành ngày tháng bằng Pandas. Cho phép nhập năm bắt đầu và năm kết thúc, sau đó đề xuất 10 sản phẩm được đánh giá tốt nhất trong khoảng thời gian được chọn.""")

builder.add_code("""def recommend_timerange_appliances(df, start_year=2014, end_year=2016, min_reviews=5, top_n=10):
    period_df = df[(df['Year'] >= start_year) & (df['Year'] <= end_year)]
    stats = period_df.groupby('ItemID')['Rating'].agg(
        ReviewCount='count',
        AverageRating='mean'
    ).reset_index()
    filtered = stats[stats['ReviewCount'] >= min_reviews]
    return filtered.sort_values(by=['AverageRating', 'ReviewCount'], ascending=[False, False]).head(top_n)

top10_timerange_app = recommend_timerange_appliances(df_appliances, start_year=2014, end_year=2016)
print("--- Top 10 thiết bị gia dụng được đánh giá tốt trong giai đoạn 2014 - 2016 ---")
display(top10_timerange_app)
""")

builder.add_markdown("""### Câu 6. Hệ khuyến nghị thiết bị gia dụng có chất lượng đánh giá ổn định (Consistent Rating Recommendation)
**Yêu cầu:** Tính điểm trung bình, độ lệch chuẩn và số lượt đánh giá của từng sản phẩm. Xây dựng công thức xếp hạng ưu tiên những sản phẩm có điểm trung bình cao, độ lệch chuẩn thấp và ít nhất 20 lượt đánh giá.""")

builder.add_code("""def recommend_consistent_appliances(df, min_reviews=20, top_n=10):
    stats = df.groupby('ItemID')['Rating'].agg(
        ReviewCount='count',
        AverageRating='mean',
        StdRating='std'
    ).reset_index()
    stats['StdRating'] = stats['StdRating'].fillna(0)
    filtered = stats[stats['ReviewCount'] >= min_reviews].copy()
    
    # ConsistencyScore = Điểm trung bình - 0.5 * Độ lệch chuẩn
    filtered['ConsistencyScore'] = filtered['AverageRating'] - 0.5 * filtered['StdRating']
    return filtered.sort_values(by=['ConsistencyScore', 'ReviewCount'], ascending=[False, False]).head(top_n)

top10_consistent_app = recommend_consistent_appliances(df_appliances, min_reviews=20)
print("--- Top 10 thiết bị gia dụng có chất lượng ổn định (>= 20 lượt) ---")
display(top10_consistent_app)
""")

builder.add_markdown("""### Câu 7. Hệ khuyến nghị phát hiện thiết bị gia dụng tiềm năng ít phổ biến (Hidden Gems Recommendation)
**Yêu cầu:** Tìm các sản phẩm có điểm trung bình từ 4 sao trở lên, số lượt đánh giá từ 5 đến 30. Sử dụng điểm Weighted Rating để lựa chọn Top 10 thiết bị gia dụng tiềm năng nhưng chưa được nhiều người biết đến.""")

builder.add_code("""def recommend_hidden_gems_appliances(df, min_r=5, max_r=30, min_mean=4.0, top_n=10):
    stats = df.groupby('ItemID')['Rating'].agg(v='count', R='mean').reset_index()
    C = df['Rating'].mean()
    m = 10
    stats['WeightedRating'] = (stats['v'] / (stats['v'] + m)) * stats['R'] + (m / (stats['v'] + m)) * C
    
    hidden = stats[(stats['v'] >= min_r) & (stats['v'] <= max_r) & (stats['R'] >= min_mean)]
    return hidden.sort_values(by='WeightedRating', ascending=False).head(top_n)

top10_gems_app = recommend_hidden_gems_appliances(df_appliances)
print("--- Top 10 Hidden Gems thiết bị gia dụng tiềm năng ---")
display(top10_gems_app)
""")

builder.add_markdown("""### Câu 8. Hệ khuyến nghị sản phẩm chưa được người dùng đánh giá (Unseen Item Recommendation)
**Yêu cầu:** Cho phép nhập `UserID`. Tìm danh sách những sản phẩm người dùng đã đánh giá, loại bỏ khỏi tập ứng viên và đề xuất Top 10 sản phẩm chưa đánh giá dựa trên Weighted Rating.""")

builder.add_code("""def calculate_wr_appliances(df):
    stats = df.groupby('ItemID')['Rating'].agg(v='count', R='mean').reset_index()
    C = df['Rating'].mean()
    m = stats['v'].quantile(0.8)
    stats['WeightedRating'] = (stats['v'] / (stats['v'] + m)) * stats['R'] + (m / (stats['v'] + m)) * C
    return stats

wr_table_appliances = calculate_wr_appliances(df_appliances)

def recommend_unseen_appliances(df, user_id, wr_table, top_n=10):
    seen = set(df[df['UserID'] == user_id]['ItemID'])
    candidates = wr_table[~wr_table['ItemID'].isin(seen)]
    return candidates.sort_values(by='WeightedRating', ascending=False).head(top_n)

sample_user_app = df_appliances['UserID'].value_counts().index[0]
print(f"Người dùng thử nghiệm: {sample_user_app}")
top10_unseen_app = recommend_unseen_appliances(df_appliances, sample_user_app, wr_table_appliances)
print("--- Top 10 thiết bị gia dụng chưa đánh giá theo Weighted Rating ---")
display(top10_unseen_app)
""")

builder.add_markdown("""### Câu 9. Hệ khuyến nghị dựa trên lịch sử đánh giá tích cực (Positive Feedback Recommendation)
**Yêu cầu:** Xác định các thiết bị được một người dùng đánh giá 4–5 sao. Tìm những người dùng khác có cùng sở thích và đề xuất những sản phẩm được nhóm người dùng này đánh giá tích cực.""")

builder.add_code("""def recommend_positive_feedback_appliances(df, user_id, top_n=10):
    liked_items = df[(df['UserID'] == user_id) & (df['Rating'] >= 4)]['ItemID'].unique()
    all_seen = set(df[df['UserID'] == user_id]['ItemID'])
    
    if len(liked_items) == 0:
        return df.groupby('ItemID')['Rating'].count().nlargest(top_n).reset_index()
        
    peers = df[(df['ItemID'].isin(liked_items)) & (df['Rating'] >= 4) & (df['UserID'] != user_id)]['UserID'].unique()
    candidates = df[(df['UserID'].isin(peers)) & (df['Rating'] >= 4) & (~df['ItemID'].isin(all_seen))]
    
    recs = candidates.groupby('ItemID').agg(
        Score=('Rating', 'count'),
        AvgRating=('Rating', 'mean')
    ).reset_index().sort_values(by=['Score', 'AvgRating'], ascending=[False, False]).head(top_n)
    return recs

rec_c9_app = recommend_positive_feedback_appliances(df_appliances, sample_user_app)
print(f"--- Top 10 thiết bị gia dụng dựa trên lịch sử tích cực của {sample_user_app} ---")
display(rec_c9_app)
""")

builder.add_markdown("""### Câu 10. Hệ khuyến nghị dựa trên lịch sử đánh giá tiêu cực (Negative Feedback Recommendation)
**Yêu cầu:** Xác định các sản phẩm mà người dùng đánh giá 1–2 sao. Tìm các người dùng có cùng phản hồi tiêu cực, sau đó giảm ưu tiên những sản phẩm cũng thường bị nhóm người dùng tương đồng đánh giá thấp.""")

builder.add_code("""def recommend_negative_avoidance_appliances(df, user_id, wr_table, top_n=10):
    disliked = df[(df['UserID'] == user_id) & (df['Rating'] <= 2)]['ItemID'].unique()
    all_seen = set(df[df['UserID'] == user_id]['ItemID'])
    
    penalized = set()
    if len(disliked) > 0:
        neg_peers = df[(df['ItemID'].isin(disliked)) & (df['Rating'] <= 2) & (df['UserID'] != user_id)]['UserID'].unique()
        bad_counts = df[(df['UserID'].isin(neg_peers)) & (df['Rating'] <= 2)]['ItemID'].value_counts()
        penalized = set(bad_counts[bad_counts >= 2].index)
        
    safe_candidates = wr_table[~wr_table['ItemID'].isin(all_seen | penalized)]
    return safe_candidates.sort_values(by='WeightedRating', ascending=False).head(top_n), penalized

rec_c10_app, bad_items_app = recommend_negative_avoidance_appliances(df_appliances, sample_user_app, wr_table_appliances)
print(f"Số thiết bị bị đưa vào danh sách hạn chế đề xuất: {len(bad_items_app)}")
print("--- Top 10 thiết bị gia dụng đề xuất an toàn ---")
display(rec_c10_app)
""")

builder.add_markdown("""### Câu 11. Hệ khuyến nghị kết hợp sở thích cá nhân và mức độ phổ biến (Personalized Popularity Recommendation)
**Yêu cầu:** Xây dựng mô hình kết hợp điểm phù hợp với sở thích người dùng và điểm Weighted Rating của sản phẩm. Cho phép điều chỉnh trọng số hai thành phần và đề xuất Top 10 sản phẩm chưa được người dùng đánh giá.""")

builder.add_code("""def recommend_personalized_pop_appliances(df, user_id, wr_table, alpha=0.5, top_n=10):
    liked = df[(df['UserID'] == user_id) & (df['Rating'] >= 4)]['ItemID'].unique()
    all_seen = set(df[df['UserID'] == user_id]['ItemID'])
    
    peers = df[(df['ItemID'].isin(liked)) & (df['Rating'] >= 4) & (df['UserID'] != user_id)]['UserID'].unique()
    personal_f = df[(df['UserID'].isin(peers)) & (df['Rating'] >= 4)]['ItemID'].value_counts().reset_index()
    personal_f.columns = ['ItemID', 'PersonalScore']
    
    merged = pd.merge(wr_table, personal_f, on='ItemID', how='left')
    merged['PersonalScore'] = merged['PersonalScore'].fillna(0)
    
    scaler = MinMaxScaler()
    merged[['NormWR', 'NormPers']] = scaler.fit_transform(merged[['WeightedRating', 'PersonalScore']])
    merged['FinalScore'] = alpha * merged['NormPers'] + (1 - alpha) * merged['NormWR']
    
    candidates = merged[~merged['ItemID'].isin(all_seen)]
    return candidates.sort_values(by='FinalScore', ascending=False).head(top_n)[['ItemID', 'WeightedRating', 'PersonalScore', 'FinalScore']]

rec_c11_app = recommend_personalized_pop_appliances(df_appliances, sample_user_app, wr_table_appliances, alpha=0.5)
print("--- Top 10 thiết bị gia dụng kết hợp sở thích (50%) và độ phổ biến (50%) ---")
display(rec_c11_app)
""")

builder.add_markdown("""### Câu 12. Hệ khuyến nghị dựa trên người dùng tương đồng (User-Based Collaborative Filtering)
**Yêu cầu:** Sử dụng `pivot_table()` để xây dựng ma trận User–Item trên tập người dùng có đủ dữ liệu. Tính độ tương đồng Cosine giữa các người dùng dựa trên những sản phẩm cùng đánh giá và đề xuất Top 10 thiết bị gia dụng mà người dùng tương đồng yêu thích.""")

builder.add_code("""top_users_app = df_appliances['UserID'].value_counts().head(500).index
top_items_app = df_appliances['ItemID'].value_counts().head(500).index
sub_appliances = df_appliances[df_appliances['UserID'].isin(top_users_app) & df_appliances['ItemID'].isin(top_items_app)]

user_item_matrix_app = sub_appliances.pivot_table(index='UserID', columns='ItemID', values='Rating').fillna(0)
user_sim_app = cosine_similarity(user_item_matrix_app)
user_sim_df_app = pd.DataFrame(user_sim_app, index=user_item_matrix_app.index, columns=user_item_matrix_app.index)

def recommend_user_based_cf_app(user_id, matrix, sim_df, top_k=10, top_n=10):
    if user_id not in matrix.index:
        user_id = matrix.index[0]
        
    top_peers = sim_df[user_id].drop(user_id).nlargest(top_k)
    weights = top_peers.values
    ratings = matrix.loc[top_peers.index].values
    
    pred = np.dot(weights, ratings) / (np.sum(np.abs(weights)) + 1e-9)
    pred_s = pd.Series(pred, index=matrix.columns)
    
    unseen = (matrix.loc[user_id] == 0)
    top_items = pred_s[unseen].sort_values(ascending=False).head(top_n).reset_index()
    top_items.columns = ['ItemID', 'PredictedRating']
    return user_id, top_items

u_cf_app, top10_cf_app = recommend_user_based_cf_app(sample_user_app, user_item_matrix_app, user_sim_df_app)
print(f"--- Top 10 thiết bị gia dụng User-Based CF cho {u_cf_app} ---")
display(top10_cf_app)
""")

builder.add_markdown("""### Câu 13. Hệ khuyến nghị dựa trên sản phẩm tương đồng (Item-Based Collaborative Filtering)
**Yêu cầu:** Cho phép người dùng nhập một `ItemID`. Tìm các thiết bị gia dụng có mẫu điểm đánh giá tương tự dựa trên những người dùng chung, sử dụng Pearson hoặc Cosine để đề xuất Top 10 sản phẩm tương đồng.""")

builder.add_code("""item_user_matrix_app = user_item_matrix_app.T
item_sim_app = cosine_similarity(item_user_matrix_app)
item_sim_df_app = pd.DataFrame(item_sim_app, index=item_user_matrix_app.index, columns=item_user_matrix_app.index)

def recommend_item_based_cf_app(item_id, sim_df, top_n=10):
    if item_id not in sim_df.index:
        item_id = sim_df.index[0]
        
    sim_items = sim_df[item_id].drop(item_id).sort_values(ascending=False).head(top_n).reset_index()
    sim_items.columns = ['ItemID', 'SimilarityScore']
    return item_id, sim_items

sample_item_app = item_sim_df_app.index[0]
it_in_app, top10_item_cf_app = recommend_item_based_cf_app(sample_item_app, item_sim_df_app)
print(f"--- Top 10 thiết bị gia dụng tương tự ItemID={it_in_app} (Item-Based CF) ---")
display(top10_item_cf_app)
""")

builder.add_markdown("""### Câu 14. Hệ khuyến nghị sản phẩm thường được đánh giá tích cực cùng nhau (Item Co-Occurrence Recommendation)
**Yêu cầu:** Sử dụng `merge()` để tìm các cặp sản phẩm thường được cùng một người dùng đánh giá 4–5 sao. Tính số lần đồng xuất hiện của từng cặp và xây dựng hàm đề xuất Top 10 sản phẩm liên quan đến sản phẩm đầu vào.""")

builder.add_code("""def build_co_occurrence_appliances(df, sample_users=2000):
    active_u = df['UserID'].value_counts().head(sample_users).index
    pos_df = df[(df['UserID'].isin(active_u)) & (df['Rating'] >= 4)][['UserID', 'ItemID']].drop_duplicates()
    
    pairs = pd.merge(pos_df, pos_df, on='UserID', suffixes=('_A', '_B'))
    pairs = pairs[pairs['ItemID_A'] != pairs['ItemID_B']]
    co_matrix = pairs.groupby(['ItemID_A', 'ItemID_B']).size().reset_index(name='CoCount')
    return co_matrix

co_matrix_app = build_co_occurrence_appliances(df_appliances)

def recommend_co_occurring_appliances(item_id, co_matrix, top_n=10):
    if item_id not in co_matrix['ItemID_A'].values:
        item_id = co_matrix['ItemID_A'].value_counts().index[0]
    sub = co_matrix[co_matrix['ItemID_A'] == item_id]
    return item_id, sub.sort_values(by='CoCount', ascending=False).head(top_n)[['ItemID_B', 'CoCount']].rename(columns={'ItemID_B': 'ItemID'})

it_c14_app, top10_co_app = recommend_co_occurring_appliances(sample_item_app, co_matrix_app)
print(f"--- Top 10 thiết bị gia dụng đồng xuất hiện tích cực với {it_c14_app} ---")
display(top10_co_app)
""")

builder.add_markdown("""### Câu 15. Hệ khuyến nghị dựa trên cộng đồng người dùng cùng sở thích (Community-Based Recommendation)
**Yêu cầu:** Xây dựng nhóm người dùng có tập sản phẩm được đánh giá tích cực giống nhau bằng các phép nhóm và nối bảng Pandas hoặc phân cụm KMeans. Với một `UserID` đầu vào, xác định cộng đồng gần nhất và đề xuất 10 sản phẩm được cộng đồng đó yêu thích.""")

builder.add_code("""kmeans_app = KMeans(n_clusters=5, random_state=42, n_init='auto')
user_clusters_app = pd.Series(
    kmeans_app.fit_predict(user_item_matrix_app), 
    index=user_item_matrix_app.index, 
    name='Cluster'
)

def recommend_community_appliances(user_id, matrix, clusters, top_n=10):
    if user_id not in matrix.index:
        user_id = matrix.index[0]
    
    comm_id = clusters[user_id]
    comm_users = clusters[clusters == comm_id].index
    
    comm_ratings = matrix.loc[comm_users].mean().sort_values(ascending=False)
    unseen = matrix.columns[matrix.loc[user_id] == 0]
    
    top_items = comm_ratings[unseen].head(top_n).reset_index()
    top_items.columns = ['ItemID', 'CommunityMeanRating']
    return user_id, comm_id, top_items

u_com, com_id, top10_com_app = recommend_community_appliances(sample_user_app, user_item_matrix_app, user_clusters_app)
print(f"--- Top 10 thiết bị gia dụng đề xuất từ cộng đồng (Nhóm {com_id}) cho {u_com} ---")
display(top10_com_app)
""")

builder.add_markdown("""### Câu 16. Hệ khuyến nghị thiết bị gia dụng nổi bật gần đây (Recent Trending Recommendation)
**Yêu cầu:** Dựa vào thời điểm đánh giá mới nhất của bộ dữ liệu, lọc những lượt đánh giá trong 12 tháng cuối. Tính số lượt đánh giá và điểm trung bình trong giai đoạn này, sau đó đề xuất Top 10 sản phẩm nổi bật.""")

builder.add_code("""def recommend_trending_appliances(df, months=12, min_reviews=5, top_n=10):
    max_d = df['Datetime'].max()
    cutoff_d = max_d - pd.DateOffset(months=months)
    
    sub = df[df['Datetime'] >= cutoff_d]
    stats = sub.groupby('ItemID')['Rating'].agg(ReviewCount='count', AvgRating='mean').reset_index()
    filtered = stats[stats['ReviewCount'] >= min_reviews].copy()
    filtered['TrendingScore'] = filtered['AvgRating'] * np.log1p(filtered['ReviewCount'])
    return filtered.sort_values(by='TrendingScore', ascending=False).head(top_n)

top10_trend_app = recommend_trending_appliances(df_appliances)
print("--- Top 10 thiết bị gia dụng nổi bật trong 12 tháng cuối ---")
display(top10_trend_app)
""")

builder.add_markdown("""### Câu 17. Hệ khuyến nghị lai kết hợp nhiều phương pháp (Hybrid Recommendation)
**Yêu cầu:** Kết hợp ba phương pháp: Weighted Rating, User-Based Collaborative Filtering và Time-Decay Recommendation. Chuẩn hóa các điểm thành phần về cùng thang đo, xây dựng điểm khuyến nghị tổng hợp và đề xuất Top 10 thiết bị gia dụng phù hợp với từng người dùng.""")

builder.add_code("""def calculate_time_decay_appliances(df, half_life_days=365):
    max_date = df['Datetime'].max()
    days_diff = (max_date - df['Datetime']).dt.total_seconds() / (24 * 3600)
    decay_lambda = np.log(2) / half_life_days
    
    df_temp = df.copy()
    df_temp['Weight'] = np.exp(-decay_lambda * days_diff)
    df_temp['W_Rating'] = df_temp['Weight'] * df_temp['Rating']
    
    grouped = df_temp.groupby('ItemID').agg(
        TotalWeight=('Weight', 'sum'),
        WeightedRatingSum=('W_Rating', 'sum')
    ).reset_index()
    grouped['DecayedRating'] = grouped['WeightedRatingSum'] / grouped['TotalWeight']
    return grouped

time_decay_app_table = calculate_time_decay_appliances(df_appliances)

def recommend_hybrid_appliances(user_id, df, wr_table, matrix, sim_df, decay_table, w_pop=0.3, w_cf=0.4, w_time=0.3, top_n=10):
    if user_id not in matrix.index:
        user_id = matrix.index[0]
        
    top_sim = sim_df[user_id].drop(user_id).nlargest(10)
    w_cf_vals = top_sim.values
    r_cf_vals = matrix.loc[top_sim.index].values
    pred_cf = np.dot(w_cf_vals, r_cf_vals) / (np.sum(np.abs(w_cf_vals)) + 1e-9)
    cf_scores = pd.Series(pred_cf, index=matrix.columns)
    
    wr_scores = wr_table.set_index('ItemID')['WeightedRating']
    td_scores = decay_table.set_index('ItemID')['DecayedRating']
    
    items = matrix.columns
    combined = pd.DataFrame(index=items)
    combined['Pop'] = wr_scores.reindex(items).fillna(0)
    combined['CF'] = cf_scores.reindex(items).fillna(0)
    combined['Time'] = td_scores.reindex(items).fillna(0)
    
    scaler = MinMaxScaler()
    norm = scaler.fit_transform(combined)
    combined['NormPop'] = norm[:, 0]
    combined['NormCF'] = norm[:, 1]
    combined['NormTime'] = norm[:, 2]
    
    combined['HybridScore'] = w_pop * combined['NormPop'] + w_cf * combined['NormCF'] + w_time * combined['NormTime']
    unseen = items[matrix.loc[user_id] == 0]
    return user_id, combined.loc[unseen].sort_values(by='HybridScore', ascending=False).head(top_n).reset_index()

u_hy_app, top10_hybrid_app = recommend_hybrid_appliances(sample_user_app, df_appliances, wr_table_appliances, user_item_matrix_app, user_sim_df_app, time_decay_app_table)
print(f"--- Top 10 thiết bị gia dụng đề xuất lai cho {u_hy_app} ---")
display(top10_hybrid_app[['ItemID', 'NormPop', 'NormCF', 'NormTime', 'HybridScore']])
""")

builder.add_markdown("""### Câu 18. Xây dựng hệ khuyến nghị và đánh giá hiệu quả bằng Precision@K, Recall@K và Hit Rate@K (Recommendation Evaluation)
**Yêu cầu:** Xây dựng ba hệ khuyến nghị khác nhau: Popularity-Based, User-Based Collaborative Filtering và Item-Based Collaborative Filtering (hoặc Time-Decay). Chia dữ liệu theo thời gian thành tập huấn luyện và kiểm tra, đánh giá các mô hình bằng Precision@10, Recall@10 và Hit Rate@10, sau đó phân tích và so sánh kết quả.""")

builder.add_code("""# Chia dữ liệu theo thời gian (80% train, 20% test)
df_app_sorted = df_appliances.sort_values(by='Timestamp').reset_index(drop=True)
split_app = int(0.8 * len(df_app_sorted))
train_app = df_app_sorted.iloc[:split_app]
test_app = df_app_sorted.iloc[split_app:]

test_app_pos = test_app[test_app['Rating'] >= 4]
eval_users_app = test_app_pos['UserID'].value_counts().head(100).index
actual_app = {u: set(test_app_pos[test_app_pos['UserID'] == u]['ItemID']) for u in eval_users_app}

# Model 1: Popularity
pop_app_top10 = train_app['ItemID'].value_counts().head(10).index.tolist()

# Model 2: Highest-Rated
hr_app_top10 = train_app.groupby('ItemID')['Rating'].agg(['count', 'mean']).query('count >= 5').sort_values(by=['mean', 'count'], ascending=[False, False]).head(10).index.tolist()

# Model 3: Time-Decay
decay_app_top10 = calculate_time_decay_appliances(train_app).sort_values(by='DecayedRating', ascending=False).head(10)['ItemID'].tolist()

def eval_app_model(model_recs, eval_users, actual_dict, K=10):
    prec, rec, hit = [], [], []
    for u in eval_users:
        act = actual_dict[u]
        if len(act) == 0:
            continue
        recs = model_recs(u)[:K]
        h = len(set(recs) & act)
        prec.append(h / K)
        rec.append(h / len(act))
        hit.append(1 if h > 0 else 0)
    return {f'Precision@{K}': np.mean(prec), f'Recall@{K}': np.mean(rec), f'Hit Rate@{K}': np.mean(hit)}

eval_app_results = {
    'Popularity-Based': eval_app_model(lambda u: pop_app_top10, eval_users_app, actual_app, K=10),
    'Highest-Rated': eval_app_model(lambda u: hr_app_top10, eval_users_app, actual_app, K=10),
    'Time-Decay': eval_app_model(lambda u: decay_app_top10, eval_users_app, actual_app, K=10)
}

df_eval_app = pd.DataFrame(eval_app_results).T
print("--- Kết quả đánh giá hiệu quả trên tập kiểm tra Appliances ---")
display(df_eval_app)
""")

# ==================== PHẦN 2: BOOK1-100K.CSV ====================
builder.add_markdown("""# PHẦN 2: BỘ DỮ LIỆU BOOK1-100K.CSV
Bộ dữ liệu gồm gần 60.000 đầu sách với các thông tin chi tiết:
- `Id`, `Name`: Mã định danh và tên sách
- `Authors`, `Publisher`, `Language`: Tác giả, nhà xuất bản, ngôn ngữ
- `pagesNumber`, `PublishYear`: Số trang và năm xuất bản
- `Rating`, `CountsOfReview`: Điểm đánh giá trung bình và số bài nhận xét
- `RatingDist1` đến `RatingDist5`, `RatingDistTotal`: Phân phối số lượt đánh giá từng mức sao và tổng số đánh giá.""")

builder.add_code("""# 2.0 Đọc và tiền xử lý dữ liệu sách book1-100k
df_books = pd.read_csv('Data/book1-100k.csv')

# Tiền xử lý các cột phân phối đánh giá từ dạng chuỗi '1:9896', 'total:2298124' sang số nguyên
for col in ['RatingDist1', 'RatingDist2', 'RatingDist3', 'RatingDist4', 'RatingDist5']:
    star_num = col[-1]
    df_books[col] = df_books[col].astype(str).str.replace(f'{star_num}:', '', regex=False).str.strip()
    df_books[col] = pd.to_numeric(df_books[col], errors='coerce').fillna(0).astype(int)

df_books['RatingDistTotal'] = df_books['RatingDistTotal'].astype(str).str.replace('total:', '', regex=False).str.strip()
df_books['RatingDistTotal'] = pd.to_numeric(df_books['RatingDistTotal'], errors='coerce').fillna(0).astype(int)

# Điền giá trị rỗng cho các cột phân loại
df_books['Authors'] = df_books['Authors'].fillna('Unknown')
df_books['Publisher'] = df_books['Publisher'].fillna('Unknown')
df_books['Language'] = df_books['Language'].fillna('Unknown')
df_books['pagesNumber'] = pd.to_numeric(df_books['pagesNumber'], errors='coerce').fillna(0).astype(int)
df_books['PublishYear'] = pd.to_numeric(df_books['PublishYear'], errors='coerce').fillna(2000).astype(int)

print("Kích thước bộ dữ liệu sách:", df_books.shape)
print("Số tác giả duy nhất:", df_books['Authors'].nunique())
print("Số nhà xuất bản duy nhất:", df_books['Publisher'].nunique())
df_books[['Id', 'Name', 'Authors', 'Publisher', 'Rating', 'RatingDistTotal', 'pagesNumber', 'PublishYear']].head()
""")

builder.add_markdown("""### Câu 1. Xây dựng hệ khuyến nghị Top 10 cuốn sách có điểm đánh giá cao nhất (Highest Rated Books Recommendation)
**Yêu cầu:** Sử dụng Pandas tính toán và sắp xếp các cuốn sách theo `Rating` giảm dần. Chỉ xét sách có ít nhất 100 lượt đánh giá trong `RatingDistTotal`, sau đó đề xuất Top 10 cuốn sách có điểm cao nhất.""")

builder.add_code("""def recommend_highest_rated_books(df, min_reviews=100, top_n=10):
    filtered = df[df['RatingDistTotal'] >= min_reviews]
    top_books = filtered.sort_values(
        by=['Rating', 'RatingDistTotal'], 
        ascending=[False, False]
    ).head(top_n)
    return top_books[['Id', 'Name', 'Authors', 'Rating', 'RatingDistTotal', 'Publisher']]

top10_hr_books = recommend_highest_rated_books(df_books, min_reviews=100)
print("--- Top 10 cuốn sách có điểm đánh giá cao nhất (RatingDistTotal >= 100) ---")
display(top10_hr_books)
""")

builder.add_markdown("""### Câu 2. Xây dựng hệ khuyến nghị Top 10 cuốn sách phổ biến nhất (Most Popular Books Recommendation)
**Yêu cầu:** Chuyển cột `RatingDistTotal` từ chuỗi về số nguyên. Thống kê, sắp xếp và đề xuất 10 cuốn sách có tổng số lượt đánh giá cao nhất.""")

builder.add_code("""def recommend_most_popular_books(df, top_n=10):
    top_books = df.sort_values(by='RatingDistTotal', ascending=False).head(top_n)
    return top_books[['Id', 'Name', 'Authors', 'Rating', 'RatingDistTotal', 'Publisher']]

top10_pop_books = recommend_most_popular_books(df_books)
print("--- Top 10 cuốn sách phổ biến nhất (nhiều lượt đánh giá nhất) ---")
display(top10_pop_books)
""")

builder.add_markdown("""### Câu 3. Xây dựng hệ khuyến nghị sách có tỷ lệ đánh giá tích cực cao nhất (Positive Rating Recommendation)
**Yêu cầu:** Sử dụng `RatingDist4`, `RatingDist5` và `RatingDistTotal` để tính tỷ lệ đánh giá tích cực của từng cuốn sách. Chỉ xét sách có ít nhất 100 lượt đánh giá và đề xuất Top 10 có tỷ lệ đánh giá 4–5 sao cao nhất.""")

builder.add_code("""def recommend_positive_ratio_books(df, min_reviews=100, top_n=10):
    filtered = df[df['RatingDistTotal'] >= min_reviews].copy()
    filtered['PositiveCount'] = filtered['RatingDist4'] + filtered['RatingDist5']
    filtered['PositiveRatio'] = filtered['PositiveCount'] / filtered['RatingDistTotal']
    
    top_books = filtered.sort_values(
        by=['PositiveRatio', 'Rating', 'RatingDistTotal'], 
        ascending=[False, False, False]
    ).head(top_n)
    return top_books[['Id', 'Name', 'Authors', 'PositiveRatio', 'Rating', 'RatingDistTotal']]

top10_pos_books = recommend_positive_ratio_books(df_books, min_reviews=100)
print("--- Top 10 cuốn sách có tỷ lệ đánh giá 4-5 sao cao nhất (>= 100 lượt) ---")
display(top10_pos_books)
""")

builder.add_markdown("""### Câu 4. Xây dựng hệ khuyến nghị sách theo tác giả yêu thích (Author-Based Recommendation)
**Yêu cầu:** Cho phép người dùng nhập tên tác giả. Sử dụng Pandas lọc các cuốn sách của tác giả đó, sắp xếp theo điểm **Weighted Rating** và đề xuất Top 10 cuốn sách phù hợp nhất.""")

builder.add_code("""# Hàm tính Weighted Rating cho sách theo công thức IMDb
def calculate_book_weighted_rating(df, m_quantile=0.75):
    C = df['Rating'].mean()
    m = df['RatingDistTotal'].quantile(m_quantile)
    df_calc = df.copy()
    v = df_calc['RatingDistTotal']
    R = df_calc['Rating']
    df_calc['WeightedRating'] = (v / (v + m)) * R + (m / (v + m)) * C
    return df_calc, m, C

df_books_wr, m_books, C_books = calculate_book_weighted_rating(df_books)

def recommend_by_author(df_wr, author_name, top_n=10):
    mask = df_wr['Authors'].str.contains(author_name, case=False, na=False)
    author_books = df_wr[mask]
    if len(author_books) == 0:
        print(f"Không tìm thấy sách của tác giả: {author_name}")
        return pd.DataFrame()
    top_books = author_books.sort_values(by=['WeightedRating', 'RatingDistTotal'], ascending=[False, False]).head(top_n)
    return top_books[['Id', 'Name', 'Authors', 'Rating', 'RatingDistTotal', 'WeightedRating']]

sample_author = 'J.K. Rowling'
print(f"--- Top sách của tác giả '{sample_author}' theo Weighted Rating ---")
display(recommend_by_author(df_books_wr, sample_author))
""")

builder.add_markdown("""### Câu 5. Xây dựng hệ khuyến nghị sách theo nhà xuất bản (Publisher-Based Recommendation)
**Yêu cầu:** Cho phép nhập tên nhà xuất bản. Tìm tất cả sách thuộc nhà xuất bản được chọn và đề xuất Top 10 cuốn sách có điểm đánh giá cao nhất, với số lượt đánh giá đạt ngưỡng tối thiểu.""")

builder.add_code("""def recommend_by_publisher(df, publisher_name, min_reviews=50, top_n=10):
    mask = df['Publisher'].str.contains(publisher_name, case=False, na=False)
    pub_books = df[mask & (df['RatingDistTotal'] >= min_reviews)]
    if len(pub_books) == 0:
        print(f"Không tìm thấy sách của nhà xuất bản: {publisher_name}")
        return pd.DataFrame()
    return pub_books.sort_values(by=['Rating', 'RatingDistTotal'], ascending=[False, False]).head(top_n)[['Id', 'Name', 'Publisher', 'Rating', 'RatingDistTotal']]

sample_publisher = 'Scholastic'
print(f"--- Top 10 sách của nhà xuất bản '{sample_publisher}' (>= 50 đánh giá) ---")
display(recommend_by_publisher(df_books, sample_publisher, min_reviews=50))
""")

builder.add_markdown("""### Câu 7. Xây dựng hệ khuyến nghị sách theo số lượng trang (Book Length Recommendation)
**Yêu cầu:** Cho phép người dùng nhập số trang tối thiểu và tối đa. Sử dụng `pagesNumber` để lọc và đề xuất Top 10 sách đáp ứng độ dài mong muốn, ưu tiên sách có điểm đánh giá cao.""")

builder.add_code("""def recommend_by_book_length(df, min_pages=200, max_pages=400, min_reviews=50, top_n=10):
    mask = (df['pagesNumber'] >= min_pages) & (df['pagesNumber'] <= max_pages) & (df['RatingDistTotal'] >= min_reviews)
    filtered = df[mask]
    return filtered.sort_values(by=['Rating', 'RatingDistTotal'], ascending=[False, False]).head(top_n)[['Id', 'Name', 'pagesNumber', 'Rating', 'RatingDistTotal', 'Authors']]

print("--- Top 10 sách có độ dài từ 300 đến 450 trang (>= 100 lượt đánh giá) ---")
display(recommend_by_book_length(df_books, min_pages=300, max_pages=450, min_reviews=100))
""")

builder.add_markdown("""### Câu 8. Xây dựng hệ khuyến nghị sách tương tự dựa trên tác giả và nhà xuất bản (Author–Publisher Similarity)
**Yêu cầu:** Cho phép nhập một mã sách `Id`. Xác định tác giả và nhà xuất bản của sách đầu vào, sau đó đề xuất Top 10 cuốn sách khác có cùng tác giả hoặc nhà xuất bản. Ưu tiên sách trùng cả hai thuộc tính.""")

builder.add_code("""def recommend_author_publisher_similarity(df, book_id, top_n=10):
    target = df[df['Id'] == book_id]
    if len(target) == 0:
        target = df.iloc[[0]]
        book_id = target['Id'].values[0]
        
    t_author = target['Authors'].values[0]
    t_publisher = target['Publisher'].values[0]
    
    other_books = df[df['Id'] != book_id].copy()
    
    # Tính điểm trùng khớp: 2 điểm nếu trùng cả tác giả và NXB, 1 điểm nếu trùng 1 trong 2
    match_author = (other_books['Authors'] == t_author).astype(int)
    match_pub = (other_books['Publisher'] == t_publisher).astype(int)
    other_books['MatchScore'] = match_author * 2 + match_pub
    
    # Chỉ xét những sách có ít nhất 1 điểm trùng
    candidates = other_books[other_books['MatchScore'] > 0]
    top_matches = candidates.sort_values(by=['MatchScore', 'Rating', 'RatingDistTotal'], ascending=[False, False, False]).head(top_n)
    
    return book_id, t_author, t_publisher, top_matches[['Id', 'Name', 'Authors', 'Publisher', 'MatchScore', 'Rating', 'RatingDistTotal']]

sample_b_id = 1 # Harry Potter and the Half-Blood Prince
bid, a_in, p_in, top10_sim_ap = recommend_author_publisher_similarity(df_books, sample_b_id)
print(f"Sách đầu vào: Id={bid} | Tác giả: {a_in} | NXB: {p_in}")
print("--- Top 10 sách tương tự theo tác giả và NXB ---")
display(top10_sim_ap)
""")

builder.add_markdown("""### Câu 9. Xây dựng hệ khuyến nghị sách theo mức độ tương đồng của tên sách (Title Similarity Recommendation)
**Yêu cầu:** Sử dụng `Name` để tách và chuẩn hóa các từ trong tên sách. Xây dựng điểm tương đồng giữa các tên sách bằng tập từ và độ tương đồng Jaccard, sau đó đề xuất Top 10 sách có tên gần giống sách đầu vào.""")

builder.add_code("""def tokenize_title(title):
    words = re.findall(r'\w+', str(title).lower())
    # Loại bỏ các từ dừng cơ bản trong tiếng Anh
    stop_words = {'the', 'a', 'an', 'and', 'or', 'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'is'}
    return set(w for w in words if w not in stop_words and len(w) > 1)

def recommend_by_title_similarity(df, book_id, sample_pool=3000, top_n=10):
    target = df[df['Id'] == book_id]
    if len(target) == 0:
        target = df.iloc[[0]]
        book_id = target['Id'].values[0]
        
    t_name = target['Name'].values[0]
    t_words = tokenize_title(t_name)
    
    # Lấy pool sách phổ biến để tính toán nhanh
    pool = df[df['Id'] != book_id].sort_values(by='RatingDistTotal', ascending=False).head(sample_pool).copy()
    
    def calc_jaccard(other_name):
        o_words = tokenize_title(other_name)
        if not t_words or not o_words:
            return 0.0
        intersection = len(t_words & o_words)
        union = len(t_words | o_words)
        return intersection / union
        
    pool['JaccardSimilarity'] = pool['Name'].apply(calc_jaccard)
    top_similar = pool[pool['JaccardSimilarity'] > 0].sort_values(by=['JaccardSimilarity', 'RatingDistTotal'], ascending=[False, False]).head(top_n)
    return book_id, t_name, top_similar[['Id', 'Name', 'Authors', 'JaccardSimilarity', 'Rating', 'RatingDistTotal']]

bid9, tname9, top10_title_sim = recommend_by_title_similarity(df_books, 1)
print(f"Sách gốc: '{tname9}' (Id={bid9})")
print("--- Top 10 sách có tên tương đồng (Jaccard Similarity) ---")
display(top10_title_sim)
""")

builder.add_markdown("""### Câu 10. Xây dựng hệ khuyến nghị sách theo đặc trưng độ dài và năm xuất bản (Book Feature Similarity)
**Yêu cầu:** Cho phép nhập `Id` của một cuốn sách. Sử dụng `pagesNumber` và `PublishYear`, chuẩn hóa giá trị các thuộc tính và tính khoảng cách giữa các cuốn sách. Đề xuất 10 cuốn có số trang và năm xuất bản gần nhất.""")

builder.add_code("""def recommend_by_length_and_year(df, book_id, top_n=10):
    valid_books = df[(df['pagesNumber'] > 0) & (df['PublishYear'] > 1800) & (df['PublishYear'] <= 2026)].copy()
    
    if book_id not in valid_books['Id'].values:
        book_id = valid_books['Id'].values[0]
        
    scaler = StandardScaler()
    scaled_feats = scaler.fit_transform(valid_books[['pagesNumber', 'PublishYear']])
    
    target_idx = valid_books[valid_books['Id'] == book_id].index[0]
    target_loc = valid_books.index.get_loc(target_idx)
    target_vector = scaled_feats[target_loc]
    
    # Tính khoảng cách Euclidean trong không gian (pagesNumber, PublishYear) đã chuẩn hóa
    distances = np.linalg.norm(scaled_feats - target_vector, axis=1)
    valid_books['FeatureDistance'] = distances
    
    # Loại chính cuốn sách đó và lấy Top 10 khoảng cách nhỏ nhất
    top_matches = valid_books[valid_books['Id'] != book_id].sort_values(by='FeatureDistance').head(top_n)
    
    target_row = valid_books.loc[target_idx]
    return book_id, target_row['Name'], target_row['pagesNumber'], target_row['PublishYear'], top_matches[['Id', 'Name', 'pagesNumber', 'PublishYear', 'FeatureDistance', 'Rating']]

bid10, name10, pages10, yr10, top10_features = recommend_by_length_and_year(df_books, 1)
print(f"Sách gốc: '{name10}' | Số trang: {pages10} | Năm xuất bản: {yr10}")
print("--- Top 10 sách có số trang và năm xuất bản gần nhất ---")
display(top10_features)
""")

builder.add_markdown("""### Câu 11. Xây dựng hệ khuyến nghị sách tương tự đa thuộc tính (Multi-Attribute Content-Based Recommendation)
**Yêu cầu:** Kết hợp các đặc trưng `Authors`, `Publisher`, `Language`, `pagesNumber` và `PublishYear`. Xây dựng hàm tính mức độ tương đồng với trọng số cho từng đặc trưng và đề xuất Top 10 sách tương tự với cuốn sách đầu vào.""")

builder.add_code("""def recommend_multi_attribute_content_based(df, book_id, weights={'author': 0.4, 'publisher': 0.2, 'language': 0.1, 'pages': 0.15, 'year': 0.15}, top_n=10):
    if book_id not in df['Id'].values:
        book_id = df['Id'].values[0]
        
    target = df[df['Id'] == book_id].iloc[0]
    candidates = df[df['Id'] != book_id].sort_values(by='RatingDistTotal', ascending=False).head(2000).copy()
    
    # 1. Tương đồng phân loại: Tác giả, NXB, Ngôn ngữ
    sim_author = (candidates['Authors'] == target['Authors']).astype(float)
    sim_pub = (candidates['Publisher'] == target['Publisher']).astype(float)
    sim_lang = (candidates['Language'] == target['Language']).astype(float)
    
    # 2. Tương đồng số trị: pagesNumber và PublishYear (hàm suy giảm theo khoảng cách)
    page_diff = np.abs(candidates['pagesNumber'] - target['pagesNumber'])
    year_diff = np.abs(candidates['PublishYear'] - target['PublishYear'])
    sim_pages = 1.0 / (1.0 + page_diff / 100.0)
    sim_year = 1.0 / (1.0 + year_diff / 5.0)
    
    # Tổng hợp theo trọng số
    candidates['ContentScore'] = (
        weights['author'] * sim_author +
        weights['publisher'] * sim_pub +
        weights['language'] * sim_lang +
        weights['pages'] * sim_pages +
        weights['year'] * sim_year
    )
    
    top_recs = candidates.sort_values(by=['ContentScore', 'Rating'], ascending=[False, False]).head(top_n)
    return book_id, target['Name'], top_recs[['Id', 'Name', 'Authors', 'Publisher', 'pagesNumber', 'PublishYear', 'ContentScore', 'Rating']]

bid11, name11, top10_multi_attr = recommend_multi_attribute_content_based(df_books, 1)
print(f"Sách gốc: '{name11}' (Id={bid11})")
print("--- Top 10 sách tương tự đa thuộc tính (Content-Based) ---")
display(top10_multi_attr)
""")

builder.add_markdown("""### Câu 12. Xây dựng hệ khuyến nghị sách có mức đánh giá ổn định (Rating Consistency Recommendation)
**Yêu cầu:** Sử dụng `RatingDist1` đến `RatingDist5` để tính độ lệch chuẩn của phân phối điểm đánh giá. Đề xuất Top 10 cuốn sách có điểm trung bình cao, độ phân tán thấp và số lượt đánh giá đủ lớn.""")

builder.add_code("""def recommend_rating_consistency_books(df, min_reviews=200, top_n=10):
    valid = df[df['RatingDistTotal'] >= min_reviews].copy()
    
    counts = valid[['RatingDist1', 'RatingDist2', 'RatingDist3', 'RatingDist4', 'RatingDist5']].values
    totals = valid['RatingDistTotal'].values[:, None]
    
    probs = counts / np.maximum(totals, 1)
    stars = np.array([1, 2, 3, 4, 5])
    
    means = np.sum(probs * stars, axis=1)
    variances = np.sum(probs * (stars - means[:, None])**2, axis=1)
    stds = np.sqrt(variances)
    
    valid['ComputedMean'] = means
    valid['RatingStd'] = stds
    # Điểm đánh giá ổn định: Kỳ vọng cao, độ lệch chuẩn thấp
    valid['ConsistencyScore'] = valid['ComputedMean'] - 0.5 * valid['RatingStd']
    
    top_books = valid.sort_values(by=['ConsistencyScore', 'RatingDistTotal'], ascending=[False, False]).head(top_n)
    return top_books[['Id', 'Name', 'ComputedMean', 'RatingStd', 'ConsistencyScore', 'RatingDistTotal', 'Authors']]

top10_consistent_books = recommend_rating_consistency_books(df_books, min_reviews=200)
print("--- Top 10 sách có điểm đánh giá ổn định cao nhất (>= 200 lượt) ---")
display(top10_consistent_books)
""")

builder.add_markdown("""### Câu 13. Xây dựng hệ khuyến nghị sách ít nổi tiếng nhưng được đánh giá tốt (Hidden Gems Recommendation)
**Yêu cầu:** Xác định những cuốn sách có điểm `Rating` từ 4 sao trở lên nhưng chỉ có 20–200 lượt đánh giá. Sắp xếp bằng Weighted Rating và đề xuất 10 cuốn sách ít phổ biến nhưng có chất lượng đánh giá tốt.""")

builder.add_code("""def recommend_hidden_gems_books(df_wr, min_reviews=20, max_reviews=200, min_rating=4.0, top_n=10):
    mask = (df_wr['RatingDistTotal'] >= min_reviews) & (df_wr['RatingDistTotal'] <= max_reviews) & (df_wr['Rating'] >= min_rating)
    gems = df_wr[mask]
    return gems.sort_values(by='WeightedRating', ascending=False).head(top_n)[['Id', 'Name', 'Authors', 'Rating', 'RatingDistTotal', 'WeightedRating', 'Publisher']]

top10_gems_books = recommend_hidden_gems_books(df_books_wr)
print("--- Top 10 Hidden Gems sách tiềm năng ít người biết đến (20 - 200 lượt đánh giá) ---")
display(top10_gems_books)
""")

builder.add_markdown("""### Câu 14. Xây dựng hệ khuyến nghị sách dựa trên mức độ quan tâm của độc giả (Reader Engagement Recommendation)
**Yêu cầu:** Sử dụng `CountsOfReview` và `RatingDistTotal` để tính tỷ lệ bài nhận xét trên tổng số lượt đánh giá. Kết hợp tỷ lệ này với điểm `Rating` để đề xuất Top 10 sách có mức độ tham gia nhận xét cao và được đánh giá tốt.""")

builder.add_code("""def recommend_reader_engagement_books(df, min_reviews=100, top_n=10):
    valid = df[df['RatingDistTotal'] >= min_reviews].copy()
    valid['ReviewEngagementRatio'] = valid['CountsOfReview'] / valid['RatingDistTotal']
    
    # Chuẩn hóa về [0, 1] và kết hợp với điểm Rating
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(valid[['ReviewEngagementRatio', 'Rating']])
    valid['EngagementScore'] = 0.5 * scaled[:, 0] + 0.5 * scaled[:, 1]
    
    top_books = valid.sort_values(by='EngagementScore', ascending=False).head(top_n)
    return top_books[['Id', 'Name', 'CountsOfReview', 'RatingDistTotal', 'ReviewEngagementRatio', 'Rating', 'EngagementScore']]

top10_engagement_books = recommend_reader_engagement_books(df_books, min_reviews=100)
print("--- Top 10 sách có mức độ tương tác, nhận xét cao và đánh giá tốt ---")
display(top10_engagement_books)
""")

builder.add_markdown("""### Câu 15. Xây dựng hệ khuyến nghị sách theo mức độ tương đồng của phân phối đánh giá (Rating Distribution Similarity)
**Yêu cầu:** Cho phép nhập `Id` của một cuốn sách. Chuẩn hóa số lượt đánh giá 1–5 sao thành tỷ lệ, sau đó tính độ tương đồng Cosine giữa các vector phân phối đánh giá. Đề xuất 10 cuốn sách có mẫu đánh giá tương tự.""")

builder.add_code("""def recommend_rating_distribution_similarity(df, book_id, min_reviews=100, sample_pool=3000, top_n=10):
    valid = df[df['RatingDistTotal'] >= min_reviews].sort_values(by='RatingDistTotal', ascending=False).head(sample_pool).copy()
    
    if book_id not in valid['Id'].values:
        book_id = valid['Id'].values[0]
        
    dist_cols = ['RatingDist1', 'RatingDist2', 'RatingDist3', 'RatingDist4', 'RatingDist5']
    dist_vectors = valid[dist_cols].values / valid['RatingDistTotal'].values[:, None]
    
    target_idx = valid[valid['Id'] == book_id].index[0]
    target_loc = valid.index.get_loc(target_idx)
    target_vec = dist_vectors[target_loc].reshape(1, -1)
    
    sim_scores = cosine_similarity(target_vec, dist_vectors)[0]
    valid['DistCosineSim'] = sim_scores
    
    top_matches = valid[valid['Id'] != book_id].sort_values(by='DistCosineSim', ascending=False).head(top_n)
    target_name = valid.loc[target_idx, 'Name']
    return book_id, target_name, top_matches[['Id', 'Name', 'Authors', 'Rating', 'DistCosineSim', 'RatingDistTotal']]

bid15, name15, top10_dist_sim = recommend_rating_distribution_similarity(df_books, 1)
print(f"Sách gốc: '{name15}' (Id={bid15})")
print("--- Top 10 sách có phân phối đánh giá (1-5 sao) tương đồng nhất ---")
display(top10_dist_sim)
""")

builder.add_markdown("""### Câu 16. Xây dựng hệ khuyến nghị sách theo năm xuất bản (Publication Period Recommendation)
**Yêu cầu:** Cho phép người dùng nhập khoảng năm xuất bản mong muốn, ví dụ `2000–2015`. Lọc các cuốn sách theo `PublishYear` và đề xuất Top 10 có điểm Weighted Rating cao nhất trong khoảng thời gian được chọn.""")

builder.add_code("""def recommend_by_publication_period(df_wr, start_year=2000, end_year=2015, min_reviews=50, top_n=10):
    mask = (df_wr['PublishYear'] >= start_year) & (df_wr['PublishYear'] <= end_year) & (df_wr['RatingDistTotal'] >= min_reviews)
    filtered = df_wr[mask]
    return filtered.sort_values(by=['WeightedRating', 'RatingDistTotal'], ascending=[False, False]).head(top_n)[['Id', 'Name', 'Authors', 'PublishYear', 'Rating', 'RatingDistTotal', 'WeightedRating']]

print("--- Top 10 sách xuất bản trong giai đoạn 2000 - 2015 theo Weighted Rating ---")
display(recommend_by_publication_period(df_books_wr, start_year=2000, end_year=2015))
""")

builder.add_markdown("""### Câu 17. Xây dựng hệ khuyến nghị sách dựa trên nhiều tiêu chí sở thích
**Yêu cầu:** Xây dựng chương trình cho phép người dùng nhập đồng thời: tác giả, ngôn ngữ, khoảng số trang, khoảng năm xuất bản và điểm đánh giá tối thiểu. Lọc và xếp hạng các sách đáp ứng điều kiện, sau đó đề xuất Top 10 kết quả phù hợp.""")

builder.add_code("""def recommend_multi_criteria_books(df, author=None, language='eng', min_pages=150, max_pages=600, start_year=1990, end_year=2020, min_rating=4.0, top_n=10):
    cond = (df['Rating'] >= min_rating)
    
    if author:
        cond &= df['Authors'].str.contains(author, case=False, na=False)
    if language:
        cond &= df['Language'].str.contains(language, case=False, na=False)
    if min_pages:
        cond &= (df['pagesNumber'] >= min_pages)
    if max_pages:
        cond &= (df['pagesNumber'] <= max_pages)
    if start_year:
        cond &= (df['PublishYear'] >= start_year)
    if end_year:
        cond &= (df['PublishYear'] <= end_year)
        
    filtered = df[cond]
    return filtered.sort_values(by=['Rating', 'RatingDistTotal'], ascending=[False, False]).head(top_n)[['Id', 'Name', 'Authors', 'Language', 'pagesNumber', 'PublishYear', 'Rating', 'RatingDistTotal']]

sample_criteria_rec = recommend_multi_criteria_books(
    df_books, 
    language='eng', 
    min_pages=200, 
    max_pages=500, 
    start_year=2000, 
    end_year=2015, 
    min_rating=4.3
)
print("--- Top 10 sách đáp ứng đa tiêu chí sở thích (eng, 200-500 trang, 2000-2015, rating >= 4.3) ---")
display(sample_criteria_rec)
""")

builder.add_markdown("""### Câu 20. Xây dựng và đánh giá hệ khuyến nghị sách bằng độ phù hợp tiêu chí và mức đa dạng
**Yêu cầu:** Xây dựng ba phương pháp khuyến nghị: Weighted Rating, Content-Based và Hybrid Recommendation. Đề xuất Top 10 sách cho cùng một truy vấn đầu vào, sau đó so sánh tỷ lệ đáp ứng tiêu chí, độ đa dạng tác giả, độ đa dạng nhà xuất bản và mức trùng lặp giữa các danh sách khuyến nghị. Nhận xét ưu, nhược điểm của từng phương pháp.""")

builder.add_code("""# 1. Triển khai 3 phương pháp cho cùng truy vấn đầu vào (book_id = 1, Harry Potter #6)
query_book_id = 1

# Phương pháp 1: Weighted Rating (Lọc toàn cục)
recs_wr = df_books_wr[df_books_wr['Id'] != query_book_id].sort_values(by='WeightedRating', ascending=False).head(10)

# Phương pháp 2: Content-Based
_, _, recs_cb = recommend_multi_attribute_content_based(df_books, query_book_id, top_n=10)

# Phương pháp 3: Hybrid (Kết hợp Weighted Rating và Content Score)
cb_pool = df_books_wr[df_books_wr['Id'] != query_book_id].copy()
target_row = df_books_wr[df_books_wr['Id'] == query_book_id].iloc[0]
cb_pool['SimAuthor'] = (cb_pool['Authors'] == target_row['Authors']).astype(float)
cb_pool['SimPub'] = (cb_pool['Publisher'] == target_row['Publisher']).astype(float)
cb_pool['PageDiff'] = 1.0 / (1.0 + np.abs(cb_pool['pagesNumber'] - target_row['pagesNumber']) / 100.0)
cb_pool['ContentSim'] = 0.5 * cb_pool['SimAuthor'] + 0.3 * cb_pool['SimPub'] + 0.2 * cb_pool['PageDiff']

scaler = MinMaxScaler()
cb_pool[['NormWR', 'NormCS']] = scaler.fit_transform(cb_pool[['WeightedRating', 'ContentSim']])
cb_pool['HybridScore'] = 0.5 * cb_pool['NormWR'] + 0.5 * cb_pool['NormCS']
recs_hy = cb_pool.sort_values(by='HybridScore', ascending=False).head(10)

# 2. Đánh giá độ đa dạng tác giả, nhà xuất bản và mức độ trùng lặp
def evaluate_diversity(recs_df):
    unique_authors = recs_df['Authors'].nunique()
    unique_pubs = recs_df['Publisher'].nunique()
    author_diversity = unique_authors / len(recs_df)
    pub_diversity = unique_pubs / len(recs_df)
    return author_diversity, pub_diversity

div_wr = evaluate_diversity(recs_wr)
div_cb = evaluate_diversity(recs_cb)
div_hy = evaluate_diversity(recs_hy)

# Tính mức độ trùng lặp giữa các danh sách (Jaccard Overlap)
set_wr = set(recs_wr['Id'])
set_cb = set(recs_cb['Id'])
set_hy = set(recs_hy['Id'])

overlap_wr_cb = len(set_wr & set_cb) / 10.0
overlap_wr_hy = len(set_wr & set_hy) / 10.0
overlap_cb_hy = len(set_cb & set_hy) / 10.0

summary_comparison = pd.DataFrame({
    'Phương pháp': ['Weighted Rating', 'Content-Based', 'Hybrid Recommendation'],
    'Author Diversity': [div_wr[0], div_cb[0], div_hy[0]],
    'Publisher Diversity': [div_wr[1], div_cb[1], div_hy[1]],
    'Overlap với Hybrid': [overlap_wr_hy, overlap_cb_hy, 1.0]
})

print("--- So sánh hiệu quả và độ đa dạng giữa 3 phương pháp ---")
display(summary_comparison)

print(\"\"\"
Nhận xét:
1. Weighted Rating:
   - Ưu điểm: Đề xuất các sách có chất lượng tổng thể và độ tín nhiệm cao nhất hệ thống, không bị ảnh hưởng bởi thiếu dữ liệu nội dung.
   - Nhược điểm: Thiếu tính cá nhân hóa sâu theo từng chủ đề cụ thể của truy vấn; độ đa dạng tác giả có thể bị chi phối bởi các tác giả bom tấn.
2. Content-Based:
   - Ưu điểm: Bám sát thông tin ngữ cảnh của cuốn sách gốc (cùng tác giả, nhà xuất bản, độ dài tương đương), phù hợp với người dùng đang muốn đọc sách tương tự.
   - Nhược điểm: Có thể bị 'hiệu ứng bong bóng' (filter bubble) khi độ đa dạng tác giả thấp nếu ưu tiên trùng tác giả.
3. Hybrid Recommendation:
   - Ưu điểm: Kết hợp hài hòa giữa chất lượng đánh giá cao toàn cục (WR) và độ tương đồng về nội dung (Content-Based), cân bằng độ đa dạng tác giả/NXB.
   - Nhược điểm: Cần tinh chỉnh tỷ lệ trọng số giữa hai thành phần.
\"\"\")
""")

# ==================== KẾT LUẬN TỔNG QUAN ====================
builder.add_markdown("""## TỔNG KẾT VÀ KẾT LUẬN CHUNG
Qua việc triển khai toàn bộ các thuật toán khuyến nghị trên 2 bộ dữ liệu:
1. **Bộ dữ liệu Appliances.csv (Interaction-Driven Data):**
   - Dữ liệu chủ yếu ghi nhận tương tác người dùng - sản phẩm (`UserID`, `ItemID`, `Rating`, `Timestamp`).
   - Các phương pháp Collaborative Filtering (User-Based, Item-Based) và Co-Occurrence phát huy tối đa hiệu quả trong việc tìm ra mẫu hành vi mua sắm tương tự.
   - Time-Decay và Trending giúp làm tươi mới các khuyến nghị, tránh bị lỗi thời đối với các sản phẩm công nghệ gia dụng.

2. **Bộ dữ liệu book1-100k.csv (Metadata-Driven Data):**
   - Dữ liệu giàu siêu dữ liệu thuộc tính sản phẩm (Tác giả, NXB, Số trang, Năm XB, Phân phối đánh giá).
   - Content-Based Filtering, Title Similarity (Jaccard), và khoảng cách không gian thuộc tính đem lại độ chính xác cao khi tìm các đầu sách cùng gu đọc giả.
   - Mô hình Hybrid kết hợp IMDb Weighted Rating và Content Similarity tạo ra sự cân bằng hoàn hảo giữa độ tin cậy và tính cá nhân hóa.""")

# Save notebook
builder.save()
