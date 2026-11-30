"""
Streamlit Web Application: Movie Content-Based Recommender System
Sinh viên thực hiện: Trần An Kỳ - MSSV: 2474802010460
Môn học: Trí Tuệ Nhân Tạo (Thực Hành) - Lab 4: Content-Based Recommender System
"""
import streamlit as st
import pandas as pd
import numpy as np
import re
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity

# --- Page Configuration ---
st.set_page_config(
    page_title="Movie Content Recommender - Trần An Kỳ",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF8533 50%, #FFC312 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        color: #A0A5BA;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    
    .movie-card {
        background: linear-gradient(145deg, #1A1F2C 0%, #121622 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 16px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        transition: transform 0.25s ease, border-color 0.25s ease;
    }
    .movie-card:hover {
        transform: translateY(-4px);
        border-color: rgba(255, 75, 75, 0.5);
    }
    
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-score {
        background: rgba(255, 75, 75, 0.2);
        color: #FF6B6B;
        border: 1px solid rgba(255, 75, 75, 0.4);
    }
    .badge-genre {
        background: rgba(0, 184, 148, 0.2);
        color: #00B894;
        border: 1px solid rgba(0, 184, 148, 0.3);
        margin-right: 4px;
        margin-bottom: 4px;
    }
    
    .reason-box {
        background: rgba(255, 255, 255, 0.04);
        border-left: 3px solid #FF8533;
        padding: 8px 12px;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #E2E8F0;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- Data Loading and Caching ---
@st.cache_resource(show_spinner="Đang tải và lập chỉ mục cơ sở dữ liệu phim...")
def load_and_preprocess_data():
    import os
    data_dir = 'data' if os.path.exists('data/movies_metadata.csv') else '.'
    df_m = pd.read_csv(os.path.join(data_dir, 'movies_metadata.csv'), low_memory=False)
    df_c = pd.read_csv(os.path.join(data_dir, 'credits.csv'), low_memory=False)
    df_k = pd.read_csv(os.path.join(data_dir, 'keywords.csv'), low_memory=False)

    def clean_id(df, col='id'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=[col]).copy()
        df[col] = df[col].astype('Int64')
        return df.drop_duplicates(subset=[col], keep='first')

    df_m = clean_id(df_m, 'id')
    df_c = clean_id(df_c, 'id')
    df_k = clean_id(df_k, 'id')

    # Merge
    df = df_m.merge(df_c, on='id', how='left').merge(df_k, on='id', how='left')
    df['title'] = df['title'].fillna('Unknown Title')
    df['overview'] = df['overview'].fillna('')
    df['tagline'] = df['tagline'].fillna('')
    df['vote_average'] = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0.0)
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df['year'] = df['release_date'].dt.year.fillna(0).astype(int)

    # Fast parsing
    name_pat = re.compile(r"'name':\s*'([^']+)'")
    dir_pat = re.compile(r"\{[^{}]*'job':\s*'Director'[^{}]*\}")

    def parse_names(x):
        return name_pat.findall(x) if isinstance(x, str) else []

    def get_director(x):
        if isinstance(x, str):
            m = dir_pat.search(x)
            if m:
                m_name = name_pat.search(m.group(0))
                if m_name:
                    return m_name.group(1)
        return ''

    df['director'] = df['crew'].apply(get_director)
    df['cast_list'] = df['cast'].apply(parse_names)
    df['keywords_list'] = df['keywords'].apply(parse_names)
    df['genres_list'] = df['genres'].apply(parse_names)

    # Create sanitized strings for metadata soup
    def sanitize(lst):
        return [str.lower(i.replace(' ', '')) for i in lst]

    df['cast_clean'] = df['cast_list'].apply(lambda x: sanitize(x[:3]))
    df['keywords_clean'] = df['keywords_list'].apply(lambda x: sanitize(x[:3]))
    df['genres_clean'] = df['genres_list'].apply(lambda x: sanitize(x[:3]))
    df['director_clean'] = df['director'].apply(lambda x: str.lower(x.replace(' ', '')) if x else '')

    df['soup'] = df.apply(lambda r: ' '.join(r['keywords_clean']) + ' ' +
                                    ' '.join(r['cast_clean']) + ' ' +
                                    (r['director_clean'] + ' ') * 2 +
                                    ' '.join(r['genres_clean']), axis=1)

    # TF-IDF on overview
    tfidf = TfidfVectorizer(stop_words='english', max_features=40000)
    tfidf_mat = tfidf.fit_transform(df['overview'])

    # CountVectorizer on soup
    count = CountVectorizer(stop_words='english', max_features=40000)
    count_mat = count.fit_transform(df['soup'])

    # Quick index mapping
    title_indices = {}
    for idx, title in enumerate(df['title']):
        title_clean = str(title).strip().lower()
        if title_clean not in title_indices:
            title_indices[title_clean] = []
        title_indices[title_clean].append(idx)

    return df, tfidf_mat, count_mat, title_indices

df, tfidf_mat, count_mat, title_indices = load_and_preprocess_data()

# --- Header ---
st.markdown('<div class="main-title">🎬 Movie Content Recommender Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Hệ thống khuyến nghị phim cá nhân hóa theo nội dung (Overview) & Siêu dữ liệu (Metadata) | <b>Trần An Kỳ - 2474802010460</b></div>', unsafe_allow_html=True)

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Cấu Hình Thuật Toán")

algo_choice = st.sidebar.selectbox(
    "Thuật toán khuyến nghị:",
    ["Kết hợp Hybrid (Overview + Metadata)", "TF-IDF Cốt truyện (Overview)", "Metadata Soup (Diễn viên, Đạo diễn, Thể loại, Từ khóa)"]
)

top_k = st.sidebar.slider("Số lượng phim đề xuất (Top-K):", min_value=5, max_value=25, value=10, step=1)

if algo_choice == "Kết hợp Hybrid (Overview + Metadata)":
    overview_weight = st.sidebar.slider("Trọng số Overview (%):", 0, 100, 50, step=5) / 100.0
    meta_weight = 1.0 - overview_weight
    st.sidebar.caption(f"Tỷ lệ: Overview {overview_weight*100:.0f}% - Metadata {meta_weight*100:.0f}%")

st.sidebar.subheader("🔍 Bộ Lọc Nâng Cao")
min_year = st.sidebar.number_input("Năm phát hành từ:", min_value=1900, max_value=2026, value=1980)
min_rating = st.sidebar.slider("Điểm IMDb tối thiểu:", min_value=0.0, max_value=10.0, value=0.0, step=0.5)

all_unique_genres = sorted(list(set(g for lst in df['genres_list'] for g in lst if g)))
selected_genre = st.sidebar.selectbox("Lọc theo thể loại cụ thể:", ["Tất cả thể loại"] + all_unique_genres)

# --- Movie Selection ---
st.markdown("### 🎯 Tìm kiếm và Chọn Phim")
popular_suggestions = ["The Dark Knight", "Inception", "Interstellar", "The Lion King", "Avatar", "Titanic", "The Avengers", "Toy Story", "The Matrix", "The Godfather"]
user_query = st.selectbox("Chọn từ phim tiêu biểu hoặc gõ tìm kiếm:", options=popular_suggestions + ["Nhập tên khác..."])

if user_query == "Nhập tên khác...":
    movie_name = st.text_input("Gõ tên bộ phim bạn muốn tìm:", value="The Dark Knight")
else:
    movie_name = user_query

# --- Search & Disambiguation ---
clean_query = movie_name.strip().lower()
matched_indices = title_indices.get(clean_query, [])

if not matched_indices:
    # Fuzzy match
    all_titles = list(title_indices.keys())
    close_matches = difflib.get_close_matches(clean_query, all_titles, n=3, cutoff=0.6)
    if close_matches:
        st.warning(f"⚠️ Không tìm thấy chính xác '{movie_name}'. Đang gợi ý dựa trên tên khớp nhất: **{close_matches[0].title()}**")
        matched_indices = title_indices[close_matches[0]]
    else:
        st.error(f"❌ Không tìm thấy phim nào khớp với tên '{movie_name}'. Vui lòng thử lại!")
        st.stop()

# Disambiguation if duplicate titles exist
if len(matched_indices) > 1:
    st.info(f"ℹ️ Có {len(matched_indices)} phiên bản phim mang tên '{movie_name}'. Vui lòng chọn phiên bản:")
    options = [f"{df.loc[i, 'title']} ({df.loc[i, 'year']}) - Đạo diễn: {df.loc[i, 'director'] or 'N/A'}" for i in matched_indices]
    selected_ver = st.radio("Phiên bản:", options)
    chosen_idx = matched_indices[options.index(selected_ver)]
else:
    chosen_idx = matched_indices[0]

# --- Display Selected Movie Info ---
selected_movie = df.loc[chosen_idx]
col_info1, col_info2 = st.columns([1, 3])

poster_url = f"https://image.tmdb.org/t/p/w500{selected_movie['poster_path']}" if pd.notna(selected_movie['poster_path']) else "https://via.placeholder.com/300x450.png?text=No+Poster"

with col_info1:
    st.image(poster_url, width=220)

with col_info2:
    st.subheader(f"{selected_movie['title']} ({selected_movie['year']})")
    if selected_movie['tagline']:
        st.write(f"*{selected_movie['tagline']}*")
    st.write(f"**Đạo diễn:** {selected_movie['director'] or 'Không rõ'}")
    st.write(f"**Diễn viên chính:** {', '.join(selected_movie['cast_list'][:4]) or 'N/A'}")
    genres_badges = " ".join([f"<span class='badge badge-genre'>{g}</span>" for g in selected_movie['genres_list']])
    st.markdown(genres_badges, unsafe_allow_html=True)
    st.write(f"**Điểm IMDb:** ⭐ {selected_movie['vote_average']} / 10 ({int(selected_movie['vote_count'])} votes)")
    st.write(f"**Tóm tắt cốt truyện:** {selected_movie['overview'][:350]}..." if len(selected_movie['overview']) > 350 else selected_movie['overview'])

st.divider()

# --- Compute Similarity Scores ---
with st.spinner("Đang tính toán độ tương đồng nội dung..."):
    if algo_choice == "TF-IDF Cốt truyện (Overview)":
        sim_scores = linear_kernel(tfidf_mat[chosen_idx], tfidf_mat).flatten()
    elif algo_choice == "Metadata Soup (Diễn viên, Đạo diễn, Thể loại, Từ khóa)":
        sim_scores = cosine_similarity(count_mat[chosen_idx], count_mat).flatten()
    else: # Hybrid
        sim_tfidf = linear_kernel(tfidf_mat[chosen_idx], tfidf_mat).flatten()
        sim_meta = cosine_similarity(count_mat[chosen_idx], count_mat).flatten()
        sim_scores = overview_weight * sim_tfidf + meta_weight * sim_meta

    # Filter out itself
    sim_scores[chosen_idx] = -1.0

    # Apply advanced filters
    candidates = np.where(sim_scores > 0)[0]
    
    # Filter year
    if min_year > 1900:
        candidates = [c for c in candidates if df.loc[c, 'year'] >= min_year]
    
    # Filter rating
    if min_rating > 0:
        candidates = [c for c in candidates if df.loc[c, 'vote_average'] >= min_rating]
        
    # Filter genre
    if selected_genre != "Tất cả thể loại":
        candidates = [c for c in candidates if selected_genre in df.loc[c, 'genres_list']]

    # Sort candidates
    sorted_candidates = sorted(candidates, key=lambda c: sim_scores[c], reverse=True)[:top_k]

# --- Display Recommendations ---
st.markdown(f"### 🌟 Top {len(sorted_candidates)} Phim Đề Xuất Phù Hợp Nhất")

if not sorted_candidates:
    st.warning("Không tìm thấy phim nào thỏa mãn điều kiện lọc. Hãy thử giảm bớt tiêu chí lọc!")
else:
    # Display in a 5-column grid
    cols = st.columns(5)
    for idx, c_idx in enumerate(sorted_candidates):
        col = cols[idx % 5]
        cand = df.loc[c_idx]
        score = sim_scores[c_idx]
        c_poster = f"https://image.tmdb.org/t/p/w500{cand['poster_path']}" if pd.notna(cand['poster_path']) else "https://via.placeholder.com/300x450.png?text=No+Poster"
        
        # Determine recommendation reason
        shared_genres = set(cand['genres_list']).intersection(set(selected_movie['genres_list']))
        shared_cast = set(cand['cast_list'][:4]).intersection(set(selected_movie['cast_list'][:4]))
        same_director = (cand['director'] and cand['director'] == selected_movie['director'])
        
        reason = []
        if same_director:
            reason.append(f"Cùng đạo diễn {cand['director']}")
        if shared_cast:
            reason.append(f"Chung diễn viên: {', '.join(list(shared_cast)[:2])}")
        if shared_genres:
            reason.append(f"Chung thể loại: {', '.join(list(shared_genres)[:2])}")
        if not reason:
            reason.append("Cốt truyện và chủ đề tương đồng cao")
        reason_text = " • ".join(reason)

        with col:
            st.image(c_poster, use_container_width=True)
            st.markdown(f"**#{idx+1}. {cand['title']}** ({cand['year']})")
            st.markdown(f"<span class='badge badge-score'>Điểm: {score:.3f}</span> ⭐ {cand['vote_average']}", unsafe_allow_html=True)
            st.caption(f"🎭 {', '.join(cand['genres_list'][:2])}")
            st.markdown(f"<div class='reason-box'>💡 <b>Lý do:</b> {reason_text}</div>", unsafe_allow_html=True)
            st.write("")

st.divider()
st.caption("Khóa luận / Bài thực hành AI: Hệ khuyến nghị phim dựa trên nội dung | Tác giả: Trần An Kỳ (MSSV: 2474802010460)")
