
import ast
import gzip
import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Hệ khuyến nghị cơ bản', layout='wide')
st.title('Hệ khuyến nghị cơ bản - Weighted Rating')
datasets = ['Movies (IMDB)', 'All_Beauty', 'Amazon_Fashion', 'Appliances', 'book1-100k']
dataset = st.sidebar.selectbox('Bộ dữ liệu', datasets)
default_files = {
    'Movies (IMDB)': 'movies_metadata.csv',
    'All_Beauty': 'All_Beauty.csv',
    'Amazon_Fashion': 'Amazon_Fashion.csv',
    'Appliances': 'Appliances.csv',
    'book1-100k': 'book1-100k.csv',
}
uploaded = st.sidebar.file_uploader('Upload CSV', type=['csv'])
path = st.sidebar.text_input('Hoặc đường dẫn file', default_files[dataset])
meta_path = ''
if dataset in ['All_Beauty', 'Amazon_Fashion', 'Appliances']:
    meta_path = st.sidebar.text_input('Metadata JSONL(.gz), tùy chọn')

def movie_loader(source):
    frame = pd.read_csv(source, low_memory=False)
    frame['year'] = pd.to_datetime(frame['release_date'], errors='coerce').dt.year
    def genre_names(value):
        if not isinstance(value, str):
            return ''
        try:
            genres = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return ''
        if not isinstance(genres, list):
            return ''
        return ', '.join(row['name'] for row in genres
                         if isinstance(row, dict) and row.get('name'))
    frame['category'] = frame['genres'].map(genre_names)
    return pd.DataFrame({
        'title': frame['title'], 'vote_count': pd.to_numeric(frame['vote_count'], errors='coerce'),
        'vote_average': pd.to_numeric(frame['vote_average'], errors='coerce'),
        'year': frame['year'], 'category': frame['category'],
        'runtime': pd.to_numeric(frame['runtime'], errors='coerce'),
    })

def amazon_loader(source, metadata_path=None):
    frame = pd.read_csv(source, header=None, names=['item', 'user', 'rating', 'timestamp'])
    frame['rating'] = pd.to_numeric(frame['rating'], errors='coerce')
    frame['timestamp'] = pd.to_numeric(frame['timestamp'], errors='coerce')
    frame = frame.dropna(subset=['item', 'rating'])
    unit = 'ms' if frame['timestamp'].max() > 1e11 else 's'
    frame['year'] = pd.to_datetime(frame['timestamp'], unit=unit, errors='coerce').dt.year
    items = frame.groupby('item').agg(vote_count=('rating', 'size'),
        vote_average=('rating', 'mean'), year=('year', 'max')).reset_index()
    items['title'] = items['item'].astype(str)
    items['category'] = ''
    if metadata_path:
        opener = gzip.open if metadata_path.lower().endswith('.gz') else open
        wanted = set(items['item'].astype(str))
        lookup = {}
        with opener(metadata_path, 'rt', encoding='utf-8') as file:
            for line in file:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = str(row.get('asin') or row.get('parent_asin') or '')
                if key in wanted:
                    lookup[key] = (row.get('title') or key, row.get('main_cat') or '')
        items['title'] = items['item'].astype(str).map(lambda key: lookup.get(key, (key, ''))[0])
        items['category'] = items['item'].astype(str).map(lambda key: lookup.get(key, (key, ''))[1])
    return items

def book_loader(source):
    frame = pd.read_csv(source, low_memory=False)
    count_col = 'RatingDistTotal' if 'RatingDistTotal' in frame else 'CountsOfReview'
    counts = pd.to_numeric(frame[count_col].astype(str).str.rsplit(':', n=1).str[-1], errors='coerce')
    return pd.DataFrame({
        'title': frame['Name'], 'vote_count': counts,
        'vote_average': pd.to_numeric(frame['Rating'], errors='coerce'),
        'year': pd.to_numeric(frame['PublishYear'], errors='coerce') if 'PublishYear' in frame else float('nan'),
        'category': frame['Authors'].fillna('').astype(str) if 'Authors' in frame else '',
    })

source = uploaded if uploaded is not None else path
try:
    if uploaded is None and not __import__('os').path.isfile(path):
        st.warning(f'Không tìm thấy file: {path}. Hãy upload file hoặc sửa đường dẫn.')
        st.stop()
    if dataset == 'Movies (IMDB)':
        items = movie_loader(source)
    elif dataset == 'book1-100k':
        items = book_loader(source)
    else:
        items = amazon_loader(source, meta_path or None)

    items['vote_count'] = pd.to_numeric(items['vote_count'], errors='coerce')
    items['vote_average'] = pd.to_numeric(items['vote_average'], errors='coerce')
    items = items.dropna(subset=['vote_count', 'vote_average'])
    if items.empty:
        st.error('Không tìm thấy đánh giá hợp lệ trong file.')
        st.stop()
    quantile = st.sidebar.slider('Phân vị tính m', 0.50, 0.99, 0.80, 0.01)
    threshold = items['vote_count'].quantile(quantile)
    global_mean = items['vote_average'].mean()
    items = items[items['vote_count'] >= threshold].copy()
    label = 'Thể loại / danh mục / tác giả'
    category = st.sidebar.text_input(label, '')
    if category:
        items = items[items['category'].fillna('').astype(str).str.contains(category, case=False, regex=False)]
    year_values = pd.to_numeric(items['year'], errors='coerce').dropna() if 'year' in items else pd.Series(dtype=float)
    if not year_values.empty:
        years = st.sidebar.slider('Khoảng năm', int(year_values.min()), int(year_values.max()),
                                  (int(year_values.min()), int(year_values.max())))
        items = items[pd.to_numeric(items['year'], errors='coerce').between(*years)]
    if dataset == 'Movies (IMDB)' and 'runtime' in items:
        runtime = st.sidebar.slider('Thời lượng (phút)', 30, 300, (45, 300))
        items = items[items['runtime'].between(*runtime)]
    top_n = st.sidebar.number_input('Số kết quả', min_value=1, max_value=100, value=10)
    denominator = items['vote_count'] + threshold
    zero_denominator = denominator.eq(0)
    safe_denominator = denominator.mask(zero_denominator, 1)
    items['score'] = ((items['vote_count'] / safe_denominator) * items['vote_average']
                      + (threshold / safe_denominator) * global_mean)
    items.loc[zero_denominator, 'score'] = global_mean
    st.caption(f'{len(items):,} item | m = {threshold:.2f} | C = {global_mean:.3f}')
    columns = [name for name in ['title', 'vote_count', 'vote_average', 'score', 'year', 'runtime', 'category']
               if name in items]
    st.dataframe(items.sort_values('score', ascending=False)[columns].head(int(top_n)),
                 use_container_width=True)
except (KeyError, ValueError, OSError) as error:
    st.error(f'Lỗi khi nạp hoặc lọc dữ liệu: {error}')
