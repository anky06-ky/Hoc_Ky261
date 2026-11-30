"""Lõi hệ khuyến nghị cơ bản (Weighted Rating) dùng chung cho Movies / Amazon / Books."""
import json, gzip, ast
import numpy as np
import pandas as pd

STD_COLS = ['title', 'vote_count', 'vote_average', 'year', 'category']


# ---------------------------------------------------------------- lõi tính điểm
def basic_recommender(items, quantile=0.80, category=None, year_range=None,
                      runtime_range=None, top_n=10):
    """items: DataFrame chuẩn hoá gồm title, vote_count, vote_average, year, category
    (tuỳ chọn: runtime). Trả về top_n item có Weighted Rating cao nhất."""
    if not 0 <= quantile <= 1:
        raise ValueError('quantile phải nằm trong khoảng 0 đến 1.')
    if top_n < 1:
        raise ValueError('top_n phải lớn hơn hoặc bằng 1.')
    required = {'vote_count', 'vote_average'}
    missing = required.difference(items.columns)
    if missing:
        raise KeyError(f'Thiếu cột bắt buộc: {sorted(missing)}')

    items = items.copy()
    items['vote_count'] = pd.to_numeric(items['vote_count'], errors='coerce')
    items['vote_average'] = pd.to_numeric(items['vote_average'], errors='coerce')
    items = items.dropna(subset=['vote_count', 'vote_average'])
    items = items[(items['vote_count'] >= 0) & (items['vote_average'] >= 0)]
    if items.empty:
        items['score'] = pd.Series(dtype=float)
        return items

    C = items['vote_average'].mean()
    m = items['vote_count'].quantile(quantile)
    q = items[items['vote_count'] >= m].copy()
    v, R = q['vote_count'], q['vote_average']
    denominator = v + m
    safe_denominator = denominator.mask(denominator.eq(0), 1)
    q['score'] = (v / safe_denominator) * R + (m / safe_denominator) * C
    q.loc[denominator.eq(0), 'score'] = C

    if category and 'category' in q:
        q = q[q['category'].fillna('').str.contains(category, case=False, regex=False)]
    if year_range and 'year' in q:
        lo, hi = year_range
        years = pd.to_numeric(q['year'], errors='coerce')
        q = q[years.between(lo, hi)]
    if runtime_range and 'runtime' in q:
        lo, hi = runtime_range
        runtimes = pd.to_numeric(q['runtime'], errors='coerce')
        q = q[runtimes.between(lo, hi)]
    q.attrs['m'], q.attrs['C'] = m, C
    return q.sort_values('score', ascending=False).head(top_n)


def get_mC(items, quantile=0.80):
    if not 0 <= quantile <= 1:
        raise ValueError('quantile phải nằm trong khoảng 0 đến 1.')
    items = items.copy()
    items['vote_count'] = pd.to_numeric(items['vote_count'], errors='coerce')
    items['vote_average'] = pd.to_numeric(items['vote_average'], errors='coerce')
    items = items.dropna(subset=['vote_count', 'vote_average'])
    if items.empty:
        return float('nan'), float('nan')
    return items['vote_count'].quantile(quantile), items['vote_average'].mean()


# ---------------------------------------------------------------- loaders
def load_movies(path):
    df = pd.read_csv(path, low_memory=False)
    for c in ['vote_count', 'vote_average', 'runtime']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    def names(x):
        try:
            return ', '.join(i['name'] for i in ast.literal_eval(x))
        except Exception:
            return ''
    out = pd.DataFrame({
        'title': df['title'],
        'vote_count': df['vote_count'],
        'vote_average': df['vote_average'],
        'year': pd.to_datetime(df['release_date'], errors='coerce').dt.year,
        'category': df['genres'].fillna('[]').apply(names),
        'runtime': df['runtime'],
    })
    return out


def _read_jsonl(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as f:
        for line in f:
            try:
                yield json.loads(line)
            except Exception:
                continue


def load_amazon(ratings_path, meta_path=None):
    """Amazon Review Data (ratings only): item, user, rating, timestamp.
    meta_path (tuỳ chọn): meta_*.json(.gz) để lấy tên sản phẩm + danh mục."""
    cols = ['item', 'user', 'rating', 'timestamp']
    r = pd.read_csv(ratings_path, header=None, names=cols)
    # nếu file có dòng header thì dòng đầu rating không phải số -> bỏ
    r['rating'] = pd.to_numeric(r['rating'], errors='coerce')
    r['timestamp'] = pd.to_numeric(r['timestamp'], errors='coerce')
    r = r.dropna(subset=['rating'])
    unit = 'ms' if r['timestamp'].max() > 1e11 else 's'
    r['year'] = pd.to_datetime(r['timestamp'], unit=unit, errors='coerce').dt.year

    g = r.groupby('item').agg(vote_count=('rating', 'size'),
                              vote_average=('rating', 'mean'),
                              year=('year', 'max')).reset_index()
    g['title'] = g['item']
    g['category'] = ''
    if meta_path:
        rows = []
        wanted = set(g['item'])
        for d in _read_jsonl(meta_path):
            key = d.get('asin') or d.get('parent_asin')
            if key in wanted:
                cat = d.get('main_cat') or ''
                if not cat and d.get('category'):
                    cat = d['category'][0] if isinstance(d['category'], list) else str(d['category'])
                rows.append((key, d.get('title') or key, cat))
        if rows:
            meta = pd.DataFrame(rows, columns=['item', 'm_title', 'm_cat']).drop_duplicates('item')
            g = g.merge(meta, on='item', how='left')
            g['title'] = g['m_title'].fillna(g['item'])
            g['category'] = g['m_cat'].fillna('')
            g = g.drop(columns=['m_title', 'm_cat'])
    return g[STD_COLS]


def load_books(path, mapping=None):
    """Goodreads book1-100k.csv. Tự suy luận số lượt đánh giá từ RatingDistTotal
    (dạng 'total:1234') hoặc CountsOfReview. Có thể truyền mapping để đổi tên cột."""
    df = pd.read_csv(path, low_memory=False)
    mp = {'title': 'Name', 'avg': 'Rating', 'year': 'PublishYear',
          'author': 'Authors', 'lang': 'Language'}
    if mapping:
        mp.update(mapping)
    for k in ['title', 'avg']:
        if mp[k] not in df.columns:
            raise KeyError(f"Thiếu cột '{mp[k]}'. Các cột hiện có: {list(df.columns)}")
    if 'RatingDistTotal' in df.columns:
        cnt = pd.to_numeric(df['RatingDistTotal'].astype(str).str.split(':').str[-1], errors='coerce')
    elif 'CountsOfReview' in df.columns:
        cnt = pd.to_numeric(df['CountsOfReview'], errors='coerce')
    else:
        raise KeyError('Không tìm thấy cột số lượt đánh giá (RatingDistTotal / CountsOfReview).')
    cat = df[mp['author']].fillna('') if mp['author'] in df.columns else ''
    return pd.DataFrame({
        'title': df[mp['title']],
        'vote_count': cnt,
        'vote_average': pd.to_numeric(df[mp['avg']], errors='coerce'),
        'year': pd.to_numeric(df[mp['year']], errors='coerce') if mp['year'] in df.columns else np.nan,
        'category': cat,     # với sách dùng "tác giả" làm tiêu chí lọc
    })
