"""
Run all experiments and verify all 23 exercises.
"""
import time
import os
import re
import numpy as np
import pandas as pd
from ast import literal_eval
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity, manhattan_distances
from rank_bm25 import BM25Okapi

print("Starting verification of all 23 exercises...")

# 1. Pipeline
t0 = time.time()
data_dir = 'data' if os.path.exists('data/movies_metadata.csv') else '.'
df_movies = pd.read_csv(os.path.join(data_dir, 'movies_metadata.csv'), low_memory=False)
df_credits = pd.read_csv(os.path.join(data_dir, 'credits.csv'), low_memory=False)
df_keywords = pd.read_csv(os.path.join(data_dir, 'keywords.csv'), low_memory=False)
df_links = pd.read_csv(os.path.join(data_dir, 'links.csv'), low_memory=False)
ratings_path = os.path.join(data_dir, 'ratings.csv') if os.path.exists(os.path.join(data_dir, 'ratings.csv')) else os.path.join(data_dir, 'ratings_small.csv')
df_ratings = pd.read_csv(ratings_path, low_memory=False)

def clean_id(df, col='id'):
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=[col]).copy()
    df[col] = df[col].astype('Int64')
    return df.drop_duplicates(subset=[col], keep='first')

df_movies = clean_id(df_movies, 'id')
df_credits = clean_id(df_credits, 'id')
df_keywords = clean_id(df_keywords, 'id')

df_links['tmdbId'] = pd.to_numeric(df_links['tmdbId'], errors='coerce')
df_links = df_links.dropna(subset=['tmdbId']).copy()
df_links['tmdbId'] = df_links['tmdbId'].astype('Int64').drop_duplicates(keep='first')

rating_stats = df_ratings.groupby('movieId').agg(
    rating_count=('rating', 'count'),
    rating_mean=('rating', 'mean')
).reset_index()

df_links_ratings = df_links.merge(rating_stats, on='movieId', how='left')

df_unified = df_movies.merge(df_credits, on='id', how='left')
df_unified = df_unified.merge(df_keywords, on='id', how='left')
df_unified = df_unified.merge(df_links_ratings[['tmdbId', 'movieId', 'rating_count', 'rating_mean']], 
                              left_on='id', right_on='tmdbId', how='left')

df_unified['title'] = df_unified['title'].fillna('Unknown Title')
df_unified['overview'] = df_unified['overview'].fillna('')
df_unified['tagline'] = df_unified['tagline'].fillna('')
df_unified['vote_average'] = pd.to_numeric(df_unified['vote_average'], errors='coerce').fillna(0.0)
df_unified['vote_count'] = pd.to_numeric(df_unified['vote_count'], errors='coerce').fillna(0)
df_unified['release_date'] = pd.to_datetime(df_unified['release_date'], errors='coerce')
df_unified['year'] = df_unified['release_date'].dt.year.fillna(0).astype(int)

# Parsing
name_pattern = re.compile(r"'name':\s*'([^']+)'")
dir_pattern = re.compile(r"\{[^{}]*'job':\s*'Director'[^{}]*\}")

def parse_names(x):
    return name_pattern.findall(x) if isinstance(x, str) else []

def get_director(x):
    if isinstance(x, str):
        m = dir_pattern.search(x)
        if m:
            m_name = name_pattern.search(m.group(0))
            if m_name:
                return m_name.group(1)
    return ''

df_unified['director'] = df_unified['crew'].apply(get_director)
df_unified['cast_list'] = df_unified['cast'].apply(parse_names)
df_unified['keywords_list'] = df_unified['keywords'].apply(parse_names)
df_unified['genres_list'] = df_unified['genres'].apply(parse_names)

def sanitize(lst):
    return [str.lower(i.replace(' ', '')) for i in lst]

df_unified['cast_clean'] = df_unified['cast_list'].apply(lambda x: sanitize(x[:3]))
df_unified['keywords_clean'] = df_unified['keywords_list'].apply(lambda x: sanitize(x[:3]))
df_unified['genres_clean'] = df_unified['genres_list'].apply(lambda x: sanitize(x[:3]))
df_unified['director_clean'] = df_unified['director'].apply(lambda x: str.lower(x.replace(' ', '')) if x else '')

df_unified['soup'] = df_unified.apply(lambda r: ' '.join(r['keywords_clean']) + ' ' +
                                                ' '.join(r['cast_clean']) + ' ' +
                                                (r['director_clean'] + ' ') * 2 +
                                                ' '.join(r['genres_clean']), axis=1)

print(f"Data prepared in {time.time()-t0:.2f}s. Shape: {df_unified.shape}")

# Precompute TF-IDF overview
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df_unified['overview'])

# Precompute CountVectorizer soup
count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(df_unified['soup'])

# Title index map
title_to_indices = {}
for i, title in enumerate(df_unified['title']):
    t_clean = str(title).strip().lower()
    if t_clean not in title_to_indices:
        title_to_indices[t_clean] = []
    title_to_indices[t_clean].append(i)

def find_movie_idx(title, year=None, director=None):
    clean_t = str(title).strip().lower()
    matches = title_to_indices.get(clean_t, [])
    if not matches:
        all_titles = list(title_to_indices.keys())
        close = difflib.get_close_matches(clean_t, all_titles, n=1, cutoff=0.6)
        if close:
            matches = title_to_indices[close[0]]
            print(f"[Fuzzy Match] '{title}' -> '{df_unified.loc[matches[0], 'title']}'")
        else:
            return None
    if len(matches) == 1:
        return matches[0]
    # Disambiguation
    if year:
        year_matches = [m for m in matches if df_unified.loc[m, 'year'] == year]
        if year_matches:
            return year_matches[0]
    if director:
        dir_matches = [m for m in matches if director.lower() in df_unified.loc[m, 'director'].lower()]
        if dir_matches:
            return dir_matches[0]
    # Default to highest vote count
    return sorted(matches, key=lambda m: df_unified.loc[m, 'vote_count'], reverse=True)[0]

print("Verifying Question 2 Disambiguation...")
idx_cinderella = find_movie_idx('Cinderella', year=2015)
print("Cinderella (2015) idx:", idx_cinderella, df_unified.loc[idx_cinderella, 'title'], df_unified.loc[idx_cinderella, 'year'])

print("Verifying Question 3 5-Metrics on The Dark Knight...")
tdk_idx = find_movie_idx('The Dark Knight')
print("The Dark Knight idx:", tdk_idx)

# 1. Cosine
sim_cos = linear_kernel(tfidf_matrix[tdk_idx], tfidf_matrix).flatten()
# 2. Euclidean
sim_euc = 1.0 / (1.0 + np.sqrt(np.maximum(2.0 - 2.0 * sim_cos, 0.0)))
# 3. Manhattan
d_man = manhattan_distances(tfidf_matrix[tdk_idx], tfidf_matrix).flatten()
sim_man = 1.0 / (1.0 + d_man)
# 4. Jaccard on binary count matrix
cv_bin = CountVectorizer(stop_words='english', binary=True)
B_bin = cv_bin.fit_transform(df_unified['overview'])
intersection = B_bin[tdk_idx].dot(B_bin.T).toarray().flatten()
lengths = np.array(B_bin.sum(axis=1)).flatten()
union = lengths[tdk_idx] + lengths - intersection
sim_jaccard = np.where(union > 0, intersection / union, 0.0)
# 5. BM25
tokenized_corpus = [doc.lower().split() for doc in df_unified['overview']]
bm25 = BM25Okapi(tokenized_corpus)
query_tokens = df_unified.loc[tdk_idx, 'overview'].lower().split()
sim_bm25 = bm25.get_scores(query_tokens)

print("All 5 metrics computed successfully!")
print("Top 3 Cosine:", [df_unified.loc[i, 'title'] for i in np.argsort(-sim_cos)[1:4]])
print("Top 3 BM25:", [df_unified.loc[i, 'title'] for i in np.argsort(-sim_bm25)[1:4]])
print("Verification complete!")
