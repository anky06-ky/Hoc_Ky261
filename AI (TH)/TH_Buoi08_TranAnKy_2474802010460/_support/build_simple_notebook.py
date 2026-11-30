"""Tạo và chạy notebook 40 bài với code đơn giản, chú thích tiếng Việt."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from time import perf_counter
import ast
import io
import json
import os
import sys
import textwrap
import tokenize

import nbformat
from nbclient import NotebookClient

from notebook_anime import add_anime
from notebook_netflix import add_netflix
from notebook_myntra import add_myntra
from simple_common import SETUP, HELPERS
from simple_anime import CODE as ANIME
from simple_netflix import CODE as NETFLIX
from simple_myntra import CODE as MYNTRA
from simple_apps import NETFLIX as APP_NETFLIX, MYNTRA as APP_MYNTRA, notebook_code

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'TH08_TranAnKy_2474802010460.ipynb'
NETFLIX[14] = notebook_code('netflix', APP_NETFLIX)
MYNTRA[14] = notebook_code('myntra', APP_MYNTRA)


class NotebookDonGian:
    """Bộ tạo file; class này không được đưa vào notebook của sinh viên."""
    def __init__(self):
        self.cells = []
        self.index = []

    def md(self, text):
        text = text.replace('`export_apps()`', 'đoạn lưu file ở bài 14')
        text = text.replace('Các hàm bên dưới nằm trực tiếp trong notebook. Các bài tiếp theo gọi lại chúng để tránh lặp code.',
                            'Các hàm được viết ngay trong bài cần dùng, kèm comment tiếng Việt cho từng bước.')
        self.cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip()))

    def code(self, text):
        text = textwrap.dedent(text).strip()
        ast.parse(text)
        self.cells.append(nbformat.v4.new_code_cell(text))

    def module(self, name):
        # Bản đơn giản không chèn class hay module dài vào đầu mỗi phần
        pass

    def exercise(self, group, number, title, requirements, old_code, discussion):
        source = {'Anime': ANIME, 'Netflix': NETFLIX, 'Myntra': MYNTRA}[group][number]
        if number == 14:
            requirements = requirements.replace('export_apps()', 'đoạn lưu file bên dưới')
            discussion = discussion.replace('`export_apps()`', 'đoạn lưu file bên trên')
        self.index.append((group, number, title))
        self.md(f'### {group} — Bài {number}. {title}\n\n**Cách làm:**\n\n{requirements}')
        self.code(source)
        self.md('**Nhận xét:** ' + discussion)


FINAL_CHECKS = r'''
# Kiểm tra các trường hợp dễ cho kết quả sai sau khi viết lại code
so_kiem_tra = 0
def kiem_tra(dieu_kien, noi_dung):
    global so_kiem_tra
    assert dieu_kien, noi_dung
    so_kiem_tra += 1
    print('Đạt:', noi_dung)

kiem_tra(len(df_anime) == 12294, 'Dùng đủ catalog Anime')
kiem_tra(len(df_rating) == 6337232, 'Số đánh giá hợp lệ giữ nguyên sau khi viết lại')
kiem_tra(20 not in recommend_by_genre('Naruto')['anime_id'].tolist(), 'Loại anime đầu vào')
kiem_tra(anime_ngan['episodes'].le(12).all(), 'Anime ngắn đúng số tập')
kiem_tra(anime_dai['episodes'].ge(50).all(), 'Anime dài đúng số tập')
for user_id in anime_users:
    top = recommend_for_user(user_id)
    da_xem = df_da_xem.loc[df_da_xem['user_id'] == user_id, 'anime_id']
    kiem_tra(not set(da_xem) & set(top['anime_id']), 'Không gợi ý lại lịch sử user ' + str(user_id))
kiem_tra(not {20, 1735, 1535} & set(top_sau['anime_id']), 'Cold-start loại anime đã phản hồi')
kiem_tra(not top_nhieu_so_thich['anime_id'].duplicated().any(), 'Hai cụm sở thích không trùng khuyến nghị')
kiem_tra(recommend_netflix_by_query('zzzxxyyqqq').empty, 'Netflix không tạo kết quả giả cho từ chưa học')
kiem_tra(netflix_source not in recommend_netflix_by_description(netflix_source)['show_id'].tolist(), 'Loại phim đầu vào')
kiem_tra(not set(netflix_favorites) & set(recommend_netflix_from_favorites(netflix_favorites)['show_id']), 'Loại phim yêu thích')
top = recommend_netflix_with_filters(netflix_preferences)
kiem_tra(not top.empty and top['type'].eq('Movie').all() and top['rating'].eq('TV-PG').all(), 'Lọc Netflix đúng loại và phân loại tuổi')
kiem_tra(top['release_year'].between(2000, 2020).all(), 'Lọc Netflix đúng khoảng năm')
kiem_tra(recommend_netflix_with_filters({'countries': ['not a real country'], 'query': 'family'}).empty, 'Điều kiện cứng không tồn tại trả rỗng')
top = recommend_netflix_duration(phim_tv, max_duration=3)
kiem_tra(not top.empty and top['type'].eq('TV Show').all() and top['seasons'].le(3).all(), 'Không trộn phút với số mùa')
kiem_tra(lay_mau('Navy Blue & Grey') == ['blue', 'gray'], 'Chuẩn hóa màu tương đương')
kiem_tra('unisex' not in nhom_gender_phu_hop('boys'), 'Tách nhóm trẻ em và người lớn')
kiem_tra(recommend_myntra_by_query('zzzxxyyqqq').empty, 'Myntra không tạo kết quả giả cho từ chưa học')
kiem_tra(myntra_source not in recommend_myntra_by_description(myntra_source)['ProductID'].tolist(), 'Loại sản phẩm đầu vào')
top = recommend_by_price(myntra_source)
kiem_tra(not top.empty and top['price_difference_pct'].abs().le(20+1e-9).all(), 'Giữ dung sai giá 20%')
top = recommend_cheaper(myntra_source)
kiem_tra(not top.empty and top['savings_pct'].ge(10-1e-9).all(), 'Sản phẩm thay thế rẻ hơn ít nhất 10%')
top = recommend_by_preferences(dict(myntra_preferences, brand='a brand that does not exist'), soft=True)
kiem_tra(not top.empty and top['Price (INR)'].between(0, 5000).all(), 'Lọc mềm vẫn giữ ngân sách')
kiem_tra(top['gender_clean'].isin(['men', 'unisex']).all() and top['product_type'].eq('shirt').all(), 'Lọc mềm giữ đối tượng và loại')
kiem_tra(top['explanation'].str.contains('brand: nới lỏng').all(), 'Giải thích tiêu chí đã nới lỏng')
kiem_tra(not set(myntra_favorites) & set(recommend_myntra_from_favorites(myntra_favorites)['ProductID']), 'Loại sản phẩm yêu thích')
try:
    recommend_myntra_from_favorites(myntra_favorites, [0, 0, 0])
    kiem_tra(False, 'Từ chối tổng trọng số bằng 0')
except ValueError:
    kiem_tra(True, 'Từ chối tổng trọng số bằng 0')

# Kiểm tra tất cả 11 chế độ của hai ứng dụng mới
for ten_app, cac_che_do in [
    ('netflix', ['Theo mô tả phim', 'Theo metadata', 'Từ nhiều phim yêu thích', 'Từ mô tả tự do', 'Theo điều kiện']),
    ('myntra', ['Theo mô tả sản phẩm', 'Theo metadata', 'Tương tự nhưng rẻ hơn', 'Theo ngân sách và sở thích', 'Từ nhiều sản phẩm yêu thích', 'Từ mô tả tự do'])]:
    app = AppTest.from_file(str(THU_MUC_APP / (ten_app + '_app.py')), default_timeout=120).run()
    for che_do in cac_che_do:
        app.sidebar.selectbox[0].select(che_do).run(timeout=120)
        kiem_tra(not app.exception and len(app.dataframe) > 0, ten_app + ': ' + che_do)
    del app

bao_cao = {'so_bai': 40, 'so_kiem_tra_dat': so_kiem_tra, 'so_anime': len(df_anime),
           'rating_hop_le': len(df_rating), 'so_netflix': len(df_netflix), 'so_myntra': len(df_myntra),
           'so_sanh_mo_hinh': ket_qua_so_sanh}
(KET_QUA / 'kiem_tra_ban_don_gian.json').write_text(json.dumps(bao_cao, ensure_ascii=False, indent=2), encoding='utf-8')
print('Hoàn thành đủ 40 bài và', so_kiem_tra, 'kiểm tra. Code không dùng class; comment bằng tiếng Việt.')
'''


def author():
    book = NotebookDonGian()
    book.md('''# BÀI THỰC HÀNH BUỔI 08 — HỆ KHUYẾN NGHỊ

**Sinh viên:** Trần An Kỳ · **MSSV:** 2474802010460 · **Ngày đề:** 10/11/2026

## Bản code đơn giản, comment tiếng Việt

- Đủ **40 bài trong một notebook**: Anime 12 bài, Netflix 14 bài, Myntra 14 bài.
- Dùng biến, hàm, vòng lặp và các thao tác Pandas/scikit-learn cơ bản; **không dùng class**.
- Mỗi bài trình bày cách làm, code có chú thích tiếng Việt, kết quả và nhận xét.
- Đọc lần lượt và chạy từ trên xuống. Các hàm nằm ngay tại bài sử dụng, không cần file Python hỗ trợ.

## Chạy lại

Đặt notebook cạnh `Data/` có bốn CSV gốc, chọn Python `.venv` rồi **Restart Kernel → Run All**.
Các thư viện dùng: pandas, numpy, scipy, scikit-learn, matplotlib, wordcloud, joblib và streamlit.
Notebook lưu bảng/hình vào `results/`. Hai bài 14 có toàn bộ code Streamlit; khi chạy sẽ tự
xuất script và dữ liệu vector vào `streamlit_apps/` để mở ứng dụng web.

## Cách đọc kết quả

Cosine được tính cho từng truy vấn, không tạo ma trận vuông lớn. So mô hình bằng thời gian,
độ trùng Top 10 và đa dạng; đây **không phải accuracy** vì chưa có nhãn relevance/test set.
Overlap là tỷ lệ phần tử chung; Jaccard là kích thước phần giao chia phần hợp. Hai danh sách
rỗng được quy ước điểm so sánh bằng 0. Seed 42 cố định các bước chọn mẫu và K-Means.

Dùng toàn bộ CSV do đề cung cấp; không tải thêm dữ liệu hoặc mô hình. Phiên bản/giấy phép
upstream chưa có trong tài liệu đi kèm. Điểm -1 Anime là chưa đánh giá; rating Netflix là
phân loại độ tuổi; giá Myntra là INR. Dữ liệu gốc được giữ nguyên.
''')
    book.md('## 0. Nạp thư viện và thiết lập đường dẫn')
    book.code(SETUP)
    book.md('## Một số hàm nhỏ dùng lại\n\nCác hàm này chỉ làm một việc: làm sạch chữ, tìm vị trí, lấy Top N, so danh sách hoặc lưu kết quả.')
    book.code(HELPERS)
    add_anime(book)
    add_netflix(book)
    add_myntra(book)
    book.md('# Kiểm tra lại kết quả\n\nKiểm tra các điều kiện quan trọng sau khi đơn giản hóa và tất cả chế độ của hai app.')
    book.code(FINAL_CHECKS)
    book.md('''## Kết luận

Đã áp dụng cùng quy trình: làm sạch → tạo vector → tính độ tương đồng → lọc → lấy Top 10.
Anime thêm hồ sơ người dùng, nhiều nhóm sở thích và phản hồi cold-start. Netflix và Myntra
kết hợp nội dung với metadata; các tiêu chí bắt buộc được kiểm tra trước khi xếp hạng.

Các kết quả được tính thật trong cell. Độ trùng, đa dạng và tốc độ chưa chứng minh độ chính xác
khuyến nghị; cần dữ liệu đánh giá độc lập trước khi kết luận phương pháp nào tốt hơn.

Tài liệu: [TF-IDF và CountVectorizer](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction),
[Cosine](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html),
[Streamlit cache](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource).
''')
    assert len(book.index) == 40
    notebook = nbformat.v4.new_notebook(cells=book.cells, metadata={
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
        'language_info': {'name': 'python', 'version': '3.14'},
        'authors': [{'name': 'Trần An Kỳ'}]})
    # Chắc chắn notebook không có class và không nhập file helper của dự án
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            tree = ast.parse(cell.source)
            assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    nbformat.validate(notebook)
    return notebook


def main():
    notebook = author()
    nbformat.write(notebook, OUTPUT)
    print('Đã tạo notebook:', len(notebook.cells), 'cell, đủ 40 bài.', flush=True)
    if '--author-only' in sys.argv:
        return
    kernel_root = ROOT / '.jupyter' / 'kernels' / 'th08'
    kernel_root.mkdir(parents=True, exist_ok=True)
    (kernel_root / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'TH08 Python', 'language': 'python'}), encoding='utf-8')
    os.environ['JUPYTER_PATH'] = str(ROOT / '.jupyter') + os.pathsep + os.environ.get('JUPYTER_PATH', '')
    def progress(cell, cell_index, **kwargs):
        print(f'Cell {cell_index+1}/{len(notebook.cells)}: {cell.source.splitlines()[0][:90]}', flush=True)
    client = NotebookClient(notebook, timeout=600, kernel_name='th08', allow_errors=False,
                            resources={'metadata': {'path': str(ROOT)}}, on_cell_start=progress)
    status = 'failed'
    start = perf_counter()
    try:
        client.execute()
        status = 'success'
    finally:
        notebook.metadata.kernelspec = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
        nbformat.write(notebook, OUTPUT)
        with (ROOT / 'notes' / 'experiments.md').open('a', encoding='utf-8') as log:
            log.write(f'\n## {datetime.now(timezone(timedelta(hours=7))).isoformat()} - Simplified notebook\n\n'
                      '- Request: simplify code and use Vietnamese comments; retain one notebook and all 40 exercises.\n'
                      '- Command: `.venv/Scripts/python.exe _support/build_simple_notebook.py`.\n'
                      f'- Status: {status}; execution wall time: {perf_counter()-start:.2f} seconds.\n'
                      '- Full supplied catalogs/interactions, seed 42, same descriptive evaluation scope; no held-out accuracy claim.\n'
                      '- Previous notebook and maintenance scripts backed up in `notes/backup_truoc_khi_don_gian.zip`.\n')
    from nbconvert import HTMLExporter
    html_output, _ = HTMLExporter().from_notebook_node(notebook)
    (ROOT / 'results' / 'TH08_TranAnKy_2474802010460.html').write_text(html_output, encoding='utf-8')
    code = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert all(cell.execution_count is not None for cell in code)
    assert not [o for cell in code for o in cell.outputs if o.output_type == 'error']
    print('HOÀN THÀNH:', len(code), 'cell code đã chạy, không có lỗi.', flush=True)


if __name__ == '__main__':
    main()
