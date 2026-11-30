"""Author and execute the single, self-contained TH08 submission notebook."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import nbformat
from nbclient import NotebookClient

from notebook_anime import add_anime
from notebook_netflix import add_netflix
from notebook_myntra import add_myntra

sys.stdout.reconfigure(encoding="utf-8")
SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent if SOURCE.name == '_support' else SOURCE
OUTPUT = ROOT / "TH08_TranAnKy_2474802010460.ipynb"
TZ = timezone(timedelta(hours=7))


class Submission:
    def __init__(self):
        self.cells = []
        self.exercises = []

    def md(self, source):
        self.cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(source).strip()))

    def code(self, source):
        source = textwrap.dedent(source).strip()
        compile(source, "notebook_cell", "exec")
        if any(ord(c) < 32 and c not in "\n\t\r" for c in source):
            raise ValueError("Unexpected control character in notebook source")
        self.cells.append(nbformat.v4.new_code_cell(source))

    def module(self, filename):
        source = (SOURCE / filename).read_text(encoding="utf-8")
        source = re.sub(r"^from common import .+\n", "", source, flags=re.M)
        if filename == "common.py":
            source = re.sub(r'^ROOT = Path\(__file__\).resolve\(\).parent\n.*?^DATA = ROOT / "Data"\n',
                            "", source, flags=re.M | re.S)
        self.code(source)

    def exercise(self, group, number, title, requirements, source, discussion):
        self.exercises.append((group, number, title))
        self.md(f"### {group} — Bài {number}. {title}\n\n**Yêu cầu và cách làm.**\n\n{requirements}")
        self.code(source)
        self.md("**Nhận xét.** " + discussion)


def author():
    book = Submission()
    book.md("""# BÀI THỰC HÀNH BUỔI 08 — HỆ KHUYẾN NGHỊ LỌC NỘI DUNG

**Sinh viên:** Trần An Kỳ · **MSSV:** 2474802010460  
**Môn:** Trí tuệ nhân tạo ứng dụng (thực hành) · **Ngày đề:** 10/11/2026

## Nội dung: đủ 40 bài trong một notebook

1. **Phần I — Anime + rating.csv:** 12 bài, từ làm sạch đến hồ sơ người dùng và cold-start.
2. **Phần II — Netflix:** 14 bài, description/metadata, lọc điều kiện và ứng dụng Streamlit.
3. **Phần III — Myntra:** 14 bài, mô tả sản phẩm, metadata, giá và ứng dụng Streamlit.

## Cách chạy

- Đặt **file notebook này cạnh thư mục `Data/`** chứa bốn CSV gốc.
- Chọn kernel Python có pandas, numpy, scipy, scikit-learn, matplotlib, wordcloud,
  streamlit, nbformat, nbclient và ipykernel; tại dự án chọn `.venv/Scripts/python.exe`.
- Dùng **Restart Kernel → Run All**. Tất cả hàm và mã hai app đã nhúng ngay trong notebook;
  không cần các file helper `.py` có sẵn để chạy notebook.
- Các bảng/biểu đồ tự lưu vào `results/`; mã app được xuất vào `streamlit_apps/` để chạy web.
- Thời gian và kết quả lưu sẵn dưới đây là từ lần thực thi thật, không phải dữ liệu điền tay.

## Dữ liệu, phương pháp và phạm vi kết luận

Nguồn trực tiếp là bốn CSV do đề cung cấp trong `Data/`; phiên bản và giấy phép upstream
không được đính kèm nên chưa xác minh độc lập. Không tải thêm dataset hoặc mô hình.
Seed = 42. Phân tích dùng toàn bộ catalog và toàn bộ dòng rating được cung cấp, sau làm sạch.
Các truy vấn so mô hình dùng 20 mục được chọn cố định bằng seed.

Không có nhãn relevance hay giao thức train/validation/test trong đề. Vì vậy chỉ báo cáo
**độ đồng thuận Top 10, chi phí xử lý và độ đa dạng**, không gọi các số đó là accuracy/Precision@K.
IDF học trên catalog để truy hồi nội dung; hồ sơ dùng lịch sử hiện có, chưa là thử nghiệm dự báo
rating tương lai. Nếu đánh giá dự báo cần tách tương tác và chỉ xây hồ sơ từ phần train.

Cosine được tính theo từng truy vấn trên ma trận thưa để tránh cấp phát ma trận vuông lớn.
Tất cả điểm xếp hạng, kể cả điểm kết hợp, được ghi rõ công thức trong từng bài.
""")
    book.md("""## 0. Khởi tạo môi trường, hiển thị và lưu kết quả

Cell này tự tìm `Data/` theo thư mục đang mở. Các ảnh dùng tiếng Anh để trục/nhãn hiển thị
ổn định trên nhiều hệ điều hành; phần phân tích và nhận xét dùng tiếng Việt.
""")
    book.code(r'''
from pathlib import Path
from time import perf_counter
from datetime import datetime, timedelta, timezone
import gc
import json
import sys
import platform
import hashlib
import importlib.metadata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from IPython.display import display
from wordcloud import WordCloud

ROOT = Path.cwd()
if not (ROOT / 'Data').is_dir():
    candidate = ROOT / 'TH_Buoi08_TranAnKy_2474802010460'
    if (candidate / 'Data').is_dir():
        ROOT = candidate
    else:
        raise FileNotFoundError('Đặt notebook cạnh Data/ và chạy kernel tại thư mục này.')
DATA = ROOT / 'Data'
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)
APP_DIR = ROOT / 'streamlit_apps'
np.random.seed(42)
rng = np.random.default_rng(42)
pd.set_option('display.max_colwidth', 95)
pd.set_option('display.max_columns', 14)
pd.set_option('display.float_format', lambda v: f'{v:.4f}')
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.size': 10})
metrics = {'seed': 42, 'executed_at': datetime.now(timezone(timedelta(hours=7))).isoformat(),
           'python': platform.python_version()}

def table(name, frame):
    display(frame)
    frame.to_csv(RESULTS / (name + '.csv'), index=False, encoding='utf-8-sig')

def finish_figure(name):
    figure = plt.gcf()
    figure.text(.01, .008, 'Source: supplied TH08 CSV files · Full catalog · 10 Nov 2026',
                fontsize=8, color='dimgray')
    figure.tight_layout(rect=(0, .035, 1, 1))
    figure.savefig(RESULTS / (name + '.png'), dpi=140, bbox_inches='tight')
    plt.show()
    plt.close(figure)

print('Python:', platform.python_version(), '· OS:', platform.system())
display(pd.DataFrame([{'package': package, 'version': importlib.metadata.version(package)}
                      for package in ['pandas', 'numpy', 'scipy', 'scikit-learn', 'matplotlib',
                                      'wordcloud', 'streamlit', 'nbformat', 'nbclient', 'ipykernel']]))
for name in ['anime.csv', 'rating.csv', 'netflix_titles.csv', 'myntra_products_catalog.csv']:
    assert (DATA / name).is_file(), name
''')
    book.md("""## Hàm dùng chung: văn bản, vector thưa, xếp hạng và chỉ số

`overlap@10 = |A∩B| / min(10, |A|, |B|)` cho hai danh sách không rỗng;
`Jaccard@10 = |A∩B| / |A∪B|`. Nếu một danh sách rỗng, overlap/Jaccard được quy ước 0.
Khi cả hai có đủ 10 phần tử, overlap@10 là phần trăm mục chung trong Top 10.
Các điểm bằng nhau dùng thứ tự catalog làm tie-break, đảm bảo chạy lại nhất quán.
""")
    book.module("common.py")
    sources = {name: (SOURCE / name).read_text(encoding="utf-8") for name in [
        "common.py", "anime_recommender.py", "netflix_recommender.py", "myntra_recommender.py",
        "netflix_app.py", "myntra_app.py"]}
    book.md("""## Mã nguồn hai ứng dụng Streamlit được đóng gói trong notebook

Dictionary ở cell này chứa đầy đủ nội dung các script. `export_apps()` sẽ xuất mã ra
thư mục con khi đến bài triển khai web. Bạn có thể chạy riêng notebook mà không mang
theo các file Python khác; chỉ cần các CSV và thư viện đã nêu.
""")
    book.code("_APP_FILES = " + repr(sources) + "\n\n" + textwrap.dedent('''
def export_apps():
    APP_DIR.mkdir(exist_ok=True)
    for name, source in _APP_FILES.items():
        (APP_DIR / name).write_text(source, encoding='utf-8')
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    return APP_DIR
'''))
    book.cells[-1].metadata["jupyter"] = {"source_hidden": True}
    add_anime(book)
    add_netflix(book)
    add_myntra(book)
    book.md("""# KIỂM TRA TỔNG HỢP VÀ KẾT LUẬN

Cell sau kiểm tra các tính chất có thể gây khuyến nghị sai: đưa lại phim/sản phẩm yêu thích,
bỏ qua ngân sách, hoặc tạo điểm cho từ hoàn toàn chưa học. Các assert trong từng bài còn
kiểm tra điểm Anime, loại trùng tương tác, số tập và mức tiết kiệm.
""")
    book.code(r'''
assert n.recommend_by_query('zzzxxyyqqq').empty
assert m.recommend_by_query('zzzxxyyqqq').empty
assert not set(netflix_favorites) & set(n.recommend_from_favorites(netflix_favorites).show_id)
assert not set(myntra_favorites) & set(m.recommend_from_favorites(myntra_favorites).ProductID)
hard_products = m.recommend_by_preferences(myntra_preferences)
assert hard_products['Price (INR)'].between(*myntra_preferences['budget']).all()
assert hard_products.gender_clean.isin(compatible_genders(myntra_preferences['gender'])).all()
hard_movies = n.recommend_with_filters(netflix_preferences)
assert hard_movies.type.eq('Movie').all() and hard_movies.rating.eq('TV-PG').all()
assert len(_EXERCISE_INDEX) == 40
display(pd.DataFrame(_EXERCISE_INDEX, columns=['dataset', 'exercise', 'title']))
metrics['exercise_count'] = len(_EXERCISE_INDEX)
metrics['final_assertions'] = 'passed'
(RESULTS / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
manifest = {'created_at': metrics['executed_at'], 'dataset_hashes': {},
            'app_source_hashes': {name: hashlib.sha256(code.encode()).hexdigest() for name, code in _APP_FILES.items()}}
for file in sorted(DATA.glob('*.csv')):
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    manifest['dataset_hashes'][file.name] = {'sha256': digest.hexdigest(), 'bytes': file.stat().st_size}
(RESULTS / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print('Hoàn tất đủ 40 bài. Các kiểm tra cuối notebook đều đạt.')
print('Đã lưu bảng, hình, metrics.json và manifest.json vào results/.')
''')
    book.md("""## Kết luận và giới hạn

- **Anime:** genre hỗ trợ so nội dung đơn giản; metadata thêm type/độ dài/độ phổ biến.
  Hồ sơ người dùng cho phép cá nhân hóa, weighted/centered xử lý mức độ yêu thích khác nhau;
  K-Means biểu diễn nhiều sở thích; cold-start cập nhật bằng phản hồi mô phỏng rõ nguồn.
- **Netflix:** description và metadata nắm hai khía cạnh khác nhau. Tên người/thể loại giữ theo
  nhãn đầy đủ, title trùng dùng ID. Minutes/seasons được tách riêng; hard/soft có giải thích.
- **Myntra:** Description kết hợp thông tin brand/màu/gender/giá giúp hỗ trợ nhu cầu cụ thể.
  Thiếu màu không làm mất mô tả; giá ngoại lệ được gắn cờ; sản phẩm thay thế rẻ hơn tuân theo
  mức tiết kiệm ≥10% và đúng nhóm. Không có dữ liệu ảnh nên app dùng thông tin văn bản.
- Bảng thời gian, overlap và diversity được tính thật trong các cell; chúng là kết quả trên
  bản dữ liệu hiện có và máy hiện tại, không phải cam kết hiệu năng hay độ chính xác tương lai.
- Cải tiến sau bài tập: đánh giá relevance trên tập tương tác tách độc lập; kiểm tra nhãn màu/
  loại suy diễn; xử lý đa ngôn ngữ; điều chỉnh trọng số trên validation thay vì chọn bằng cảm tính.

## Tài liệu phương pháp

- Đề gốc: `Bai_Tap_Lab_4_Pandas_Recommender_System_10_11_2026.pdf` (17 trang), đi kèm bài.
- [scikit-learn — Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [scikit-learn — Cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html)
- [scikit-learn — MultiLabelBinarizer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MultiLabelBinarizer.html)
- [Streamlit — cache_resource](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource)
- [Streamlit — AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)
- [nbclient — Executing notebooks](https://nbclient.readthedocs.io/en/latest/client.html)
""")
    # The index is a literal in the same self-contained notebook.
    book.cells.insert(2, nbformat.v4.new_code_cell("_EXERCISE_INDEX = " + repr(book.exercises)))
    notebook = nbformat.v4.new_notebook(cells=book.cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python", "version": "3.14"},
        "authors": [{"name": "Trần An Kỳ"}],
        "title": "TH08 - 40 exercises - Trần An Kỳ - 2474802010460",
    })
    nbformat.validate(notebook)
    return notebook


def main():
    notebook = author()
    nbformat.write(notebook, OUTPUT)
    print(f"Authored {OUTPUT.name}: {len(notebook.cells)} cells, 40 exercises", flush=True)
    if "--author-only" in sys.argv:
        return
    kernel_root = ROOT / ".jupyter" / "kernels" / "th08"
    kernel_root.mkdir(parents=True, exist_ok=True)
    (kernel_root / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "TH08 project Python", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter") + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    start = perf_counter()
    def progress(cell, cell_index, **kwargs):
        first = cell.source.splitlines()[0] if cell.source else ""
        print(f"Executing cell {cell_index+1}/{len(notebook.cells)}: {first[:100]}", flush=True)
    client = NotebookClient(notebook, timeout=600, kernel_name="th08", allow_errors=False,
                            resources={"metadata": {"path": str(ROOT)}}, on_cell_start=progress)
    status = "failed"
    try:
        client.execute()
        status = "success"
    finally:
        notebook.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbformat.write(notebook, OUTPUT)
        elapsed = perf_counter()-start
        log = ROOT / "notes" / "experiments.md"
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"\n## {datetime.now(TZ).isoformat()} - Notebook execution\n\n"
                         f"- Command: `{sys.executable} build_notebook.py`\n"
                         f"- Status: {status}; wall time: {elapsed:.2f} seconds.\n"
                         f"- Output: `{OUTPUT.name}`; exact metrics and hashes: `results/metrics.json`, `results/manifest.json`.\n"
                         "- Any error is retained in the notebook/build log; a failed run is not a completed submission.\n")
    from nbconvert import HTMLExporter
    exporter = HTMLExporter()
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    html, _ = exporter.from_notebook_node(notebook)
    (ROOT / "results" / "TH08_TranAnKy_2474802010460.html").write_text(html, encoding="utf-8")
    executed = [c for c in notebook.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in executed)
    assert not [o for c in executed for o in c.outputs if o.output_type == "error"]
    print(f"SUCCESS: {len(executed)} executed code cells, no errors, {elapsed:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
