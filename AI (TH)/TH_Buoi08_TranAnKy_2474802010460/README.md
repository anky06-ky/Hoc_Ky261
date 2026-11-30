# Bài thực hành buổi 08 — Trần An Kỳ — 2474802010460

Mở **`TH08_TranAnKy_2474802010460.ipynb`**: đây là file chính chứa đủ **40 bài**
(12 Anime, 14 Netflix, 14 Myntra), toàn bộ hàm, kết quả chạy, 8 biểu đồ và nhận xét.
Code đã được viết lại theo từng bài, không dùng class và có comment tiếng Việt.

## Chạy lại notebook

Đặt notebook cạnh `Data/`, chọn Python trong `.venv`, rồi **Restart Kernel → Run All**.
Notebook tự chứa code, không cần các script trong `_support/`. Các file CSV/PDF gốc được giữ nguyên.
Nếu chuyển máy, chỉ cần notebook, bốn CSV và các thư viện trong `requirements.txt`.

Môi trường tại máy này đã được chuẩn bị. Khi cần tạo môi trường ở máy khác:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Hai ứng dụng web theo đề

Code hai app được nhúng trong notebook. Chạy notebook sẽ xuất `streamlit_apps/`, gồm script
và file `.joblib` lưu sẵn bảng/vector để app không phải học lại. Sau đó chạy:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_apps/netflix_app.py
.\.venv\Scripts\python.exe -m streamlit run streamlit_apps/myntra_app.py
```

Chạy từng lệnh ở terminal riêng nếu muốn mở hai app cùng lúc. UI có tìm kiếm, các cách khuyến nghị,
bộ lọc, điểm số, lời giải thích, tải CSV và đo thời gian. Myntra dùng giá INR và giao diện văn bản
vì dữ liệu không có ảnh/URL ảnh.

## Kết quả và kiểm chứng

- `results/`: các bảng CSV, PNG, bản HTML để đọc nhanh và báo cáo mới `kiem_tra_ban_don_gian.json`.
- `notes/experiments.md`: nhật ký chạy thật, môi trường và giới hạn kết luận.
- `_support/`: script bảo trì/tạo lại file; không cần đọc để sử dụng notebook.

So mô hình bằng overlap/Jaccard, thời gian và đa dạng; không gọi các số đó là accuracy vì đề
không cung cấp nhãn relevance hay test set. Phản hồi ở bài Anime 12 được ghi rõ là mô phỏng.
Các ngưỡng phân nhóm và trọng số đều được giải thích trong từng bài.

Lệnh kiểm tra và tạo lại (dành cho bảo trì):

```powershell
.\.venv\Scripts\python.exe _support/build_simple_notebook.py
```

Lệnh trên tạo lại notebook và chạy toàn bộ cell, gồm kiểm tra các điều kiện quan trọng và
tất cả chế độ của hai app. Các script bảo trì cũ được giữ để tham khảo; không dùng
`build_notebook.py` hoặc `run_checks.py` của bản cũ để ghi đè bản hiện tại.
