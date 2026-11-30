# -*- coding: utf-8 -*-

"""Bước 3: để scikit-learn tìm w và b từ dữ liệu thật."""

print("C3: Dang nap thu vien va khop mo hinh, vui long doi...", flush=True)

import pandas as pd
from sklearn.linear_model import LogisticRegression


# Đọc dữ liệu
df = pd.read_csv("data/sinh_vien.csv")

# X phải là bảng hai chiều nên viết hai cặp ngoặc vuông.
# y là dãy một chiều nên chỉ một cặp.
X = df[["gio_on"]]
y = df["qua_mon"]


# Tạo và huấn luyện mô hình
mo_hinh = LogisticRegression()
mo_hinh.fit(X, y)


# Lấy hệ số w và b
w = float(mo_hinh.coef_[0][0])
b = float(mo_hinh.intercept_[0])

print(f"He so goc w = {w:.6f}")
print(f"He so chan b = {b:.6f}")
print()


# Số giờ ôn mà mô hình phân vân đúng 50-50
print(f"So gio on ung voi xac suat 0.5: {-b / w:.2f} gio")
print()


# Dự đoán cho 5 sinh viên mới
can_moi = pd.DataFrame({
    "gio_on": [5.0, 10.0, 13.0, 20.0, 28.0]
})

xac_suat = mo_hinh.predict_proba(can_moi)[:, 1]
nhan = mo_hinh.predict(can_moi)


print("Du doan cho nam ban moi:")
print(" So gio on   Xac suat qua   Nhan mo hinh dua ra")

for gio, p, n in zip(can_moi["gio_on"], xac_suat, nhan):
    print(f" {gio:5.1f}       {p:.4f}              {n}")
