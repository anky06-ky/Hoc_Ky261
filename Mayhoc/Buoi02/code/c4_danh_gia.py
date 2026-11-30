# -*- coding: utf-8 -*-

"""Bước 4: chia dữ liệu rồi chấm điểm mô hình bằng bốn thước đo."""

print("C4: Dang nap thu vien va danh gia mo hinh, vui long doi...", flush=True)

import pandas as pd

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

from sklearn.model_selection import train_test_split


# Đọc dữ liệu
df = pd.read_csv("data/sinh_vien.csv")

X = df[["gio_on"]]
y = df["qua_mon"]


# stratify=y giữ đúng tỷ lệ qua và rớt ở cả hai phần sau khi chia
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=17,
    stratify=y
)


print("So sinh vien de hoc :", len(X_train))
print("So sinh vien de kiem tra:", len(X_test))
print()


# Tạo và huấn luyện mô hình
mo_hinh = LogisticRegression()

mo_hinh.fit(X_train, y_train)


# Dự đoán trên tập kiểm tra
y_pred = mo_hinh.predict(X_test)


# Thứ tự bốn ô do scikit-learn quy định là TN, FP, FN, TP
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()


print("Ma tran nham lan")

print(f" TN = {tn:2d} doan rot, that su rot")
print(f" FP = {fp:2d} doan qua, that ra rot")
print(f" FN = {fn:2d} doan rot, that ra qua")
print(f" TP = {tp:2d} doan qua, that su qua")

print()


# Tính bốn thước đo
print(f"Accuracy = {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision = {precision_score(y_test, y_pred):.4f}")
print(f"Recall = {recall_score(y_test, y_pred):.4f}")
print(f"F1 = {f1_score(y_test, y_pred):.4f}")

print()


# Tự tính lại bằng tay để đối chiếu với thư viện
print("Tu tinh lai bang cong thuc:")

n = len(y_test)

print(
    f" Accuracy = ({tp} + {tn}) / {n} "
    f"= {(tp + tn) / n:.4f}"
)

print(
    f" Precision = {tp} / ({tp} + {fp}) "
    f"= {tp / (tp + fp):.4f}"
)

print(
    f" Recall = {tp} / ({tp} + {fn}) "
    f"= {tp / (tp + fn):.4f}"
)
