# -*- coding: utf-8 -*-

"""Bước 5: tự áp ngưỡng và xem precision với recall đổi ra sao."""

print("C5: Dang nap thu vien va so sanh nguong, vui long doi...", flush=True)

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split


# Đọc dữ liệu
df = pd.read_csv("data/sinh_vien.csv")

X = df[["gio_on"]]
y = df["qua_mon"]


# Chia dữ liệu
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=17,
    stratify=y
)


# Huấn luyện mô hình
mo_hinh = LogisticRegression().fit(X_train, y_train)


# predict_proba trả về hai cột:
# cột 0 = xác suất lớp 0
# cột 1 = xác suất lớp 1
p = mo_hinh.predict_proba(X_test)[:, 1]


print("Nguong  So ban bi doan la qua  Precision  Recall")

for nguong in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:

    # Nếu xác suất >= ngưỡng thì dự đoán là 1
    y_pred = (p >= nguong).astype(int)

    pre = precision_score(
        y_test,
        y_pred,
        zero_division=1
    )

    rec = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    print(
        f" {nguong:.1f}"
        f" {y_pred.sum():3d}"
        f" {pre:.4f}"
        f" {rec:.4f}"
    )


print()

print("Doc bang tren tu duoi len:")
print(" Nguong cang cao thi mo hinh cang kho tinh,")
print(" precision tang nhung recall giam. Nguong thap thi nguoc lai.")
