"""
Train baseline model + đánh giá (Bitcoin AML - Elliptic)
Chạy: python 03_train.py
Mục tiêu:
  - Train Logistic Regression (baseline) và XGBoost (chạy GPU)
  - Xử lý mất cân bằng lớp
  - Đánh giá bằng Confusion Matrix + Precision/Recall/F1/PR-AUC
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score,
)
from xgboost import XGBClassifier

# -------------------------------------------------------------------
# 1. ĐỌC DỮ LIỆU ĐÃ XỬ LÝ
# -------------------------------------------------------------------
print("1. Đọc dữ liệu đã xử lý...")
data = np.load("data_processed.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test = data["X_test"], data["y_test"]
print(f"   Train: {X_train.shape} | Test: {X_test.shape}")

# Tỷ lệ mất cân bằng: số mẫu sạch / số mẫu bẩn trong tập train
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos
print(f"   Tỷ lệ sạch/bẩn trong train = {scale_pos_weight:.1f}")
print(f"   -> sẽ báo cho XGBoost coi trọng lớp bẩn gấp {scale_pos_weight:.1f} lần")


# -------------------------------------------------------------------
# Hàm tiện ích: in kết quả đánh giá gọn gàng
# -------------------------------------------------------------------
def danh_gia(ten_model, y_that, y_du_doan, y_xac_suat):
    print("\n" + "=" * 55)
    print(f"  KẾT QUẢ: {ten_model}")
    print("=" * 55)

    cm = confusion_matrix(y_that, y_du_doan)
    tn, fp, fn, tp = cm.ravel()
    print("Confusion Matrix:")
    print(f"                 Dự đoán SẠCH   Dự đoán BẨN")
    print(f"  Thực tế SẠCH       {tn:6d}        {fp:6d}   <- FP (báo nhầm)")
    print(f"  Thực tế BẨN        {fn:6d}        {tp:6d}   <- TP (bắt đúng)")
    print(f"                      ^FN (bỏ sót)")

    print(f"\n  Precision (báo bẩn thì đúng bao nhiêu): {precision_score(y_that, y_du_doan):.3f}")
    print(f"  Recall    (bắt được bao nhiêu % ca bẩn): {recall_score(y_that, y_du_doan):.3f}")
    print(f"  F1-score  (cân bằng 2 cái trên)        : {f1_score(y_that, y_du_doan):.3f}")
    print(f"  PR-AUC    (chỉ số tổng hợp tốt cho data lệch): {average_precision_score(y_that, y_xac_suat):.3f}")
    print(f"  ROC-AUC                                : {roc_auc_score(y_that, y_xac_suat):.3f}")
    return cm


# -------------------------------------------------------------------
# 2. MODEL 1 — LOGISTIC REGRESSION (baseline)
# -------------------------------------------------------------------
print("\n2. Train Logistic Regression (baseline)...")
# class_weight='balanced' -> tự động xử lý mất cân bằng
lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_proba = lr.predict_proba(X_test)[:, 1]
cm_lr = danh_gia("Logistic Regression", y_test, lr_pred, lr_proba)

# -------------------------------------------------------------------
# 3. MODEL 2 — XGBOOST (chạy GPU)
# -------------------------------------------------------------------
print("\n3. Train XGBoost trên GPU...")
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,  # xử lý mất cân bằng
    device="cuda",                       # <<< DÙNG GPU (RTX 5060)
    tree_method="hist",
    eval_metric="aucpr",
)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_proba = xgb.predict_proba(X_test)[:, 1]
cm_xgb = danh_gia("XGBoost (GPU)", y_test, xgb_pred, xgb_proba)

# -------------------------------------------------------------------
# 4. VẼ CONFUSION MATRIX RA ẢNH
# -------------------------------------------------------------------
print("\n4. Vẽ Confusion Matrix ra ảnh...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, cm, ten in zip(axes, [cm_lr, cm_xgb],
                       ["Logistic Regression", "XGBoost (GPU)"]):
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(ten)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Sạch", "Bẩn"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Sạch", "Bẩn"])
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="black", fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
print("   Đã lưu: confusion_matrix.png")

# Lưu model XGBoost để sau dùng cho demo
xgb.save_model("xgb_model.json")
print("   Đã lưu model: xgb_model.json")

print("\n>>> XONG! So sánh 2 model ở phần kết quả phía trên.")
print(">>> Chú ý cột Recall: model bắt được bao nhiêu % giao dịch bẩn.")
