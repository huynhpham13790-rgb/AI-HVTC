"""
Tiền xử lý dữ liệu Elliptic (Bitcoin AML)
Chạy: python 02_preprocess.py
Mục tiêu:
  - Lọc bỏ giao dịch 'unknown' (không có nhãn -> không train được)
  - Đổi nhãn về dạng số: 1 = illicit (bẩn), 0 = licit (sạch)
  - Chia train/test THEO THỜI GIAN (không chia ngẫu nhiên)
  - Chuẩn hóa đặc trưng bằng Z-score
  - Lưu dữ liệu đã xử lý ra file để bước train dùng lại
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

DATA_DIR = "."

# -------------------------------------------------------------------
# 1. ĐỌC & GỘP DỮ LIỆU
# -------------------------------------------------------------------
print("1. Đọc và gộp dữ liệu...")
features = pd.read_csv(f"{DATA_DIR}/elliptic_txs_features.csv", header=None)
classes = pd.read_csv(f"{DATA_DIR}/elliptic_txs_classes.csv")
features.columns = ["txId", "time_step"] + [f"feat_{i}" for i in range(165)]

df = features.merge(classes, on="txId", how="left")

# -------------------------------------------------------------------
# 2. LỌC BỎ UNKNOWN + ĐỔI NHÃN VỀ SỐ
# -------------------------------------------------------------------
print("2. Lọc unknown và đổi nhãn...")
df = df[df["class"] != "unknown"].copy()

# Quy ước: 1 = illicit (bẩn, đây là cái ta MUỐN bắt -> gọi là lớp dương/positive)
#          0 = licit (sạch)
df["label"] = (df["class"] == "1").astype(int)
df = df.drop(columns=["class"])

print(f"   Còn lại {len(df):,} giao dịch có nhãn")
print(f"   Bẩn (1): {df['label'].sum():,} | Sạch (0): {(df['label']==0).sum():,}")

# -------------------------------------------------------------------
# 3. CHIA TRAIN/TEST THEO THỜI GIAN
# -------------------------------------------------------------------
# Lý do: dữ liệu có yếu tố thời gian (time_step 1->49).
# Ta học từ "quá khứ" (các time step đầu) và kiểm tra trên "tương lai"
# (các time step sau) -> mô phỏng đúng cách hệ thống chạy thật.
print("3. Chia train/test theo thời gian (mốc time_step = 34)...")
SPLIT_TIME = 34  # time_step <= 34 -> train, > 34 -> test (theo chuẩn của paper Elliptic)

train_df = df[df["time_step"] <= SPLIT_TIME].copy()
test_df = df[df["time_step"] > SPLIT_TIME].copy()

print(f"   Train: {len(train_df):,} giao dịch (time_step 1-{SPLIT_TIME})")
print(f"   Test : {len(test_df):,} giao dịch (time_step {SPLIT_TIME+1}-49)")

# Tách đặc trưng (X) và nhãn (y). Bỏ cột txId và time_step khỏi đặc trưng.
feature_cols = [c for c in df.columns if c.startswith("feat_")]

X_train = train_df[feature_cols].values
y_train = train_df["label"].values
X_test = test_df[feature_cols].values
y_test = test_df["label"].values

# -------------------------------------------------------------------
# 4. CHUẨN HÓA Z-SCORE
# -------------------------------------------------------------------
# z = (x - mu) / sigma  -> đưa mỗi cột về trung bình 0, độ lệch chuẩn 1.
# QUAN TRỌNG: chỉ "học" mu và sigma từ TẬP TRAIN (fit), rồi áp dụng
# (transform) lên cả train và test. Nếu fit cả test sẽ bị "rò rỉ dữ liệu"
# (data leakage) -> kết quả ảo, không trung thực.
print("4. Chuẩn hóa Z-score (fit trên train, áp dụng cho cả hai)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # học mu, sigma TỪ train
X_test_scaled = scaler.transform(X_test)         # chỉ áp dụng lên test

# -------------------------------------------------------------------
# 5. LƯU DỮ LIỆU ĐÃ XỬ LÝ
# -------------------------------------------------------------------
print("5. Lưu dữ liệu đã xử lý ra file .npz và scaler...")
np.savez_compressed(
    "data_processed.npz",
    X_train=X_train_scaled, y_train=y_train,
    X_test=X_test_scaled, y_test=y_test,
)
joblib.dump(scaler, "scaler.pkl")  # lưu scaler để sau dùng lại cho dữ liệu mới

print("\n>>> XONG tiền xử lý.")
print(">>> Đã tạo: data_processed.npz (dữ liệu sẵn sàng train) + scaler.pkl")
print(">>> Bước tiếp theo: train baseline model + đánh giá bằng Confusion Matrix.")
