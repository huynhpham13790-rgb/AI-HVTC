"""
EDA đầu tiên cho dataset Elliptic (Bitcoin AML)
Chạy: python 01_eda.py
Mục tiêu: hiểu dữ liệu trông như thế nào trước khi train model.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "."

# -------------------------------------------------------------------
# 1. ĐỌC DỮ LIỆU
# -------------------------------------------------------------------
print("=" * 60)
print("1. ĐỌC DỮ LIỆU")
print("=" * 60)

# File features không có header sẵn -> cột 0 là txId, cột 1 là time step,
# 165 cột còn lại là đặc trưng (94 local + 72 aggregated).
features = pd.read_csv(f"{DATA_DIR}/elliptic_txs_features.csv", header=None)
classes = pd.read_csv(f"{DATA_DIR}/elliptic_txs_classes.csv")
edges = pd.read_csv(f"{DATA_DIR}/elliptic_txs_edgelist.csv")

# Đặt tên cột cho dễ đọc
features.columns = ["txId", "time_step"] + [f"feat_{i}" for i in range(165)]

print(f"Số giao dịch (features): {features.shape[0]:,}")
print(f"Số cột đặc trưng:        {features.shape[1]:,}")
print(f"Số cạnh đồ thị (edges):  {edges.shape[0]:,}")
print(f"Số nhãn (classes):       {classes.shape[0]:,}")

# -------------------------------------------------------------------
# 2. PHÂN BỐ NHÃN
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("2. PHÂN BỐ NHÃN")
print("=" * 60)

# Trong file gốc: '1' = illicit (bẩn), '2' = licit (sạch), 'unknown' = chưa rõ
print(classes["class"].value_counts())

label_map = {"1": "illicit (bẩn)", "2": "licit (sạch)", "unknown": "unknown"}
dist = classes["class"].value_counts()
print("\nTỷ lệ phần trăm:")
for k, v in dist.items():
    print(f"  {label_map.get(str(k), k):20s}: {v:7,} ({v/len(classes)*100:5.2f}%)")

print("\n>>> NHẬN XÉT: dữ liệu MẤT CÂN BẰNG nặng — giao dịch bẩn rất ít.")
print(">>> Đây là lý do KHÔNG dùng Accuracy, mà dùng F1/Recall/PR-AUC.")

# -------------------------------------------------------------------
# 3. GỘP NHÃN VÀO FEATURES
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("3. GỘP NHÃN VÀO FEATURES")
print("=" * 60)

df = features.merge(classes, left_on="txId", right_on="txId", how="left")
print(f"Sau khi gộp: {df.shape[0]:,} dòng, {df.shape[1]:,} cột")

# Bao nhiêu giao dịch có nhãn rõ ràng (bỏ unknown)?
labeled = df[df["class"] != "unknown"]
print(f"Giao dịch có nhãn rõ (bỏ unknown): {labeled.shape[0]:,}")

# -------------------------------------------------------------------
# 4. PHÂN BỐ THEO THỜI GIAN
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("4. PHÂN BỐ THEO THỜI GIAN (time_step)")
print("=" * 60)
print(f"time_step chạy từ {df['time_step'].min()} đến {df['time_step'].max()}")
print("(Mỗi time step ~ một khoảng thời gian thu thập giao dịch trên blockchain)")

# -------------------------------------------------------------------
# 5. VẼ BIỂU ĐỒ
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("5. VẼ BIỂU ĐỒ -> lưu ra file PNG")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Biểu đồ 1: phân bố nhãn
dist_plot = classes["class"].map(label_map).value_counts()
axes[0].bar(dist_plot.index, dist_plot.values,
            color=["#e74c3c", "#2ecc71", "#95a5a6"])
axes[0].set_title("Phân bố nhãn giao dịch")
axes[0].set_ylabel("Số lượng")
axes[0].tick_params(axis="x", rotation=15)

# Biểu đồ 2: số giao dịch bẩn theo thời gian
illicit = labeled[labeled["class"] == "1"]
illicit_by_time = illicit.groupby("time_step").size()
axes[1].plot(illicit_by_time.index, illicit_by_time.values,
             marker="o", color="#e74c3c")
axes[1].set_title("Số giao dịch BẨN theo time step")
axes[1].set_xlabel("time_step")
axes[1].set_ylabel("Số giao dịch bẩn")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=120)
print("Đã lưu: eda_overview.png")

print("\n>>> XONG EDA cơ bản. Mở file eda_overview.png để xem.")
print(">>> Bước tiếp theo: tiền xử lý + train baseline model.")
