"""
Graph Features + train lại để so sánh (Bitcoin AML - Elliptic)
Chạy: python 04_graph_features.py
Mục tiêu:
  - Dựng đồ thị dòng tiền từ file edgelist
  - Tính đặc trưng cấu trúc cho mỗi giao dịch (degree, PageRank)
  - Gộp vào 165 đặc trưng cũ -> train lại XGBoost
  - So sánh: CÓ graph features vs KHÔNG có
"""

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, average_precision_score, roc_auc_score,
)
from xgboost import XGBClassifier

DATA_DIR = "."

# -------------------------------------------------------------------
# 1. ĐỌC DỮ LIỆU
# -------------------------------------------------------------------
print("1. Đọc dữ liệu...")
features = pd.read_csv(f"{DATA_DIR}/elliptic_txs_features.csv", header=None)
classes = pd.read_csv(f"{DATA_DIR}/elliptic_txs_classes.csv")
edges = pd.read_csv(f"{DATA_DIR}/elliptic_txs_edgelist.csv")
features.columns = ["txId", "time_step"] + [f"feat_{i}" for i in range(165)]

# -------------------------------------------------------------------
# 2. DỰNG ĐỒ THỊ DÒNG TIỀN
# -------------------------------------------------------------------
# Đồ thị CÓ HƯỚNG: cạnh txId1 -> txId2 nghĩa là dòng tiền đi từ
# giao dịch này sang giao dịch kia.
print("2. Dựng đồ thị dòng tiền (có hướng)...")
G = nx.from_pandas_edgelist(
    edges, source="txId1", target="txId2", create_using=nx.DiGraph()
)
print(f"   Số điểm (giao dịch): {G.number_of_nodes():,}")
print(f"   Số cạnh (dòng tiền): {G.number_of_edges():,}")

# -------------------------------------------------------------------
# 3. TÍNH ĐẶC TRƯNG CẤU TRÚC (không dùng nhãn -> không leakage)
# -------------------------------------------------------------------
print("3. Tính graph features (in/out degree, PageRank)...")

in_deg = dict(G.in_degree())    # nhận tiền từ bao nhiêu nguồn
out_deg = dict(G.out_degree())  # gửi tiền đi bao nhiêu đích
print("   -> đang tính PageRank (có thể mất ~30 giây)...")
pagerank = nx.pagerank(G, alpha=0.85)  # độ "trung tâm" trong mạng

# Gắn các đặc trưng này vào bảng features (giao dịch nào không có
# trong đồ thị thì để 0).
features["g_in_degree"] = features["txId"].map(in_deg).fillna(0)
features["g_out_degree"] = features["txId"].map(out_deg).fillna(0)
features["g_total_degree"] = features["g_in_degree"] + features["g_out_degree"]
features["g_pagerank"] = features["txId"].map(pagerank).fillna(0)
print("   Đã thêm 4 graph features.")

# -------------------------------------------------------------------
# 4. GỘP NHÃN + LỌC UNKNOWN
# -------------------------------------------------------------------
df = features.merge(classes, on="txId", how="left")
df = df[df["class"] != "unknown"].copy()
df["label"] = (df["class"] == "1").astype(int)

# -------------------------------------------------------------------
# 5. HÀM TRAIN + ĐÁNH GIÁ (tái sử dụng cho 2 trường hợp)
# -------------------------------------------------------------------
def train_va_danh_gia(df, feature_cols, ten):
    train_df = df[df["time_step"] <= 34]
    test_df = df[df["time_step"] > 34]

    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    spw = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw, device="cuda", tree_method="hist",
        eval_metric="aucpr",
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print(f"\n=== {ten} ===")
    print(f"  Precision: {precision_score(y_test, pred):.3f}")
    print(f"  Recall   : {recall_score(y_test, pred):.3f}")
    print(f"  F1       : {f1_score(y_test, pred):.3f}")
    print(f"  PR-AUC   : {average_precision_score(y_test, proba):.3f}")
    print(f"  ROC-AUC  : {roc_auc_score(y_test, proba):.3f}")
    return model, f1_score(y_test, pred)

# -------------------------------------------------------------------
# 6. SO SÁNH: KHÔNG graph vs CÓ graph
# -------------------------------------------------------------------
print("\n6. Train và so sánh...")
cols_goc = [f"feat_{i}" for i in range(165)]
cols_graph = cols_goc + ["g_in_degree", "g_out_degree", "g_total_degree", "g_pagerank"]

_, f1_khong = train_va_danh_gia(df, cols_goc, "KHÔNG graph features (165 cột)")
model_co, f1_co = train_va_danh_gia(df, cols_graph, "CÓ graph features (169 cột)")

print("\n" + "=" * 45)
print(f"  F1 không graph : {f1_khong:.3f}")
print(f"  F1 có graph    : {f1_co:.3f}")
print(f"  Chênh lệch     : {f1_co - f1_khong:+.3f}")
print("=" * 45)

model_co.save_model("xgb_model_graph.json")
print("\n>>> Đã lưu model có graph: xgb_model_graph.json")
