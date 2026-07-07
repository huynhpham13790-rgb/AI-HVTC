"""
Build dataset từ MulDiGraph.pkl (offline) + Train XGBoost — 1 LẦN CHẠY DUY NHẤT
==================================================================================
Input : MulDiGraph.pkl (đã tải, đặt cùng thư mục hoặc chỉ đường dẫn qua --pkl_file)
Output: model.pkl, feature_columns.json, eth_dataset_built.csv

Chạy:
    pip install networkx pandas scikit-learn xgboost tqdm
    python build_and_train.py --pkl_file "C:\\EataExam\\AI_tai_chinh\\archive\\elliptic_bitcoin_dataset\\MulDiGraph.pkl"
"""

import argparse
import json
import pickle
import random
from pathlib import Path

import pandas as pd
import networkx as nx
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, roc_auc_score
import xgboost as xgb

MIN_TX_THRESHOLD = 3   # ví quá ít giao dịch -> bỏ, không đủ tín hiệu
RANDOM_SEED = 42


# ----------------------------------------------------------------------------
# BƯỚC 1 — Đọc MulDiGraph.pkl, tách phishing nodes + sample normal nodes
# ----------------------------------------------------------------------------
def load_graph(pkl_file: str):
    print("Đang đọc MulDiGraph.pkl (file lớn, có thể mất 1-3 phút)...")
    with open(pkl_file, "rb") as f:
        G = pickle.load(f)
    print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G


def get_phishing_and_normal_nodes(G, n_normal: int):
    phishing_nodes = [n for n, d in G.nodes(data=True) if d.get("isp") in (1, True, "1")]
    print(f"Phishing nodes tìm được: {len(phishing_nodes)}")

    random.seed(RANDOM_SEED)
    candidates = list(G.nodes())
    random.shuffle(candidates)

    phishing_set = set(phishing_nodes)
    normal_nodes = []
    for n in tqdm(candidates, desc="Sàng lọc normal nodes"):
        if n in phishing_set:
            continue
        deg = G.in_degree(n) + G.out_degree(n)
        if deg >= MIN_TX_THRESHOLD:
            normal_nodes.append(n)
        if len(normal_nodes) >= n_normal:
            break

    print(f"Normal nodes lấy được: {len(normal_nodes)}")
    return phishing_nodes, normal_nodes


# ----------------------------------------------------------------------------
# BƯỚC 2 — Lấy giao dịch thô quanh 1 node (từ graph, KHÔNG gọi Etherscan)
# ----------------------------------------------------------------------------
def get_txns_for_node(G, node):
    """Trả về list txn dạng {'from','to','value_eth','timestamp'} - đơn vị ETH sẵn."""
    txns = []
    for u, v, data in G.in_edges(node, data=True):
        amount = data.get("amount", data.get("weight", 0))
        ts = data.get("timestamp", 0)
        txns.append({"from": u, "to": v, "value_eth": float(amount), "timestamp": int(ts)})
    for u, v, data in G.out_edges(node, data=True):
        amount = data.get("amount", data.get("weight", 0))
        ts = data.get("timestamp", 0)
        txns.append({"from": u, "to": v, "value_eth": float(amount), "timestamp": int(ts)})
    return txns


# ----------------------------------------------------------------------------
# BƯỚC 3 — Tính đặc trưng (HÀM NÀY: giữ NGUYÊN LOGIC khi viết eth_lookup.py,
# chỉ khác bước nạp dữ liệu đầu vào — Etherscan trả wei thì chia 1e18 trước khi
# đưa vào đây, còn ở đây value_eth đã là ETH sẵn từ graph)
#
# A1 — ĐẶC TRƯNG ĐỒ THỊ: known_phishing_set là tập hợp địa chỉ phishing ĐÃ BIẾT
# (chính là 1.165 node train). Đây là cách duy nhất thêm "tín hiệu hàng xóm"
# mà VẪN tái tạo được y hệt lúc tra cứu live — vì live chỉ cần so khớp tập hợp,
# không cần quét lại toàn bộ đồ thị (điều Etherscan API không cho phép).
# ----------------------------------------------------------------------------
def extract_features(address: str, txns: list, known_phishing_set: set = None) -> dict:
    address_l = str(address).lower()
    if len(txns) == 0:
        return None
    if known_phishing_set is None:
        known_phishing_set = set()

    sent = [t for t in txns if str(t["from"]).lower() == address_l]
    recv = [t for t in txns if str(t["to"]).lower() == address_l]

    sent_vals = [t["value_eth"] for t in sent]
    recv_vals = [t["value_eth"] for t in recv]
    timestamps = sorted(t["timestamp"] for t in txns if t["timestamp"] > 0)
    time_gaps = [t2 - t1 for t1, t2 in zip(timestamps, timestamps[1:])]

    sent_to_set = set(str(t["to"]).lower() for t in sent)
    recv_from_set = set(str(t["from"]).lower() for t in recv)
    unique_sent_to = len(sent_to_set)
    unique_recv_from = len(recv_from_set)

    # --- A1: đặc trưng đồ thị (graph features) ---
    all_counterparties = sent_to_set | recv_from_set
    # Trừ chính địa chỉ đang xét ra khỏi tập hàng xóm (tránh tự đếm bản thân, dù hiếm khi xảy ra)
    all_counterparties.discard(address_l)
    num_phishing_neighbors = len(all_counterparties & known_phishing_set)
    phishing_neighbor_ratio = num_phishing_neighbors / max(len(all_counterparties), 1)

    feats = {
        "total_txns": len(txns),
        "num_sent": len(sent),
        "num_received": len(recv),
        "sent_recv_ratio": len(sent) / max(len(recv), 1),
        "total_value_sent": sum(sent_vals),
        "total_value_received": sum(recv_vals),
        "avg_value_sent": sum(sent_vals) / max(len(sent_vals), 1),
        "avg_value_received": sum(recv_vals) / max(len(recv_vals), 1),
        "max_value_sent": max(sent_vals) if sent_vals else 0,
        "max_value_received": max(recv_vals) if recv_vals else 0,
        "unique_sent_to": unique_sent_to,
        "unique_recv_from": unique_recv_from,
        "unique_addr_ratio": unique_sent_to / max(len(sent), 1),
        "lifetime_days": (timestamps[-1] - timestamps[0]) / 86400 if len(timestamps) > 1 else 0,
        "avg_time_between_txns": sum(time_gaps) / max(len(time_gaps), 1) if time_gaps else 0,
        "min_time_between_txns": min(time_gaps) if time_gaps else 0,
        "balance_est": sum(recv_vals) - sum(sent_vals),
        # --- 3 đặc trưng đồ thị mới (A1) ---
        "num_phishing_neighbors": num_phishing_neighbors,
        "phishing_neighbor_ratio": phishing_neighbor_ratio,
        "total_neighbors": len(all_counterparties),
    }
    return feats


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl_file", required=True, help="Đường dẫn tới MulDiGraph.pkl")
    parser.add_argument("--n_normal", type=int, default=1200)
    args = parser.parse_args()

    G = load_graph(args.pkl_file)
    phishing_nodes, normal_nodes = get_phishing_and_normal_nodes(G, args.n_normal)

    # A1: lưu danh sách phishing đã biết ra file riêng — dùng lại y hệt lúc
    # tra cứu live (eth_lookup.py / Streamlit) để tính num_phishing_neighbors.
    known_phishing_set = set(str(n).lower() for n in phishing_nodes)
    with open("known_phishing_addresses.json", "w") as f:
        json.dump(sorted(known_phishing_set), f, indent=2)
    print(f"Đã lưu known_phishing_addresses.json ({len(known_phishing_set)} địa chỉ).")

    print("\n== Đang tính đặc trưng cho từng node (bao gồm graph features - A1) ==")
    rows = []
    for node in tqdm(phishing_nodes, desc="phishing"):
        txns = get_txns_for_node(G, node)
        if len(txns) < MIN_TX_THRESHOLD:
            continue
        feats = extract_features(node, txns, known_phishing_set)
        if feats is None:
            continue
        feats["label"] = 1
        feats["address"] = node
        rows.append(feats)

    for node in tqdm(normal_nodes, desc="normal"):
        txns = get_txns_for_node(G, node)
        if len(txns) < MIN_TX_THRESHOLD:
            continue
        feats = extract_features(node, txns, known_phishing_set)
        if feats is None:
            continue
        feats["label"] = 0
        feats["address"] = node
        rows.append(feats)

    df = pd.DataFrame(rows)
    print(f"\nDataset cuối: {len(df)} ví ({df['label'].sum()} phishing / {(df['label']==0).sum()} thường)")
    df.to_csv("eth_dataset_built.csv", index=False)

    feature_cols = [c for c in df.columns if c not in ("label", "address")]
    with open("feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    X, y = df[feature_cols], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    print("\n== Training XGBoost ==")
    model = xgb.XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        eval_metric="aucpr", random_state=RANDOM_SEED, tree_method="hist",
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    print("\n== Kết quả trên test set ==")
    print(classification_report(y_test, pred, target_names=["normal", "phishing"]))
    print(f"F1: {f1_score(y_test, pred):.3f} | ROC-AUC: {roc_auc_score(y_test, proba):.3f}")

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("\nĐã lưu: model.pkl, feature_columns.json, eth_dataset_built.csv, known_phishing_addresses.json")
    print("=> Copy hàm extract_features() MỚI (có 3 dòng graph feature) sang eth_lookup.py.")
    print("   Copy known_phishing_addresses.json vào cùng thư mục, load lên và truyền vào extract_features().")
    print("   Khi gọi Etherscan (trả value dạng wei), nhớ chia 1e18 -> ETH TRƯỚC khi đưa vào extract_features().")


if __name__ == "__main__":
    main()
