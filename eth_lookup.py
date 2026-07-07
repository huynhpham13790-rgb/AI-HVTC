"""
Tra cuu VI THAT tren Etherscan roi cham diem rui ro — DUNG MODEL MOI
Chay: python eth_lookup.py <dia_chi_vi>
Vi du: python eth_lookup.py 0x00009277775ac7d0d59eaad8fee3d10ac6c805e8

Yeu cau: da chay build_and_train.py (co model.pkl, feature_columns.json
         trong cung thu muc, hoac sua duong dan MODEL_DIR ben duoi).
"""

import sys
import json
import time
import pickle
from pathlib import Path

import requests
import numpy as np
import pandas as pd

# >>> DAN API KEY ETHERSCAN CUA BAN VAO DAY <<<
ETHERSCAN_API_KEY = "3KZGCZKTCG1AMBKBEMAJ5JDYHCY7Q9ABSI"

# Thu muc chua model.pkl + feature_columns.json (mac dinh: cung thu muc voi script nay)
MODEL_DIR = Path(__file__).parent

BASE = "https://api.etherscan.io/v2/api"
CHAIN_ID = 1
WEI = 1e18  # 1 ETH = 10^18 wei
MIN_TX_THRESHOLD = 3


# -------------------------------------------------------------------
def goi_etherscan(action, address):
    """Goi 1 endpoint cua Etherscan, tra ve list ket qua."""
    params = {
        "chainid": CHAIN_ID,
        "module": "account",
        "action": action,
        "address": address,
        "startblock": 0,
        "endblock": 99999999,
        "sort": "asc",
        "apikey": ETHERSCAN_API_KEY,
    }
    r = requests.get(BASE, params=params, timeout=30)
    data = r.json()
    if data.get("status") == "1":
        return data["result"]
    return []


# -------------------------------------------------------------------
# HAM NAY PHAI GIONG HET extract_features() trong build_and_train.py
# (chi khac buoc nap du lieu dau vao: o day tu Etherscan, ben train tu graph)
# A1: them 3 dac trung do thi, dua tren known_phishing_addresses.json
# -------------------------------------------------------------------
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

    all_counterparties = sent_to_set | recv_from_set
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
        "num_phishing_neighbors": num_phishing_neighbors,
        "phishing_neighbor_ratio": phishing_neighbor_ratio,
        "total_neighbors": len(all_counterparties),
    }
    return feats


def lay_txns_tu_etherscan(address: str):
    """Goi Etherscan, tra ve txns dang [{'from','to','value_eth','timestamp'}]
       DUNG DINH DANG voi get_txns_for_node() ben build_and_train.py."""
    raw = goi_etherscan("txlist", address)
    time.sleep(0.25)
    print(f"   Lay duoc {len(raw)} giao dich.")
    if len(raw) == 0:
        return []

    txns = []
    for t in raw:
        txns.append({
            "from": t["from"],
            "to": t["to"],
            "value_eth": float(t["value"]) / WEI,   # wei -> ETH, DUNG NHU luc train
            "timestamp": int(t["timeStamp"]),
        })
    return txns


# -------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Cach dung: python eth_lookup.py <dia_chi_vi>")
        return
    address = sys.argv[1].lower()

    if not ETHERSCAN_API_KEY or ETHERSCAN_API_KEY == "YOUR_API_KEY_HERE":
        print("!! Chua dan API KEY. Sua bien ETHERSCAN_API_KEY trong file.")
        return

    feature_cols = json.load(open(MODEL_DIR / "feature_columns.json", encoding="utf-8"))
    with open(MODEL_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    known_phishing_set = set(
        json.load(open(MODEL_DIR / "known_phishing_addresses.json", encoding="utf-8"))
    )
    print(f"   Da nap {len(known_phishing_set)} dia chi phishing da biet (dung cho graph feature).")

    print(f"1. Tra cuu vi: {address}")
    txns = lay_txns_tu_etherscan(address)

    if len(txns) < MIN_TX_THRESHOLD:
        print(f"   Vi nay co qua it giao dich (<{MIN_TX_THRESHOLD}) -> khong du du lieu de danh gia.")
        return

    feat = extract_features(address, txns, known_phishing_set)

    # Dua ve dung thu tu cot nhu luc train — KHONG scaler, KHONG log-transform
    # (model.pkl la XGBoost train truc tiep tren gia tri tho)
    x = pd.DataFrame([[feat[c] for c in feature_cols]], columns=feature_cols)

    proba = float(model.predict_proba(x)[0, 1])

    print("\n2. KET QUA")
    print("=" * 45)
    print(f"   Diem rui ro (xac suat phishing): {proba*100:.1f}%")
    if proba >= 0.5:
        print("   >>> DANG NGO (nen dua vao danh sach dieu tra)")
    else:
        print("   >>> Binh thuong")
    print("=" * 45)

    print("\n3. Mot vai dac trung noi bat cua vi nay:")
    print(f"   - Tong so giao dich: {feat['total_txns']}")
    print(f"   - Nhan tien tu {feat['unique_recv_from']} dia chi khac nhau")
    print(f"   - Tong ETH nhan: {feat['total_value_received']:.3f}")
    print(f"   - Tong ETH gui : {feat['total_value_sent']:.3f}")
    print(f"   - So giao dich : gui {feat['num_sent']}, nhan {feat['num_received']}")
    print(f"   - Vong doi hoat dong: {feat['lifetime_days']:.1f} ngay")
    print(f"   - So hang xom la vi phishing da biet: {feat['num_phishing_neighbors']} / {feat['total_neighbors']} tong hang xom")


if __name__ == "__main__":
    main()
