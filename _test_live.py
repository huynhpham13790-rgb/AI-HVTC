# -*- coding: utf-8 -*-
"""Test nhanh model live trên các địa chỉ đã biết nhãn."""
import os, json, time, sys
import numpy as np, pandas as pd, joblib, requests
from xgboost import XGBClassifier

D = "../../ethereum_fraud/archive/"
BASE = "https://api.etherscan.io/v2/api"
KEY = os.environ.get("ETHERSCAN_API_KEY", "3KZGCZKTCG1AMBKBEMAJ5JDYHCY7Q9ABSI")
WEI = 1e18

feat_order = json.load(open(D + "eth_live_features.json", encoding="utf-8"))
scaler = joblib.load(D + "eth_live_scaler.pkl")
model = XGBClassifier(); model.load_model(D + "eth_live_model.json"); model.set_params(device="cpu")


def txlist(addr):
    p = {"chainid": 1, "module": "account", "action": "txlist", "address": addr,
         "startblock": 0, "endblock": 99999999, "sort": "asc", "apikey": KEY}
    r = requests.get(BASE, params=p, timeout=30); d = r.json()
    return d.get("result", []) if d.get("status") == "1" else []


def feats(normal, addr):
    a = addr.lower(); df = pd.DataFrame(normal)
    df["value_eth"] = df["value"].astype(float) / WEI
    df["timeStamp"] = df["timeStamp"].astype(int)
    df["from"] = df["from"].str.lower(); df["to"] = df["to"].fillna("").str.lower()
    sent = df[df["from"] == a]; recv = df[df["to"] == a]
    def amb(s):
        if len(s) < 2: return 0.0
        ts = np.sort(s["timeStamp"].values); return float(np.mean(np.diff(ts)) / 60.0)
    return {
        "Sent tnx": len(sent), "Received Tnx": len(recv),
        "Number of Created Contracts": df[(df["from"] == a) & (df["to"] == "")].shape[0],
        "Unique Received From Addresses": recv["from"].nunique(),
        "Unique Sent To Addresses": sent["to"].nunique(),
        "min value received": recv["value_eth"].min() if len(recv) else 0.0,
        "max value received": recv["value_eth"].max() if len(recv) else 0.0,
        "avg val received": recv["value_eth"].mean() if len(recv) else 0.0,
        "min val sent": sent["value_eth"].min() if len(sent) else 0.0,
        "max val sent": sent["value_eth"].max() if len(sent) else 0.0,
        "avg val sent": sent["value_eth"].mean() if len(sent) else 0.0,
        "total transactions (including tnx to create contract": len(df),
        "total Ether sent": sent["value_eth"].sum(),
        "total ether received": recv["value_eth"].sum(),
        "total ether balance": recv["value_eth"].sum() - sent["value_eth"].sum(),
        "Time Diff between first and last (Mins)": (df["timeStamp"].max() - df["timeStamp"].min()) / 60.0,
        "Avg min between sent tnx": amb(sent), "Avg min between received tnx": amb(recv),
    }


MIN_TX = int(os.environ.get("MIN_TX", "10"))  # đặt MIN_TX=1 để chấm HẾT (như eth_lookup.py)


def score(addr):
    normal = txlist(addr); time.sleep(0.25)
    n = len(normal)
    if n == 0: return n, None
    if n < MIN_TX: return n, "insufficient"
    f = feats(normal, addr)
    x = np.array([[f[c] for c in feat_order]], dtype=float)
    x = np.sign(x) * np.log1p(np.abs(x)); x = scaler.transform(x)
    return n, float(model.predict_proba(x)[0, 1])


addrs = [(a.strip(), lbl) for a, lbl in (line.split(",") for line in sys.stdin.read().splitlines() if line.strip())]
print(f"{'address':44} {'label':6} {'n_tx':>6} {'proba':>8} verdict")
print("-" * 80)
correct = tot = 0
for a, lbl in addrs:
    n, p = score(a)
    if p is None:
        print(f"{a:44} {lbl:6} {n:6} {'—':>8} không có giao dịch")
    elif p == "insufficient":
        print(f"{a:44} {lbl:6} {n:6} {'—':>8} chưa đủ dữ liệu (<10)")
    else:
        verdict = "ĐÁNG NGỜ" if p >= 0.5 else "bình thường"
        tot += 1
        exp_bad = lbl.upper().startswith("BAD")
        ok = (p >= 0.5) == exp_bad
        correct += ok
        print(f"{a:44} {lbl:6} {n:6} {p*100:7.1f}% {verdict} {'✓' if ok else '✗'}")
if tot:
    print("-" * 80)
    print(f"Đúng {correct}/{tot} ví có đủ dữ liệu ({correct/tot*100:.0f}%)")
