# -*- coding: utf-8 -*-
"""
Hệ thống giám sát giao dịch on-chain phát hiện rửa tiền / gian lận (AML) — v2
3 mảng:
  A) Bitcoin (Elliptic)        — model XGBoost, F1=0.795
  B) Ethereum (dataset)        — model 45 đặc trưng, F1=0.935
  C) Tra cứu VÍ THẬT Etherscan — model 18 đặc trưng tái tạo được, F1=0.895
Chạy: streamlit run app.py
"""

import os
import json
import time
import pickle
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import requests
import matplotlib.pyplot as plt
import streamlit as st
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

# ----------------------------------------------------------------------------
# Cấu hình chung & đường dẫn
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Giám sát AML on-chain", page_icon="🔍", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Bitcoin (Elliptic)
N_FEATURES = 165
FEAT_COLS = [f"feat_{i}" for i in range(N_FEATURES)]

# Ethereum: tự dò thư mục chứa file eth_* (cạnh app.py hoặc ../../ethereum_fraud/archive)
_ETH_SIBLING = os.path.abspath(
    os.path.join(BASE_DIR, "..", "..", "ethereum_fraud", "archive")
)
if os.path.exists(os.path.join(BASE_DIR, "eth_live_features.json")):
    ETH_DIR = BASE_DIR
else:
    ETH_DIR = _ETH_SIBLING

# Etherscan V2 API
ETHERSCAN_BASE = "https://api.etherscan.io/v2/api"
CHAIN_ID = 1
WEI = 1e18
# API key: ưu tiên biến môi trường, nếu không có thì dùng key mặc định trong repo
DEFAULT_API_KEY = os.environ.get(
    "ETHERSCAN_API_KEY", "3KZGCZKTCG1AMBKBEMAJ5JDYHCY7Q9ABSI"
)


# ============================================================================
# NẠP TÀI NGUYÊN — BITCOIN (Elliptic)
# ============================================================================
@st.cache_resource(show_spinner="Đang nạp model Bitcoin...")
def load_btc_model():
    m = XGBClassifier()
    m.load_model(os.path.join(BASE_DIR, "xgb_model.json"))
    try:
        m.set_params(device="cpu")
    except Exception:
        pass
    return m


@st.cache_resource(show_spinner="Đang nạp scaler Bitcoin...")
def load_btc_scaler():
    return joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))


# LƯU Ý (bug v4): mỗi model phải có HÀM cache explainer RIÊNG, không dùng chung
# một hàm `load_explainer(_model)` — vì tham số `_model` có gạch dưới nên Streamlit
# không hash, khiến 3 tab dùng chung 1 cache key và trả nhầm explainer của model
# build trước (Bitcoin 166 cột) cho model khác → lệch shape "18 vs 166".
@st.cache_resource
def get_bitcoin_explainer():
    """TreeExplainer riêng cho model Bitcoin (Elliptic, 165 đặc trưng)."""
    return shap.TreeExplainer(load_btc_model())


@st.cache_resource
def get_eth_live_explainer():
    """TreeExplainer riêng cho model live Etherscan (model.pkl, 20 đặc trưng)."""
    model, _, _ = load_eth_live_model_and_labels()
    return shap.TreeExplainer(model)


@st.cache_data(show_spinner="Đang nạp dữ liệu Elliptic...")
def load_btc_stats():
    cls = pd.read_csv(os.path.join(BASE_DIR, "elliptic_txs_classes.csv"))
    counts = cls["class"].value_counts()
    n_illicit = int(counts.get("1", 0))
    n_licit = int(counts.get("2", 0))
    n_unknown = int(counts.get("unknown", 0))
    return {
        "total": len(cls),
        "labeled": n_illicit + n_licit,
        "illicit": n_illicit,
        "licit": n_licit,
        "unknown": n_unknown,
    }


@st.cache_data(show_spinner="Đang dựng lại tập TEST Bitcoin...")
def load_btc_test():
    """Dựng lại tập test đúng thứ tự đã dùng khi train (khớp data_processed.npz)."""
    feat = pd.read_csv(os.path.join(BASE_DIR, "elliptic_txs_features.csv"), header=None)
    feat.columns = ["txId", "time_step"] + FEAT_COLS
    cls = pd.read_csv(os.path.join(BASE_DIR, "elliptic_txs_classes.csv"))
    m = feat.merge(cls, on="txId")
    labeled = m[m["class"] != "unknown"].copy()
    labeled["y"] = (labeled["class"] == "1").astype(int)  # 1=bẩn, 0=sạch
    df_test = labeled[labeled["time_step"] > 34].reset_index(drop=True)
    scaler = load_btc_scaler()
    X_test_scaled = scaler.transform(df_test[FEAT_COLS].values)
    return df_test, X_test_scaled


@st.cache_data(show_spinner="Đang chấm điểm tập test Bitcoin...")
def score_btc_test():
    df_test, X_test_scaled = load_btc_test()
    model = load_btc_model()
    proba = model.predict_proba(X_test_scaled)[:, 1]
    out = df_test[["txId", "time_step", "y"]].copy()
    out["proba"] = proba
    return out


# ============================================================================
# NẠP TÀI NGUYÊN — ETHEREUM (dataset, model 45 đặc trưng)
# ============================================================================
@st.cache_resource(show_spinner="Đang nạp & dựng lại pipeline Ethereum (dataset)...")
def load_eth_dataset():
    """
    Tái tạo Y HỆT pipeline train của model 45 đặc trưng (eth_xgb_model.json):
    bỏ cột định danh + 2 cột token chữ, ép số, fillna(0), log có dấu,
    chia train/test (random_state=42, stratify), Z-score. Trả về test set,
    dự đoán, SHAP để hiển thị.
    """
    df = pd.read_csv(os.path.join(ETH_DIR, "transaction_dataset.csv"))
    df.columns = df.columns.str.strip()

    addresses = (
        df["Address"].astype(str).values if "Address" in df.columns else None
    )
    df = df.drop(columns=[c for c in ["Unnamed: 0", "Index", "Address"] if c in df.columns])
    df = df.drop(
        columns=[
            c
            for c in ["ERC20 most sent token type", "ERC20_most_rec_token_type"]
            if c in df.columns
        ]
    )

    y = df["FLAG"].astype(int).values
    X_df = df.drop(columns=["FLAG"]).apply(pd.to_numeric, errors="coerce").fillna(0)
    feature_names = X_df.columns.tolist()
    X = X_df.values.astype(float)
    X = np.sign(X) * np.log1p(np.abs(X))  # log có dấu

    idx = np.arange(len(y))
    X_tr, X_te, y_tr, y_te, i_tr, i_te = train_test_split(
        X, y, idx, test_size=0.3, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    model = XGBClassifier()
    model.load_model(os.path.join(ETH_DIR, "eth_xgb_model.json"))
    model.set_params(device="cpu")

    proba = model.predict_proba(X_te)[:, 1]
    pred = model.predict(X_te)

    addr_test = addresses[i_te] if addresses is not None else np.array([""] * len(i_te))

    return {
        "model": model,
        "feature_names": feature_names,
        "X_test": X_te,
        "y_test": y_te,
        "proba": proba,
        "pred": pred,
        "addr_test": addr_test,
        "n_total": len(y),
        "n_fraud": int(y.sum()),
    }


@st.cache_resource(show_spinner="Đang tính SHAP cho tập test Ethereum...")
def eth_dataset_shap():
    data = load_eth_dataset()
    explainer = shap.TreeExplainer(data["model"])
    shap_values = explainer.shap_values(data["X_test"])
    return explainer, shap_values


# ============================================================================
# NẠP TÀI NGUYÊN — ETHEREUM LIVE (model MỚI: pickle, 17 đặc trưng thô)
# ============================================================================
# LƯU Ý: model mới KHÔNG dùng scaler, KHÔNG log-transform — train trực tiếp trên
# giá trị thô. Tuyệt đối không áp lại pipeline cũ (eth_live_*.json/.pkl) vào đây.
@st.cache_resource(show_spinner="Đang nạp model live Ethereum...")
def load_eth_live_model_and_labels():
    with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, "feature_columns.json"), encoding="utf-8") as f:
        feature_cols = json.load(f)
    with open(os.path.join(BASE_DIR, "known_phishing_addresses.json"), encoding="utf-8") as f:
        known_phishing_set = set(a.lower() for a in json.load(f))
    try:
        model.set_params(device="cpu")
    except Exception:
        pass
    return model, feature_cols, known_phishing_set


def extract_features(address: str, txns: list, known_phishing_set: set = None) -> dict:
    """txns: list các dict {'from','to','value_eth','timestamp'} — value_eth ĐÃ là ETH (không phải wei).
    known_phishing_set: set địa chỉ phishing đã biết (để tính 3 đặc trưng đồ thị)."""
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

    return {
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


# ----------------------------------------------------------------------------
# Etherscan — gọi API & tính 18 đặc trưng (giống eth_lookup.py)
# ----------------------------------------------------------------------------
def etherscan_txlist(address, api_key):
    """Gọi Etherscan V2 txlist. Trả về (result_list, error_message)."""
    params = {
        "chainid": CHAIN_ID,
        "module": "account",
        "action": "txlist",
        "address": address,
        "startblock": 0,
        "endblock": 99999999,
        "sort": "asc",
        "apikey": api_key,
    }
    try:
        r = requests.get(ETHERSCAN_BASE, params=params, timeout=30)
        data = r.json()
    except requests.exceptions.RequestException as e:
        return None, f"Lỗi mạng khi gọi Etherscan: {e}"
    except ValueError:
        return None, "Etherscan trả về dữ liệu không hợp lệ (không phải JSON)."

    if data.get("status") == "1":
        return data.get("result", []), None
    # status "0": có thể là "No transactions found" (bình thường) hoặc lỗi key
    msg = str(data.get("message", "")) + " " + str(data.get("result", ""))
    if "No transactions found" in msg:
        return [], None
    return None, f"Etherscan báo: {msg.strip()}"


# ============================================================================
# HÀM VẼ / HIỂN THỊ DÙNG CHUNG
# ============================================================================
def render_risk(proba: float, threshold: float, pos_label="ĐÁNG NGỜ", neg_label="AN TOÀN"):
    is_flagged = proba >= threshold
    color = "#d62728" if is_flagged else "#2ca02c"
    label = pos_label if is_flagged else neg_label
    st.markdown(
        f"""
        <div style="text-align:center; padding:12px; border-radius:10px;
                    background-color:{color}22; border:2px solid {color};">
            <div style="font-size:14px; color:{color}; font-weight:600;">
                ĐIỂM RỦI RO</div>
            <div style="font-size:56px; font-weight:800; color:{color};">
                {proba*100:.1f}%</div>
            <div style="font-size:18px; color:{color}; font-weight:700;">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(proba, 0.0), 1.0))


def draw_waterfall(explainer, row_scaled, feature_names):
    """Vẽ SHAP waterfall cho 1 quan sát; trả về Explanation của nó."""
    sv = explainer.shap_values(np.asarray(row_scaled).reshape(1, -1))[0]
    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = float(np.ravel(base)[0])
    exp = shap.Explanation(
        values=sv,
        base_values=base,
        data=np.asarray(row_scaled),
        feature_names=feature_names,
    )
    fig, _ = plt.subplots(figsize=(9, 6))
    shap.plots.waterfall(exp, max_display=12, show=False)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    return exp


def top_features_table(exp, k=5):
    vals = np.asarray(exp.values)
    names = exp.feature_names
    order = np.argsort(np.abs(vals))[::-1][:k]
    rows = []
    for idx in order:
        push = "→ đẩy về DƯƠNG (bẩn/gian lận)" if vals[idx] > 0 else "→ đẩy về ÂM (bình thường)"
        rows.append(
            {"Đặc trưng": names[idx], "Giá trị SHAP": round(float(vals[idx]), 4),
             "Hướng ảnh hưởng": push}
        )
    return pd.DataFrame(rows)


def plot_confusion(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Bình thường (0)", "Dương tính (1)"])
    ax.set_yticks([0, 1], labels=["Bình thường (0)", "Dương tính (1)"])
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def metric_row(y_true, y_pred, y_proba):
    c = st.columns(5)
    c[0].metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}")
    c[1].metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}")
    c[2].metric("F1", f"{f1_score(y_true, y_pred, zero_division=0):.3f}")
    c[3].metric("PR-AUC", f"{average_precision_score(y_true, y_proba):.3f}")
    c[4].metric("ROC-AUC", f"{roc_auc_score(y_true, y_proba):.3f}")


# ============================================================================
# GEN AI — BÁO CÁO SAR BẰNG LLM LOCAL (OLLAMA) — TÙY CHỌN, MẶC ĐỊNH TẮT (v6+v7)
# ----------------------------------------------------------------------------
# LƯU Ý: LLM chỉ DIỄN GIẢI các con số đã tính sẵn (điểm rủi ro, SHAP, thống kê),
# KHÔNG tự chấm điểm lại, KHÔNG bịa số liệu. Đây là LỚP TRÌNH BÀY đặt SAU model,
# không thay thế quyết định của XGBoost. Dùng Ollama local (miễn phí), không gọi
# API trả phí. Toàn bộ được gate bằng checkbox enable_ai_report ở sidebar.
# ============================================================================
def _ollama_client():
    """Tạo Ollama Client với host đã CHUẨN HÓA.

    Một số máy đặt biến môi trường OLLAMA_HOST=0.0.0.0 (địa chỉ để *lắng nghe*),
    nhưng client lại dùng chính giá trị đó để *kết nối* → 0.0.0.0 không kết nối
    được trên Windows. Ta đổi 0.0.0.0 → 127.0.0.1 để luôn gọi được daemon local.
    """
    from ollama import Client
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip() or "127.0.0.1:11434"
    host = host.replace("0.0.0.0", "127.0.0.1")
    # Tách scheme để kiểm tra port
    scheme = "http://"
    if host.startswith("http://"):
        host = host[len("http://"):]
    elif host.startswith("https://"):
        scheme, host = "https://", host[len("https://"):]
    # Nếu thiếu port (vd OLLAMA_HOST=0.0.0.0) → thêm port mặc định 11434 của Ollama
    if ":" not in host:
        host = host + ":11434"
    return Client(host=scheme + host)


@st.cache_data(ttl=30, show_spinner=False)
def list_ollama_models():
    """Trả về (danh_sách_model_đã_cài, err). Danh sách sắp theo KÍCH THƯỚC GIẢM
    dần (model to → chất lượng cao hơn nhưng nặng hơn). Mỗi phần tử:
    {'name': str, 'size_gb': float}. Nếu lỗi → ([], thông_báo_lỗi)."""
    try:
        import ollama  # noqa: F401
    except Exception:
        return [], "Chưa cài thư viện 'ollama' (chạy: pip install ollama)."
    try:
        resp = _ollama_client().list()
        raw = resp.get("models") if isinstance(resp, dict) else getattr(resp, "models", [])
        models = []
        for m in raw:
            name = m.get("model") if isinstance(m, dict) else getattr(m, "model", None)
            size = m.get("size") if isinstance(m, dict) else getattr(m, "size", 0)
            if name:
                models.append({"name": name, "size_gb": round((size or 0) / 1e9, 1)})
        models.sort(key=lambda d: d["size_gb"], reverse=True)
        return models, None
    except Exception as e:
        return [], str(e)


@st.cache_data(ttl=30, show_spinner=False)
def check_ollama_available(model_name):
    """Kiểm tra Ollama đang chạy và model đã tải chưa. Trả về (ok, err_message)."""
    try:
        import ollama  # noqa: F401
    except Exception:
        return False, "Chưa cài thư viện 'ollama' (chạy: pip install ollama)."
    try:
        _ollama_client().show(model_name)
        return True, None
    except Exception as e:
        return False, str(e)


def shap_top5_list(exp, k=5):
    """Từ 1 SHAP Explanation → list dict [{'name','value'}] top-k theo |giá trị|."""
    vals = np.asarray(exp.values)
    names = exp.feature_names
    order = np.argsort(np.abs(vals))[::-1][:k]
    return [{"name": str(names[i]), "value": float(vals[i])} for i in order]


def generate_sar_report(entity_type, entity_id, risk_score, threshold,
                        top_shap_features, stats, model_note, model_name="llama3.1:8b",
                        gpu_only=True, num_ctx=8192):
    """Gọi LLM local (Ollama) sinh báo cáo SAR tiếng Việt từ dữ liệu đã có sẵn.

    gpu_only=True: ép Ollama đẩy TOÀN BỘ layer lên GPU (num_gpu=99), tránh tràn
    xuống CPU (nguyên nhân CPU 100%). Kết hợp num_ctx nhỏ (mặc định 8192, thừa
    cho báo SAR) để model vừa VRAM. Nếu model quá to so với VRAM sẽ báo lỗi OOM
    (đã bắt exception ở lớp UI) — khi đó chọn model nhỏ hơn."""
    shap_text = "\n".join(
        f"- {f['name']}: giá trị SHAP {f['value']:.4f} (đẩy về "
        f"{'BẨN/GIAN LẬN' if f['value'] > 0 else 'BÌNH THƯỜNG'})"
        for f in top_shap_features
    ) or "- (không có dữ liệu SHAP)"
    stats_text = "\n".join(f"- {k}: {v}" for k, v in stats.items())

    system_prompt = (
        "Bạn là trợ lý soạn thảo báo cáo SAR (Suspicious Activity Report) cho bộ phận "
        "tuân thủ AML/CFT. CHỈ được diễn giải các số liệu được cung cấp, TUYỆT ĐỐI "
        "không bịa thêm số liệu hay chi tiết không có trong dữ liệu đầu vào. KHÔNG "
        "kết luận đây chắc chắn là hành vi phạm tội — chỉ mô tả mức độ rủi ro theo "
        "mô hình và đề xuất bước điều tra tiếp theo. Luôn kết thúc bằng dòng miễn trừ "
        "trách nhiệm: đây là bản nháp do AI soạn thảo dựa trên kết quả mô hình định "
        "lượng, cần được cán bộ tuân thủ có thẩm quyền xác minh và phê duyệt trước "
        "khi sử dụng chính thức. Viết tiếng Việt, văn phong hành chính, khách quan, "
        "súc tích."
    )
    user_prompt = f"""Soạn báo cáo SAR cho đối tượng sau:

Loại đối tượng: {entity_type}
Định danh: {entity_id}
Điểm rủi ro theo model: {risk_score*100:.1f}%
Ngưỡng cảnh báo đang áp dụng: {threshold*100:.0f}%

Top đặc trưng ảnh hưởng mạnh nhất (SHAP):
{shap_text}

Thống kê giao dịch liên quan:
{stats_text}

Ghi chú về model: {model_note}

Cấu trúc báo cáo cần có:
1. Thông tin đối tượng
2. Tóm tắt đánh giá rủi ro
3. Cơ sở đánh giá (diễn giải các đặc trưng trên bằng ngôn ngữ dễ hiểu)
4. Khuyến nghị bước tiếp theo
5. Giới hạn của mô hình và miễn trừ trách nhiệm
"""
    options = {"num_ctx": num_ctx}
    if gpu_only:
        # 99 = đẩy hết layer lên GPU (Ollama tự giới hạn theo số layer thật của model)
        options["num_gpu"] = 99
    response = _ollama_client().chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options=options,
    )
    return response["message"]["content"]


def record_lookup(entity):
    """Ghi 1 lần tra cứu vào lịch sử phiên. Trùng id+loai → cập nhật dòng cũ."""
    hist = st.session_state.setdefault("lookup_history", [])
    for row in hist:
        if row["id"] == entity["id"] and row["loai"] == entity["loai"]:
            keep_ts = row.get("timestamp", entity["timestamp"])
            row.update(entity)
            row["timestamp"] = keep_ts  # giữ mốc thời gian phát hiện lần đầu
            return
    hist.append(entity)


def sar_report_ui(key, flagged, enable_ai_report, selected_model,
                  entity_type, entity_id, risk_score, threshold,
                  top_shap_features, stats, model_note):
    """Khối UI nút 'Tạo báo cáo SAR' — dùng chung cho tab Bitcoin & Etherscan.
    Chỉ hiện khi giao dịch/ví bị gắn cờ (flagged). Gate bằng enable_ai_report."""
    if not flagged:
        return
    st.markdown("#### 📄 Báo cáo SAR (Gen AI)")
    if not enable_ai_report:
        st.caption(
            "💡 Bật tính năng 'Viết báo cáo AI' ở sidebar để tạo báo cáo SAR "
            "tự động cho ví/giao dịch này."
        )
        return
    if st.button("📄 Tạo báo cáo SAR bằng AI", key=key):
        with st.spinner(
            f"Đang soạn báo cáo bằng {selected_model} (có thể mất 10s-3 phút tùy máy)..."
        ):
            try:
                report = generate_sar_report(
                    entity_type=entity_type, entity_id=entity_id,
                    risk_score=risk_score, threshold=threshold,
                    top_shap_features=top_shap_features, stats=stats,
                    model_note=model_note, model_name=selected_model,
                )
                st.session_state.setdefault("report_cache", {})[str(entity_id)] = report
            except Exception as e:
                st.error(f"Không tạo được báo cáo: {e}")
    report = st.session_state.get("report_cache", {}).get(str(entity_id))
    if report:
        st.text_area(
            "Báo cáo SAR (bản nháp AI — cần con người xác minh)",
            report, height=400, key=f"ta_{key}",
        )
        st.download_button(
            "Tải báo cáo (.txt)", report,
            file_name=f"SAR_{entity_id}.txt", key=f"dl_{key}",
        )


# ============================================================================
# NẠP TÀI NGUYÊN BITCOIN (dùng ngay cho header/sidebar)
# ============================================================================
btc_model = load_btc_model()
btc_scaler = load_btc_scaler()
btc_explainer = get_bitcoin_explainer()
btc_stats = load_btc_stats()
btc_df_test, btc_X_test = load_btc_test()
btc_scored = score_btc_test()


# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
st.title("🔍 Hệ thống giám sát giao dịch on-chain phát hiện rửa tiền / gian lận")
st.markdown(
    "**Bitcoin (Elliptic):** XGBoost, F1=0.795 &nbsp;•&nbsp; "
    "**Ethereum (dataset):** F1=0.935 &nbsp;•&nbsp; "
    "**Ví thật (Etherscan):** model gian lận, ~90% recall trên nhãn phishing công khai"
)
st.divider()


# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Tổng quan — Bitcoin (Elliptic)")
    st.metric("Tổng giao dịch", f"{btc_stats['total']:,}")
    st.metric("Có nhãn", f"{btc_stats['labeled']:,}")
    if btc_stats["labeled"] > 0:
        pi = 100 * btc_stats["illicit"] / btc_stats["labeled"]
        pl = 100 * btc_stats["licit"] / btc_stats["labeled"]
    else:
        pi = pl = 0.0
    c1, c2 = st.columns(2)
    c1.metric("Bẩn (illicit)", f"{btc_stats['illicit']:,}", f"{pi:.1f}%")
    c2.metric("Sạch (licit)", f"{btc_stats['licit']:,}", f"{pl:.1f}%")
    st.caption(f"Chưa gán nhãn: {btc_stats['unknown']:,}")
    st.divider()
    st.info(
        "⚠️ Đây là công cụ **CẢNH BÁO** (flagging) để ưu tiên điều tra. "
        "Quyết định cuối cùng do **con người**."
    )

    # ---- Tính năng AI (tùy chọn, mặc định TẮT) — chạy Ollama LOCAL, miễn phí ----
    st.divider()
    st.subheader("🤖 Báo cáo AI (tùy chọn)")
    enable_ai_report = st.checkbox(
        "Bật tính năng viết báo cáo AI (chạy model local qua Ollama)",
        value=False,
        help="Cần cài Ollama và tải model trước. Máy cấu hình thấp có thể chạy chậm.",
    )
    selected_model = None
    if enable_ai_report:
        # TỰ DÒ các model AI đã cài trên máy người dùng (không hardcode).
        # Máy mạnh cài model to (vd 70b) → tự xuất hiện trong danh sách để chọn.
        installed, list_err = list_ollama_models()
        if not installed:
            st.error(
                "Chưa dùng được tính năng AI: không tìm thấy model Ollama nào trên "
                "máy (hoặc Ollama chưa chạy).\n\n"
                "Cách khắc phục:\n"
                "1. Cài & mở Ollama: https://ollama.com/download\n"
                "2. Tải ít nhất 1 model, ví dụ:\n"
                "   `ollama pull llama3.1:8b`  (tiêu chuẩn)\n"
                "   `ollama pull qwen2.5:3b`  (nhẹ, máy yếu)\n"
                "   Máy mạnh có GPU có thể tải model lớn hơn: "
                "`ollama pull llama3.1:70b`, `ollama pull qwen2.5:32b`, ...\n\n"
                f"Chi tiết lỗi: {list_err}"
            )
            enable_ai_report = False  # tắt tạm, KHÔNG crash app
        else:
            # Nhãn hiển thị kèm kích thước; danh sách đã sắp model TO nhất lên đầu
            labels = [f"{m['name']}  (~{m['size_gb']} GB)" for m in installed]
            names = [m["name"] for m in installed]
            # Mặc định chọn model TO NHẤT đang có (thường mạnh nhất). Người dùng
            # có thể đổi sang model nhẹ hơn nếu máy chạy chậm.
            default_idx = 0
            # Nhớ lựa chọn cũ trong phiên nếu vẫn còn cài
            prev = st.session_state.get("ai_model_choice")
            if prev in names:
                default_idx = names.index(prev)
            pick = st.selectbox(
                "Chọn model AI (đã cài trên máy)", range(len(names)),
                format_func=lambda i: labels[i], index=default_idx,
                help="Model càng lớn → báo cáo càng chất lượng nhưng càng chậm và "
                     "cần nhiều RAM/GPU. Máy yếu nên chọn model nhỏ (≤ 4 GB).",
            )
            selected_model = names[pick]
            st.session_state["ai_model_choice"] = selected_model
            st.caption(
                f"Đang dùng: `{selected_model}`. Tải thêm model khác bằng lệnh "
                "`ollama pull <tên_model>` (xem thư viện tại https://ollama.com/library)."
            )
            ok, err = check_ollama_available(selected_model)
            if not ok:
                st.error(
                    f"Model `{selected_model}` chưa sẵn sàng: {err}. "
                    f"Thử: `ollama pull {selected_model}`."
                )
                enable_ai_report = False
            else:
                st.success(f"Ollama sẵn sàng với model `{selected_model}`.")


# ============================================================================
# TOP-LEVEL TABS
# ============================================================================
top_btc, top_eth, top_live, top_history = st.tabs(
    [
        "₿ Bitcoin (Elliptic)",
        "⟠ Ethereum (dataset)",
        "🌐 Tra cứu ví THẬT (Etherscan)",
        "📜 Lịch sử tra cứu",
    ]
)


# ############################################################################
# TAB TOP 1 — BITCOIN (giữ nguyên toàn bộ chức năng cũ)
# ############################################################################
with top_btc:
    tab_a, tab_b, tab_c = st.tabs(
        ["🔎 Tra cứu giao dịch", "🚨 Danh sách đáng ngờ", "📊 Hiệu năng model"]
    )

    # ==== Tab A — Tra cứu giao dịch =========================================
    with tab_a:
        st.subheader("Tra cứu & giải thích một giao dịch (tập test)")
        if "selected_txid" not in st.session_state:
            st.session_state.selected_txid = int(btc_df_test["txId"].iloc[0])

        col_sel, col_btn = st.columns([2, 2])
        with col_sel:
            txid_input = st.text_input(
                "Nhập txId (thuộc tập test)", value=str(st.session_state.selected_txid)
            )
        with col_btn:
            st.write("")
            b1, b2 = st.columns(2)
            if b1.button("🎲 Giao dịch BẨN ngẫu nhiên"):
                pool = btc_df_test[btc_df_test["y"] == 1]["txId"].values
                st.session_state.selected_txid = int(np.random.choice(pool))
                st.rerun()
            if b2.button("🎲 Giao dịch SẠCH ngẫu nhiên"):
                pool = btc_df_test[btc_df_test["y"] == 0]["txId"].values
                st.session_state.selected_txid = int(np.random.choice(pool))
                st.rerun()

        threshold = st.slider(
            "Ngưỡng cảnh báo (proba ≥ ngưỡng → gắn cờ)", 0.0, 1.0, 0.5, 0.01
        )

        try:
            typed = int(txid_input)
        except ValueError:
            typed = None

        if typed is not None and typed in set(btc_df_test["txId"].values):
            current_txid = typed
            st.session_state.selected_txid = typed
        else:
            current_txid = st.session_state.selected_txid
            if typed is not None:
                st.warning(
                    f"txId `{typed}` không có trong tập test. "
                    f"Đang hiển thị giao dịch `{current_txid}`."
                )

        ridx = btc_df_test.index[btc_df_test["txId"] == current_txid][0]
        row_scaled = btc_X_test[ridx]
        proba = float(btc_model.predict_proba(row_scaled.reshape(1, -1))[0, 1])
        true_label = int(btc_df_test.loc[ridx, "y"])
        time_step = int(btc_df_test.loc[ridx, "time_step"])
        pred_label = int(proba >= threshold)

        st.markdown(f"**txId:** `{current_txid}` &nbsp;•&nbsp; **time_step:** {time_step}")

        left, right = st.columns([1, 1])
        with left:
            render_risk(proba, threshold)
            true_txt = "🔴 BẨN" if true_label == 1 else "🟢 SẠCH"
            pred_txt = "🔴 BẨN" if pred_label == 1 else "🟢 SẠCH"
            st.markdown(f"- **Nhãn thật:** {true_txt}")
            st.markdown(f"- **Model dự đoán:** {pred_txt} (ngưỡng {threshold:.2f})")
            if pred_label == true_label:
                st.success("✅ Model dự đoán **ĐÚNG**.")
            else:
                st.error("❌ Model dự đoán **SAI**.")
        with right:
            st.markdown("**Top 5 đặc trưng ảnh hưởng mạnh nhất:**")
            placeholder = st.empty()

        st.markdown("#### Vì sao model chấm điểm như vậy? (SHAP waterfall)")
        exp = draw_waterfall(btc_explainer, row_scaled, FEAT_COLS)
        placeholder.dataframe(
            top_features_table(exp, 5), hide_index=True, use_container_width=True
        )
        st.caption("Cột đỏ đẩy điểm về phía BẨN, cột xanh đẩy về phía SẠCH.")

        # --- Ghi lịch sử tra cứu + nút báo cáo SAR (v6/v7) ---
        btc_top5 = shap_top5_list(exp, 5)
        btc_stats_dict = {"time_step": time_step}
        btc_model_note = (
            "Model XGBoost F1=0.795, dataset Elliptic (giao dịch Bitcoin ẩn danh, "
            "không có địa chỉ ví thật)."
        )
        record_lookup({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "loai": "Bitcoin (giao dịch)",
            "id": str(current_txid),
            "diem_rui_ro": proba,
            "ket_luan": "ĐÁNG NGỜ" if proba >= threshold else "BÌNH THƯỜNG",
            "threshold": threshold,
            "shap_top5": btc_top5,
            "stats": btc_stats_dict,
            "model_note": btc_model_note,
            "entity_type": "Giao dịch Bitcoin (Elliptic)",
        })
        sar_report_ui(
            key="sar_bitcoin", flagged=(proba >= threshold),
            enable_ai_report=enable_ai_report, selected_model=selected_model,
            entity_type="Giao dịch Bitcoin (Elliptic)", entity_id=str(current_txid),
            risk_score=proba, threshold=threshold,
            top_shap_features=btc_top5, stats=btc_stats_dict, model_note=btc_model_note,
        )

    # ==== Tab B — Danh sách đáng ngờ ========================================
    with tab_b:
        st.subheader("Top 20 giao dịch đáng ngờ nhất trên tập test")
        st.caption("Mô phỏng màn hình cán bộ tuân thủ dùng để ưu tiên điều tra.")
        top20 = btc_scored.sort_values("proba", ascending=False).head(20).copy()
        top20["Xác suất bẩn (%)"] = (top20["proba"] * 100).round(2)
        top20["Nhãn thật"] = top20["y"].map({1: "🔴 BẨN", 0: "🟢 SẠCH"})
        show = top20[["txId", "time_step", "Xác suất bẩn (%)", "Nhãn thật"]]
        st.dataframe(
            show.style.background_gradient(subset=["Xác suất bẩn (%)"], cmap="Reds")
            .format({"Xác suất bẩn (%)": "{:.2f}"}),
            hide_index=True, use_container_width=True, height=740,
        )

    # ==== Tab C — Hiệu năng model ===========================================
    with tab_c:
        st.subheader("Hiệu năng model trên tập test (Bitcoin)")
        y_true = btc_scored["y"].values
        y_proba = btc_scored["proba"].values
        thr_c = st.slider("Ngưỡng đánh giá", 0.0, 1.0, 0.5, 0.01, key="btc_thr_c")
        y_pred = (y_proba >= thr_c).astype(int)
        metric_row(y_true, y_pred, y_proba)
        col_cm, col_txt = st.columns([1, 1])
        with col_cm:
            plot_confusion(y_true, y_pred, f"Confusion Matrix (ngưỡng {thr_c:.2f})")
        with col_txt:
            st.markdown(
                """
                **Vì sao dùng F1 / Recall thay vì Accuracy?**

                Dữ liệu **mất cân bằng nặng**: giao dịch bẩn chỉ ~10% số có nhãn.
                Model "đoán tất cả sạch" vẫn đạt Accuracy ~90% nhưng **bỏ lọt toàn
                bộ** giao dịch rửa tiền.

                - **Recall**: bắt được bao nhiêu % giao dịch bẩn thực sự.
                - **Precision**: trong các cảnh báo, bao nhiêu là đúng.
                - **F1** cân bằng cả hai; **PR-AUC** tốt hơn ROC-AUC khi lệch lớp.
                """
            )


# ############################################################################
# TAB TOP 2 — ETHEREUM (dataset, model 45 đặc trưng)
# ############################################################################
with top_eth:
    st.subheader("Ethereum Fraud Dataset — model 45 đặc trưng (F1 ≈ 0.935)")
    try:
        eth = load_eth_dataset()
    except FileNotFoundError as e:
        st.error(
            f"Không tìm thấy file Ethereum: {e}. "
            f"Đang tìm trong: `{ETH_DIR}`. Hãy copy các file eth_* và "
            "transaction_dataset.csv vào đó."
        )
        st.stop()

    st.caption(
        f"Tổng {eth['n_total']:,} ví • gian lận (FLAG=1): {eth['n_fraud']:,} "
        f"({eth['n_fraud']/eth['n_total']*100:.1f}%). "
        "Đặc trưng có TÊN THẬT nên giải thích được bằng ngôn ngữ nghiệp vụ."
    )

    sub_perf, sub_shap, sub_wallet = st.tabs(
        ["📊 Hiệu năng", "🐝 SHAP summary", "🔎 Giải thích 1 ví"]
    )

    # -- Hiệu năng --
    with sub_perf:
        thr_e = st.slider("Ngưỡng đánh giá", 0.0, 1.0, 0.5, 0.01, key="eth_thr")
        y_pred_e = (eth["proba"] >= thr_e).astype(int)
        metric_row(eth["y_test"], y_pred_e, eth["proba"])
        col1, col2 = st.columns([1, 1])
        with col1:
            plot_confusion(eth["y_test"], y_pred_e, f"Confusion Matrix (ngưỡng {thr_e:.2f})")
        with col2:
            st.markdown(
                """
                **Đọc hiểu:** đây là model đầy đủ 45 đặc trưng (kể cả các đặc trưng
                ERC20 phức tạp). Đạt F1 cao (~0.935) nhưng **không tra cứu được ví
                thật** vì nhiều đặc trưng khó tái tạo từ Etherscan.

                → Tab "Tra cứu ví thật" dùng bản rút gọn 18 đặc trưng (F1 ~0.895)
                để đánh đổi lấy khả năng chấm điểm ví bất kỳ.
                """
            )

    # -- SHAP summary --
    with sub_shap:
        st.caption("Mỗi điểm là 1 ví; màu = giá trị đặc trưng; trục X = ảnh hưởng SHAP.")
        explainer_e, shap_values_e = eth_dataset_shap()
        fig = plt.figure()
        shap.summary_plot(
            shap_values_e, eth["X_test"], feature_names=eth["feature_names"],
            max_display=15, show=False,
        )
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        mean_abs = np.abs(shap_values_e).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:10]
        st.markdown("**Top 10 đặc trưng model dựa vào nhiều nhất:**")
        st.dataframe(
            pd.DataFrame({
                "Đặc trưng": [eth["feature_names"][i] for i in order],
                "Mức ảnh hưởng TB (|SHAP|)": [round(float(mean_abs[i]), 4) for i in order],
            }),
            hide_index=True, use_container_width=True,
        )

    # -- Giải thích 1 ví --
    with sub_wallet:
        st.caption("Chọn một ví trong tập test để xem SHAP waterfall giải thích.")
        scored_e = pd.DataFrame({
            "idx": np.arange(len(eth["proba"])),
            "address": eth["addr_test"],
            "proba": eth["proba"],
            "y": eth["y_test"],
        }).sort_values("proba", ascending=False)

        mode = st.radio(
            "Chọn nhanh:", ["Ví đáng ngờ nhất", "Ví bình thường nhất"],
            horizontal=True, key="eth_wallet_mode",
        )
        pool = scored_e if mode == "Ví đáng ngờ nhất" else scored_e.iloc[::-1]
        options = pool.head(30)
        labels = [
            f"{a[:12]}… | rủi ro {p*100:.1f}% | nhãn {'GIAN LẬN' if yy==1 else 'BThường'}"
            for a, p, yy in zip(options["address"], options["proba"], options["y"])
        ]
        pick = st.selectbox("Ví:", range(len(options)), format_func=lambda i: labels[i])
        sel = options.iloc[pick]
        ridx_e = int(sel["idx"])

        proba_e = float(sel["proba"])
        thr_show = 0.5
        left, right = st.columns([1, 1])
        with left:
            render_risk(proba_e, thr_show, "GIAN LẬN", "BÌNH THƯỜNG")
            st.markdown(f"- **Địa chỉ:** `{sel['address']}`")
            st.markdown(f"- **Nhãn thật:** {'🔴 GIAN LẬN' if sel['y']==1 else '🟢 BÌNH THƯỜNG'}")
        with right:
            st.markdown("**Top 5 đặc trưng ảnh hưởng:**")
            ph_e = st.empty()

        st.markdown("#### SHAP waterfall")
        exp_e = draw_waterfall(explainer_e, eth["X_test"][ridx_e], eth["feature_names"])
        ph_e.dataframe(top_features_table(exp_e, 5), hide_index=True, use_container_width=True)


# ############################################################################
# TAB TOP 3 — TRA CỨU VÍ THẬT (Etherscan) — ĐIỂM NHẤN
# ############################################################################
with top_live:
    st.subheader("Tra cứu VÍ THẬT trên Etherscan → chấm điểm rủi ro gian lận")
    st.info(
        "Nhập một địa chỉ ví Ethereum (0x…). App gọi Etherscan lấy lịch sử giao dịch, "
        "tính 20 đặc trưng (17 giao dịch + 3 đặc trưng đồ thị) và chấm điểm bằng model "
        "gian lận đã train."
    )

    col_a, col_b = st.columns([3, 2])
    with col_a:
        address = st.text_input(
            "Địa chỉ ví Ethereum", value="",
            placeholder="0x3cbd2e6143f057bd49ffb4c7058217a5900c35d3",
        )
    with col_b:
        api_key = st.text_input(
            "Etherscan API key", value=DEFAULT_API_KEY, type="password",
            help="Ưu tiên biến môi trường ETHERSCAN_API_KEY. Lấy free tại etherscan.io.",
        )

    go = st.button("🔍 Tra cứu", type="primary")

    # Khi bấm Tra cứu: gọi API + tính đặc trưng + chấm điểm, LƯU kết quả vào
    # session_state để phần hiển thị (slider ngưỡng, nút SAR) vẫn còn sau mỗi lần
    # rerun — nếu để trong `if go:` thì bấm slider/nút sẽ làm kết quả biến mất.
    if go:
        addr = address.strip()
        if not (addr.startswith("0x") and len(addr) == 42):
            st.session_state.pop("eth_result", None)
            st.error("Địa chỉ không hợp lệ. Ví Ethereum phải dạng `0x…` dài 42 ký tự.")
            st.stop()
        if not api_key.strip():
            st.session_state.pop("eth_result", None)
            st.error("Chưa nhập Etherscan API key.")
            st.stop()

        with st.spinner("Đang gọi Etherscan lấy lịch sử giao dịch..."):
            raw, err = etherscan_txlist(addr, api_key.strip())
            time.sleep(0.2)  # tôn trọng rate limit ~5 req/giây

        if err is not None:
            st.session_state.pop("eth_result", None)
            st.error(f"Không tra cứu được. {err}")
            st.stop()
        if raw is None or len(raw) == 0:
            st.session_state.pop("eth_result", None)
            st.warning("Ví này **không có giao dịch thường** nào → không đánh giá được.")
            st.stop()

        # Parse: value trả về là WEI → chia 1e18 ra ETH; timestamp ép int
        txns = [
            {
                "from": t.get("from", ""),
                "to": t.get("to", ""),
                "value_eth": float(t.get("value", 0)) / WEI,
                "timestamp": int(t.get("timeStamp", 0)),
            }
            for t in raw
        ]
        n_tx = len(txns)

        # NGƯỠNG ĐỦ DỮ LIỆU: < 3 giao dịch thì không kết luận (khớp MIN_TX lúc train)
        if n_tx < 3:
            st.session_state.pop("eth_result", None)
            st.warning(
                f"⏳ **Chưa đủ dữ liệu để đánh giá** (chỉ có {n_tx} giao dịch)."
            )
            st.stop()

        model_l, feature_cols, known_phishing_set = load_eth_live_model_and_labels()
        feat = extract_features(addr, txns, known_phishing_set)

        # Dự đoán TRỰC TIẾP trên giá trị thô — KHÔNG log-transform, KHÔNG scaler
        x = pd.DataFrame([[feat[c] for c in feature_cols]], columns=feature_cols)
        proba = float(model_l.predict_proba(x)[0, 1])

        # Lưu kết quả — dữ liệu thuần (không lưu object model/explainer)
        st.session_state["eth_result"] = {
            "addr": addr, "feat": feat, "proba": proba, "n_tx": n_tx,
        }

    # ---- HIỂN THỊ KẾT QUẢ (đọc từ session_state, tồn tại qua các lần rerun) ----
    result = st.session_state.get("eth_result")
    if not result:
        st.caption("Nhập địa chỉ ví và bấm **Tra cứu** để bắt đầu.")
    else:
        addr = result["addr"]
        feat = result["feat"]
        proba = result["proba"]
        n_tx = result["n_tx"]

        model_l, feature_cols, known_phishing_set = load_eth_live_model_and_labels()
        x = pd.DataFrame([[feat[c] for c in feature_cols]], columns=feature_cols)

        st.success(f"Đã lấy {n_tx:,} giao dịch cho ví `{addr}`. Kết quả bên dưới.")

        # THANH TRƯỢT NGƯỠNG — đặt NGAY TRÊN ô kết quả để người dùng chỉnh trước khi xem
        threshold = st.slider(
            "Ngưỡng cảnh báo (xác suất ≥ ngưỡng → gắn cờ đáng ngờ)",
            min_value=0.0, max_value=1.0, value=0.5, step=0.01,
            key="eth_live_threshold",  # key RIÊNG, không trùng key slider tab Bitcoin
        )
        st.caption(
            "Ngưỡng thấp hơn → bắt được nhiều ví nghi vấn hơn (Recall cao) nhưng dễ "
            "báo động giả (Precision thấp). Ngưỡng cao hơn → chỉ gắn cờ khi rất chắc "
            "chắn (Precision cao) nhưng có thể bỏ sót ví bẩn (Recall thấp). Ngưỡng "
            "phù hợp tùy vào mục tiêu nghiệp vụ — ví dụ cơ quan điều tra có thể ưu "
            "tiên Recall cao hơn để không bỏ sót, chấp nhận điều tra oan nhiều hơn."
        )

        left, right = st.columns([1, 1])
        with left:
            render_risk(proba, threshold, "ĐÁNG NGỜ", "BÌNH THƯỜNG")
        with right:
            st.markdown("**Các đặc trưng nổi bật của ví:**")
            info = pd.DataFrame({
                "Chỉ số": [
                    "Tổng số giao dịch",
                    "Nhận tiền từ N địa chỉ khác nhau",
                    "Tổng ETH nhận",
                    "Tổng ETH gửi",
                    "Số giao dịch: gửi / nhận",
                    "Vòng đời hoạt động (ngày)",
                    "Số hàng xóm là ví phishing đã biết",
                ],
                "Giá trị": [
                    f"{feat['total_txns']:,}",
                    f"{feat['unique_recv_from']:,}",
                    f"{feat['total_value_received']:.3f}",
                    f"{feat['total_value_sent']:.3f}",
                    f"{feat['num_sent']} / {feat['num_received']}",
                    f"{feat['lifetime_days']:.1f}",
                    f"{feat['num_phishing_neighbors']} / {feat['total_neighbors']}",
                ],
            })
            st.dataframe(info, hide_index=True, use_container_width=True)

        st.markdown("#### Vì sao model chấm điểm như vậy? (SHAP waterfall)")
        # Fail-safe: đảm bảo X đúng 20 cột trước khi gọi SHAP (tránh lệch shape)
        assert x.shape[1] == len(feature_cols), (
            f"Số cột đặc trưng không khớp: X có {x.shape[1]} cột, "
            f"nhưng feature_columns.json có {len(feature_cols)} cột."
        )
        eth_top5 = []
        try:
            explainer_l = get_eth_live_explainer()  # explainer RIÊNG của model 20 cột
            exp_l = draw_waterfall(explainer_l, x.values[0], feature_cols)
            eth_top5 = shap_top5_list(exp_l, 5)
            st.dataframe(
                top_features_table(exp_l, 5), hide_index=True, use_container_width=True
            )
        except Exception as e:
            st.warning(
                f"Không vẽ được SHAP cho ví này: {e}. "
                "Kết quả điểm rủi ro ở trên vẫn chính xác."
            )

        st.caption(
            "Mô hình được validate độc lập trên các địa chỉ phishing gắn nhãn công khai "
            "qua Etherscan, đạt ~90% recall. Mô hình được tối ưu cho phishing có chuyển "
            "giá trị thực; các kỹ thuật address-poisoning (giao dịch giá trị gần 0, spam "
            "hàng loạt) nằm ngoài phạm vi tập train (~2019) và có thể bị bỏ sót."
        )

        # --- Ghi lịch sử tra cứu + nút báo cáo SAR (v6/v7) ---
        eth_stats_dict = {
            "total_txns": feat["total_txns"],
            "num_sent": feat["num_sent"],
            "num_received": feat["num_received"],
            "total_value_sent": feat["total_value_sent"],
            "total_value_received": feat["total_value_received"],
            "lifetime_days": feat["lifetime_days"],
            "num_phishing_neighbors": feat["num_phishing_neighbors"],
            "total_neighbors": feat["total_neighbors"],
        }
        eth_model_note = (
            "Model XGBoost train trên XBlock Ethereum Phishing Transaction Network "
            "(dữ liệu ~2019), validate độc lập ~90% recall trên địa chỉ phishing "
            "gắn nhãn công khai qua Etherscan. Model tối ưu cho phishing có chuyển "
            "giá trị thực; kỹ thuật address-poisoning (giao dịch giá trị ~0, spam "
            "hàng loạt) nằm ngoài phạm vi train và có thể bị bỏ sót."
        )
        record_lookup({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "loai": "Ethereum (ví)",
            "id": addr,
            "diem_rui_ro": proba,
            "ket_luan": "ĐÁNG NGỜ" if proba >= threshold else "BÌNH THƯỜNG",
            "threshold": threshold,
            "shap_top5": eth_top5,
            "stats": eth_stats_dict,
            "model_note": eth_model_note,
            "entity_type": "Ví Ethereum",
        })
        sar_report_ui(
            key="sar_eth", flagged=(proba >= threshold),
            enable_ai_report=enable_ai_report, selected_model=selected_model,
            entity_type="Ví Ethereum", entity_id=addr,
            risk_score=proba, threshold=threshold,
            top_shap_features=eth_top5, stats=eth_stats_dict, model_note=eth_model_note,
        )


# ############################################################################
# TAB TOP 4 — LỊCH SỬ TRA CỨU (v7) — gộp các lần tra cứu + xuất báo cáo hàng loạt
# ############################################################################
with top_history:
    st.header("📜 Lịch sử tra cứu")
    st.caption(
        "Lưu các lần tra cứu trong PHIÊN làm việc này (mất khi đóng/khởi động lại "
        "app — chấp nhận được cho bản demo)."
    )
    history = st.session_state.get("lookup_history", [])

    if not history:
        st.info("Chưa có tra cứu nào trong phiên này.")
    else:
        df_hist = pd.DataFrame(history)
        df_hist_display = df_hist[
            ["timestamp", "loai", "id", "diem_rui_ro", "ket_luan"]
        ].copy()
        df_hist_display["diem_rui_ro"] = (
            (df_hist_display["diem_rui_ro"] * 100).round(1).astype(str) + "%"
        )
        df_hist_display.insert(0, "Chọn", False)
        df_hist_display = df_hist_display.rename(columns={
            "timestamp": "Thời điểm", "loai": "Loại", "id": "Định danh",
            "diem_rui_ro": "Điểm rủi ro", "ket_luan": "Kết luận",
        })

        edited = st.data_editor(
            df_hist_display, hide_index=True, use_container_width=True,
            key="history_editor",
            column_config={"Chọn": st.column_config.CheckboxColumn(required=True)},
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            export_selected = st.button("📄 Xuất báo cáo cho MỤC ĐÃ CHỌN")
        with col2:
            export_all = st.button("📄 Xuất báo cáo cho TẤT CẢ")
        with col3:
            clear_hist = st.button("🗑️ Xóa lịch sử phiên này")

        if clear_hist:
            st.session_state["lookup_history"] = []
            st.rerun()

        if export_selected or export_all:
            if not enable_ai_report:
                st.warning("Cần bật tính năng 'Viết báo cáo AI' ở sidebar trước.")
            else:
                rows_to_export = history if export_all else [
                    history[i] for i, sel in enumerate(edited["Chọn"]) if sel
                ]
                if not rows_to_export:
                    st.warning("Chưa chọn dòng nào.")
                else:
                    combined_report = ""
                    progress = st.progress(0.0)
                    for i, row in enumerate(rows_to_export):
                        with st.spinner(
                            f"Đang soạn báo cáo {i+1}/{len(rows_to_export)} "
                            f"bằng {selected_model}..."
                        ):
                            try:
                                r = generate_sar_report(
                                    entity_type=row["entity_type"], entity_id=row["id"],
                                    risk_score=row["diem_rui_ro"],
                                    threshold=row.get("threshold", 0.5),
                                    top_shap_features=row["shap_top5"], stats=row["stats"],
                                    model_note=row["model_note"], model_name=selected_model,
                                )
                                combined_report += (
                                    f"\n{'='*60}\n{row['id']} ({row['loai']})\n"
                                    f"{'='*60}\n{r}\n"
                                )
                            except Exception as e:
                                combined_report += (
                                    f"\n[Lỗi khi tạo báo cáo cho {row['id']}: {e}]\n"
                                )
                        progress.progress((i + 1) / len(rows_to_export))
                    st.text_area("Kết quả", combined_report, height=400)
                    st.download_button(
                        "Tải toàn bộ báo cáo (.txt)", combined_report,
                        file_name=f"SAR_batch_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                    )
