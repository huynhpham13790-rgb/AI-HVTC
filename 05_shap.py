"""
SHAP - Giải thích model (Bitcoin AML - Elliptic)
Chạy: python 05_shap.py
Mục tiêu:
  - Giải thích TỔNG THỂ: đặc trưng nào quan trọng nhất với model
  - Giải thích TỪNG CA: vì sao MỘT giao dịch cụ thể bị gắn cờ là bẩn
Yêu cầu: đã chạy 02_preprocess.py (có data_processed.npz)
"""

import numpy as np
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier

# -------------------------------------------------------------------
# 1. ĐỌC DỮ LIỆU + TRAIN LẠI MODEL (nhanh, để có model trong bộ nhớ)
# -------------------------------------------------------------------
print("1. Đọc dữ liệu và train model...")
data = np.load("data_processed.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test = data["X_test"], data["y_test"]

feature_names = [f"feat_{i}" for i in range(X_train.shape[1])]

spw = (y_train == 0).sum() / (y_train == 1).sum()
model = XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    scale_pos_weight=spw, device="cuda", tree_method="hist",
    eval_metric="aucpr",
)
model.fit(X_train, y_train)

# Chuyển model về CPU để SHAP tính cho ổn định (tránh warning device)
model.set_params(device="cpu")

# -------------------------------------------------------------------
# 2. TÍNH GIÁ TRỊ SHAP
# -------------------------------------------------------------------
# TreeExplainer: bộ giải thích tối ưu cho model dạng cây (XGBoost).
# SHAP value của một đặc trưng = đóng góp của nó vào việc đẩy dự đoán
# lên (dương) hay xuống (âm) so với mức trung bình.
print("2. Tính SHAP values (có thể mất ~1 phút)...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# -------------------------------------------------------------------
# 3. GIẢI THÍCH TỔNG THỂ — đặc trưng nào quan trọng nhất
# -------------------------------------------------------------------
print("3. Vẽ biểu đồ tổng thể (summary plot)...")
plt.figure()
shap.summary_plot(
    shap_values, X_test, feature_names=feature_names,
    max_display=15, show=False,
)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=120, bbox_inches="tight")
plt.close()
print("   Đã lưu: shap_summary.png")
print("   -> Mỗi hàng là 1 đặc trưng. Điểm đỏ = giá trị cao, xanh = thấp.")
print("   -> Càng lệch phải, càng đẩy model về phía 'bẩn'.")

# Bảng xếp hạng đặc trưng theo mức ảnh hưởng trung bình
mean_abs = np.abs(shap_values).mean(axis=0)
top_idx = np.argsort(mean_abs)[::-1][:10]
print("\n   TOP 10 đặc trưng ảnh hưởng mạnh nhất:")
for rank, i in enumerate(top_idx, 1):
    print(f"     {rank:2d}. {feature_names[i]:10s}  (mức ảnh hưởng: {mean_abs[i]:.3f})")

# -------------------------------------------------------------------
# 4. GIẢI THÍCH TỪNG CA — vì sao MỘT giao dịch bị gắn cờ bẩn
# -------------------------------------------------------------------
print("\n4. Giải thích một ca cụ thể...")

# Tìm một giao dịch mà model dự đoán là BẨN với độ tin cậy cao
proba = model.predict_proba(X_test)[:, 1]
# chọn ca bẩn thật, model cũng đoán bẩn mạnh
candidates = np.where((y_test == 1) & (proba > 0.8))[0]
idx = candidates[0] if len(candidates) > 0 else int(np.argmax(proba))

print(f"   Chọn giao dịch #{idx} trong tập test")
print(f"   Nhãn thật: {'BẨN' if y_test[idx]==1 else 'SẠCH'}")
print(f"   Model dự đoán xác suất bẩn: {proba[idx]:.3f}")

# Waterfall plot: cho thấy từng đặc trưng đẩy dự đoán lên/xuống thế nào
plt.figure()
shap_exp = shap.Explanation(
    values=shap_values[idx],
    base_values=explainer.expected_value,
    data=X_test[idx],
    feature_names=feature_names,
)
shap.plots.waterfall(shap_exp, max_display=12, show=False)
plt.tight_layout()
plt.savefig("shap_waterfall.png", dpi=120, bbox_inches="tight")
plt.close()
print("   Đã lưu: shap_waterfall.png")
print("   -> Đỏ = đặc trưng đẩy về 'bẩn'; Xanh = đẩy về 'sạch'.")

print("\n>>> XONG SHAP. Mở 2 ảnh: shap_summary.png và shap_waterfall.png")
print(">>> Đây là phần chứng minh model KHÔNG phải hộp đen.")
