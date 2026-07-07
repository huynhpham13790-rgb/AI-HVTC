# AI-HVTC

Demo phát hiện giao dịch/ví đáng ngờ (AML/CFT) bằng Machine Learning, giao diện Streamlit tiếng Việt.

## Tính năng
- **Tra cứu giao dịch Bitcoin** (bộ dữ liệu Elliptic) — chấm điểm rủi ro bằng XGBoost + giải thích SHAP.
- **Tra cứu ví Ethereum THẬT** qua Etherscan API — model 20 đặc trưng + 3 đặc trưng đồ thị, có thanh ngưỡng cảnh báo.
- **Viết báo cáo SAR bằng AI (tùy chọn)** — chạy LLM local qua Ollama, tự dò model đã cài, chạy 100% GPU.
- **Lịch sử tra cứu** — lưu trong phiên, xuất báo cáo hàng loạt ra `.txt`.

## Cách chạy
Xem hướng dẫn chi tiết trong [`HUONG_DAN_CHAY.md`](HUONG_DAN_CHAY.md).

Nhanh gọn:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Ghi chú dữ liệu
Các file dữ liệu thô rất nặng (`MulDiGraph.pkl` ~1.26GB, `elliptic_txs_features.csv` ~690MB)
**không** được đưa lên repo do vượt giới hạn dung lượng của GitHub. Tải bộ dữ liệu
gốc từ nguồn công khai (Elliptic Data Set / XBlock Ethereum Phishing) nếu cần train lại.

## Miễn trừ trách nhiệm
Đây là sản phẩm demo học thuật. Kết quả model và báo cáo SAR do AI hỗ trợ chỉ là
**bản nháp**, cần cán bộ tuân thủ có thẩm quyền xác minh trước khi sử dụng chính thức.
