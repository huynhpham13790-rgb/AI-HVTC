# HƯỚNG DẪN CHẠY APP DEMO AML (Streamlit) — TỪ A ĐẾN Z

> Dành cho người **mới hoàn toàn**, chưa từng cài Python cũng làm được.
> Bạn chỉ cần **copy từng dòng lệnh** và dán vào cửa sổ dòng lệnh (terminal), rồi bấm Enter.
> Có hướng dẫn riêng cho **Windows**, **Linux** và **macOS**.

App này là gì? Một trang web chạy trên máy bạn, giúp phát hiện giao dịch Bitcoin
có dấu hiệu rửa tiền (AML), dùng model XGBoost đã train sẵn.

---

## 0. TỔNG QUAN 4 BƯỚC (đọc trước cho dễ hình dung)

1. **Cài Python** (nếu máy chưa có).
2. **Mở terminal** và **đi vào thư mục** chứa app.
3. **Tạo môi trường ảo** + **cài thư viện** (chỉ làm 1 lần).
4. **Chạy app** bằng lệnh `streamlit run app.py` → trình duyệt tự mở ra.

Những lần sau chỉ cần làm lại **Bước 2 → 4** (bỏ qua phần cài đặt).

---

## 1. KIẾN THỨC TỐI THIỂU CẦN BIẾT

- **Terminal / dòng lệnh** = cửa sổ để gõ lệnh cho máy tính:
  - Windows: gọi là **PowerShell** hoặc **Command Prompt (cmd)**.
  - macOS: gọi là **Terminal**.
  - Linux: gọi là **Terminal**.
- **Enter** = chạy lệnh vừa gõ.
- Nếu lệnh chạy xong không báo chữ đỏ / chữ `Error` thì coi như OK.
- Muốn **dừng app**: bấm tổ hợp phím **Ctrl + C** trong terminal.

---

## 2. CÁC FILE CẦN CÓ TRONG THƯ MỤC

App nằm trong thư mục `elliptic_bitcoin_dataset`. Vì app có **3 tab** nên cần các
nhóm file tương ứng.

**a) Bắt buộc — đặt cùng chỗ với `app.py`:**

| File | Vai trò |
|------|---------|
| `app.py` | Chương trình chính (giao diện web) |
| `requirements.txt` | Danh sách thư viện cần cài |

**b) Tab ₿ Bitcoin (Elliptic) — cùng thư mục `app.py`:**

| File | Vai trò |
|------|---------|
| `xgb_model.json` | Model XGBoost đã train |
| `scaler.pkl` | Bộ chuẩn hóa dữ liệu |
| `elliptic_txs_features.csv` | Đặc trưng giao dịch |
| `elliptic_txs_classes.csv` | Nhãn (bẩn / sạch / chưa biết) |
| `elliptic_txs_edgelist.csv` | Quan hệ đồ thị (dự phòng) |
| `data_processed.npz` | Dữ liệu train/test đã xử lý |

**c) Tab 🌐 Tra cứu ví THẬT (Etherscan) — cùng thư mục `app.py`:**

| File | Vai trò |
|------|---------|
| `model.pkl` | Model gian lận Ethereum (load bằng `pickle`), **20 đặc trưng** |
| `feature_columns.json` | 20 cột đặc trưng, đúng thứ tự |
| `known_phishing_addresses.json` | ~1165 địa chỉ phishing đã biết, để tính 3 đặc trưng đồ thị (hàng xóm phishing) |
| `eth_dataset_built.csv` | Dataset đã build (tuỳ chọn, để xem thống kê) |

**d) Tab ⟠ Ethereum (dataset) — app TỰ TÌM ở `ethereum_fraud/archive/`:**

| File | Vai trò |
|------|---------|
| `eth_xgb_model.json` | Model 45 đặc trưng |
| `transaction_dataset.csv` | Dataset gốc để dựng lại tập test |

> Nhóm (d) app tự dò đường dẫn — **không cần copy**. Nếu muốn gọn, có thể copy 2
> file đó về cùng thư mục `app.py`.
>
> Nếu thiếu file, app sẽ báo lỗi "No such file". Hãy đảm bảo bạn đứng **đúng
> trong thư mục `elliptic_bitcoin_dataset`** khi chạy.

---

## 3. CÀI PYTHON (nếu máy chưa có)

Kiểm tra xem đã có Python chưa. Mở terminal và gõ (thử lần lượt từng dòng):

```bash
python --version
python3 --version
```

Nếu hiện ra dạng `Python 3.10.x` trở lên (khuyến nghị **3.11**) → **đã có, bỏ qua mục này**.
Nếu báo lỗi "not found / không nhận diện" → cài theo hệ điều hành bên dưới.

> ⚠️ Cần Python **3.10, 3.11 hoặc 3.12**. Dự án gốc dùng **Python 3.11**.
> Tránh dùng bản quá mới (3.13+) vì một vài thư viện có thể chưa hỗ trợ.

### 3A. Windows

1. Vào trang <https://www.python.org/downloads/> → tải **Python 3.11.x** (nút Download).
2. Chạy file cài đặt. **RẤT QUAN TRỌNG:** ở màn hình đầu tiên, **tích vào ô
   `Add python.exe to PATH`** rồi mới bấm **Install Now**.
3. Cài xong, **đóng và mở lại** PowerShell, gõ `python --version` để kiểm tra.

### 3B. macOS

Cách dễ nhất là dùng **Homebrew**. Mở Terminal:

```bash
# Cài Homebrew (nếu chưa có) — dán cả dòng dưới:
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Cài Python 3.11:
brew install python@3.11
```

Kiểm tra: `python3 --version`.

### 3C. Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip
```

> Với Fedora: `sudo dnf install python3.11`.
> Với Arch: `sudo pacman -S python`.

Kiểm tra: `python3 --version`.

---

## 4. MỞ TERMINAL VÀ ĐI VÀO THƯ MỤC APP

Bạn cần đưa terminal "vào bên trong" thư mục `elliptic_bitcoin_dataset`.
Lệnh để di chuyển thư mục là `cd` (change directory).

### Cách nhanh (ai cũng làm được)

- **Windows:** mở thư mục `elliptic_bitcoin_dataset` trong File Explorer →
  bấm chuột phải vào khoảng trống → chọn **"Open in Terminal"**
  (hoặc "Mở trong Terminal"). Terminal sẽ tự đứng đúng thư mục.
- **macOS:** mở thư mục trong Finder → chuột phải → **Services → New Terminal at Folder**.
- **Linux:** mở thư mục trong trình quản lý file → chuột phải → **Open Terminal Here**.

### Cách gõ lệnh (nếu muốn tự gõ)

Thay `ĐƯỜNG_DẪN` bằng đường dẫn thật tới thư mục:

```bash
# Windows (PowerShell) — ví dụ:
cd "C:\EataExam\AI_tai_chinh\archive\elliptic_bitcoin_dataset"

# macOS / Linux — ví dụ:
cd ~/EataExam/AI_tai_chinh/archive/elliptic_bitcoin_dataset
```

Kiểm tra đã đứng đúng chỗ chưa (phải thấy `app.py` trong danh sách):

```bash
# Windows:
dir
# macOS / Linux:
ls
```

---

## 5. TẠO MÔI TRƯỜNG ẢO + CÀI THƯ VIỆN (chỉ làm 1 lần)

**Môi trường ảo (venv)** là một "hộp" riêng chứa thư viện của app, không làm
ảnh hưởng tới Python chung của máy. Rất nên dùng.

### 5A. Windows (PowerShell)

```powershell
# 1) Tạo môi trường ảo tên "venv"
python -m venv venv

# 2) Kích hoạt nó (dấu nhắc sẽ có chữ (venv) ở đầu dòng)
venv\Scripts\Activate.ps1

# 3) Nâng cấp pip rồi cài thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> ❗ Nếu bước 2 báo lỗi **"running scripts is disabled"**, chạy lệnh sau **một
> lần** rồi thử kích hoạt lại:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```
> Hoặc dùng Command Prompt (cmd) thay PowerShell, khi đó lệnh kích hoạt là:
> `venv\Scripts\activate.bat`

### 5B. macOS / Linux

```bash
# 1) Tạo môi trường ảo (dùng python3.11 nếu có, không thì python3)
python3.11 -m venv venv   # hoặc: python3 -m venv venv

# 2) Kích hoạt
source venv/bin/activate

# 3) Cài thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Bước cài `pip install -r requirements.txt` có thể mất **3–10 phút** tùy mạng.
> Cứ để nó chạy, khi thấy trở lại dấu nhắc là xong.

> 💡 **Máy đã có sẵn thư mục `venv`?** Dự án gốc đã kèm sẵn venv. Bạn có thể bỏ
> qua bước "tạo mới" (mục 5) và chỉ cần **kích hoạt** venv có sẵn:
> - Windows: `venv\Scripts\Activate.ps1`
> - macOS/Linux: `source venv/bin/activate`
> Rồi nhảy tới Bước 6. Nếu chạy bị lỗi thiếu thư viện thì mới cài lại bằng
> `pip install -r requirements.txt`.

---

## 6. CHẠY APP

Đảm bảo dòng nhắc terminal đang có chữ **`(venv)`** ở đầu (nghĩa là môi trường
ảo đã bật). Sau đó gõ:

```bash
streamlit run app.py
```

Chờ vài giây, terminal sẽ hiện dòng kiểu:

```
  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Trình duyệt thường **tự mở**. Nếu không, hãy **mở trình duyệt** (Chrome, Edge,
Safari...) và vào địa chỉ: **<http://localhost:8501>**

🎉 Xong! Bạn sẽ thấy giao diện tiếng Việt với **4 mảng chính** (tab trên cùng):

1. **₿ Bitcoin (Elliptic)** — gồm 3 tab con: Tra cứu giao dịch (điểm rủi ro +
   SHAP), Danh sách đáng ngờ (top 20), Hiệu năng model (confusion matrix + chỉ số).
2. **⟠ Ethereum (dataset)** — hiệu năng model 45 đặc trưng, SHAP summary (tên
   đặc trưng thật), giải thích SHAP cho 1 ví.
3. **🌐 Tra cứu ví THẬT (Etherscan)** — nhập địa chỉ ví `0x…` → gọi Etherscan →
   tính **20 đặc trưng** (17 giao dịch + 3 đặc trưng đồ thị: số hàng xóm là ví
   phishing đã biết) → chấm điểm rủi ro + SHAP. **Cần Etherscan API key** (đã điền
   sẵn key mặc định; hoặc đặt biến môi trường `ETHERSCAN_API_KEY`, lấy free tại
   <https://etherscan.io>). Ví có **< 3 giao dịch** sẽ báo "chưa đủ dữ liệu".
   Có **thanh trượt ngưỡng cảnh báo** (mặc định 0.50): kéo lên/xuống để cân bằng
   Recall/Precision — ngưỡng thấp bắt nhiều ví nghi vấn hơn, ngưỡng cao chỉ gắn cờ
   khi rất chắc chắn. (Ngưỡng tab này độc lập với ngưỡng tab Bitcoin.)
   👉 Thử ngay 1 ví phishing thật: `0x3cbd2e6143f057bd49ffb4c7058217a5900c35d3`
   (điểm rủi ro ~99.9%, bảng đặc trưng có thêm dòng "hàng xóm phishing").
4. **📜 Lịch sử tra cứu** — gộp lại mọi lần tra cứu (Bitcoin + Etherscan) trong
   phiên làm việc. Tick chọn từng dòng hoặc "Tất cả" để **xuất báo cáo SAR hàng
   loạt** ra 1 file `.txt`; có nút xóa lịch sử. Lịch sử chỉ giữ trong phiên (mất
   khi tắt/khởi động lại app).

> **📄 Báo cáo SAR bằng AI (tùy chọn — MẶC ĐỊNH TẮT):** khi 1 giao dịch/ví bị
> gắn cờ **ĐÁNG NGỜ**, ở tab Bitcoin và Etherscan xuất hiện nút "Tạo báo cáo SAR
> bằng AI". Tính năng này dùng **model LLM chạy local qua Ollama** (miễn phí,
> không gửi dữ liệu ra ngoài, không tốn phí API). Bật ở sidebar. Nếu **không bật**
> hoặc **chưa cài Ollama**, app vẫn chạy bình thường — chỉ ẩn tính năng viết báo
> cáo. Xem cách cài ở **Mục 6B** bên dưới.

> Các file dữ liệu Ethereum nằm ở `ethereum_fraud/archive/`. App **tự tìm** —
> không cần copy. Nếu muốn gọn, có thể copy `eth_*` và `transaction_dataset.csv`
> về cùng thư mục `app.py`.

**Dừng app:** quay lại terminal, bấm **Ctrl + C**.

---

## 6B. (TÙY CHỌN) BẬT TÍNH NĂNG VIẾT BÁO CÁO SAR BẰNG AI

Đây là bước **không bắt buộc**. Bỏ qua hoàn toàn cũng được — app vẫn chấm điểm,
vẽ SHAP, hiện danh sách đáng ngờ bình thường. Chỉ làm nếu bạn muốn app **tự soạn
báo cáo SAR** (Suspicious Activity Report) tiếng Việt cho ví/giao dịch bị gắn cờ.

Tính năng này chạy **model AI ngay trên máy bạn** qua **Ollama** (miễn phí, offline,
không gửi dữ liệu đi đâu). Làm **1 lần**:

**1) Cài Ollama:** tải bộ cài tại <https://ollama.com/download> (có bản Windows,
   macOS, Linux), cài như phần mềm thường. Sau khi cài, mở Ollama một lần để nó
   chạy nền (Windows: thường tự chạy; kiểm tra biểu tượng ở khay hệ thống).

**2) Tải (pull) ít nhất 1 model AI** (mở terminal, gõ). App **tự dò mọi model bạn
   đã cài** nên bạn tải model nào cũng được — chọn theo cấu hình máy:

```bash
# MÁY YẾU (RAM ≤ 8GB, không GPU) — chọn model nhỏ:
ollama pull qwen2.5:3b       # ~1.9 GB
ollama pull phi3:mini        # ~2.3 GB

# MÁY TRUNG BÌNH (RAM 16GB hoặc GPU tầm trung) — mức tiêu chuẩn:
ollama pull llama3.1:8b      # ~4.9 GB  (khuyến nghị mặc định)
ollama pull qwen2.5:7b       # ~4.7 GB

# MÁY MẠNH (GPU khỏe / nhiều VRAM / RAM ≥ 32GB) — model lớn, chất lượng cao hơn:
ollama pull qwen2.5:32b      # ~20 GB
ollama pull llama3.1:70b     # ~40 GB
```

> Xem toàn bộ model tại thư viện chính thức: <https://ollama.com/library>.
> **Model càng lớn → báo cáo càng mạch lạc, nhưng càng chậm và càng ngốn RAM/GPU.**
> Bạn KHÔNG bị giới hạn ở model 8b — cứ `pull` model to hơn, app sẽ tự thấy.

**3) Cài thư viện Python** (trong môi trường ảo đã tạo ở Mục 5):

```bash
pip install ollama
```

> Nếu bạn cài bằng `pip install -r requirements.txt` thì `ollama` **đã có sẵn**
> trong danh sách — không cần cài riêng bước này.

**4) Dùng trong app:**
   - Mở **sidebar** (thanh bên trái) → tick **"🤖 Bật tính năng viết báo cáo AI"**.
   - Ở ô **"Chọn model AI (đã cài trên máy)"**, app **tự dò** mọi model Ollama
     bạn đã `pull` về máy và liệt kê kèm dung lượng, **sắp xếp model nặng/mạnh
     nhất lên đầu** và **chọn sẵn** model đó. Bạn có thể đổi sang bất kỳ model
     nào trong danh sách tùy ý — máy khỏe (GPU mạnh / RAM lớn) cứ chọn model to
     hơn để báo cáo chất lượng hơn; máy yếu chọn model nhỏ (`qwen2.5:3b`,
     `phi3:mini`) cho nhanh.
   - **Muốn thêm lựa chọn?** Chỉ cần `ollama pull <tên_model>` ở terminal, model
     mới sẽ **tự xuất hiện** trong ô chọn sau khoảng 30 giây (không cần khởi động
     lại app).
   - App tự kiểm tra Ollama đã sẵn sàng chưa. Nếu chưa (chưa cài / chưa `pull`
     model nào), app hiện lời nhắc, **không crash**.
   - Vào tab Bitcoin hoặc Etherscan, tra 1 mục bị gắn cờ **ĐÁNG NGỜ** → bấm
     **"📄 Tạo báo cáo SAR bằng AI"** → chờ vài giây tới vài phút (tùy máy) →
     hiện báo cáo + nút tải `.txt`.
   - Hoặc vào tab **📜 Lịch sử tra cứu** để xuất báo cáo cho nhiều mục cùng lúc.

> 🎮 **Chạy trên GPU (tránh CPU 100%):** App **ép Ollama đẩy toàn bộ layer lên
> GPU** (`num_gpu=99`) và **giảm context còn 8192** để model vừa VRAM. Nhờ đó
> model vừa cỡ card sẽ chạy **100% GPU**, CPU không bị gánh.
> - Kiểm tra bằng lệnh `ollama ps` khi đang tạo báo cáo: cột `PROCESSOR` nên là
>   **`100% GPU`**. Nếu thấy dạng `xx%/yy% CPU/GPU` nghĩa là **model to hơn VRAM**
>   nên tràn xuống CPU → hãy **chọn model nhỏ hơn** cho vừa card.
> - Cỡ VRAM gợi ý (model Q4): **8GB** → `llama3.1:8b`, `qwen2.5:7b` chạy full GPU;
>   **≤ 6GB** → dùng `qwen2.5:3b` / `phi3:mini`; **≥ 24GB** mới nên chạy model
>   ~30B trở lên. Chọn model quá to so với VRAM có thể **báo lỗi hết bộ nhớ GPU**
>   (app bắt lỗi, không crash) — khi đó đổi model nhỏ hơn.

> ⚠️ **Lưu ý:** AI chỉ **diễn giải lại** các con số model đã tính (điểm rủi ro,
> SHAP, thống kê giao dịch) thành văn bản — **không tự chấm điểm lại**, không thay
> quyết định của model. Báo cáo là **bản nháp**, luôn cần cán bộ có thẩm quyền
> xác minh trước khi dùng chính thức.

---

## 7. LẦN SAU CHẠY LẠI (nhanh gọn)

Không cần cài lại gì. Chỉ 3 bước:

```bash
# 1) Vào thư mục app
cd đường/dẫn/tới/elliptic_bitcoin_dataset

# 2) Kích hoạt venv
#    Windows:
venv\Scripts\Activate.ps1
#    macOS / Linux:
source venv/bin/activate

# 3) Chạy
streamlit run app.py
```

---

## 8. XỬ LÝ LỖI THƯỜNG GẶP

| Triệu chứng | Nguyên nhân & cách xử lý |
|-------------|--------------------------|
| `python: command not found` | Chưa cài Python hoặc chưa tích "Add to PATH". Thử `python3`. Cài lại theo Mục 3. |
| `streamlit: command not found` | Chưa kích hoạt venv (thiếu chữ `(venv)`), hoặc chưa `pip install`. Làm lại Mục 5–6. Có thể chạy thay bằng `python -m streamlit run app.py`. |
| `No such file or directory: 'app.py'` | Đang đứng sai thư mục. `cd` vào đúng `elliptic_bitcoin_dataset` (Mục 4). |
| `FileNotFoundError: xgb_model.json` (hoặc .csv, .pkl) | Thiếu file dữ liệu/model tab Bitcoin. Xem lại bảng Mục 2 (b). |
| `FileNotFoundError: model.pkl` / `feature_columns.json` / `known_phishing_addresses.json` | Thiếu file model tab Etherscan. Xem lại bảng Mục 2 (c) — nhớ copy đủ cả 3 file, gồm `known_phishing_addresses.json`. |
| Tab Etherscan báo lỗi API / `Max rate limit` | Key hết hạn mức. Lấy key free mới ở etherscan.io, dán vào ô "Etherscan API key". |
| PowerShell báo `running scripts is disabled` | Chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi kích hoạt lại (Mục 5A). |
| `Port 8501 is already in use` | App khác đang chạy. Dùng cổng khác: `streamlit run app.py --server.port 8600`. |
| Cài `pip install` bị lỗi mạng / timeout | Kiểm tra Internet, chạy lại lệnh. Có thể thêm: `pip install -r requirements.txt --timeout 120`. |
| Trình duyệt không tự mở | Tự mở trình duyệt, vào `http://localhost:8501`. |
| Chạy chậm / máy yếu | App cố tình chạy trên **CPU** cho ổn định; lần chấm điểm đầu hơi lâu, sau đó được cache nên mượt. |
| Sidebar báo "Chưa sẵn sàng: model … chưa tải hoặc Ollama chưa chạy" | Tính năng AI (tùy chọn). Cài Ollama + `ollama pull <model>` (Mục 6B). Không dùng AI thì bỏ tick, app vẫn chạy bình thường. |
| Bấm "Tạo báo cáo SAR" báo lỗi `ollama` / `Chưa cài thư viện 'ollama'` | Chưa `pip install ollama`, hoặc Ollama chưa khởi động. Xem Mục 6B. Đây là tính năng tùy chọn — không ảnh hưởng phần chấm điểm. |
| Báo cáo AI chạy rất lâu (vài phút) | Bình thường với máy yếu. Chọn model **Nhẹ `phi3:mini`** ở sidebar cho nhanh hơn. |

---

## 9. GHI CHÚ

- App **chạy hoàn toàn trên máy bạn** (local), không gửi dữ liệu ra ngoài.
- Không cần GPU — model được ép chạy trên **CPU** cho ổn định.
- Đây là công cụ **cảnh báo (flagging)**; quyết định cuối cùng do con người.

Chúc bạn demo thành công! 🚀
