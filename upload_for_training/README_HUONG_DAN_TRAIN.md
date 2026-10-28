# 🚀 HƯỚNG DẪN HUẤN LUYỆN QWEN2.5-1.5B (ROUND 2 SFT) TRÊN GOOGLE COLAB

Thư mục này chứa toàn bộ các file đã được tối ưu hóa đặc biệt cho **Fine-tuning Vòng 2 (Round 2: Text-to-Plan)** trên Google Colab GPU T4 miễn phí:

---

## 📦 Danh sách file cho Vòng 2 (Round 2):
1. **`Train_Qwen_Round2_TextToPlan.ipynb`** — File Jupyter Notebook Vòng 2 hoàn chỉnh, tối ưu hóa cho `Qwen/Qwen2.5-1.5B-Instruct`.
2. **`sft_round2_plan_dataset.jsonl`** — Bộ dữ liệu chuẩn gồm **3.000 mẫu Typed Query Plan** (Text-to-Plan) giúp LLM không bao giờ đoán mò số học.

---

## 🛠️ HƯỚNG DẪN 3 BƯỚC ĐƠN GIẢN TRÊN GOOGLE COLAB:

### Bước 1: Mở Notebook trên Google Colab
1. Mở trình duyệt, truy cập: [colab.research.google.com](https://colab.research.google.com)
2. Chọn tab **Upload** (Tải lên) $\rightarrow$ Chọn file:
   `d:\THIZALO\upload_for_training\Train_Qwen_Round2_TextToPlan.ipynb`
3. Vào menu **Runtime** (Thời gian chạy) $\rightarrow$ **Change runtime type** (Thay đổi loại phần cứng) $\rightarrow$ Chọn **T4 GPU** $\rightarrow$ Bấm **Save**.

---

### Bước 2: Tải file dữ liệu Round 2 lên và Bấm Huấn Luyện
1. Kéo thả file `sft_round2_plan_dataset.jsonl` từ máy tính vào biểu tượng thư mục ở thanh bên trái của Colab.
2. Vào menu **Runtime** $\rightarrow$ chọn **Run all** (`Ctrl + F9`).
3. Quá trình huấn luyện Qwen2.5-1.5B trên GPU T4 sẽ hoàn tất tự động chỉ trong khoảng **7 - 10 phút**!

---

### Bước 3: Tải Adapter về máy và kích hoạt
1. Khi Cell cuối cùng chạy xong, file `qwen_lora_round2.zip` (~45MB) sẽ **tự động được tải xuống thư mục Downloads** của trình duyệt.
2. Giải nén toàn bộ các file bên trong zip đó vào thư mục dự án tại:
   ```
   d:\THIZALO\app\models\qwen_lora
   ```
   *(Ghi đè lên các file cũ gồm `adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, ...)*
3. Pipeline VERA-SQL Lite sẽ tự động nạp adapter Round 2 để suy luận chính xác tuyệt đối mà không sợ ngọng ở Private Test!
