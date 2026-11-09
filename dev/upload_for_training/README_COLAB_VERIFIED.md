# Train lại trên Colab sau khi sửa inference

Không train lại adapter cũ ngay. Bộ `sft_round2_plan_dataset.jsonl` cũ đã có nhãn purchase trỏ sai sang `sales` và dùng toàn bộ shop train làm dữ liệu học.

Chạy tạo bộ mới ở máy:

```powershell
.venv312\Scripts\python.exe app/training/build_verified_plan_dataset.py
```

Thư mục tạo ra là `upload_for_training/verified_plan_split/`, gồm:

- `train.jsonl`: các shop train;
- `validation.jsonl`: các shop giữ riêng theo `business_id`;
- `manifest.json`: danh sách shop và thống kê target table.

Bản hiện tại có 2.277 mẫu train và 710 mẫu validation. Có 13 câu purchase bị loại vì chưa ánh xạ chắc chắn được sổ nhập; giữ chúng ngoài SFT an toàn hơn dạy nhầm sang `sales`.

Upload `verified_plan_split/`, `app/training/colab_train_verified.py` và notebook/data cần thiết lên Colab. Cài:

```bash
pip install -q -U torch transformers peft datasets accelerate bitsandbytes
```

Chạy:

```bash
python app/training/colab_train_verified.py \
  --data-dir verified_plan_split \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --output-dir qwen_lora_verified
```

Chỉ thay `app/models/qwen_lora` sau khi:

1. `validation_metrics.json` đã được lưu;
2. adapter sinh JSON đúng contract trên validation;
3. pipeline inference chạy lại probe và benchmark đủ shop;
4. không còn `NameError` hoặc plan không có aggregation.

Adapter mới là fallback cho câu hỏi mà symbolic solver chưa xử lý. Nó không được phép tự sinh số nếu plan không chỉ ra bảng, cột, phép tính và khoảng thời gian để executor kiểm tra.
