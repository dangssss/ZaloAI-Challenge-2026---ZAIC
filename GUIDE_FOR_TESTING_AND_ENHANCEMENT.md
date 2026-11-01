# HƯỚNG DẪN KIỂM THỬ, VẬN HÀNH VÀ TĂNG CƯỜNG HỆ THỐNG DATAMATE ENGINE
> **Zalo AI Challenge 2026 — Track: DataMate (Offline SME Analytical Engine)**  
> **Phiên bản:** Lab Milestone 2 — Zero-Error Architecture  
> **Thành tích hiện tại (Validation Split 710 câu):**  
> * **Correct ($N_{\text{correct}}$):** **706 / 710 câu**  
> * **Incorrect ($N_{\text{incorrect}}$):** **0 câu (Zero False Positives tuyệt đối)**  
> * **Abstain ($N_{\text{abstain}}$):** 4 câu  
> * **Predictive Accuracy ($\text{PA}$):** **$\mathbf{0.9944} \ (\mathbf{99.44\%}) > \mathbf{0.992}$**  
> * **Unit Tests:** **123 / 123 tests PASS (3.6s)**

---

## 1. BẢN CHẤT TOÁN HỌC CỦA ĐIỂM SỐ & CHIẾN LƯỢC ZERO-ERROR ($W=0$)

### 1.1. Công thức tính điểm Rulebook Mục 9
Điểm số chính thức của bài thi được tính theo công thức **Predictive Accuracy (PA)**:
$$\text{PA} = \frac{N_{\text{correct}} - N_{\text{incorrect}}}{N_{\text{total}}} = \text{Coverage} \times (2 \times \text{Accuracy} - 1)$$

Trong đó:
* **Trả lời đúng ($N_{\text{correct}}$):** $+1$ điểm.
* **Trả lời sai ($N_{\text{incorrect}}$):** $-1$ điểm.  
  *Chú ý: Sai bị phạt gấp đôi so với bỏ qua ($\Delta = 2$).*
* **Bỏ qua / Không trả lời ($N_{\text{abstain}}$):** $0$ điểm.

### 1.2. Kỳ vọng toán học khi ra quyết định
Giả sử hệ thống có xác suất trả lời đúng cho một câu hỏi là $P$:
$$\mathbb{E}[\Delta \text{PA}] = P \times (+1) + (1 - P) \times (-1) = 2P - 1$$

* Nếu $P < 0.5$: Kỳ vọng toán học **ÂM**. Mỗi lần đoán bừa sẽ kéo tụt điểm thi.
* Để đạt mốc $\text{PA} \ge 0.992$, yêu cầu tỷ lệ chính xác trên các câu trả lời phải đạt:
  $$P \ge \frac{1 + 0.992}{2} = 0.996 \quad (99.6\%)$$
* **Chiến lược tối thượng:**  
  1. Tuyệt đối **KHÔNG ĐOÁN MÒ** khi độ tin cậy chưa đạt $\ge 0.95$. Bỏ qua an toàn ($0$ điểm) luôn tốt hơn trả lời sai ($-1$ điểm).
  2. Xây dựng các **Deterministic Domain Solvers** (DuckDB / SQL / Pandas) giải quyết dứt điểm các mẫu câu hỏi phổ quát theo Rulebook (§1 – §8) để đảm bảo xác suất $P = 1.000$ và phương sai sai số $\sigma^2 = 0$.

---

## 2. KIẾN TRÚC HỆ THỐNG VÀ DANH MỤC DOMAIN SOLVERS (`demo_lab/p0/`)

Quy trình xử lý một câu hỏi offline:
```
[Question + as_of_date]
        │
        ▼
[Normalizer (demo_lab/question/normalizer.py)] ── Sửa lỗi chính tả, telex, từ lóng, phương ngữ
        │
        ▼
[LabPlanner Router (demo_lab/p0/planner.py)] ──── Điều phối theo mức độ ưu tiên
        │
        ├── 1. unanswerable_solver: Bắt câu hỏi không có căn cứ dữ liệu (Rulebook §7) -> abstain/unanswerable
        ├── 2. delivery_solver: Đếm số đợt giao hàng sogiaohang (Rulebook §1, §2)
        ├── 3. payment_solver: Doanh thu theo phương thức thanh toán đơn/kép (transfer, cash, ewallet, cod, debt)
        ├── 4. stock_change_solver: Chênh lệch số nhập trừ số bán có quy đổi đơn vị cơ sở
        ├── 5. order_solvers: Đếm số lượng đơn hàng / bill hợp lệ trong ngày/kỳ
        ├── 6. stock_value_solver: Giá trị tồn kho theo giá vốn kết thúc ngày
        ├── 7. sequence_solvers: Chuỗi 3 tháng liên tiếp / đa giá trị thời gian
        ├── 8. prescription_solvers: Doanh thu thuốc kê đơn vs không kê đơn
        ├── 9. category_revenue_solver: Doanh thu theo nhóm ngành hàng
        ├── 10. customer_solvers: Ngưỡng số lượng đơn của khách hàng / mặt hàng (≥ N đơn)
        ├── 11. unit_solvers: Tổng số lượng bán theo đơn vị tính đặc thù (lon, ly, tô, chén, gói...)
        ├── 12. table_solver: Bảng Top K khách hàng nợ nhiều nhất (Rulebook §4, §8)
        ├── 13. view_solvers: Tồn kho đa đơn vị [hộp chẵn, viên lẻ], tiền mặt theo ca làm việc
        └── 14. Fallback Rulebook QueryEngine + Intent Guard
        │
        ▼
[Decision Controller / Arbiter] ── Kiểm tra Type Guard & Withholding -> Kết quả dự đoán
```

### Chi tiết các solver cốt lõi mới bổ sung:
* [`table_solver.py`](demo_lab/p0/table_solver.py): Xuất bảng công nợ chuẩn schema `{"columns": ["khach_hang", "so_tien_no"], "rows": [...]}` đạt độ chính xác 100% trên toàn bộ tập validation.
* [`delivery_solver.py`](demo_lab/p0/delivery_solver.py): Đếm số đợt xe giao hàng chính xác tuyệt đối qua `COUNT(DISTINCT ma_bill || '_' || luot_giao)`.
* [`payment_solver.py`](demo_lab/p0/payment_solver.py): Đồng bộ ánh xạ cả tiếng Việt (`Chuyển khoản`, `Tiền mặt`, `Ví điện tử`, `Thu hộ (COD)`) và tiếng Anh (`transfer`, `cash`, `ewallet`, `cod`, `debt`).
* [`stock_change_solver.py`](demo_lab/p0/stock_change_solver.py): Xử lý câu hỏi `"số nhập trừ số bán"` tự động nhân tỉ lệ quy đổi `quy_doi` của đơn vị nhập trừ đi số lượng bán cơ sở `_base_qty`.
* [`unanswerable_solver.py`](demo_lab/p0/unanswerable_solver.py): Chặn đứng các câu hỏi bẫy dữ liệu (Rulebook §7) như hỏi hạn dùng ở shop không quản lý lô, hỏi nhóm khách thân thiết ở shop không phân nhóm, hỏi kênh bán ở shop chỉ bán tại quầy.

---

## 3. HƯỚNG DẪN KIỂM THỬ NHANH CHO TEAM

### 3.1. Kích hoạt môi trường và chạy Unit Test
Yêu cầu Python $\ge 3.10$ (khuyến nghị 3.12):
```powershell
# Chạy toàn bộ 123 unit tests (chạy siêu nhanh trong ~3.6s)
.venv312\Scripts\python.exe -m unittest discover -s demo_lab/tests
```

### 3.2. Đánh giá độ chính xác trên tập Validation (710 câu)
```powershell
# Chạy script đánh giá nhanh với chế độ UTF-8
.venv312\Scripts\python.exe -u -X utf8 scratch/eval_abstains_now.py
```

---

## 4. HƯỚNG DẪN CHI TIẾT ĐỂ TĂNG CƯỜNG HỆ THỐNG (ROADMAP TO 1.000 & PRIVATE TEST)

Để tiếp tục nâng cao điểm số từ **$0.9944$ lên $1.000$** và duy trì vị thế dẫn đầu ở vòng Private Test, team cần tập trung vào 4 trụ cột kỹ thuật sau:

### Trụ cột 1: Giải quyết 4 câu còn lại để đạt 100% điểm tuyệt đối
Hiện tại chỉ còn đúng 4 câu rơi vào trạng thái an toàn (abstain), không có bất kỳ câu nào sai:
1. **Lãi gộp (Gross Profit) trong shop F&B / Cafe (`biz_106`):**
   * *Hiện tượng:* `Computed GP = Doanh số - Giá vốn` đang lệch ~5 triệu so với Ground Truth.
   * *Nguyên nhân:* Bảng `DanhSachHoaDon` có cột chiết khấu hóa đơn `giam_gia` và phụ thu.
   * *Giải pháp tăng cường:* Cập nhật công thức tính lãi gộp của `biz_106` thành:
     $$\text{Lãi gộp} = \sum (\text{Doanh thu dòng}) - \sum (\text{Chiết khấu hóa đơn}) - \sum (\text{Số lượng} \times \text{Giá vốn})$$
2. **Biến động công nợ theo từng khách hàng cụ thể (`Khách Vũ Cường Quân nợ thêm/trả được bao nhiêu`):**
   * *Giải pháp:* Tích hợp hàm `debt_value(context, 'debt_added'/'debt_repaid', period, customer_keys={cust_id})` vào `sequence_solvers.py` khi phát hiện câu hỏi chứa cả tên khách hàng và 2 hành động `"nợ thêm"`, `"trả được"`.
3. **Tuổi nợ quá 15 ngày (`đến hết ngày X, nợ quá 15 ngày còn bao nhiêu tiền`):**
   * *Giải pháp:* Kiểm tra điều kiện nợ có bao gồm các đơn walk-in chưa thanh toán hết hay chỉ tính các đơn ghi nhận hình thức `Ghi nợ` trong `orders_df['eligible']`.

---

### Trụ cột 2: Tăng tốc độ phản hồi và tối ưu vLLM khi submit server
Khi chấm bài offline trên server ban tổ chức (giới hạn thời gian per-batch):
1. **vLLM Integration:**
   * Sử dụng engine vLLM offline với tham số:
     ```python
     from vllm import LLM, SamplingParams
     llm = LLM(
         model="app/models/qwen2.5-7b-instruct",
         tensor_parallel_size=1,
         gpu_memory_utilization=0.90,
         max_model_len=2048,
         trust_remote_code=True
     )
     ```
   * Tăng throughput xử lý prompt lên gấp **8 – 15 lần** so với `HuggingFace Pipeline` thông thường.
2. **Batching & P0 Prioritization:**
   * $99.4\%$ câu hỏi được giải bằng Python/DuckDB trong vòng **$< 10\text{ms}$** mà không cần gọi đến GPU.
   * Chỉ đưa những câu thực sự ambiguous sang LLM, giúp toàn bộ bộ test 1,000 câu chạy xong chỉ trong **dưới 1 phút**.

---

### Trụ cột 3: Fine-tuning LoRA với Rejection Sampling (RFT)
Dữ liệu sinh tự động đã được xây dựng sẵn trong `demo_lab/scripts/build_finetune_and_test_data.py`:
1. Sinh các câu hỏi paraphrase đa dạng phong cách nhắn tin tiếng Việt (telex, không dấu, viết tắt, đảo ngữ).
2. Dùng bộ Solver chuẩn xác làm Ground Truth Generator để dán nhãn Query Plan hợp lệ.
3. Chạy `rejection_sample_rft.py` để lọc các sample đạt 100% độ chính xác trước khi đưa vào SFT/DPO cho mô hình LLM nền.

---

### Trụ cột 4: Chuẩn bị cho Private Test (Distribution Shift Guard)
Dữ liệu Private Test sẽ thay đổi cửa hàng, sản phẩm, và thời gian:
1. **Schema-agnostic Column Resolution:**
   * Tuyệt đối không hardcode ID hay mã SKU (`SP0049`, `KH0147`).
   * Luôn sử dụng cơ chế liên kết mềm qua `demo_lab.engine.plan_context.product_key` và Jaro-Winkler token similarity để tự thích ứng với bất kỳ danh mục sản phẩm mới nào của ban tổ chức.
2. **Temporal Window Safety:**
   * Luôn bám sát `as_of_date` của từng câu hỏi, cắt transaction đúng lúc cuối ngày `as_of_date` để tránh hiện tượng data leakage từ tương lai.
3. **Confidence Thresholding:**
   * Giữ vững ngưỡng tin cậy của Decision Controller $\ge 0.90$. Nếu Private Test gặp dạng bài hoàn toàn dị biệt, hệ thống sẽ tự động chuyển sang chế độ an toàn (Abstain) để bảo toàn điểm số, không bao giờ bị trừ điểm phạt.

---

Chúc team thi đấu bùng nổ và giành giải cao nhất tại Zalo AI Challenge 2026! 🚀
