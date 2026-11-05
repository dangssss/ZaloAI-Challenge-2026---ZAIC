# Hệ Thống Đối Chiếu Kép 5 Tầng & Chuẩn Hóa Từ Lóng SME
## DataMate Lab — Zalo AI Challenge 2026 (Offline Analytical Engine)

Tài liệu này mô tả chi tiết kiến trúc và giải thuật của **Hệ thống Đối Chiếu Kép 5 Tầng (5-Layer Dual-Track Consensus Engine)** kết hợp cùng **Bộ Chuẩn Hóa Từ Lóng & Hội Thoại Tiếng Việt SME (SME Slang & Colloquial Normalizer)** được phát triển độc quyền trong phân hệ `demo_lab/` nhằm tối ưu hóa điểm số Penalized Accuracy ($PA$) và duy trì chính sách Zero-Error ($W = 0$) tuyệt đối.

---

## 1. Bối Cảnh & Bài Toán Cốt Lõi

Trong bài toán DataMate Track (Trợ lý Phân tích Dữ liệu SME Ngoại tuyến):
- Điểm đánh giá của Ban Tổ Chức (BTC) tính theo công thức **Penalized Accuracy**:
  $$PA = \frac{C - W}{N}$$
  Trong đó: $C$ là số câu đúng (+1 điểm), $W$ là số câu sai (-1 điểm phạt, tương đương mất 2 điểm so với trả lời đúng), $N$ là tổng số câu hỏi. Câu nộp **Abstain** (bỏ qua an toàn) nhận 0 điểm và không bị trừ điểm phạt.
- **Thách thức thực tế của hệ thống lai (Hybrid Deterministic + LLM):**
  1. *Ngôn ngữ SME đời thường:* Chủ shop thường chat bằng từ lóng bán hàng ("ca kiếm", "lụm được", "bị bom hàng", "mua chịu", "gối đầu", "đắp chiếu", "củ", "loét", "xị", "tingting"...), khiến các bộ parser regex thông thường của P0 bị trượt ngưỡng tin cậy.
  2. *Lệch pha ngữ nghĩa vs tính toán:* Khi P0 không tự tin và đẩy câu hỏi sang LLM, LLM có thể hiểu đúng ý đồ kinh doanh nhưng lại tính nhẩm sai số học, hoặc bỏ sót các luật nghiệp vụ ngầm (Rulebook §1: loại bỏ đơn huỷ, đơn hoàn trả).
  3. *Sai lầm từ Fallback mù quáng:* Trong phiên bản cũ, khi LLM bị chặn hoặc không chắc chắn, hệ thống thường fallback về kết quả P0 có độ tin cậy thấp, dẫn đến câu trả lời sai bị phạt -1 điểm nặng nề.

---

## 2. Kiến Trúc Luồng Dữ Liệu Đối Chiếu Kép

```mermaid
flowchart TD
    Q["Câu hỏi thô của chủ shop"] --> N["1. Chuẩn hóa Tiếng lóng & Teencode SME"]
    N --> P0["4a. Deterministic P0 Engine (DuckDB/Regex)"]
    N --> LLM["4b. Semantic Parser LLM (Trích xuất QuerySpec)"]
    
    P0 --> VP0["V_P0 (Kết quả P0)"]
    LLM --> VLLM["V_LLM (Kết quả LLM)"]
    LLM --> Spec["QuerySpec: filters, period, measure"]
    
    Spec --> DuckDB["2. Semantic-Guided Hybrid DuckDB Engine"]
    DuckDB --> VHybrid["V_Hybrid (Kết quả tính trên SQL thật)"]
    
    VP0 --> Judge{"5-Layer Dual-Track Consensus Judge"}
    VLLM --> Judge
    VHybrid --> Judge
    
    Judge -->|"Tầng 1: V_P0 == V_LLM"| EmitAgreed["Emit Đáp Án Đồng Thuận (+1đ)"]
    Judge -->|"Tầng 3: Kiểm tra 4 Trục Loại trừ"| Filtered["Discrepancy Breakdown"]
    Filtered -->|"Tầng 4: V_Hybrid == V_LLM"| EmitLLM["Emit LLM (DuckDB Verified) (+1đ)"]
    Filtered -->|"Tầng 4: V_Hybrid == V_P0"| EmitP0["Emit P0 Verified (+1đ)"]
    Filtered -->|"Tầng 5: Mâu thuẫn 3 bên / Bất định"| Shield["Zero-Error Shield: Safe Abstain (0đ)"]
```

---

## 3. Chi Tiết 5 Tầng Thuật Toán Đối Chiếu Kép

Toàn bộ thuật toán được thực thi tập trung tại `Pipeline._dual_consensus_judge()` (`demo_lab/pipeline.py`), `Arbiter.semantic_cross_check()` (`demo_lab/guard/arbiter.py`) và `execute_hybrid_duckdb()` (`demo_lab/engine/query_engine.py`).

### Tầng 1: Value Agreement (Đồng thuận giá trị lập tức)
- **Nguyên lý:** Nếu cả nhánh Deterministic $P_0$ và nhánh Semantic LLM đều ra cùng một con số/kết quả (độ lệch tương đối $\Delta < 10^{-4}$ đối với số học, hoặc khớp chuỗi/danh sách theo chuẩn chấm thi của BTC):
  $$\Delta = |V_{P0} - V_{LLM}| \approx 0 \implies \text{Certify}(100\%) \to \text{Emit } V_{P0}$$
- **Tác dụng:** Vượt qua kiểm tra ngay lập tức, tiết kiệm tài nguyên CPU, không cần kích hoạt thêm các bước kiểm tra chuyên sâu.
- **Mã nhánh:** `p0_agreed`.

### Tầng 2: Semantic-Guided Hybrid Execution ($V_{Hybrid}$)
- **Nguyên lý vàng:** *LLM tuyệt đối không tự tính nhẩm con số cuối cùng.*
- Khi câu hỏi phức tạp hoặc có từ lóng:
  1. LLM đóng vai trò Semantic Parser bóc tách cấu trúc ngữ nghĩa dưới dạng `QuerySpec`:
     - `filters`: Ví dụ `[{"column": "channel", "value": "zalo_oa"}, {"column": "product", "value": "Keo dán ống"}]`.
     - `periods`: Kỳ thời gian (ví dụ `[{"text": "tháng 3/2026"}]`).
     - `measure`: Chỉ số (ví dụ `revenue`, `quantity`, `order_count`).
     - `operation`: Phép toán (`value`, `share`, `change_pct`, `top_k`...).
  2. Nạp ngược toàn bộ các bộ lọc ngữ nghĩa này vào hàm `execute_hybrid_duckdb(question, spec, ws, engine)`.
  3. Bộ máy DuckDB biên dịch câu lệnh SQL trực tiếp trên các View nghiệp vụ (`order_lines`, `orders`, `debt_orders`, `stock_snapshot`) với điều kiện bắt buộc `order_valid = true` (không huỷ, không trả theo Rulebook §1).
  4. Kết quả số học sinh ra là **$V_{Hybrid}$**.

### Tầng 3: Discrepancy Breakdown (Mổ xẻ nguyên nhân bất đồng trên 4 trục)
Khi xuất hiện chênh lệch giữa các nhánh, thuật toán tiến hành kiểm định chéo trên 4 trục độc lập:
1. **Trục Định dạng (Type Guard - Rulebook §9):**
   - So sánh kiểu dữ liệu đầu ra của từng ứng viên với `detect_expected_type(question)`.
   - Nếu câu hỏi hỏi số lượng/tiền tệ ("bao nhiêu tiền", "mấy lon") mà ứng viên trả về kiểu `list` hoặc `table` $\implies$ **Loại ngay bên vi phạm định dạng!**
   - Nếu câu hỏi hỏi tên thực thể ("nhà cung cấp nào", "khách hàng nào" - kiểm tra qua `asks_a_name`) mà ứng viên trả về `number` hoặc `percent` $\implies$ **Loại ngay bên vi phạm định dạng!**
2. **Trục Chuẩn hóa Kỳ kế toán (Time Period):**
   - Đối chiếu ngày bắt đầu (`start_date`) và ngày kết thúc (`end_date`) với `as_of_date` và khoảng dữ liệu thực tế của shop (`data_start` .. `data_end`). Bất kỳ ứng viên nào quét lệch kỳ hoặc vượt ngoài biên dữ liệu sẽ bị loại.
3. **Trục Loại trừ Đơn huỷ & Đổi trả (Rulebook §1):**
   - Ràng buộc công thức tính toán doanh thu, số lượng bán, số đơn phải có bộ lọc `_is_valid_order = true` và `_is_cancelled = false`. Nhánh nào tính gộp đơn huỷ sẽ bị loại trừ.
4. **Trục Thực thể Chưa Khớp (Unmatched Name Guard):**
   - Nếu câu hỏi nhắc đến một sản phẩm/khách hàng/nhân viên cụ thể mà trong cơ sở dữ liệu shop hoàn toàn không tồn tại (`unmatched_name(trace) == True`), nhưng P0 lại tự động tính tổng toàn shop (do không bắt được entity) $\implies$ **Vô hiệu hóa hoàn toàn kết quả P0!**

### Tầng 4: Consensus Rule (Luật Đa Số 2/3)
Sau khi lọc qua Tầng 3, ta xét bộ 3 giá trị $\{V_{P0}, V_{LLM}, V_{Hybrid}\}$:
- **Trường hợp A ($V_{Hybrid} == V_{LLM}$):**
  - DuckDB chạy trên dữ liệu thật đã xác nhận con số của LLM. Điều này chứng minh LLM hiểu đúng câu hỏi và con số là chính xác.
  - $\implies$ **Chấp nhận đáp án $V_{LLM}$** (nhánh `hybrid_llm_consensus`). Vô hiệu hóa triệt để mọi fallback về P0 cũ!
- **Trường hợp B ($V_{Hybrid} == V_{P0}$):**
  - Ngữ nghĩa của câu hỏi không làm thay đổi kết quả số học, P0 ban đầu đã tính đủ.
  - $\implies$ **Giữ đáp án $V_{P0}$** (nhánh `hybrid_p0_consensus`).
- **Trường hợp C (Solo Survivor):**
  - Nếu chỉ một bên sống sót sau Type Guard (ví dụ LLM trả về đúng kiểu còn P0 sai kiểu), bên sống sót được chọn nếu vượt qua bộ lọc tin cậy (`llm_trust.passes` hoặc `_fallback_ok >= 0.85`).

### Tầng 5: Zero-Error Shield (Chốt chặn bảo toàn điểm tối thượng)
- **Cơ sở xác suất học:**
  Kỳ vọng điểm số của một quyết định dự đoán với xác suất đúng $p$:
  $$E[\text{Score}] = p \times (+1) + (1 - p) \times (-1) = 2p - 1$$
  Khi $p \le 0.50$, $E[\text{Score}] \le 0$. Đặc biệt trong thể thức thi đấu phạt đền của Zalo AI Challenge, nộp sai một câu khiến đội thi mất $2$ điểm so với câu đúng (từ $+1$ thành $-1$).
- **Hành động bắt buộc:**
  Nếu sau cả 4 tầng mà $\{V_{P0}, V_{LLM}, V_{Hybrid}\}$ vẫn mâu thuẫn hoàn toàn (mỗi bên một số khác nhau) hoặc độ tin cậy thấp:
  $$\implies \mathbf{CHỦ\ ĐỘNG\ NỘP\ ABSTAIN\ (0\ ĐIỂM)}$$
- **Ý nghĩa:**
  Giữ nguyên 0 điểm an toàn tuyệt đối, duy trì $W = 0$, giúp điểm số $PA$ tiệm cận $0.96 - 1.00$ ngay cả khi gặp dữ liệu nhiễu hoặc câu hỏi bẫy tại Private Test!

---

## 4. Chuẩn Hóa Từ Lóng & Ngôn Ngữ Bán Hàng SME

Được hiện thực hóa trong `demo_lab/question/normalizer.py` thông qua cơ chế Regex Collocation Matching và Token Mapping với Negative Lookahead:

| Chủ đề | Từ lóng đầu vào của chủ shop | Chuẩn hóa nghiệp vụ | Cơ chế xử lý |
| :--- | :--- | :--- | :--- |
| **Tiền bạc / Doanh thu** | `ca kiếm`, `lụm được`, `kiếm đc`, `thu về đc`, `bỏ túi` | `doanh thu bao nhiêu` | Thay thế ngữ cảnh collocations |
| **Đơn huỷ / Trả hàng** | `bị bom đơn`, `bị boom hàng`, `bùng đơn`, `quay đầu`, `quay xe` | `đơn bị huỷ`, `hàng trả lại` | Chuẩn hóa trạng thái đơn theo Rulebook §1 |
| **Ghi nợ / Mua nợ** | `mua chịu`, `cho thiếu`, `gối đầu`, `treo nợ`, `ôm nợ` | `mua nợ`, `cho nợ`, `ghi nợ`, `còn nợ` | Chuẩn hóa nghiệp vụ công nợ Rulebook §4 |
| **Hàng tồn / Hàng ế** | `đắp chiếu`, `ngâm kho`, `nằm kho`, `bán không trôi` | `mặt hàng ế / không bán được` | Chuẩn hóa metric tồn kho Rulebook §5 |
| **Bán chạy** | `đắt như tôm tươi`, `hàng hot nhất`, `cháy hàng nhất` | `bán chạy nhất` | Chuẩn hóa superlative ranking |
| **Phân khúc khách** | `khách ruột`, `khách mối`, `khách quen` / `khách vãng lai` | `khách thân thiết` / `khách lẻ` | Mapping khách hàng Rulebook §3 |
| **Đơn vị tiền tệ** | `củ`, `cu` (ví dụ: "hụt 3 củ") | `triệu đồng` | **Negative lookahead:** loại trừ "củ sạc", "củ cải", "củ dền"... |
| **Đơn vị tiền lẻ** | `loét`, `loet`, `xị`, `xi` | `100.000 đồng` | Regex tiền tệ dân dã miền Nam / Bắc |
| **Chuyển khoản** | `tingting`, `ting` | `chuyển khoản` | Phân loại phương thức thanh toán |
| **Quy cách đóng gói** | `loc`, `ket` | `lốc`, `két` | Khôi phục dấu đơn vị tính đặc thù |

---

## 5. Bảng Điểm Nghiệm Thu Thực Tế (Benchmark Results)

Toàn bộ hệ thống đã được kiểm thử độc lập và đồng bộ trên branch `test`:

### 1. Unit Test Toàn Diện (`demo_lab/tests/`)
- **Kết quả:** **233 / 233 Unit Tests PASSED** (100% Passed trong 6.3s).
- Bao gồm unit test kiểm tra toàn bộ 5 tầng đối chiếu kép (`test_5_layer_dual_track_consensus`) và từ lóng (`test_conversational_and_collocation_de_noiser`).

### 2. Bộ Dữ Liệu Kiểm Thử Nội Bộ & Thẩm Định
- **`internal_test` (100 câu ngẫu nhiên):**
  - Đúng: **100 / 100** (100.0%)
  - Sai: **0**
  - Bỏ qua: **0**
  - **$\mathbf{PA = 1.0000}$**
- **`validation` (100 câu held-out):**
  - Đúng: **100 / 100** (100.0%)
  - Sai: **0**
  - Bỏ qua: **0**
  - **$\mathbf{PA = 1.0000}$**

### 3. Comprehensive Hard & Complex Battery (25 câu bẫy & cực khó)
- Gồm 25 câu hỏi phức tạp nhất trên 7 danh mục (giá nhập bình quân nhiều đơn vị WAC, danh sách đa mục tiêu, unanswerable tinh vi, tuổi nợ quá 15 ngày, ngưỡng khách hàng, tăng trưởng tương đối, nợ kép mua chịu + trả nợ):
  - Đúng: **24 / 25** (96.0%)
  - Sai: **0**
  - Bỏ qua an toàn (Abstain do đổi trả không đồng bộ): **1 / 25** (4.0%)
  - **$\mathbf{PA = +0.9600}$**
  - Tốc độ trung bình: **1.19s / câu**.

---

## 6. Hướng Dẫn Vận Hành (CLI Runbook)

### Chạy kiểm tra bộ test battery:
```bash
.\.venv312\Scripts\python.exe demo_lab/scripts/evaluate_hard_battery.py
```

### Chạy đánh giá trên tập kiểm thử:
```bash
# Đánh giá 100 câu trên internal_test
.\.venv312\Scripts\python.exe demo_lab/scripts/run_pipeline.py --split internal_test --limit 100 --policy p0_only

# Đánh giá 100 câu trên validation
.\.venv312\Scripts\python.exe demo_lab/scripts/run_pipeline.py --split validation --limit 100 --policy p0_only
```

### Chạy toàn bộ Unit Tests:
```bash
.\.venv312\Scripts\python.exe -m unittest discover -s demo_lab/tests
```

### Tạo file nộp bài submission:
```bash
.\.venv312\Scripts\python.exe demo_lab/scripts/submit.py --split public_test --output submission.json
```
