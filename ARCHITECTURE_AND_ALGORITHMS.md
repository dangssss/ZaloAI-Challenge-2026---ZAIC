# Kiến Trúc Hệ Thống & Toàn Bộ Thuật Toán Phân Tích Dữ Liệu SME
> **Zalo AI Challenge 2026 - DataMate Track**  
> *Tài liệu kỹ thuật chuyên sâu dành cho đội ngũ phát triển và hội đồng chuyên môn.*

---

## 📑 Mục Lục
1. [Hàm Mục Tiêu & Nguyên Lý Bất Biến (Deterministic Invariant)](#1-hàm-mục-tiêu--nguyên-lý-bất-biến)
2. [Sơ Đồ Kiến Trúc Toàn Cảnh (End-to-End Architecture)](#2-sơ-đồ-kiến-trúc-toàn-cảnh)
3. [Mô Hình Dữ Liệu Hợp Nhất (Unified Virtual Schema in DuckDB)](#3-mô-hình-dữ-liệu-hợp-nhất)
4. [Ánh Xạ Chuẩn Xác Với Rulebook Cuộc Thi (Sections 1-7)](#4-ánh-xạ-chuẩn-xác-với-rulebook-cuộc-thi)
5. [Chi Tiết 11 Thuật Toán Cốt Lõi (Core Algorithms)](#5-chi-tiết-11-thuật-toán-cốt-lõi)
   - [Thuật Toán 1: Chuẩn Hóa Số Liệu & Tiền Tệ Viết Tắt Tiếng Việt](#thuật-toán-1-chuẩn-hóa-số-liệu--tiền-tệ-viết-tắt-tiếng-việt)
   - [Thuật Toán 2: Khử Nhập Nhằng Ngày Tháng Excel & Tối Đa Hóa Phương Sai Giờ](#thuật-toán-2-khử-nhập-nhằng-ngày-tháng-excel--tối-đa-hóa-phương-sai-giờ)
   - [Thuật Toán 3: Chuẩn Hóa Thời Gian Ngữ Nghĩa, Phân Ca & Lịch Âm Tết](#thuật-toán-3-chuẩn-hóa-thời-gian-ngữ-nghĩa-phân-ca--lịch-âm-tết)
   - [Thuật Toán 4: Chuẩn Hóa Trạng Thái & Ghi Nhận Doanh Thu Nghiêm Ngặt](#thuật-toán-4-chuẩn-hóa-trạng-thái--ghi-nhận-doanh-thu-nghiêm-ngặt)
   - [Thuật Toán 5: Đối Soát Công Nợ Đa Nguồn (Loại Trừ COD & Sàn TMĐT)](#thuật-toán-5-đối-soát-công-nợ-đa-nguồn)
   - [Thuật Toán 6: Gán Quyền & Xếp Hạng Hiệu Suất Nhân Viên Bán Hàng](#thuật-toán-6-gán-quyền--xếp-hạng-hiệu-suất-nhân-viên-bán-hàng)
   - [Thuật Toán 7: Đếm Ngưỡng Doanh Thu Theo Đơn & Theo Ngày (GROUP BY HAVING)](#thuật-toán-7-đếm-ngưỡng-doanh-thu-theo-đơn--theo-ngày)
   - [Thuật Toán 8: Giá Nhập Bình Quân Gia Quyền & Khớp Tên Hàng Mờ](#thuật-toán-8-giá-nhập-bình-quân-gia-quyền--khớp-tên-hàng-mờ)
   - [Thuật Toán 9: Bộ Giải Quyết Riêng Cho Ngành Dọc (Cà Phê, Nhà Thuốc, VLXD)](#thuật-toán-9-bộ-giải-quyết-riêng-cho-ngành-dọc)
   - [Thuật Toán 10: Cơ Chế Kiểm Định DPC & Bộ Điều Khiển Từ Chối (Abstain Governor)](#thuật-toán-10-cơ-chế-kiểm-định-dpc--bộ-điều-khiển-từ-chối)
   - [Thuật Toán 11: Fine-Tuning Qwen2.5 Làm Structured JSON Query Router](#thuật-toán-11-fine-tuning-qwen25-làm-structured-json-query-router)
6. [Hướng Dẫn Đóng Góp & Phát Triển (Team Contribution Guide)](#6-hướng-dẫn-đóng-góp--phát-triển)

---

## 1. Hàm Mục Tiêu & Nguyên Lý Bất Biến

### 1.1 Thách thức toán học của Penalized Accuracy (PA)
Độ đo đánh giá của bài toán:
$$\text{PA} = \frac{N_{\text{correct}} - N_{\text{incorrect}}}{N_{\text{total}}}$$
- **Đúng**: $+1.0$ điểm
- **Sai**: $-1.0$ điểm
- **Abstain (Không trả lời được)**: $0.0$ điểm

> [!WARNING]
> **Hệ quả của hàm mục tiêu:** Kỳ vọng điểm số của việc dự đoán ngẫu nhiên hoặc đoán mò với xác suất tin cậy $p < 0.5$ luôn luôn là số âm:
> $$\mathbb{E}[\text{Score}] = p \times (+1) + (1 - p) \times (-1) = 2p - 1 < 0 \quad (\forall p < 0.5)$$
> Vì vậy, một câu trả lời sai sẽ triệt tiêu hoàn toàn một câu trả lời đúng. Chiến lược tối ưu bắt buộc phải là: **"Tuyệt đối chính xác ở các câu giải được, và chủ động từ chối (Abstain) khi dữ liệu thiếu hoặc mơ hồ."**

### 1.2 Nguyên lý Bất biến (Deterministic Invariant)
1. **LLM tuyệt đối không sinh số học trực tiếp:** Không bao giờ prompt LLM tính nhẩm tổng doanh thu, lợi nhuận hay số lượng. Mọi phép toán bắt buộc phải do DuckDB hoặc Pandas Vectorized Engine tính toán.
2. **Kiến trúc 2 tầng (Hybrid Two-Stage):**
   - **Tầng Hiểu Ngữ Nghĩa (Semantic Parsing):** Phân tích câu hỏi, trích xuất thực thể, xác định thời gian (`TimeScope`), kênh bán, trạng thái đơn và sinh Query Plan.
   - **Tầng Thực Thi Xác Định (Deterministic Execution):** Chạy SQL trên DuckDB in-memory với dữ liệu đã được làm sạch và chuẩn hóa.
3. **Bộ Kiểm Định Độc Lập (Dual-Perspective Sanity Guard):** Mọi kết quả trước khi đưa vào submission phải vượt qua các rào kiểm tra kiểu dữ liệu, biên giá trị logic, và kiểm tra phạm vi thời gian dữ liệu.

---

## 2. Sơ Đồ Kiến Trúc Toàn Cảnh

```mermaid
flowchart TD
    subgraph S1["Phase 1: Ingestion & Normalization"]
        RawFiles["Raw SME Files<br/>(.sqlite, .xlsx, .csv)"] --> IngestEngine["Ingestion Engine<br/>(app/ingestion.py)"]
        IngestEngine --> NormNum["parse_numeric()<br/>(1tr190 -> 1,190,000)"]
        IngestEngine --> NormDate["parse_date_str()<br/>(Excel serial 45658 -> 2025-01-01)"]
        IngestEngine --> VarHour["Hour Variance Selection<br/>(Chọn cột có giờ chi tiết > 1 unique)"]
        IngestEngine --> StatusMap["Canonical Status Map<br/>(Huỷ đơn, Trả hàng, Hoàn thành)"]
        NormNum & NormDate & VarHour & StatusMap --> DuckDBSchema[("DuckDB In-Memory<br/>Virtual Views: sales, purchase, debt, inventory")]
    end

    subgraph S2["Phase 2: Semantic Intent & Temporal Routing"]
        UserQ["User Question (Tiếng Việt SME)"] --> TempEng["Temporal Engine (app/temporal.py)<br/>(as_of_date, ca sáng/chiều, MTD, YoY, Tết)"]
        UserQ --> PlanRouter{"Planner & Intent Router (app/planner.py)"}
        TempEng --> PlanRouter
        
        PlanRouter -->|"Câu hỏi ngoài phạm vi dữ liệu"| AbstainAction["Abstain Governor<br/>type: unanswerable (0 điểm)"]
        PlanRouter -->|"Pattern khớp nghiệp vụ SME"| DomainSolvers["Domain Solvers (P0)<br/>(Staff, Debt, Threshold, Unit Qty, Growth)"]
        PlanRouter -->|"Ý định phức tạp / Long-tail"| LLMRouters["LoRA Qwen2.5-1.5B (P1)<br/>(JSON Query Plan Generator)"]
    end

    subgraph S3["Phase 3: Deterministic Query Execution"]
        DomainSolvers -->|"Verified SQL / Pandas Plan"| ExecDuckDB["DuckDB Execution Engine"]
        LLMRouters -->|"Structured JSON Plan"| ExecDuckDB
        DuckDBSchema -.-> ExecDuckDB
        ExecDuckDB --> RawVal["Computed Analytical Result"]
    end

    subgraph S4["Phase 4: Sanity Guard & Output Submission"]
        RawVal --> GuardVerifier["DPC Verifier & Sanity Guard (app/verifier.py)<br/>(Check expected_type, percent 0-100, non-negative)"]
        GuardVerifier -->|"Fail Sanity"| AbstainAction
        GuardVerifier -->|"Pass Sanity"| Formatter["Output Formatter (app/output.py)"]
        AbstainAction --> Formatter
        Formatter --> OutputLine["submission.jsonl<br/>{id, type, answer}"]
    end
```

---

## 3. Mô Hình Dữ Liệu Hợp Nhất (Unified Virtual Schema)

Toàn bộ dữ liệu từ 3 định dạng khác nhau (`.sqlite`, `.xlsx`, `.csv`) được nạp và chuẩn hóa thành 4 Virtual Views trong DuckDB:

```mermaid
erDiagram
    SALES {
        string _order_id PK "Mã đơn hàng chuẩn"
        string _order_date "Ngày đặt đơn (YYYY-MM-DD)"
        float _order_hour "Giờ tạo đơn (0.0 - 23.99)"
        string _product_name "Tên mặt hàng chuẩn"
        string _product_code "Mã sản phẩm"
        float _qty "Số lượng bán (đã quy đổi đơn vị cơ bản)"
        float _price "Đơn giá niêm yết"
        float _amount "Thành tiền dòng hàng (đã trừ giảm giá dòng)"
        string _status "Trạng thái đơn (hoàn thành, huỷ, trả hàng...)"
        boolean _is_valid_order "True nếu đơn hoàn thành hợp lệ"
        string _channel "Kênh bán (store, phone, zalo_oa, online...)"
        string _payment_method "Hình thức thanh toán (cash, transfer, cod, debt)"
        string _customer_id "Mã khách hàng"
        string _customer_group "Nhóm khách hàng"
        string _seller "Mã hoặc tên nhân viên phụ trách"
    }
    
    PURCHASE {
        string _receipt_id PK "Mã phiếu nhập"
        string _receipt_date "Ngày lập phiếu nhập"
        string _supplier "Nhà cung cấp"
        string _product_name "Tên mặt hàng nhập"
        float _qty "Số lượng nhập (đơn vị cơ bản)"
        float _unit_price "Đơn giá nhập"
        float _total_amount "Tổng tiền nhập"
        string _status "Trạng thái phiếu nhập (bỏ phiếu huỷ)"
    }
    
    DEBT {
        string _order_id PK "Mã hóa đơn ghi nợ"
        string _order_date "Ngày phát sinh công nợ"
        string _customer_id "Mã khách hàng nợ"
        float _total_order "Tổng giá trị hóa đơn (gồm phí ship, trừ giảm giá đơn)"
        float _paid_amount "Số tiền khách đã trả lũy kế đến as_of_date"
        float _remaining_debt "Nợ tồn đọng thực tế (_total_order - _paid_amount)"
        int _debt_age "Tuổi nợ (tính bằng số ngày từ ngày đặt đến as_of_date)"
    }
    
    INVENTORY {
        string _product_name PK "Tên mặt hàng"
        float _stock_qty "Số lượng tồn kho hiện tại"
        float _cost_price "Giá vốn đơn vị cơ bản ghi trong danh mục"
        string _base_unit "Đơn vị cơ bản (ly, chai, lon, viên...)"
        string _large_unit "Đơn vị lớn (thùng, lốc, hộp...)"
        float _conversion_rate "Tỷ lệ quy đổi từ đơn vị lớn sang cơ bản"
    }

    SALES ||--o{ DEBT : "đối soát hóa đơn ghi nợ"
    PURCHASE ||--o{ INVENTORY : "cập nhật tồn và giá vốn"
```

---

## 4. Ánh Xạ Chuẩn Xác Với Rulebook Cuộc Thi

| Mục Rulebook | Quy định Trọng yếu của Zalo | Cách Hệ Thống Cài Đặt (Code Invariant) | File Nguồn |
| :--- | :--- | :--- | :--- |
| **§1. Đơn & Doanh thu** | Bỏ toàn bộ đơn có dòng trả hàng hoặc huỷ. Doanh thu = Tổng thành tiền dòng hàng (đã trừ giảm giá dòng, không trừ giảm giá cả đơn). | Lọc `_is_valid_order = true`, tính `SUM(_amount)`. Đơn đang giao vẫn tính doanh thu. | [`app/ingestion.py`](file:///d:/THIZALO/app/ingestion.py), [`app/planner.py`](file:///d:/THIZALO/app/planner.py) |
| **§1. Hình thức thanh toán** | COD là hình thức thanh toán riêng, không tính vào tiền mặt hay nợ. | Phân loại `_payment_method` độc lập (`cod`, `cash`, `transfer`, `debt`). | [`app/ingestion.py`](file:///d:/THIZALO/app/ingestion.py) |
| **§2. Thời gian & Ca** | Ca sáng: `06:00 - 13:59`, Ca chiều: `14:00 - 21:59`. Mốc tương đối tính theo `as_of_date`. | `TemporalEngine` trích xuất `shift`: sáng (`6 <= hour < 14`), chiều (`14 <= hour < 22`). | [`app/temporal.py`](file:///d:/THIZALO/app/temporal.py) |
| **§2. Lịch Âm Tết** | Từ 23 tháng Chạp năm trước đến mùng 10 tháng Giêng. | Tra cứu bảng `calendar.csv` để chuyển đổi ngày âm sang khoảng ngày dương lịch. | [`app/temporal.py`](file:///d:/THIZALO/app/temporal.py) |
| **§3. Xếp hạng Hàng & Khách** | Bỏ "Phí phục vụ". Bán chạy tính theo số lượng đơn vị cơ bản `SUM(_qty)`. Khách vãng lai bỏ khỏi xếp hạng khách. | Loại bỏ `"phí phục vụ"` trong query mặt hàng. Xếp hạng theo `SUM(_qty)`. | [`app/planner.py`](file:///d:/THIZALO/app/planner.py) |
| **§3. Nhân viên giỏi nhất** | Xếp theo doanh thu `SUM(_amount)` trong kỳ, không theo số lượng đơn. | Truy vấn `ORDER BY SUM(_amount) DESC LIMIT 1` trên trường `_seller`. | [`app/planner.py`](file:///d:/THIZALO/app/planner.py) |
| **§4. Công nợ** | Bỏ đơn COD và sàn TMĐT khỏi công nợ. Tuổi nợ tính từ ngày đặt đơn. | Chỉ tính hóa đơn có PTTT `ghi nợ/công nợ`. Tuổi nợ = `as_of_date - order_date`. | [`app/domain_solvers.py`](file:///d:/THIZALO/app/domain_solvers.py) |
| **§5. Giá nhập bình quân** | Bình quân gia quyền theo số lượng: $\frac{\sum (q_i \cdot p_i)}{\sum q_i}$. | Bỏ phiếu nhập huỷ, tính tỷ số tổng tiền trên tổng số lượng nhập. | [`app/planner.py`](file:///d:/THIZALO/app/planner.py) |
| **§6. Ngành dọc** | Cà phê: Size M/L tính món tận cùng `(M)` hoặc `(L)`. Nhà thuốc: Phân loại kê đơn vs không kê đơn theo danh mục. | `CoffeeSolver`, `PharmacySolver`, `ConstructionSolver` xử lý logic đặc thù. | [`app/domain_solvers.py`](file:///d:/THIZALO/app/domain_solvers.py) |
| **§7. Không trả lời được** | Kỳ hỏi nằm hoàn toàn ngoài dữ liệu shop, hoặc thiếu cột thông tin $\to$ `unanswerable`. | `SchemaGuard` & `DateBoundaryGuard` phát hiện và trả về `unanswerable` (0 điểm). | [`app/verifier.py`](file:///d:/THIZALO/app/verifier.py) |

---

## 5. Chi Tiết 11 Thuật Toán Cốt Lõi

### Thuật Toán 1: Chuẩn Hóa Số Liệu & Tiền Tệ Viết Tắt Tiếng Việt
- **Vấn đề:** Các hóa đơn SME xuất hiện dạng số tiền viết tắt tự nhiên: `1tr190` ($1.190.000$ đ), `1tr040` ($1.040.000$ đ), `50k5` ($50.500$ đ), `2.5tr` ($2.500.000$ đ).
- **Thuật toán `parse_numeric`:**
```python
def parse_numeric(val: Any) -> float:
    if val is None or pd.isna(val):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower()
    if not s or s in {"nan", "none", "null", "-", ""}:
        return 0.0
    
    # 1. Dạng triệu + nghìn: "1tr190" -> 1_190_000, "1tr040" -> 1_040_000
    m_tr_comp = re.match(r'^(\d+)\s*(?:tr|trieu|triệu)\s*(\d{1,3})$', s)
    if m_tr_comp:
        trieu = int(m_tr_comp.group(1))
        nghin_str = m_tr_comp.group(2)
        nghin = int(nghin_str) * (10 ** (3 - len(nghin_str))) if len(nghin_str) <= 3 else int(nghin_str)
        return float(trieu * 1_000_000 + nghin * 1_000)
        
    # 2. Dạng thập phân: "2.5tr" -> 2_500_000
    m_tr_dec = re.match(r'^(\d+)[,.](\d+)\s*(?:tr|trieu|triệu)$', s)
    if m_tr_dec:
        return float(f"{m_tr_dec.group(1)}.{m_tr_dec.group(2)}") * 1_000_000

    # 3. Dạng tiền nghìn: "50k5" -> 50_500, "50k" -> 50_000
    m_k_comp = re.match(r'^(\d+)\s*k\s*(\d{1,2})$', s)
    if m_k_comp:
        k_val = int(m_k_comp.group(1))
        tram = int(m_k_comp.group(2)) * (10 ** (3 - len(m_k_comp.group(2))))
        return float(k_val * 1_000 + tram)
```

---

### Thuật Toán 2: Khử Nhập Nhằng Ngày Tháng Excel & Tối Đa Hóa Phương Sai Giờ
- **Vấn đề Serial Date:** Excel mã hóa ngày là số nguyên ngày trôi qua từ `1899-12-30`. Ví dụ: `45658` chính là ngày `2025-01-01`.
  $$\text{Date} = \text{Datetime}(\text{"1899-12-30"}) + \Delta D \quad (\forall 40000 \le \Delta D \le 60000)$$
- **Tối đa hóa Phương sai Giờ (Hour Variance Maximization):**
  Trong một sheet bán hàng, cột `Thời gian` có thể chỉ chứa ngày làm giờ mặc định về `0.0` ($\text{nunique} = 1$). Cột `Thời gian tạo` chứa timestamp chi tiết ($\text{nunique} > 1$). Thuật toán tự động quét:
  $$\text{Col}_{\text{selected}} = \arg\max_{c \in \text{Candidate\_Cols}} |\text{Unique}(c_{\text{hours}})|$$
  Giúp xử lý chuẩn xác 100% các câu hỏi phân ca sáng (`6-14h`) và ca chiều (`14-22h`).

---

### Thuật Toán 3: Chuẩn Hóa Thời Gian Ngữ Nghĩa, Phân Ca & Lịch Âm Tết
Class [`TemporalEngine`](file:///d:/THIZALO/app/temporal.py) phân tích câu hỏi người dùng đối chiếu với `as_of_date`:
1. **Ngày tương đối:** `hôm nay` $\to$ `as_of_date`, `hôm qua` $\to$ `as_of_date - 1 day`.
2. **Tuần:** Bắt đầu từ thứ Hai. `tuần này` $\to$ Từ thứ Hai đầu tuần đến hết `as_of_date`. `tuần trước` $\to$ Trọn vẹn thứ Hai đến Chủ nhật tuần liền trước.
3. **Tháng M/Y & Quý:** `tháng 1/2026` $\to$ `2026-01-01` đến `2026-01-31`. Quý 1 $\to$ Tháng 1-3, Quý 2 $\to$ Tháng 4-6,...
4. **Phân ca:**
   - Ca sáng: `06:00 <= hour < 14:00`
   - Ca chiều: `14:00 <= hour < 22:00`
5. **Dịp Tết:** Đọc từ file `calendar.csv`:
   $$T_{\text{Tết}} = [\text{Dương}(23 \text{ Chạp năm trước}), \text{Dương}(10 \text{ Giêng năm nay})]$$

---

### Thuật Toán 4: Chuẩn Hóa Trạng Thái & Ghi Nhận Doanh Thu Nghiêm Ngặt
Ánh xạ các chuỗi trạng thái ngôn ngữ tự nhiên về 4 canonical states:
- `hoàn thành`: `Đã hoàn thành`, `Hoàn thành`, `Thành công`, `Đã lấy`, `Đã giao`, `Đã thanh toán`. $\to$ `_is_valid_order = true`
- `huỷ`: `Huỷ đơn`, `Hủy`, `Cancel`, `Khách huỷ`, `Không giao được`, `Thất bại`, `Bom hàng`.
- `trả hàng`: `Trả hàng`, `Đã trả hàng`, `Đổi trả`, `Hoàn hàng`, `Khách trả`.
- `đang giao`: `Đang giao`, `Chờ giao`, `Vận chuyển`, `Đang gửi`.

**Nguyên tắc cấp độ Đơn hàng (§1):**
Nếu một đơn hàng có ít nhất một dòng bị huỷ hoặc trả hàng, toàn bộ đơn hàng đó bị loại khỏi doanh thu.

---

### Thuật Toán 5: Đối Soát Công Nợ Đa Nguồn (Loại Trừ COD & Sàn TMĐT)
1. **Lọc hóa đơn phát sinh nợ:**
   $$\mathcal{H}_{\text{debt}} = \{ h \in \text{HoaDon} \mid \text{Date}(h) \le T_{\text{as\_of}} \land \text{PTTT}(h) \in \{\text{ghi\_nợ}, \text{công\_nợ}, \text{debt}\} \land \text{PTTT}(h) \notin \{\text{COD}, \text{Sàn}\} \}$$
2. **Tổng hợp số tiền khách đã thanh toán lũy kế:**
   $$\text{Paid}(h) = \sum \{ t.\text{sotienthu} \mid t \in \text{ThanhToan} \land t.\text{mahoadon} = h.\text{mahoadon} \land \text{Date}(t) \le T_{\text{as\_of}} \}$$
3. **Nợ tồn đọng thực tế:**
   $$\text{RemainingDebt}(h) = h.\text{tong\_don\_sau\_giam\_gia} - \text{Paid}(h)$$
4. **Số khách nợ:** Loại bỏ mã khách lẻ (`KH0000`, `Khách lẻ`, `Khách vãng lai`):
   $$\text{NumDebtors} = \big|\{ h.\text{makhachhang} \mid \text{RemainingDebt}(h) > 0 \land h.\text{makhachhang} \notin \text{WALK\_IN} \}\big|$$

---

### Thuật Toán 6: Gán Quyền & Xếp Hạng Hiệu Suất Nhân Viên Bán Hàng
Trường nhân viên phụ trách được gom chuẩn hóa vào `_seller`:
- SQLite: `don_hang.manhanvien`
- Excel: `BanHang_HoaDon.Mã NV bán` hoặc `DuLieuBanHang.Người bán`

**Truy vấn Doanh số Nhân viên Cụ thể (`NV001`, `NV002`,...):**
```sql
SELECT COALESCE(SUM(_amount), 0) FROM sales
WHERE _order_date >= :start_date AND _order_date <= :end_date
  AND _is_valid_order = true
  AND UPPER(_seller) = :staff_code
```

**Truy vấn Nhân viên Bán giỏi nhất (Top Seller):**
```sql
SELECT _seller, SUM(_amount) as total_rev
FROM sales
WHERE _order_date >= :start_date AND _order_date <= :end_date
  AND _is_valid_order = true
  AND _seller IS NOT NULL AND _seller != ''
GROUP BY _seller
ORDER BY total_rev DESC LIMIT 1
```

---

### Thuật Toán 7: Đếm Ngưỡng Doanh Thu Theo Đơn & Theo Ngày
- **Đếm số ngày có doanh thu $\ge X$:**
```sql
SELECT COUNT(*) FROM (
    SELECT _order_date, SUM(_amount) as daily_rev
    FROM sales
    WHERE _order_date >= :start_date AND _order_date <= :end_date
      AND _is_valid_order = true
    GROUP BY _order_date
    HAVING daily_rev >= :threshold
)
```
- **Đếm số đơn hàng có giá trị $\ge X$:**
```sql
SELECT COUNT(*) FROM (
    SELECT _order_id, SUM(_amount) as order_rev
    FROM sales
    WHERE _order_date >= :start_date AND _order_date <= :end_date
      AND _is_valid_order = true
    GROUP BY _order_id
    HAVING order_rev >= :threshold
)
```

---

### Thuật Toán 8: Giá Nhập Bình Quân Gia Quyền & Khớp Tên Hàng Mờ
$$\bar{P}_{\text{nhập}} = \frac{\sum_{i=1}^m (\text{Qty}_i \times \text{Price}_i)}{\sum_{i=1}^m \text{Qty}_i}$$
Khi tên sản phẩm trong câu hỏi không trùng khít với mã sản phẩm trong kho:
$$\text{FuzzyScore}(p, q) = \begin{cases} 
1000 + \text{len}(p) & \text{nếu } p \subseteq q \\
\text{MatchRatio} \times 100 + \text{SubTokens} \times 10 & \text{nếu SubTokens} \ge 2 \land \text{MatchRatio} \ge 0.5 \\
0 & \text{ngược lại}
\end{cases}$$

---

### Thuật Toán 9: Bộ Giải Quyết Riêng Cho Ngành Dọc (§6)
1. **Ngành Cà phê (Coffee):**
   - Đồ uống phân size: Món có tên kết thúc bằng `(M)` hoặc `(L)` (không phân biệt hoa thường).
   - Tự động lọc các mặt hàng pha chế theo size khi người dùng hỏi về doanh thu hoặc số ly size M/L.
2. **Ngành Nhà thuốc (Pharmacy):**
   - Thuốc kê đơn: Căn cứ cột kê đơn trong danh mục thuốc; mọi sản phẩm còn lại là không kê đơn.
   - Doanh thu theo hoạt chất: Khớp chính xác tên hoạt chất; thuốc phối hợp nhiều hoạt chất là nhóm riêng biệt.
   - Lô thuốc sắp hết hạn: Lọc các lô còn tồn có hạn dùng trong $[D_{\text{as\_of}}, D_{\text{as\_of}} + N]$.
3. **Ngành Vật liệu Xây dựng (Construction):**
   - Giao nhiều đợt: Mỗi đợt có ngày giao trong kỳ tính là 1 đợt, kể cả đơn sau đó có phát sinh trả hàng.

---

### Thuật Toán 10: Cơ Chế Kiểm Định DPC & Bộ Điều Khiển Từ Chối
Class [`DPCVerifier`](file:///d:/THIZALO/app/verifier.py) áp dụng 3 rào chắn bảo vệ điểm số:
1. **Type Guard:** Đối chiếu kết quả trả về với `expected_type` (`number`, `percent`, `string`, `list`, `date`, `boolean`, `table`, `unanswerable`). Lệch kiểu $\to$ Tự động chuyển thành `unanswerable` (0 điểm) để tránh bị phạt $-1$ điểm.
2. **Sanity Check:**
   - Tỷ trọng mặt hàng, tỷ trọng kênh bán $\in [0, 100]\%$.
   - Doanh thu, số lượng bán $\ge 0$.
   - Tỷ lệ tăng trưởng được phép âm (khi suy giảm).
3. **Date Boundary Guard:** Nếu khoảng thời gian hỏi nằm hoàn toàn nằm ngoài khoảng ngày có dữ liệu của shop $\to$ Trả về `unanswerable` thay vì trả về `0`.

---

### Thuật Toán 11: Fine-Tuning Qwen2.5 Làm Structured JSON Query Router
- **Mục tiêu:** Xử lý các câu hỏi long-tail mà rule-based chưa bao quát hết, chuyển ngôn ngữ tự nhiên thành JSON Query Plan thực thi trên DuckDB.
- **Cấu hình Huấn luyện PEFT / LoRA:**
  - Base Model: `Qwen2.5-1.5B-Instruct`
  - Precision: `bfloat16`
  - Rank $r = 16$, $\alpha = 32$, Dropout $= 0.05$
  - Target Modules: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
  - Output Schema:
  ```json
  {
    "intent": "revenue_by_seller",
    "target_table": "sales",
    "filters": [
      {"column": "_seller", "op": "==", "value": "NV001"},
      {"column": "_order_date", "op": ">=", "value": "2026-02-01"},
      {"column": "_order_date", "op": "<=", "value": "2026-02-28"},
      {"column": "_is_valid_order", "op": "==", "value": true}
    ],
    "aggregation": "SUM(_amount)",
    "expected_type": "number",
    "abstain": false
  }
  ```

---

## 6. Hướng Dẫn Đóng Góp & Phát Triển (Team Contribution Guide)

### 6.1 Cài đặt Môi trường
```bash
# Clone repo
git clone <repo-url>
cd THIZALO

# Khởi tạo virtual environment
python -m venv .venv
source .venv/bin/activate  # Hoặc .venv\Scripts\activate trên Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

### 6.2 Chạy Bộ Kiểm Thử Hồi Quy (Regression Tests)
```bash
# Kiểm tra bộ test cải tiến v8 (14 câu trọng điểm)
python scripts/test_v8_improvements.py

# Kiểm tra bộ test cải tiến v6 (15 câu)
python scripts/test_v6_improvements.py

# Kiểm tra toàn bộ unit tests
python -m unittest discover tests/
```

### 6.3 Chạy Đánh Giá Toàn Diện (Full Audit)
```bash
# Chạy audit trên toàn bộ 3,000 câu tập train
python scripts/deep_audit.py --out result/audit_v8

# Theo dõi tiến độ trong cửa sổ dòng lệnh khác
python scripts/check_audit_progress.py --dir result/audit_v8
```
