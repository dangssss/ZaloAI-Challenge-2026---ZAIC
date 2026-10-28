# Kiến Trúc Hệ Thống & Toàn Bộ Thuật Toán Phân Tích Dữ Liệu SME
> **Zalo AI Challenge 2026 - DataMate Track**  
> *Tài liệu kỹ thuật chuyên sâu dành cho đội ngũ phát triển và hội đồng chuyên môn.*

---

## Mục Lục
1. [Hàm Mục Tiêu và Nguyên Lý Bất Biến](#1-hàm-mục-tiêu-và-nguyên-lý-bất-biến)
2. [Sơ Đồ Kiến Trúc Toàn Cảnh](#2-sơ-đồ-kiến-trúc-toàn-cảnh)
3. [Mô Hình Dữ Liệu Hợp Nhất trong DuckDB](#3-mô-hình-dữ-liệu-hợp-nhất-trong-duckdb)
4. [Ánh Xạ Chuẩn Xác Với Rulebook Cuộc Thi](#4-ánh-xạ-chuẩn-xác-với-rulebook-cuộc-thi)
5. [Chi Tiết 12 Thuật Toán Cốt Lõi](#5-chi-tiết-12-thuật-toán-cốt-lõi)
   - [Thuật Toán 1: Chuẩn Hóa Số Liệu và Tiền Tệ Viết Tắt Tiếng Việt](#thuật-toán-1-chuẩn-hóa-số-liệu-và-tiền-tệ-viết-tắt-tiếng-việt)
   - [Thuật Toán 2: Khử Nhập Nhằng Ngày Tháng Excel và Tối Đa Hóa Phương Sai Giờ](#thuật-toán-2-khử-nhập-nhằng-ngày-tháng-excel-và-tối-đa-hóa-phương-sai-giờ)
   - [Thuật Toán 3: Chuẩn Hóa Thời Gian Ngữ Nghĩa, Phân Ca và Lịch Âm Tết](#thuật-toán-3-chuẩn-hóa-thời-gian-ngữ-nghĩa-phân-ca-và-lịch-âm-tết)
   - [Thuật Toán 4: Chuẩn Hóa Trạng Thái và Ghi Nhận Doanh Thu Nghiêm Ngặt](#thuật-toán-4-chuẩn-hóa-trạng-thái-và-ghi-nhận-doanh-thu-nghiêm-ngặt)
   - [Thuật Toán 5: Đối Soát Công Nợ Đa Nguồn (Loại Trừ COD và Sàn TMĐT)](#thuật-toán-5-đối-soát-công-nợ-đa-nguồn)
   - [Thuật Toán 6: Gán Quyền và Xếp Hạng Hiệu Suất Nhân Viên Bán Hàng](#thuật-toán-6-gán-quyền-và-xếp-hạng-hiệu-suất-nhân-viên-bán-hàng)
   - [Thuật Toán 7: Đếm Ngưỡng Doanh Thu Theo Đơn và Theo Ngày (GROUP BY HAVING)](#thuật-toán-7-đếm-ngưỡng-doanh-thu-theo-đơn-và-theo-ngày)
   - [Thuật Toán 8: Giá Nhập Bình Quân Gia Quyền và Khớp Tên Hàng Mờ](#thuật-toán-8-giá-nhập-bình-quân-gia-quyền-và-khớp-tên-hàng-mờ)
   - [Thuật Toán 9: Bộ Giải Quyết Riêng Cho Ngành Dọc (Cà Phê, Nhà Thuốc, VLXD)](#thuật-toán-9-bộ-giải-quyết-riêng-cho-ngành-dọc)
   - [Thuật Toán 10: Xử Lý 10 Quy Tắc Nghiệp Vụ Mới Của Public Test](#thuật-toán-10-xử-lý-10-quy-tắc-nghiệp-vụ-mới-của-public-test)
   - [Thuật Toán 11: Cơ Chế Kiểm Định DPC và Bộ Điều Khiển Từ Chối Thông Minh](#thuật-toán-11-cơ-chế-kiểm-định-dpc-và-bộ-điều-khiển-từ-chối-thông-minh)
   - [Thuật Toán 12: Chiến Lược Nâng Cấp Mô Hình Qwen2.5-7B và 14B QLoRA Router](#thuật-toán-12-chiến-lược-nâng-cấp-mô-hình-qwen25-7b-và-14b-qlora-router)
6. [Hướng Dẫn Đóng Góp và Phát Triển Dành Cho Toàn Đội](#6-hướng-dẫn-đóng-góp-và-phát-triển-dành-cho-toàn-đội)

---

## 1. Hàm Mục Tiêu và Nguyên Lý Bất Biến

### 1.1 Thách thức toán học của Penalized Accuracy (PA)
Độ đo đánh giá của bài toán:

$$
\text{PA} = \frac{N_{\text{correct}} - N_{\text{incorrect}}}{N_{\text{total}}}
$$

- **Đúng**: +1.0 điểm
- **Sai**: -1.0 điểm
- **Abstain (Không trả lời được)**: 0.0 điểm

> [!WARNING]
> **Hệ quả của hàm mục tiêu:** Kỳ vọng điểm số của việc dự đoán ngẫu nhiên hoặc đoán mò với xác suất tin cậy `p < 0.5` luôn là số âm: `E[Score] = p * (+1) + (1 - p) * (-1) = 2p - 1 < 0`. Vì vậy, một câu trả lời sai sẽ triệt tiêu hoàn toàn một câu trả lời đúng. Chiến lược tối ưu bắt buộc phải là: **"Tuyệt đối chính xác ở các câu giải được, và chủ động từ chối (Abstain) khi dữ liệu thiếu hoặc mơ hồ."**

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
    subgraph S1["Pha 1: Nạp & Chuẩn Hóa Dữ Liệu"]
        RawFiles["File SME Thô (.sqlite, .xlsx, .csv)"] --> IngestEngine["Ingestion Engine (app/ingestion.py)"]
        IngestEngine --> NormNum["parse_numeric()<br/>1tr190 -> 1,190,000"]
        IngestEngine --> NormDate["parse_date_str()<br/>Excel serial 45658 -> 2025-01-01"]
        IngestEngine --> VarHour["Hour Variance Selection<br/>Chọn cột có giờ chi tiết > 1 unique"]
        IngestEngine --> StatusMap["Canonical Status Map<br/>Huỷ đơn, Trả hàng, Hoàn thành"]
        NormNum & NormDate & VarHour & StatusMap --> DuckDBSchema[("DuckDB In-Memory<br/>Virtual Views: sales, purchase, debt, inventory")]
    end

    subgraph S2["Pha 2: Phân Tích Ý Định & Điều Hướng"]
        UserQ["Câu hỏi người dùng (Tiếng Việt SME)"] --> TempEng["Temporal Engine (app/temporal.py)<br/>as_of_date, ca sáng/chiều, MTD, YoY, Tết"]
        UserQ --> PlanRouter{"Planner & Intent Router (app/planner.py)"}
        TempEng --> PlanRouter
        
        PlanRouter -->|"Câu hỏi ngoài phạm vi dữ liệu"| AbstainAction["Abstain Governor<br/>type: unanswerable (0 điểm)"]
        PlanRouter -->|"Mẫu nghiệp vụ xác định"| DomainSolvers["Domain Solvers (P0)<br/>Staff, Debt, Threshold, Unit Qty, Growth"]
        PlanRouter -->|"Ý định phức tạp / Long-tail"| LLMRouters["LoRA Qwen2.5-7B / 14B (P1)<br/>JSON Query Plan Generator"]
    end

    subgraph S3["Pha 3: Thực Thi Xác Định"]
        DomainSolvers -->|"Verified SQL / Pandas Plan"| ExecDuckDB["DuckDB Execution Engine"]
        LLMRouters -->|"Structured JSON Plan"| ExecDuckDB
        DuckDBSchema -.-> ExecDuckDB
        ExecDuckDB --> RawVal["Kết quả tính toán phân tích"]
    end

    subgraph S4["Pha 4: Kiểm Định & Định Dạng Kết Quả"]
        RawVal --> GuardVerifier["DPC Verifier & Sanity Guard (app/verifier.py)<br/>Kiểm tra expected_type, percent 0-100, non-negative"]
        GuardVerifier -->|"Không đạt chuẩn"| AbstainAction
        GuardVerifier -->|"Đạt chuẩn"| Formatter["Output Formatter (app/output.py)"]
        AbstainAction --> Formatter
        Formatter --> OutputLine["submission.jsonl<br/>id, type, answer"]
    end
```

---

## 3. Mô Hình Dữ Liệu Hợp Nhất trong DuckDB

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
| **Mục 1. Đơn & Doanh thu** | Bỏ toàn bộ đơn có dòng trả hàng hoặc huỷ. Doanh thu = Tổng thành tiền dòng hàng (đã trừ giảm giá dòng, không trừ giảm giá cả đơn). | Lọc `_is_valid_order = true`, tính `SUM(_amount)`. Đơn đang giao vẫn tính doanh thu. | `app/ingestion.py`, `app/planner.py` |
| **Mục 1. Hình thức thanh toán** | COD là hình thức thanh toán riêng, không tính vào tiền mặt hay nợ. | Phân loại `_payment_method` độc lập (`cod`, `cash`, `transfer`, `debt`). | `app/ingestion.py` |
| **Mục 2. Thời gian & Ca** | Ca sáng: `06:00 - 13:59`, Ca chiều: `14:00 - 21:59`. Mốc tương đối tính theo `as_of_date`. | `TemporalEngine` trích xuất `shift`: sáng (`6 <= hour < 14`), chiều (`14 <= hour < 22`). | `app/temporal.py` |
| **Mục 2. Lịch Âm Tết** | Từ 23 tháng Chạp năm trước đến mùng 10 tháng Giêng. | Tra cứu bảng `calendar.csv` để chuyển đổi ngày âm sang khoảng ngày dương lịch. | `app/temporal.py` |
| **Mục 3. Xếp hạng Hàng & Khách** | Bỏ "Phí phục vụ". Bán chạy tính theo số lượng đơn vị cơ bản `SUM(_qty)`. Khách vãng lai bỏ khỏi xếp hạng khách. | Loại bỏ `"phí phục vụ"` trong query mặt hàng. Xếp hạng theo `SUM(_qty)`. | `app/planner.py` |
| **Mục 3. Nhân viên giỏi nhất** | Xếp theo doanh thu `SUM(_amount)` trong kỳ, không theo số lượng đơn. | Truy vấn `ORDER BY SUM(_amount) DESC LIMIT 1` trên trường `_seller`. | `app/planner.py` |
| **Mục 4. Công nợ** | Bỏ đơn COD và sàn TMĐT khỏi công nợ. Tuổi nợ tính từ ngày đặt đơn. | Chỉ tính hóa đơn có PTTT `ghi nợ/công nợ`. Tuổi nợ = `as_of_date - order_date`. | `app/domain_solvers.py` |
| **Mục 5. Giá nhập bình quân** | Bình quân gia quyền theo số lượng: $\frac{\sum (q_i \cdot p_i)}{\sum q_i}$. | Bỏ phiếu nhập huỷ, tính tỷ số tổng tiền trên tổng số lượng nhập. | `app/planner.py` |
| **Mục 6. Ngành dọc** | Cà phê: Size M/L tính món tận cùng `(M)` hoặc `(L)`. Nhà thuốc: Phân loại kê đơn vs không kê đơn theo danh mục. | `CoffeeSolver`, `PharmacySolver`, `ConstructionSolver` xử lý logic đặc thù. | `app/domain_solvers.py` |
| **Mục 7. Không trả lời được** | Kỳ hỏi nằm hoàn toàn ngoài dữ liệu shop, hoặc thiếu cột thông tin -> `unanswerable`. | `SchemaGuard` & `DateBoundaryGuard` phát hiện và trả về `unanswerable` (0 điểm). | `app/verifier.py` |

---

## 5. Chi Tiết 12 Thuật Toán Cốt Lõi

### Thuật Toán 1: Chuẩn Hóa Số Liệu và Tiền Tệ Viết Tắt Tiếng Việt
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

### Thuật Toán 2: Khử Nhập Nhằng Ngày Tháng Excel và Tối Đa Hóa Phương Sai Giờ
- **Vấn đề Serial Date:** Excel mã hóa ngày là số nguyên ngày trôi qua từ `1899-12-30`. Ví dụ: `45658` chính là ngày `2025-01-01`.
  - Quy tắc chuyển đổi: `Ngày = Datetime("1899-12-30") + Delta_Days` (khi `40000 <= Delta_Days <= 60000`).
- **Tối đa hóa Phương sai Giờ (Hour Variance Maximization):**
  Trong một sheet bán hàng, cột `Thời gian` có thể chỉ chứa ngày làm giờ mặc định về `0.0` (`nunique = 1`). Cột `Thời gian tạo` chứa timestamp chi tiết (`nunique > 1`). Thuật toán tự động quét và lựa chọn cột có số lượng giờ phân biệt lớn nhất:
  - Chọn cột có `count(distinct hour) > 1` lớn nhất để trích xuất giờ giao dịch.
  - Giúp xử lý chuẩn xác 100% các câu hỏi phân ca sáng (`06:00 - 13:59`) và ca chiều (`14:00 - 21:59`).

---

### Thuật Toán 3: Chuẩn Hóa Thời Gian Ngữ Nghĩa, Phân Ca và Lịch Âm Tết
Class `TemporalEngine` (trong `app/temporal.py`) phân tích câu hỏi người dùng đối chiếu với `as_of_date`:
1. **Ngày tương đối:** `hôm nay` -> `as_of_date`, `hôm qua` -> `as_of_date - 1 day`.
2. **Tuần:** Bắt đầu từ thứ Hai. `tuần này` -> Từ thứ Hai đầu tuần đến hết `as_of_date`. `tuần trước` -> Trọn vẹn thứ Hai đến Chủ nhật tuần liền trước.
3. **Tháng M/Y & Quý:** `tháng 1/2026` -> `2026-01-01` đến `2026-01-31`. Quý 1 -> Tháng 1-3, Quý 2 -> Tháng 4-6,...
4. **Phân ca:**
   - Ca sáng: `06:00 <= hour < 14:00`
   - Ca chiều: `14:00 <= hour < 22:00`
5. **Dịp Tết:** Đọc từ file `calendar.csv`:
   - Khoảng thời gian Tết: Từ ngày dương lịch của **23 tháng Chạp** (năm âm trước) đến hết ngày dương lịch của **mùng 10 tháng Giêng** (năm âm hiện tại).

---

### Thuật Toán 4: Chuẩn Hóa Trạng Thái và Ghi Nhận Doanh Thu Nghiêm Ngặt
Ánh xạ các chuỗi trạng thái ngôn ngữ tự nhiên về 4 canonical states:
- `hoàn thành`: `Đã hoàn thành`, `Hoàn thành`, `Thành công`, `Đã lấy`, `Đã giao`, `Đã thanh toán` -> `_is_valid_order = true`
- `huỷ`: `Huỷ đơn`, `Hủy`, `Cancel`, `Khách huỷ`, `Không giao được`, `Thất bại`, `Bom hàng`.
- `trả hàng`: `Trả hàng`, `Đã trả hàng`, `Đổi trả`, `Hoàn hàng`, `Khách trả`.
- `đang giao`: `Đang giao`, `Chờ giao`, `Vận chuyển`, `Đang gửi`.

**Nguyên tắc cấp độ Đơn hàng (Mục 1 Rulebook):**
Nếu một đơn hàng có ít nhất một dòng bị huỷ hoặc trả hàng, toàn bộ đơn hàng đó bị loại khỏi doanh thu.

---

### Thuật Toán 5: Đối Soát Công Nợ Đa Nguồn (Loại Trừ COD và Sàn TMĐT)

1. **Lọc hóa đơn phát sinh công nợ hợp lệ:**
   - Ngày lập hóa đơn `<= as_of_date`.
   - Hình thức thanh toán thuộc nhóm nợ: `ghi nợ`, `công nợ`, `debt`.
   - **Loại trừ tuyệt đối:** Đơn giao `COD` (thu hộ) và đơn bán qua sàn TMĐT (đây là khoản thu hộ của shipper/sàn, không phải nợ của khách hàng với cửa hàng).

2. **Tổng hợp số tiền khách đã thanh toán lũy kế:**
   - Lấy tổng `sotienthu` từ các phiếu thu trong bảng thanh toán có `mahoadon` khớp và ngày thu `<= as_of_date`.

3. **Tính nợ tồn đọng thực tế:**
   - `Nợ tồn đọng = Tổng tiền hóa đơn sau giảm giá - Tiền đã thanh toán`

4. **Xác định số khách hàng còn nợ:**
   - Chỉ tính các khách hàng có `Nợ tồn đọng > 0`.
   - **Loại trừ khách lẻ / vãng lai:** Bỏ qua các mã khách vãng lai (`KH0000`, `Khách lẻ`, `Khách vãng lai`).

```sql
-- Truy vấn đối soát công nợ thực tế:
SELECT h.makhachhang,
       SUM(h.tong_sau_giam_gia - COALESCE(t.da_tra, 0)) AS no_ton_dong
FROM hoa_don h
LEFT JOIN (
    SELECT mahoadon, SUM(sotienthu) AS da_tra
    FROM thanh_toan
    WHERE ngay_thu <= :as_of_date
    GROUP BY mahoadon
) t ON h.mahoadon = t.mahoadon
WHERE h.ngay_lap <= :as_of_date
  AND LOWER(h.pttt) LIKE '%nợ%'
  AND LOWER(h.pttt) NOT LIKE '%cod%'
  AND h.makhachhang NOT IN ('KH0000', 'Khách lẻ', 'Khách vãng lai')
GROUP BY h.makhachhang
HAVING no_ton_dong > 0;
```

---

### Thuật Toán 6: Gán Quyền và Xếp Hạng Hiệu Suất Nhân Viên Bán Hàng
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

### Thuật Toán 7: Đếm Ngưỡng Doanh Thu Theo Đơn và Theo Ngày
- **Đếm số ngày có doanh thu >= X:**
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
- **Đếm số đơn hàng có giá trị >= X:**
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

### Thuật Toán 8: Giá Nhập Bình Quân Gia Quyền và Khớp Tên Hàng Mờ

- **Công thức tính giá nhập bình quân gia quyền:**

$$
\text{GiaNhapBinhQuan} = \frac{\sum (\text{SoLuong}_i \times \text{DonGia}_i)}{\sum \text{SoLuong}_i}
$$

*(Trong đó loại bỏ hoàn toàn các phiếu nhập có trạng thái huỷ).*

- **Thuật toán so khớp tên mặt hàng mờ (Fuzzy Token Matching):**
  1. **Khớp chính xác chuỗi con:** Nếu tên tìm kiếm là chuỗi con của tên sản phẩm trong kho -> ưu tiên cao nhất (`Score = 1000 + len`).
  2. **Khớp theo tập từ con (Sub-tokens):** Đếm số lượng từ trùng khớp và tỷ lệ tương đồng `match_ratio >= 0.5` -> `Score = match_ratio * 100 + sub_tokens * 10`.
  3. Chọn sản phẩm có điểm số cao nhất để tính toán.

---

### Thuật Toán 9: Bộ Giải Quyết Riêng Cho Ngành Dọc (Mục 6)
1. **Ngành Cà phê (Coffee):**
   - Đồ uống phân size: Món có tên kết thúc bằng `(M)` hoặc `(L)` (không phân biệt hoa thường).
   - Tự động lọc các mặt hàng pha chế theo size khi người dùng hỏi về doanh thu hoặc số ly size M/L.
2. **Ngành Nhà thuốc (Pharmacy):**
   - Thuốc kê đơn: Căn cứ cột kê đơn trong danh mục thuốc; mọi sản phẩm còn lại là không kê đơn.
   - Doanh thu theo hoạt chất: Khớp chính xác tên hoạt chất; thuốc phối hợp nhiều hoạt chất là nhóm riêng biệt.
   - Lô thuốc sắp hết hạn: Lọc các lô còn tồn có hạn dùng trong khoảng từ as_of_date đến as_of_date + N ngày.
3. **Ngành Vật liệu Xây dựng (Construction):**
   - Giao nhiều đợt: Mỗi đợt có ngày giao trong kỳ tính là 1 đợt, kể cả đơn sau đó có phát sinh trả hàng.

---

### Thuật Toán 10: Xử Lý 10 Quy Tắc Nghiệp Vụ Mới Của Public Test
1. **Khách trung thành nhất:** Khách có nhiều ngày mua nhất trong kỳ:
   `SELECT _customer_id, COUNT(DISTINCT _order_date) as cnt FROM sales WHERE _customer_id NOT IN ('KH0000', 'Khách lẻ') GROUP BY _customer_id ORDER BY cnt DESC LIMIT 1`
2. **Khách sộp nhất:** Khách có giá trị trung bình đơn cao nhất, điều kiện >= 3 đơn:
   `SELECT _customer_id, AVG(_amount) as avg_val FROM sales GROUP BY _customer_id HAVING COUNT(DISTINCT _order_id) >= 3 ORDER BY avg_val DESC LIMIT 1`
3. **Khách hay đổi ý nhất:** Khách có nhiều đơn trạng thái `huỷ` nhất trong kỳ.
4. **Mặt hàng được ưa chuộng nhất:** Mặt hàng xuất hiện trong nhiều đơn nhất:
   `SELECT _product_name, COUNT(DISTINCT _order_id) as cnt FROM sales GROUP BY _product_name ORDER BY cnt DESC LIMIT 1`
5. **Nhân viên / thợ chăm chỉ nhất:** Người có nhiều ngày làm việc nhất (ngày có ít nhất 1 đơn/phiếu):
   `SELECT _seller, COUNT(DISTINCT _order_date) as work_days FROM sales GROUP BY _seller ORDER BY work_days DESC LIMIT 1`
6. **Ngày đắt khách nhất:** Ngày có số lượng đơn đặt nhiều nhất trong kỳ:
   `SELECT _order_date, COUNT(DISTINCT _order_id) as order_count FROM sales GROUP BY _order_date ORDER BY order_count DESC LIMIT 1`
7. **Giờ cao điểm:** Khung 1 giờ tròn (h đến h + 1) có nhiều đơn nhất. Trả về h kiểu number:
   `SELECT CAST(FLOOR(_order_hour) AS INT) as peak_hour, COUNT(DISTINCT _order_id) as cnt FROM sales GROUP BY peak_hour ORDER BY cnt DESC LIMIT 1`
8. **Nhà cung cấp chính:** Nhà cung cấp có nhiều phiếu nhập nhất trong kỳ (bỏ phiếu huỷ), không phải người nhập nhiều tiền nhất.
9. **Báo cáo tiền mặt theo ca:** Lấy đúng số tiền mặt theo giờ thu tiền thực tế ghi trên phiếu thu/sổ quỹ (bao gồm cả tiền khách trả nợ).
10. **Topping cà phê ghi chung ô:** Tách ô thành 2 dòng mặt hàng riêng: món nước và topping.

---

### Thuật Toán 11: Cơ Chế Kiểm Định DPC và Bộ Điều Khiển Từ Chối Thông Minh
Class `DPCVerifier` (trong `app/verifier.py`) áp dụng 3 rào chắn bảo vệ điểm số:
1. **Type Guard:** Đối chiếu kết quả trả về với `expected_type` (`number`, `percent`, `string`, `list`, `date`, `boolean`, `table`, `unanswerable`). Lệch kiểu -> Tự động chuyển thành `unanswerable` (0 điểm) để tránh bị phạt -1 điểm.
2. **Sanity Check:**
   - Tỷ trọng mặt hàng, tỷ trọng kênh bán nằm trong khoảng 0% đến 100%.
   - Doanh thu, số lượng bán >= 0.
   - Tỷ lệ tăng trưởng được phép âm (khi suy giảm).
3. **Date Boundary Guard:** Nếu khoảng thời gian hỏi nằm hoàn toàn ngoài khoảng ngày có dữ liệu của shop -> Trả về `unanswerable` thay vì trả về `0`.

---

### Thuật Toán 12: Chiến Lược Nâng Cấp Mô Hình Qwen2.5-7B và 14B QLoRA Router
- **Mục tiêu:** Giải quyết các câu hỏi long-tail phức tạp mà tập luật rule-based chưa bao quát, đóng vai trò chuyển dịch câu hỏi tiếng Việt sang cấu trúc JSON Query Plan cho DuckDB thực thi.
- **Cấu hình mô hình đề xuất:**
  - **Lựa chọn 1: `Qwen2.5-7B-Instruct`** (hoặc `Qwen2.5-Coder-7B-Instruct`): Nén 4-bit (chỉ tốn ~5GB VRAM), tốc độ 50 tokens/s, suy luận tiếng Việt xuất sắc.
  - **Lựa chọn 2: `Qwen2.5-14B-Instruct`**: Mô hình chạm trần 15B của cuộc thi, năng lực reasoning tương đương GPT-4o-mini. Nén 4-bit AWQ/GGUF chỉ tốn ~9GB VRAM.
- **Định dạng sinh Query Plan:**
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

## 6. Hướng Dẫn Đóng Góp và Phát Triển Dành Cho Toàn Đội

### 6.1 Cài đặt môi trường
```bash
# Clone repo
git clone https://github.com/hieple241/THIZALO.git
cd THIZALO

# Khởi tạo virtual environment
python -m venv .venv
source .venv/bin/activate  # Hoặc .venv\Scripts\activate trên Windows

# Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
```

### 6.2 Chạy bộ kiểm thử hồi quy
```bash
# Kiểm tra bộ test cải tiến v8 (14 câu trọng điểm)
python scripts/test_v8_improvements.py

# Kiểm tra bộ test cải tiến v6 (15 câu)
python scripts/test_v6_improvements.py

# Kiểm tra toàn bộ unit tests
python -m unittest discover tests/
```

### 6.3 Chạy đánh giá toàn diện tập Train (3.000 câu)
```bash
# Chạy audit đa luồng xuất kết quả vào thư mục result/audit_v8
python scripts/deep_audit.py --out result/audit_v8

# Theo dõi tiến độ trong cửa sổ dòng lệnh khác
python scripts/check_audit_progress.py --dir result/audit_v8
```
