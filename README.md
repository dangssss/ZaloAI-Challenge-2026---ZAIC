# Zalo AI Challenge 2026 - DataMate Track
> **Hệ Thống Trợ Lý Phân Tích Dữ Liệu Doanh Nghiệp SME (Offline Multi-format DataMate Engine)**  
> Tối ưu hóa độ đo Penalized Accuracy (PA), tuân thủ nghiêm ngặt quy chế Docker Offline (Không Internet, LLM <= 15B).

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://python.org)
[![Engine](https://img.shields.io/badge/Engine-DuckDB%20%2B%20Pandas-orange.svg)](https://duckdb.org)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B%20%2F%2014B%20(LoRA)-purple.svg)](https://huggingface.co/Qwen)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

---

## Mục Lục
1. [Triết Lý Thiết Kế và Bất Biến Toán Học](#1-triết-lý-thiết-kế-và-bất-biến-toán-học)
2. [Sơ Đồ Kiến Trúc Toàn Cảnh](#2-sơ-đồ-kiến-trúc-toàn-cảnh)
3. [Luồng Xử Lý Dữ Liệu Chi Tiết](#3-luồng-xử-lý-dữ-liệu-chi-tiết)
4. [Cấu Trúc Mã Nguồn](#4-cấu-trúc-mã-nguồn)
5. [Chiến Lược Cải Thiện Toàn Diện Lên Top Leaderboard](#5-chiến-lược-cải-thiện-toàn-diện-lên-top-leaderboard)
6. [Kế Hoạch Nâng Cấp Mô Hình Qwen2.5-7B và 14B](#6-kế-hoạch-nâng-cấp-mô-hình-qwen25-7b-và-14b)
7. [Tiến Độ Benchmark và Điểm Số Thực Nghiệm](#7-tiến-độ-benchmark-và-điểm-số-thực-nghiệm)
8. [Hướng Dẫn Dành Cho Thành Viên Phát Triển](#8-hướng-dẫn-dành-cho-thành-viên-phát-triển)
9. [Đóng Gói Docker và Nộp Bài](#9-đóng-gói-docker-và-nộp-bài)

---

## 1. Triết Lý Thiết Kế và Bất Biến Toán Học

### 1.1 Hàm mục tiêu Penalized Accuracy (PA)
Độ đo đánh giá chính thức của bài toán DataMate:

$$
\text{PA} = \frac{\text{Correct} - \text{Wrong}}{N}
$$

- Trả lời **Đúng**: +1 điểm
- Trả lời **Sai**: -1 điểm
- **Từ chối trả lời (Abstain / Unanswerable)**: 0 điểm

> [!WARNING]
> **Quy luật bù trừ khốc liệt:** Một câu trả lời sai sẽ triệt tiêu trực tiếp một câu trả lời đúng. Nếu dự đoán ngẫu nhiên với độ tin cậy dưới 50%, kỳ vọng điểm số luôn là số âm. Do đó, nguyên tắc số một của hệ thống là: **"Chính xác tuyệt đối ở các câu giải được, và chủ động từ chối (Abstain) khi dữ liệu không đủ để bảo toàn điểm số."**

### 1.2 Nguyên lý Bất biến (Deterministic Invariant)
1. **Loại bỏ 100% ảo giác số học (Zero Number Hallucination):** LLM tuyệt đối không thực hiện các phép cộng, trừ, nhân, chia hay sinh số học tự do. Toàn bộ tính toán doanh thu, số lượng, tỷ trọng, công nợ đều do DuckDB và Pandas thực thi trực tiếp trên bộ nhớ in-memory.
2. **Kiến trúc Hybrid 2 tầng (Deterministic Execution + Semantic Planner):**
   - **Tầng P0 (Deterministic Domain Solvers):** Xử lý xác định theo tập luật nghiệp vụ SME (doanh thu, nhân viên, ca làm việc, công nợ POS, giá nhập bình quân). Tốc độ 5 - 10ms/câu, độ chính xác tuyệt đối.
   - **Tầng P1 (Fine-Tuned LLM Router):** Sử dụng mô hình ngôn ngữ lớn (Qwen2.5-7B / 14B) để dịch các câu hỏi ngôn ngữ tự nhiên phức tạp thành bản kế hoạch truy vấn có cấu trúc (Structured JSON Query Plan).
3. **Cơ chế Kiểm định Độc lập (Dual-Perspective Consistency Guard):** Kiểm tra rào chắn kiểu dữ liệu đầu ra và tính hợp lý của kết quả trước khi ghi nhận vào file nộp bài.

---

## 2. Sơ Đồ Kiến Trúc Toàn Cảnh

```mermaid
flowchart TD
    UserQ["Câu hỏi người dùng (Tiếng Việt SME)"] --> TemporalEngine["Temporal Engine (app/temporal.py)<br/>Chuẩn hóa ngày, Ca sáng/chiều, MTD/YoY, Tết"]
    RawData["Dữ liệu SME gốc (.xlsx, .sqlite, .csv)"] --> Ingestion["Ingestion Engine (app/ingestion.py)<br/>Chuẩn hóa tiền tệ, trạng thái đơn, giờ giao dịch"]
    
    Ingestion --> DuckDB[("DuckDB In-Memory Engine<br/>Virtual Views: sales, purchase, debt, inventory")]
    
    UserQ --> Router{"Semantic Router & Schema Guard"}
    TemporalEngine --> Router
    
    Router -->|"Dữ liệu không hỗ trợ"| Abstain["Abstain Governor<br/>type: unanswerable (0 điểm)"]
    Router -->|"Mẫu nghiệp vụ xác định"| RuleSolvers["Domain Solvers (P0)<br/>Doanh thu, nhân viên, ca làm, nợ POS, threshold"]
    Router -->|"Câu hỏi phức tạp / Long-tail"| FineTunedLLM["Fine-Tuned LLM (P1)<br/>Qwen2.5-7B / 14B JSON Query Router"]
    
    FineTunedLLM -->|"Bản kế hoạch JSON"| DuckDB
    RuleSolvers -->|"Verified SQL / Pandas Plan"| DuckDB
    
    DuckDB --> RawResult["Kết quả tính toán số học xác định"]
    RawResult --> Verifier["DPC Verifier & Sanity Guard (app/verifier.py)<br/>Kiểm tra kiểu dữ liệu, biên giá trị"]
    
    Verifier -->|"Không đạt chuẩn"| Abstain
    Verifier -->|"Đạt chuẩn"| Output["File nộp bài submission.jsonl<br/>id, type, answer"]
```

---

## 3. Luồng Xử Lý Dữ Liệu Chi Tiết

### Bước 1: Nạp và Chuẩn Hóa Đa Định Dạng (Ingestion & Canonicalization)
- **Hỗ trợ 3 họ định dạng:** SQLite (`.sqlite`), Excel đa sheet (`.xlsx`), CSV (`.csv`).
- **Chuẩn hóa tiền tệ viết tắt tiếng Việt (`parse_numeric`):** Chuyển đổi chính xác các dạng `1tr190` -> `1,190,000.0`, `1tr040` -> `1,040,000.0`, `50k5` -> `50,500.0`, `2.5tr` -> `2,500,000.0`. Loại bỏ nguy cơ lệch 1.000 lần do xóa chữ ngây thơ.
- **Khử nhập nhằng ngày tháng Excel và tối đa hóa phương sai giờ:**
  - Nhận diện số nguyên Serial Date trong Excel (ví dụ `45658` -> `2025-01-01`).
  - Khi một bảng có nhiều cột thời gian, tự động chọn cột có số lượng giờ phân biệt lớn nhất (`nunique(hour) > 1`), phục vụ phân tích chính xác theo ca sáng (`06:00 - 13:59`) và ca chiều (`14:00 - 21:59`).
- **Chuẩn hóa trạng thái đơn hàng (`canonical_status`):** Phân loại chuẩn xác 4 trạng thái: `hoàn thành`, `huỷ`, `trả hàng`, `đang giao`. Áp dụng nghiêm ngặt luật cấp đơn: loại bỏ toàn bộ đơn hàng nếu có dòng bị huỷ hoặc trả hàng.
- **Trích xuất thông tin nhân viên (`_seller`):** Thống nhất trường nhân viên từ SQLite (`don_hang.manhanvien`) và Excel (`Mã NV bán`, `Người bán`) để phục vụ các bài toán hiệu suất nhân sự.

### Bước 2: Phân Tích Thời Gian Ngữ Nghĩa (Temporal Engine)
- Tự động đối chiếu câu hỏi với trường mốc thời gian `as_of_date`:
  - Ngày tương đối: `hôm nay`, `hôm qua`, `tuần này`, `tuần trước`, `tháng trước`.
  - Phân ca làm việc: `ca sáng` (06:00 - 13:59), `ca chiều` (14:00 - 21:59).
  - Tra cứu lịch âm dịp Tết thông qua file `calendar.csv` (từ 23 tháng Chạp đến mùng 10 tháng Giêng).

### Bước 3: Phân Luồng Ý Định và Lập Kế Hoạch (Planning & Routing)
- **Schema Guard:** Phát hiện các câu hỏi nằm ngoài phạm vi lưu trữ của phần mềm (như hỏi địa chỉ nhà, đánh giá sao shipper, lý do huỷ đơn) -> Trả về `unanswerable` ngay lập tức để nhận 0 điểm an toàn.
- **Domain Solvers (P0):** Xử lý tức thì các câu hỏi về doanh thu theo nhân viên, tỷ trọng kênh bán, số ngày đạt mốc doanh thu, công nợ POS, giá nhập bình quân.
- **Fine-Tuned LLM Router (P1):** Chuyển dịch các câu hỏi đa tầng phức tạp thành JSON Query Plan thực thi trên DuckDB.

### Bước 4: Thực Thi Xác Định Trên DuckDB (Deterministic Execution)
- DuckDB thực thi câu lệnh truy vấn trực tiếp trên bộ nhớ RAM in-memory.
- Tốc độ xử lý cực nhanh: trung bình 15 - 30ms/câu.

### Bước 5: Kiểm Định Nhất Quán và Xuất Kết Quả (DPC Verification & Output)
- Kiểm tra kiểu dữ liệu đầu ra: đối chiếu với `expected_type` (`number`, `percent`, `string`, `list`, `date`, `boolean`, `table`, `unanswerable`).
- Kiểm tra biên giá trị (Sanity Check): Tỷ lệ % phải nằm trong khoảng $[0, 100]\%$, doanh thu không được âm.
- Xuất file kết quả chuẩn `submission.jsonl` theo yêu cầu của Ban tổ chức.

---

## 4. Cấu Trúc Mã Nguồn

```text
THIZALO/
|-- app/                              # Gói mã nguồn trung tâm
|   |-- ingestion.py                  # Đọc & chuẩn hóa dữ liệu đa định dạng (.sqlite, .xlsx, .csv)
|   |-- temporal.py                   # Xử lý thời gian tiếng Việt, ca làm việc (6-14h, 14-22h), Tết
|   |-- planner.py                    # Bộ điều hướng ý định & sinh kế hoạch truy vấn
|   |-- domain_solvers.py             # Các solver nghiệp vụ chuyên sâu (Cà phê, Nhà thuốc, VLXD, Nợ)
|   |-- decision.py                   # Bộ điều phối ngưỡng tin cậy & quyết định trả lời / từ chối
|   |-- verifier.py                   # Bộ kiểm định nhất quán DPC & Type Guard
|   |-- output.py                     # Định dạng xuất dữ liệu submission.jsonl chuẩn BTC
|   |-- llm_client.py                 # Pipeline nạp mô hình Qwen2.5 offline (hỗ trợ 1.5B, 7B, 14B)
|   |-- schema_resolver.py            # Trích xuất và khám phá schema các bảng dữ liệu
|   |-- config.py                     # Cấu hình tham số hệ thống
|   `-- main.py                       # Điểm khởi chạy chính cho Docker / CLI
|-- scripts/                          # Bộ công cụ đánh giá & kiểm thử
|   |-- deep_audit.py                 # Engine chạy audit toàn diện đa luồng (Train / Public Test)
|   |-- check_audit_progress.py       # Dashboard theo dõi tiến độ audit thời gian thực
|   |-- test_v6_improvements.py       # Bộ kiểm thử hồi quy v6 (15 câu trọng điểm)
|   |-- test_v8_improvements.py       # Bộ kiểm thử cải tiến v8 (14 câu doanh nghiệp mục tiêu)
|   |-- calibrate_threshold.py        # Tối ưu hóa ngưỡng tin cậy PA
|   `-- verify_submission.py          # Kiểm tra tính toàn vẹn và định dạng file nộp bài
|-- tests/                            # Unit tests hệ thống
|   |-- test_competition_fixes.py     # Kiểm thử các ca biên của cuộc thi
|   |-- test_temporal.py              # Kiểm thử bộ xử lý thời gian
|   `-- test_type_guard.py            # Kiểm thử bộ rào chắn kiểu dữ liệu
|-- upload_for_training/              # Notebook và hướng dẫn huấn luyện LoRA trên Colab
|   |-- Train_Qwen_Round2_TextToPlan.ipynb
|   `-- README_COLAB_VERIFIED.md
|-- ARCHITECTURE_AND_ALGORITHMS.md    # Đặc tả chi tiết toàn bộ thuật toán và ánh xạ Rulebook
|-- requirements.txt                  # Danh mục thư viện phụ thuộc
`-- README.md                         # Tài liệu tổng quan hệ thống
```

---

## 5. Chiến Lược Cải Thiện Toàn Diện Lên Top Leaderboard

Để vươn lên dẫn đầu bảng xếp hạng, toàn đội sẽ triển khai đồng bộ 4 mũi nhọn:

### 5.1 Cài Đặt 10 Luật Nghiệp Vụ Mới Từ Public Test Rulebook
Ban tổ chức đã công bố các luật mới trong `public_test/rulebook.md`. Đây là các điểm ăn trọn điểm số:
1. **Khách trung thành nhất:** Khách có nhiều ngày có mua hàng nhất trong kỳ (`COUNT(DISTINCT _order_date) DESC LIMIT 1`).
2. **Khách sộp nhất:** Khách có giá trị trung bình một đơn cao nhất, chỉ xét khách có từ 3 đơn trở lên trong kỳ (`HAVING count(_order_id) >= 3 ORDER BY avg_amount DESC LIMIT 1`).
3. **Khách hay đổi ý nhất:** Khách có nhiều đơn huỷ nhất trong kỳ.
4. **Mặt hàng được ưa chuộng nhất:** Mặt hàng xuất hiện trong nhiều đơn nhất trong kỳ (`COUNT(DISTINCT _order_id) DESC LIMIT 1`).
5. **Nhân viên / thợ chăm chỉ nhất:** Người có nhiều ngày làm việc nhất trong kỳ (ngày có ít nhất 1 đơn bán).
6. **Ngày đắt khách nhất:** Ngày có nhiều đơn hàng nhất trong kỳ.
7. **Giờ cao điểm:** Khung 1 giờ tròn có nhiều đơn nhất. Đáp án là giờ bắt đầu khung (type: `number`).
8. **Nhà cung cấp chính:** Nhà cung cấp có nhiều phiếu nhập nhất trong kỳ (bỏ phiếu huỷ), khác với nhà cung cấp nhập nhiều tiền nhất.
9. **Báo cáo tiền mặt theo ca:** Chỉ ghi nhận tiền mặt theo giờ thu tiền thực tế, bao gồm cả tiền khách trả nợ.
10. **Topping cà phê ghi chung ô:** Topping và món chính tính là hai mặt hàng riêng biệt.

### 5.2 Bộ Điều Khiển Từ Chối Thông Minh (Smart Abstain Governor)
- **Mục tiêu:** Chuyển hóa toàn bộ các câu trả lời sai tiềm ẩn thành `unanswerable` (0 điểm) để không bị trừ -1 điểm.
- **Quy tắc từ chối bắt buộc:**
  - Khoảng thời gian hỏi nằm hoàn toàn ngoài dữ liệu lịch sử của shop -> `unanswerable` (không được trả về 0).
  - Câu hỏi truy vấn trường thông tin shop không lưu trữ (địa chỉ, chiết khấu đơn lẻ khi chỉ có chiết khấu tổng, đánh giá) -> `unanswerable`.
  - Kết quả tính toán bị lệch kiểu dữ liệu hoặc không vượt qua Sanity Guard -> tự động chuyển sang `unanswerable`.

---

## 6. Kế Hoạch Nâng Cấp Mô Hình Qwen2.5-7B và 14B

Luật thi cho phép sử dụng mô hình có quy mô lên tới 15 tỷ tham số (LLM <= 15B). Thay vì dùng mô hình nhỏ 1.5B, chúng ta sẽ nâng cấp lên dòng mô hình mạnh nhất thế giới hiện nay ở phân khúc này:

### 6.1 So Sánh Các Lựa Chọn
- **Qwen2.5-7B-Instruct (Ưu tiên số 1):** Khả năng hiểu tiếng Việt và tư duy logic vượt bậc. Khi lượng tử hóa 4-bit chỉ tốn khoảng 5GB VRAM, chạy siêu tốc trên cả GPU T4 và máy trạm cục bộ.
- **Qwen2.5-Coder-7B-Instruct:** Tối ưu hóa chuyên biệt cho sinh cấu trúc mã và truy vấn SQL/JSON, hầu như không bao giờ sinh sai cú pháp.
- **Qwen2.5-14B-Instruct (Trùm cuối chạm trần 15B):** Năng lực suy luận ngang ngửa GPT-4o-mini, giải quyết trọn vẹn các câu hỏi phức tạp nhất của SME. Nén AWQ/GGUF 4-bit chỉ tốn khoảng 9GB VRAM.

### 6.2 Định Dạng Huấn Luyện Structured JSON Router
Mô hình được huấn luyện để đóng vai trò dịch thuật câu hỏi thành Query Plan chứ không đoán số:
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

## 7. Tiến Độ Benchmark và Điểm Số Thực Nghiệm

| Phiên bản | Số câu Đúng | Số câu Sai | Số câu Từ chối | Penalized Accuracy (PA) | Ghi chú kỹ thuật |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline ban đầu** | 939 | 1,431 | 630 | **-0.1640** | LLM đoán mò dẫn đến bị trừ điểm nặng |
| **Audit v5** | 1,644 | 962 | 394 | **+0.2273** | Đưa DuckDB engine vào tính toán xác định |
| **Audit v7** | 1,840 | 708 | 452 | **+0.3773** | Xử lý nợ POS, giá nhập bình quân, định dạng 1tr040 |
| **Targeted v8 Suite** | 13 / 14 Pass | 1 / 14 | 0 | **92.9% Pass Rate** | Chuẩn hóa trạng thái đơn, seller, giờ theo ca |
| **Mục tiêu (v8 + 7B/14B LoRA)** | **> 2,200** | **< 350** | **~ 450** | **>= +0.6000** | Sẵn sàng tranh chấp Top 1 - Top 3 Leaderboard |

---

## 8. Hướng Dẫn Dành Cho Thành Viên Phát Triển

### 8.1 Cài đặt môi trường
```bash
# Khởi tạo virtual environment
python -m venv .venv
source .venv/bin/activate  # Trên Windows: .venv\Scripts\activate

# Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
```

### 8.2 Chạy bộ kiểm thử hồi quy
```bash
# Kiểm tra bộ test cải tiến v8 (14 câu mục tiêu)
python scripts/test_v8_improvements.py

# Kiểm tra bộ test hồi quy v6 (15 câu)
python scripts/test_v6_improvements.py
```

### 8.3 Chạy đánh giá toàn diện tập Train (3.000 câu)
```bash
# Chạy audit đa luồng xuất kết quả vào thư mục result/audit_v8
python scripts/deep_audit.py --out result/audit_v8

# Mở terminal khác để theo dõi tiến độ thời gian thực
python scripts/check_audit_progress.py --dir result/audit_v8
```

---

## 9. Đóng Gói Docker và Nộp Bài

Hệ thống được thiết kế theo tiêu chuẩn nhất quán của Zalo AI Challenge:
- Nhận đầu vào đường dẫn thư mục dữ liệu qua tham số dòng lệnh.
- Xuất file duy nhất `submission.jsonl` chứa các dòng kết quả hợp lệ.
- Vận hành **hoàn toàn offline**, tuyệt đối không truy cập mạng internet.

Kiểm tra tính hợp lệ của file nộp bài:
```bash
python scripts/verify_submission.py --file result/submission.jsonl
```

---

Xem chi tiết cài đặt toán học và mã nguồn giải thuật tại: **[ARCHITECTURE_AND_ALGORITHMS.md](ARCHITECTURE_AND_ALGORITHMS.md)**
