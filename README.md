# Zalo AI Challenge 2026 - DataMate Track
> **Offline SME Business Analytical Engine**  
> He thong Tro ly Phan tich Du lieu Doanh nghiep SME Offline, toi uu hoa Penalized Accuracy (PA) va tuan thu nghiem ngat quy che Docker Offline (Zero Internet, LLM <= 15B).

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://python.org)
[![Engine](https://img.shields.io/badge/Engine-DuckDB%20%2B%20Pandas-orange.svg)](https://duckdb.org)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--1.5B--Instruct%20(LoRA)-purple.svg)](https://huggingface.co/Qwen)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

---

## Muc Luc
1. [Triet Ly Thiet Ke va Bat Bien Toan Hoc](#1-triet-ly-thiet-ke-va-bat-bien-toan-hoc)
2. [So Do Kien Truc He Thong](#2-so-do-kien-truc-he-thong)
3. [Cau Truc Ma Nguon](#3-cau-truc-ma-nguon)
4. [Tien Do Benchmark va Tang Truong Diem So](#4-tien-do-benchmark-va-tang-truong-diem-so)
5. [Huong Dan Khoi Chay Nhanh](#5-huong-dan-khoi-chay-nhanh)
6. [Quy Trinh Dong Goi Docker va Nop Bai](#6-quy-trinh-dong-goi-docker-va-nop-bai)
7. [Tai Lieu Thuat Toan Chuyen Sau](#7-tai-lieu-thuat-toan-chuyen-sau)

---

## 1. Triet Ly Thiet Ke va Bat Bien Toan Hoc

### 1.1 Ham muc tieu Penalized Accuracy (PA)
Diem so danh gia cua cuoc thi duoc xac dinh boi cong thuc:

$$
\text{PA} = \frac{\text{Correct} - \text{Wrong}}{N}
$$

- Tra loi **Dung**: +1 diem
- Tra loi **Sai**: -1 diem
- **Tu choi tra loi (Abstain / Unanswerable)**: 0 diem

> [!WARNING]
> **He qua cua ham diem phat:** Moi cau tra loi sai se triet tieu truc tiep mot cau lam dung. Viec doan mo khi do tin cay duoi 50% co ky vong diem so am. Do do, nguyen tac bat bien cua he thong la: **"Chinh xac tuyet doi o cac cau tinh duoc, chu dong tu choi (Abstain) khi thieu du lieu de bao ve diem so."**

### 1.2 Nguyen ly Bat bien (Deterministic Invariant)
1. **Zero Hallucination:** LLM tuyet doi khong tinh toan so hoc truc tiep. Toan bo phep tinh doanh thu, san luong, cong no, ty trong deu duoc tinh toan xac dinh bang SQL tren DuckDB / Pandas in-memory.
2. **Kien truc 2 tang (Deterministic + Semantic Router):**
   - **Tang P0 (Domain Solvers):** Xu ly xac dinh theo luat nghiep vu SME (doanh thu, nhan vien, ca sang/chieu, cong no POS, gia nhap binh quan).
   - **Tang P1 (LoRA Router):** Mo hinh Qwen2.5-1.5B phan tich cau hoi phuc tap va sinh Structured JSON Query Plan cho DuckDB thuc thi.
3. **Kiem dinh DPC (Dual-Perspective Consistency Guard):** Kiem tra kieu du lieu dau ra va tinh hop ly cua gia tri truoc khi ghi file ket qua.

---

## 2. So Do Kien Truc He Thong

```mermaid
flowchart TD
    UserQ["Cau hoi nguoi dung (Tieng Viet SME)"] --> TemporalEngine["Temporal Engine<br/>(Chuan hoa ngay, Ca sang/chieu, MTD/YoY)"]
    RawData["Du lieu SME goc<br/>(.xlsx, .sqlite, .csv)"] --> Ingestion["Ingestion Engine<br/>(Chuan hoa so tien, trang thai, gio giao dich)"]
    
    Ingestion --> DuckDB[("DuckDB In-Memory Engine<br/>(Virtual Views: sales, purchase, debt)")]
    
    UserQ --> Router{"Semantic Router & Schema Guard"}
    TemporalEngine --> Router
    
    Router -->|"Cau ngoai pham vi du lieu"| Abstain["Abstain Governor<br/>(type: unanswerable - 0 diem)"]
    Router -->|"Mau nghiep vu xac dinh"| RuleSolvers["Domain Solvers (P0)<br/>(Doanh thu, nhan vien, ca lam, no POS)"]
    Router -->|"Cau hoi phuc tap / Long-tail"| FineTunedLLM["Fine-Tuned LLM Qwen2.5-1.5B (P1)<br/>(Structured JSON Query Planner)"]
    
    FineTunedLLM -->|"Executable Query Plan"| DuckDB
    RuleSolvers -->|"Verified SQL / Pandas Plan"| DuckDB
    
    DuckDB --> RawResult["Ket qua tinh toan so hoc xac dinh"]
    RawResult --> Verifier["DPC Verifier & Sanity Guard<br/>(Kiem tra kieu du lieu, bien gia tri)"]
    
    Verifier --> Output["Final Submission JSONL<br/>(id, type, answer)"]
```

---

## 3. Cau Truc Ma Nguon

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
|   |-- llm_client.py                 # Pipeline nạp mô hình Qwen2.5 LoRA offline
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
|-- ARCHITECTURE_AND_ALGORITHMS.md    # Đặc tả chi tiết 11 thuật toán và ánh xạ Rulebook
|-- requirements.txt                  # Danh mục thư viện phụ thuộc
`-- README.md                         # Tài liệu tổng quan hệ thống
```

---

## 4. Tien Do Benchmark va Tang Truong Diem So

| Phien ban | So cau Dung | So cau Sai | So cau Tu choi | Penalized Accuracy (PA) | Ghi chu ky thuat |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline ban dau** | 939 | 1,431 | 630 | **-0.1640** | LLM doan mo dan den bi phat diem nang |
| **Audit v5** | 1,644 | 962 | 394 | **+0.2273** | Dua DuckDB engine vao tinh toan xac dinh |
| **Audit v7** | 1,840 | 708 | 452 | **+0.3773** | Xy ly no POS, gia nhap binh quan, dinh dang 1tr040 |
| **Targeted v8 Suite** | 13 / 14 Pass | 1 / 14 | 0 | **92.9% Pass Rate** | Chuan hoa trang thai don, seller, gio theo ca |
| **Muc tieu (v8 + LoRA)** | **> 2,100** | **< 450** | **~ 400** | **>= +0.5000** | San sang tranh chap thu hang cao tren Leaderboard |

---

## 5. Huong Dan Khoi Chay Nhanh

### 5.1 Cai dat moi truong
```bash
# Khoi tao virtual environment
python -m venv .venv
source .venv/bin/activate  # Tren Windows: .venv\Scripts\activate

# Cai dat thu vien phu thuoc
pip install -r requirements.txt
```

### 5.2 Chay kiem thu hoi quy
```bash
# Kiem tra bo test cai tien v8 (14 cau muc tieu)
python scripts/test_v8_improvements.py

# Kiem tra bo test hoi quy v6 (15 cau)
python scripts/test_v6_improvements.py
```

### 5.3 Chay danh gia toan dien tap Train (3,000 cau)
```bash
# Chay audit da luong xuat ket qua vao thu muc result/audit_v8
python scripts/deep_audit.py --out result/audit_v8

# Mo terminal khac de theo doi tien do thoi gian thuc
python scripts/check_audit_progress.py --dir result/audit_v8
```

---

## 6. Quy Trinh Dong Goi Docker va Nop Bai

He thong thiet ke theo tieu chuan nhat quan cua Zalo AI Challenge:
- Nhan dau vao duong dan thu muc du lieu qua tham so dong lenh.
- Xuat file duy nhat `submission.jsonl` chua cac dong ket qua hop le.
- Van hanh **hoan toan offline**, khong truy cap mang internet.

Kiem tra tinh hop le cua file submission:
```bash
python scripts/verify_submission.py --file result/submission.jsonl
```

---

## 7. Tai Lieu Thuat Toan Chuyen Sau

Toan bo cong thuc toan hoc, ma gia va chi tiet cai dat 11 thuat toan cot loi duoc trinh bay chi tiet tai:  
Xem chi tiet tai: **[ARCHITECTURE_AND_ALGORITHMS.md](ARCHITECTURE_AND_ALGORITHMS.md)**
