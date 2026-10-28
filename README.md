# 🚀 Zalo AI Challenge 2026 — DataMate Track
> **Trợ lý Phân tích Dữ liệu Doanh nghiệp SME Siêu Tốc & Xác Thực**  
> *Tuân thủ nghiêm ngặt chuẩn Docker Offline (Zero Internet, LLM $\le 15\text{B}$), tối ưu hóa hàm mục tiêu Penalized Accuracy (PA).*

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://python.org)
[![Engine](https://img.shields.io/badge/Engine-DuckDB%20%2B%20Pandas-orange.svg)](https://duckdb.org)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--1.5B--Instruct%20(LoRA)-purple.svg)](https://huggingface.co/Qwen)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

---

## 📑 Mục Lục
- [1. Triết Lý Thiết Kế & Bất Biến Toán Học](#-1-triết-lý-thiết-kế--bất-biến-toán-học)
- [2. Sơ Đồ Kiến Trúc Hệ Thống (Mermaid Diagram)](#-2-sơ-đồ-kiến-trúc-hệ-thống)
- [3. Cấu Trúc Mã Nguồn (Repository Layout)](#-3-cấu-trúc-mã-nguồn)
- [4. Bảng Tiến Độ Benchmark & Tăng Trưởng Điểm Số](#-4-bảng-tiến-độ-benchmark)
- [5. Bắt Đầu Nhanh (Quick Start Guide)](#-5-bắt-đầu-nhanh)
- [6. Đóng Gói Docker & Nộp Bài (Submission Ready)](#-6-đóng-gói-docker--nộp-bài)
- [7. Tài Liệu Thuật Toán Chi Tiết](#-7-tài-liệu-thuật-toán-chi-tiết)

---

## 🎯 1. Triết Lý Thiết Kế & Bất Biến Toán Học

### 1.1 Hàm mục tiêu Penalized Accuracy (PA)
Cuộc thi sử dụng thang điểm phạt:
$$\text{PA} = \frac{\text{Correct} - \text{Wrong}}{N}$$
- Trả lời **Đúng**: $+1$ điểm
- Trả lời **Sai**: $-1$ điểm
- **Từ chối (Abstain / Unanswerable)**: $0$ điểm

> [!CAUTION]
> **Quy luật bù trừ khốc liệt:** Một câu đoán bừa dẫn đến câu trả lời sai sẽ triệt tiêu trắng một câu làm đúng! Do đó, nguyên tắc sống còn là: **"Tuyệt đối không đoán mò số học, giải đúng xác thực và chủ động từ chối nếu dữ liệu không đủ."**

### 1.2 Nguyên lý Bất biến (Deterministic Invariant)
1. **Zero Hallucination Guarantee:** LLM tuyệt đối **KHÔNG** làm phép cộng, trừ, nhân, chia hay sinh số tự do. Toàn bộ các phép tính doanh thu, số lượng, tỷ trọng đều chạy bằng SQL xác định trên **DuckDB / Pandas**.
2. **Hybrid 2 Tầng (Deterministic + Semantic Router):**
   - **Tầng P0 (Deterministic Domain Solvers):** Xử lý tức thì các câu hỏi chuẩn hóa nghiệp vụ SME (doanh thu, nhân viên, ca sáng/chiều, nợ POS, giá nhập bình quân).
   - **Tầng P1 (Fine-Tuned LoRA Router):** Sử dụng `Qwen2.5-1.5B-Instruct` để chuyển dịch ngôn ngữ tự nhiên phức tạp thành **Structured JSON Query Plan** cho DuckDB thực thi.
3. **Cơ chế Kiểm định DPC (Dual-Perspective Consistency Guard):** Kiểm tra kiểu dữ liệu đầu ra và tính hợp lý của kết quả trước khi ghi file nộp bài.

---

## 🏗️ 2. Sơ Đồ Kiến Trúc Hệ Thống

```mermaid
flowchart TD
    UserQ["User Question (Tiếng Việt SME)"] --> TemporalEngine["Temporal Engine<br/>(Chuẩn hóa thời gian, Ca sáng/chiều, MTD/YoY)"]
    RawData["Raw SME Data<br/>(.xlsx, .sqlite, .csv)"] --> Ingestion["Ingestion & Canonicalization<br/>(Chuẩn hóa đơn vị tiền tệ, trạng thái đơn, giờ giao dịch)"]
    
    Ingestion --> DuckDB[("DuckDB In-Memory Engine<br/>(Sales View, Purchase View, Debt View)")]
    
    UserQ --> Router{"Semantic Router & Schema Guard"}
    TemporalEngine --> Router
    
    Router -->|"Dữ liệu không hỗ trợ<br/>(Địa chỉ, đánh giá, review)"| Abstain["Abstain (Không trả lời)<br/>(Score: 0 - Không bị trừ điểm)"]
    Router -->|"Pattern xác định rõ"| RuleSolvers["Domain Solvers & Rules<br/>(Doanh thu, nhân viên, ca làm, nợ, giá nhập)"]
    Router -->|"Long-tail NLP Intent"| FineTunedLLM["Fine-Tuned LLM (Qwen2.5-1.5B)<br/>(Structured JSON Query Planner)"]
    
    FineTunedLLM -->|"Executable Query Plan"| DuckDB
    RuleSolvers -->|"Verified SQL / Pandas Plan"| DuckDB
    
    DuckDB --> RawResult["Raw Computation Result"]
    RawResult --> Verifier["DPC Verifier & Sanity Guard<br/>(Kiểm tra kiểu dữ liệu, biên giá trị)"]
    
    Verifier --> Output["Final Submission JSONL<br/>(ID, Type, Answer)"]
```

---

## 📂 3. Cấu Trúc Mã Nguồn

```text
THIZALO/
├── app/                              # Core Engine Package
│   ├── ingestion.py                  # Multi-format Ingestion (.sqlite, .xlsx, .csv) & Normalization
│   ├── temporal.py                   # Vietnamese Temporal Parsing & Shift Boundary (6-14h, 14-22h)
│   ├── planner.py                    # Semantic Intent Routing & Query Execution Engine
│   ├── domain_solvers.py             # Specialized Solvers (Coffee, Pharmacy, Construction, Debt)
│   ├── decision.py                   # Strategic Threshold Decision & Confidence Governor
│   ├── verifier.py                   # Dual-Perspective Consistency & Sanity Type Guard
│   ├── output.py                     # Official Submission JSONL Serializer
│   ├── llm_client.py                 # Offline HuggingFace / VLLM / Llama-cpp Pipeline
│   ├── schema_resolver.py            # Dynamic Schema Discovery across SME tables
│   ├── config.py                     # Runtime Configuration & Execution Flags
│   └── main.py                       # CLI / Docker Entrypoint
├── scripts/                          # Production Benchmarks & Tooling
│   ├── deep_audit.py                 # Multi-threaded Deep Audit Engine (Train / Public)
│   ├── check_audit_progress.py       # Real-time Terminal Dashboard for Audits
│   ├── test_v6_improvements.py       # Regression Test Suite v6 (15 core questions)
│   ├── test_v8_improvements.py       # Improvement Suite v8 (14 target enterprise queries)
│   ├── calibrate_threshold.py        # PA Confidence Threshold Optimizer
│   └── verify_submission.py          # Format & Integrity Verifier for Submission JSONL
├── tests/                            # Unit & Integration Tests
│   ├── test_competition_fixes.py     # Verification for Competition Edge Cases
│   ├── test_temporal.py              # Temporal Engine Unit Tests
│   └── test_type_guard.py            # Type Guard Unit Tests
├── upload_for_training/              # Training Notebooks & Colab Setup
│   ├── Train_Qwen_Round2_TextToPlan.ipynb
│   └── README_COLAB_VERIFIED.md
├── ARCHITECTURE_AND_ALGORITHMS.md    # Exhaustive Technical & Algorithmic Documentation
├── requirements.txt                  # Python Production Dependencies
└── README.md                         # Main Project Overview
```

---

## 📈 4. Bảng Tiến Độ Benchmark

| Giai đoạn | Số câu Đúng | Số câu Sai | Số câu Từ chối | Penalized Accuracy (PA) | Bước nhảy Vọt |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline ban đầu** | 939 | 1.431 | 630 | **$-0.1640$** | Bị phạt điểm nặng do LLM đoán mò |
| **Audit v5** | 1.644 | 962 | 394 | **$+0.2273$** | Đưa DuckDB engine vào thực thi xác thực |
| **Audit v7** | 1.840 | 708 | 452 | **$+0.3773$** | Xử lý nợ POS, giá nhập bình quân, format 1tr040 |
| **Targeted v8 Suite** | $13/14$ Pass | $1/14$ Lệch nhẹ | $0$ | **$92.9\%$ Pass Rate** | Chuẩn hóa trạng thái đơn hàng, seller, ca làm |
| **Mục tiêu Cuối (v8 + LoRA)** | **> 2.100** | **< 450** | **~ 400** | **$\ge +0.5000$** | Sẵn sàng tranh chấp Top Leaderboard |

---

## ⚡ 5. Bắt Đầu Nhanh

### Cài đặt môi trường
```bash
# Tạo môi trường ảo
python -m venv .venv
source .venv/bin/activate  # Trên Windows: .venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt
```

### Chạy kiểm tra bộ test cải tiến v8
```bash
python scripts/test_v8_improvements.py
```
*Kết quả mẫu:*
```text
================================================================================
TOTAL: 14 | PASS: 13 | FAIL: 1 | PASS RATE: 92.9%
================================================================================
```

### Chạy Audit đánh giá toàn bộ 3.000 câu
```bash
python scripts/deep_audit.py --out result/audit_v8
```

---

## 🐳 6. Đóng Gói Docker & Nộp Bài

Quy trình nộp bài tuân thủ nghiêm ngặt quy chế Zalo AI Challenge:
- File thực thi nhận đầu vào thư mục dữ liệu qua biến dòng lệnh.
- Xuất file kết quả duy nhất `submission.jsonl`.
- Đảm bảo **hoàn toàn offline**, không gửi request ra ngoài internet.

Lệnh chạy kiểm tra định dạng submission:
```bash
python scripts/verify_submission.py --file result/submission.jsonl
```

---

## 📖 7. Tài Liệu Thuật Toán Chi Tiết

Mọi công thức toán học, mã giả và chi tiết cài đặt 11 thuật toán (Currency Normalizer, Hour Variance Maximization, POS Debt Reconciliation, Staff Attribution, Fuzzy Product Matching,...) được trình bày đầy đủ tại:  
👉 **[ARCHITECTURE_AND_ALGORITHMS.md](ARCHITECTURE_AND_ALGORITHMS.md)**
