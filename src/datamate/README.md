# DataMate lab

Hệ thống trả lời câu hỏi dữ liệu SME (Zalo AI Challenge 2026), dựng theo sơ đồ kiến trúc của README gốc. Mọi code nằm trong `demo_lab/`; `app/` được gọi như thư viện, không sửa. Thiết kế từng bước: [PIPELINE.md](PIPELINE.md). Chi tiết hệ thống Đối Chiếu Kép 5 Tầng & Chuẩn Hóa Từ Lóng SME: [DUAL_TRACK_CONSENSUS.md](DUAL_TRACK_CONSENSUS.md).

```
câu hỏi → 1 chuẩn hoá → 2 kỳ hỏi → 3 schema guard & router ─┬─ không hỗ trợ ─────────────► unanswerable
                                                             ├─ 4a P0 (solver luật) ─────┐
                                                             └─ 4b LLM → QuerySpec ──────┤
                                       5 tính toán (DuckDB / rulebook) → 6 verifier + DPC → 7 đáp án / abstain
```

## Thư mục

```
demo_lab/
├── DataMate_Lab.ipynb   notebook: chạy và quan sát mọi bước (bắt đầu từ đây)
├── DUAL_TRACK_CONSENSUS.md tài liệu chi tiết Đối Chiếu Kép 5 Tầng & Chuẩn Hóa Từ Lóng SME
├── PIPELINE.md          thiết kế từng bước pipeline và cơ chế đối chiếu DPC
├── pipeline.py          ghép các bước; build_pipeline, load_model, write_submission, stages
├── runlog.py            log của mọi lần chạy: console, sự kiện từng câu, thời gian từng bước, CPU/RAM/GPU
├── logs/                thư mục log, mỗi lần chạy một thư mục con (Git ignore)
├── paths.py             đường dẫn repo, train/, resources/, thư mục kết quả
├── ingest/              A–B  đọc file shop, README của BTC, hồ sơ shop, view nghiệp vụ trên DuckDB
├── question/            1    chuẩn hoá câu (teencode, thiếu dấu), gắn tên hàng / khách
├── guard/               3,6,7 schema guard, router, verifier; spec_check: spec trái chữ của câu hỏi
│                             (hỏi số ly mà tính tiền, nói "nhóm X" mà không lọc nhóm, lọc giá trị câu không nói)
│                             thì hỏi lại mô hình một lần, vẫn trái thì bỏ trống
├── p0/                  4a   solver P0 (app/planner.py + view solver của lab)
├── llm/                 4b   nạp mô hình, prompt, QuerySpec, chọn luật rulebook liên quan
├── engine/              5    QuerySpec → SQL DuckDB; đường rulebook (Pandas); nợ, tồn, lô; đối chiếu DPC;
│                             luật đọc từ câu cho sổ riêng (trả góp, sửa xe, điện thoại, sổ giao hàng, sổ hạn nợ)
├── evaluation/          chia split theo shop, chạy một split, chấm điểm, so cách điều hướng, so sánh mô hình
├── scripts/             lệnh dòng lệnh (mỗi file chỉ gọi hàm ở trên)
├── tests/               unit test
└── resources/           bảng tin cậy của router, từ vựng câu hỏi
```

## Cài đặt (Windows, GPU NVIDIA)

1. Cần `uv` trên PATH.
2. Chạy `demo_lab/setup_local.ps1`: tạo `.venv` ở gốc repo, cài PyTorch CUDA, các gói trong `requirements-local.txt` (gồm JupyterLab) và kernel `DataMate Local GPU`.
3. Lần đầu chạy LLM sẽ tải weights Qwen3-4B (~8 GB). Mô hình chiếm khoảng 8 GB VRAM; đã chạy trên RTX 4060 Ti 16 GB.

## Chạy bằng notebook

```bash
powershell -ExecutionPolicy Bypass -File demo_lab/open_lab.ps1
```

Hoặc mở `demo_lab/DataMate_Lab.ipynb` trong VS Code, chọn kernel `DataMate Local GPU`. Các mục:

| Mục | Làm gì |
|---|---|
| 0 | Nạp code, kiểm tra GPU |
| 1 | Số câu mỗi split, số câu mỗi shop |
| 2 | Một shop qua mắt hệ thống: bảng, cột, mô tả, view DuckDB; truy vấn SQL thử |
| 3 | Nạp mô hình một lần (`USE_LLM = False` để chạy không GPU) |
| 4 | Hỏi một câu, xem bảng 7 bước: kỳ hỏi, router chọn nhánh nào, P0 trả lời gì, LLM viết spec gì, verifier, đáp án |
| 5 | Chạy một mẫu split train, lọc câu sai, mở chi tiết từng câu sai |
| 6 | Đo validation / internal_test (chỉ số tổng); bảng mọi lần chạy |
| 7 | So sánh các mô hình ngôn ngữ trên cùng một mẫu câu: PA, độ chính xác nhánh LLM, tỉ lệ spec hợp lệ, tốc độ, VRAM |
| 8 | So các cách điều hướng trên log train |
| 9 | Tạo file nộp bài cho một bộ đề |

## Chạy bằng dòng lệnh

Mọi lệnh chạy từ **gốc repo** bằng Python của `.venv` (máy không có `python` hệ thống).

| Việc | Lệnh |
|---|---|
| Hỏi một câu, in từng bước | `.venv/Scripts/python.exe src/demo_lab/scripts/ask.py --shop biz_124 --as-of 2026-05-25 "Tháng 3/2026 doanh thu bao nhiêu?"` (thêm `--p0-only` để không cần GPU) |
| Tạo file nộp | `.venv/Scripts/python.exe src/demo_lab/scripts/submit.py --set-dir public_test --out result/submission.jsonl` |
| Cả luồng trên split train | `.venv/Scripts/python.exe src/demo_lab/scripts/run_pipeline.py --split train --limit 300 --policy llm_first` |
| Cả luồng trên tập giữ lại | `.venv/Scripts/python.exe src/demo_lab/scripts/run_pipeline.py --split validation --policy router` |
| So các cách điều hướng | `.venv/Scripts/python.exe src/demo_lab/scripts/policy_sim.py .cache/datamate_lab/<run>/trace.jsonl` |
| Học lại bảng tin cậy của router | `.venv/Scripts/python.exe training_code/data_generation/p0_records.py --split train` |
| Kiểm tra executor theo luật | `.venv/Scripts/python.exe src/demo_lab/scripts/plan_check.py` |
| Dựng lại từ vựng câu hỏi | `.venv/Scripts/python.exe training_code/data_generation/build_question_vocab.py` |
| Unit test (không GPU) | `.venv/Scripts/python.exe -m unittest discover -s demo_lab/tests -t .` |

- `--policy`: `router` (mặc định: P0 khi đáng tin, còn lại LLM), `llm_first`, `p0_first`, `p0_only`. `--model`: `Qwen3-4B` (mặc định), `Qwen2.5-1.5B`, `Phi-4-mini`, `Gemma-4-E2B`.
- Qwen3-4B mặc định gộp adapter LoRA `models/finetune-20261031T223852Z` (`pipeline.DEFAULT_LORA`). Thư mục checkpoints không nằm trong git: máy không có adapter thì chạy mô hình gốc và in một dòng báo. `--no-lora` chạy mô hình gốc, `--lora-path <thư mục>` chọn adapter khác.
- `submit.py` dùng `rulebook.md`, `calendar.csv`, `data/` của chính bộ đề, nên bộ private (shop, ngành mới) chạy y như vậy; ghi thêm `<out>.log.jsonl` từng câu; thời gian, tài nguyên và tổng kết lượt chạy nằm ở log hệ thống (bên dưới). Câu nào lỗi thành `abstain`, lượt chạy không dừng.
- Kết quả các lần chạy: `.cache/datamate_lab/<run>/` (Git ignore).

## Mô hình vai trò cột (tuỳ chọn)

Khi luật đọc README / tên cột / giá trị không tìm ra kênh bán, hình thức thanh toán, nhóm khách, nhân viên, nhóm hàng (bảng bán, danh mục hàng, danh sách khách), một adapter LoRA riêng (`columns`, `llm/column_roles.py`) đọc tên cột, mô tả README của cột (nếu có, luật không đọc ra vai trò), giá trị mẫu và các cột cùng bảng, trả về vai trò. Cột mô hình chọn chỉ được dùng khi dữ liệu qua kiểm chứng (vài nhãn chữ, không phải tiền / chữ tự do / một hằng, không trùng tên khách / hàng của cột khác); câu trả lời lưu cache theo prompt. Tắt mặc định; bật bằng `DATAMATE_COLUMN_LLM_URL=http://localhost:8000/v1` (`DATAMATE_COLUMN_MODEL=base`: mô hình gốc few-shot).

| Lệnh | |
|---|---|
| Sinh dữ liệu (cột README mô tả + cột luật nhận ra, mỗi cột 3 dạng: có mô tả / chỉ tên / tên vô nghĩa) | `.venv/Scripts/python.exe training_code/data_generation/column_roles.py build` |
| Train adapter (môi trường train) | `.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py --dataset .cache/datamate_lab/column_roles/train.jsonl --output models/columns-latest --max-seq-len 1536 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4` |
| Chấm trên shop giữ lại (server đang chạy) | `.venv/Scripts/python.exe training_code/data_generation/column_roles.py eval --model columns` (`--model base`: mốc so sánh) |

`vllm_wsl.sh serve` phục vụ adapter này tên `columns` cạnh `datamate` khi có `models/columns-latest`. Train trên 18 shop train, chấm trên 12 shop validation + internal_test (2026-11-04): mô hình gốc few-shot 91,8%, adapter 99,7% (865 cột); robustness `undescribed` trên 12 shop giữ lại: 5/12 không đổi khi tắt, 12/12 khi bật; `reworded` (tên cột "Cột k", mô tả README viết bằng lời luật không đọc) trên 7 shop giữ lại có cột như vậy: 0/7 khi tắt, 7/7 khi bật.

## Bộ câu hỏi tổng hợp theo rulebook

Câu hỏi train chỉ phủ một số dạng; rulebook còn định nghĩa những dạng shop khác hay hỏi ("bán được bao nhiêu lon" §3, giờ cao điểm, tháng nào cao nhất trong 3 tháng, doanh thu từng tháng, có tăng liên tục không, từ đầu năm tới chừ, mấy đơn tiền hàng từ X trở lên, mấy ngày đạt X, mặt hàng ế, mặt hàng có trong ít nhất N đơn, so cùng kỳ, Tết, khách / mặt hàng xếp hạng, số lượng quy về đơn vị cơ bản, "tháng ba"...). `scripts/synth_questions.py` sinh các câu này trên shop train, đáp án tính từ sales context theo định nghĩa rulebook (câu có đáp án hoà bị bỏ), nhiều mẫu câu, tháng / tiền viết nhiều kiểu, một phần không dấu hoặc viết tắt. Câu được chia theo shop như labeled split: phần `train` để huấn luyện, phần `validation` / `internal_test` để đo khả năng gặp dạng câu lạ trên shop lạ. Đầu ra ở `.cache/datamate_lab/synth/<split>/` (questions, answers, families), không commit.

| Lệnh | |
|---|---|
| Sinh (2 câu mỗi dạng mỗi shop) | `.venv/Scripts/python.exe training_code/data_generation/synth_questions.py --per-family 2` |
| Chấm P0 theo dạng câu | `.venv/Scripts/python.exe training_code/data_generation/synth_questions.py --eval-p0 validation` |
| Chấm cả pipeline (server đang chạy) | `.venv/Scripts/python.exe src/demo_lab/scripts/run_pipeline.py --split validation --synthetic .cache/datamate_lab/synth/validation --policy router --backend vllm_api --vllm-url http://localhost:8000/v1` (report có `status_by_family`) |

## Log hệ thống

Mọi script ở `scripts/` (trừ `validate_submission.py`, viết để chạy độc lập, và `plan_check.py`) ghi một thư mục log mỗi lần chạy, kể cả `train_unsloth_lora.py` trong môi trường huấn luyện riêng (`runlog.py` chỉ dùng thư viện chuẩn; thêm sự kiện `train_step` mỗi lần trainer báo loss, learning rate, grad norm), `demo_lab/logs/<YYYYmmdd-HHMMSS>_<tên script>/`; đổi chỗ bằng biến môi trường `DATAMATE_LOG_DIR`.

| File | Nội dung |
|---|---|
| `console.log` | mọi dòng lượt chạy in ra (stdout, stderr) |
| `events.jsonl` | sự kiện có cấu trúc: `run_start`, `stage_start` / `stage_end`, `metric`, một `question` mỗi câu (router, P0, spec LLM, token, guard, nhánh, giây theo bước: `workspace`, `normalize`, `period`, `rule`, `p0`, `route`, `llm_parse`, `execute`, `guard`, `wait`), `perturbation` (robustness), `run_end` |
| `resources.jsonl` | mỗi 2 giây: CPU %, RAM của tiến trình (gồm tiến trình con), CPU %, RAM % của máy, bộ nhớ và % dùng GPU (`nvidia-smi`, gồm cả server vLLM) |
| `summary.json` | lệnh, commit git, giờ bắt đầu / kết thúc, trạng thái (`ok` / `error` kèm traceback / `interrupted`), thời gian từng giai đoạn, chỉ số (PA, số đúng / sai ...), tổng kết câu hỏi (loại đáp án, nhánh, giây theo bước: tổng / trung bình / p95 / max, lượt gọi LLM và token, lỗi), đỉnh và trung bình tài nguyên |

`demo_lab/logs/runs.jsonl` thêm một dòng mỗi lần chạy (tên, thư mục, giờ, số giây, trạng thái, commit, tham số) để xem lại lịch sử. Gọi pipeline ngoài một lượt chạy (notebook, test) thì không ghi gì.

## Quy tắc dữ liệu

- Phát triển chỉ dùng `train/` (30 shop, 3.000 câu có đáp án), chia theo shop thành train 1738 / validation 710 / internal_test 552 câu. Xem lỗi trên split train; validation và internal_test chỉ ghi số tổng.
- `public_test/` chỉ đưa vào ở bước tạo file nộp.
- Hệ thống không phụ thuộc tên shop, tên file hay ngành của train: bộ private có thể là shop và ngành chưa gặp.
- Scorer `evaluation/scoring.py`: đúng +1, sai −1, `abstain` 0, `unanswerable` là một đáp án (+1/−1). Không phải scorer BTC.

Code cũ không còn dùng (benchmark plan kiểu cũ, harvest, notebook cũ, trainer bản cũ) nằm ở `.cache/archive/demo_lab_old/` (Git ignore, không xoá).
