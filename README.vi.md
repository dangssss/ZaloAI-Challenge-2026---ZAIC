# DataMate — Zalo AI Challenge 2026

Hệ thống trả lời câu hỏi kinh doanh của các shop nhỏ (tiếng Việt, thường gõ vội) trên chính
file dữ liệu của shop: CSV, Excel, SQLite, kèm README của BTC. Chạy hoàn toàn offline trong
một image Docker: các solver tất định làm phần tính toán, một mô hình ngôn ngữ nhỏ
(Qwen3-4B-Instruct với các adapter LoRA, phục vụ bằng vLLM, giải mã tham lam) đọc những câu
luật không đọc được.

Điểm là PA = (đúng − sai) / N: trả lời sai mất một điểm, `abstain` không mất gì. Mọi phần của
hệ thống xoay quanh điều đó: chỉ trả lời khi nhánh đưa ra đáp án đã chứng tỏ chính xác trên
các shop train, hoặc khi hai cách đọc độc lập khớp nhau; còn lại thì bỏ trống.

Đây là tài liệu mô tả hệ thống duy nhất (bản tiếng Anh: [README.md](README.md)). Lệnh huấn
luyện và tái lập nằm ở [training_code/README.vi.md](training_code/README.vi.md).

---

## 1. Cách làm

```
câu hỏi ─► 1 đọc câu hỏi ─► 2 kỳ hỏi ─► 3 luật theo chữ ───────────────────────────► đáp án
                                              │ (không khớp)
                                              ▼
                  4 solver P0 ─► 5 router ─┬─ không hỗ trợ (§7) ──────────────────► unanswerable
                                           ├─ P0 đáng tin ─► 6 kiểm chéo ─────┐
                                           └─ còn lại ─► 7 LLM parser ─► 8 đồng thuận
                                                                               │
                  9 guard cuối: tiêu chí (§7), intent view, một tên, định dạng (§9) ─► đáp án / abstain
file shop ─► A nạp dữ liệu ─► B view nghiệp vụ trên DuckDB (dùng ở 3, 4, 7, 8)
```

### A–B. Đọc dữ liệu shop (`src/datamate/ingest/`)

- `workspace.py` nạp mọi bảng của shop (`engine_core/ingestion.py`) và sửa những chỗ đọc
  sai: mã đơn, trạng thái, thành tiền lấy nhầm cột (`orders.py`), thuộc tính bán hàng bị bỏ
  trống (`attributes.py`), topping ghi chung ô với món (`toppings.py`), tiền trả nợ ghi ở
  sổ khác (`ledgers.py`).
- `shop_readme.py`, `shop_profile.py`: README của BTC cho từng shop, mỗi cột với mô tả, kiểu,
  giá trị mẫu, khoảng ngày. Không có gì gắn theo tên shop hay tên file; shop hoặc ngành chưa
  gặp được đọc cùng một cách.
- `column_model.py`: khi README và tên cột không cho biết cột nào là kênh bán, hình thức thanh
  toán, nhóm khách, nhân viên, nhóm hàng, adapter `columns` đọc tên cột, mô tả, giá trị mẫu;
  lựa chọn của nó chỉ được dùng khi dữ liệu qua kiểm tra.
- `canonical_views.py`, `semantic_layer.py`: các view DuckDB đã áp luật chung của rulebook
  (`order_lines`, `orders`, `purchase_lines`, `payments`, `products`, `customers`, `lots`,
  trạng thái nợ và tồn), cùng mọi bảng thô dưới tên `raw_<bảng>`.

### 1–2. Đọc câu hỏi (`src/datamate/question/`, `engine_core/temporal.py`)

- `normalizer.py`: viết tắt và teencode, phím Telex sót, chữ dính nhau, tiền viết tắt
  ("3tr7"), lỗi gõ một ký tự đối chiếu với âm tiết tiếng Việt và từ vựng câu hỏi train. Chữ
  thuộc tên hàng / khách của shop không bao giờ bị đổi.
- `context_speller.py`: sửa chính tả theo ngữ cảnh trên cả câu (Viterbi trên cặp từ của câu
  hỏi train viết đúng) cho những chữ luật để lại không đọc được ("táhng 9", "trkng bình");
  sửa dấu mà không câu hỏi nào dùng ("thạng 3"); một từ thật gõ thay cho từ khác ("bị
  huynh", "lã gộp", "thuốc hạt chất") chỉ được sửa khi từ bên cạnh gần như luôn đi với từ kia
  và không từ bên cạnh nào chứng cho từ đã gõ.
- `entity_linker.py`: nối tên hàng, nhóm hàng, khách, nhân viên trong câu với tên trong dữ liệu
  shop (bỏ qua dấu và hoa thường, từ Bắc / Nam, một lỗi gõ, tên bị cắt hoặc chỉ giữ phần lớn);
  hai tên khớp ngang nhau thì báo mơ hồ, không đoán.
- `resolve_time`: kỳ được hỏi (tháng, quý, "tuần trước", Tết theo lịch âm trong
  `calendar.csv`, "đến hết ngày") và kỳ nằm ngoài dữ liệu của shop.

### 3. Luật theo chữ (`engine/plan_executor.py::word_rule_answer`)

Các sổ riêng của từng ngành mà parser không có trường để nói, đọc thẳng từ chữ trong câu:
trả góp và thu cũ đổi mới của shop điện thoại, phiếu sửa xe, sổ giao hàng, sổ hạn nợ, thương
hiệu hay kích cỡ của mặt hàng, các dòng phí.

### 4. P0: solver tất định (`src/datamate/solvers/`)

Solver cho các dạng câu của rulebook (§1–§9): doanh thu, đơn hàng và đơn huỷ, lãi, tỉ trọng
và % thay đổi, xếp hạng, ca, hình thức thanh toán và kênh bán, số lượng bán, đơn giá, tồn và
giá trị tồn, lô và hạn dùng, công nợ khách, thuốc kê đơn. Mỗi đáp án kèm lý do nêu nhánh đã
tính ra nó. Khách "mua nhiều nhất" mà câu không nói gì tới tiền thì xếp theo số đơn; "nhiều
tiền", "chi tiêu" thì xếp theo tiền. Khi không solver nào trả lời, `router/template_router.py` tìm câu train gần nhất
có cùng các ô (kỳ, tên…) và P0 thử theo cách viết đó. `llm/canonicalizer.py` (adapter `canon`)
viết lại câu đáng ngờ (còn chữ không đọc được, có chữ vừa sửa lỗi gõ, mất dấu) và P0 chạy lại
trên câu viết lại nếu nó giữ nguyên mọi con số và mọi từ có nghĩa.

### 5. Router và schema guard (`guard/router.py`, `guard/schema_guard.py`)

Câu cần loại thông tin mà không cột nào của shop ghi (giới tính khách, lý do huỷ, một trường
bán hàng shop để trống, kỳ hoàn toàn ngoài dữ liệu) là `unanswerable` (§7). Còn lại, P0 trả
lời một mình chỉ khi nhánh của nó chính xác trên các shop train (`resources/p0_trust.json`);
mọi câu khác chuyển cho parser.

### 6. Kiểm chéo đáp án P0 đáng tin (`pipeline.py::_trusted_p0`, `solvers/intent.py`)

Lý do của P0 được so với câu hỏi: một điều kiện nó không đọc ("ca chiều", "đơn huỷ", một hình
thức thanh toán), hoặc câu nêu tên một mặt hàng mà P0 lại trả lời cho cả shop, thì câu cũng
được đưa cho parser. Khớp nhau thì giữ P0; giá trị cả shop cho câu hỏi về một mặt hàng mà
parser không trả lời được thì bỏ trống.

Thêm một độ tin cậy theo từng câu (`guard/p0_confidence.py`): đáp án P0 đáng tin nào dưới 0.85
cũng được đưa cho parser. Đó là mô hình logistic trên các dấu hiệu đọc từ trace, không gọi LLM:
độ chính xác của nhánh, các chỗ normalizer sửa và chữ không đọc được, chữ không dấu, việc canon
viết lại câu, và nhất là các chữ mà solver chưa từng gặp trong đáp án đúng ở hai shop train khác
("trung bình mỗi đơn" hỏi một solver chỉ biết cộng tổng doanh thu). Nó được học kiểu chừa từng
shop ra trên đáp án P0 của các bộ train (`training_code/p0_confidence.py`); khoảng 1–2% đáp án
đáng tin bị kiểm thêm. `DATAMATE_P0_CONFIDENCE=0` để tắt. Nếu parser khi đó không trả lời và
độ tin cậy dưới 0.5 thì đáp án P0 bị bỏ trống chứ không gửi một mình.

### 7. LLM parser (`src/datamate/llm/`, `src/datamate/engine/`)

Adapter `datamate` đọc câu hỏi, catalog của shop (bảng, cột, mô tả trong README), vài dòng
rulebook liên quan nhất và bốn câu train đã giải của shop khác, rồi viết một `QuerySpec`
(JSON) trên schema thật của shop. `engine/query_engine.py` chạy nó thành SQL trên DuckDB, hoặc
qua kế hoạch theo rulebook (`plan_executor.py`: nợ, tồn, lô, tiền mặt theo ca, hiệu ứng tăng
giá…). Lỗi mà engine giải thích được thì đưa lại cho mô hình viết lại (tối đa ba lần); spec
trái với chữ của câu (`guard/spec_check.py`: hỏi số lượng mà tính tiền; nói một nhóm mà không
lọc nhóm; tự đặt ngày đổi giá khi câu chỉ nói giá mới) được viết lại một lần, nếu vẫn trái
thì bỏ trống. Đáp án theo rulebook được tính lại
bằng SQL (DPC) và bỏ trống khi hai bên khác nhau.

### 8. Đồng thuận (`pipeline.py::_dual_consensus_judge`)

Khi cả P0 và parser cùng trả lời: hai giá trị bằng nhau thì nhận; nếu không, bộ lọc của parser
được chạy trên DuckDB làm cách đọc thứ ba, hai trên ba khớp nhau thì quyết; loại đáp án câu hỏi
cần phân xử khi hai bên khác loại. Đáp án của parser chỉ qua khi trạng thái engine của nó chính
xác trên các shop train (`resources/llm_trust.json`); `arbiter.json` cho biết tin bên nào ở các
bất đồng còn lại. Ngoài ra thì `abstain`.

### 9. Guard cuối

- `guard/criterion.py`, `criterion_judge.py`: xếp hạng theo một tiêu chí không gì đo được
  ("khách dễ thương nhất") là `unanswerable` khi có tiếng nói thứ hai đồng ý (P0, parser, hoặc
  mô hình gốc không thấy cột nào ghi tiêu chí đó), còn lại thì bỏ trống.
- `guard/intent_view.py`: khi P0 trả lời một mình, một bộ mã hoá câu được huấn luyện để đặt câu
  nhiễu vào đúng chỗ của câu viết sạch (kiểu JEPA, xem mục 2) tìm các câu train gần nhất; nếu
  không câu nào hỏi loại đáp án P0 đưa ra thì hỏi parser, và đáp án P0 chỉ được giữ khi parser
  ra cùng giá trị. Parser ra giá trị khác thì thay P0 nếu trạng thái engine đó chính xác từ 80%
  trở lên trên các shop train; còn lại bỏ trống.
- `one_name`: câu hỏi một tên thì trả một tên; danh sách vẫn là danh sách (§9).
- `guard/answer_guard.py`: kiểu và định dạng theo §9, không bao giờ nộp danh sách rỗng.

---

## 2. Mô hình

Tổng mọi trọng số dùng khi inference: 4.239.212.288 tham số (Qwen3-4B 4.022.468.096 + ba adapter
LoRA mỗi cái 33.030.144 + intent encoder 117.653.760), dưới giới hạn 15 tỉ; tất cả phát hành
trước ngày 26/10/2026 với giấy phép cho phép sử dụng như vậy.

| | LLM | Bộ mã hoá ý định |
|---|---|---|
| Tên | `Qwen/Qwen3-4B-Instruct-2507` | `intfloat/multilingual-e5-small` |
| Nguồn | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 | https://huggingface.co/intfloat/multilingual-e5-small |
| Revision | `cdbee75f17c01a7cc42f958dc650907174af0554` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Phát hành | 05/08/2025 | 30/06/2023 |
| Giấy phép | Apache-2.0 | MIT |
| Số tham số | 4,02 tỉ, bf16 | 118 triệu, chạy trên CPU |
| Fine-tune | ba adapter LoRA, r = 16, α = 32, mọi phép chiếu tuyến tính | fine-tune toàn bộ |

| Adapter / mô hình | Thư mục trong `models/` | Dùng cho |
|---|---|---|
| `datamate` | `finetune-20261106T062901Z` | câu hỏi → `QuerySpec` (`llm/query_parser.py`) |
| `columns` | `columns-latest` | vai trò của một cột dữ liệu shop (`llm/column_roles.py`) |
| `canon` | `canon-latest` | viết lại câu hỏi nhiễu (`llm/canonicalizer.py`) |
| mô hình gốc, không adapter | — | tiêu chí xếp hạng có được ghi không (`guard/criterion_judge.py`) |
| bộ mã hoá ý định | `intent-encoder-latest` | cách đọc thứ hai cho đáp án P0 (`guard/intent_view.py`) |

Các adapter được công bố tại
[phDang225/ZAIC2026-DataMate-LoRA](https://huggingface.co/phDang225/ZAIC2026-DataMate-LoRA)
dưới đúng tên thư mục ở trên:

```bash
hf download phDang225/ZAIC2026-DataMate-LoRA --local-dir models
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --local-dir models/Qwen3-4B-Instruct-2507
```

Bộ mã hoá ý định được huấn luyện từ `intfloat/multilingual-e5-small` trong khoảng hai phút
(`training_code/README.vi.md`).

---

## 3. Dữ liệu

Chỉ dùng thư mục `train/` của BTC (30 shop, 3.000 câu có đáp án), `rulebook.md`,
`calendar.csv` của nó, và dữ liệu sinh ra từ đó. Không câu hỏi hay đáp án nào của public hay
private test được dùng để huấn luyện mô hình hay học bảng, và không thu thập đáp án test
(Rule 6). Không có logic nào gắn theo shop, file hay câu hỏi.

Các luật viết tay của §6 theo rulebook đi kèm từng split và README của file shop: Cà phê, Nhà
thuốc, Vật liệu xây dựng theo rulebook của train; Mẹ và bé, Sửa xe, Cửa hàng điện thoại
(`engine/repair_shop.py`, `engine/phone_shop.py`, `engine/instalments.py`,
`engine/catalog_attributes.py`) theo rulebook của split public, vốn mô tả các ngành mà rulebook
train không có. Split public chỉ dùng để đo và kiểm các luật viết tay này, không bao giờ để
huấn luyện.

30 shop train được chia theo shop (`evaluation/runs.py`): **train** 1.738 câu, **validation**
710, **internal_test** 552. Mọi thứ được học (adapter, bảng tin cậy, từ vựng, bộ mã hoá) chỉ từ
các shop train; hai phần còn lại chỉ dùng để đo.

| Dữ liệu | Cách tạo | Train | Giữ lại |
|---|---|---|---|
| adapter `datamate` | lấy mẫu loại bỏ (rejection sampling) trên split train: giữ spec cho đáp án đúng khi chạy, cộng câu diễn đạt lại (`rejection_sample_rft.py`) | 1.096 mẫu | shop validation, internal_test |
| adapter `columns` | các cột có mô tả trong README, mỗi cột ba kiểu tên cột (`column_roles.py`) | 919 | 505 / 360 |
| adapter `canon` | câu train chồng 1–3 loại nhiễu → câu sạch (`canon_data.py`) | 12.685 | shop validation (`canon/test`) |
| bộ mã hoá ý định | câu train P0 trả lời đúng, kèm các bản nhiễu (`jepa_data.py`) | 17.510 cặp, 2.297 câu gốc, 99 loại | — |
| bảng từ | câu hỏi của shop train: từ vựng, cặp từ, cách viết có dấu, câu mẫu | — | — |
| `p0_trust`, `llm_trust`, `arbiter` | P0 và một lần chạy llm_first trên shop train (`p0_records.py`, `learn_arbiter.py`) | 1.738 câu | — |
| độ tin cậy P0 | sáu lần chạy P0 trên phần shop train của các bộ dưới đây (`p0_confidence.py`) | 13.541 đáp án, 203 sai | chừa từng shop |

Các bộ câu sinh ra, bộ nào cũng có phần shop train và phần shop giữ lại: các dạng câu của
rulebook (`synth_questions.py`), viết lại giữ nghĩa (`perturb_questions.py`), nhiễu nặng
(`canon/test`), nhiễu độc lập (`wild_noise.py`: gõ trượt phím, mô hình gốc viết lại kiểu nhắn
tin) và lỗi gõ trong tên mặt hàng (`wild_names`). Phần shop train dùng để học độ tin cậy P0 (kể
cả câu mô hình gốc viết lại) và cho bộ mã hoá ý định (chỉ lỗi gõ phím và lỗi gõ tên, không bao
giờ dùng câu mô hình gốc viết lại); phần shop giữ lại chỉ để đo. Tất cả được đóng gói trong `training_code/data/`
(`training_code/README.vi.md`).

---

## 4. Kết quả

Shop giữ lại, chạy cả luồng (đúng cấu hình của image), ngày 15/11/2026:

| Bộ | Số câu | PA |
|---|---|---|
| validation (câu thật) | 710 | 1,000 |
| các dạng câu của rulebook | 234 | 1,000 |
| viết lại giữ nghĩa | 3.434 | 0,997 |
| nhiễu nặng (`canon/test`) | 1.888 | 0,989 |
| tiêu chí §7 (traits) | 60 | 0,883 |
| lỗi gõ trong tên hàng (`wild_names`) | 289 | 0,896 |
| nhiễu độc lập (`wild`) | 1.738 | 0,851 |

Public test, trên cổng của BTC: 0,998 (image g70).

---

## 5. Chạy

### Trong image (hướng dẫn Docker §5)

```bash
bash /code/predict.sh
```

Đọc `/data/questions.jsonl`, `/data/rulebook.md`, `/data/calendar.csv`,
`/data/data/<business_id>/`; ghi `/result/submission.jsonl` (mỗi đáp án ngay khi có),
`/result/logs/questions.jsonl` (mỗi câu một dòng: id, answer, elapsed_ms, thinking, code,
inputs, output), trace của pipeline và `vllm.log`. Script khởi động vLLM với mô hình gốc và ba
adapter (giải mã tham lam, seed 0, 8 câu chạy song song); không có server thì chỉ P0 trả lời,
còn lại bỏ trống.

```bash
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
  -v /path/to/public_test:/data:ro -v /path/to/output:/result \
  zaic2026_datamate_<team_name>:final /code/predict.sh
```

Công tắc (`predict.sh` đặt sẵn): `DATAMATE_CANON_URL` (+ `DATAMATE_CANON_MODE=prefer`),
`DATAMATE_COLUMN_LLM_URL`, `DATAMATE_JUDGE_URL` bật các lời gọi `canon`, `columns` và judge;
`DATAMATE_CONTEXT_SPELL=0`, `DATAMATE_INTENT_VIEW=0` tắt bộ sửa chính tả theo ngữ cảnh và
intent view.

### Phát triển (Windows + WSL, một GPU 16 GB)

App chạy trong `.venv` ở gốc repo; vLLM chạy trong WSL
(`src/datamate/cli/vllm_wsl.sh serve <adapter>` phục vụ `datamate`, `columns`, `canon` ở cổng
8000); huấn luyện dùng môi trường riêng `.cache/venv-train` (xem
`training_code/README.vi.md`).

| Việc | Lệnh |
|---|---|
| Hỏi một câu, xem từng bước | `.venv/Scripts/python.exe src/datamate/cli/ask.py --shop biz_124 --as-of 2026-05-25 "Tháng 3/2026 doanh thu bao nhiêu?"` (`--p0-only`: không cần GPU) |
| Chấm một split giữ lại | `.venv/Scripts/python.exe src/datamate/cli/run_pipeline.py --split validation --policy router --backend vllm_api --vllm-url http://localhost:8000/v1 --lora-path models/finetune-20261106T062901Z --workers 8 --micro-llm` |
| Một bộ sinh ra | như trên, thêm `--synthetic .cache/datamate_lab/<bộ>/<split>` |
| Tạo file nộp | `.venv/Scripts/python.exe src/datamate/cli/submit.py --set-dir public_test --out result/submission.jsonl` (cùng các tuỳ chọn) |
| Kiểm tra file nộp (§9) | `.venv/Scripts/python.exe -m datamate.cli.validate_submission --submission <file> --questions <questions.jsonl>` |
| Unit test (không GPU) | `PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests` |
| Image | `bash build_and_check_docker.sh` |

Mỗi lần chạy ghi `logs/<giờ>_<script>/`: `console.log`, `events.jsonl` (mỗi câu một sự kiện:
nhánh, lý do P0, spec, guard, số giây từng bước), `resources.jsonl` (CPU, RAM, GPU mỗi 2 giây)
và `summary.json`; `logs/runs.jsonl` liệt kê mọi lần chạy. `src/datamate/evaluation/scoring.py`
chấm như rulebook: đúng +1, sai −1, `abstain` 0, `unanswerable` là một đáp án.

---

## 6. Thư mục

```
predict.sh                điểm vào của cuộc thi
Dockerfile, build_and_check_docker.sh
requirements.txt          thư viện suy luận (cố định phiên bản)
src/datamate/
  pipeline.py             ghép các bước ở trên
  ingest/                 A–B  file shop → hồ sơ shop → view DuckDB
  question/               1    chuẩn hoá câu, sửa chính tả theo ngữ cảnh, nối tên
  engine_core/            ingestion, temporal, planner P0 của engine đầu tiên (dùng như thư viện)
  solvers/                4    solver P0, kiểm tra lý do của P0 (intent.py)
  guard/                  5, 8, 9  router, schema guard, spec check, tiêu chí, intent view, answer guard
  llm/                    7    parser, QuerySpec, prompt, dòng rulebook, canonicalizer, vai trò cột
  engine/                 7    QuerySpec → SQL, kế hoạch theo rulebook, sổ riêng từng ngành
  router/                 template router trên câu train
  evaluation/             chia split, chạy, chấm điểm, log từng câu
  cli/                    ask, run_pipeline, submit, validate_submission, vllm_wsl.sh
  resources/              bảng tin cậy, bảng từ, câu mẫu (dựng từ shop train)
tests/                    unit test
training_code/            sinh dữ liệu, huấn luyện, log, manifest (có README riêng)
train/                    dữ liệu train của BTC (không nằm trong image)
models/                   trọng số (không nằm trong git)
```
