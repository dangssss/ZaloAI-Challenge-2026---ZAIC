# DataMate pipeline (datamate)

Luồng chạy theo sơ đồ kiến trúc của README gốc, dựng hoàn toàn trong `datamate/`; `engine_core/` (engine gốc) được gọi như thư viện, không sửa.
Mục tiêu: không gắn với ngành hay định dạng file nào. Shop mới (kể cả ngành chưa gặp) được hiểu qua README của BTC và rulebook của bộ đề.

```
câu hỏi ─► 1 Chuẩn hoá câu ─► 2 Temporal ─► 3 Router & Schema Guard ─┬─► dữ liệu không hỗ trợ ─────────────► 7 Governor
                                                                      ├─► mẫu nghiệp vụ tin cậy ─► 4a P0 ──┐
                                                                      └─► còn lại ─► 4b LLM ─► QuerySpec ──┤
dữ liệu shop ─► A Hồ sơ shop (README + file) ─► B Tầng nghiệp vụ trên DuckDB ◄──────────────────────────┘
                                                        └─► 5 Kết quả ─► 6 Verifier ─► 7 Governor ─► submission
```

| Bước | Module | Việc |
|---|---|---|
| A | `ingest/shop_profile.py` | Đọc README + file: bảng, cột, mô tả của BTC, vai trò chung, kiểu, giá trị mẫu, khoảng ngày có dữ liệu, quy đổi đơn vị. Không có bảng mapping theo shop. |
| A | `ingest/workspace.py`, `ingest/toppings.py` | Nạp dữ liệu bằng `engine_core.ingestion`, thêm hai sửa: giữ dòng chỉ bắt đầu bằng "Tổng/Cộng"; topping ghi chung ô với món ("Trà sữa + Topping Trân châu đen", "Hồng trà (thêm trân châu x2)") tách thành dòng riêng: topping lấy giá bán lẻ thường ngày của nó, món chính giữ phần còn lại, tổng tiền đơn không đổi; cả P0 (DuckDB) và engine đều thấy dòng đã tách. |
| B | `ingest/semantic_layer.py` | Đăng ký lên DuckDB: các view nghiệp vụ chung (`order_lines`, `orders`, `purchase_lines`, `payments`, `products`, `customers`, `lots`) đã áp luật chung của rulebook, và mọi bảng thô `raw_<bảng>` với cột giữ nguyên tên và mô tả. Thêm view trạng thái cho `engine/state_sql.py`: `debt_orders` (nợ theo đơn, §4), `stock_snapshot` / `stock_ledger` / `stock_moves` (tồn, §5). |
| 1 | `question/normalizer.py` | Teencode, viết tắt, thiếu dấu. |
| 2 | `pipeline.py` (`resolve_time`) | Kỳ hỏi, mốc "đến hết ngày", kỳ nằm ngoài dữ liệu. |
| 3 | `guard/schema_guard.py`, `guard/router.py` | Schema guard (§7), luôn bật: kỳ hỏi nằm hoàn toàn ngoài dữ liệu; câu hỏi cần loại thông tin (giới tính, địa chỉ khách, lý do huỷ, đánh giá nhân viên, liều dùng) mà không cột nào của shop ghi → `unanswerable`. Lọc theo một trường bán hàng mà shop để trống toàn bộ (kênh, thanh toán, nhóm khách, nhân viên…) cũng là `unanswerable`. Rồi chọn nhánh: P0 chỉ khi solver P0 trả lời thuộc nhóm đã đo là đáng tin trên train; còn lại cho LLM. |
| 4a | `p0/planner.py`, `p0/intent.py` | P0: solver của `engine_core/planner.py` + view solver của lab. Đáp án P0 trả lời một câu khác câu được hỏi thì bị giữ lại (thành abstain, câu sang LLM): đếm đơn huỷ/trả hàng khi câu không nói gì về trạng thái đơn ("đơn trả bằng chuyển khoản"), một số cho câu hỏi hai giá trị ("lần lượt", "bên nào"), số bán cho câu "số nhập trừ số bán". Ba luật này trên train chỉ bắt câu sai, không giữ lại câu đúng nào. |
| 4b | `llm/query_parser.py`, `llm/examples.py` | LLM đọc câu + catalog của shop + vài dòng rulebook liên quan + 4 câu train giống nhất (của shop khác, mỗi câu một dạng spec) mà spec đã cho đáp án đúng → `QuerySpec` (JSON); sửa lỗi hiển nhiên, kiểm tra theo catalog, thử lại tối đa 3 lần. Khi bộ máy chạy spec bị lỗi sửa được (tên/kỳ không khớp dữ liệu, dạng phép tính không hỗ trợ) thì gửi lỗi đó cho LLM viết lại, tối đa 3 lần (`engine_feedback`, thuật toán 17; trên train 3 lần cho kết quả như 1 lần); lỗi về dữ liệu (không ghi, không có giá trị) thì không hỏi lại. |
| 5 | `engine/query_engine.py` | `QuerySpec` → SQL trên DuckDB; phép toán chung (giá trị, tỉ trọng, % thay đổi, chênh lệch, lớn nhất/nhỏ nhất, top k, đếm nhóm, liệt kê, bảng); metric theo rulebook (nợ, nợ của các đơn đặt quá N ngày, tồn, tồn "mấy hộp chẵn, mấy viên lẻ" khi mặt hàng có một đơn vị đóng gói, giá trị tồn theo giá vốn, giá bán ngày D, lô, đếm số lô / số mặt hàng sắp hết hạn, hiệu ứng tăng giá — câu chỉ nói giá mới thì ngày tăng giá là ngày đầu bán theo giá đó…). Tiền mặt thu được (`cash_received`, `engine/cash.py`, P0 có solver riêng cho câu "ca sáng / ca chiều"): tính theo giờ thu trên phiếu thu, gồm cả tiền khách trả nợ, bỏ phiếu của đơn huỷ; shop không có phiếu thu hoặc không ghi giờ thu thì không tự tính. Dòng bán có số lượng đọc sai (số lượng × đơn giá gấp ≥ 100 000 lần thành tiền) lấy lại số lượng = thành tiền / đơn giá; cột quy đổi lệch dòng (đa số dòng trái hệ số của chính mặt hàng, tổng vẫn bằng số lượng bán) thì dùng số lượng bán (`engine/plan_context.py`). |
| 6 | `engine/query_engine.py` (`cross_check`), `engine/state_sql.py` | DPC: câu đi đường rulebook (Pandas) về bán hàng, nợ, tồn được tính lại bằng SQL trên view DuckDB; hai bên khác nhau thì `abstain`. |
| 6–7 | `guard/answer_guard.py` | Áp cho mọi đáp án, cả P0 lẫn LLM: danh sách rỗng không bao giờ được nộp, kiểu đáp án mong đợi, `DPCVerifier.sanity_check` của app, format §9; quyết định trả lời / `unanswerable` (±1) / `abstain` (0). Đáp án P0 bị loại thì câu chuyển sang LLM. |
| — | `pipeline.py` | Ghép các bước. Chạy: notebook `DataMate_Lab.ipynb`, hoặc `scripts/ask.py` (một câu), `scripts/run_pipeline.py` (một split), `scripts/submit.py` (file nộp). |

`QuerySpec` là truy vấn trên schema thật của shop, không phải danh sách measure cố định:

```json
{"answerable": true, "answer_type": "number", "operation": "value",
 "table": "raw_bang_ke_phieu_giao_hang",
 "measure": {"agg": "count_distinct", "columns": ["ma_don_hang", "lan_giao"]},
 "period": {"text": "tháng 3/2026", "column": "ngay_giao_hang"}}
```

hoặc dùng metric theo rulebook: `"measure": {"metric": "revenue"}` trên `order_lines`.

Dữ liệu dùng khi phát triển: chỉ `train/` (split train để xem lỗi; validation, internal_test chỉ đo số tổng). `public_test/` chỉ đưa vào ở bước chạy cuối.

## Chạy

Lệnh cài đặt, chạy một câu, tạo file nộp và đo: xem [README.md](README.md).

Router chọn nhánh theo bảng tin cậy `resources/p0_trust.json` (độ chính xác của từng kiểu trả lời của P0, học trên split train). Kiểu trả lời lấy từ lý do P0 ghi kèm; nhánh nào của planner không ghi lý do thì `p0/planner.py` đặt lý do là mã mục của nhánh đó (vd. `planner E0. Average Order Revenue`), nên mỗi nhánh có độ tin cậy riêng. LLM nói "không trả lời được" chỉ được nhận khi P0 cũng nói vậy; câu nào bị verifier loại thì thành `abstain` (0 điểm), không bao giờ thành `unanswerable` (±1).

Khi cả P0 và LLM cùng trả lời mà khác nhau, hệ thống kích hoạt **Đối Chiếu Kép 5 Tầng (5-Layer Dual-Track Consensus Engine)** (chi tiết tại [DUAL_TRACK_CONSENSUS.md](DUAL_TRACK_CONSENSUS.md)):
1. **Tầng 1 (Value Agreement):** Cả hai bên trùng số học thì duyệt phát hành ngay (`p0_agreed`).
2. **Tầng 2 (Semantic-Guided Hybrid Execution $V_{Hybrid}$):** Dùng LLM bóc tách bộ lọc ngữ nghĩa và kỳ thời gian, nạp vào DuckDB chạy trực tiếp trên schema thật để lấy con số $V_{Hybrid}$.
3. **Tầng 3 (Discrepancy Breakdown):** Kiểm tra chéo trên 4 trục: Định dạng Type Guard (§9), Kỳ kế toán, Loại trừ đơn huỷ/đổi trả (§1), và Thực thể chưa khớp (Unmatched Name).
4. **Tầng 4 (Consensus Rule 2/3):** $V_{Hybrid} == V_{LLM} \implies$ Chấp nhận LLM (DuckDB verified), loại bỏ fallback mù quáng về P0; $V_{Hybrid} == V_{P0} \implies$ Giữ P0.
5. **Tầng 5 (Zero-Error Shield):** Nếu 3 nhánh vẫn mâu thuẫn hoặc không đủ độ tin cậy $\implies$ **Chủ động nộp Abstain (0 điểm)** để triệt tiêu án phạt $-1$ điểm.

Chính sách `tiered` (`--policy tiered`) theo luồng của hieple241: bộ lọc đầu trả `unanswerable` như mọi chính sách; P0 trả lời một mình chỉ khi kiểu trả lời của nó đúng ≥ 98% trên train, còn lại hỏi LLM; đáp án LLM qua verifier rồi qua cổng P(correct) của thuật toán 18: loại kết quả engine của nó (`dpc:value:revenue`…) đúng ≤ 50% trên train thì bị giữ lại, nhánh ghi là `llm_gated` (`guard/llm_trust.py`, `resources/llm_trust.json`). Ngưỡng là điểm hoà vốn Bayes 0.5 chứ không phải 0.65 trong sơ đồ: ngưỡng cao hơn bỏ cả những câu có kỳ vọng dương. Đáp án LLM bị giữ lại hoặc bỏ trống thì nộp đáp án P0 nếu kiểu trả lời của P0 đúng > 50% (cũng là thuật toán 18). Không có bộ phân xử. Trên train (bỏ ra một shop mỗi lần) `tiered` được 0.9390, `router` 0.9425.

Ba bảng học từ một lần chạy train `llm_first` (cả hai nhánh trả lời mọi câu):

```
python training_code/data_generation/spec_examples.py     # câu ví dụ cho LLM -> resources/spec_examples.jsonl (không commit: chứa câu hỏi train)
python training_code/data_generation/learn_arbiter.py     # bảng phân xử -> resources/arbiter.json, độ tin LLM -> resources/llm_trust.json
```

Fine-tune LoRA cho LLM (`llm/finetune.py`), cũng chỉ từ lần chạy train `llm_first` đó, nên validation và internal_test vẫn chưa thấy:

```
python training_code/data_generation/rejection_sample_rft.py --split train --candidates 12
.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py --dataset .cache/datamate_lab/finetune-<time>/data.jsonl
python src/datamate/cli/run_pipeline.py --split validation --lora-path models/finetune-<time>
```

Adapter lưu ở `models/` (git bỏ qua vì nặng hàng chục MB); dữ liệu ở `.cache/` vì chứa câu hỏi train.

Adapter mặc định (`pipeline.DEFAULT_LORA`) là `finetune-20261031T223852Z`: 908 mẫu (600 spec LLM đã làm đúng, 34 spec cứu được, 274 câu diễn đạt lại), 2 epoch, bf16. Held-out, `router`: validation 0.9493, internal_test 0.9094; mô hình gốc 0.9465 và 0.9112. Máy không có adapter thì dùng mô hình gốc; `--no-lora` chọn mô hình gốc.

Khi prompt của parser đổi, dựng lại prompt của bộ dữ liệu cũ trước khi huấn luyện (cùng câu, cùng spec, không cần mô hình):

```
python training_code/data_generation/rejection_sample_rft.py --rebuild .cache/datamate_lab/finetune-<time>/data.jsonl
```

Dữ liệu: spec LLM đã làm đúng, cộng spec lấy mẫu lại (rejection sampling) cho câu LLM làm sai, chỉ giữ spec cho đáp án đúng. Bỏ spec trúng ngẫu nhiên: đáp án có/không hoặc 0, hoặc chỉ số / phép tính trái với chữ trong câu ("nợ" mà không dùng chỉ số nợ, "nhất" mà không xếp hạng). Mỗi câu thêm tối đa một câu diễn đạt lại ("doanh thu" → "doanh số") với cùng spec. Mỗi mẫu là đúng prompt pipeline gửi (system, schema, luật, ví dụ); loss chỉ tính trên câu trả lời.

Huấn luyện LoRA bằng Unsloth chạy trong môi trường riêng `.cache/venv-train` (Unsloth cần transformers / huggingface-hub khác bản pipeline dùng). Mặc định huấn luyện trên mô hình bf16, đúng trọng số pipeline dùng khi trả lời; `--bits 4` (QLoRA) chỉ dùng khi thiếu VRAM. Adapter được gộp vào mô hình bf16 khi nạp, nên tốc độ trả lời như mô hình gốc.
