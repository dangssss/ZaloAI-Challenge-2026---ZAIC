# Huấn luyện và tái lập

Cách mọi phần được học của DataMate được tạo ra chỉ từ thư mục `train/` của BTC. Hệ thống được
mô tả trong [README.vi.md](../README.vi.md) ở gốc repo (bản tiếng Anh của file này:
[README.md](README.md)).

## Phần cứng và môi trường

- Đo trên một GPU NVIDIA RTX 4060 Ti 16 GB, RAM 16 GB, Windows 11 với WSL (Ubuntu) chạy vLLM.
- Môi trường suy luận: `.venv` với `requirements.txt` ở gốc repo.
- Môi trường huấn luyện: `.cache/venv-train` với `training_code/requirements.txt` (Unsloth cần
  bản `transformers` / `huggingface-hub` khác bản suy luận dùng). Trong image, môi trường này được cài sẵn,
  chạy offline được, ở `/code/training_code/.venv-train` (torch 2.14.1 cho CUDA 13, nên cần driver
  NVIDIA dòng 580 trở lên); chạy trainer bằng `/code/training_code/.venv-train/bin/python`. Môi
  trường suy luận là `python3` hệ thống của image.
- Mô hình gốc `Qwen/Qwen3-4B-Instruct-2507` được huấn luyện ở bf16 (`--bits 16`), đúng trọng số
  vLLM phục vụ. Seed được cố định (trainer seed 3407, bộ mã hoá `--seed 0`, các bộ sinh dữ liệu
  có seed); kernel GPU và các bước lấy mẫu (rejection sampling, mô hình gốc viết lại câu) không
  tái lập được đến từng bit.

Mỗi script ghi log chạy ở `logs/<giờ>_<script>/` (console, mỗi bước trainer một sự kiện với
loss, learning rate, grad norm, CPU / RAM / GPU mỗi 2 giây, tổng kết).

## Chia shop

Mọi dữ liệu dưới đây lấy từ 18 shop **train** (1.738 câu) của cách chia theo shop trong
`src/datamate/evaluation/runs.py` (seed 20261028). 6 shop validation (710 câu) và 6 shop
internal_test (552 câu) chỉ dùng để đo. Không bao giờ đọc dữ liệu public hay private test.

## 1. Bảng và danh sách từ (không cần GPU)

```bash
python training_code/data_generation/build_question_vocab.py     # resources/question_vocab.json
python training_code/data_generation/build_marked_words.py       # resources/marked_words.json
python training_code/data_generation/build_question_bigrams.py   # resources/question_bigrams.json (sửa chính tả theo ngữ cảnh)
python training_code/data_generation/build_templates.py          # resources/template_questions.json
python training_code/data_generation/p0_records.py --split train # resources/p0_trust.json (router)
```

Một lần chạy split train trong đó cả hai nhánh trả lời mọi câu cho ra các bảng của LLM:

```bash
python src/datamate/cli/run_pipeline.py --split train --policy llm_first --backend vllm_api --vllm-url http://localhost:8000/v1 --no-lora
python training_code/data_generation/learn_arbiter.py --run <lần chạy đó>   # resources/arbiter.json, resources/llm_trust.json
python training_code/data_generation/spec_examples.py --run <lần chạy đó>   # resources/spec_examples.jsonl
```

Ví dụ cho parser với các dạng QuerySpec mà P0 đã trả lời trên train, nên parser chưa có spec
được kiểm cho chúng (nhà cung cấp, chênh lệch tồn, câu theo nhóm hàng), đối chiếu với các view:

```bash
python training_code/data_generation/shape_examples.py --store   # thêm vào resources/spec_examples.jsonl
```

Chạy P0 có server canon trên các bộ train (thật, tổng hợp, viết lại, nhiễu, nhiễu tên;
`wild_noise.py --seed` cho thêm một lượt sinh) để học độ tin cậy theo từng câu của P0:

```bash
python src/datamate/cli/run_pipeline.py --split train [--synthetic <bộ>] --policy p0_only --micro-llm
python training_code/p0_confidence.py <lần chạy> [<lần chạy> ...] --threshold 0.85 --write   # resources/p0_confidence.json, resources/p0_signature_words.json
```

## 2. Adapter `datamate` (câu hỏi → QuerySpec)

Lấy mẫu loại bỏ trên split train: giữ spec mà mô hình gốc làm đúng; với câu làm sai, thử tối đa
12 spec lấy mẫu từ mô hình gốc không adapter (temperature 0.8, top-p 0.95) và giữ một spec có đáp án đúng khi chạy (không phải 0 / có-không trúng may, không
trái với chữ trong câu); mỗi câu thêm một câu diễn đạt lại với cùng spec. Dữ liệu cuối: 1.096
mẫu (`data/datamate/`, tổng kết trong `data_summary.json`).

```bash
python training_code/data_generation/rejection_sample_rft.py --split train --candidates 12
.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py \
    --dataset .cache/datamate_lab/finetune-<giờ>/data.jsonl --max-seq-len 6912 \
    --epochs 2 --batch-size 1 --grad-accum 32 --lr 1e-4 --rank 16 --bits 16
```

Bản dùng: `models/finetune-20261106T062901Z`; 2 epoch, train loss 0,023, 3 giờ 22 phút
(`logs/datamate_training.json`). Khi prompt của parser đổi, dựng lại prompt của một file dữ liệu
có sẵn mà không lấy mẫu lại: `rejection_sample_rft.py --rebuild <data.jsonl>`.

## 3. Adapter `columns` (vai trò của một cột dữ liệu shop)

Mọi cột có mô tả trong README của shop train, mỗi cột ba mẫu (tên cột kèm mô tả, chỉ tên cột,
tên vô nghĩa "Cột 7"): 919 mẫu train, 505 validation, 360 internal_test (`data/columns/`).

```bash
python training_code/data_generation/column_roles.py build
.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py \
    --dataset .cache/datamate_lab/column_roles/train.jsonl --output models/columns-latest \
    --max-seq-len 1536 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4
python training_code/data_generation/column_roles.py eval --model columns   # khi vLLM đang chạy
```

Bản dùng: `models/columns-latest`; 15 phút, train loss 0,054. Độ chính xác trên shop giữ lại
99,7% (mô hình gốc few-shot 91,8%).

## 4. Adapter `canon` (câu hỏi nhiễu → câu sạch)

Câu hỏi của shop train viết theo các kiểu chủ shop hay viết, mỗi câu chồng 1–3 loại nhiễu (mất
dấu, viết tắt, từ đệm, lỗi gõ, teencode thuộc nửa A của bộ từ); câu đích giữ mọi chữ cái của câu
vào sau khi bỏ dấu. 12.685 mẫu (`data/canon/`).

```bash
python training_code/data_generation/canon_data.py 2
.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py \
    --dataset .cache/datamate_lab/canon2/data.jsonl --output models/canon-latest \
    --model-name Qwen/Qwen3-4B-Instruct-2507 --max-seq-len 256 --epochs 1 \
    --batch-size 8 --grad-accum 4 --lr 2e-4 --rank 16 --bits 16
```

Bản dùng: `models/canon-latest`; 31 phút, train loss 0,073.

## 5. Bộ mã hoá ý định (`intfloat/multilingual-e5-small`)

Câu gốc: câu train (thật và tổng hợp) mà P0 trả lời đúng, kèm loại đáp án; các bản nhiễu: viết
lại bởi `perturb_questions.py`, `canon_data.py`, `wild_noise.py` (chỉ gõ trượt phím và lỗi
trong tên; bản mô hình gốc viết lại kiểu nhắn tin bị bỏ ra để họ nhiễu đó vẫn là phép đo trung
thực). 17.510 cặp, 2.297 câu gốc, 99 loại (`data/intent/`).

```bash
hf download intfloat/multilingual-e5-small --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 --local-dir models/multilingual-e5-small
python training_code/data_generation/jepa_data.py --traces <trace.jsonl của P0 trên split train> [...]
.cache/venv-train/Scripts/python.exe training_code/src/train_jepa_intent.py \
    --data .cache/datamate_lab/jepa --base models/multilingual-e5-small --output models/intent-encoder-latest
```

Hàm mất mát: 1 − cos(predictor(f(bản nhiễu)), đích EMA g(câu sạch)) + 0,5 · contrastive có
giám sát theo loại đáp án (nhiệt độ 0,07, EMA 0,996); 3 epoch, batch 64, lr 3e-5, 99 giây. Bộ
mã hoá ghi kho embedding của các câu gốc cạnh trọng số của nó.

`training_code/src/eval_intent_gate.py` đo xem intent view sẽ chặn đáp án P0 thế nào trên một bộ
có nhãn, theo lưới ngưỡng và số láng giềng.

## 6. Cả luồng và kiểm tra

```bash
bash training_code/full_run.sh <thư mục log>   # nạp shop, bảng P0, chạy llm_first, các bảng, dữ liệu RFT, LoRA, điểm trên shop giữ lại
bash training_code/train.sh                    # unit test của bộ sinh dữ liệu và trainer, kiểm tra manifest
```

Các bộ đo sinh ra (shop giữ lại; không bao giờ dùng để huấn luyện): `synth_questions.py`,
`perturb_questions.py`, `canon_data.py` (phần test), `wild_noise.py`.

## Manifest

```bash
bash training_code/collect_artifacts.sh       # dữ liệu và log huấn luyện của mọi mô hình đang dùng -> data/, logs/
python training_code/make_manifest.py         # data_manifest.json
```

`data_manifest.json` liệt kê hai mô hình nền (link công khai, revision cố định, ngày phát hành,
giấy phép, số tham số, và từng file kèm kích thước và SHA-256; weights khớp checksum Hugging
Face công bố cho revision đó), bốn mô hình đã huấn luyện kèm file, dữ liệu và log, và mọi file
dữ liệu với đường dẫn trong image, kích thước, SHA-256, split và số dòng. `multilingual-e5-small`
chỉ dùng để huấn luyện nên không nằm trong image; manifest liệt kê các file cần và checksum của
chúng. `data/SHA256SUMS` giữ checksum của các file trong `data/`. Log huấn luyện ở `logs/`.

Ngoài dữ liệu của bốn mô hình, `data/` còn giữ nguồn của các bảng trong `src/datamate/resources`
học từ các lần chạy chứ không chỉ từ `train/`:

- `tables/llm_first_train/`: lần chạy llm_first trên train mà `learn_arbiter.py --run` biến thành
  `arbiter.json` và `llm_trust.json` (chạy lại ra đúng hai file đó);
- `tables/p0_confidence/`: sáu lần chạy P0 mà `p0_confidence.py <các lần chạy> --threshold 0.85
  --write` biến thành `p0_confidence.json` (chạy lại ra cùng 13.541 đáp án, 203 sai, cùng trọng số);
- `question_sets/`: các bộ câu sinh ra mà các lần chạy đó và intent encoder đọc (synth,
  perturbed, wild, wild_names; chỉ shop train và validation). Họ `llm_chat` của wild là đầu ra
  của mô hình gốc, sinh lại sẽ khác, nên giữ nguyên như đã sinh.
