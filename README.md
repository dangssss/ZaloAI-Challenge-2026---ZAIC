# DataMate — Zalo AI Challenge 2026

Answers business questions of small shops (Vietnamese, often typed in a hurry) over each
shop's own files: CSV, Excel, SQLite, with a README from the organisers. Fully offline in
one Docker image: deterministic solvers do the arithmetic, one small language model
(Qwen3-4B-Instruct with LoRA adapters, served by vLLM, greedy decoding) reads what the
rules cannot.

The score is PA = (correct − wrong) / N: a wrong answer costs a point, an `abstain` costs
nothing. Every part of the system is built around that: an answer is given only when its
branch has proved precise on the train shops, or when two independent readings agree;
otherwise the question is withheld.

This is the only description of the system. Training and reproduction commands are in
[training_code/README.md](training_code/README.md) (the contest asks for that file there).
Tiếng Việt: [README.vi.md](README.vi.md).

---

## 1. Approach

```
question ─► 1 read the question ─► 2 period ─► 3 word rules ──────────────────────────► answer
                                                    │ (none)
                                                    ▼
                    4 P0 solvers ─► 5 router ─┬─ unsupported (§7) ───────────────────► unanswerable
                                              ├─ P0 trusted ─► 6 cross-check ────┐
                                              └─ otherwise ─► 7 LLM parser ─► 8 consensus
                                                                                  │
                    9 guards: criterion (§7), intent view, one name, answer format (§9) ─► answer / abstain
shop files ─► A ingest ─► B business views on DuckDB (used by 3, 4, 7, 8)
```

### A–B. Reading the shop's data (`src/datamate/ingest/`)

- `workspace.py` loads every table of a shop (`engine_core/ingestion.py`) and fixes what it
  misreads: order id, status and line amount picked from the wrong column (`orders.py`),
  sales attributes left empty (`attributes.py`), toppings written in the drink's cell
  (`toppings.py`), payments kept in other books (`ledgers.py`).
- `shop_readme.py`, `shop_profile.py`: the organisers' README of each shop, every column with
  its description, type, sample values and date range. Nothing is keyed by shop or file name;
  an unseen shop or industry is read the same way.
- `column_model.py`: when the README and the column names do not say which column holds the
  channel, payment method, customer group, staff or item group, the `columns` adapter reads
  header, description and sample values; its choice is used only if the data passes a check.
- `canonical_views.py`, `semantic_layer.py`: DuckDB views with the rulebook's shared rules
  applied (`order_lines`, `orders`, `purchase_lines`, `payments`, `products`, `customers`,
  `lots`, debt and stock state), plus every raw table as `raw_<table>`.

### 1–2. Reading the question (`src/datamate/question/`, `engine_core/temporal.py`)

- `normalizer.py`: short forms and teencode, Telex leftovers, words typed as one, money
  shorthand ("3tr7"), one-edit slips checked against Vietnamese syllables and the train
  question vocabulary. Words of the shop's own names are never changed.
- `context_speller.py`: a noisy-channel speller over the whole question (bigram Viterbi on
  well-typed train questions) for the words the rules left unread ("táhng 9", "trkng bình");
  marks no question uses are set right ("thạng 3"); a real word typed for another ("bị
  huynh", "lã gộp", "thuốc hạt chất") is mended only when a neighbour calls for the other
  word and no neighbour vouches for the typed one.
- `entity_linker.py`: links a product, group, customer or staff mention to the shop's names
  (marks and case ignored, north/south words, one slip, a cut or partly kept name); two
  equally good names are ambiguous, never guessed.
- `resolve_time`: the period asked (months, quarters, "tuần trước", Tết by the lunar calendar
  in `calendar.csv`, "đến hết ngày"), and periods outside the shop's data.

### 3. Word rules (`engine/plan_executor.py::word_rule_answer`)

Industry books the parser has no field for, read from the question's words: instalments and
trade-ins of phone shops, repair tickets, delivery and due-date books, a product's brand or
size, fee lines.

### 4. P0: deterministic solvers (`src/datamate/solvers/`)

Solvers for the rulebook's question families (§1–§9): revenue, orders and cancellations,
profit, shares and percent changes, rankings, shifts, payment methods and channels, units
sold, unit prices, stock and stock value, lots and expiry, customer debt, prescriptions.
Each answer carries a reason naming the branch that produced it. A customer who "mua nhiều
nhất" with no word of money is ranked by orders; "nhiều tiền", "chi tiêu" rank by spend.
When no solver answers,
`router/template_router.py` finds the nearest train question with the same slots and P0
tries its wording. `llm/canonicalizer.py` (the
`canon` adapter) rewrites a doubtful question (a word left unread, a slip mended, marks
lost) and P0 runs again on the rewrite when it keeps every number and content word.

### 5. Router and schema guard (`guard/router.py`, `guard/schema_guard.py`)

A question needing information no column of the shop records (customer gender, reason for a
cancellation, a sales field the shop leaves empty, a period wholly outside the data) is
`unanswerable` (§7). Otherwise P0 answers alone only when its branch was precise on the
train shops (`resources/p0_trust.json`); every other question goes to the parser.

### 6. Cross-check of a trusted P0 answer (`pipeline.py::_trusted_p0`, `solvers/intent.py`)

P0's reason is compared with the question: a qualifier it did not read ("ca chiều", "đơn
huỷ", a payment method) or a catalog item named in a question it answered for the whole shop
sends the question to the parser too. Agreement keeps P0; a whole-shop value for an item
question with no parser answer is withheld.

A per-question confidence (`guard/p0_confidence.py`) also sends a trusted P0 answer to the
parser when it falls below 0.85. It is a logistic model on signs read from the trace, with no
LLM call: the branch's precision, the normalizer's repairs and unread words, unmarked text, a
canon rewrite, and above all the words the solver never met in its right answers on two other
train shops ("trung bình mỗi đơn" asked of a solver that sums all sales). It is learned out of
shop on P0 answers of the train sets (`training_code/p0_confidence.py`); about 1–2% of trusted
answers are checked. `DATAMATE_P0_CONFIDENCE=0` turns it off. When the parser then gives no
answer and the confidence is below 0.5, the P0 answer is withheld rather than sent alone.

### 7. LLM parser (`src/datamate/llm/`, `src/datamate/engine/`)

The `datamate` adapter reads the question, the shop's catalog (tables, columns, README
descriptions), the most relevant rulebook lines and four solved train questions of other
shops, and writes a `QuerySpec` (JSON) on the shop's real schema. `engine/query_engine.py`
runs it as SQL on DuckDB, or through a rulebook plan (`plan_executor.py`: debt, stock, lots,
cash by shift, price-change effects…). An error the engine can explain is shown to the model
for a rewrite (up to three times); a spec that contradicts the question's words
(`guard/spec_check.py`: quantity asked, revenue computed; a group named but not filtered; a
price-change date the question never writes, where it gives only the new price) is
rewritten once, else withheld. Rulebook answers are recomputed in SQL (DPC) and withheld when
the two differ.

### 8. Consensus (`pipeline.py::_dual_consensus_judge`)

When P0 and the parser both answer: equal values are accepted; otherwise the parser's
filters are run on DuckDB as a third reading, and two of three agreeing decide; the kind of
answer the question asks breaks a tie between two kinds. A parser answer passes only if its
engine status was precise on the train shops (`resources/llm_trust.json`); `arbiter.json`
says which side to believe for the remaining disagreements. Anything else is `abstain`.

### 9. Last guards

- `guard/criterion.py`, `criterion_judge.py`: a ranking by a criterion nothing measures
  ("khách dễ thương nhất") is unanswerable when a second voice agrees (P0, the parser, or
  the base model finding no column that records it), else withheld.
- `guard/intent_view.py`: when P0 alone answered, a sentence encoder trained to place a noisy
  question where its clean wording is (JEPA-style, see §2) finds the nearest train
  questions; if none of them asks the kind of answer P0 gave, the parser is asked, and P0's
  answer stands only if the parser's value is the same. A different parser value replaces it
  when that engine status was at least 80% precise on the train shops; otherwise withheld.
- `one_name`: a question asking for one name gets one name; a list stays a list (§9).
- `guard/answer_guard.py`: types and formats of §9, no empty list ever submitted.

---

## 2. Models

All weights used at inference together: 4,239,212,288 parameters (Qwen3-4B 4,022,468,096 +
three LoRA adapters of 33,030,144 each + the intent encoder 117,653,760), under the 15 B
limit; all released before 26 October 2026 under licences that allow this use.

| | LLM | Intent encoder |
|---|---|---|
| Name | `Qwen/Qwen3-4B-Instruct-2507` | `intfloat/multilingual-e5-small` |
| Source | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 | https://huggingface.co/intfloat/multilingual-e5-small |
| Revision | `cdbee75f17c01a7cc42f958dc650907174af0554` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Released | 5 August 2025 | 30 June 2023 |
| Licence | Apache-2.0 | MIT |
| Parameters | 4.02 B, bf16 | 118 M, on the CPU |
| Fine-tuning | three LoRA adapters, r = 16, α = 32, all linear projections | full fine-tuning |

| Adapter / model | Folder in `models/` | Use |
|---|---|---|
| `datamate` | `finetune-20261106T062901Z` | question → `QuerySpec` (`llm/query_parser.py`) |
| `columns` | `columns-latest` | role of a shop column (`llm/column_roles.py`) |
| `canon` | `canon-latest` | rewrite of a noisy question (`llm/canonicalizer.py`) |
| base model, no adapter | — | is a ranking's criterion recorded (`guard/criterion_judge.py`) |
| intent encoder | `intent-encoder-latest` | second reading of a P0 answer (`guard/intent_view.py`) |

The adapters are published at
[phDang225/ZAIC2026-DataMate-LoRA](https://huggingface.co/phDang225/ZAIC2026-DataMate-LoRA)
under the folder names above:

```bash
hf download phDang225/ZAIC2026-DataMate-LoRA --local-dir models
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --local-dir models/Qwen3-4B-Instruct-2507
```

The intent encoder is trained from `intfloat/multilingual-e5-small` in about two minutes
(`training_code/README.md`).

---

## 3. Data

Only the organisers' `train/` folder (30 shops, 3,000 questions with answers), its
`rulebook.md` and `calendar.csv`, and data generated from it. No public or private test
question or answer was used to train a model or to learn a table, and no test answer was
collected (Rule 6). No logic is keyed by shop, file or question.

The hand-written rules of §6 follow the rulebook each split ships and the README of its
shops' files: Cà phê, Nhà thuốc, Vật liệu xây dựng from the train rulebook; Mẹ và bé, Sửa
xe, Cửa hàng điện thoại (`engine/repair_shop.py`, `engine/phone_shop.py`,
`engine/instalments.py`, `engine/catalog_attributes.py`) from the public split's rulebook,
which describes industries the train rulebook does not. The public split was used to
measure and to check these hand-written rules, never to train.

The 30 train shops are split by shop (`evaluation/runs.py`): **train** 1,738 questions,
**validation** 710, **internal_test** 552. Everything learned (adapters, trust tables,
vocabularies, encoder) comes from the train shops; the other two splits only measure.

| Data | Made by | Train | Held out |
|---|---|---|---|
| `datamate` adapter | rejection sampling on the train split: specs whose executed answer is right, plus paraphrases (`rejection_sample_rft.py`) | 1,096 examples | validation, internal_test shops |
| `columns` adapter | README-described columns, three header variants each (`column_roles.py`) | 919 | 505 / 360 |
| `canon` adapter | train questions with 1–3 kinds of noise stacked → the clean question (`canon_data.py`) | 12,685 | validation shops (`canon/test`) |
| intent encoder | train questions P0 answers right, with noisy views (`jepa_data.py`) | 17,510 pairs, 2,297 anchors, 99 kinds | — |
| word tables | train-shop questions: vocabulary, word pairs, marked spellings, template questions | — | — |
| `p0_trust`, `llm_trust`, `arbiter` | P0 and a train llm_first run on the train shops (`p0_records.py`, `learn_arbiter.py`) | 1,738 questions | — |
| P0 confidence | six P0 runs on the train-shop parts of the sets below (`p0_confidence.py`) | 13,541 answers, 203 wrong | out of shop |

Generated question sets, each with a train-shop part and a held-out part: synthetic
rulebook families (`synth_questions.py`), meaning-keeping rewrites (`perturb_questions.py`),
heavy noise (`canon/test`), independent noise (`wild_noise.py`: keystroke slips, base-model
chat rewrites) and slips in item names (`wild_names`). The train-shop parts feed the P0
confidence (base-model chat rewrites included) and the intent encoder (keystroke and name
slips only, never the chat rewrites); the held-out parts only measure. All of them are packaged in
`training_code/data/` (`training_code/README.md`).

---

## 4. Results

Held-out shops, full flow (the image's settings), 15 November 2026:

| Set | Questions | PA |
|---|---|---|
| validation (real questions) | 710 | 1.000 |
| synthetic rulebook families | 234 | 1.000 |
| meaning-keeping rewrites | 3,434 | 0.997 |
| heavy noise (`canon/test`) | 1,888 | 0.989 |
| traits (§7 criteria) | 60 | 0.883 |
| item-name slips (`wild_names`) | 289 | 0.896 |
| independent noise (`wild`) | 1,738 | 0.851 |

Public test, organisers' portal: 0.998 (image g70).

---

## 5. Running

### In the image (Docker guide §5)

```bash
bash /code/predict.sh
```

Reads `/data/questions.jsonl`, `/data/rulebook.md`, `/data/calendar.csv`,
`/data/data/<business_id>/`; writes `/result/submission.jsonl` (each answer as soon as it is
known), `/result/logs/questions.jsonl` (one record per question: id, answer, elapsed_ms,
thinking, code, inputs, output), the pipeline trace and `vllm.log`. It starts vLLM with the
base model and the three adapters (greedy, seed 0, 8 questions in flight); without a server
it answers with P0 alone and withholds the rest.

```bash
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
  -v /path/to/public_test:/data:ro -v /path/to/output:/result \
  zaic2026_datamate_<team_name>:final /code/predict.sh
```

Switches (all set by `predict.sh`): `DATAMATE_CANON_URL` (+ `DATAMATE_CANON_MODE=prefer`),
`DATAMATE_COLUMN_LLM_URL`, `DATAMATE_JUDGE_URL` turn on the `canon`, `columns` and judge
calls; `DATAMATE_CONTEXT_SPELL=0`, `DATAMATE_INTENT_VIEW=0` turn off the context speller and
the intent view.

### Development (Windows + WSL, one 16 GB GPU)

The app runs in `.venv` at the repository root; vLLM runs in WSL
(`src/datamate/cli/vllm_wsl.sh serve <adapter>` serves `datamate`, `columns`, `canon` on
port 8000); training uses its own environment `.cache/venv-train` (see
`training_code/README.md`).

| Task | Command |
|---|---|
| One question, every stage shown | `.venv/Scripts/python.exe src/datamate/cli/ask.py --shop biz_124 --as-of 2026-05-25 "Tháng 3/2026 doanh thu bao nhiêu?"` (`--p0-only`: no GPU) |
| A held-out split, scored | `.venv/Scripts/python.exe src/datamate/cli/run_pipeline.py --split validation --policy router --backend vllm_api --vllm-url http://localhost:8000/v1 --lora-path models/finetune-20261106T062901Z --workers 8 --micro-llm` |
| A generated set | the same with `--synthetic .cache/datamate_lab/<set>/<split>` |
| Submission file | `.venv/Scripts/python.exe src/datamate/cli/submit.py --set-dir public_test --out result/submission.jsonl` (same options) |
| Check a submission (§9) | `.venv/Scripts/python.exe -m datamate.cli.validate_submission --submission <file> --questions <questions.jsonl>` |
| Unit tests (no GPU) | `PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests` |
| Image | `bash build_and_check_docker.sh` |

Every run writes `logs/<time>_<script>/`: `console.log`, `events.jsonl` (one event per
question with branch, P0 reason, spec, guards and seconds per stage), `resources.jsonl`
(CPU, RAM, GPU every 2 s) and `summary.json`; `logs/runs.jsonl` lists every run.
`src/datamate/evaluation/scoring.py` scores like the rulebook: right +1, wrong −1,
`abstain` 0, `unanswerable` is an answer.

---

## 6. Repository

```
predict.sh                contest entry point
Dockerfile, build_and_check_docker.sh
requirements.txt          inference dependencies (pinned)
src/datamate/
  pipeline.py             the stages above, wired together
  ingest/                 A–B  shop files → profile → DuckDB views
  question/               1    normaliser, context speller, entity linker
  engine_core/            ingestion, temporal, P0 planner of the first engine (used as a library)
  solvers/                4    P0 solvers, P0 reason checks (intent.py)
  guard/                  5, 8, 9  router, schema guard, spec check, criterion, intent view, answer guard
  llm/                    7    parser, QuerySpec, prompts, rulebook lines, canonicaliser, column roles
  engine/                 7    QuerySpec → SQL, rulebook plans, industry books
  router/                 template router over train questions
  evaluation/             splits, runner, scorer, question log
  cli/                    ask, run_pipeline, submit, validate_submission, vllm_wsl.sh
  resources/              trust tables, word tables, templates (built from train shops)
tests/                    unit tests
training_code/            data generation, training, logs, manifest (its README)
train/                    the organisers' train data (not in the image)
models/                   weights (not in git)
```
