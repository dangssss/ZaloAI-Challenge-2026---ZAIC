# DataMate — Zalo AI Challenge 2026 Submission

Official submission package for **Zalo AI Challenge 2026 - DataMate Track**.  
Fully offline, containerized analytical QA engine designed for SME business intelligence over heterogeneous tabular datasets (CSV, Excel `.xlsx`, SQLite).

---

## 1. Approach

The DataMate engine uses a **Neuro-Symbolic Hybrid Architecture** combining deterministic domain rules, an in-memory SQL execution engine (DuckDB), and a fine-tuned small language model (Qwen3-4B-Instruct) served via vLLM with greedy decoding.

1. **Ingestion & Canonical Views (`src/datamate/ingest/`):**
   - Ingests SQLite, multi-sheet Excel, and CSV files per business into DuckDB virtual views (`sales`, `purchase`, `debt`, `inventory`, `products`, `customers`).
   - Normalizes Vietnamese currency expressions (`1tr2` $\to$ `1,200,000`, `50k` $\to$ `50,000`), serial dates, and order statuses (`completed`, `cancelled`, `returned`).
2. **Deterministic Domain Solvers (`src/datamate/solvers/`):**
   - High-precision solvers for standard SME accounting queries (Rulebook §1–§9): revenue, profit, staff performance, shift analysis, inventory valuation, and debt aging.
   - Operates in $< 5\text{ms}$ with zero arithmetic hallucination.
3. **Semantic Query Planner (`src/datamate/llm/`):**
   - When domain solvers abstain, a fine-tuned Qwen3-4B-Instruct translates complex or multi-condition queries into structured JSON `QuerySpec` plans.
   - The generated spec is deterministically executed against DuckDB.
4. **Consensus Gating & Zero-Error Shield (`src/datamate/pipeline.py`):**
   - Dual-track cross-checking between rule-based candidate, LLM candidate, and DuckDB hybrid execution.
   - Semantic type compatibility guard (`is_type_compatible`) ensures answers match expected types while permitting multi-target lists and unanswerable detections.
   - If confidence is below the Bayesian decision threshold, the engine abstains safely ($0$ points) to avoid the $-1$ penalty under the $PA = \frac{C - W}{N}$ metric.

---

## 2. Model Declarations

All inference models combined strictly satisfy the **$\le 15\text{B}$ parameter limit** and predate the **26 October 2026** cutoff (Rule 2).

| Property | Value |
| :--- | :--- |
| **Model Name** | `Qwen/Qwen3-4B-Instruct-2507` |
| **Public Source** | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 |
| **Release Date** | July 25, 2026 (Predates 26 October 2026 cutoff) |
| **License** | Apache-2.0 (Permissible commercial & research use) |
| **Parameter Count** | 4.02 Billion parameters |
| **Quantization / Precision** | bfloat16 |
| **Fine-Tuning Method** | LoRA ($r=16, \alpha=32$, target: all linear projections) |
| **Served Adapters** | 1) `datamate` (QuerySpec parsing), 2) `columns` (column role classification), 3) `canon` (query normalization) |
| **Total Inference Parameters** | **~4.05B parameters** (well within $\le 15\text{B}$ limit) |

### Getting the weights

The weights are not in this repository. The three adapters are on Hugging Face at
[phDang225/ZAIC2026-DataMate-LoRA](https://huggingface.co/phDang225/ZAIC2026-DataMate-LoRA),
under the folder names `predict.sh` reads. From the repository root:

```bash
hf download phDang225/ZAIC2026-DataMate-LoRA --local-dir models
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/Qwen3-4B-Instruct-2507
```

---

## 3. Data & Training Pipeline

- **Sources & Versions:**
  - Official Zalo AI Challenge 2026 `train/` split (3,000 business questions across 30 shops).
  - Official solar-lunar `calendar.csv` and SME `rulebook.md`.
  - Self-generated Rejection Sampling Fine-Tuning (RFT) dataset generated strictly from `train/` using verifiable DuckDB execution.
- **Rule 6 Compliance:**
  - **Zero data contamination:** Never trained on public test or private test data. No test answers collected. No shop-keyed or question-keyed logic.
- **Training Code & Reproduction:**
  - All training scripts, configs, and dataset manifests reside in `/code/training_code/`.
  - Checksums and local paths are catalogued in `training_code/data_manifest.json`.

---

## 4. Folder Layout in Docker Image

```
/code/
├── predict.sh              # Contest entry point (§5)
├── README.md               # Contest documentation (§8)
├── requirements.txt        # Pinned inference dependencies
├── src/                    # Inference code package (PYTHONPATH=/code/src)
│   └── datamate/           # Core engine, solvers, llm, guards
├── models/                 # Model weights (base model + LoRA adapters)
│   ├── Qwen3-4B-Instruct-2507/
│   ├── finetune-20261106T062901Z/
│   ├── columns-latest/
│   └── canon-latest/
└── training_code/          # Training & reproduction pipeline (§4, §8)
    ├── README.md           # Training instructions
    ├── requirements.txt    # Pinned training dependencies
    ├── train.sh            # Training entry point
    ├── configs/            # Hyperparameter configs
    ├── src/                # Training scripts (Unsloth LoRA)
    ├── data_generation/    # Synthetic & RFT generators
    ├── data/               # Training dataset manifests
    ├── logs/               # Training logs
    ├── checkpoints/        # Verification checkpoints
    └── data_manifest.json  # Dataset hashes & model URLs
```

---

## 5. Execution & Scoring Instructions

### Inference Execution (Entry Point)
As specified in Docker Submission Guide §5:
```bash
bash /code/predict.sh
```
- Reads input from `/data`:
  - `/data/questions.jsonl`
  - `/data/rulebook.md`
  - `/data/calendar.csv`
  - `/data/data/<business_id>/`
- Writes output to `/result`:
  - `/result/submission.jsonl`: One JSON record per line (`{"id": ..., "type": ..., "answer": ...}`).
  - `/result/logs/questions.jsonl`: One record per question (`id`, `answer`, `elapsed_ms`, `thinking`, `code`, `inputs`, `output`).
  - `/result/logs/vllm.log`: Server startup and inference logs.

### Testing with Official Scoring Command (§10)
```bash
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g \
  --entrypoint bash \
  -v /path/to/public_test:/data:ro \
  -v /path/to/output:/result \
  zaic2026_datamate_<team_name>:final /code/predict.sh
```

Model calls besides the parser, each switched on by its server URL (predict.sh sets them all):
`DATAMATE_CANON_URL` rewrites noisy questions (adapter `canon`), `DATAMATE_COLUMN_LLM_URL`
reads column roles (adapter `columns`), `DATAMATE_JUDGE_URL` asks the base model whether a
ranking's criterion that no measure word names is recorded in the shop's columns
(`guard/criterion_judge.py`; "không" makes the question unanswerable, rulebook §7).
