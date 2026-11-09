# DataMate — Zalo AI Challenge 2026

Answers business questions over each shop's files (CSV / XLSX / SQLite) by rules first
(`solvers/`), with a fine-tuned Qwen3-4B-Instruct-2507 (LoRA, served by vLLM) for what the
rules do not read. The contest submission README (approach, model declarations, data) is
still to be written; this file is the developer's map.

## Layout (the image's `/code`)

```
src/datamate/          the package (PYTHONPATH=src)
  pipeline.py            question -> answer: normalise, rules, router, LLM, consensus, guards
  engine_core/           the original engine: ingestion, temporal, planner, domain solvers, output
  ingest/ engine/        shop files -> canonical views -> query execution
  question/              normaliser, entity linker, synonyms
  solvers/               rule-based solvers ("P0") and the answer-intent checks
  llm/                   query parser (spec), micro-LLM canonicaliser, column roles
  guard/ router/         answer checks, consensus, trust tables; template router
  evaluation/            scoring, run records
  resources/             learned tables and vocabularies (from train data only)
  cli/                   run_pipeline, submit, ask, validate_submission, vllm_wsl.sh
tests/                 unit tests of the package
training_code/
  src/                   train_unsloth_lora.py (LoRA training)
  data_generation/       synthetic and perturbed questions, RFT data, canon data, tables
  tests/                 tests of the generators and the trainer
  full_run.sh            the whole training flow, step by step
models/                base model and adapters (not in git)
logs/                  run logs (not in git)
dev/                   material the image does not ship (older engine entry points, notes)
```

## Common commands (Windows, from the repository root)

```bash
# tests
PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests -t .
PYTHONPATH="src;training_code" .venv/Scripts/python.exe -m unittest discover -s training_code/tests -t training_code/tests

# rules only, no GPU
.venv/Scripts/python.exe src/datamate/cli/run_pipeline.py --split validation --policy p0_only

# full flow: vLLM in WSL, then the pipeline against it
wsl -d Ubuntu -- bash src/datamate/cli/vllm_wsl.sh serve /mnt/b/THIZALO_ZAIC/models/finetune-20261106T062901Z
.venv/Scripts/python.exe src/datamate/cli/run_pipeline.py --split validation --policy router \
    --backend vllm_api --vllm-url http://localhost:8000/v1 --lora-path models/finetune-20261106T062901Z --workers 8
```
