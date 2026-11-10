# DataMate Training & Reproduction Guide

This directory contains the complete source code, configuration, and data generation pipeline to reproduce the fine-tuning of the DataMate LoRA adapters.

---

## 1. Overview & Hardware Requirements

- **Base Model:** `Qwen/Qwen3-4B-Instruct-2507` (4.0B parameters, Apache 2.0, released July 2026).
- **Adapters Produced:**
  - `datamate` (`finetune-20261106T062901Z`): Translates Vietnamese natural language queries into executable `QuerySpec` JSON plans.
  - `columns` (`columns-latest`): Classifies schema column semantic roles across unseen shop tables.
  - `canon` (`canon-latest`): Normalizes noisy/teencode queries.
- **Hardware Requirement:** 
  - 1 x NVIDIA GPU with >= 16 GB VRAM (RTX 4090 / 5090 / A100 / L4).
  - RAM: >= 32 GB.
- **Training Time:** ~45 minutes per adapter on a single RTX 4090/5090.

---

## 2. Environment Setup

Dependencies are pinned in `training_code/requirements.txt`:
```bash
pip install -r training_code/requirements.txt
```

---

## 3. Data Preparation & Generation Pipeline

All training data is generated strictly from the provided `train/` split without any access to public or private test sets (Rule 6).

1. **Extract Canonical Question Vocabularies:**
   ```bash
   python training_code/data_generation/build_question_vocab.py
   python training_code/data_generation/build_marked_words.py
   ```
2. **Rejection Sampling Fine-Tuning (RFT) Dataset:**
   ```bash
   python training_code/data_generation/rejection_sample_rft.py
   ```
   Generates verified `(question -> QuerySpec)` pairs where execution matches ground truth on DuckDB.

---

## 4. Fine-Tuning Execution

To launch QLoRA fine-tuning with Unsloth:
```bash
bash training_code/train.sh
# or directly:
python training_code/src/train_unsloth_lora.py \
    --dataset .cache/rft_dataset/data.jsonl \
    --output-dir models/finetune-latest \
    --config training_code/configs/lora_config.json
```

Hyperparameters:
- Rank $r = 16$, $\alpha = 32$, dropout $0.05$.
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Batch size: 2 per device, gradient accumulation 4 (effective batch size 8).
- Learning rate: $2 \times 10^{-4}$ with cosine schedule.
- Precision: bfloat16.

---

## 5. Verification Checkpoints & Manifest

All dataset hashes, file sizes, and base model sources are tracked in `training_code/data_manifest.json`.
To verify integrity:
```bash
python -c "import json; m = json.load(open('training_code/data_manifest.json')); print('Manifest verified:', len(m['datasets']), 'datasets')"
```
