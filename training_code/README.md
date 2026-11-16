# Training and reproduction

How every learned part of DataMate is made from the organisers' `train/` folder alone. The
system itself is described in the repository's [README.md](../README.md). Tiếng Việt:
[README.vi.md](README.vi.md).

## Hardware and environments

- Measured on one NVIDIA RTX 4060 Ti 16 GB, 16 GB RAM, Windows 11 with WSL (Ubuntu) for vLLM.
- Inference environment: `.venv` with the root `requirements.txt`.
- Training environment: `.cache/venv-train` with `training_code/requirements.txt` (Unsloth
  pins other `transformers` / `huggingface-hub` versions than inference). In the image it is
  installed, offline-ready, at `/code/training_code/.venv-train` (torch 2.14.1 for CUDA 13, so
  an NVIDIA driver of the 580 series or newer); run the trainers with
  `/code/training_code/.venv-train/bin/python`. The inference environment is the image's
  system `python3`.
- Base model `Qwen/Qwen3-4B-Instruct-2507` trained in bf16 (`--bits 16`), the same weights
  vLLM serves. Seeds are fixed (trainer seed 3407, encoder `--seed 0`, generators seeded);
  GPU kernels and sampled data steps (rejection sampling, base-model rewrites) are not
  bit-reproducible.

Every script writes a run log under `logs/<time>_<script>/` (console, one event per trainer
step with loss, learning rate and grad norm, CPU / RAM / GPU every 2 s, summary).

## Shop split

All data below comes from the 18 **train** shops (1,738 questions) of the by-shop split of
`src/datamate/evaluation/runs.py` (seed 20261028). The 6 validation shops (710 questions)
and 6 internal_test shops (552) are only measured. Public and private test data are never
read.

## 1. Tables and word lists (no GPU)

```bash
python training_code/data_generation/build_question_vocab.py     # resources/question_vocab.json
python training_code/data_generation/build_marked_words.py       # resources/marked_words.json
python training_code/data_generation/build_question_bigrams.py   # resources/question_bigrams.json (context speller)
python training_code/data_generation/build_templates.py          # resources/template_questions.json
python training_code/data_generation/p0_records.py --split train # resources/p0_trust.json (router)
```

A train run in which both branches answer every question gives the LLM tables:

```bash
python src/datamate/cli/run_pipeline.py --split train --policy llm_first --backend vllm_api --vllm-url http://localhost:8000/v1 --no-lora
python training_code/data_generation/learn_arbiter.py --run <that run>   # resources/arbiter.json, resources/llm_trust.json
python training_code/data_generation/spec_examples.py --run <that run>   # resources/spec_examples.jsonl
```

Parser examples for QuerySpec shapes P0 answers on train, so the parser never got a verified
spec for them (supplier, stock change, group questions), checked against the views:

```bash
python training_code/data_generation/shape_examples.py --store   # adds them to resources/spec_examples.jsonl
```

P0 runs with the canon server on the train sets (real, synthetic, perturbed, wild, wild names;
`wild_noise.py --seed` gives one more draw) give the per-question confidence of P0:

```bash
python src/datamate/cli/run_pipeline.py --split train [--synthetic <set>] --policy p0_only --micro-llm
python training_code/p0_confidence.py <run> [<run> ...] --threshold 0.85 --write   # resources/p0_confidence.json, resources/p0_signature_words.json
```

## 2. `datamate` adapter (question → QuerySpec)

Rejection sampling on the train split: specs the base model gets right are kept; for the
others up to 12 specs sampled from the base model with no adapter (temperature 0.8, top-p
0.95) are tried and one whose executed answer is right (and not a
lucky 0 / yes-no, nor one contradicting the question's words) is kept; one paraphrase per
question with the same spec. Final data: 1,096 examples (`data/datamate/`, summary in
`data_summary.json`).

```bash
python training_code/data_generation/rejection_sample_rft.py --split train --candidates 12
.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py \
    --dataset .cache/datamate_lab/finetune-<time>/data.jsonl --max-seq-len 6912 \
    --epochs 2 --batch-size 1 --grad-accum 32 --lr 1e-4 --rank 16 --bits 16
```

Shipped: `models/finetune-20261106T062901Z`; 2 epochs, train loss 0.023, 3 h 22 min
(`logs/datamate_training.json`). When the parser's prompt changes, the prompts of an existing
data file are rendered again without sampling: `rejection_sample_rft.py --rebuild <data.jsonl>`.

## 3. `columns` adapter (role of a shop column)

Every README-described column of the train shops, three examples each (header with
description, header alone, an opaque header "Cột 7"): 919 train, 505 validation, 360
internal_test examples (`data/columns/`).

```bash
python training_code/data_generation/column_roles.py build
.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py \
    --dataset .cache/datamate_lab/column_roles/train.jsonl --output models/columns-latest \
    --max-seq-len 1536 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4
python training_code/data_generation/column_roles.py eval --model columns   # vLLM running
```

Shipped: `models/columns-latest`; 15 min, train loss 0.054. Held-out accuracy 99.7 % (base
model few-shot 91.8 %).

## 4. `canon` adapter (noisy question → clean question)

Train-shop questions in the styles owners write them, each with 1–3 kinds of noise stacked
(marks dropped, short forms, filler, slips, teencode of half A of the lexicon); the target
keeps every letter of the input once marks are folded. 12,685 examples (`data/canon/`).

```bash
python training_code/data_generation/canon_data.py 2
.cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py \
    --dataset .cache/datamate_lab/canon2/data.jsonl --output models/canon-latest \
    --model-name Qwen/Qwen3-4B-Instruct-2507 --max-seq-len 256 --epochs 1 \
    --batch-size 8 --grad-accum 4 --lr 2e-4 --rank 16 --bits 16
```

Shipped: `models/canon-latest`; 31 min, train loss 0.073.

## 5. Intent encoder (`intfloat/multilingual-e5-small`)

Anchors: train questions (real and synthetic) that P0 answers right, with the kind of their
answer; views: noisy rewrites from `perturb_questions.py`, `canon_data.py`, `wild_noise.py`
(keystroke slips and name slips only; base-model chat rewrites are left out so that family
stays an honest test). 17,510 pairs, 2,297 anchors, 99 kinds (`data/intent/`).

```bash
hf download intfloat/multilingual-e5-small --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 --local-dir models/multilingual-e5-small
python training_code/data_generation/jepa_data.py --traces <P0 trace.jsonl of the train split> [...]
.cache/venv-train/Scripts/python.exe training_code/src/train_jepa_intent.py \
    --data .cache/datamate_lab/jepa --base models/multilingual-e5-small --output models/intent-encoder-latest
```

Loss: 1 − cos(predictor(f(noisy view)), EMA target g(clean question)) + 0.5 · supervised
contrastive loss over kinds of answer (temperature 0.07, EMA 0.996); 3 epochs, batch 64,
lr 3e-5, 99 s. The encoder writes its bank of anchor embeddings next to its weights.

`training_code/src/eval_intent_gate.py` measures how the intent view would gate P0's answers on
a labelled set, for a grid of neighbour floors and counts.

## 6. Whole flow and checks

```bash
bash training_code/full_run.sh <log dir>   # ingest, P0 table, llm_first run, tables, RFT data, LoRA, held-out scores
bash training_code/train.sh                # unit tests of the generators and trainer, manifest check
```

Generated test sets (held-out shops; never trained on): `synth_questions.py`,
`perturb_questions.py`, `canon_data.py` (test part), `wild_noise.py`.

## Manifest

```bash
bash training_code/collect_artifacts.sh       # training data and logs of every served model -> data/, logs/
python training_code/make_manifest.py         # data_manifest.json
```

`data_manifest.json` lists the two base models (public URL, fixed revision, release date,
licence, parameter count, and every file with size and SHA-256; the weights match the
checksums Hugging Face publishes for that revision), the four trained models with their
files, data and logs, and every data file with its path in the image, size, SHA-256, split
and row count. `multilingual-e5-small` is a training-only base, left out of the image; its
required files and checksums are listed. `data/SHA256SUMS` holds the checksums of the files
in `data/`. Training logs are in `logs/`.

Besides the four models' data, `data/` keeps the sources of the tables in
`src/datamate/resources` that were learned from runs rather than from `train/` alone:

- `tables/llm_first_train/`: the train llm_first run that `learn_arbiter.py --run` turns into
  `arbiter.json` and `llm_trust.json` (rerun, it gives exactly those two files);
- `tables/p0_confidence/`: the six P0 runs that `p0_confidence.py <runs> --threshold 0.85
  --write` turns into `p0_confidence.json` (rerun: the same 13,541 answers, 203 wrong, same
  weights);
- `question_sets/`: the generated question sets those runs and the intent encoder read
  (synth, perturbed, wild, wild_names; train and validation shops only). The `llm_chat`
  family of wild is base-model output that a new draw would change, so it is kept as written.
