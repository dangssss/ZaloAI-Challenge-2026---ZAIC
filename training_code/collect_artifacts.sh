#!/bin/bash
# Gathers the data and logs behind the three served adapters and the intent encoder into training_code/data and
# training_code/logs (both git-ignored), so the image carries them (Docker guide §4, §8).
# Run from anywhere before `docker build`; it only copies, never moves or deletes sources.
#
#   data/train/      the official train split (questions, answers, rulebook, calendar, shop files)
#   data/datamate/   RFT data of models/finetune-20261106T062901Z (data_generation/rejection_sample_rft.py)
#   data/columns/    column-role data of models/columns-latest (data_generation/column_roles.py)
#   data/canon/      noisy -> clean rewrites of models/canon-latest (data_generation/canon_data.py; canon2)
#   data/intent/     anchor/view pairs and kinds of models/intent-encoder-latest (data_generation/jepa_data.py)
#   logs/            each model's training.json (hyperparameters, loss curve, seconds)
#   data/SHA256SUMS  checksums of everything above
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LAB="$ROOT/.cache/datamate_lab"
OUT="$ROOT/training_code"

mkdir -p "$OUT/data/datamate" "$OUT/data/columns" "$OUT/data/canon" "$OUT/data/intent" "$OUT/logs"
rm -rf "$OUT/data/train" && cp -r "$ROOT/train" "$OUT/data/train"
cp "$LAB/finetune-20261106T062901Z/data.jsonl" "$LAB/finetune-20261106T062901Z/data_summary.json" "$OUT/data/datamate/"
cp "$LAB/column_roles/train.jsonl" "$LAB/column_roles/validation.jsonl" "$LAB/column_roles/internal_test.jsonl" \
   "$LAB/column_roles/answers.json" "$OUT/data/columns/"
# canon-latest was trained on canon2 (12685 rows, as its training.json says), not on the older canon/
rm -rf "$OUT/data/canon" && mkdir -p "$OUT/data/canon"
cp "$LAB/canon2/data.jsonl" "$OUT/data/canon/"
[ -f "$LAB/canon2/test/questions.jsonl" ] && mkdir -p "$OUT/data/canon/test" && cp "$LAB/canon2/test/"*.jsonl "$OUT/data/canon/test/"
cp "$LAB/jepa/data.jsonl" "$LAB/jepa/labels.json" "$OUT/data/intent/"

for pair in finetune-20261106T062901Z:datamate columns-latest:columns canon-latest:canon intent-encoder-latest:intent; do
    cp "$ROOT/models/${pair%%:*}/training.json" "$OUT/logs/${pair##*:}_training.json"
done

(cd "$OUT/data" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "collected: $(wc -l < "$OUT/data/SHA256SUMS") files, $(du -sh "$OUT/data" | cut -f1) in training_code/data"
