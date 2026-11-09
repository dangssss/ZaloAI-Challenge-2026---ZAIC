#!/bin/bash
# The whole flow from the raw shop files to held-out answers, each step timed.
#
#   bash training_code/full_run.sh <log dir>
#
# Windows + WSL: the app runs in .venv, LoRA training in .cache/venv-train, the vLLM server in
# WSL (src/demo_lab/scripts/vllm_wsl.sh). Steps:
#   1 ingest every shop                 2 vLLM server (current adapter)   3 internal_test, as committed
#   4 P0 on train + P0 trust table      5 train llm_first, base model     6 LLM trust, arbiter, examples
#   7 RFT data (base model, HF)         8 LoRA training                   9 vLLM server (new adapter)
#  10 internal_test, relearned P0 table 11 internal_test, kept P0 table  12 validation
# The P0 trust table in git is kept aside before step 4 and both are measured; nothing is committed.
set -u
LOG="${1:?log dir}"
mkdir -p "$LOG"
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTHONPATH=src:training_code
export MSYS_NO_PATHCONV=1  # Git Bash would turn /mnt/b/... into C:/Program Files/Git/mnt/b/... for wsl.exe
PY=.venv/Scripts/python.exe
URL=http://localhost:8000/v1
TIMES="$LOG/times.tsv"
: > "$TIMES"

step() {  # step <name> <command...>: runs it, logs output and seconds
  local name="$1"; shift
  local start=$(date +%s)
  echo "== $(date '+%H:%M:%S') $name"
  "$@" > "$LOG/$name.log" 2>&1
  local code=$?
  local seconds=$(( $(date +%s) - start ))
  printf "%s\t%s\t%s\n" "$name" "$seconds" "$code" >> "$TIMES"
  echo "   $seconds s (exit $code)"
  return $code
}

serve() {  # serve [adapter dir]: start vLLM in WSL and wait until it answers
  wsl.exe -d Ubuntu --cd "${WSL_REPO:-/mnt/b/THIZALO_ZAIC}" -- bash src/demo_lab/scripts/vllm_wsl.sh serve "${1:-}" \
    > "$LOG/vllm_serve.log" 2>&1 &
  for _ in $(seq 1 120); do
    curl -s -m 3 "$URL/models" | grep -q datamate && return 0
    sleep 5
  done
  return 1
}
# Shutting WSL down also hands its RAM back to Windows: LoRA training needs it (16 GB machine).
stop() { wsl.exe -d Ubuntu -- bash -c "pkill -9 -f '[E]ngineCore'; pkill -f '[v]llm serve'; true"; wsl.exe --shutdown; sleep 5; }
held_out() {  # held_out <split> [extra args]
  local split="$1"; shift
  $PY src/demo_lab/scripts/run_pipeline.py --split "$split" --policy router --backend vllm_api --vllm-url "$URL" --workers 8 "$@"
}
newest() { ls -td .cache/datamate_lab/$1 2>/dev/null | head -1; }

step 01_ingest $PY -c "
from demo_lab.paths import TRAIN_DIR
from demo_lab.ingest.workspace import load_lab_workspace
from demo_lab.engine.plan_context import build_sales_context
shops = sorted(p.name for p in (TRAIN_DIR / 'data').iterdir() if p.is_dir())
for shop in shops:
    build_sales_context(load_lab_workspace(shop, TRAIN_DIR / 'data'))
print(len(shops), 'shops')"
step 02_vllm_current serve || { echo "vLLM did not start: $LOG/vllm_serve.log"; exit 1; }
step 03_internal_test_committed held_out internal_test
cp src/demo_lab/resources/p0_trust.json "$LOG/p0_trust_kept.json"
step 04_p0_train_trust $PY training_code/data_generation/p0_records.py --split train
cp src/demo_lab/resources/p0_trust.json "$LOG/p0_trust_relearned.json"
step 05_train_llm_first held_out train --policy llm_first --no-lora
RUN=$(newest "pipeline-train-llm_first-*")
step 06_relearn_tables bash -c "$PY training_code/data_generation/learn_arbiter.py --run $RUN && $PY training_code/data_generation/spec_examples.py --run $RUN"
stop
step 07_rft_data $PY training_code/data_generation/rejection_sample_rft.py --run "$RUN" --candidates 12
DATA=$(newest "finetune-*")/data.jsonl
step 08_lora .cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py --dataset "$DATA" --max-seq-len 6912 \
  || { echo "LoRA training failed: $LOG/08_lora.log"; exit 1; }
ADAPTER=models/$(basename "$(dirname "$DATA")")
echo "$ADAPTER" > "$LOG/adapter.txt"
step 09_vllm_new_adapter serve "${WSL_REPO:-/mnt/b/THIZALO_ZAIC}/$ADAPTER" || { echo "vLLM did not start"; exit 1; }
step 10_internal_test_relearned held_out internal_test --lora-path "$ADAPTER"
cp "$LOG/p0_trust_kept.json" src/demo_lab/resources/p0_trust.json
step 11_internal_test_kept_p0_table held_out internal_test --lora-path "$ADAPTER"
step 12_validation held_out validation --lora-path "$ADAPTER"
stop
echo "== done"; cat "$TIMES"
grep -h "^PA" "$LOG"/0[3]_*.log "$LOG"/1[0-2]_*.log
