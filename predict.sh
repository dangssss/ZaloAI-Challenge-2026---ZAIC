#!/bin/bash
# Contest entry point (Docker Submission Guide §5): bash /code/predict.sh, no arguments.
#
# Reads /data (questions.jsonl, rulebook.md, calendar.csv, data/<business_id>/), writes
# /result/submission.jsonl (each answer as soon as it is known) and one record per question
# in /result/logs/questions.jsonl (id, answer, elapsed_ms, thinking, code / inputs / output),
# with the pipeline trace and the vLLM server log beside it.
#
# Every setting is fixed here: model, adapters, greedy decoding (temperature 0), seed,
# 8 questions in flight. Fully offline: the base model and the adapters are in /code/models.
# DATAMATE_DATA / DATAMATE_RESULT / DATAMATE_PYTHON exist only to run this outside the image.
set -uo pipefail

CODE="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATAMATE_DATA:-/data}"
RESULT="${DATAMATE_RESULT:-/result}"
PYTHON="${DATAMATE_PYTHON:-python3}"
PORT=8000
URL="http://127.0.0.1:$PORT/v1"

MODELS="$CODE/models"
BASE="$MODELS/Qwen3-4B-Instruct-2507"            # Qwen/Qwen3-4B-Instruct-2507, as packaged
[ -d "$BASE" ] || BASE="Qwen/Qwen3-4B-Instruct-2507"  # outside the image: local Hugging Face cache
DATAMATE_ADAPTER="$MODELS/finetune-20261106T062901Z"  # question -> query spec (llm/query_parser.py)
COLUMN_ADAPTER="$MODELS/columns-latest"               # column roles of a shop's files (llm/column_roles.py)
CANON_ADAPTER="$MODELS/canon-latest"                  # rewrites a noisy question (llm/canonicalizer.py)

export PYTHONPATH="$CODE/src" PYTHONIOENCODING=utf-8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export DATAMATE_LOG_DIR="${DATAMATE_LOG_DIR:-/tmp/datamate_runs}"  # run metrics, off /code
export DATAMATE_COLUMN_LLM_URL="$URL" DATAMATE_CANON_URL="$URL" DATAMATE_CANON_MODE=prefer
export DATAMATE_JUDGE_URL="$URL"  # the base model, no adapter: is a ranking's criterion recorded (guard/criterion_judge.py)
mkdir -p "$RESULT/logs" "$DATAMATE_LOG_DIR"
started=$(date +%s)

# Dynamically detect available LoRA modules
LORA_MODULES=()
[ -d "$DATAMATE_ADAPTER" ] && LORA_MODULES+=("datamate=$DATAMATE_ADAPTER")
[ -d "$COLUMN_ADAPTER" ] && LORA_MODULES+=("columns=$COLUMN_ADAPTER")
[ -d "$CANON_ADAPTER" ] && LORA_MODULES+=("canon=$CANON_ADAPTER")

if [ ${#LORA_MODULES[@]} -gt 0 ]; then
    "$PYTHON" -m vllm.entrypoints.openai.api_server --model "$BASE" --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
        --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --seed 0 --max-model-len 8512 --gpu-memory-utilization 0.85 \
        --enable-lora --max-lora-rank 16 --max-loras ${#LORA_MODULES[@]} --lora-modules "${LORA_MODULES[@]}" \
        > "$RESULT/logs/vllm.log" 2>&1 &
else
    "$PYTHON" -m vllm.entrypoints.openai.api_server --model "$BASE" --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
        --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --seed 0 --max-model-len 8512 --gpu-memory-utilization 0.85 \
        > "$RESULT/logs/vllm.log" 2>&1 &
fi
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null' EXIT

ready=0
for _ in $(seq 1 360); do  # up to 30 minutes for weights, compilation and CUDA graphs
    if "$PYTHON" -c "import urllib.request; urllib.request.urlopen('$URL/models', timeout=3)" 2>/dev/null; then
        ready=1; break
    fi
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 5
done
echo "vLLM ready=$ready after $(( $(date +%s) - started ))s"

if [ "$ready" = 1 ]; then
    if [ -d "$DATAMATE_ADAPTER" ]; then
        "$PYTHON" "$CODE/src/datamate/cli/submit.py" --set-dir "$DATA" --out "$RESULT/submission.jsonl" \
            --log-dir "$RESULT/logs" --policy router --backend vllm_api --vllm-url "$URL" \
            --lora-path "$DATAMATE_ADAPTER" --workers 8 --micro-llm
    else
        "$PYTHON" "$CODE/src/datamate/cli/submit.py" --set-dir "$DATA" --out "$RESULT/submission.jsonl" \
            --log-dir "$RESULT/logs" --policy router --backend vllm_api --vllm-url "$URL" \
            --workers 8 --micro-llm
    fi
else
    # No server: the rules answer what they can, every other question is an abstain.
    echo "[WARN] vLLM server not responding, falling back to deterministic P0 solvers (Zero-Penalty mode)"
    "$PYTHON" "$CODE/src/datamate/cli/submit.py" --set-dir "$DATA" --out "$RESULT/submission.jsonl" \
        --log-dir "$RESULT/logs" --policy p0_only
fi
status=$?
echo "predict.sh exit $status after $(( $(date +%s) - started ))s"
exit $status
