#!/bin/bash
# vLLM server for datamate's vllm_api backend, inside WSL (vLLM runs on Linux only).
#
#   wsl -d Ubuntu -- bash src/datamate/cli/vllm_wsl.sh setup     # once: uv, Python 3.12 env, vLLM, a C compiler
#   wsl -d Ubuntu -- bash src/datamate/cli/vllm_wsl.sh serve [adapter dir] [column adapter dir]
#   python src/datamate/cli/run_pipeline.py --split internal_test --backend vllm_api --vllm-url http://localhost:8000/v1
#
# No sudo needed: WSL's Ubuntu has no pip or gcc, so uv brings Python and zig's clang stands in
# for the C compiler Triton builds its kernels with. The base model is read from the Windows
# Hugging Face cache; the LoRA is served as "datamate" (llm/local_model.py LORA_NAME).
# One question at a time vLLM is no faster than HF here (~4.4 s per LLM call on a 4060 Ti):
# its gain is parallel requests (8 at once: ~0.6 s each).
set -e
ENV="${VLLM_ENV:-$HOME/vllm-env}"  # VLLM_ENV=$HOME/vllm0101-env: the contest image's vLLM 0.10.1.1
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"

case "${1:-serve}" in
  setup)
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    uv venv --python 3.12 "$ENV"
    VIRTUAL_ENV="$ENV" uv pip install vllm ziglang
    mkdir -p "$ENV/cc"
    printf '#!/bin/bash\nexec "%s/bin/python" -m ziglang cc "$@"\n' "$ENV" > "$ENV/cc/cc"
    chmod +x "$ENV/cc/cc"
    "$ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'cuda', torch.cuda.is_available())"
    ;;
  serve)
    ADAPTER="${2:-$REPO/models/finetune-20261102T021257Z}"
    # The column-role adapter (llm/column_roles.py), served beside the parser's as "columns" when present.
    COLUMN_ADAPTER="${3:-${COLUMN_ADAPTER:-$REPO/models/columns-latest}}"
    # The question-rewrite adapter (llm/canonicalizer.py, DATAMATE_CANON_URL), as "canon" when present.
    CANON_ADAPTER="${CANON_ADAPTER:-$REPO/models/canon-latest}"
    LORAS=("datamate=$ADAPTER")
    [ -d "$COLUMN_ADAPTER" ] && LORAS+=("columns=$COLUMN_ADAPTER")
    [ -d "$CANON_ADAPTER" ] && LORAS+=("canon=$CANON_ADAPTER")
    WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
    # Weights read from the Windows drive (9P) can stall for many minutes; a copy in WSL loads in ~1 min.
    LOCAL_CACHE="$HOME/hf-cache"
    if [ ! -d "$LOCAL_CACHE/models--Qwen--Qwen3-4B-Instruct-2507" ]; then
      mkdir -p "$LOCAL_CACHE" && cp -r "$WIN_HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507" "$LOCAL_CACHE/"
    fi
    export HF_HUB_CACHE="${HF_HUB_CACHE:-$LOCAL_CACHE}" HF_HUB_OFFLINE=1
    export CC="$ENV/cc/cc" TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib
    # FlashInfer's sampler JIT-compiles with nvcc, which WSL lacks; greedy decoding does not need it.
    export VLLM_USE_FLASHINFER_SAMPLER=0
    exec "$ENV/bin/vllm" serve Qwen/Qwen3-4B-Instruct-2507 --host 0.0.0.0 --port 8000 --dtype bfloat16 \
      --max-model-len 8512 --gpu-memory-utilization 0.85 \
      --enable-lora --max-lora-rank 16 --max-loras 3 --lora-modules "${LORAS[@]}"
    ;;
  *)
    echo "usage: vllm_wsl.sh setup | serve [adapter dir]" >&2
    exit 2
    ;;
esac
