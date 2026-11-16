# Reference Dockerfile per Zalo AI Challenge 2026 - DataMate Submission Guide (§8, §9)
# Base image supports RTX 5090 (Blackwell compute capability 12.0) with CUDA >= 12.8, PyTorch 2.7.1, vLLM 0.10.1.1
FROM vllm/vllm-openai:v0.10.1.1

# Reset entrypoint so docker run starts predict.sh, not the default vLLM server
ENTRYPOINT []

# Offline and environment configurations
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_NO_CACHE_DIR=1 \
    NCCL_P2P_DISABLE=1 \
    PYTHONPATH=/code/src \
    PYTHONIOENCODING=utf-8 \
    DATAMATE_LOG_DIR=/tmp/datamate_runs

WORKDIR /code

# Install inference dependencies
COPY requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir -r /code/requirements.txt

# Two-GPU NCCL initialization workaround (Section 4 & 8)
RUN pip install --no-cache-dir --no-deps nvidia-nccl-cu12==2.27.7

# Training environment (Docker guide §8): the pinned training dependencies in their own venv,
# apart from the inference packages above (Unsloth pins another transformers than vLLM).
# Use: /code/training_code/.venv-train/bin/python training_code/src/train_unsloth_lora.py ...
COPY training_code/requirements.txt /code/training_code/requirements.txt
RUN python3 -m venv /code/training_code/.venv-train && \
    uv pip install --python /code/training_code/.venv-train/bin/python --no-cache \
        --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 && \
    uv pip install --python /code/training_code/.venv-train/bin/python --no-cache \
        -r /code/training_code/requirements.txt

# Ensure destination directories exist
RUN mkdir -p /code/models /code/training_code /code/src /result/logs

# Copy model weights (cached across code edits)
COPY models/ /code/models/

# Copy training code and verification artifacts
COPY training_code/ /code/training_code/

# Copy metadata, entry point, and source code
COPY predict.sh README.md README.vi.md /code/
COPY src/ /code/src/

# Ensure shell scripts are executable with Unix permissions
RUN chmod +x /code/predict.sh && \
    find /code -type f -name "*.sh" -exec chmod +x {} +

# Default container command
CMD ["bash", "/code/predict.sh"]
