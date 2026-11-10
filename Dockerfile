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

# Copy model weights (cached across code edits)
COPY models/ /code/models/

# Copy training code and verification artifacts
COPY training_code/ /code/training_code/

# Copy metadata, entry point, and source code
COPY predict.sh README.md /code/
COPY src/ /code/src/

# Ensure entry point script is executable
RUN chmod +x /code/predict.sh

# Default container command
CMD ["bash", "/code/predict.sh"]
