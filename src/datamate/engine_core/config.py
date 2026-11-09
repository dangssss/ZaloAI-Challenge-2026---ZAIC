import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_TRAIN_DIR = PROJECT_ROOT / "train"
DATA_TEST_DIR = PROJECT_ROOT / "public_test"
RESULT_DIR = PROJECT_ROOT / "result"
LOGS_DIR = RESULT_DIR / "logs"
CACHE_DIR = PROJECT_ROOT / ".cache"

for p in [RESULT_DIR, LOGS_DIR, CACHE_DIR]:
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:  # a read-only /code in the contest image: nothing here writes to them
        pass

# Evaluation Settings
CONFIDENCE_THRESHOLD = 0.90  # Optimal calibrated threshold: if confidence < 0.90 -> abstain
ENABLE_ABSTAIN = True

# Logging
LOG_LEVEL = "INFO"
