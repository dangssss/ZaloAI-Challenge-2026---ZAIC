"""Where things are: the repository, the package, its resources, models and run folders.

Layout (the contest image's /code): src/datamate (this package, with engine_core), models/ (base
model and adapters, not in git), training_code/, tests/, logs/ (run logs, not in git)."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parents[1]
RESOURCES = PACKAGE_DIR / "resources"
MODELS = ROOT / "models"
CHECKPOINTS = MODELS  # LoRA adapters, one folder each
TRAIN_DIR = ROOT / "train"
RUNS_DIR = ROOT / ".cache" / "datamate_lab"
