"""Where things are: the repository, the lab, its resources, models and run folders.

Layout (the contest image's /code): src/demo_lab (this package), src/app, models/ (base model
and adapters, not in git), training_code/, logs/ (run logs, not in git)."""

from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
ROOT = LAB_DIR.parents[1]
RESOURCES = LAB_DIR / "resources"
MODELS = ROOT / "models"
CHECKPOINTS = MODELS  # LoRA adapters, one folder each
TRAIN_DIR = ROOT / "train"
RUNS_DIR = ROOT / ".cache" / "datamate_lab"
