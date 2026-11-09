"""Where things are: the repository, the lab, its resources and run folders."""

from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
ROOT = LAB_DIR.parent
RESOURCES = LAB_DIR / "resources"
CHECKPOINTS = LAB_DIR / "checkpoints"
TRAIN_DIR = ROOT / "train"
RUNS_DIR = ROOT / ".cache" / "datamate_lab"
