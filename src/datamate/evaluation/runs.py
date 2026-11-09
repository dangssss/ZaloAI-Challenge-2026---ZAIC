"""Reproducible lab runs around the DataMate pipeline: run folders, shop split, P0 scoring.

run_pipeline.py and p0_records.py call these functions; nothing is loaded at
import time. Artifacts go under .cache/datamate_lab/<run>/ only.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

ARTIFACT_ROOT = Path(".cache/datamate_lab")
DEFAULT_SEED = 20261028
SPLITS = ("validation", "internal_test")
# Inputs whose hashes go into every run's metadata, so a result can be traced to its code and data.
TRACKED_SOURCES = ("train/questions.jsonl", "train/answers.jsonl", "train/calendar.csv", "train/rulebook.md",
                   "src/datamate/engine_core/*.py", "src/datamate/**/*.py", "src/datamate/resources/*",
                   "training_code/**/*.py")


@dataclass(frozen=True)
class LabConfig:
    """Data, model and runtime settings for one lab run."""

    root: Path
    run_dir: Path
    seed: int = DEFAULT_SEED
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    eval_split: str = "validation"
    eval_limit: Optional[int] = None

    @property
    def split_dir(self) -> Path:
        return self.run_dir / "labeled_split"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 4)


def preflight(config: LabConfig, require_gpu: bool = False) -> dict[str, Any]:
    """Check train data and, if asked, a CUDA GPU before a run."""
    root = config.root.resolve()
    required = [root / "train/questions.jsonl", root / "train/answers.jsonl", root / "train/calendar.csv"]
    missing = [str(path) for path in required if not path.is_file()]
    if not (root / "train/data").is_dir():
        missing.append(str(root / "train/data"))
    if missing:
        raise FileNotFoundError(f"Training data missing: {missing}")
    gpu: dict[str, Any] = {"available": False}
    try:
        import torch
        gpu["available"] = bool(torch.cuda.is_available())
        if gpu["available"]:
            gpu.update(name=torch.cuda.get_device_name(0),
                       vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
                       bf16=bool(torch.cuda.is_bf16_supported()))
    except ImportError:
        gpu["torch"] = "missing"
    if require_gpu and not gpu["available"]:
        raise RuntimeError("A CUDA GPU is required for model runs.")
    return {"root": str(root), "gpu": gpu}


def prepare_run(config: LabConfig) -> dict[str, Any]:
    """Create a new run folder under .cache/datamate_lab/ and record its metadata."""
    artifact_root = (config.root / ARTIFACT_ROOT).resolve()
    run_dir = config.run_dir.resolve()
    if not run_dir.is_relative_to(artifact_root) or run_dir == artifact_root:
        raise ValueError("run_dir must be a new folder under .cache/datamate_lab/")
    if not (0 < config.val_ratio < 1 and 0 < config.test_ratio < 1 and config.val_ratio + config.test_ratio < 1):
        raise ValueError("val_ratio and test_ratio must be positive and sum to less than one")
    if config.eval_split not in SPLITS:
        raise ValueError(f"eval_split must be one of {SPLITS}")
    if config.eval_limit is not None and config.eval_limit <= 0:
        raise ValueError("eval_limit must be positive or None")
    config.run_dir.mkdir(parents=True, exist_ok=False)
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.root, capture_output=True,
                                    text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    packages = {}
    for name in ("torch", "transformers", "peft", "datasets", "accelerate", "bitsandbytes", "pandas", "duckdb"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    metadata = {
        "config": asdict(config), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit, "python": platform.python_version(), "packages": packages,
        "sha256": {path.relative_to(config.root).as_posix(): file_sha256(path)
                   for pattern in TRACKED_SOURCES for path in sorted(config.root.glob(pattern)) if path.is_file()},
    }
    write_json(config.run_dir / "run_metadata.json", metadata)
    return metadata


def split_by_shop(config: LabConfig) -> dict[str, Any]:
    """Split train questions by shop into train / validation / internal_test, real answers only."""
    preflight(config)
    if config.split_dir.exists():
        manifest_path = config.split_dir / "manifest.json"
        if manifest_path.exists():
            with manifest_path.open(encoding="utf-8") as f:
                import json
                return json.load(f)
        raise FileExistsError(config.split_dir)
    questions = read_jsonl(config.root / "train/questions.jsonl")
    answers = {row["id"]: row for row in read_jsonl(config.root / "train/answers.jsonl")}
    question_ids = [row["id"] for row in questions]
    if len(question_ids) != len(set(question_ids)) or set(question_ids) != set(answers):
        raise ValueError("Question and answer IDs do not match one to one")
    shops = sorted({row["business_id"] for row in questions})
    random.Random(config.seed).shuffle(shops)
    n_val = max(1, round(len(shops) * config.val_ratio))
    n_test = max(1, round(len(shops) * config.test_ratio))
    if n_val + n_test >= len(shops):
        raise ValueError("Not enough shops for train/validation/internal_test")
    members = {"validation": set(shops[:n_val]), "internal_test": set(shops[n_val:n_val + n_test]),
               "train": set(shops[n_val + n_test:])}
    config.split_dir.mkdir(parents=True)
    rows_by_split = {split: [row for row in questions if row["business_id"] in shop_ids]
                     for split, shop_ids in members.items()}
    for split, rows in rows_by_split.items():
        write_json(config.split_dir / f"{split}_ids.json", {"ids": [row["id"] for row in rows]})
    manifest = {
        "source": "train/questions.jsonl + train/answers.jsonl",
        "label_kind": "ground_truth_final_answer",
        "seed": config.seed, "val_ratio": config.val_ratio, "test_ratio": config.test_ratio,
        "train_businesses": sorted(members["train"]),
        "val_businesses": sorted(members["validation"]),
        "internal_test_businesses": sorted(members["internal_test"]),
        "counts": {split: len(rows) for split, rows in rows_by_split.items()},
        "types": {split: dict(Counter(answers[row["id"]]["type"] for row in rows)) for split, rows in rows_by_split.items()},
        "source_sha256": {"questions": file_sha256(config.root / "train/questions.jsonl"),
                          "answers": file_sha256(config.root / "train/answers.jsonl")},
    }
    write_json(config.split_dir / "manifest.json", manifest)
    return manifest


def load_split(config: LabConfig, split: Optional[str] = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Questions and real answers of one split, in file order (eval_limit applied)."""
    split = split or config.eval_split
    ids = set(json.loads((config.split_dir / f"{split}_ids.json").read_text(encoding="utf-8"))["ids"])
    questions = [row for row in read_jsonl(config.root / "train/questions.jsonl") if row["id"] in ids]
    if config.eval_limit is not None:
        questions = questions[:config.eval_limit]
    answers = {row["id"]: row for row in read_jsonl(config.root / "train/answers.jsonl")}
    return questions, [answers[row["id"]] for row in questions]


def evaluate_planner(config: LabConfig, questions: list[dict[str, Any]], truths: list[dict[str, Any]],
                     use_view_solvers: bool = True, normalize_questions: bool = False,
                     lab_ingestion: bool = True) -> dict[str, Any]:
    """Run the lab planner (P0 + lab additions) on every question and score it (strict scorer)."""
    from datamate.engine_core.decision import DecisionController
    from datamate.engine_core.ingestion import get_workspace
    from datamate.ingest.workspace import get_lab_workspace
    from datamate.engine_core.output import OutputFormatter
    from datamate.engine_core.temporal import TemporalEngine
    from datamate.solvers.planner import LabPlanner
    from datamate.evaluation.scoring import compute_pa_metrics, score_answer

    planner = LabPlanner(TemporalEngine(str(config.root / "train/calendar.csv")),
                         use_view_solvers=use_view_solvers, normalize_questions=normalize_questions)
    controller = DecisionController()
    truth_map = {row["id"]: row for row in truths}
    records, predictions, seconds = [], [], []
    for question in questions:
        started = time.perf_counter()
        error, reason, confidence, answer_type = None, None, 0.0, None
        try:
            load = get_lab_workspace if lab_ingestion else get_workspace
            ws = load(question["business_id"], is_test=False)
            answer_type, value, confidence, reason = planner.plan_and_execute(
                question["question"], question["as_of_date"], ws)
            prediction = controller.decide(question["id"], answer_type, value, confidence, reason)
        except Exception as exc:  # recorded per question; one failure must not stop the run
            error = f"{type(exc).__name__}: {exc}"
            prediction = OutputFormatter.format(question["id"], "abstain", None)
        seconds.append(time.perf_counter() - started)
        predictions.append(prediction)
        truth = truth_map[question["id"]]
        records.append({
            "id": question["id"], "business_id": question["business_id"], "question": question["question"],
            "as_of_date": question["as_of_date"], "p0_answer_type": answer_type, "truth": truth,
            "prediction": prediction, "status": score_answer(prediction, truth)[1],
            "confidence": confidence, "reason": reason, "exception": error,
            "query_seconds": round(seconds[-1], 4),
        })
    by_shop: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_shop[record["business_id"]].append(record["prediction"])
    return {
        "metrics": compute_pa_metrics(predictions, truths),
        "prediction_types": dict(Counter(p["type"] for p in predictions)),
        "by_business": {shop: compute_pa_metrics(preds, [truth_map[p["id"]] for p in preds])
                        for shop, preds in by_shop.items()},
        "query_latency_seconds": {"p50": percentile(seconds, .5), "p95": percentile(seconds, .95),
                                  "mean": round(statistics.mean(seconds), 4) if seconds else None},
        "exceptions": sum(bool(record["exception"]) for record in records),
        "records": records,
    }
