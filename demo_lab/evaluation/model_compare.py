"""Compare local LLMs in the whole pipeline, one model on the GPU at a time.

Every model answers the same questions (same split, same --limit sample) with
the same policy, so the rows differ only by the model. On held-out splits the
rows hold aggregates only, like every held-out run.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Optional

from demo_lab.evaluation.runner import run_split
from demo_lab.evaluation.runs import write_json
from demo_lab.llm.local_model import MODELS
from demo_lab.paths import RUNS_DIR
from demo_lab.pipeline import build_pipeline, load_model


def _row(name: str, report: dict[str, Any], seconds: float, peak_vram_gib: Optional[float]) -> dict[str, Any]:
    metrics, llm = report["metrics"], report.get("llm", {})
    branch = report["status_by_branch"].get("llm", {})
    answered = branch.get("correct", 0) + branch.get("incorrect", 0)
    return {"model": name, "questions": report["questions"], "PA": metrics["PA"],
            "correct": metrics["Correct"], "wrong": metrics["Incorrect"], "abstain": metrics["Abstain"],
            "llm_answers": answered, "llm_precision": round(branch.get("correct", 0) / answered, 4) if answered else None,
            "valid_spec_rate": llm.get("valid_spec_rate"), "retry_rate": llm.get("retry_rate"),
            "llm_seconds_p50": llm.get("seconds_p50"), "llm_seconds_p95": llm.get("seconds_p95"),
            "tokens_per_second": llm.get("tokens_per_second"), "peak_vram_gib": peak_vram_gib,
            "run_minutes": round(seconds / 60, 1)}


def compare_models(names: Optional[list[str]] = None, split: str = "train", limit: Optional[int] = 100,
                   policy: str = "router", progress_every: int = 25) -> list[dict[str, Any]]:
    """One row per model, also saved to .cache/datamate_lab/models-<split>-<time>.json.

    A model that fails to load or run gets a row with its error.
    """
    import torch

    rows = []
    for name in names or list(MODELS):
        model, started = None, time.perf_counter()
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model = load_model(name)
            report, run_dir = run_split(build_pipeline(policy=policy, model=model), split, limit, progress_every)
            peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
            rows.append({**_row(name, report, time.perf_counter() - started, peak), "run": run_dir.name})
        except Exception as error:  # a gated or broken model is a row, not the end of the comparison
            rows.append({"model": name, "error": f"{type(error).__name__}: {error}"})
        finally:
            if model is not None:
                model.unload()
        print(rows[-1], flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(RUNS_DIR / f"models-{split}-{stamp}.json",
               {"split": split, "limit": limit, "policy": policy, "rows": rows})
    return rows


def saved_comparisons() -> list[dict[str, Any]]:
    """Every saved comparison, newest first: {"file", "split", "limit", "policy", "rows"}."""
    files = sorted(RUNS_DIR.glob("models-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"file": p.name, **json.loads(p.read_text(encoding="utf-8"))} for p in files]
