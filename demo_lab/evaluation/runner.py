"""Run the pipeline on a split of train/ and score it.

Train runs write one trace line per question (for diagnosis). Held-out splits
(validation, internal_test) write metrics and counts only, so their errors never
steer the code.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from demo_lab.evaluation.runs import SPLITS, LabConfig, load_split, percentile, prepare_run, split_by_shop, write_json
from demo_lab.evaluation.scoring import compute_pa_metrics, score_answer
from demo_lab.paths import ROOT, RUNS_DIR
from demo_lab.pipeline import Pipeline, answer_all, trace_row

SAMPLE_SEED = 20261030  # the same --limit sample every time


def run_split(pipeline: Pipeline, split: str = "train", limit: Optional[int] = None,
              progress_every: int = 25, workers: int = 1, synthetic: Optional[Path] = None) -> tuple[dict[str, Any], Path]:
    """(report, run folder). The report holds aggregates; train runs also write trace.jsonl.

    `synthetic`: a folder written by scripts/synth_questions.py (its questions.jsonl and
    answers.jsonl, on the train shops of that split) instead of the labeled split."""
    if split not in ("train", *SPLITS):
        raise ValueError(f"split must be train or one of {SPLITS}")
    kind = "synth-" if synthetic else ""
    name = f"pipeline-{kind}{split}-{pipeline.policy}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config = LabConfig(root=ROOT, run_dir=RUNS_DIR / name)
    prepare_run(config)
    split_by_shop(config)
    if synthetic:
        read = lambda file: [json.loads(line) for line in (Path(synthetic) / file).open(encoding="utf-8") if line.strip()]
        questions, truths = read("questions.jsonl"), read("answers.jsonl")
    else:
        questions, truths = load_split(config, split)
    pairs = list(zip(questions, truths))
    if limit:
        random.Random(SAMPLE_SEED).shuffle(pairs)
        pairs = pairs[:limit]

    held_out = split in SPLITS
    predictions, statuses, branches, llm_statuses, llm_calls = [], [], Counter(), Counter(), []
    by_branch: dict[str, Counter] = {}
    families: dict[str, str] = {}
    if synthetic and (Path(synthetic) / "families.jsonl").exists():
        families = {r["id"]: r["family"] for r in read("families.jsonl")}
    by_family: dict[str, Counter] = {}
    overruled = Counter()  # how the LLM's answer would have scored where the arbiter kept P0's
    log = None if held_out else (config.run_dir / "trace.jsonl").open("w", encoding="utf-8")
    try:
        results = answer_all(pipeline, [question for question, _ in pairs], workers)
        for index, ((question, truth), result) in enumerate(zip(pairs, results), start=1):
            if isinstance(result, Exception):
                raise result
            final, trace = result
            status = score_answer(final, truth)[1]
            predictions.append(final)
            statuses.append(status)
            branches[trace.final_branch] += 1
            by_branch.setdefault(trace.final_branch, Counter())[status] += 1
            if families:
                by_family.setdefault(families.get(question["id"], "?"), Counter())[status] += 1
            if trace.final_branch == "p0_arbiter":
                overruled[score_answer(trace.extra["llm_prediction"], truth)[1]] += 1
            if trace.llm:
                llm_calls.append(trace.llm)
            if trace.llm_status:
                llm_statuses[trace.llm_status.split(":")[0] if held_out else trace.llm_status] += 1
            if log is not None:
                log.write(json.dumps({**trace_row(question, final, trace), "truth": truth, "status": status,
                                      "llm_prediction": trace.extra.get("llm_prediction")},
                                     ensure_ascii=False, default=str) + "\n")
                log.flush()
            if progress_every and (index % progress_every == 0 or index == len(pairs)):
                print(f"{index}/{len(pairs)} {dict(Counter(statuses))}", flush=True)
    finally:
        if log is not None:
            log.close()
    report = {"split": split, "policy": pipeline.policy,
              "model": pipeline.parser.model.model_id if pipeline.parser else None,
              "lora": getattr(pipeline.parser.model, "lora_path", None) if pipeline.parser else None,
              "questions": len(pairs), "metrics": compute_pa_metrics(predictions, [t for _, t in pairs]),
              "branches": dict(branches), "status_by_branch": {b: dict(c) for b, c in by_branch.items()},
              "overruled_llm_status": dict(overruled),
              **({"status_by_family": {f: dict(c) for f, c in sorted(by_family.items())}} if by_family else {}),
              "llm_status_counts": dict(llm_statuses.most_common(30)), "llm": llm_summary(llm_calls)}
    write_json(config.run_dir / "report.json", report)
    return report, config.run_dir


def llm_summary(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates of the LLM calls of a run: how often the spec was valid, retries, speed."""
    if not calls:
        return {"calls": 0}
    seconds = [c["latency_seconds"] for c in calls]
    output_tokens = sum(c.get("output_tokens") or 0 for c in calls)
    return {"calls": len(calls),
            "valid_spec_rate": round(sum(not c["errors"] for c in calls) / len(calls), 4),
            "retry_rate": round(sum(bool(c["retried"]) for c in calls) / len(calls), 4),
            "revise_rate": round(sum(bool(c.get("revised")) for c in calls) / len(calls), 4),
            "seconds_p50": percentile(seconds, .5), "seconds_p95": percentile(seconds, .95),
            "tokens_per_second": round(output_tokens / sum(seconds), 2) if sum(seconds) else None}


def list_runs() -> list[dict[str, Any]]:
    """Every run folder with a report: name, split, policy, questions and PA, newest first."""
    rows = []
    for report_path in sorted(RUNS_DIR.glob("pipeline-*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        metrics = report.get("metrics", {})
        rows.append({"run": report_path.parent.name, "split": report.get("split"), "policy": report.get("policy"),
                     "questions": report.get("questions"), "PA": metrics.get("PA"), "correct": metrics.get("Correct"),
                     "wrong": metrics.get("Incorrect"), "abstain": metrics.get("Abstain")})
    return rows
