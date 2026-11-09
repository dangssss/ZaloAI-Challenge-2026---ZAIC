"""Execute hand-written seed plans of train questions and score them against real answers.

    python src/demo_lab/scripts/plan_check.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def check_seed_plans() -> list[dict]:
    from demo_lab.ingest.workspace import get_lab_workspace
    from app.temporal import TemporalEngine
    from demo_lab.evaluation.runs import read_jsonl
    from demo_lab.engine.plan_executor import execute_plan
    from demo_lab.evaluation.plan_seeds import SEEDS
    from demo_lab.evaluation.scoring import score_answer

    questions = {row["id"]: row for row in read_jsonl(ROOT / "train/questions.jsonl")}
    answers = {row["id"]: row for row in read_jsonl(ROOT / "train/answers.jsonl")}
    engine = TemporalEngine(str(ROOT / "train/calendar.csv"))
    results = []
    for seed in SEEDS:
        question = questions.get(seed["id"])
        if question is None:
            continue
        ws = get_lab_workspace(question["business_id"], is_test=False)
        prediction, status = execute_plan(question, seed["plan"], ws, engine)
        verdict = score_answer(prediction, answers[seed["id"]])[1]
        results.append({"id": seed["id"], "question": question["question"], "status": status, "verdict": verdict,
                        "prediction": prediction.get("answer", prediction["type"]),
                        "truth": answers[seed["id"]].get("answer", answers[seed["id"]]["type"])})
    return results


if __name__ == "__main__":
    rows = check_seed_plans()
    print(dict(Counter(row["verdict"] for row in rows)))
    for row in rows:
        print(f"{row['verdict']:9} {row['status']:34} pred={str(row['prediction'])[:28]:28} truth={str(row['truth'])[:28]:28} | {row['question'][:70]}")
