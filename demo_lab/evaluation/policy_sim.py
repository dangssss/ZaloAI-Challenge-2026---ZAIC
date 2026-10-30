"""Compare routing policies offline on a train trace that holds both branches' answers.

A `run_pipeline.py --split train --policy llm_first` trace records, per question,
P0's answer, the LLM branch's answer and the truth. Every policy is a rule for
picking one of them, so all can be scored on the same questions without
running the model again. Train split only.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from demo_lab.guard.router import TRUST_MIN, TrustTable, signature
from demo_lab.evaluation.scoring import score_answer

ABSTAIN = {"type": "abstain"}
Policy = Callable[[dict[str, Any], TrustTable], dict[str, Any]]


def _answered(prediction: Any) -> bool:
    return isinstance(prediction, dict) and prediction.get("type") not in (None, "abstain")


def _p0_precision(row: dict[str, Any], trust: TrustTable) -> float:
    precision = trust.precision(signature(row["p0_reason"], row["p0"].get("type")))
    return trust.prior if precision is None else precision


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return score_answer(a, {"type": b.get("type"), "answer": b.get("answer")})[1] == "correct"


def p0_only(row, trust):
    return row["p0"]


def p0_first(row, trust):
    return row["p0"] if _answered(row["p0"]) else (row["llm_prediction"] or ABSTAIN)


def llm_first(row, trust):
    return row["llm_prediction"] if _answered(row["llm_prediction"]) else (row["p0"] if _p0_precision(row, trust) > 0.5 else ABSTAIN)


def router(row, trust):
    if _answered(row["p0"]) and _p0_precision(row, trust) >= TRUST_MIN:
        return row["p0"]
    return llm_first(row, trust)


def agree(row, trust):
    """Both answered and agree: answer. Disagree: the branch with the better record. One answered: it."""
    p0, llm = row["p0"], row["llm_prediction"]
    if _answered(p0) and _answered(llm):
        if _same(p0, llm):
            return p0
        return p0 if _p0_precision(row, trust) >= TRUST_MIN else llm
    return llm_first(row, trust)


POLICIES: dict[str, Policy] = {"p0_only": p0_only, "p0_first": p0_first, "llm_first": llm_first,
                               "router": router, "agree": agree}


def simulate(rows: list[dict[str, Any]], trust: TrustTable) -> dict[str, dict[str, Any]]:
    out = {}
    for name, policy in POLICIES.items():
        statuses = Counter(score_answer(policy(row, trust) or ABSTAIN, row["truth"])[1] for row in rows)
        n = len(rows)
        out[name] = {"PA": round((statuses["correct"] - statuses["incorrect"]) / n, 4) if n else 0.0, **statuses}
    return out


def branch_table(rows: list[dict[str, Any]]) -> dict[str, Counter]:
    """How each branch did when it answered, and when both answered whether they agreed."""
    table = {"p0": Counter(), "llm": Counter(), "both": Counter()}
    for row in rows:
        p0, llm = row["p0"], row["llm_prediction"]
        for key, prediction in (("p0", p0), ("llm", llm)):
            if _answered(prediction):
                table[key][score_answer(prediction, row["truth"])[1]] += 1
        if _answered(p0) and _answered(llm):
            same = "agree" if _same(p0, llm) else "differ"
            table["both"][f"{same}:{score_answer(p0, row['truth'])[1]}/{score_answer(llm, row['truth'])[1]}"] += 1
    return table


def load_trace(path: Path) -> list[dict[str, Any]]:
    """Rows of a train trace that carry the LLM branch's answer."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if "llm_prediction" in r]
