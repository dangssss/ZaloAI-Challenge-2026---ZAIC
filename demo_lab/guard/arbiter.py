"""Arbiter: which branch to believe when P0 and the LLM give different answers.

Learned on a train run where both branches answer every question (policy llm_first).
For each P0 solver signature it counts, over the questions where the two answers
differ, how often P0 was right, how often the LLM was right, and how often neither.
P0's answer replaces the LLM's only where P0 was right more often than the LLM on at
least MIN_DISAGREEMENTS such questions; everywhere else the LLM's answer stands.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from demo_lab.evaluation.scoring import score_answer
from demo_lab.guard.router import signature
from demo_lab.paths import RESOURCES

ARBITER_PATH = RESOURCES / "arbiter.json"
MIN_DISAGREEMENTS = 5
NO_ANSWER = (None, "abstain")


# a phone number written after a customer's name: "Chung Loan Hiếu (0907228085)", "Tống Giang Ngọc - 0930 873 461"
PHONE = re.compile(r"\s*[-–(]?\s*(?:\+?84|0)\d(?:[ .]?\d){7,10}\s*\)?")


def _without_phones(answer: Any) -> Any:
    if isinstance(answer, str):
        return PHONE.sub("", answer).strip()
    if isinstance(answer, list):
        return [_without_phones(item) for item in answer]
    if isinstance(answer, dict):
        return {**answer, "rows": _without_phones(answer.get("rows") or [])}
    return answer


def disagree(p0: dict[str, Any], llm: dict[str, Any]) -> bool:
    """Both branches answered, and P0's answer would not be scored right against the LLM's.

    Names that differ only by the phone number written after them are the same answer
    (§9: a customer's name copied with its phone is accepted too).
    """
    if p0.get("type") in NO_ANSWER or llm.get("type") in NO_ANSWER:
        return False
    if score_answer(p0, {"type": llm.get("type"), "answer": llm.get("answer")})[1] == "correct":
        return False
    plain = {**p0, "answer": _without_phones(p0.get("answer"))}
    return score_answer(plain, {"type": llm.get("type"), "answer": _without_phones(llm.get("answer"))})[1] != "correct"


class Arbiter:
    def __init__(self, table: dict[str, list[int]]):
        self.table = table  # signature -> [P0 right, LLM right, neither]

    @classmethod
    def learn(cls, rows: Iterable[dict[str, Any]]) -> "Arbiter":
        """From the trace rows of a train llm_first run: p0, p0_reason, llm_prediction, truth."""
        table: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for row in rows:
            p0, llm = row.get("p0") or {}, row.get("llm_prediction") or {}
            if not disagree(p0, llm):
                continue
            p0_right = score_answer(p0, row["truth"])[1] == "correct"
            llm_right = score_answer(llm, row["truth"])[1] == "correct"
            table[signature(row.get("p0_reason"), p0.get("type"))][0 if p0_right else 1 if llm_right else 2] += 1
        return cls(dict(table))

    def prefers_p0(self, p0: dict[str, Any], llm: dict[str, Any], p0_reason: Optional[str]) -> bool:
        if not disagree(p0, llm):
            return False
        p0_right, llm_right, neither = self.table.get(signature(p0_reason, p0.get("type")), (0, 0, 0))
        return p0_right + llm_right + neither >= MIN_DISAGREEMENTS and p0_right > llm_right

    def save(self, path: Path = ARBITER_PATH) -> None:
        payload = {"min_disagreements": MIN_DISAGREEMENTS, "columns": ["p0_right", "llm_right", "neither"],
                   "signatures": dict(sorted(self.table.items()))}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = ARBITER_PATH) -> "Arbiter":
        """The learned table, or an empty one (the LLM's answer always stands) before any is learned."""
        if not path.exists():
            return cls({})
        return cls(json.loads(path.read_text(encoding="utf-8"))["signatures"])
