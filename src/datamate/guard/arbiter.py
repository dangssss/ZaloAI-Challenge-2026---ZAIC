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

from datamate.evaluation.scoring import score_answer
from datamate.guard.router import signature
from datamate.paths import RESOURCES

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

    def prefers_p0(self, p0: dict[str, Any], llm: dict[str, Any], p0_reason: Optional[str],
                   expected_type: Optional[str] = None, hybrid: Optional[dict[str, Any]] = None) -> bool:
        if not disagree(p0, llm):
            return False
        if expected_type and p0.get("type") != expected_type:
            return False
        if hybrid and hybrid.get("type") not in NO_ANSWER and not disagree(hybrid, llm):
            return False
        p0_right, llm_right, neither = self.table.get(signature(p0_reason, p0.get("type")), (0, 0, 0))
        return p0_right + llm_right + neither >= MIN_DISAGREEMENTS and p0_right > llm_right

    def semantic_cross_check(
        self,
        p0: dict[str, Any],
        llm: dict[str, Any],
        hybrid: Optional[dict[str, Any]] = None,
        expected_type: Optional[str] = None,
        unmatched: bool = False,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """5-Layer Dual-Track Consensus & Cross-Checking Engine.
        Returns (winning_candidate, verdict) if confident consensus is reached,
        or (None, reason) when Zero-Error Shield must trigger (abstain).
        """
        p0_type = p0.get("type")
        llm_type = llm.get("type")
        p0_valid = p0_type not in NO_ANSWER
        llm_valid = llm_type not in NO_ANSWER
        hybrid_valid = hybrid is not None and hybrid.get("type") not in NO_ANSWER

        # Tầng 1: Value Agreement (Đồng thuận giá trị giữa P0 và LLM)
        if p0_valid and llm_valid and not disagree(p0, llm):
            return p0, "consensus_p0_llm_agree"
        if p0_type == "unanswerable" and llm_type == "unanswerable":
            return p0, "consensus_unanswerable"

        # Tầng 3: Discrepancy Breakdown on 4 Axes
        if expected_type is not None:
            if p0_valid and p0_type != expected_type and p0_type != "unanswerable":
                p0_valid = False
            if llm_valid and llm_type != expected_type and llm_type != "unanswerable":
                llm_valid = False
            if hybrid_valid and hybrid.get("type") != expected_type and hybrid.get("type") != "unanswerable":
                hybrid_valid = False

        if unmatched:
            p0_valid = False

        # Tầng 4: Consensus Rule (2/3 majority)
        if hybrid_valid and llm_valid and not disagree(hybrid, llm):
            return llm, "consensus_hybrid_llm"

        if hybrid_valid and p0_valid and not disagree(hybrid, p0):
            return p0, "consensus_hybrid_p0"

        if llm_valid and not p0_valid and not hybrid_valid:
            return llm, "consensus_llm_by_type"

        if p0_valid and not llm_valid and not hybrid_valid:
            return p0, "consensus_p0_by_type"

        # Tầng 5: Zero-Error Shield
        return None, "zero_error_shield"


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
