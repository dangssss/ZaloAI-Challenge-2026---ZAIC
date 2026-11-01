"""Verifier and abstain governor: the last check before an answer is submitted.

* the answer type must fit what the question asks (app.planner.detect_expected_type);
* app.verifier.DPCVerifier.sanity_check bounds the value (no negative revenue,
  rates within 0–100, ISO dates ...);
* `unanswerable` is an answer scored +1/−1 (§9), `abstain` scores 0: an answer
  that fails a check becomes `abstain`, never `unanswerable`.
"""

from __future__ import annotations

from typing import Any

from app.output import OutputFormatter
from app.planner import detect_expected_type
from app.verifier import DPCVerifier

STRICT_TYPES = ("date", "percent", "boolean", "table")


def check(prediction: dict[str, Any], question: str, ws: Any) -> tuple[dict[str, Any], str]:
    """(final prediction, verdict); verdict is "ok" or why the answer was withheld."""
    answer_type = prediction.get("type")
    if answer_type in ("abstain", "unanswerable"):
        return prediction, "ok"
    qid, value = prediction["id"], prediction.get("answer")
    if answer_type == "list" and not value:
        return OutputFormatter.format(qid, "abstain", None), "empty list"
    if answer_type == "list" and isinstance(value, list) and value:
        import re
        from demo_lab.question.normalizer import fold
        q_fold = fold(question)
        if re.search(r"doanh thu|dthu|thu ve|so don|bill|tien|gia", q_fold) and not re.search(r"san pham|mat hang|khach|mon|thang nao|ngay nao", q_fold) and any(isinstance(x, str) for x in value):
            return OutputFormatter.format(qid, "abstain", None), "list contains strings but question asks numbers"
        if re.search(r"san pham nao|mat hang nao|khach nao|mon nao|nhung san pham|nhung mat hang|best seller", q_fold) and any(isinstance(x, (int, float)) for x in value):
            return OutputFormatter.format(qid, "abstain", None), "list contains numbers but question asks names"
    expected = detect_expected_type(question)
    if expected in STRICT_TYPES and answer_type != expected:
        return OutputFormatter.format(qid, "abstain", None), f"type {answer_type} but question asks {expected}"
    if expected == "string" and answer_type == "list" and isinstance(value, list) and len(value) == 1:
        answer_type, value = "string", value[0]  # "which item ...": one name, not a one-item list
    if expected == "list" and answer_type != "list":
        if answer_type == "string":
            answer_type, value = "list", [value]
        else:
            return OutputFormatter.format(qid, "abstain", None), f"type {answer_type} but question asks a list"
    checked_type, checked_value, _, error = DPCVerifier(ws).sanity_check(answer_type, value, 1.0, question)
    if checked_type == "abstain":
        return OutputFormatter.format(qid, "abstain", None), f"sanity: {error}"
    return OutputFormatter.format(qid, checked_type, checked_value, prediction.get("reason")), "ok"
