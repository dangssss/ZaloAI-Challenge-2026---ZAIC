"""Verifier and abstain governor: the last check before an answer is submitted.

* the answer type must fit what the question asks (engine_core.planner.detect_expected_type);
* engine_core.verifier.DPCVerifier.sanity_check bounds the value (no negative revenue,
  rates within 0–100, ISO dates ...);
* `unanswerable` is an answer scored +1/−1 (§9), `abstain` scores 0: an answer
  that fails a check becomes `abstain`, never `unanswerable`.
"""

from __future__ import annotations

import re
from typing import Any

from datamate.engine_core.output import OutputFormatter
from datamate.engine_core.planner import detect_expected_type
from datamate.engine_core.verifier import DPCVerifier

STRICT_TYPES = ("date", "percent", "boolean", "table")
EACH_AMOUNT = r"\b(?:tung|tug|moi) (?:nguoi|khach|mon|mat hang|san pham|nhan vien|tho|nha cung cap)\b.*\b(?:bao nhieu|bn|bnhiu)\b"


ONE_AMOUNT = r"\b(?:bao nhieu|bn|bnhiu|may)\b"
SEVERAL = r"\b(?:nao|nhung|liet ke|ke ten|top|lan luot|moi|tung|tug|theo|cac thang|cac ngay|cac tuan)\b"


def asks_one_amount(question: str) -> bool:
    """The question asks one amount: one "bao nhiêu", and no word asking several values or names."""
    import re
    from datamate.solvers.intent import TWO_VALUES
    from datamate.question.normalizer import fold, fold_tokens, normalize_question
    text = fold(normalize_question(question).text)
    return bool(re.search(ONE_AMOUNT, text)) and not re.search(SEVERAL, text) \
        and not TWO_VALUES.search(" ".join(fold_tokens(text)))


def asks_each_amount(question: str) -> bool:
    """The question asks an amount for each entity it lists ("mỗi khách đang nợ bao nhiêu")."""
    import re
    from datamate.question.normalizer import fold, normalize_question
    return any(re.search(EACH_AMOUNT, fold(text)) for text in (question, normalize_question(question).text))


def check(prediction: dict[str, Any], question: str, ws: Any) -> tuple[dict[str, Any], str]:
    """(final prediction, verdict); verdict is "ok" or why the answer was withheld."""
    answer_type = prediction.get("type")
    if answer_type in ("abstain", "unanswerable"):
        return prediction, "ok"
    qid, value = prediction["id"], prediction.get("answer")
    if answer_type == "list" and not value:
        return OutputFormatter.format(qid, "abstain", None), "empty list"
    if answer_type == "list" and isinstance(value, list) and value:
        from datamate.question.normalizer import fold
        q_fold = fold(question)
        if re.search(r"doanh thu|dthu|thu ve|so don|bill|tien|gia", q_fold) and not re.search(r"san pham|mat hang|khach|mon|thang nao|ngay nao", q_fold) and any(isinstance(x, str) for x in value):
            return OutputFormatter.format(qid, "abstain", None), "list contains strings but question asks numbers"
        if re.search(r"san pham nao|mat hang nao|khach nao|mon nao|nhung san pham|nhung mat hang|best seller", q_fold) and any(isinstance(x, (int, float)) for x in value):
            return OutputFormatter.format(qid, "abstain", None), "list contains numbers but question asks names"
    from datamate.question.normalizer import LONE_HOW_MANY
    # "có nhiêu mặt hàng không bán được" asks how many, not yes or no
    expected = detect_expected_type(LONE_HOW_MANY.sub("bao nhiêu", question))
    if expected == "percent" and answer_type == "number":
        from datamate.question.normalizer import fold
        q_fold = fold(question)
        is_real_percent = bool(re.search(r"\b(?:bao nhieu %|bao nhieu phan tram|ti le|ty le|chiem bao nhieu|% doanh thu|% dthu|% so don)\b", q_fold)) or \
            (bool(re.search(r"\b(?:thay doi|tang|giam|bien dong|tang truong)\b.*\b(?:bao nhieu|bn|bnhiu)\b", q_fold)) and not re.search(r"\b(?:bao nhieu tien|bao nhieu don|bao nhieu ly|bao nhieu chai|bao nhieu hop|bao nhieu tuyp)\b", q_fold))
        if not is_real_percent:
            expected = "number"
    if expected in STRICT_TYPES and answer_type != expected:
        return OutputFormatter.format(qid, "abstain", None), f"type {answer_type} but question asks {expected}"
    if expected == "string" and answer_type == "list" and isinstance(value, list) and len(value) == 1:
        answer_type, value = "string", value[0]  # "which item ...": one name, not a one-item list
    if expected == "list" and answer_type in ("number", "percent") and asks_one_amount(question):
        expected = answer_type  # "nhóm nước ép cộng lại bán mấy ly": one amount
    if expected == "list" and answer_type == "table" and asks_each_amount(question):
        expected = "table"  # "top 3 khách nợ, mỗi khách đang nợ bao nhiêu": names with amounts
    if expected == "list" and answer_type != "list":
        if answer_type == "string":
            answer_type, value = "list", [value]
        else:
            return OutputFormatter.format(qid, "abstain", None), f"type {answer_type} but question asks a list"
    checked_type, checked_value, _, error = DPCVerifier(ws).sanity_check(answer_type, value, 1.0, question)
    if checked_type == "table" and isinstance(checked_value, dict) and "rows" in checked_value:
        cleaned_rows = []
        for row in checked_value["rows"]:
            cleaned_row = []
            for cell in row:
                if isinstance(cell, str):
                    cell = re.sub(r"\s*[-–]\s*\+?\d[\d\s]+$", "", cell)
                    cell = re.sub(r"\s*\(\s*\+?\d[\d\s]+\s*\)$", "", cell).strip()
                cleaned_row.append(cell)
            cleaned_rows.append(cleaned_row)
        checked_value["rows"] = cleaned_rows
    if checked_type == "abstain":
        return OutputFormatter.format(qid, "abstain", None), f"sanity: {error}"
    return OutputFormatter.format(qid, checked_type, checked_value, prediction.get("reason")), "ok"
