"""Score one answer the way the organizers' rules say (rulebook "Per-question scoring").

    number   exact value              percent  equal after rounding to 2 decimals
    string   normalized name equals the answer or one of its accepted forms (aliases)
    date, boolean  exact              list     same order, each element by the string/number rule
    table    columns by normalized name, else by position; rows as a set
    unanswerable is correct only against unanswerable; abstain or a missing answer scores 0.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any


def normalize_name(text: Any) -> str:
    """NFC, lowercase, anything but a letter, digit or space becomes a space, spaces collapsed."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = "".join(char if char.isalnum() or char.isspace() else " " for char in text)
    return re.sub(r"\s+", " ", text).strip()


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _flatten(aliases: Any) -> list[str]:
    if isinstance(aliases, str):
        return [aliases]
    if isinstance(aliases, list):
        return [form for item in aliases for form in _flatten(item)]
    return []


def _name_equal(predicted: Any, expected: str, aliases: Any = None) -> bool:
    if not isinstance(predicted, str):
        return False
    return normalize_name(predicted) in {normalize_name(form) for form in [expected, *_flatten(aliases)]}


def _value_equal(predicted: Any, expected: Any, aliases: Any = None) -> bool:
    """One list element or table cell: the string rule for names, the number rule for numbers."""
    if isinstance(expected, bool):
        return type(predicted) is bool and predicted == expected
    if _is_number(expected):
        return _is_number(predicted) and predicted == expected
    if isinstance(expected, str):
        return _name_equal(predicted, expected, aliases)
    return type(predicted) is type(expected) and predicted == expected


def _list_equal(predicted: Any, expected: list, aliases: Any) -> bool:
    aliases = aliases if isinstance(aliases, list) else []
    return (isinstance(predicted, list) and len(predicted) == len(expected)
            and all(_value_equal(p, e, aliases[i] if i < len(aliases) else None)
                    for i, (p, e) in enumerate(zip(predicted, expected))))


def _column_order(predicted: list, expected: list) -> list[int]:
    """Where each expected column sits in the prediction: by normalized name, else by position."""
    names = [normalize_name(column) for column in predicted]
    wanted = [normalize_name(column) for column in expected]
    if len(set(names)) == len(names) and sorted(names) == sorted(wanted):
        return [names.index(name) for name in wanted]
    return list(range(len(expected)))


def _table_equal(predicted: Any, expected: Any, aliases: Any) -> bool:
    if not isinstance(predicted, dict) or not isinstance(expected, dict):
        return False
    pred_columns, true_columns = predicted.get("columns"), expected.get("columns")
    pred_rows, true_rows = predicted.get("rows"), expected.get("rows")
    if (not isinstance(pred_columns, list) or not isinstance(true_columns, list)
            or len(pred_columns) != len(true_columns)
            or not all(isinstance(column, str) for column in pred_columns)
            or not isinstance(pred_rows, list) or not isinstance(true_rows, list)
            or len(pred_rows) != len(true_rows)):
        return False
    if not all(isinstance(row, list) and len(row) == len(true_columns) for row in pred_rows):
        return False
    order = _column_order(pred_columns, true_columns)
    aliases = aliases if isinstance(aliases, list) else []
    remaining = list(range(len(true_rows)))
    for row in pred_rows:
        row = [row[index] for index in order]
        match = next((k for k in remaining
                      if isinstance(true_rows[k], list) and len(true_rows[k]) == len(row)
                      and all(_value_equal(p, e, aliases[k] if k < len(aliases) else None)
                              for p, e in zip(row, true_rows[k]))), None)
        if match is None:
            return False
        remaining.remove(match)
    return True


def score_answer(prediction: dict[str, Any], ground_truth: dict[str, Any]) -> tuple[int, str]:
    """Return (+1/-1/0, correct/incorrect/abstain) for one labeled answer."""
    pred_type = prediction.get("type")
    true_type = ground_truth.get("type")
    if pred_type in (None, "abstain"):
        return 0, "abstain"
    if pred_type != true_type:
        return -1, "incorrect"
    if pred_type == "unanswerable":
        return 1, "correct"

    predicted = prediction.get("answer")
    expected = ground_truth.get("answer")
    aliases = ground_truth.get("alias")
    if pred_type == "number":
        correct = _is_number(predicted) and _is_number(expected) and predicted == expected
    elif pred_type == "percent":
        correct = _is_number(predicted) and _is_number(expected) and round(predicted, 2) == round(expected, 2)
    elif pred_type == "boolean":
        correct = type(predicted) is bool and predicted == expected
    elif pred_type == "date":
        correct = (isinstance(predicted, str) and bool(re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", predicted))
                   and predicted == expected)
    elif pred_type == "string":
        correct = isinstance(expected, str) and _name_equal(predicted, expected, aliases)
    elif pred_type == "list":
        correct = isinstance(expected, list) and _list_equal(predicted, expected, aliases)
    elif pred_type == "table":
        correct = _table_equal(predicted, expected, aliases)
    else:
        correct = False
    return (1, "correct") if correct else (-1, "incorrect")


def compute_pa_metrics(
    predictions: list[dict[str, Any]], ground_truths: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score by ID, counting missing predictions as abstentions."""
    truth_map = {row["id"]: row for row in ground_truths}
    pred_map = {row["id"]: row for row in predictions if row.get("id") in truth_map}
    counts = {"correct": 0, "incorrect": 0, "abstain": 0}
    by_type: dict[str, dict[str, int]] = {}
    for question_id, truth in truth_map.items():
        prediction = pred_map.get(question_id)
        if prediction is None:
            status = "abstain"
        else:
            _, status = score_answer(prediction, truth)
        counts[status] += 1
        kind = truth.get("type", "unknown")
        group = by_type.setdefault(
            kind, {"total": 0, "correct": 0, "incorrect": 0, "abstain": 0}
        )
        group["total"] += 1
        group[status] += 1
    total = len(ground_truths)
    answered = counts["correct"] + counts["incorrect"]
    return {
        "PA": round((counts["correct"] - counts["incorrect"]) / total, 4)
        if total else 0.0,
        "Total": total,
        "Correct": counts["correct"],
        "Incorrect": counts["incorrect"],
        "Abstain": counts["abstain"],
        "Coverage": round(answered / total, 4) if total else 0.0,
        "Accuracy": round(counts["correct"] / answered, 4) if answered else 0.0,
        "ByType": by_type,
    }
