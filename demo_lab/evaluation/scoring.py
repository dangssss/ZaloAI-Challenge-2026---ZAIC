"""Rulebook-oriented local scorer for lab answer comparisons.

This checks JSON types and numeric values more strictly than the repo scorer.
The competition's private scorer remains authoritative for name aliases.
"""

from __future__ import annotations

import math
import re
from typing import Any

from app.evaluation.scorer import compare_string


def _number_equal(predicted: Any, expected: Any) -> bool:
    return (
        type(predicted) in (int, float)
        and type(expected) in (int, float)
        and math.isfinite(predicted)
        and math.isfinite(expected)
        and math.isclose(predicted, expected, rel_tol=0.0, abs_tol=1e-6)
    )


def _value_equal(predicted: Any, expected: Any, aliases: Any = None) -> bool:
    if isinstance(expected, bool):
        return type(predicted) is bool and predicted == expected
    if type(expected) in (int, float):
        return _number_equal(predicted, expected)
    if isinstance(expected, str):
        return isinstance(predicted, str) and compare_string(
            predicted, expected, aliases if isinstance(aliases, list) else None
        )
    if isinstance(expected, list):
        return (
            isinstance(predicted, list)
            and len(predicted) == len(expected)
            and all(
                _value_equal(
                    p,
                    e,
                    aliases[index] if isinstance(aliases, list) and index < len(aliases) else None,
                )
                for index, (p, e) in enumerate(zip(predicted, expected))
            )
        )
    return type(predicted) is type(expected) and predicted == expected


def _table_equal(predicted: Any, expected: Any) -> bool:
    if not isinstance(predicted, dict) or not isinstance(expected, dict):
        return False
    pred_columns, true_columns = predicted.get("columns"), expected.get("columns")
    pred_rows, true_rows = predicted.get("rows"), expected.get("rows")
    if (
        not isinstance(pred_columns, list)
        or not isinstance(true_columns, list)
        or len(pred_columns) != len(true_columns)
        or not all(isinstance(column, str) for column in pred_columns)
        or not isinstance(pred_rows, list)
        or not isinstance(true_rows, list)
        or len(pred_rows) != len(true_rows)
    ):
        return False
    remaining = list(true_rows)
    for row in pred_rows:
        if not isinstance(row, list) or len(row) != len(true_columns):
            return False
        match = next(
            (
                index
                for index, target in enumerate(remaining)
                if isinstance(target, list)
                and len(target) == len(row)
                and all(_value_equal(p, e) for p, e in zip(row, target))
            ),
            None,
        )
        if match is None:
            return False
        remaining.pop(match)
    return True


def score_answer(
    prediction: dict[str, Any], ground_truth: dict[str, Any]
) -> tuple[int, str]:
    """Return (+1/-1/0, correct/incorrect/abstain) for one labeled answer."""
    pred_type = prediction.get("type")
    true_type = ground_truth.get("type")
    if pred_type == "abstain":
        return 0, "abstain"
    if pred_type != true_type:
        return -1, "incorrect"
    if pred_type == "unanswerable":
        return 1, "correct"

    predicted = prediction.get("answer")
    expected = ground_truth.get("answer")
    if pred_type in {"number", "percent"}:
        correct = _number_equal(predicted, expected)
    elif pred_type == "boolean":
        correct = type(predicted) is bool and predicted == expected
    elif pred_type == "date":
        correct = (
            isinstance(predicted, str)
            and bool(re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", predicted))
            and predicted == expected
        )
    elif pred_type == "string":
        correct = _value_equal(predicted, expected, ground_truth.get("alias"))
    elif pred_type == "list":
        correct = _value_equal(predicted, expected, ground_truth.get("alias"))
    elif pred_type == "table":
        correct = _table_equal(predicted, expected)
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
