"""Solver for inventory stock value according to cost price (rulebook §2, §5)."""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.question.normalizer import fold

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_stock_value(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    q = _q(question)
    if not re.search(r"gia von.*(?:tien|tri|dang)|(?:tien|tri|dang|con|hang|kho).*gia von|gia tri ton kho|gia tri hang ton|tien hang nam trong kho|hang (?:ton|con).*gia von", q):
        return None

    try:
        scope = engine.resolve(question, as_of_date)
        end = str(scope.end_date or as_of_date)
        from datamate.engine.plan_executor import execute_plan
        raw_plan = {"answer_type": "number", "measure": "stock_value", "operation": "value", "as_of": {"text": end}}
        pred, _ = execute_plan({"id": "p0", "as_of_date": as_of_date}, raw_plan, ws, engine)
        if pred.get("type") == "number":
            return "number", pred.get("answer"), CONFIDENCE, f"§2/§5 giá trị tồn kho theo giá vốn hết ngày {end}"
        if pred.get("type") == "unanswerable":
            return ("unanswerable", None, 0.80, pred.get("reason", "Shop không ghi tồn kho hoặc giá vốn"))
        return None
    except Exception:
        return None
