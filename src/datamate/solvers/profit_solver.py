"""Solver for gross profit / lãi gộp / lời gộp questions under Rulebook §1/§2/§7."""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.engine.plan_context import Period, build_sales_context, check_coverage, resolve_period
from datamate.solvers.rounding import half_up
from datamate.question.normalizer import fold

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_gross_profit(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Calculate gross profit in period (SUM(thanh_tien - gia_von * so_luong))."""
    q = _q(question)
    
    # Must ask for gross profit / lời gộp / lãi gộp
    if not re.search(r"\b(?:lai gop|loi gop|loi nhuan gop)\b", q):
        return None
        
    # Exclude percentage / margin rate
    if re.search(r"%|phan tram|ti le|ty le|ti suat|ty suat", q):
        return None

    # The shop's total only: "hàng nào lãi gộp cao nhất" asks for an item, "từng nhóm"
    # for a breakdown, "của sản phẩm X" for one item's share
    if re.search(r"\b(?:nao|gi|top|cao nhat|lon nhat|nhieu nhat|thap nhat|it nhat|xep hang|"
                 r"tung|moi|mat hang|san pham|sp|mon|nhom|loai|danh muc)\b", q):
        return None

    try:
        context = build_sales_context(ws)
        lines = context.lines
        
        # Check if shop tracks cost
        if "cost" not in lines.columns or lines["cost"].sum() == 0:
            return "unanswerable", None, CONFIDENCE, "§7 shop không ghi nhận giá vốn / lãi gộp"

        period = resolve_period(engine, question, as_of_date)
        check_coverage(context, period)
        
        in_period = lines[(lines["day"] >= period.start) & (lines["day"] <= period.end) & lines["order_valid"]]
        profit = in_period["amount"].sum() - (in_period["cost"] * in_period["qty"]).sum()
        
        return "number", int(half_up(profit)), CONFIDENCE, f"§1/§2 lãi gộp {period.start}..{period.end}"
    except Exception:
        return None
