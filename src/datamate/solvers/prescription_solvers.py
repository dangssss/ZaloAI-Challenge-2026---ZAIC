"""Solvers for prescription and non-prescription (OTC) medicine revenue.

Rulebook §1, §6, §7:
- Prescription medicines: lines where prescription == True.
- Non-prescription / OTC medicines: lines where prescription == False.
- If shop does not record prescription status: unanswerable (§7).
"""

from __future__ import annotations

import re
from typing import Any, Optional
import pandas as pd

from datamate.engine.plan_context import (
    Period, PlanError, build_sales_context, check_coverage, resolve_period,
)
from datamate.question.normalizer import fold
from datamate.solvers.rounding import half_up

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]

OTC_PATTERN = re.compile(
    r"\b(khong ke don|khong can don|hok ke don|hong ke don|ko ke don|ko can don|"
    r"tru thuoc ke don|hang khong ke don|thuoc khong ke don|thuoc otc|otc|"
    r"khong can don bac si|hok can don|ko can don bac si)\b"
)
RX_PATTERN = re.compile(
    r"\b(thuoc ke don|phai ke don|co ke don|can don bac si|don thuoc|thuoc theo don|"
    r"thuoc can don|ban thuoc ke don|cac thuoc phai ke don)\b"
)


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_prescription(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve prescription / OTC medicine revenue queries."""
    q = _q(question)
    is_otc = bool(OTC_PATTERN.search(q))
    is_rx = bool(RX_PATTERN.search(q)) and not is_otc

    if not (is_otc or is_rx):
        return None

    # Do not hijack share / percentage questions (e.g. "chiếm bao nhiêu phần trăm")
    if re.search(r"tang truong|thay doi %|phan tram|%|ty le|ti le|chiem bao nhieu", q):
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        if period.start <= "1970-01-01":
            return None
        context = build_sales_context(ws)
        check_coverage(context, period)
        lines = context.lines

        if "prescription" not in lines or lines["prescription"].isna().all():
            # Rulebook §7: the shop does not record prescription status
            return ("unanswerable", None, 0.80, "Shop không ghi thông tin đơn thuốc")

        in_period = lines[(lines["day"] >= period.start) & (lines["day"] <= period.end) & lines["order_valid"]]
        target_val = False if is_otc else True
        matched = in_period[in_period["prescription"].fillna(False) == target_val]
        rev = matched["amount"].sum()
        label = "hàng không kê đơn (OTC)" if is_otc else "thuốc kê đơn (Rx)"
        return "number", half_up((rev)), CONFIDENCE, f"§1/§6 doanh thu {label} trong kỳ"
    except PlanError as err:
        if err.reason in ("not_recorded", "outside_data"):
            return ("unanswerable", None, 0.80, "§7 kỳ hỏi nằm ngoài dữ liệu của shop")
        return None
    except Exception:
        return None
