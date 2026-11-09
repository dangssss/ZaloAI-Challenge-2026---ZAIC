"""Cash taken in a period, optionally in one shift (rulebook rule on cash reports by shift).

Cash is counted when and where it is taken: by the payment record's own time, not the
order's, and every cash payment counts, including a customer paying off an older debt.
Payments of cancelled orders are left out (the order never happened).

Shifts are the §2 ones: morning 06:00-13:59, afternoon 14:00-21:59, by the hour the
money was taken.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Optional

import pandas as pd

from datamate.engine.plan_context import AFTERNOON_HOURS, MORNING_HOURS, PlanError, Period, SalesContext
from datamate.question.normalizer import fold

CASH_WORDS = {"tien mat", "cash", "tm"}


def is_cash(method: object) -> bool:
    folded = " ".join(fold(str(method)).replace("_", " ").split())
    return folded in CASH_WORDS or "tien mat" in folded


def shift_hours(value: object) -> range:
    """The hours of the shift a phrase names ("sáng", "ca chiều", "morning")."""
    words = set(fold(str(value)).split())
    if words & {"sang", "morning"}:
        return MORNING_HOURS
    if words & {"chieu", "toi", "afternoon", "evening"}:
        return AFTERNOON_HOURS
    raise PlanError("shift_unresolved")


def cash_received(context: SalesContext, period: Period, shift: Optional[object] = None) -> int:
    payments = context.views.views.get("payments")
    if payments is None or not {"amount", "paid_date", "payment_method"} <= set(payments.columns):
        raise PlanError("cash_payments_not_recorded")
    rows = payments[(payments["paid_date"] >= period.start) & (payments["paid_date"] <= period.end)
                    & payments["payment_method"].map(is_cash)]
    if "order_id" in rows and "order_cancelled" in context.lines:
        cancelled = context.lines.loc[context.lines["order_cancelled"], "order_id"].astype(str).str.strip()
        rows = rows[~rows["order_id"].astype(str).str.strip().isin(set(cancelled))]
    if shift is not None:
        hours = pd.to_numeric(payments.get("paid_hour"), errors="coerce") if "paid_hour" in payments else None
        if hours is None or hours.notna().sum() == 0:
            raise PlanError("payment_hour_not_recorded")
        span = shift_hours(shift)
        hour = hours.reindex(rows.index)
        rows = rows[(hour >= span.start) & (hour < span.stop)]
    return int(Decimal(str(float(rows["amount"].sum()))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
