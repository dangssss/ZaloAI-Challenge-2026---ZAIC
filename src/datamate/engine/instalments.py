"""Instalment questions (rulebook §6 phones) from the instalment book (ingest/ledgers.py).

The parser has no measure for instalments, so a question about them is read here
from its words, on the shop's instalment plans: price, down payment, number of
periods, amount per period, due day, and every instalment paid with its date.

* Period k (1, 2, ...) falls due on the plan's due day of the k-th month after the
  purchase month (a short month: its last day).
* "Quá hạn": a period due before the day asked and not covered by what was paid up to
  that day; a period due on that very day is not overdue yet.
* "Tới hạn mấy kỳ, tính cả kỳ hạn đúng hôm nay": periods due on or before the day.
* "Số tiền góp còn lại, tính luôn các kỳ sau này": price minus down payment minus every
  instalment paid up to the day.
"""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Any, Optional

import pandas as pd

from datamate.engine.plan_context import customer_name_key
from datamate.question.normalizer import fold


def _due_dates(day: str, due_day: int, periods: int) -> list[str]:
    start = date.fromisoformat(day)
    out = []
    for k in range(1, int(periods) + 1):
        month = start.month - 1 + k
        year, month = start.year + month // 12, month % 12 + 1
        out.append(date(year, month, min(int(due_day), calendar.monthrange(year, month)[1])).isoformat())
    return out


def _status(plans: pd.DataFrame, payments: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Per plan placed by `as_of`: paid instalments, remaining, overdue amount and periods due."""
    rows = []
    paid = payments[payments["paid_date"] <= as_of]
    for _, plan in plans[plans["day"] <= as_of].iterrows():
        paid_total = paid.loc[paid["order_id"] == plan["order_id"], "amount"].sum() - plan["down"]
        dues = _due_dates(plan["day"], plan["due_day"], plan["periods"])
        before = sum(1 for d in dues if d < as_of)
        rows.append({"order_id": plan["order_id"], "customer": plan["customer"],
                     "remaining": plan["total"] - plan["down"] - paid_total,
                     "overdue": max(before * plan["per_period"] - paid_total, 0.0),
                     "due_count": sum(1 for d in dues if d <= as_of)})
    return pd.DataFrame(rows)


def instalment_answer(question: str, as_of: str, views: Any) -> Optional[tuple[str, Any]]:
    """(answer type, value) for an instalment question, or None when the question is not one."""
    plans = views.views.get("instalments")
    payments = views.views.get("payments")
    text = fold(question)
    if plans is None or payments is None or not re.search(r"\bgop\b|tra gop", text):
        return None
    if re.search(r"\bdong gop\b", text) and not re.search(r"\btra gop\b|\bky gop\b|\btien gop\b", text):
        return None  # "nhóm X đóng góp bao nhiêu %" is a share, not an instalment
    status = _status(plans, payments, as_of)
    if status.empty:
        return None
    named = [name for name in status["customer"].unique() if name and customer_name_key(name) and
             customer_name_key(name) in " ".join(text.split())]
    if named:
        status = status[status["customer"].isin(named)]
    if re.search(r"\b(?:toi han|den han)\b.*\b(?:may|bao nhieu|bn)\s+ky\b|\b(?:may|bao nhieu|bn)\s+ky\b.*\b(?:toi han|den han)\b", text):
        return "number", int(status["due_count"].sum())
    if re.search(r"\bqua han\b|\bcham gop\b|\btre han\b", text):
        # "bao nhiêu tiền ..." asks money; otherwise "mấy khách", "mí ngừi", "bnhiu khách" count customers
        if not re.search(r"\btien\b", text) and re.search(r"\b(?:khach|nguoi|ngui)\b", text):
            owing = status[status["overdue"] > 0.5]
            return "number", int(owing["customer"].map(customer_name_key).nunique())
        return "number", int(round(status["overdue"].sum()))
    if re.search(r"\b(?:con thieu|chua tra|chua gop|con lai|con no)\b", text):
        return "number", int(round(status.loc[status["remaining"] > 0.5, "remaining"].sum()))
    return None
