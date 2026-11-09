"""Table solver for customer debt rankings.

Rulebook §4 / §8:
- "Top 3 khách hàng có công nợ lớn nhất đến hết ngày 15/03/2026 và số nợ của từng người?"
- "tính đến hết ngày 10/02/2026, 3 khách nào đang nợ nhiều nhất, mỗi người còn nợ bao nhiêu"
- Columns: ["khach_hang", "so_tien_no"]
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.engine.debt import debt_by_customer
from datamate.engine.plan_context import build_sales_context, customer_display
from datamate.question.normalizer import fold
from datamate.solvers.rounding import half_up

Result = tuple[str, Any, float, Optional[str]]
CONFIDENCE = 0.95


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_table(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve top K customers with highest outstanding debt up to a given date as a table."""
    q = _q(question)
    
    # Must ask about customer debt / công nợ / nợ nhiều nhất
    if not (re.search(r"\b(?:no nhieu|cong no|con no|so tien con no|so no)\b", q) and
            re.search(r"\b(?:khach|nguoi)\b", q)):
        return None
    # Debt by age bucket ("nhóm 0–7 ngày, 8–15 ngày ... lần lượt") is a list, not the top-debtor table.
    if re.search(r"tuoi no|lan luot|\d+\s*[-–]\s*\d+\s*ngay", q):
        return None

    # Don't hijack debt aging queries ("tuổi nợ", "0–7 ngày", "lần lượt")
    if re.search(r"\b(?:tuoi no|0.?7|8.?15|lan luot)\b", q):
        return None

    # Must ask for both customer and debt amount / table format
    if not any(k in q for k in [
        "moi nguoi con no", "moi nguoi bao nhieu", "va so no", "kem so tien", 
        "cho bang", "lap bang", "so tien con no", "so no cua tung", "moi loai bn"
    ]):
        return None

    try:
        # Extract k (default 3 or 5)
        m_k = re.search(r"(?:top\s*)?(\d+)\s*(?:khach|nguoi)", q)
        k = int(m_k.group(1)) if m_k else 3

        # Extract date
        m_date = re.search(r"(\d{1,2}/\d{1,2}/\d{4})", question)
        if m_date:
            parts = m_date.group(1).split("/")
            day = f"{parts[2]}-{int(parts[1]):02d}-{int(parts[0]):02d}"
        else:
            m_iso = re.search(r"(\d{4}-\d{2}-\d{2})", question)
            if m_iso:
                day = m_iso.group(1)
            else:
                day = as_of_date

        ctx = build_sales_context(ws)
        series = debt_by_customer(ctx, day)
        if series.empty:
            return "table", {"columns": ["khach_hang", "so_tien_no"], "rows": []}, CONFIDENCE, "§4 bảng top khách nợ"

        ordered = sorted(series.index, key=lambda key: (-round(series[key]), str(key)))
        top = ordered[:k]
        rows = [[customer_display(ctx, key), half_up((series[key]))] for key in top]
        return "table", {"columns": ["khach_hang", "so_tien_no"], "rows": rows}, CONFIDENCE, "§4 bảng top khách nợ"
    except Exception:
        return None
