"""Solver for total valid or cancelled order/bill count in period.

Rulebook §1, §2:
- "so bill hom nay la bao nhieu"
- "hôm nay có bao nhiêu đơn hàng"
- "tuần này có mấy đơn bị hủy"
"""

from __future__ import annotations

import re
from typing import Any, Optional

from demo_lab.engine.plan_context import resolve_period
from demo_lab.question.normalizer import fold

Result = tuple[str, Any, float, Optional[str]]
CONFIDENCE = 0.95


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_order_count(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve order count / bill count in period."""
    q = _q(question)

    # Must ask for order count
    if not re.search(r"\b(?:so don|so bill|may don|may bill|bao nhieu don|bao nhieu bill|bn don|bn bill|tong so don|tong so bill)\b", q):
        return None

    # Don't hijack threshold customer questions ("mua ít nhất X đơn", "từ X đơn trở lên")
    if re.search(r"it nhat|>=|tro len|mua tu|mua it nhat|khach mua", q):
        return None

    # Don't hijack product order threshold questions
    if re.search(r"co mat (?:o|trong)", q):
        return None

    if "sales" not in ws.tables:
        return None

    is_cancel = bool(re.search(r"\b(?:huy|bi huy|da huy|tra lai|bom)\b", q))
    cond = "_is_cancelled = true" if is_cancel else "_is_valid_order = true"

    try:
        period = resolve_period(engine, question, as_of_date)
        query = f"""
        SELECT COUNT(DISTINCT _order_id)
        FROM sales
        WHERE CAST(_order_date AS DATE) >= '{period.start}'
          AND CAST(_order_date AS DATE) <= '{period.end}'
          AND {cond}
        """
        val = ws.duckdb_conn.execute(query).fetchone()[0] or 0
        return "number", int(val), CONFIDENCE, f"§1/§2 số lượng {'đơn hủy' if is_cancel else 'đơn hàng'}"
    except Exception:
        return None
