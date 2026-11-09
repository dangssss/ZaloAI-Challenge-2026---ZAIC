"""Solver for delivery count ("đợt giao hàng", "xe chở mấy đợt hàng").

In biz_117 (and any shop with a delivery log `sogiaohang`):
A delivery round ("đợt giao hàng") is uniquely identified by `ma_bill` and `luot_giao`.
Query:
    SELECT COUNT(DISTINCT ma_bill || '_' || luot_giao)
    FROM sogiaohang
    WHERE CAST(ngay_cho AS DATE) >= '{start}' AND CAST(ngay_cho AS DATE) <= '{end}'
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.engine.plan_context import resolve_period
from datamate.question.normalizer import fold

Result = tuple[str, Any, float, Optional[str]]
CONFIDENCE = 0.95


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_delivery_count(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve delivery round count in period."""
    q = _q(question)
    
    # Must ask about delivery rounds ("đợt giao hàng", "mấy đợt hàng", "xe chở bn đợt")
    if not (re.search(r"dot (?:giao|hang)", q) or re.search(r"xe (?:cho|da giao).*(?:dot|may|bn|bao nhieu)", q)):
        return None

    # Check if delivery table exists
    tbl = None
    for t in ws.tables:
        if "giaohang" in fold(t) or "giao_hang" in fold(t):
            tbl = t
            break

    if not tbl:
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        
        # Check column names
        cols = [c[1] for c in ws.duckdb_conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
        date_col = next((c for c in ["ngay_giao_hang", "ngay_cho", "ngay_giao", "ngay"] if c in cols), None)
        bill_col = next((c for c in ["ma_don_hang", "ma_bill", "ma_don", "so_hoa_don", "ma_phieu"] if c in cols), None)
        round_col = next((c for c in ["lan_giao", "luot_giao", "dot_giao", "luot", "dot"] if c in cols), None)

        if not (date_col and bill_col and round_col):
            return None

        query = f"""
        SELECT COUNT(DISTINCT {bill_col} || '_' || {round_col})
        FROM {tbl}
        WHERE CAST({date_col} AS DATE) >= '{period.start}'
          AND CAST({date_col} AS DATE) <= '{period.end}'
        """
        val = ws.duckdb_conn.execute(query).fetchone()[0]
        if val is None:
            val = 0
        return "number", int(val), CONFIDENCE, "§1/§2 số đợt giao hàng"
    except Exception:
        return None
