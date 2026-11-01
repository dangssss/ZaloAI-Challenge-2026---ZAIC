"""Solvers for category revenue questions.

Rulebook §1, §3:
- "doanh thu nhom hang banh thang 2 nam 2026 la bn" -> revenue for category 'bánh' in February 2026.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from demo_lab.engine.plan_context import resolve_period
from demo_lab.question.normalizer import fold

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_category_revenue(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve revenue for a specific product category/group in period."""
    q = _q(question)
    
    # Must ask for revenue of a category / group
    if not (re.search(r"doanh thu|dthu|tien ban|thu duoc", q) and re.search(r"nhom hang|danh muc|loai hang|nhom san pham", q)):
        return None

    # Don't hijack percentage share questions
    if re.search(r"chiem|bao nhieu %|phan tram|ti le|ty le", q):
        return None

    # Extract target category phrase
    m = re.search(r"(?:nhom hang|danh muc|loai hang|nhom san pham)\s+([a-z0-9\s]+?)(?:\s+thang|\s+nam|\s+tu|\s+den|\s+la|\s+bn|\s+bao nhieu|$)", q)
    if not m:
        return None

    target_cat = m.group(1).strip()
    if len(target_cat) < 2:
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        cats = ws.duckdb_conn.execute("SELECT DISTINCT _category FROM sales WHERE _category IS NOT NULL AND _category != ''").fetchall()
        matched = None
        for (c,) in cats:
            if fold(str(c)).strip() == target_cat:
                matched = c
                break

        if not matched:
            return None

        safe_cat = str(matched).replace("'", "''")
        query = f"""
        SELECT SUM(_amount) 
        FROM sales 
        WHERE CAST(_order_date AS DATE) >= '{period.start}' 
          AND CAST(_order_date AS DATE) <= '{period.end}' 
          AND _is_valid_order = true 
          AND LOWER(_category) = LOWER('{safe_cat}')
        """
        val = ws.duckdb_conn.execute(query).fetchone()[0]
        if val is None:
            val = 0.0
        return "number", int(round(val)), CONFIDENCE, f"§1 doanh thu nhóm hàng {matched}"
    except Exception:
        return None
