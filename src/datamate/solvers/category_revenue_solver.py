"""Solvers for category revenue questions.

Rulebook §1, §3:
- "doanh thu nhom hang banh thang 2 nam 2026 la bn" -> revenue for category 'bánh' in February 2026.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.engine.plan_context import resolve_period
from datamate.question.normalizer import fold
from datamate.solvers.rounding import half_up

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_category_revenue(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve revenue for a specific product category/group in period."""
    q = _q(question)
    
    # Must ask for revenue of a category / group
    if not (re.search(r"doanh thu|dthu|tien ban|thu duoc|thu dc|tong cong bao nhieu tien|doanh so|tien thu ve|kiem duoc|thu ve|mang ve|mang lai", q) and re.search(r"nhom hang|danh muc|loai hang|nhom san pham|nhom|phan nhom|nganh hang", q)):
        return None

    # Don't hijack percentage share questions
    if re.search(r"chiem|bao nhieu %|phan tram|ti le|ty le", q):
        return None

    # Extract target category phrase
    m = re.search(r"(?:nhom hang|danh muc|loai hang|nhom san pham|nhom|phan nhom|nganh hang|cac mat hang nhom)\s+([a-z0-9\s]+?)(?:\s+thang|\s+nam|\s+tu|\s+den|\s+la|\s+bn|\s+bao nhieu|\s+thu dc|\s+thu duoc|\s+mang ve|\s+mang lai|\s+dat|$)", q)
    target_cat = m.group(1).strip() if m else ""

    try:
        period = resolve_period(engine, question, as_of_date)
        try:
            date_bounds = ws.duckdb_conn.execute("SELECT MIN(CAST(_order_date AS DATE)), MAX(CAST(_order_date AS DATE)) FROM sales").fetchone()
            if date_bounds and date_bounds[0] and date_bounds[1]:
                min_date, max_date = str(date_bounds[0])[:10], str(date_bounds[1])[:10]
                if period.end < min_date or period.start > max_date:
                    return "unanswerable", None, CONFIDENCE, "§7 kỳ hỏi nằm ngoài khoảng ngày có dữ liệu của shop"
        except Exception:
            pass

        cats = ws.duckdb_conn.execute("SELECT DISTINCT _category FROM sales WHERE _category IS NOT NULL AND _category != ''").fetchall()
        sorted_cats = sorted(cats, key=lambda x: -len(str(x[0])))
        matched = None
        for (c,) in sorted_cats:
            if not c:
                continue
            c_fold = fold(str(c)).strip()
            if not c_fold:
                continue
            if (target_cat and c_fold == target_cat) or re.search(r"\b" + re.escape(c_fold) + r"\b", q):
                matched = c
                break

        if not matched and target_cat:
            t_tokens = set(target_cat.split())
            for (c,) in sorted_cats:
                c_tokens = set(fold(str(c)).strip().split())
                if t_tokens and (t_tokens <= c_tokens or c_tokens <= t_tokens):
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
        return "number", half_up((val)), CONFIDENCE, f"§1 doanh thu nhóm hàng {matched}"
    except Exception:
        return None
