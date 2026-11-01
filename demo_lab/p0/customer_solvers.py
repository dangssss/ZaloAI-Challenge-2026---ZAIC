"""Solvers for customer order count threshold questions.

Rulebook §3:
- "Cho hỏi bao nhiêu khách mua ít nhất 6 đơn trong tháng 8 năm 2025?" -> 87
"""

from __future__ import annotations

import re
from typing import Any, Optional

from demo_lab.engine.plan_context import resolve_period
from demo_lab.question.normalizer import fold

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]

ANONYMOUS_CUSTOMERS = (
    "lẻ", "le", "khách lẻ", "khach le", "khach_le", "khách vãng lai",
    "khach vang lai", "khach_vang_lai", "kl", "vl", "nan", "none", "null", "khách", "khach"
)


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_customer_threshold(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve customer count with >= K orders in period, properly excluding anonymous walk-ins."""
    q = _q(question)
    
    # Must NOT ask about products/items appearing in K orders
    if re.search(r"\b(?:mat hang|san pham|mon|hang hoa)\b|\bhang\b", q):
        return None
    # A share of customers ("chiếm bao nhiêu %") is share_solvers' loyalty share, not a count.
    if re.search(r"%|phan tram|\b(?:ti le|ty le|chiem)\b", q):
        return None

    # Must ask for customer count with threshold orders
    m = re.search(r"(?:mua\s+(?:tu|it nhat)|it nhat)\s+(\d+)\s+don", q)
    if not m:
        return None

    if not any(k in q for k in ["may nguoi", "bao nhieu nguoi", "may khach", "bao nhieu khach", "bnhiu nguoi", "bnhiu khach", "co bao nhieu", "so khach", "so nguoi"]):
        return None

    k_val = int(m.group(1))

    try:
        period = resolve_period(engine, question, as_of_date)
        
        anon_list = ", ".join(f"'{x}'" for x in ANONYMOUS_CUSTOMERS)
        query = f"""
        SELECT COUNT(*) FROM (
            SELECT _customer
            FROM sales
            WHERE CAST(_order_date AS DATE) >= '{period.start}'
              AND CAST(_order_date AS DATE) <= '{period.end}'
              AND _is_valid_order = true
              AND _customer IS NOT NULL AND TRIM(_customer) != ''
              AND LOWER(TRIM(_customer)) NOT IN ({anon_list})
              AND LOWER(_customer) NOT LIKE '%khách lẻ%'
              AND LOWER(_customer) NOT LIKE '%khach le%'
              AND LOWER(_customer) NOT LIKE '%vang lai%'
            GROUP BY _customer
            HAVING COUNT(DISTINCT _order_id) >= {k_val}
        )
        """
        cnt = ws.duckdb_conn.execute(query).fetchone()[0] or 0
        return "number", int(cnt), CONFIDENCE, f"§3 số khách mua ít nhất {k_val} đơn"
    except Exception:
        return None


def solve_product_threshold(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve number of products appearing in >= K distinct orders/bills in period."""
    q = _q(question)

    # Must ask about products / items ("mặt hàng", "sp", "món")
    if not re.search(r"\b(?:mat hang|san pham|sp|mon)\b", q):
        return None

    # Must ask for product count appearing in >= K orders/bills
    # e.g. "có mặt ở ≥ 92 đơn", "có mặt trong ít nhất 145 bill"
    m = re.search(r"(?:co mat (?:o|trong)\s*(?:>=|tu|it nhat|≥)?\s*|it nhat\s+|>=?\s*|≥\s*)(\d+)\s*(?:don|bill|hoa don)", q)
    if not m:
        return None

    k_val = int(m.group(1))

    if not any(k in q for k in ["dem so", "bao nhieu", "may", "bn", "so mat hang", "so sp"]):
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        query = f"""
        SELECT COUNT(*) FROM (
            SELECT _product
            FROM sales
            WHERE CAST(_order_date AS DATE) >= '{period.start}'
              AND CAST(_order_date AS DATE) <= '{period.end}'
              AND _is_valid_order = true
              AND _product IS NOT NULL AND TRIM(_product) != ''
            GROUP BY _product
            HAVING COUNT(DISTINCT _order_id) >= {k_val}
        )
        """
        cnt = ws.duckdb_conn.execute(query).fetchone()[0] or 0
        return "number", int(cnt), CONFIDENCE, f"§1/§2 số sản phẩm có mặt trong ít nhất {k_val} đơn"
    except Exception:
        return None
