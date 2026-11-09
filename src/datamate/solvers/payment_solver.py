"""Solver for single and dual payment method revenue questions.

Rulebook §1, §2, §6:
- "dthu các đơn trả bằng chuyển khoản tháng 2/2026 là bao nhiêu?"
- "check gium thang 1/2026, dthu cac don tra bang tm va cac don tra bang chuyen khoan moi loai bnhiu"
- "thang 4/2026, dthu cac don tra bang chuyen khoan va cac don tra bang vi dien tu moi loai bnhiu"
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.engine.plan_context import resolve_period
from datamate.question.normalizer import fold
from datamate.solvers.rounding import half_up

Result = tuple[str, Any, float, Optional[str]]
CONFIDENCE = 0.95

PAYMENT_METHODS: dict[str, str] = {
    "chuyen khoan": "(LOWER(_payment_method) LIKE '%chuyển khoản%' OR LOWER(_payment_method) LIKE '%chuyen khoan%' OR LOWER(_payment_method) = 'transfer')",
    "tien mat": "(LOWER(_payment_method) LIKE '%tiền mặt%' OR LOWER(_payment_method) LIKE '%tien mat%' OR LOWER(_payment_method) IN ('cash', 'tm'))",
    "tm": "(LOWER(_payment_method) LIKE '%tiền mặt%' OR LOWER(_payment_method) LIKE '%tien mat%' OR LOWER(_payment_method) IN ('cash', 'tm'))",
    "vi dien tu": "(LOWER(_payment_method) LIKE '%ví điện tử%' OR LOWER(_payment_method) LIKE '%vi dien tu%' OR LOWER(_payment_method) IN ('ewallet', 'vdt'))",
    "cod": "(LOWER(_payment_method) LIKE '%thu hộ%' OR LOWER(_payment_method) LIKE '%thu ho%' OR LOWER(_payment_method) = 'cod')",
    "ghi no": "(LOWER(_payment_method) LIKE '%ghi nợ%' OR LOWER(_payment_method) LIKE '%ghi no%' OR LOWER(_payment_method) = 'debt')",
}


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def _find_payment_conditions(q: str) -> list[tuple[str, str]]:
    """Find payment methods mentioned in question in order of appearance."""
    found = []
    # Check compound patterns first
    patterns = [
        (r"\b(?:chuyen khoan|ck)\b", "chuyen khoan"),
        (r"\b(?:vi dien tu|vdt|vi)\b", "vi dien tu"),
        (r"\b(?:tien mat|tm)\b", "tien mat"),
        (r"\b(?:thu ho|cod)\b", "cod"),
        (r"\b(?:ghi no)\b", "ghi no"),
    ]
    for pattern, name in patterns:
        m = re.search(pattern, q)
        if m:
            found.append((m.start(), name, PAYMENT_METHODS[name]))
    found.sort(key=lambda x: x[0])
    return [(name, sql_cond) for _, name, sql_cond in found]


def solve_payment_revenue(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve revenue for single or dual payment methods in period."""
    q = _q(question)

    # Must ask for revenue / doanh thu
    if not any(k in q for k in ["doanh thu", "dthu", "thu duoc", "ban duoc"]):
        return None

    # Must ask about payment method ("tra bang", "thanh toan bang", "chuyen khoan", "tien mat")
    if not (re.search(r"tra bang|thanh toan|chuyen khoan|vi dien tu|tien mat| bang tm\b", q)):
        return None

    # Must NOT ask about share / percent (%)
    if re.search(r"%|phan tram|ti le|ty le|ti trong|ty trong", q):
        return None

    if "sales" not in ws.tables:
        return None

    cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
    if "_payment_method" not in cols:
        return None

    methods = _find_payment_conditions(q)
    if not methods:
        return None

    try:
        period = resolve_period(engine, question, as_of_date)

        # Check if asking for multiple methods (dual list)
        # Two methods named means two values asked ("mỗi bên", "là bao nhiêu, ... là bao nhiêu"),
        # unless the question adds them up.
        is_dual = len(methods) >= 2 and not re.search(r"cong lai|gop lai|cong chung", q)

        if is_dual:
            vals = []
            for name, cond in methods[:2]:
                query = f"""
                SELECT SUM(_amount)
                FROM sales
                WHERE CAST(_order_date AS DATE) >= '{period.start}'
                  AND CAST(_order_date AS DATE) <= '{period.end}'
                  AND _is_valid_order = true
                  AND {cond}
                """
                val = ws.duckdb_conn.execute(query).fetchone()[0]
                vals.append(half_up((val or 0.0)))
            return "list", vals, CONFIDENCE, f"§1/§2 doanh thu theo phương thức thanh toán {[m[0] for m in methods[:2]]}"
        else:
            name, cond = methods[0]
            query = f"""
            SELECT SUM(_amount)
            FROM sales
            WHERE CAST(_order_date AS DATE) >= '{period.start}'
              AND CAST(_order_date AS DATE) <= '{period.end}'
              AND _is_valid_order = true
              AND {cond}
            """
            val = ws.duckdb_conn.execute(query).fetchone()[0]
            if val is None:
                val = 0.0
            return "number", half_up((val)), CONFIDENCE, f"§1/§2 doanh thu phương thức thanh toán {name}"
    except Exception:
        return None
