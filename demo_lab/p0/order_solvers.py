"""Solver for total valid or cancelled order/bill count and order monetary threshold in period.

Rulebook §1, §2:
- "so bill hom qua la bao nhieu"
- "hôm nay có bao nhiêu đơn hàng"
- "tuần này có mấy đơn bị hủy"
- "bao nhiêu đơn có tiền hàng đạt 41.000 đồng trở lên"
- "số đơn có doanh thu ≥ 55.000 đồng là bao nhiêu"
"""

from __future__ import annotations

import re
from typing import Any, Optional

from demo_lab.engine.plan_context import resolve_period
from demo_lab.question.normalizer import fold

Result = tuple[str, Any, float, Optional[str]]
CONFIDENCE = 0.95
# Order counts this solver does not compute, left to the solvers that do: a shift, a
# percent change, an order-value or order-count threshold, a customer, a cancel reason.
# On train these were answered right elsewhere; counting every order got 17 of them wrong.
OTHER_COUNTS = re.compile(
    r"\bca (?:sang|chieu|toi|dem|trua)\b|%|phan tram|chenh|hon hay kem|tang hay giam|"
    r"≥|>=|<=|\b(?:it nhat|tro len|tro xuong|tren|duoi|dong|mua tu|khach|ai|vi|ly do|co mat)\b")


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_order_threshold(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve order count with monetary threshold (e.g. tiền hàng đạt >= 41.000, doanh thu >= 55.000)."""
    q = _q(question)
    if not re.search(r"\b(?:so don|bao nhieu don|may don|bn don)\b", q):
        return None

    # Must ask for monetary threshold on order
    m = re.search(r"(?:doanh thu|tien hang|gia tri)\s*(?:>=|tu|it nhat|≥|dat)?\s*(\d+(?:[\.,]\d+)*)\s*(?:dong|d|k|nghin)?\s*(?:tro len)?", q)
    if not m:
        return None

    raw_num = m.group(1).replace(".", "").replace(",", "")
    try:
        threshold = float(raw_num)
    except ValueError:
        return None

    if threshold < 100:  # e.g. >= 4 don is customer order threshold, not money
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        if "don_hang" in ws.tables and "tongtienhang" in ws.tables["don_hang"].columns:
            tt_cond = "AND tinhtrang = 'completed'" if "tinhtrang" in ws.tables["don_hang"].columns else ""
            val = ws.duckdb_conn.execute(f"""
                SELECT COUNT(*) FROM don_hang
                WHERE ngaylap >= '{period.start}' AND ngaylap <= '{period.end}'
                  AND tongtienhang >= {threshold} {tt_cond}
            """).fetchone()[0] or 0
            return "number", int(val), CONFIDENCE, f"§1/§2 số đơn có tiền hàng đạt >= {int(threshold)}"
        elif "sales" in ws.tables:
            val = ws.duckdb_conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT _order_id, SUM(_amount) as tot
                    FROM sales
                    WHERE _is_valid_order AND CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
                    GROUP BY _order_id
                    HAVING tot >= {threshold}
                )
            """).fetchone()[0] or 0
            return "number", int(val), CONFIDENCE, f"§1/§2 số đơn có doanh thu >= {int(threshold)}"
    except Exception:
        return None
    return None


def solve_order_count(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve order count / bill count in period."""
    q = _q(question)

    # Must ask for order count
    if not re.search(r"\b(?:so don|so bill|may don|may bill|bao nhieu don|bao nhieu bill|bn don|bn bill|tong so don|tong so bill)\b", q):
        return None

    if OTHER_COUNTS.search(q):
        return None

    if "sales" not in ws.tables:
        return None

    is_cancel = bool(re.search(r"\b(?:huy|bi huy|da huy|tra lai|bom)\b", q))

    # Don't hijack cancellation reason questions (Rulebook §7)
    if is_cancel and re.search(r"\b(?:vi |ly do|nguyen nhan|giao tre)\b", q):
        return None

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
