"""Dedicated solver for shift (ca sáng, ca chiều) order counts, revenue, and ratio comparisons.

Rulebook §1, §2:
- Morning shift (ca sáng): hours before 14:00 (i.e. < 14)
- Afternoon shift (ca chiều): hours 14:00 and after (i.e. >= 14)
- When a business has explicit macalam (e.g. biz_123):
  macalam ending in '1' is ca sáng, ending in '2' is ca chiều.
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


def solve_shift(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve order count, revenue, or percent comparison for morning/afternoon shifts."""
    q = _q(question)
    if not any(k in q for k in ["ca sang", "ca chieu", "ca toi"]):
        return None

    is_chieu = any(k in q for k in ["ca chieu", "ca toi"])
    is_sang = "ca sang" in q

    # Check if this is a comparison between shifts (percentage diff)
    is_pct = any(k in q for k in ["%", "phan tram", "chenh", "tang hay giam", "hon hay kem"]) and is_chieu and is_sang
    is_rev = any(k in q for k in ["doanh thu", "dthu", "tien", "thu duoc", "revenue"])

    try:
        period = resolve_period(engine, question, as_of_date)
    except Exception:
        return None

    has_macalam = "don_hang" in ws.tables and "macalam" in ws.tables["don_hang"].columns

    if is_pct:
        if is_rev:
            # Revenue percentage difference between shifts
            rev_sang = ws.duckdb_conn.execute(f"""
                SELECT SUM(_amount) FROM sales
                WHERE _is_valid_order AND SUBSTR(_order_date, 1, 10) >= '{period.start}' AND SUBSTR(_order_date, 1, 10) <= '{period.end}'
                  AND _order_hour < 14
            """).fetchone()[0] or 0
            rev_chieu = ws.duckdb_conn.execute(f"""
                SELECT SUM(_amount) FROM sales
                WHERE _is_valid_order AND SUBSTR(_order_date, 1, 10) >= '{period.start}' AND SUBSTR(_order_date, 1, 10) <= '{period.end}'
                  AND _order_hour >= 14
            """).fetchone()[0] or 0
            if rev_sang == 0:
                return None
            diff = half_up((rev_chieu - rev_sang) / rev_sang * 100, 2)
            return "percent", diff, CONFIDENCE, "§1/§2 chênh lệch doanh thu ca chiều so với ca sáng"
        else:
            # Order count percentage difference between shifts
            if has_macalam:
                tt_cond = "AND tinhtrang = 'completed'" if "tinhtrang" in ws.tables["don_hang"].columns else ""
                cnt_sang = ws.duckdb_conn.execute(f"""
                    SELECT COUNT(*) FROM don_hang
                    WHERE SUBSTR(ngaylap, 1, 10) >= '{period.start}' AND SUBSTR(ngaylap, 1, 10) <= '{period.end}'
                      AND macalam LIKE '%1' {tt_cond}
                """).fetchone()[0] or 0
                cnt_chieu = ws.duckdb_conn.execute(f"""
                    SELECT COUNT(*) FROM don_hang
                    WHERE SUBSTR(ngaylap, 1, 10) >= '{period.start}' AND SUBSTR(ngaylap, 1, 10) <= '{period.end}'
                      AND macalam LIKE '%2' {tt_cond}
                """).fetchone()[0] or 0
            else:
                cnt_sang = ws.duckdb_conn.execute(f"""
                    SELECT COUNT(DISTINCT _order_id) FROM sales
                    WHERE _is_valid_order AND SUBSTR(_order_date, 1, 10) >= '{period.start}' AND SUBSTR(_order_date, 1, 10) <= '{period.end}'
                      AND _order_hour < 14
                """).fetchone()[0] or 0
                cnt_chieu = ws.duckdb_conn.execute(f"""
                    SELECT COUNT(DISTINCT _order_id) FROM sales
                    WHERE _is_valid_order AND SUBSTR(_order_date, 1, 10) >= '{period.start}' AND SUBSTR(_order_date, 1, 10) <= '{period.end}'
                      AND _order_hour >= 14
                """).fetchone()[0] or 0

            if cnt_sang == 0:
                return None
            diff = half_up((cnt_chieu - cnt_sang) / cnt_sang * 100, 2)
            return "percent", diff, CONFIDENCE, "§1/§2 chênh lệch số đơn ca chiều so với ca sáng"

    if is_rev:
        cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
        if "_order_hour" not in cols:
            return "unanswerable", None, CONFIDENCE, "§7 shop không ghi nhận giờ tạo đơn để chia ca"
        has_hours = ws.duckdb_conn.execute("SELECT COUNT(_order_hour) FROM sales WHERE _order_hour IS NOT NULL").fetchone()[0] > 0
        if not has_hours and not has_macalam:
            return "unanswerable", None, CONFIDENCE, "§7 shop không ghi nhận giờ tạo đơn để chia ca"
        h_cond = "_order_hour >= 14" if is_chieu else "_order_hour < 14"
        val = ws.duckdb_conn.execute(f"""
            SELECT SUM(_amount) FROM sales
            WHERE _is_valid_order AND SUBSTR(_order_date, 1, 10) >= '{period.start}' AND SUBSTR(_order_date, 1, 10) <= '{period.end}'
              AND {h_cond}
        """).fetchone()[0] or 0
        return "number", half_up((val)), CONFIDENCE, f"§1/§2 doanh thu {'ca chiều' if is_chieu else 'ca sáng'}"

    # Order count for a single shift
    if has_macalam:
        m_cond = "LIKE '%2'" if is_chieu else "LIKE '%1'"
        tt_cond = "AND tinhtrang = 'completed'" if "tinhtrang" in ws.tables["don_hang"].columns else ""
        val = ws.duckdb_conn.execute(f"""
            SELECT COUNT(*) FROM don_hang
            WHERE SUBSTR(ngaylap, 1, 10) >= '{period.start}' AND SUBSTR(ngaylap, 1, 10) <= '{period.end}'
              AND macalam {m_cond} {tt_cond}
        """).fetchone()[0] or 0
        return "number", int(val), CONFIDENCE, f"§1/§2 số lượng đơn hàng theo ca làm"
    else:
        cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
        if "_order_hour" not in cols:
            return "unanswerable", None, CONFIDENCE, "§7 shop không ghi nhận giờ tạo đơn để chia ca"
        has_hours = ws.duckdb_conn.execute("SELECT COUNT(_order_hour) FROM sales WHERE _order_hour IS NOT NULL").fetchone()[0] > 0
        if not has_hours:
            return "unanswerable", None, CONFIDENCE, "§7 shop không ghi nhận giờ tạo đơn để chia ca"
        h_cond = "_order_hour >= 14" if is_chieu else "_order_hour < 14"
        val = ws.duckdb_conn.execute(f"""
            SELECT COUNT(DISTINCT _order_id) FROM sales
            WHERE _is_valid_order AND SUBSTR(_order_date, 1, 10) >= '{period.start}' AND SUBSTR(_order_date, 1, 10) <= '{period.end}'
              AND {h_cond}
        """).fetchone()[0] or 0
        return "number", int(val), CONFIDENCE, f"§1/§2 số lượng đơn hàng {'ca chiều' if is_chieu else 'ca sáng'}"
