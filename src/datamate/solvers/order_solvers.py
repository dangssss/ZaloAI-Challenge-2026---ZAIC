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

from datamate.engine.plan_context import resolve_period
from datamate.question.normalizer import fold
from datamate.solvers.rounding import half_up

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
    if not re.search(r"\b(?:so don|so bill|bao nhieu don|bao nhieu bill|may don|may bill|bn don|bn bill)\b", q):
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


def solve_day_count(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve day count meeting a monetary revenue threshold (e.g. có bao nhiêu ngày đạt dthu >= 12.000.000)."""
    q = _q(question)
    if not re.search(r"\b(?:bao nhieu ngay|may ngay|nhieu ngay|so ngay|bn ngay)\b", q):
        return None
    if not re.search(r"\b(?:dat|dthu|doanh thu|tien hang|thu duoc|thu ve|ban (?:duoc|dc|ra))\b", q):
        return None

    m_money = re.search(r"(?:dat|>=|≥|tu)\s*(?:dthu\s*(?:tu|>=|≥)?\s*)?(\d+(?:[\.,]\d+)*)\s*(?:dong|d|trieu|tr)?", q)
    if not m_money:
        m_money = re.search(r"(\d{1,3}(?:[\.,]\d{3})+)\s*(?:dong|d)?", q)
    if not m_money:
        return None

    raw_num = m_money.group(1).replace(".", "").replace(",", "")
    try:
        threshold = float(raw_num)
        if "trieu" in q or "tr" in q:
            if threshold < 1000:
                threshold *= 1000000
    except ValueError:
        return None

    if threshold < 100000:
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        if "sales" not in ws.tables:
            return None
        query = f"""
        SELECT COUNT(*) FROM (
            SELECT CAST(_order_date AS DATE) as d, SUM(_amount) as day_rev
            FROM sales
            WHERE CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
              AND _is_valid_order = true
            GROUP BY CAST(_order_date AS DATE)
            HAVING day_rev >= {threshold}
        )
        """
        cnt = ws.duckdb_conn.execute(query).fetchone()[0] or 0
        return "number", int(cnt), CONFIDENCE, f"§1/§2 số ngày đạt doanh thu >= {int(threshold)}"
    except Exception:
        return None


def solve_aov(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve average order value (AOV - giá trị trung bình 1 đơn trong kỳ)."""
    q = _q(question)
    if not (any(k in q for k in ["trung binh moi don", "trung binh 1 don", "trung binh mot don", "tb moi don", "tb 1 don", "tb mot don", "gia tri trung binh mot don", "gia tri tb mot don", "binh quan mot don", "binh quan 1 don", "binh quan moi order", "dthu binh quan moi don", "aov", "trung binh moi bill", "tb moi bill", "binh quan moi bill"]) or
            (any(k in q for k in ["trung binh", "binh quan", "tb", "aov"]) and any(k in q for k in ["moi don", "mot don", "1 don", "moi order", "mot order", "moi bill", "mot bill", "1 bill"]))):
        return None

    if "sales" not in ws.tables:
        return None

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
        grp_filter = ""
        cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
        if "_customer_group" in cols:
            if any(k in q for k in ["than thiet", "khach than thiet", "nhom than thiet"]):
                grp_filter = "AND LOWER(_customer_group) LIKE '%thiet%'"
            elif any(k in q for k in ["khach si", "nhom si", "ban si"]):
                grp_filter = "AND LOWER(_customer_group) LIKE '%si%'"
            elif any(k in q for k in ["khach le", "nhom le"]):
                grp_filter = "AND (LOWER(_customer_group) LIKE '%le%' OR _customer_group = 'lẻ')"

        query = f"""
        SELECT SUM(_amount), COUNT(DISTINCT _order_id)
        FROM sales
        WHERE CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
          AND _is_valid_order = true {grp_filter}
        """
        row = ws.duckdb_conn.execute(query).fetchone()
        tot_rev = row[0] or 0.0
        tot_ord = row[1] or 0
        if tot_ord == 0:
            return None
        aov = half_up(tot_rev / tot_ord)
        return "number", int(aov), CONFIDENCE, "§1/§2 giá trị trung bình một đơn hàng"
    except Exception:
        return None
