"""Solvers for customer order count threshold, group revenue, and debt questions.

Rulebook §3, §4:
- "Cho hỏi bao nhiêu khách mua ít nhất 6 đơn trong tháng 8 năm 2025?" -> 87
- "Đếm số khách đã mua ≥ 5 đơn trong tháng 5/2026." -> 68
- "e thang 12/2025, cac khach thuoc nhom si mua tong cong bao nhiu tien hang" -> 15773200
- "tháng này khách quách bình anh ghi nợ thêm bao nhiu và trả nợ đươc bao nhiêu?" -> [900, 300]
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.engine.plan_context import resolve_period
from datamate.question.normalizer import fold
from datamate.solvers.rounding import half_up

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

    # Must NOT ask about percentage or share
    if re.search(r"%|phan tram|chiem|ti le|ty le|ti trong|ty trong", q):
        return None

    # Must NOT ask about monetary thresholds on order
    if re.search(r"tien hang|doanh thu|gia tri", q):
        return None

    # Must ask for customer count with threshold orders
    m = re.search(r"(?:mua\s+(?:tu|it nhat|>=|≥)\s*|it nhat\s+|>=?\s*|≥\s*)(\d+)\s+don", q)
    if not m:
        return None

    if not any(k in q for k in ["may nguoi", "bao nhieu nguoi", "may khach", "bao nhieu khach", "bnhiu nguoi", "bnhiu khach", "co bao nhieu", "so khach", "so nguoi", "dem so"]):
        return None

    k_val = int(m.group(1))

    try:
        period = resolve_period(engine, question, as_of_date)
        
        # One customer is one customer key (the shop's customer code where it has one): a name
        # written with the phone after it, or with a dash, is the same customer (§9).
        from datamate.engine.plan_context import build_sales_context
        lines = build_sales_context(ws).lines
        rows = lines[lines["order_valid"] & lines["customer_key"].notna()
                     & (lines["day"] >= period.start) & (lines["day"] <= period.end)]
        orders = rows.groupby("customer_key")["order_id"].nunique()
        cnt = int((orders >= k_val).sum())
        return "number", cnt, CONFIDENCE, f"§3 số khách mua ít nhất {k_val} đơn"
    except Exception:
        return None


def solve_customer_group_revenue(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve wholesale customer group revenue / tien hang in period."""
    q = _q(question)
    if not any(k in q for k in ["nhom si", "nhom khach si", "nhom ban si", "khach thuoc nhom si"]):
        return None
    if any(k in q for k in ["%", "phan tram", "ti le", "ty le", "binh quan", "trung binh"]):
        return None
    if not any(k in q for k in ["tien hang", "doanh thu", "dthu", "bao nhieu", "bn", "bnhiu"]):
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        kh_tbl = next((t for t in ws.tables if "khach_hang" in t or "khachhang" in t), None)
        if kh_tbl:
            cols = [c.lower() for c in ws.tables[kh_tbl].columns]
            g_col = next((c for c in cols if "nhom" in c or "loai" in c), None)
            id_col = next((c for c in cols if "makhachhang" in c or "ma_kh" in c or "id" in c), None)
            name_col = next((c for c in cols if "tengoi" in c or "ten" in c), None)
            
            join_cond = []
            if id_col:
                join_cond.append(f"s._customer_id = kh.{id_col}")
            if name_col:
                join_cond.append(f"s._customer = kh.{name_col}")
            
            if g_col and join_cond:
                j_str = " OR ".join(join_cond)
                query = f"""
                SELECT SUM(s._amount)
                FROM sales s
                JOIN "{kh_tbl}" kh ON ({j_str})
                WHERE CAST(s._order_date AS DATE) >= '{period.start}'
                  AND CAST(s._order_date AS DATE) <= '{period.end}'
                  AND s._is_valid_order = true
                  AND LOWER(kh.{g_col}) LIKE '%sỉ%'
                """
                val = ws.duckdb_conn.execute(query).fetchone()[0]
                if val is not None and val > 0:
                    return "number", half_up((val)), CONFIDENCE, f"§1/§2/§3 tiền hàng nhóm sỉ {period.start}..{period.end}"
        return None
    except Exception:
        return None


def solve_customer_debt_changes(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve customer debt changes [nợ thêm, trả được] in period."""
    q = _q(question)
    has_dual_debt = (
        (any(k in q for k in ["no them", "ghi no them", "no tang"]) and any(k in q for k in ["tra no", "tra bot no", "tra duoc", "da tra"])) or
        (any(k in q for k in ["no them", "tra no", "tra bot no"]) and any(k in q for k in ["hai so", "2 so", "lan luot", "thu tu"]))
    )
    if not has_dual_debt:
        return None

    try:
        from datamate.engine.plan_context import build_sales_context, Period
        from datamate.engine.debt import debt_value

        context = build_sales_context(ws)
        lines = context.lines

        # Match customer name from question
        cust_df = lines[["customer_key", "customer_name"]].dropna().drop_duplicates()
        target_key = None
        target_name = None
        for _, row in cust_df.iterrows():
            ckey, cname = str(row["customer_key"]), str(row["customer_name"])
            clean_name = re.sub(r"[\s\-\(\)\d]+$", "", cname).strip()
            if fold(clean_name) in q or fold(cname) in q:
                target_key = ckey
                target_name = clean_name
                break

        if not target_key:
            return None

        period = resolve_period(engine, question, as_of_date)
        added = debt_value(context, "debt_added", period, period.end, customer_keys={target_key})
        repaid = debt_value(context, "debt_repaid", period, period.end, customer_keys={target_key})

        return "list", [int(half_up(added)), int(half_up(repaid))], CONFIDENCE, f"§4 nợ thêm và trả được của {target_name}"
    except Exception:
        return None


def solve_product_threshold(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve number of products appearing in >= K distinct orders/bills in period."""
    q = _q(question)

    if not re.search(r"\b(?:mat hang|san pham|sp|mon)\b", q):
        return None

    m = re.search(
        r"(?:co mat|xuat hien|duoc mua|dc mua|ban ra)?\s*(?:o|trong)?\s*(?:tu|it nhat|>=?|≥)?\s*(\d+)\s*(?:don|bill|hoa don)\s*(?:khac nhau)?\s*(?:tro len)?",
        q
    )
    if not m:
        return None

    k_val = int(m.group(1))

    if not any(k in q for k in ["dem so", "bao nhieu", "may", "bn", "so mat hang", "so sp", "so san pham"]):
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        # Items of valid orders (§1), every spelling of an item one item (§8), no service fee (§3).
        # The sales context holds these on every shop; a raw "_category" column is not on all of them.
        from datamate.engine.plan_context import build_sales_context
        lines = build_sales_context(ws).lines
        goods = lines[lines["order_valid"] & ~lines["is_service_fee"] & (lines["product"].astype(str).str.strip() != "")
                      & (lines["day"] >= period.start) & (lines["day"] <= period.end)]
        fee = goods["category"].astype(str).map(fold).str.contains("phi dich vu|phi phuc vu|phu phi", regex=True)
        cnt = int((goods[~fee].groupby("product_key")["order_id"].nunique() >= k_val).sum())
        return "number", int(cnt), CONFIDENCE, f"§1/§2 số sản phẩm có mặt trong ít nhất {k_val} đơn"
    except Exception:
        return None
