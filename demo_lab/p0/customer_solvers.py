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

from demo_lab.engine.plan_context import resolve_period
from demo_lab.question.normalizer import fold
from demo_lab.p0.rounding import half_up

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
    m = re.search(r"(?:mua\s+(?:tu|it nhat|>=|≥)|it nhat\s+|>=?\s*|≥\s*)(\d+)\s+don", q)
    if not m:
        return None

    if not any(k in q for k in ["may nguoi", "bao nhieu nguoi", "may khach", "bao nhieu khach", "bnhiu nguoi", "bnhiu khach", "co bao nhieu", "so khach", "so nguoi", "dem so"]):
        return None

    k_val = int(m.group(1))

    try:
        period = resolve_period(engine, question, as_of_date)
        
        # Check if _customer_id exists in sales and whether customer IDs map 1-to-1 or are fragmented
        sales_cols = [c[0].lower() for c in ws.duckdb_conn.execute("DESCRIBE sales").fetchall()]
        has_cid = "_customer_id" in sales_cols
        
        use_cid = False
        if has_cid:
            stats = ws.duckdb_conn.execute("""
                SELECT COUNT(DISTINCT _customer), COUNT(DISTINCT _customer_id)
                FROM sales
                WHERE _customer IS NOT NULL AND TRIM(_customer) != ''
                  AND LOWER(_customer) NOT IN ('lẻ', 'kl', 'khách lẻ')
            """).fetchone()
            if stats and stats[0] > 0 and stats[1] > 0:
                ratio = stats[1] / stats[0]
                if ratio <= 1.05:
                    use_cid = True
        
        anon_list = ", ".join(f"'{x}'" for x in ANONYMOUS_CUSTOMERS)
        if use_cid:
            query = f"""
            SELECT COUNT(*) FROM (
                SELECT _customer_id
                FROM sales
                WHERE CAST(_order_date AS DATE) >= '{period.start}'
                  AND CAST(_order_date AS DATE) <= '{period.end}'
                  AND _is_valid_order = true
                  AND _customer IS NOT NULL AND TRIM(_customer) != ''
                  AND _customer_id IS NOT NULL AND TRIM(CAST(_customer_id AS VARCHAR)) != ''
                  AND LOWER(TRIM(_customer)) NOT IN ({anon_list})
                  AND LOWER(_customer) NOT LIKE '%khách lẻ%'
                  AND LOWER(_customer) NOT LIKE '%khach le%'
                  AND LOWER(_customer) NOT LIKE '%vang lai%'
                GROUP BY _customer, _customer_id
                HAVING COUNT(DISTINCT _order_id) >= {k_val}
            )
            """
        else:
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
    if not any(k in q for k in ["no them", "tra no", "tra bot no"]) or not any(k in q for k in ["hai so", "2 so", "lan luot", "thu tu"]):
        return None

    try:
        if "don_hang" not in ws.tables or "khach_hang" not in ws.tables:
            return None
        
        kh_rows = ws.duckdb_conn.execute("SELECT makhachhang, tengoi FROM khach_hang").fetchall()
        target_mkh = None
        target_name = None
        for mkh, name in kh_rows:
            if fold(name) in q:
                target_mkh = mkh
                target_name = name
                break
        if not target_mkh:
            return None
            
        period = resolve_period(engine, question, as_of_date)
        
        # Incurred debt in period
        q_no = f"""
            SELECT COALESCE(SUM(tongthanhtoan), 0)
            FROM don_hang
            WHERE makhachhang = '{target_mkh}'
              AND SUBSTR(thoigianlap, 1, 10) >= '{period.start}'
              AND SUBSTR(thoigianlap, 1, 10) <= '{period.end}'
              AND tinhtrang NOT IN ('Đã hủy', 'da huy', 'cancelled')
              AND (phuongthuctt = 'debt' OR conphaithu > 0)
        """
        no_them = ws.duckdb_conn.execute(q_no).fetchone()[0] or 0

        # Paid debt in period
        if "thanh_toan" in ws.tables:
            q_tra = f"""
                SELECT COALESCE(SUM(p.sotienthu), 0)
                FROM thanh_toan p
                JOIN don_hang d ON p.mahoadon = d.mahoadon
                WHERE d.makhachhang = '{target_mkh}'
                  AND SUBSTR(p.ngaygiothu, 1, 10) >= '{period.start}'
                  AND SUBSTR(p.ngaygiothu, 1, 10) <= '{period.end}'
                  AND (d.phuongthuctt = 'debt' OR p.phuongthuc = 'debt' OR d.conphaithu > 0)
            """
            tra_no = ws.duckdb_conn.execute(q_tra).fetchone()[0] or 0
        else:
            q_tra_fallback = f"""
                SELECT COALESCE(SUM(khachdatra), 0)
                FROM don_hang
                WHERE makhachhang = '{target_mkh}'
                  AND SUBSTR(thoigianlap, 1, 10) >= '{period.start}'
                  AND SUBSTR(thoigianlap, 1, 10) <= '{period.end}'
                  AND tinhtrang NOT IN ('Đã hủy', 'da huy', 'cancelled')
                  AND (phuongthuctt = 'debt' OR conphaithu > 0)
            """
            tra_no = ws.duckdb_conn.execute(q_tra_fallback).fetchone()[0] or 0

        return "list", [int(no_them), int(tra_no)], CONFIDENCE, f"§4 nợ thêm và trả được của {target_name}"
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
        query = f"""
        SELECT _order_id, _product, _category
        FROM sales
        WHERE CAST(_order_date AS DATE) >= '{period.start}'
          AND CAST(_order_date AS DATE) <= '{period.end}'
          AND _is_valid_order = true
          AND _product IS NOT NULL AND TRIM(_product) != ''
        """
        rows = ws.duckdb_conn.execute(query).fetchall()
        from collections import defaultdict
        prod_orders = defaultdict(set)
        for oid, prod_name, cat in rows:
            p_f = fold(prod_name or "")
            c_f = fold(cat or "")
            if any(k in p_f or k in c_f for k in ["phi dich vu", "phi phuc vu", "phu phi", "dich vu"]):
                continue
            prod_orders[p_f].add(oid)
        cnt = sum(1 for prod_name, oids in prod_orders.items() if len(oids) >= k_val)
        return "number", int(cnt), CONFIDENCE, f"§1/§2 số sản phẩm có mặt trong ít nhất {k_val} đơn"
    except Exception:
        return None
