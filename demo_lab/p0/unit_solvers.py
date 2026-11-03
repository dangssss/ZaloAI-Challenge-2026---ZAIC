"""Solvers for unit quantity sold and specific product quantity sold.

Rulebook §1, §2, §3:
- "cộng mọi mặt hàng tính theo lon/ly/nồi, bán ra được mấy lon/ly/nồi"
- "Số chai bán được hôm qua là bao nhiêu, cộng mọi mặt hàng tính theo chai?"
- "Tháng 2/2026 cửa hàng bán đc tổng cộng bao nhiêu cái Bánh flan?"
"""

from __future__ import annotations

import re
from typing import Any, Optional

from demo_lab.engine.plan_context import resolve_period
from demo_lab.question.normalizer import fold
from demo_lab.p0.rounding import quantity

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]

UNITS_MAP = {
    "lon": ("lon", "lon"),
    "ly": ("ly", "ly"),
    "noi": ("nồi", "noi"),
    "chai": ("chai", "chai"),
    "hop": ("hộp", "hop"),
    "goi": ("gói", "goi"),
    "bat": ("bát", "bat"),
    "dia": ("đĩa", "dia"),
    "to": ("tô", "to"),
    "chen": ("chén", "chen"),
    "coc": ("cốc", "coc"),
    "bich": ("bịch", "bich"),
    "can": ("can", "can"),
    "thung": ("thùng", "thung"),
    "cuc": ("cục", "cuc"),
    "cai": ("cái", "cai"),
}

AGGREGATE_UNIT_PATTERN = re.compile(
    r"cong moi (?:mon|mat hang|hang|san pham) tinh theo|"
    r"tinh theo (?:lon|ly|noi|chai|hop|goi|bat|dia|to|chen|coc|bich|can|thung|cuc|cai)|"
    r"(?:tuan nay|tuan trc|tuan truoc|hom qua|bua qua|hqua|hom nay|thang nay|thang trc|thang truoc)\s+(?:cua hang\s+)?(?:tong cong\s+)?ban (?:duoc|dc|ra)\s+(?:tong cong\s+)?(?:may|bao nhieu|bn|bnhiu)\s+(?:lon|ly|noi|chai|hop|goi|bat|dia|to|chen|coc|bich|can|thung|cuc|cai)|"
    r"so (?:lon|ly|noi|chai|hop|goi|bat|dia|to|chen|coc|bich|can|thung|cuc|cai)\s+ban (?:duoc|dc)\s+(?:hom qua|bua qua|hqua|tuan nay|tuan trc|tuan truoc|thang nay)",
)


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_unit_quantity(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve aggregate quantity sold for a unit across all catalog items in period."""
    q = _q(question)
    
    # Do not hijack percent change questions
    if re.search(r"%|phan tram|tang gia|ha gia|doi gia|len gia|thay doi", q):
        return None

    # Don't hijack revenue or customer ranking questions
    if re.search(r"doanh thu|dthu|nhieu tien|khach nao|nhan vien|khuyen mai|gia von", q):
        return None

    # Must match aggregate unit query pattern
    if not AGGREGATE_UNIT_PATTERN.search(q):
        return None

    # Find which unit is asked
    matched_unit_key = None
    m_unit = re.search(r"tinh theo\s+(\w+)", q)
    if m_unit and m_unit.group(1) in UNITS_MAP:
        matched_unit_key = m_unit.group(1)
    else:
        m_unit2 = re.search(r"(?:may|bao nhieu|bn|bnhiu|so)\s+(\w+)\b", q)
        if m_unit2 and m_unit2.group(1) in UNITS_MAP:
            matched_unit_key = m_unit2.group(1)

    if not matched_unit_key:
        return None

    unit_vn, unit_plain = UNITS_MAP[matched_unit_key]

    try:
        period = resolve_period(engine, question, as_of_date)
        
        extra_filter = ""
        if matched_unit_key == "lon":
            extra_filter = "AND NOT (LOWER(s._product) LIKE '%(lớn)%' OR LOWER(s._product) LIKE '%(lon)%' OR LOWER(s._product) LIKE '% lớn%' OR LOWER(s._product) LIKE '% lơn%')"

        cat_tbl = None
        for t in ws.tables:
            if t in ("danhsachsanpham", "san_pham", "hang_hoa", "dm_hanghoa", "danh_sach_hang_hoa"):
                cat_tbl = t
                break

        join_clause = ""
        dvt_clause = ""
        if cat_tbl:
            cols = [c.lower() for c in ws.tables[cat_tbl].columns]
            p_col = next((c for c in cols if c in ("ten_hang", "ten_san_pham", "tengoi", "ten")), None)
            d_col = next((c for c in cols if c in ("dvt", "donvitinh", "don_vi_tinh")), None)
            if p_col and d_col:
                join_clause = f'LEFT JOIN "{cat_tbl}" sp ON LOWER(TRIM(s._product)) = LOWER(TRIM(sp.{p_col}))'
                dvt_clause = f"OR LOWER(TRIM(COALESCE(sp.{d_col}, ''))) = '{unit_vn}' OR LOWER(TRIM(COALESCE(sp.{d_col}, ''))) = '{unit_plain}'"

        unit_condition = f"""
        (
            LOWER(TRIM(s._unit)) = '{unit_vn}' 
            OR LOWER(TRIM(s._unit)) = '{unit_plain}'
            {dvt_clause}
            OR LOWER(s._product) LIKE '% {unit_plain}' 
            OR LOWER(s._product) LIKE '% {unit_plain} %'
            OR LOWER(s._product) LIKE '%({unit_plain})%'
        )
        """
        query = f"""
        SELECT SUM(s._base_qty) 
        FROM sales s
        {join_clause}
        WHERE CAST(s._order_date AS DATE) >= '{period.start}' 
          AND CAST(s._order_date AS DATE) <= '{period.end}' 
          AND s._is_valid_order = true 
          AND {unit_condition}
          {extra_filter}
        """
        val = ws.duckdb_conn.execute(query).fetchone()[0]
        if val is None or val == 0:
            return None
        return "number", quantity((val)), CONFIDENCE, f"§1/§2 tổng số lượng tính theo đơn vị {unit_vn}"
    except Exception:
        return None


def solve_product_quantity(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve quantity sold for a specific named product in period."""
    q = _q(question)
    
    # Do not hijack percent change questions
    if re.search(r"%|phan tram|tang gia|ha gia|doi gia|len gia|thay doi", q):
        return None

    # Don't hijack rankings
    if re.search(r"top|best seller|bestseller|nhieu nhat|it nhat", q):
        return None

    # Only fire if question explicitly asks for a single product's quantity
    # e.g. "Tháng 2/2026 cửa hàng bán đc tổng cộng bao nhiêu cái Bánh flan?"
    if not (re.search(r"ban (?:duoc|dc|ra)\s+(?:tong cong\s+)?(?:bao nhieu|bn|may)\s+(?:cai|chiec|hop|goi|ly|lon|noi|cuc|chai)\b", q) or
            re.search(r"(?:bao nhieu|bn|may)\s+(?:cai|chiec|hop|goi|ly|lon|noi|cuc|chai)\s+ban (?:duoc|dc|ra)", q)):
        return None

    m_qty = re.search(r"ban (?:duoc|dc|ra) (?:tong cong )?(?:bao nhieu|bn|may)\s+(?:cai|chiec|hop|goi|ly|lon|noi|cuc|chai)\s+(.+)", q)
    if not m_qty:
        return None

    candidate = m_qty.group(1).strip()
    candidate = re.sub(r"\b(?:vay|ha|a|nhi|the|co|trong|thang|nam)\b.*$", "", candidate).strip()
    if len(candidate) < 3:
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        prods = ws.duckdb_conn.execute("SELECT DISTINCT _product FROM sales WHERE _product IS NOT NULL AND _product != ''").fetchall()
        matched_prod = None
        for (p_name,) in prods:
            p_fold = fold(str(p_name))
            if candidate in p_fold or p_fold in candidate:
                matched_prod = p_name
                break

        if not matched_prod:
            return None

        safe_p = matched_prod.replace("'", "''")
        query = f"""
        SELECT SUM(_base_qty) 
        FROM sales 
        WHERE CAST(_order_date AS DATE) >= '{period.start}' 
          AND CAST(_order_date AS DATE) <= '{period.end}' 
          AND _is_valid_order = true 
          AND LOWER(TRIM(_product)) = LOWER(TRIM('{safe_p}'))
        """
        val = ws.duckdb_conn.execute(query).fetchone()[0]
        if val is None:
            val = 0.0
        return "number", quantity((val)), CONFIDENCE, f"§1/§2 số lượng sản phẩm {matched_prod} bán ra"
    except Exception:
        return None
