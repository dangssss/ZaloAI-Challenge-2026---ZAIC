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
    # more base units of the shops (pharmacy, building materials, grocery, restaurants)
    "loc": ("lốc", "loc"), "vi": ("vỉ", "vi"), "vien": ("viên", "vien"), "kg": ("kg", "kg"), "phan": ("phần", "phan"),
    "cay": ("cây", "cay"), "bo": ("bộ", "bo"), "m": ("m", "m"), "m2": ("m2", "m2"), "m3": ("m3", "m3"),
    "lo": ("lọ", "lo"), "ong": ("ống", "ong"), "con": ("con", "con"), "tuyp": ("tuýp", "tuyp"), "bao": ("bao", "bao"),
    "cuon": ("cuộn", "cuon"), "tam": ("tấm", "tam"), "chiec": ("chiếc", "chiec"), "mieng": ("miếng", "mieng"), "doi": ("đôi", "doi"),
}

AGGREGATE_UNIT_PATTERN = re.compile(
    r"cong moi (?:mon|mat hang|hang|san pham) tinh theo|"
    r"tinh theo (?:lon|ly|noi|chai|hop|goi|bat|dia|to|chen|coc|bich|can|thung|cuc|cai)|"
    r"(?:tuan nay|tuan trc|tuan truoc|hom qua|bua qua|hqua|hom nay|thang nay|thang trc|thang truoc)\s+(?:cua hang\s+)?(?:tong cong\s+)?ban (?:ra\s+)?(?:duoc|dc|ra)\s+(?:tong cong\s+)?(?:may|bao nhieu|bn|bnhiu|nhieu)\s+(?:lon|ly|noi|chai|hop|goi|bat|dia|to|chen|coc|bich|can|thung|cuc|cai)|"
    r"so (?:lon|ly|noi|chai|hop|goi|bat|dia|to|chen|coc|bich|can|thung|cuc|cai)\s+ban (?:duoc|dc)\s+(?:hom qua|bua qua|hqua|tuan nay|tuan trc|tuan truoc|thang nay)",
)


_UNIT_WORDS = "|".join(UNITS_MAP)
# "30 ngay gan nhat quan ban duoc tat ca bao nhieu ly", "tuan nay quan ban dc bnhiu dia": the
# words before "bán" only name the window and the shop, the unit ends the question
_WHOLE_SHOP_UNIT = re.compile(
    rf"^(?P<before>.*?)\bban (?:ra )?(?:duoc |dc )?(?:(?:tat ca|tong cong|tong|het|ca thay) )?"
    rf"(?:may|bao nhieu|bn|bnhiu|bao nheiu|nhieu) (?:{_UNIT_WORDS})"
    rf"(?:,? (?:tinh|cong) (?:moi|tat ca|het)(?: cac)? (?:mat hang|mon|san pham|hang))?"  # "..., tính mọi mặt hàng"
    rf"(?: (?:vay|z|ha|a|nhi|the|nhe|nha))*\s*[?.]?\s*$")
_WINDOW_WORDS = frozenset(
    "tuan nay truoc trc thang nam ngay hom qua bua hqua hnay gan nhat vua roi tu den het quy trong cuoi dau "
    "quan tiem cua hang shop minh nha ca tat tong cong suot toan bo nguyen vay tinh luon thi ke xem cho biet hoi la neu luc".split())


def _whole_shop_unit(q: str) -> bool:
    found = _WHOLE_SHOP_UNIT.search(q)
    if not found or re.search(r"\bmat hang\b|\bsan pham\b|\bmon\b", found.group("before")):
        return False
    words = re.findall(r"[a-z]+", found.group("before"))
    return all(word in _WINDOW_WORDS for word in words)


def _base_unit_items(ws: Any, unit_plain: str) -> list[str]:
    """Sold item names whose base unit (canonical views) is `unit_plain`."""
    try:
        from demo_lab.ingest.canonical_views import get_canonical_views, name_key
        base_units = get_canonical_views(ws).base_units
        names = ws.tables["sales"]["_product"].dropna().astype(str).unique()
    except Exception:
        return []
    return [name for name in names if fold(str(base_units.get(name_key(name)) or "")).strip() == unit_plain]


def _context_unit_total(ws: Any, period: Any, unit_plain: str) -> Optional[float]:
    """Base quantity of the valid lines of items whose base unit is `unit_plain` (§3), from the
    sales context (README / unit-table conversions applied); None when no item has that base unit."""
    try:
        from demo_lab.engine.plan_context import build_sales_context
        from demo_lab.ingest.canonical_views import name_key
        context = build_sales_context(ws)
    except Exception:
        return None
    lines = context.lines
    goods = lines[~lines["is_service_fee"] & (lines["product"].astype(str).str.strip() != "")]
    known = {k: fold(str(v)).strip() for k, v in (context.views.base_units or {}).items() if v}
    plain = goods[(goods["qty"] == goods["base_qty"]) & (goods["unit"].astype(str).str.strip() != "")]
    seen = plain.groupby("product_key")["unit"].agg(lambda u: fold(str(u.value_counts().index[0])).strip()).to_dict()
    base = {key: known.get(name_key(context.product_names.get(key, key))) or seen.get(key) for key in goods["product_key"].unique()}
    keys = [key for key, unit in base.items() if unit == unit_plain]
    if not keys:
        return None
    rows = goods[goods["order_valid"] & goods["product_key"].isin(keys) & (goods["day"] >= period.start) & (goods["day"] <= period.end)]
    return float(rows["base_qty"].sum())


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
    if not AGGREGATE_UNIT_PATTERN.search(q) and not _whole_shop_unit(q):
        return None

    # Find which unit is asked
    matched_unit_key = None
    m_unit = re.search(r"tinh theo\s+(\w+)", q)
    if m_unit and m_unit.group(1) in UNITS_MAP:
        matched_unit_key = m_unit.group(1)
    else:
        m_unit2 = re.search(r"(?:may|bao nhieu|bao nheiu|bn|bnhiu|so|nhieu)\s+(\w+)\b", q)
        if m_unit2 and m_unit2.group(1) in UNITS_MAP:
            matched_unit_key = m_unit2.group(1)

    if not matched_unit_key:
        return None

    unit_vn, unit_plain = UNITS_MAP[matched_unit_key]

    try:
        period = resolve_period(engine, question, as_of_date)
        
        converted = _context_unit_total(ws, period, unit_plain)
        if converted is not None:  # §3: items whose base unit is the asked one, larger units converted
            return "number", quantity(converted), CONFIDENCE, f"§1 / §2 tổng số lượng tính theo đơn vị {unit_vn}"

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

        # items whose base unit the README or unit table gives as the asked one (a café's
        # sales lines name no unit; its drinks are counted in ly)
        based = _base_unit_items(ws, unit_plain)
        based_clause = ("OR s._product IN (" + ", ".join("'" + name.replace("'", "''") + "'" for name in based) + ")"
                        if based else "")
        unit_condition = f"""
        (
            LOWER(TRIM(s._unit)) = '{unit_vn}'
            OR LOWER(TRIM(s._unit)) = '{unit_plain}'
            {dvt_clause}
            {based_clause}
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
        return "number", quantity((val)), CONFIDENCE, f"§1 / §2 tổng số lượng tính theo đơn vị {unit_vn}"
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
