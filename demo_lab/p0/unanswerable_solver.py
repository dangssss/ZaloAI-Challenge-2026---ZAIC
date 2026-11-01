"""Schema guard solver for unanswerable questions under Rulebook §7.

When a question asks for a domain measure not tracked in that business's dataset:
Rulebook §7 & §9:
- Expiry / Lots in shops with no lot/expiry records -> unanswerable
- Customer Groups / Loyalty tiers in shops with no group data -> unanswerable
- Sales Channels in shops with no sales channel column -> unanswerable
- Return / cancellation reasons in shops without return reason logs -> unanswerable
- Debt / outstanding balance in shops with no credit / debt records -> unanswerable
"""

from __future__ import annotations

import re
from typing import Any, Optional

from demo_lab.engine.plan_context import build_sales_context
from demo_lab.question.normalizer import fold

Result = tuple[str, Any, float, Optional[str]]
CONFIDENCE = 0.95


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def _has_lots(ws: Any) -> bool:
    """Lots the ingestion found, whatever the shop named their table (biz_123 has them)."""
    try:
        lots = build_sales_context(ws).views.views.get("lots")
    except Exception:
        return False
    return lots is not None and len(lots) > 0


def _groups(ws: Any) -> list[str]:
    """Customer groups on the sales lines, including groups joined from the customer list."""
    try:
        groups = build_sales_context(ws).lines["customer_group"]
    except Exception:
        return []
    return [fold(g) for g in groups.dropna().astype(str).unique() if g.strip()]


def solve_unanswerable(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Detect unanswerable questions where the requested measure is missing from the shop data."""
    q = _q(question)

    # 1. Expiry / Lots
    if re.search(r"\b(?:het han|han dung|lo hang|lo thuoc|con han|qua han|hsd)\b", q):
        has_expiry = any(
            any(k in fold(tbl) for k in ["lohang", "so_lo", "thekho", "han_dung"])
            for tbl in ws.tables
        )
        if not has_expiry and "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            has_expiry = any(k in cols for k in ["_expiry", "han_dung", "ngay_het_han", "so_lo"])
        if not has_expiry and not _has_lots(ws):
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin hạn dùng/lô hàng"

    # 2. Customer groups / loyalty tiers
    if re.search(r"\b(?:nhom than thiet|nhom khach|khach nhom|hang khach hang|hang thanh vien|khach vip)\b", q):
        has_group = any("nhom_khach" in fold(tbl) or "nhomkhach" in fold(tbl) for tbl in ws.tables)
        if not has_group and "sales" in ws.tables:
            group_list = [g[0] for g in ws.duckdb_conn.execute("""
                SELECT DISTINCT LOWER(_customer_group)
                FROM sales
                WHERE _customer_group IS NOT NULL AND TRIM(_customer_group) != ''
            """).fetchall()]
            all_groups = " ".join(fold(g) for g in group_list)
            if re.search(r"than thiet|vip|vang|bac|kim cuong", q):
                has_group = any(k in all_groups for k in ["than thiet", "vip", "vang", "bac", "kim cuong"])
            else:
                has_group = len(group_list) > 0
        if not has_group and _groups(ws):
            named = re.search(r"\bnhom (?!khach\b)(\w+)", q)  # "nhóm sỉ": the group the question names
            has_group = not named or any(named.group(1) in g for g in _groups(ws))
        if not has_group:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có phân nhóm khách hàng này"

    # 3. Sales channels (phone, online, shopee, etc.)
    if re.search(r"\b(?:dien thoai|qua dien thoai|ban qua dien thoai|kenh ban|kenh online|kenh shopee|kenh facebook)\b", q):
        has_channel = False
        if "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if "_channel" in cols:
                has_channel = ws.duckdb_conn.execute("""
                    SELECT COUNT(DISTINCT _channel)
                    FROM sales
                    WHERE _channel IS NOT NULL AND TRIM(_channel) != ''
                """).fetchone()[0] > 0
        if not has_channel:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin kênh bán hàng"

    # 4. Return / cancel reasons
    if re.search(r"tra (?:hang )?vi|ly do (?:tra|huy)|tai sao (?:huy|tra)|vi loi va tra vi", q):
        has_reason = False
        all_cols = [c for tbl in ws.tables.values() for c in tbl.columns]
        if any(k in fold(c) for c in all_cols for k in ["ly_do", "nguyen_nhan", "reason"]):
            has_reason = True
        if not has_reason:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có lý do đổi trả hàng"

    # 5. Customer debt in non-credit shops
    if re.search(r"\b(?:con thieu|con no|so tien con thieu|so tien con no|so no|cong no)\b", q):
        has_debt = any(
            any(k in fold(tbl) for k in ["congno", "sono", "tragop", "so_no", "soquy"])
            for tbl in ws.tables
        )
        if not has_debt and "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if "_debt" in cols:
                val = ws.duckdb_conn.execute("SELECT SUM(_debt) FROM sales WHERE _debt > 0").fetchone()[0]
                has_debt = val is not None and val > 0
        if not has_debt:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có theo dõi công nợ"

    return None
