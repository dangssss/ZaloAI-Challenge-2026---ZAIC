"""Schema guard solver for unanswerable questions under Rulebook §7.

When a question asks for a domain measure not tracked in that business's dataset:
Rulebook §7 & §9:
- Expiry / Lots in shops with no lot/expiry records -> unanswerable
- Customer Groups / Loyalty tiers in shops with no group data -> unanswerable
- Sales Channels in shops with no sales channel column -> unanswerable
- Return / cancellation reasons in shops without return reason logs -> unanswerable
- Debt / outstanding balance in shops with no credit / debt records -> unanswerable
- Gross / net profit in shops without cost tracking -> unanswerable
- Payment methods in shops without payment tracking -> unanswerable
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


def _sells_on_credit(ws: Any) -> bool:
    """The shop records payments and some order was paid on credit: the debt solvers answer it (§4)."""
    from demo_lab.engine.debt import CREDIT_CODES
    from demo_lab.engine.plan_context import product_key
    try:
        context = build_sales_context(ws)
    except Exception:
        return False
    payments = context.views.views.get("payments")
    if payments is None or payments.empty or "payment" not in context.lines:
        return False
    methods = context.lines["payment"].dropna().astype(str).map(product_key).unique()
    # whole words: "no" is a credit code, not the "no" inside another word
    return any((code in method) if " " in code else (code in method.split())
               for method in methods for code in CREDIT_CODES)


def solve_unanswerable(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Detect unanswerable questions where the requested measure is missing from the shop data."""
    q = _q(question)

    # 1. Expiry / Lots
    if re.search(r"\b(?:het han|han dung|lo hang|lo thuoc|con han|qua han|hsd)\b", q):
        has_expiry = any(
            any(k in fold(tbl) or k in fold(tbl).replace("_", "") for k in ["lohang", "so_lo", "thekho", "han_dung", "lo_hang", "the_kho"])
            for tbl in ws.tables
        )
        if not has_expiry:
            all_cols = [c for tbl in ws.tables.values() for c in tbl.columns]
            has_expiry = any(k in fold(c).replace("_", "") for c in all_cols for k in ["malo", "handung", "hansudung", "solo", "ngayhethan"])
        if not has_expiry and "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            has_expiry = any(k in cols for k in ["_expiry", "han_dung", "ngay_het_han", "so_lo"])
        if not has_expiry and not _has_lots(ws):
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin hạn dùng/lô hàng"

    # 2. Customer groups / loyalty tiers
    if re.search(r"\b(?:nhom than thiet|nhom khach|khach nhom|hang khach hang|hang thanh vien|khach vip|nhom si|khach si)\b", q):
        group_list = []
        if "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if any(c.lower() == "_customer_group" for c in cols):
                group_list = [g[0] for g in ws.duckdb_conn.execute("""
                    SELECT DISTINCT LOWER(_customer_group)
                    FROM sales
                    WHERE _customer_group IS NOT NULL AND TRIM(_customer_group) != ''
                """).fetchall()]
        if not group_list:
            for t_name, tbl in ws.tables.items():
                if t_name == "sales":
                    continue
                for c in getattr(tbl, "columns", []):
                    if any(k in fold(c).replace("_", "") for k in ["nhomkhach", "loaikhachhang", "loaihinhkh", "hangthanhvien", "hangkhachhang"]):
                        try:
                            vals = [str(x).strip().lower() for x in tbl[c].dropna().unique() if str(x).strip()]
                            group_list.extend(vals)
                        except Exception:
                            pass

        all_groups = " ".join(fold(g) for g in group_list)
        if re.search(r"than thiet|vip|vang|bac|kim cuong", q):
            has_group = any(k in all_groups for k in ["than thiet", "vip", "vang", "bac", "kim cuong"])
        elif re.search(r"si\b", q):
            has_group = any("si" in fold(g) for g in group_list)
        else:
            has_group = len(group_list) > 0

        if not has_group and _groups(ws):
            named = re.search(r"\bnhom (?!khach\b)(\w+)", q)  # "nhóm sỉ": the group the question names
            has_group = not named or any(named.group(1) in g for g in _groups(ws))
        if not has_group:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có phân nhóm khách hàng này"

    # 3. Sales channels (phone, online, shopee, zalo, etc.)
    if re.search(r"\b(?:dien thoai|qua dien thoai|ban qua dien thoai|kenh ban|kenh online|kenh shopee|kenh facebook|zalo oa|kenh zalo)\b", q):
        has_channel = False
        if "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if "_channel" in cols:
                has_channel = ws.duckdb_conn.execute("""
                    SELECT COUNT(DISTINCT _channel)
                    FROM sales
                    WHERE _channel IS NOT NULL AND TRIM(_channel) != ''
                """).fetchone()[0] > 0
        if not has_channel and "don_hang" in ws.tables and "kenhbanhang" in ws.tables["don_hang"].columns:
            has_channel = ws.duckdb_conn.execute("""
                SELECT COUNT(DISTINCT kenhbanhang)
                FROM don_hang
                WHERE kenhbanhang IS NOT NULL AND TRIM(kenhbanhang) != ''
            """).fetchone()[0] > 0
        if not has_channel:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin kênh bán hàng"

    # 4. Return / cancel reasons
    # "trả lại vì gọi nhầm món", "huỷ đơn vì hết hàng": a reason asked
    if re.search(r"tra (?:hang |lai |mon )?vi|huy (?:don |mon )?vi|ly do (?:tra|huy)|tai sao (?:huy|tra)|"
                 r"vi loi va tra vi|giao tre|vi giao tre", q):
        has_reason = False
        all_cols = [c for tbl in ws.tables.values() for c in tbl.columns]
        if any(k in fold(c) for c in all_cols for k in ["ly_do", "nguyen_nhan", "nguyennhan", "reason"]):
            has_reason = True
        if not has_reason:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có lý do đổi trả/huỷ hàng"

    # 5. Customer debt in non-credit shops
    if re.search(r"\b(?:con thieu|con no|so tien con thieu|so tien con no|so no|cong no|ghi no|tra no|no them|tra bot no)\b", q):
        has_debt = any(
            any(k in fold(tbl) for k in ["congno", "sono", "tragop", "so_no", "soquy"])
            for tbl in ws.tables if tbl != "sales"
        )
        if not has_debt:
            has_debt = any(re.search(r"(?:^|_)(?:con_no|cong_no|du_no|so_no|con_thieu|conphaithu|con_phai_thu|phai_thu|phaithu|con_lai)(?:_|$)", str(column).lower())
                           for name, table in ws.tables.items() if name != "sales"
                           for column in getattr(table, "columns", []))
        if not has_debt and "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if "_debt" in cols:
                debt_cnt = ws.duckdb_conn.execute("SELECT COUNT(*) FROM sales WHERE _debt IS NOT NULL AND _debt > 0").fetchone()[0]
                has_debt = (debt_cnt > 0)
        if not has_debt:
            has_debt = _sells_on_credit(ws)
        if not has_debt:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có theo dõi công nợ"

    # 6. Profit in shops without cost tracking
    if re.search(r"\b(?:lai gop|loi nhuan gop|lai rong)\b", q):
        has_cost = any(
            any(k in fold(tbl) for k in ["nhaphang", "nhap_hang", "phieu_nhap", "gia_von", "chiphi"])
            for tbl in ws.tables
        )
        if not has_cost and "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if "_cost" in cols:
                val = ws.duckdb_conn.execute("SELECT SUM(_cost) FROM sales WHERE _cost > 0").fetchone()[0]
                has_cost = val is not None and val > 0
        if not has_cost:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin giá vốn/lãi gộp"

    # 7. Payment methods in shops without payment tracking
    if re.search(r"\b(?:tra bang|thanh toan bang|chuyen khoan|vi dien tu|tien mat|cod|thu ho)\b", q):
        has_pm = False
        if "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if "_payment_method" in cols:
                has_pm = True
        if not has_pm:
            all_cols = [c for tbl in ws.tables.values() for c in tbl.columns]
            if any(k in fold(c).replace("_", "") for c in all_cols for k in ["phuongthuc", "hinhthuctt", "phuongthuctt", "hinhthucthanhtoan"]):
                has_pm = True
        if not has_pm:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin phương thức thanh toán"

    # 8. Customer metrics in shops without customer tracking (Rulebook §7)
    if re.search(r"\b(?:khach|khach hang|nguoi mua|ai la khach)\b", q):
        is_cust_q = any(k in q for k in ["bao nhieu khach", "may khach", "bn khach", "so khach", "so nguoi", "ai la khach", "khach nao", "khach hang nao", "ti le khach", "ty le khach", "nhieu lan nhat"])
        if is_cust_q:
            has_cust = any("khach" in fold(tbl) for tbl in ws.tables if tbl != "sales")
            if not has_cust and "sales" in ws.tables:
                anon = "('lẻ', 'le', 'khách lẻ', 'khach le', 'khach_le', 'khách vãng lai', 'khach vang lai', 'khach_vang_lai', 'kl', 'vl', 'nan', 'none', 'null', 'khách', 'khach', '')"
                cust_cnt = ws.duckdb_conn.execute(f"""
                    SELECT COUNT(DISTINCT _customer)
                    FROM sales
                    WHERE _customer IS NOT NULL AND TRIM(_customer) != ''
                      AND LOWER(TRIM(_customer)) NOT IN {anon}
                      AND LOWER(_customer) NOT LIKE '%khách lẻ%'
                      AND LOWER(_customer) NOT LIKE '%khach le%'
                      AND LOWER(_customer) NOT LIKE '%vang lai%'
                """).fetchone()[0] or 0
                has_cust = (cust_cnt > 0)
            if not has_cust:
                return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin quản lý khách hàng"

    # 9. Subjective / qualitative attributes not tracked in SME tabular databases (Rulebook §7)
    # Note: "bán giỏi nhất" / "nhân viên giỏi nhất" is a quantitative sales ranking (§3).
    # Note: rulebook §3 also defines "chăm chỉ nhất" (most working days) and "mặt hàng
    # ưa chuộng nhất" (present in most orders), so those words must reach ranking_solvers
    # instead of being withheld — killing them here cost the whole §3 family.
    subjective_favourite = re.search(r"yeu thich nhat|ua chuong nhat", q) and not re.search(
        r"\b(?:hang|mon|san pham|mat hang)\b", q)
    has_subjective_quality = bool(
        re.search(r"\b(?:tay nghe|tham nien|uy tin|ngon nhat|xinh nhat|chat luong nhat|hai long|quy men|than thien|vui ve nhat|nhiet tinh|de thuong|dang tin cay|tin cay|tin tuong|kho chieu|kho chiu)\b", q)
        or re.search(r"\b(?:khó tính|kỹ tính|dễ tính|khó chiều|khó chịu)\b", question, re.IGNORECASE)
        or re.search(r"(?<!trong\s)(?<!nhap\s)(?<!xuat\s)\b(?:kho tinh nhat|ky tinh nhat|de tinh nhat|(?:khach|nguoi|ai|nhan vien|ban)\s+(?:\w+\s+){0,2}(?:kho tinh|ky tinh|de tinh))\b", q)
        or subjective_favourite
        or (re.search(r"\bgioi nhat\b", q) and not re.search(r"\b(?:ban|nhan vien|nv|doanh so)\b", q))
    )
    if has_subjective_quality:
        return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin đánh giá chủ quan/tay nghề"

    # 10. Purchase / Import in shops without purchase / import tracking (Rulebook §7)
    if re.search(r"\b(?:nhap|mua vao|gia nhap|nhap hang|phieu nhap|nhap kho)\b", q):
        has_imports = any(
            any(k in fold(tbl).replace("_", "") for k in ["nhaphang", "phieunhap", "nhapkho", "muahang", "hoadonnhap"])
            for tbl in ws.tables
        )
        if not has_imports and "sales" in ws.tables:
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            if "_cost" in cols:
                val = ws.duckdb_conn.execute("SELECT SUM(_cost) FROM sales WHERE _cost > 0").fetchone()[0]
                has_imports = val is not None and val > 0
        if not has_imports:
            return "unanswerable", None, CONFIDENCE, "§7 dữ liệu không có thông tin nhập hàng"

    # 11. Personal customer details not tracked in SME tabular records (address, gender)
    if re.search(r"\b(?:dia chi|nha o|duong nao|ngo nao|quan nao|tinh nao|gioi tinh|khach nu|khach nam|phu nu)\b", q) or (
        re.search(r"\b(?:khach|nguoi)\s+dan\s+ong\b|\bđàn\s+ông\b", question.lower())
    ):
        return "unanswerable", None, CONFIDENCE, "§7 shop không ghi nhận thông tin cá nhân khách hàng"

    # 12. Shifts in shops without hour or shift tracking
    if re.search(r"\b(?:ca sang|ca chieu|ca toi|ca lam)\b", q):
        has_macalam = "don_hang" in ws.tables and "macalam" in ws.tables["don_hang"].columns
        if not has_macalam:
            has_hours = False
            if "sales" in ws.tables:
                cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                if "_order_hour" in cols:
                    has_hours = ws.duckdb_conn.execute("SELECT COUNT(_order_hour) FROM sales WHERE _order_hour IS NOT NULL").fetchone()[0] > 0
            if not has_hours:
                return "unanswerable", None, CONFIDENCE, "§7 shop không ghi nhận giờ tạo đơn để chia ca"

    return None
