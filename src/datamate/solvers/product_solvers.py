"""Solvers for specific product revenue, unit price, and specific product sold quantity/weight.

Rulebook §1, §2, §3:
Handles questions asking for:
- "mặt hàng Trà vải (M) thu về bao nhiêu tiền" -> sums _amount for all variants whose fold(_product) == fold(candidate)
- "số kg Thép cuộn phi 8 Hòa Phát bán được trong tháng X" -> sums _qty for all variants whose fold(_product) == fold(candidate)
- "bán ra với đơn giá bao nhiêu tiền một cây" -> calculates unit price (_price)
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.engine.plan_context import resolve_period
from datamate.question.normalizer import fold, fold_tokens
from datamate.solvers.rounding import half_up, quantity

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def _named_together(name: str, q: str) -> bool:
    """The name's distinctive words stand side by side in the question, in the name's order.

    The linker only asks for the words somewhere in the question: "khách trả nợ cho các
    đơn đã mua" holds "tra" and "da", which is not "Trà đá".
    """
    from datamate.question.entity_linker import GENERIC_WORDS
    words = [t for t in fold_tokens(name) if t not in GENERIC_WORDS and not any(c.isdigit() for c in t)]
    return bool(words) and re.search(r"\b" + r"\s+".join(map(re.escape, words)) + r"\b", q) is not None


def solve_specific_product(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve revenue, unit price, or quantity for a specific named product, matching all spelling/accent variants."""
    q = _q(question)
    
    # Don't hijack percentage share questions
    if re.search(r"chiem|bao nhieu %|phan tram|ti le|ty le", q):
        return None

    # Don't hijack rankings
    if re.search(r"\b(?:top|chay nhat|it nhat|nhieu nhat|cao nhat|thap nhat|ban chay|e nhat)\b", q):
        return None

    # Don't hijack unit aggregate questions (e.g. "cộng mọi mặt hàng tính theo lon")
    if re.search(r"\b(?:cong moi|tinh theo|moi mat hang|tat ca cac mat hang)\b", q):
        return None

    # Don't hijack stock-on-hand questions ("cuối ngày còn bao nhiêu viên trong kho"): not sales
    if re.search(r"\b(?:ton kho|ton|trong kho|con lai|con (?:bao nhieu|may|bn|bnhiu)|hop chan|le bao nhieu)\b", q):
        return None

    # Don't hijack purchase/import questions
    if re.search(r"\b(?:nhap|mua vao|gia von|nhap hang|phieu nhap)\b", q):
        return None

    # Don't hijack entity / identity / date questions (e.g. "khách hàng nào", "mặt hàng nào", "ngày nào", "là ai")
    if re.search(r"\b(?:nao|ai|ten|la ai|khi nao|ngay nao|thang nao|ma don|hoa don nao)\b", q):
        return None

    # Don't hijack on-hand stock ("tồn kho X cuối ngày còn bao nhiêu"): this solver answers
    # how much was *sold*, the question asks how much is *left*. view_solvers.stock_on_day and
    # the inventory views own that family.
    if re.search(r"\bt[oô]n\b|trong kho|con (?:lai|ton)\b|con (?:may|bao nhieu|bnhiu|bn)\b", q) \
            and re.search(r"cuoi ngay|hom nay|hnay|het (?:hom )?nay|den het|bua nay|bua qua|tinh den|toi nay", q):
        return None

    if "sales" not in ws.tables:
        return None

    is_unit_price = bool(re.search(r"\b(?:don gia|gia ban|bao nhieu tien (?:mot|1)\b|bao nhieu 1 (?:cay|vien|hop|cai|lon|chai|ly|thung|kg|bao))\b", q))
    is_revenue = bool(re.search(r"\b(?:bao nhieu tien|dthu|doanh thu|thu ve|thu dc|thu duoc|tien hang|kiem duoc|doanh so|tien ban|mang ve|mang lai)\b", q)) and not is_unit_price
    is_quantity = bool(re.search(
        r"\b(?:bao nhieu kg|so kg|may kg|bn kg|so luong|bao nhieu|may|nhieu|bn)\s+(?:kg|binh|chai|lon|hop|vi|vien|cai|cay|ly|thung|bao|chiec|tup|tuyp|lo|don vi|"
        r"goi|loc|m|m2|m3|ong|bo|cuon|tam|mieng|doi|con|phan|dia|to|bich)\b|"
        r"\b(?:ban ra|ban duoc|ban dc|tieu thu|xuat ban)\s*(?:tong cong|tong)?\s*(?:bao nhieu|nhieu|bn|may)\b",
        q
    ))

    if not is_unit_price and not is_revenue and not is_quantity:
        return None

    try:
        # Extract product candidates from distinct sales products
        all_prods = ws.duckdb_conn.execute(
            "SELECT DISTINCT _product FROM sales WHERE _product IS NOT NULL AND _product != ''"
        ).fetchall()
        
        # Check size suffix if present in question: e.g. (m), (l), (s)
        sz_suffix = "(l)" if "(l)" in q or "size l" in q else "(m)" if "(m)" in q or "size m" in q else "(s)" if "(s)" in q or "size s" in q else None

        best_match = None
        best_fold = None
        max_len = 0
        for (p_raw,) in all_prods:
            p_fold = fold(str(p_raw)).strip()
            if len(p_fold) < 4:
                continue
            if sz_suffix and sz_suffix not in p_fold:
                continue
            if p_fold in q:
                if len(p_fold) > max_len:
                    best_match = p_raw
                    best_fold = p_fold
                    max_len = len(p_fold)

        if not best_match:
            from datamate.question.entity_linker import link
            link_res = link(q, [p_raw for (p_raw,) in all_prods if p_raw])
            if link_res and link_res.linked and link_res.name and _named_together(link_res.name, q):
                best_match = link_res.name
                best_fold = fold(str(best_match)).strip()

        if not best_match:
            return None

        # Find ALL variants in sales matching best_fold
        matching_prods = [p_raw for (p_raw,) in all_prods if fold(str(p_raw)).strip() == best_fold]
        if not matching_prods:
            return None

        period = resolve_period(engine, question, as_of_date)
        try:
            date_bounds = ws.duckdb_conn.execute("SELECT MIN(_order_date), MAX(_order_date) FROM sales").fetchone()
            if date_bounds and date_bounds[0] and date_bounds[1]:
                min_date, max_date = str(date_bounds[0])[:10], str(date_bounds[1])[:10]
                if period.end < min_date or period.start > max_date:
                    return "unanswerable", None, CONFIDENCE, "§7 thời gian nằm ngoài khoảng dữ liệu bán hàng"
        except Exception:
            pass

        escaped_prods = ", ".join(f"'{p.replace(chr(39), chr(39)+chr(39))}'" for p in matching_prods)

        if is_unit_price:
            # Check if a specific unit is requested: e.g. "một viên", "1 hộp", "mỗi vỉ", "1 kg"
            u_match = re.search(r"\b(?:mot|1|moi)\s+(cay|vien|hop|vi|cai|lon|chai|ly|thung|kg|bao|chiec|goi|lo|tup|thanh|cuon|tam|bat|dia|to)\b", q)
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            has_unit = "_unit" in cols

            val = None
            if u_match and has_unit:
                req_unit = u_match.group(1)
                all_units = ws.duckdb_conn.execute("SELECT DISTINCT _unit FROM sales WHERE _unit IS NOT NULL").fetchall()
                matched_units = [u for (u,) in all_units if fold(str(u)).strip() == req_unit]
                if matched_units:
                    escaped_units = ", ".join(f"'{u.replace(chr(39), chr(39)+chr(39))}'" for u in matched_units)
                    u_query = f"""
                    SELECT AVG(_price)
                    FROM sales
                    WHERE CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
                      AND _is_valid_order = true
                      AND _product IN ({escaped_prods})
                      AND _unit IN ({escaped_units})
                      AND _price IS NOT NULL AND _price > 0
                    """
                    val = ws.duckdb_conn.execute(u_query).fetchone()[0]

            if val is None:
                query = f"""
                SELECT AVG(_price)
                FROM sales
                WHERE CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
                  AND _is_valid_order = true
                  AND _product IN ({escaped_prods})
                  AND _price IS NOT NULL AND _price > 0
                """
                val = ws.duckdb_conn.execute(query).fetchone()[0]

            if val is None:
                qty_col = "_base_qty" if "_base_qty" in cols else "_qty"
                query2 = f"""
                SELECT SUM(_amount) / SUM({qty_col})
                FROM sales
                WHERE CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
                  AND _is_valid_order = true
                  AND _product IN ({escaped_prods})
                """
                val = ws.duckdb_conn.execute(query2).fetchone()[0] or 0.0
            return "number", half_up((val)), CONFIDENCE, f"§1/§2 đơn giá sản phẩm {best_match}"

        elif is_revenue:
            query = f"""
            SELECT SUM(_amount)
            FROM sales
            WHERE CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
              AND _is_valid_order = true
              AND _product IN ({escaped_prods})
            """
            val = ws.duckdb_conn.execute(query).fetchone()[0] or 0.0
            return "number", half_up((val)), CONFIDENCE, f"§1/§2 doanh thu sản phẩm {best_match}"
        else:
            converted = _base_quantity(ws, period, matching_prods)
            if converted is not None:  # the README conversions (§10: "1 bó = 10 cây") applied to each line
                return "number", quantity(converted), CONFIDENCE, f"§1/§2 số lượng sản phẩm {best_match}"
            cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
            qty_col = "_base_qty" if "_base_qty" in cols else "_qty"
            query = f"""
            SELECT SUM(COALESCE({qty_col}, _qty))
            FROM sales
            WHERE CAST(_order_date AS DATE) >= '{period.start}' AND CAST(_order_date AS DATE) <= '{period.end}'
              AND _is_valid_order = true
              AND _product IN ({escaped_prods})
            """
            val = ws.duckdb_conn.execute(query).fetchone()[0] or 0.0
            return "number", quantity((val)), CONFIDENCE, f"§1/§2 số lượng sản phẩm {best_match}"
    except Exception:
        return None


def _base_quantity(ws: Any, period: Any, names: list[str]) -> Optional[float]:
    """Base-unit quantity of the named item over the valid orders of the window, from the sales
    context, whose base quantity applies the README conversions; None when it has no such lines."""
    try:
        from datamate.engine.plan_context import build_sales_context, product_key
        lines = build_sales_context(ws).lines
    except Exception:
        return None
    keys = {product_key(n) for n in names}
    rows = lines[lines["order_valid"] & lines["product_key"].isin(keys) & (lines["day"] >= period.start) & (lines["day"] <= period.end)]
    return float(rows["base_qty"].sum()) if len(rows) else None
