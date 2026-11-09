"""Answer four question families straight from the canonical views.

  cash_by_shift     tiền mặt thu được ca sáng / ca chiều: theo giờ thu trên phiếu thu, gồm cả tiền trả nợ
  purchase_total    tổng tiền / giá trị phiếu nhập trong kỳ (rulebook §5: ngày phiếu, bỏ phiếu huỷ)
  avg_import_price  giá nhập bình quân một mặt hàng trong kỳ, theo số lượng nhập, theo đơn vị nhập
  stock_on_day      tồn kho một mặt hàng lúc hết một ngày (số đơn vị cơ bản, hoặc [chẵn, lẻ])
  stock_out_count   số mặt hàng hết hàng (tồn <= 0) lúc hết một ngày

`solve` returns the planner tuple (answer_type, value, confidence, reason), or
None when the question is not one of these forms or the views cannot answer;
the planner then continues with its other solvers. The family filters are
narrow on purpose: a question they do not recognise is left to P0.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Optional

from datamate.ingest.canonical_views import CanonicalViews, get_canonical_views, name_key
from datamate.engine_core.ingestion import strip_accents
from datamate.solvers.rounding import quantity

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]


def _q(text: str) -> str:
    return " ".join(strip_accents(text).replace("_", " ").split())


def family(question: str) -> Optional[str]:
    q = _q(question)
    if (re.search(r"\btien mat\b", q.lower()) and re.search(r"\bca (sang|chieu|toi)\b", q.lower())
            and not re.search(r"\bdoanh (thu|so)\b|\bty le\b|\bti le\b|phan tram|%", q.lower())):
        return "cash_by_shift"
    if "nhap" in q and re.search(r"binh quan|trung binh", q) and re.search(r"gia|tien", q):
        return "avg_import_price"
    asks_total = (re.search(r"tong (gia tri|tien)[a-z ]*(phieu nhap|nhap hang|hang nhap)", q)
                  or (re.search(r"\bnhap\b", q) and re.search(r"\btien\b", q)
                      and re.search(r"bao nhieu|bao nhiu|bnhiu|\bbn\b|\bnhieu\b|\bnhiu\b|\btong\b", q)))
    if asks_total and not re.search(r"nha cung cap|ncc|binh quan|trung binh|\bban\b|\btru\b|\blo hang\b|\bso lo\b|het han|gia von"
                                    r"|ton kho|trong kho|may cu|nhat\b|nhut\b|moi\b|\bmot\b", q):
        return "purchase_total"
    if (re.search(r"\b(?:het|chay|dut) hang\b", q) and re.search(r"\b(?:may|bao nhieu|bnhiu|bn|so) mat hang\b", q)
            and re.search(r"cuoi ngay|hom nay|hnay|het ngay|den het", q)):
        return "stock_out_count"
    if (re.search(r"\bton\b|trong kho|con (may|bao nhieu|bnhiu|bn)\b", q)
            and re.search(r"cuoi ngay|hom nay|hnay|het ngay|den het|bua nay|bua qua|bữa nay|bữa qua", q)
            and not re.search(r"gia von|tien hang|gia tri|het han|\blo hang\b|\bso lo\b|\blo thuoc\b|\bno\b|tra no|khach", q)):
        return "stock_on_day"
    return None


def _cash_by_shift(question: str, start: str, end: str, ws: Any) -> Optional[Result]:
    """Cash taken in one shift: by the payment's own time, debt repayments included (engine/cash.py)."""
    from datamate.engine.cash import cash_received
    from datamate.engine.plan_context import Period, PlanError, build_sales_context

    shift = re.search(r"\bca (sang|chieu|toi)\b", _q(question).lower()).group(1)
    try:
        value = cash_received(build_sales_context(ws), Period(start, end), shift)
    except PlanError:
        return None  # no payment records or no payment clock: the planner's own solvers decide
    return "number", value, CONFIDENCE, f"view cash by shift ({shift})"


def _money(value: float) -> int:
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _match_product(question: str, names: list[str]) -> Optional[str]:
    """Longest product name contained in the question (accent-insensitive)."""
    q = name_key(question)
    hits = [name for name in names if name and len(name_key(name)) >= 4 and name_key(name) in q]
    return max(hits, key=lambda n: len(name_key(n))) if hits else None


def _outside_data(views: CanonicalViews, start: str, end: str) -> bool:
    """Rulebook §7: a period wholly outside the shop's data is unanswerable, not 0."""
    first = views.meta.get("sales_min_date")
    last = views.meta.get("data_end_date") or views.meta.get("sales_max_date")
    return bool(first and last and (end < first or start > last))


def answer(kind: str, question: str, start: str, end: str, views: CanonicalViews) -> tuple[Optional[Result], str]:
    """(planner tuple or None, reason) for one recognised question."""
    purchase = views.views.get("purchase")
    complete = views.meta.get("readme_complete")
    if kind in ("purchase_total", "avg_import_price") and complete and (
            purchase is None or not {"line_amount", "receipt_total"} & set(purchase.columns)
            or purchase[[c for c in ("line_amount", "receipt_total") if c in purchase]].isna().all().all()):
        return ("unanswerable", None, CONFIDENCE, "Shop không ghi tiền nhập hàng (README)"), "shop_records_no_purchase_amounts"
    if kind == "stock_on_day" and complete and not views.stock_products():
        return ("unanswerable", None, CONFIDENCE, "Shop không ghi tồn kho (README)"), "shop_records_no_stock"
    if _outside_data(views, start, end):
        return ("unanswerable", None, CONFIDENCE, "Kỳ hỏi nằm ngoài dữ liệu của shop"), "outside_data"

    if kind == "purchase_total":
        if purchase is None or not {"receipt_date", "receipt_total", "receipt_id"} <= set(purchase.columns):
            return None, "no_purchase_amounts"
        if "product" in purchase and _match_product(question, sorted(set(purchase["product"].dropna().astype(str)))):
            return None, "names_a_product"  # a product's purchases, not the shop total
        rows = purchase[(purchase["receipt_date"] >= start) & (purchase["receipt_date"] <= end) & ~purchase["is_cancelled"]]
        per_receipt = rows.drop_duplicates("receipt_id")["receipt_total"]
        if per_receipt.isna().any():
            return None, "missing_receipt_total"
        return ("number", _money(per_receipt.sum()), CONFIDENCE, "View: tổng tiền phiếu nhập trong kỳ"), "ok"

    if kind == "avg_import_price":
        if purchase is None or not {"qty", "line_amount", "receipt_date", "product"} <= set(purchase.columns):
            return None, "no_purchase_amounts"
        product = _match_product(question, sorted(set(purchase["product"].dropna().astype(str))))
        if product is None:
            return None, "product_not_found"
        rows = purchase[(purchase["product_key"] == name_key(product))
                        & (purchase["receipt_date"] >= start) & (purchase["receipt_date"] <= end)
                        & ~purchase["is_cancelled"]]
        if "unit" in rows and rows["unit"].notna().any():
            spaced = f" {_q(question)} ".replace(f" {_q(product)} ", " ")
            units = sorted(set(rows["unit"].dropna().astype(str)), key=lambda u: -len(u))
            asked = next((u for u in units if f" {_q(u)} " in spaced), None)
            if asked is not None:
                rows = rows[rows["unit"].astype(str) == asked]
            elif len(units) > 1:
                return None, "purchase_unit_ambiguous"
        if rows.empty or not rows["qty"].sum():
            return None, "no_rows_in_period"
        value = _money(rows["line_amount"].sum() / rows["qty"].sum())
        return ("number", value, CONFIDENCE, f"View: giá nhập bình quân {product}"), "ok"

    if kind == "stock_out_count":
        stocks = {name_key(name): views.stock_at(name, end) for name in views.stock_products()}
        known = [stock for stock in stocks.values() if stock is not None]
        if not known:
            return None, "no_stock_for_day"
        return ("number", sum(stock <= 0 for stock in known), CONFIDENCE, f"View: số mặt hàng hết hàng cuối ngày {end}"), "ok"

    if kind == "stock_on_day":
        names = views.stock_products()
        if not names:
            return None, "no_stock_source"
        product = _match_product(question, names)
        if product is None:
            return None, "product_not_found"
        stock = views.stock_at(product, end)
        if stock is None:
            return None, "no_stock_for_day"
        # The unit asked is outside the product name ("... hộp 10 vỉ" + "mấy vỉ chẵn").
        spaced = f" {_q(question)} ".replace(f" {_q(product)} ", " ")
        units = [unit for (p, unit) in views.unit_factors if p == name_key(product)]
        large = max((u for u in units if f" {u.replace('_', ' ')} " in spaced), key=len, default=None)
        if large is None and units and re.search(r"chan.*le|chan\b.*le\b|chan\b", spaced):
            large = units[0]
        if large is not None and re.search(r"chan|\ble\b", spaced):
            factor = views.unit_factors[(name_key(product), large)]
            return ("list", [int(stock // factor), int(round(stock % factor))], CONFIDENCE,
                    f"View: tồn {product} hết {end}"), "ok"
        if large is not None:
            return None, "large_unit_without_remainder"  # e.g. "còn mấy thùng": not a rulebook format
        return ("number", quantity((stock)), CONFIDENCE, f"View: tồn {product} hết {end}"), "ok"
    return None, "unknown_family"


def solve(question: str, as_of_date: str, ws: Any, temporal_engine: Any) -> Optional[Result]:
    """Planner hook: an answer from the views, or None to fall through to P0."""
    kind = family(question)
    if kind is None:
        return None
    try:
        # "th này", "th trước" are shorthand for tháng; the shared engine misses them.
        timed = re.sub(r"\b([Tt])h(?=\s+(?:này|nay|trước|truoc)\b)", "tháng", question)
        scope = temporal_engine.resolve(timed, as_of_date)
        start, end = str(scope.start_date), str(scope.end_date)
        if kind in ("stock_on_day", "stock_out_count") and end > as_of_date:
            end = as_of_date
        # TemporalEngine falls back to "all history" when it cannot read the
        # period ("th này"); a sum over that would be a confident wrong answer.
        if kind not in ("stock_on_day", "stock_out_count") and start <= "1970-01-01":
            return None
        if kind == "cash_by_shift":
            return _cash_by_shift(question, start, end, ws)
        if kind == "stock_value_on_day":
            from datamate.engine.plan_executor import execute_plan
            raw_plan = {"answer_type": "number", "measure": "stock_value", "operation": "value", "as_of": {"text": end}}
            pred, _ = execute_plan({"id": "p0", "as_of_date": as_of_date}, raw_plan, ws, temporal_engine)
            if pred.get("type") == "number":
                return "number", pred.get("answer"), CONFIDENCE, f"View: giá trị tồn kho theo giá vốn hết ngày {end}"
            return None
        if kind == "unit_quantity_all":
            from datamate.engine.plan_context import build_sales_context
            from datamate.question.normalizer import fold
            context = build_sales_context(ws)
            lines = context.lines
            units = ["noi", "ly", "lon", "cuc", "goi", "chai", "bich", "hop", "cai", "chiec", "bat", "chen", "to", "dia", "suat", "phan"]
            target_unit = None
            m = re.search(r"(?:tinh theo|bao nhieu|may|bnhiu|bn)\s+(" + "|".join(units) + r")\b", _q(question))
            if m:
                target_unit = m.group(1)
            else:
                for u in units:
                    if re.search(r"\b" + u + r"\b", _q(question)):
                        target_unit = u
                        break
            if target_unit:
                in_p = lines[(lines["day"] >= start) & (lines["day"] <= end) & lines["order_valid"]]
                if target_unit == "lon":
                    u_mask = (lines["unit"].map(fold) == "lon") | (
                        lines["product"].map(fold).str.contains(r"\blon\b") & ~lines["product"].str.contains(r"\(lớn\)|lớn", case=False, regex=True)
                    )
                else:
                    u_mask = (lines["unit"].map(fold) == target_unit) | lines["product"].map(fold).str.contains(r"\b" + target_unit + r"\b")
                matched = in_p[u_mask & ~in_p["is_service_fee"]]
                val = quantity((matched["base_qty"].sum() if matched["base_qty"].sum() else matched["qty"].sum()))
                return "number", val, CONFIDENCE, f"View: tổng số lượng bán tính theo {target_unit}"
            return None
        result, _ = answer(kind, question, start, end, get_canonical_views(ws))
    except Exception:  # a view problem must never break the P0 path
        return None
    return result
