"""Rulebook §3 rankings and §2/§3 clock questions, answered without an LLM.

Every family here has an exact definition in the rulebook, so a deterministic
solver beats a model guess and never costs a wrongly-submitted point:

    top_customers      k khách mua nhiều tiền nhất (§3 "Xác định khách")
    top_spender        khách mua nhiều tiền nhất: doanh thu cao nhất (§3 + §1)
    richest_customer   khách sộp nhất: AOV cao nhất trong khách có >= 3 đơn (§3)
    loyal_customer     khách trung thành nhất: nhiều ngày có mua nhất (§3)
    fickle_customer    khách hay đổi ý nhất: nhiều đơn huỷ nhất (§3)
    favourite_product  mặt hàng ưa chuộng nhất: có mặt trong nhiều đơn nhất (§3)
    hardworking_staff  nhân viên/thợ chăm chỉ nhất: nhiều ngày làm việc nhất (§3)
    best_staff         nhân viên bán giỏi nhất: doanh thu cao nhất (§3)
    best_seller        hàng bán chạy nhất: số lượng quy về đơn vị cơ bản (§3)
    most_profitable    hàng lời nhất: tổng lãi gộp (§5)
    busiest_day        ngày đắt khách nhất: nhiều đơn nhất (§3)
    peak_hour          giờ cao điểm: khung một giờ tròn nhiều đơn nhất (§3)
    main_supplier      nhà cung cấp chính: nhiều phiếu nhập nhất (§5)

Ties break by code ascending (§9). A shop that does not record the attribute
(customer code, staff, hour) makes the question unanswerable, not zero (§7).
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from demo_lab.engine.plan_context import (
    PlanError, SalesContext, build_sales_context, check_coverage, customer_display, resolve_period,
)
from demo_lab.question.normalizer import fold

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]
# A top-k count is a small number; anything larger is a year glued to "tháng".
MAX_TOP_K = 50
# "5 khách mua nhiều tiền nhất", "top 3 khách", "tuần rồi 3 khách nào mua nhiều nhất".
TOP_K_CUSTOMERS = re.compile(
    r"(?:\b(\d+)\s*khach\b|\btop\s*(\d+)\b|\b(\d+)\s*nguoi\b)[^.]{0,40}?"
    r"(?:mua nhieu tien|nhieu tien nhat|mua nhieu nhat|nhieu don nhat|mua nhieu lan)")
TOP_K_PRODUCTS = re.compile(
    r"(?:\b(\d+)\s*(?:mon|hang|san pham|mat hang)\b|\btop\s*(\d+)\b)[^.]{0,40}?"
    r"(?:ban chay|ban duoc nhieu|hot nhat|ban nhieu nhat|ua chuong)")


def _q(question: str) -> str:
    return re.sub(r"\s+", " ", fold(question))


def family(question: str) -> Optional[str]:
    """Which §3/§2 family this question is, or None to leave it to the other paths."""
    q = _q(question)
    words = set(q.split())
    # Clock questions first: they are the only ones a "giờ"/"ngày" word makes ambiguous.
    if re.search(r"gio cao diem|cao diem nhat|gio nao dong nhat|gio nao nhieu don", q):
        return "peak_hour"
    if re.search(r"ngay (nao )?(dat khach|nhieu don nhat|dong nhat)|ngay dat khach nhat", q):
        return "busiest_day"
    if re.search(r"nha cung cap chinh|ncc chinh", q):
        return "main_supplier"
    # "N khách mua nhiều tiền nhất" is top-k, so the count is checked before the
    # single-customer families: both use the same words otherwise.  A match whose
    # only number is a year ("tháng 6/2025 khách nào mua nhiều tiền nhất") is not a
    # top-k question at all, so it falls through to the single-answer families.
    if _limit(TOP_K_CUSTOMERS.search(q)):
        return "top_customers"
    if _limit(TOP_K_PRODUCTS.search(q)):
        return "top_products"
    # §3 "Xác định khách" last sentence: "Khách mua nhiều tiền nhất xếp theo doanh
    # thu (§1)".  That is total revenue, NOT the average order value — the AOV
    # ranking belongs to "khách sộp nhất" alone and only among customers with >= 3
    # orders.  Conflating the two picks a big single order over a year of buying.
    if re.search(r"khach sop nhat|khach nao sop|ong lon nhat", q):
        return "richest_customer"
    if re.search(r"khach mua nhieu tien nhat|khach mua nhieu nhat|khach nao mua nhieu tien|"
                 r"khach chi nhieu nhat|khach nao chi nhieu", q):
        return "top_spender"
    if re.search(r"khach (trung thanh|quen) nhat|trung thanh nhat", q):
        return "loyal_customer"
    if re.search(r"doi y nhat|huy nhieu nhat|nhieu don huy nhat", q) and "khach" in words:
        return "fickle_customer"
    if re.search(r"(nhan vien|tho) (nao )?(cham chi|lam nhieu|nhieu ngay|nhieu luot)", q) or "cham chi nhat" in q:
        return "hardworking_staff"
    if re.search(r"(nhan vien|tho|nguoi ban) (nao )?(ban (gioi|nhieu tien)|doanh thu cao)", q) or re.search(r"ban gioi nhat", q):
        return "best_staff"
    if re.search(r"(hang|mon|san pham|mat hang) nao (duoc )?(khach )?(ua chuong|yeu thich)", q) or "ua chuong nhat" in q:
        return "favourite_product"
    if re.search(r"(ban chay nhat|ban duoc nhieu nhat|hot nhat|ban nhieu nhat)", q):
        return "best_seller"
    if re.search(r"(loi nhat|loi nhuan nhat|lai gop nhieu nhat|sp nao lai|cai nao lai)", q):
        return "most_profitable"
    return None


def _customers(context: SalesContext, lines: pd.DataFrame) -> pd.DataFrame:
    """Valid lines that belong to an identifiable customer (§3: walk-ins are not customers)."""
    return lines[lines["order_valid"] & lines["customer_key"].notna()]


def _by_code(context: SalesContext, series: pd.Series) -> list[Any]:
    """Keys by descending value, ties by code ascending (§9)."""
    return sorted(series.index, key=lambda key: (-float(series[key]), str(key)))


def _limit(match: Optional[re.Match], default: Optional[int] = None) -> Optional[int]:
    """The count in a top-k match (whichever group matched), else `default`.

    A number glued to a date is not a count: "tháng 6/2025 khách nào mua nhiều
    tiền nhất" must be read as one customer, not as "top 2025".  The same
    question without a number ("mặt hàng nào bán chạy nhất") is not a top-k
    question at all, so an out-of-range group is dropped.
    """
    if match is None:
        return default
    for value in match.groups():
        if value and 1 <= int(value) <= MAX_TOP_K:
            return int(value)
    return default


def answer(kind: str, question: str, period, context: SalesContext) -> Result:
    """(answer_type, value, confidence, reason) for one recognised family."""
    lines = context.lines
    in_period = lines[(lines["day"] >= period.start) & (lines["day"] <= period.end)]
    q = _q(question)

    if kind == "peak_hour":
        # §3: the busiest whole-hour bucket, answer is its start hour (type number).
        orders = in_period[in_period["order_valid"]].drop_duplicates("order_id")
        if orders["hour"].notna().sum() == 0 or orders["hour"].dropna().nunique() <= 1:
            raise PlanError("not_recorded")
        counts = orders.assign(bucket=orders["hour"].floordiv(1)).groupby("bucket")["order_id"].nunique()
        if counts.empty:
            raise PlanError("no_orders")
        best = sorted(counts.index, key=lambda hour: (-counts[hour], hour))[0]
        return "number", int(best), CONFIDENCE, "§3 giờ cao điểm: khung một giờ tròn nhiều đơn nhất"

    if kind == "busiest_day":
        valid = in_period[in_period["order_valid"]]
        counts = valid.groupby("day")["order_id"].nunique()
        if counts.empty:
            raise PlanError("no_orders")
        best = sorted(counts.index, key=lambda day: (-counts[day], str(day)))[0]
        return "date", str(best), CONFIDENCE, "§3 ngày đắt khách nhất: ngày nhiều đơn nhất"

    if kind == "main_supplier":
        purchase = context.views.views.get("purchase")
        if purchase is None or not {"receipt_id", "receipt_date"} <= set(purchase.columns):
            raise PlanError("not_recorded")
        rows = purchase[(purchase["receipt_date"] >= period.start) & (purchase["receipt_date"] <= period.end)
                        & ~purchase["is_cancelled"]]
        column = next((c for c in ("supplier", "supplier_code") if c in rows), None)
        if column is None or not rows[column].fillna("").astype(str).str.strip().ne("").any():
            raise PlanError("not_recorded")
        counts = rows.drop_duplicates("receipt_id").groupby(column)["receipt_id"].nunique()
        best = sorted(counts.index, key=lambda name: (-counts[name], str(name)))[0]
        return "string", str(best), CONFIDENCE, "§5 nhà cung cấp chính: nhiều phiếu nhập nhất"

    customers = _customers(context, in_period)
    if kind in ("top_customers", "top_spender", "richest_customer", "loyal_customer", "fickle_customer"):
        if customers.empty:
            # §7: a shop with no customer identity anywhere cannot answer any
            # customer question at all; one that simply had no orders in the
            # period is a different case and is left to the other paths.
            if _customers(context, lines).empty:
                raise PlanError("not_recorded")
            raise PlanError("no_customers")

    if kind == "top_customers":
        revenue = customers.groupby("customer_key")["amount"].sum()
        k = _limit(TOP_K_CUSTOMERS.search(q)) or 5
        return "list", [customer_display(context, key) for key in _by_code(context, revenue)[:k]], CONFIDENCE, \
            f"§3 top {k} khách mua nhiều tiền nhất"

    if kind == "top_spender":
        # §1 revenue, §3 "Khách mua nhiều tiền nhất xếp theo doanh thu".
        revenue = customers.groupby("customer_key")["amount"].sum()
        return "string", customer_display(context, _by_code(context, revenue)[0]), CONFIDENCE, \
            "§3 khách mua nhiều tiền nhất: doanh thu cao nhất"

    if kind == "top_products":
        goods = in_period[in_period["order_valid"] & ~in_period["is_service_fee"] & (in_period["product"] != "")]
        if goods.empty:
            raise PlanError("no_products")
        # "N món bán chạy nhất" ranks by base-unit quantity (§3).
        qty = goods.groupby("product_key")["base_qty"].sum()
        k = _limit(TOP_K_PRODUCTS.search(q)) or 5
        order = sorted(qty.index, key=lambda key: (-qty[key], str(context.product_codes.get(key, key))))
        return "list", [context.product_names.get(key, key) for key in order[:k]], CONFIDENCE, \
            f"§3 top {k} bán chạy nhất"

    if kind == "richest_customer":
        # §3: highest average order value, only customers with >= 3 valid orders.
        orders = customers.groupby("customer_key")["order_id"].nunique()
        eligible = set(orders[orders >= 3].index)
        if not eligible:
            raise PlanError("no_customers_with_three_orders")
        rows = customers[customers["customer_key"].isin(eligible)]
        revenue = rows.groupby("customer_key")["amount"].sum()
        count = rows.groupby("customer_key")["order_id"].nunique()
        aov = revenue / count
        return "string", customer_display(context, _by_code(context, aov)[0]), CONFIDENCE, \
            "§3 khách sộp nhất: AOV cao nhất trong khách từ 3 đơn"

    if kind == "loyal_customer":
        days = customers.groupby("customer_key")["day"].nunique()
        return "string", customer_display(context, _by_code(context, days)[0]), CONFIDENCE, \
            "§3 khách trung thành nhất: nhiều ngày có mua nhất"

    if kind == "fickle_customer":
        cancelled = in_period[in_period["order_cancelled"] & in_period["customer_key"].notna()]
        if cancelled.empty:
            raise PlanError("no_cancelled_orders")
        counts = cancelled.groupby("customer_key")["order_id"].nunique()
        return "string", customer_display(context, _by_code(context, counts)[0]), CONFIDENCE, \
            "§3 khách hay đổi ý nhất: nhiều đơn huỷ nhất"

    if kind in ("favourite_product", "best_seller", "most_profitable"):
        goods = in_period[in_period["order_valid"] & ~in_period["is_service_fee"] & (in_period["product"] != "")]
        if goods.empty:
            raise PlanError("no_products")

    if kind == "favourite_product":
        # §3: the item that appears in the most orders — not the largest quantity.
        counts = goods.groupby("product_key")["order_id"].nunique()
        best = sorted(counts.index, key=lambda key: (-counts[key], str(context.product_codes.get(key, key))))[0]
        return "string", context.product_names.get(best, best), CONFIDENCE, \
            "§3 mặt hàng ưa chuộng nhất: có mặt trong nhiều đơn nhất"

    if kind == "best_seller":
        # §3: base-unit quantity, all products ranked together whatever their unit.
        qty = goods.groupby("product_key")["base_qty"].sum()
        best = sorted(qty.index, key=lambda key: (-qty[key], str(context.product_codes.get(key, key))))[0]
        return "string", context.product_names.get(best, best), CONFIDENCE, \
            "§3 bán chạy nhất: số lượng quy về đơn vị cơ bản"

    if kind == "most_profitable":
        # §5: revenue minus the cost written on each sold line.
        if goods["cost"].isna().any():
            complete = goods.dropna(subset=["cost"])
            if complete.empty:
                raise PlanError("cost_not_recorded")
            goods = complete
        profit = (goods["amount"] - goods["qty"] * goods["cost"].fillna(0.0)).groupby(goods["product_key"]).sum()
        best = sorted(profit.index, key=lambda key: (-profit[key], str(context.product_codes.get(key, key))))[0]
        return "string", context.product_names.get(best, best), CONFIDENCE, "§5 hàng lời nhất: tổng lãi gộp"

    if kind in ("hardworking_staff", "best_staff"):
        staff = in_period[in_period["order_valid"]]
        if not staff["staff"].fillna("").astype(str).str.strip().ne("").any():
            raise PlanError("not_recorded")
        staff = staff[staff["staff"].fillna("").astype(str).str.strip().ne("")]
        if staff.empty:
            raise PlanError("no_orders")
        if kind == "hardworking_staff":
            # §3: days with at least one order, however many orders it holds.
            days = staff.groupby("staff")["day"].nunique()
            best = sorted(days.index, key=lambda name: (-days[name], str(name)))[0]
            return "string", str(best), CONFIDENCE, "§3 chăm chỉ nhất: nhiều ngày làm việc nhất"
        revenue = staff.groupby("staff")["amount"].sum()
        best = sorted(revenue.index, key=lambda name: (-revenue[name], str(name)))[0]
        return "string", str(best), CONFIDENCE, "§3 bán giỏi nhất: doanh thu cao nhất"

    raise PlanError(f"family_{kind}_unsupported")


def solve(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Planner hook: a §3/§5 ranking answer, or None to let the other paths try."""
    kind = family(question)
    if kind is None:
        return None
    try:
        context = build_sales_context(ws)
        if kind == "main_supplier":
            # The supplier question is about a period of receipts, not of sales.
            from demo_lab.engine.plan_context import Period
            scope = engine.resolve(question, as_of_date)
            if not scope.start_date:
                return None
            period = Period(str(scope.start_date), str(scope.end_date))
        else:
            period = resolve_period(engine, question, as_of_date)
            if period.start <= "1970-01-01":
                return None
        # §7: a period wholly outside the shop's data is unanswerable, not zero.
        check_coverage(context, period)
        return answer(kind, question, period, context)
    except PlanError as error:
        if error.reason in ("not_recorded", "outside_data"):
            # §7: the shop does not record what the question needs, or the period
            # lies wholly outside its data -- both are unanswerable, never zero.
            return ("unanswerable", None, 0.80, "§7 câu hỏi không trả lời được từ dữ liệu shop")
        return None
    except Exception:
        return None
