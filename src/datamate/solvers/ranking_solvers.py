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

from datamate.engine.plan_context import (
    PlanError, SalesContext, build_sales_context, check_coverage, customer_display, resolve_period,
)
from datamate.question.normalizer import fold

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]
# A top-k count is a small number; anything larger is a year glued to "tháng".
MAX_TOP_K = 50
# "5 khách mua nhiều tiền nhất", "top 3 khách", "tuần rồi 3 khách nào mua nhiều nhất".
# "nhiều" is typed as nhìu / nhiu / nhiều as well, so the amount words are spelled loosely.
_AMOUNT_WORDS = r"(?:nh(?:ieu|iu|jeu)|nhi|tie?n+|tie+n+)"
TOP_K_CUSTOMERS = re.compile(
    r"(?:\b(\d+)\s*khach\b|\btop\s*(\d+)\b|\b(\d+)\s*nguoi\b)[^.]{0,40}?"
    rf"(?:mua {_AMOUNT_WORDS}(?:{_AMOUNT_WORDS})?|{_AMOUNT_WORDS} (?:tie+n+|tien) nhat|"
    rf"mua {_AMOUNT_WORDS} nhat|{_AMOUNT_WORDS} don nhat|mua {_AMOUNT_WORDS} lan)")
TOP_K_PRODUCTS = re.compile(
    r"(?:\btop\s*(\d+)\b|\b(\d+)\s*(?:best\s*seller|bestseller)\b|"
    r"(?:\b(\d+)\s*(?:mon|hang|san pham|mat hang)\b[^.]{0,40}?(?:ban chay|chay nhat|khung nhat|ban duoc nhieu|hot nhat|ban nhieu nhat|ua chuong|best\s*seller|bestseller))|"
    r"(?:(?:ban chay|chay nhat|khung nhat|ban duoc nhieu|hot nhat|ban nhieu nhat|ua chuong)\b[^.]{0,40}?\btop\s*(\d+)\b))")
# "... top 3 khách ...": the ranked thing is a customer, whatever else the words say.
# A debt table ("top 3 khách có công nợ lớn nhất") is a table answer, not this ranking.
# The count is captured so the ranking knows how many names to show; a year glued
# to the word ("tháng 4/2026 khách ở đường ... mua tổng cộng bao nhiêu tiền") is
# not a count, and `_limit` rejects it for being out of range.
TOP_K_CUSTOMER_NAME = re.compile(r"\b(?:top\s*(\d+)|(\d+))\s*(?:khach|nguoi mua)\b")
NOT_A_CUSTOMER_RANKING = re.compile(r"\b(?:cong no|so no|con no|no lon|no nhieu|tuoi no|no qua han)\b")


def _q(question: str) -> str:
    return re.sub(r"\s+", " ", fold(question))


def family(question: str) -> Optional[str]:
    """Which §3/§2 family this question is, or None to leave it to the other paths."""
    q = _q(question)
    words = set(q.split())
    # Clock questions first: they are the only ones a "giờ"/"ngày" word makes ambiguous.
    if re.search(r"gio cao diem|cao diem nhat|gio nao dong nhat|gio nao nhieu don|khung gio nao (?:dong|nhieu)|"
                 r"(?:khach|don) dong nhat vao may gio|may gio (?:dong|nhieu) (?:khach|don)", q):
        return "peak_hour"
    if re.search(r"ngay (nao )?(dat khach|nhieu don nhat|dong nhat)|ngay dat khach nhat", q) or             (re.search(r"\bngay nao\b.*\bnhieu don nhat\b", q) and "khach" not in words):
        return "busiest_day"
    if re.search(r"(?:nha cung cap|ncc).*(?:nhap nhieu tien|nhap hang nhieu tien|nhieu tien nhat|tien nhap.*cao nhat|gia tri nhap.*cao nhat|tong tien.*lon nhat|tong tien.*cao nhat)", q) or \
       re.search(r"(?:tien nhap|nhap nhieu tien).*tu (?:nha cung cap|ncc)", q) or \
       re.search(r"\bnhap tien hang\b.*\b(?:nha cung cap|ncc) nao\b.*\b(?:lon|cao|nhieu) nhat\b", q):
        return "top_supplier_amount"
    if re.search(r"nha cung cap chinh|ncc chinh", q):
        return "main_supplier"
    if re.search(r"(may|bao nhieu|bn|bnhiu) (mat hang|san pham|mon|hang) (?:bi\s+)?(e|e am|e han|khong ai mua|ko ai mua|khong ban duoc|khong ban ra duoc|khong ban dc|khong tieu thu duoc)\b", q):
        return "unsold_items_count"
    # "bao nhiêu mặt hàng vẫn đang bán mà trong 7 ngày gần nhất không bán ra được cái nào":
    # the same count with words between; engine_core.planner's E3.45 counts catalog items, not §2's
    if re.search(r"(may|bao nhieu|bn|bnhiu) (mat hang|san pham|mon)\b.{0,90}?\b(?:khong|ko) "
                 r"(?:ban (?:ra )?(?:duoc|dc)|ai mua|tieu thu duoc)\b", q):
        return "unsold_items_count"
    # "N khách mua nhiều tiền nhất" is top-k, so the count is checked before the
    # single-customer families: both use the same words otherwise.  A match whose
    # only number is a year ("tháng 6/2025 khách nào mua nhiều tiền nhất") is not a
    # top-k question at all, so it falls through to the single-answer families.
    if _limit(TOP_K_CUSTOMERS.search(q)) or (
            _limit(TOP_K_CUSTOMER_NAME.search(q)) and "khach" in words
            and not NOT_A_CUSTOMER_RANKING.search(q) and not re.search(r"cong no|\bno\b", q)):
        return "top_customers"
    if _limit(TOP_K_PRODUCTS.search(q)) and not re.search(r"\bkhach\b", q):
        return "top_products"
    # §3 "Xác định khách" last sentence: "Khách mua nhiều tiền nhất xếp theo doanh
    # thu (§1)".  That is total revenue, NOT the average order value — the AOV
    # ranking belongs to "khách sộp nhất" alone and only among customers with >= 3
    # orders.  Conflating the two picks a big single order over a year of buying.
    # "ai mua nhiều đơn nhất" asks the customer without the word "khách"; "nhiềuđơn" typed glued.
    # "khách nào mua nhiều nhất" names no money: buying the most is buying most often, as
    # "bán nhiều nhất" is by quantity, never by money (§3, §5); money says "nhiều tiền", "chi tiêu".
    # Every customer ranking of the train and public questions names its measure.
    if re.search(r"(?:khach|\bai)( la khach)? (nao )?(mua|dat) (hang )?(nhieu|nhiu) nhat", q) and \
            not re.search(r"\b(?:tien|chi|tieu|doanh)\b", q):
        return "most_orders_customer"
    if re.search(r"(?:khach|\bai)( la khach)? (nao )?(mua|dat) (nhieu|nhiu) ?(don|hoa don|bill)( hang)? nhat|"
                 r"khach (nao )?(co )?(nhieu|nhiu) ?(don|bill)( hang)? nhat|"
                 r"(nhieu|nhiu) ?don( hang)? nhat.*khach|khach.*(nhieu|nhiu) ?don( hang)? nhat", q):
        return "most_orders_customer"
    if re.search(r"khach sop nhat|khach nao sop|ong lon nhat", q):
        return "richest_customer"
    if re.search(r"khach mua nhieu tien nhat|khach nao mua nhieu tien|"
                 r"khach chi nhieu nhat|khach nao chi nhieu", q):
        return "top_spender"
    if re.search(r"khach (trung thanh|quen) nhat|trung thanh nhat|khach (nao )?(ghe )?mua nhieu ngay nhat|nhieu ngay (co )?mua nhat", q):
        return "loyal_customer"
    if re.search(r"doi y nhat|huy nhieu nhat|nhieu don huy nhat", q) and "khach" in words:
        return "fickle_customer"
    if re.search(r"(nhan vien|tho) (nao )?(cham chi|lam nhieu|nhieu ngay|nhieu luot)", q) or "cham chi nhat" in q:
        return "hardworking_staff"
    if re.search(r"(nhan vien|tho|nguoi ban) (nao )?(ban (gioi|nhieu tien)|doanh thu cao)", q) or re.search(r"ban gioi nhat", q):
        return "best_staff"
    if re.search(r"(hang|mon|san pham|mat hang) nao (duoc )?(khach )?(ua chuong|yeu thich)", q) or "ua chuong nhat" in q or             re.search(r"(?:co mat|nam|xuat hien) trong nhieu don nhat", q):
        return "favourite_product"
    # the whole shop's item earning the most (a named group is solve_group_top_revenue's)
    if not re.search(r"\bkhach\b|\bnhom\b|\bnhan vien\b|\btho\b", q) and re.search(
            r"(?:mon|mat hang|san pham|hang|sp) nao (?:co |dem lai |mang ve |thu ve |ban duoc )?(?:doanh thu (?:cao|lon|nhieu) nhat|"
            r"(?:nhieu|nhiu) tien nhat)", q):
        return "top_revenue_product"
    if re.search(r"(ban chay nhat|ban duoc nhieu nhat|hot nhat|ban nhieu nhat|chay nhat|khung nhat|top 1|so 1)", q):
        return "best_seller"
    if re.search(r"(loi nhat|loi nhuan nhat|lai gop nhieu nhat|lai gop cao nhat|lai gop.*cao nhat|loi nhuan gop lon nhat|loi nhuan gop cao nhat|sp nao lai|cai nao lai|hang nao.*lai gop)", q):
        return "most_profitable"
    return None


def _customers(context: SalesContext, lines: pd.DataFrame) -> pd.DataFrame:
    """Valid lines that belong to an identifiable customer (§3: walk-ins are not customers)."""
    valid = lines[lines["order_valid"] & lines["customer_key"].notna()]
    anon = {"khach le", "khach_le", "khach vang lai", "khach_vang_lai", "le", "kl", "vl", "nan", "none", "null"}
    return valid[~valid["customer_key"].astype(str).str.lower().str.strip().isin(anon)]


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

    if kind == "top_supplier_amount":
        purchase = context.views.views.get("purchase")
        if purchase is None or not {"receipt_id", "receipt_date"} <= set(purchase.columns):
            raise PlanError("not_recorded")
        rows = purchase[(purchase["receipt_date"] >= period.start) & (purchase["receipt_date"] <= period.end)
                        & ~purchase["is_cancelled"]]
        supp_col = next((c for c in ("supplier", "supplier_name", "supplier_code") if c in rows), None)
        amt_col = next((c for c in ("line_amount", "receipt_total") if c in rows), None)
        if supp_col is None or amt_col is None:
            raise PlanError("not_recorded")
        if amt_col == "receipt_total":
            rows = rows.drop_duplicates("receipt_id")
        totals = rows.groupby(supp_col)[amt_col].sum()
        if totals.empty:
            raise PlanError("no_suppliers")
        best = sorted(totals.index, key=lambda name: (-totals[name], str(name)))[0]
        return "string", str(best), CONFIDENCE, "§5 nhà cung cấp nhập nhiều tiền nhất"

    if kind == "unsold_items_count":
        stock_raw = context.views.stock_products()
        if stock_raw:
            from datamate.question.normalizer import fold
            stock_prods = {re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", fold(str(p)))).strip()
                           for p in stock_raw if str(p).strip()}
        else:  # the items the sales name (§3): a service fee ("Phí phục vụ") is not an item
            goods = context.lines[~context.lines["is_service_fee"] & (context.lines["product"].astype(str).str.strip() != "")]
            stock_prods = set(goods["product_key"].unique())
        sold_prods = set(in_period[in_period["order_valid"] & ~in_period["is_service_fee"]]["product_key"].unique())
        unsold = len(stock_prods - sold_prods)
        return "number", unsold, CONFIDENCE, "§2 số mặt hàng ế không ai mua trong kỳ"

    customers = _customers(context, in_period)
    if kind in ("top_customers", "top_spender", "most_orders_customer", "richest_customer", "loyal_customer", "fickle_customer"):
        if customers.empty:
            # §7: a shop with no customer identity anywhere cannot answer any
            # customer question at all; one that simply had no orders in the
            # period is a different case and is left to the other paths.
            if _customers(context, lines).empty:
                raise PlanError("not_recorded")
            raise PlanError("no_customers")

    if kind == "top_customers":
        revenue = customers.groupby("customer_key")["amount"].sum()
        # The count can sit in either pattern: "3 khách chi tiêu nhiều nhất" names
        # no amount word, so only the "N khách" prefix recognises it.
        k = _limit(TOP_K_CUSTOMERS.search(q)) or _limit(TOP_K_CUSTOMER_NAME.search(q)) or 5
        return "list", [customer_display(context, key) for key in _by_code(context, revenue)[:k]], CONFIDENCE, \
            f"§3 top {k} khách mua nhiều tiền nhất"

    if kind == "most_orders_customer":
        # Rulebook §3: customer with the highest distinct order count in period
        order_counts = customers.groupby("customer_key")["order_id"].nunique()
        if order_counts.empty:
            raise PlanError("no_orders")
        return "string", customer_display(context, _by_code(context, order_counts)[0]), CONFIDENCE, \
            "§3 khách mua nhiều đơn nhất: số đơn nhiều nhất"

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

    if kind in ("favourite_product", "best_seller", "most_profitable", "top_revenue_product"):
        goods = in_period[in_period["order_valid"] & ~in_period["is_service_fee"] & (in_period["product"] != "")]
        if goods.empty:
            raise PlanError("no_products")

    if kind == "top_revenue_product":
        money = goods.groupby("product_key")["amount"].sum()
        best = sorted(money.index, key=lambda key: (-money[key], str(context.product_codes.get(key, key))))[0]
        return "string", context.product_names.get(best, best), CONFIDENCE, "§3 mặt hàng doanh thu cao nhất"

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


# "trong nhóm đồ khô, món nào thu nhiều tiền nhất": one item named, ranked by §1 revenue
TOP_REVENUE_ITEM = re.compile(
    r"\b(?:mat hang|san pham|mon|hang|sp) nao\b.*\b(?:nhieu tien nhat|(?:doanh thu|dthu) (?:cao|lon|nhieu) nhat)\b|"
    r"\b(?:nhieu tien nhat|(?:doanh thu|dthu) (?:cao|lon|nhieu) nhat)\b.*\b(?:mat hang|san pham|mon) nao\b")
GROUP_WORD = re.compile(r"\b(?:nhom|danh muc|loai hang|nganh hang|phan nhom)\b")


def solve_group_top_revenue(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """The item of one product group with the highest §1 revenue in the period, or None.

    Only when the question names a group the shop's lines carry; without a group, or for
    several items ("top 3"), the other paths answer.
    """
    q = _q(question)
    if not (TOP_REVENUE_ITEM.search(q) and GROUP_WORD.search(q)) or re.search(r"\bkhach\b", q) \
            or _limit(TOP_K_PRODUCTS.search(q)):
        return None
    try:
        context = build_sales_context(ws)
        lines = context.lines
        groups = {fold(str(g)).strip(): g for g in lines["category"].dropna().astype(str).unique() if str(g).strip()}
        named = [g for g in sorted(groups, key=len, reverse=True) if re.search(rf"\b{re.escape(g)}\b", q)]
        if not named:
            return None
        period = resolve_period(engine, question, as_of_date)
        if period.start <= "1970-01-01":
            return None
        check_coverage(context, period)
        in_period = lines[(lines["day"] >= period.start) & (lines["day"] <= period.end)]
        goods = in_period[in_period["order_valid"] & ~in_period["is_service_fee"] & (in_period["product"] != "")
                          & (in_period["category"].astype(str) == groups[named[0]])]
        if goods.empty:
            return None
        revenue = goods.groupby("product_key")["amount"].sum()
        best = sorted(revenue.index, key=lambda key: (-revenue[key], str(context.product_codes.get(key, key))))[0]
        return "string", context.product_names.get(best, best), CONFIDENCE, \
            f"§1/§3 mặt hàng doanh thu cao nhất nhóm {groups[named[0]]}"
    except PlanError as error:
        if error.reason == "outside_data":
            return ("unanswerable", None, 0.80, "§7 câu hỏi không trả lời được từ dữ liệu shop")
        return None
    except Exception:
        return None


def solve(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Planner hook: a §3/§5 ranking answer, or None to let the other paths try."""
    kind = family(question)
    if kind is None:
        return None
    try:
        context = build_sales_context(ws)
        if kind in ("main_supplier", "top_supplier_amount"):
            # The supplier question is about a period of receipts, not of sales.
            from datamate.engine.plan_context import Period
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
