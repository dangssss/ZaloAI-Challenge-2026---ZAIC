"""Execute a query plan (datamate/engine/query_plan.py) on one shop and format the answer.

execute_plan(question, plan, ws) -> (prediction, status). The prediction is a
submission row; status names the measure/operation used or why the plan was
not executed. Anything not implemented abstains instead of guessing.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Callable, Optional

import pandas as pd

from datamate.engine_core.output import OutputFormatter
from datamate.engine_core.temporal import TemporalEngine
from datamate.engine.cash import cash_received
from datamate.engine.catalog_attributes import catalog_answer
from datamate.engine.instalments import instalment_answer
from datamate.engine.order_books import order_book_answer
from datamate.engine.phone_shop import phone_answer
from datamate.engine.repair_shop import repair_answer
from datamate.ingest.shop_readme import load_shop_readme
from datamate.engine.debt import DEBT_MEASURES, aged_debt, debt_by_customer, debt_value
from datamate.ingest.canonical_views import name_key
from datamate.question.entity_linker import link, link_loose, link_value
from datamate.engine.lots import (
    EXPIRY_FILTERS, LOT_MEASURES, expiring_value, expiry_recorded, in_window, items_by_expiry, lot_stock,
    nearest_expiry, of_product,
)
from datamate.engine.plan_context import (
    Period, PlanError, SalesContext, build_sales_context, check_coverage, compare_period,
    customer_display, filter_mask, period_mask, product_key, resolve_day, resolve_name, resolve_period,
)
from datamate.question.normalizer import fold, fold_tokens, normalize_question, shop_vocabulary
from datamate.engine.query_plan import Filter, QueryPlan, validate_plan

SALES_MEASURES = {"revenue", "order_count", "cancelled_order_count", "cancel_rate", "avg_order_value",
                  "quantity", "order_presence", "customer_count", "gross_profit", "active_day_count"}
PURCHASE_MEASURES = {"purchase_amount", "purchase_receipt_count", "purchase_quantity", "avg_import_price"}
# Rulebook §7: these mean the data cannot answer, which is itself the answer.
UNANSWERABLE_REASONS = {"outside_data": "Kỳ hỏi nằm ngoài dữ liệu của shop",
                        "not_recorded": "Shop không ghi loại thông tin này"}


def not_answerable(reason: str) -> Optional[str]:
    """The §7 reason when an engine error means the shop does not record what is asked.

    Every "<what>_not_recorded" (cost, purchases, debt payments, lots, cash payments ...) is
    the same §7 case as "not_recorded"; they were abstains, and on train each was unanswerable.
    """
    if reason in UNANSWERABLE_REASONS:
        return UNANSWERABLE_REASONS[reason]
    return UNANSWERABLE_REASONS["not_recorded"] if reason.endswith("_not_recorded") else None
MONEY_MEASURES = {"revenue", "avg_order_value", "gross_profit", "net_profit", "purchase_amount", "avg_import_price"}
PERCENT_MEASURES = {"cancel_rate"}
GROUP_COLUMNS = {"day": "day", "hour": "hour", "month": "month", "weekday": "weekday",
                 "product": "product_key", "category": "category",
                 "customer": "customer_key", "customer_group": "customer_group", "staff": "staff",
                 "channel": "channel", "payment_method": "payment", "order": "order_id"}
COMPARISONS: dict[str, Callable[[float, float], bool]] = {
    ">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b, "==": lambda a, b: a == b,
}


def _round_half_up(value: float, places: int = 0) -> float:
    quantum = Decimal(1).scaleb(-places)
    return float(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def _finish(measure: str, value: Optional[float]) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    if measure in MONEY_MEASURES:
        return _round_half_up(value)
    if measure in PERCENT_MEASURES:
        return _round_half_up(value, 2)
    return float(value)


# ---- sales measures, per group or for the whole selection -----------------------------------

def _sales_by_group(measure: str, rows: pd.DataFrame, keys: pd.Series) -> pd.Series:
    """Measure of each group of `rows` (keys aligned with rows); empty groups are absent."""
    valid = rows["order_valid"]
    goods = valid & ~rows["is_service_fee"]
    if measure == "revenue":
        return rows.loc[valid, "amount"].groupby(keys[valid]).sum()
    if measure in ("order_count", "order_presence"):
        mask = goods if measure == "order_presence" else valid
        return rows.loc[mask, "order_id"].groupby(keys[mask]).nunique()
    if measure == "cancelled_order_count":
        mask = rows["order_cancelled"]
        return rows.loc[mask, "order_id"].groupby(keys[mask]).nunique()
    if measure == "cancel_rate":
        total = rows["order_id"].groupby(keys).nunique()
        cancelled = rows.loc[rows["order_cancelled"], "order_id"].groupby(keys[rows["order_cancelled"]]).nunique()
        return (cancelled.reindex(total.index, fill_value=0) / total * 100)
    if measure == "avg_order_value":
        revenue = rows.loc[valid, "amount"].groupby(keys[valid]).sum()
        orders = rows.loc[valid, "order_id"].groupby(keys[valid]).nunique()
        return revenue / orders
    if measure == "quantity":
        return rows.loc[goods, "base_qty"].groupby(keys[goods]).sum()
    if measure == "customer_count":
        mask = valid & rows["customer_key"].notna()
        return rows.loc[mask, "customer_key"].groupby(keys[mask]).nunique()
    if measure == "active_day_count":
        # §3 "nhiều ngày làm việc nhất" / "nhiều ngày có mua nhất": a day counts once
        # however many lines or orders it holds, and a cancelled-only day is not a day.
        return rows.loc[valid, "day"].groupby(keys[valid]).nunique()
    if measure == "gross_profit":
        # A cost column of zeros is no cost recorded (biz_122: 0 on every line), not free goods.
        if not (rows.loc[valid, "cost"].fillna(0.0) != 0).any():
            raise PlanError("cost_not_recorded")
        profit = rows["amount"] - rows["qty"] * rows["cost"].fillna(0.0)
        return profit[valid].groupby(keys[valid]).sum()
    raise PlanError(f"measure_{measure}_unsupported")


EXPENSE_TABLE = re.compile(r"chi\s*phi|chiphi|expense")
EXPENSE_AMOUNT = ("so_tien", "amount", "thanh_tien", "so_tien_chi", "tien_chi", "tien")
EXPENSE_DATE = ("ngay_chi", "ngay", "date", "thoi_gian", "ngay_ghi", "ngay_mua")


def expenses(ws: Any, period: Period) -> float:
    """Sum of the shop's expense ledger in the period (§5 "sổ chi phí"); §7 when there is none."""
    for name, table in getattr(ws, "tables", {}).items():
        if not EXPENSE_TABLE.search(fold(name.replace("_", " "))):
            continue
        amount = next((c for c in EXPENSE_AMOUNT if c in table.columns), None)
        day = next((c for c in EXPENSE_DATE if c in table.columns), None)
        if amount is None or day is None:
            continue
        text = table[day].astype(str).str[:10]
        parsed = pd.to_datetime(text, errors="coerce", format="%Y-%m-%d")  # ISO first: dayfirst reads 2025-01-05 as May
        if parsed.isna().mean() > 0.5:
            parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
        days = parsed.dt.strftime("%Y-%m-%d")
        inside = (days >= period.start) & (days <= period.end)
        return float(pd.to_numeric(table.loc[inside, amount], errors="coerce").fillna(0.0).sum())
    raise PlanError("expenses_not_recorded")


def _sales_value(measure: str, rows: pd.DataFrame) -> Optional[float]:
    if rows.empty:
        return 0.0 if measure not in ("avg_order_value", "cancel_rate") else None
    series = _sales_by_group(measure, rows, pd.Series("all", index=rows.index))
    return float(series.get("all", 0.0)) if len(series) else (0.0 if measure not in ("avg_order_value",) else None)


# ---- purchase measures (canonical purchase view) -------------------------------------------

def _purchase_rows(context: SalesContext, period: Period, filters: list[Any], plan: QueryPlan) -> pd.DataFrame:
    purchase = context.views.views.get("purchase")
    if purchase is None or "receipt_date" not in purchase:
        raise PlanError("purchase_not_recorded")
    rows = purchase[(purchase["receipt_date"] >= period.start) & (purchase["receipt_date"] <= period.end)
                    & ~purchase["is_cancelled"]]
    for item in filters:
        if item.field == "product" and "product" in rows:
            bought = list(purchase["product"].dropna().astype(str).unique())
            result = link_value(" ".join(fold_tokens(str(item.value))), bought)
            if result.name is None:
                result = link_loose(" ".join(fold_tokens(str(item.value))), bought)
            if result.name is None or result.ambiguous:
                raise PlanError("product_unresolved")
            rows = rows[rows["product"].map(product_key) == product_key(result.name)]
        elif item.field == "supplier" and "supplier" in rows:
            rows = rows[rows["supplier"].astype(str).map(product_key).str.contains(product_key(item.value), regex=False)]
        else:
            raise PlanError(f"purchase_filter_{item.field}_unsupported")
    unit = plan.params.get("per_unit") or plan.params.get("unit")
    if unit and "unit" in rows and rows["unit"].notna().any():
        rows = rows[rows["unit"].astype(str).map(product_key) == product_key(unit)]
    return rows


def _purchase_value(measure: str, rows: pd.DataFrame, by_line: bool) -> Optional[float]:
    """by_line: a product filter applies, so amounts come from lines, not whole receipts."""
    if measure == "purchase_amount":
        if by_line or "receipt_total" not in rows:
            totals = rows["line_amount"] if "line_amount" in rows else pd.Series([None])
        else:
            totals = rows.drop_duplicates("receipt_id")["receipt_total"]
        if totals.isna().any():
            raise PlanError("purchase_amount_missing")
        return float(totals.sum())
    if measure == "purchase_receipt_count":
        return float(rows["receipt_id"].nunique())
    if measure == "purchase_quantity":
        return float(rows["base_qty"].sum()) if "base_qty" in rows else None
    if measure == "avg_import_price":
        if not {"qty", "line_amount"} <= set(rows.columns):
            raise PlanError("not_recorded")  # the receipts give no quantity or line money (§7)
        if rows.empty or not rows["qty"].sum():
            return None
        return float(rows["line_amount"].sum() / rows["qty"].sum())
    raise PlanError(f"measure_{measure}_unsupported")


# ---- executor ---------------------------------------------------------------------------------

class PlanExecutor:
    """Executes validated plans against one shop's sales context."""

    def __init__(self, ws: Any, as_of_date: str, engine: TemporalEngine):
        self.ws = ws
        self.context = build_sales_context(ws)
        self.as_of_date = as_of_date
        self.engine = engine

    def period(self, span: Optional[dict[str, str]]) -> Period:
        if not span:
            raise PlanError("period_missing")
        return resolve_period(self.engine, span["text"], self.as_of_date)

    def mask(self, filters: list[Any]) -> pd.Series:
        mask = pd.Series(True, index=self.context.lines.index)
        for item in filters:
            mask &= filter_mask(self.context, item)
        return mask

    def value(self, measure: str, period: Optional[Period], filters: list[Any], plan: QueryPlan) -> Optional[float]:
        if period is None:
            raise PlanError("period_missing")
        check_coverage(self.context, period)
        if measure == "net_profit":
            # §5: gross profit of the period minus every line of the expense ledger in it.
            if filters:
                raise PlanError("net_profit_filters_unsupported")
            gross = self.value("gross_profit", period, filters, plan) or 0.0
            return _finish(measure, gross - expenses(self.ws, period))
        if measure in PURCHASE_MEASURES:
            rows = _purchase_rows(self.context, period, filters, plan)
            by_line = any(item.field == "product" for item in filters)
            return _finish(measure, _purchase_value(measure, rows, by_line))
        if measure not in SALES_MEASURES:
            raise PlanError(f"measure_{measure}_unsupported")
        rows = self.context.lines[period_mask(self.context, period) & self.mask(filters)]
        return _finish(measure, _sales_value(measure, rows))

    def by_group(self, plan: QueryPlan, period: Period) -> pd.Series:
        if plan.measure in PURCHASE_MEASURES and plan.group_by in ("supplier", "product"):
            # "tháng này nhập của nhà cung cấp nào nhiều tiền nhất": the receipts of the period by supplier / item
            check_coverage(self.context, period)
            rows = _purchase_rows(self.context, period, plan.filters, plan)
            if plan.group_by not in rows:
                raise PlanError(f"{plan.group_by}_not_recorded")
            rows = rows[rows[plan.group_by].fillna("").astype(str).str.strip() != ""]
            return pd.Series({key: _purchase_value(plan.measure, group, by_line=True)
                              for key, group in rows.groupby(plan.group_by)}, dtype=float).dropna()
        if plan.group_by not in GROUP_COLUMNS or plan.measure not in SALES_MEASURES:
            raise PlanError(f"group_{plan.group_by}_{plan.measure}_unsupported")
        check_coverage(self.context, period)
        rows = self.context.lines[period_mask(self.context, period) & self.mask(plan.filters)]
        column = GROUP_COLUMNS[plan.group_by]
        if plan.group_by == "product":
            rows = rows[~rows["is_service_fee"]]
        if plan.group_by == "hour":
            # §3 "giờ cao điểm" is the start of the busiest whole-hour bucket
            # (h to before h+1), so 14:35 falls in the 14 bucket.
            keys = rows["hour"].floordiv(1)
        else:
            keys = rows[column]
        rows, keys = rows[keys.notna() & (keys.astype(str) != "")], keys[keys.notna() & (keys.astype(str) != "")]
        return _sales_by_group(plan.measure, rows, keys)

    def label(self, group_by: str, key: Any) -> Any:
        if group_by == "product":
            return self.context.product_names.get(key, key)
        if group_by == "customer":
            return customer_display(self.context, key)
        if group_by == "hour":
            return int(key)
        return key

    def order(self, series: pd.Series, group_by: str, descending: bool) -> list[Any]:
        """Keys by value, ties by code (product code, customer code, date) ascending (§9)."""
        def code(key: Any) -> str:
            return self.context.product_codes.get(key, str(key)) if group_by == "product" else str(key)
        return sorted(series.index, key=lambda k: ((-series[k] if descending else series[k]), code(k)))


def _money(value: Any) -> Optional[float]:
    """A price written as a number or as text ("3.200đ", "97.500 đồng")."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    return float(digits) if digits else None


def _price_rise_day(executor: PlanExecutor, plan: QueryPlan, new_price: float) -> date:
    """§5: the first day the item sells at `new_price` after selling lower: that day's lines
    price it so, per base unit or per unit sold, and the day before with sales priced it lower."""
    if not plan.filters:
        raise PlanError("price_change_params_missing")
    lines = executor.context.lines
    rows = lines[executor.mask(plan.filters) & (lines["qty"] != 0) & (lines["base_qty"] != 0) & (lines["price"] > 0)]
    if rows.empty:
        raise PlanError("no_value")
    for price in (rows["price"] / (rows["base_qty"] / rows["qty"]), rows["price"]):
        daily = price.groupby(rows["day"]).median().sort_index()
        before = daily.shift(1)
        rises = daily.index[((daily - new_price).abs() < 0.5) & (before < new_price - 0.5)]
        if len(rises):
            return date.fromisoformat(rises[0])
    raise PlanError("price_rise_not_found")


def _price_change_effect(executor: PlanExecutor, plan: QueryPlan) -> float:
    """§5: % change of base-unit quantity, N days from the price change vs N days before.

    The change day is the one the question names, or, when it names only the new price,
    the first day the item sold at that price after selling lower.
    """
    day_span, window = plan.params.get("date"), plan.params.get("window_days")
    new_price = _money(plan.params.get("new_price"))
    if not isinstance(window, int) or window <= 0 or (new_price is None and not isinstance(day_span, dict)):
        raise PlanError("price_change_params_missing")
    if new_price is not None:
        change_day = _price_rise_day(executor, plan, new_price)
    else:
        change_day = date.fromisoformat(resolve_day(executor.engine, day_span["text"], executor.as_of_date))
    after = Period(change_day.isoformat(), (change_day + timedelta(days=window - 1)).isoformat())
    before = Period((change_day - timedelta(days=window)).isoformat(), (change_day - timedelta(days=1)).isoformat())
    sold_after = executor.value("quantity", after, plan.filters, plan)
    sold_before = executor.value("quantity", before, plan.filters, plan)
    if not sold_before:
        raise PlanError("change_from_zero")
    return _round_half_up((sold_after - sold_before) / sold_before * 100, 2)


def _unsold_item_count(executor: PlanExecutor, period: Period, plan: QueryPlan) -> int:
    """§5: products sold before the period (valid orders) and not sold in it."""
    check_coverage(executor.context, period)
    lines = executor.context.lines
    goods = lines[lines["order_valid"] & ~lines["is_service_fee"] & executor.mask(plan.filters)]
    before = set(goods.loc[goods["day"] < period.start, "product_key"])
    during = set(goods.loc[(goods["day"] >= period.start) & (goods["day"] <= period.end), "product_key"])
    return len(before - during)


def _as_of_day(executor: PlanExecutor, plan: QueryPlan) -> str:
    """'Đến hết ngày X' of a stock or debt question: the as_of span, else the period span, else today."""
    span = plan.as_of or (plan.periods[0] if plan.periods else None)
    if not span:
        return executor.as_of_date
    scope = executor.engine.resolve(span["text"], executor.as_of_date)
    day = str(scope.end_date or executor.as_of_date)
    return min(day, executor.as_of_date)


def _debt_answer(executor: PlanExecutor, plan: QueryPlan) -> tuple[str, Any]:
    """Debt measures (§4): totals, per-customer ranking and the customer debt table."""
    context = executor.context
    day = _as_of_day(executor, plan)
    if context.data_start and day < context.data_start:
        raise PlanError("outside_data")
    customer_filters = [f for f in plan.filters if f.field == "customer"]
    if len(customer_filters) != len(plan.filters):
        raise PlanError("debt_filter_unsupported")
    keys = None
    if customer_filters:
        keys = set(context.lines.loc[filter_mask(context, customer_filters[0]), "customer_key"].dropna())
    def one(measure: str) -> float:
        if measure in ("debt_added", "debt_repaid") and not plan.periods:
            raise PlanError("period_missing")
        period = executor.period(plan.periods[0]) if measure in ("debt_added", "debt_repaid") else None
        value = debt_value(context, measure, period, day, keys)
        return _round_half_up(value) if measure != "debtor_count" else value

    # "các đơn đặt quá 15 ngày còn nợ bao nhiêu": outstanding debt with an age condition is aged debt.
    if plan.operation == "value" and (plan.measure == "debt_age_amount"
                                      or (plan.measure == "debt_outstanding" and plan.having is not None)):
        if plan.having is None:
            raise PlanError("debt_age_needs_having")
        return "number", _round_half_up(aged_debt(context, day, COMPARISONS[plan.having.op], plan.having.value))
    if plan.operation == "value":
        return plan.answer_type, one(plan.measure)
    if plan.operation == "list_values" and plan.measures:
        # "nợ thêm bao nhiêu và trả được bao nhiêu": one value per measure, in question order.
        if not all(m in DEBT_MEASURES for m in plan.measures):
            raise PlanError("debt_list_measure_unsupported")
        return "list", [one(measure) for measure in plan.measures]
    if plan.measure != "debt_outstanding" or plan.group_by != "customer":
        raise PlanError(f"debt_{plan.operation}_unsupported")
    series = debt_by_customer(context, day).map(_round_half_up)
    if series.empty:
        raise PlanError("no_groups")
    ordered = sorted(series.index, key=lambda key: (-series[key], str(key)))
    if plan.operation == "argmax":
        return "string", customer_display(context, ordered[0])
    top = ordered[:plan.k] if plan.k else ordered
    if plan.operation == "top_k":
        return "list", [customer_display(context, key) for key in top]
    if plan.operation == "table":
        rows = [[customer_display(context, key), int(series[key])] for key in top]
        return "table", {"columns": ["khach_hang", "so_tien_no"], "rows": rows}
    raise PlanError(f"debt_{plan.operation}_unsupported")


def _lot_answer(executor: PlanExecutor, plan: QueryPlan) -> tuple[str, Any]:
    """Lot stock and expiry (pharmacy rules): capital, nearest expiry, counts and listings."""
    context = executor.context
    if context.views.views.get("lots") is None:
        if context.views.meta.get("readme_complete") or expiry_recorded(executor.ws) is False:
            raise PlanError("not_recorded")
        raise PlanError("lots_unsupported")
    day = _as_of_day(executor, plan)
    if plan.measure == "expiring_stock_value" and not any(item.field in EXPIRY_FILTERS for item in plan.filters):
        raise PlanError("expiry_window_missing")  # "lô hết hạn trong N ngày tới": a plan without the window
    stock = lot_stock(context, day)
    for item in plan.filters:
        if item.field == "expiry_between":
            window = executor.period({"text": str(item.value)})
            stock = in_window(stock, window.start, window.end)
        elif item.field == "expiry_within_days":
            end = date.fromisoformat(day) + timedelta(days=int(item.value))
            stock = in_window(stock, day, end.isoformat())
        elif item.field == "product":
            name = resolve_name(item.value, stock["product"].dropna().unique().tolist(), "product")
            stock = of_product(stock, name)
        else:
            raise PlanError(f"lot_filter_{item.field}_unsupported")
    if plan.operation == "count_groups":  # "có mấy lô / mấy mặt hàng sắp hết hạn"
        column = "lot" if plan.group_by == "lot" else "product_code"
        return "number", int(stock[column].nunique())
    if plan.measure == "nearest_expiry":
        return "date", nearest_expiry(stock, day)
    if plan.measure == "expiring_stock_value":
        return "number", expiring_value(stock)
    if plan.operation == "list_items":
        return "list", items_by_expiry(stock)
    raise PlanError(f"lot_{plan.operation}_unsupported")


def _stock_on_day(executor: PlanExecutor, plan: QueryPlan) -> int:
    """Base-unit stock of one item at the end of the asked day (§5)."""
    return int(_round_half_up(_stock_item(executor, plan)[1]))


def _stock_split(executor: PlanExecutor, plan: QueryPlan) -> list[int]:
    """"Mấy hộp chẵn, mấy viên lẻ" (§2): [full packs, base units left] of one item at the end of the day.

    Answered only when the item has one pack unit; with several, the pack asked is not
    in the plan, so the engine does not guess.
    """
    name, stock = _stock_item(executor, plan)
    factors = [f for (product, _), f in executor.context.views.unit_factors.items() if product == name_key(name)]
    if len(factors) != 1 or not factors[0]:
        raise PlanError("stock_pack_unknown")
    return [int(stock // factors[0]), int(_round_half_up(stock % factors[0]))]


def _stock_item(executor: PlanExecutor, plan: QueryPlan) -> tuple[str, float]:
    """(item name, base-unit stock at the end of the asked day) of the plan's one item."""
    views = executor.context.views
    products = [f for f in plan.filters if f.field == "product"]
    if len(products) != 1 or len(plan.filters) != 1:
        raise PlanError("stock_needs_one_product")
    names = views.stock_products()
    if not names:
        raise PlanError("not_recorded" if views.meta.get("readme_complete") else "stock_unsupported")
    name = resolve_name(products[0].value, names, "product")
    stock = views.stock_at(name, _as_of_day(executor, plan))
    if stock is None:
        raise PlanError("stock_unknown_for_day")
    return name, stock


def _unit_price_on_day(executor: PlanExecutor, plan: QueryPlan) -> float:
    """§5: the price of one base unit on the item's sales lines of day D, before line
    discount, cancelled and returned orders included; the most common one if several."""
    if not plan.periods or not any(f.field == "product" for f in plan.filters):
        raise PlanError("unit_price_needs_day_and_product")
    period = executor.period(plan.periods[0])
    if period.start != period.end:
        raise PlanError("unit_price_needs_one_day")
    lines = executor.context.lines
    rows = lines[executor.mask(plan.filters) & (lines["day"] == period.start)
                 & (lines["qty"] != 0) & (lines["base_qty"] != 0) & (lines["price"] > 0)]
    if rows.empty:
        raise PlanError("no_value")
    per_base = (rows["price"] / (rows["base_qty"] / rows["qty"])).round(2)
    return _round_half_up(float(per_base.mode().min()))


def _cash_received(executor: PlanExecutor, plan: QueryPlan) -> int:
    """Cash taken in the period, by payment time, debt repayments included (engine/cash.py)."""
    if not plan.periods:
        raise PlanError("period_missing")
    shifts = [f.value for f in plan.filters if f.field == "shift"]
    if any(f.field not in ("shift", "payment_method") for f in plan.filters):
        raise PlanError("cash_filters_unsupported")
    return cash_received(executor.context, executor.period(plan.periods[0]), shifts[0] if shifts else None)


def _stock_value(executor: PlanExecutor, plan: QueryPlan) -> int:
    """§5: stock at the end of the asked day of every item still in stock x its catalog cost
    per base unit. Names that differ only in spacing or accents are one item."""
    if plan.filters:
        raise PlanError("stock_value_filters_unsupported")
    views = executor.context.views
    names, catalog = views.stock_products(), views.views.get("catalog")
    if not names or catalog is None or "cost" not in catalog:
        raise PlanError("not_recorded" if views.meta.get("readme_complete") else "stock_unsupported")
    def key(name: Any) -> str:
        return product_key(name).replace(" ", "")
    costs = dict(zip(catalog["product"].map(key), pd.to_numeric(catalog["cost"], errors="coerce")))
    day, total, seen = _as_of_day(executor, plan), 0.0, set()
    for name in names:
        if key(name) in seen:
            continue
        seen.add(key(name))
        stock = views.stock_at(name, day)
        if stock is None or stock <= 0:
            continue
        cost = costs.get(key(name))
        if cost is None or pd.isna(cost):
            raise PlanError("stock_cost_unknown")
        total += stock * float(cost)
    return int(_round_half_up(total))


def _period_days(period: Period) -> list[date]:
    start, end = date.fromisoformat(period.start), date.fromisoformat(period.end)
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def _weekday_numbers(filters: list[Any]) -> set[int]:
    """Vietnamese weekday numbers in a plan filter; thứ 2 = 2 ... thứ 7 = 7, chủ nhật = 8."""
    for item in filters:
        if getattr(item, "field", None) == "weekday":
            words = fold(str(item.value)).split()
            if {"chu", "nhat"} & set(words) or "cn" in words:
                return {8}
            if "cuoi" in words or "tuan" in words and "cuoi" in words:
                return {7, 8}
            numbers = {int(word) for word in words if word.isdigit() and 2 <= int(word) <= 8}
            if numbers:
                return numbers
    raise PlanError("weekday_missing")


def _apply_having(executor: PlanExecutor, plan: QueryPlan, period: Period, series: pd.Series) -> pd.Series:
    """Keep the groups whose *other* measure satisfies the threshold ("khách từ 3 đơn").

    The threshold measure differs from the ranking measure ("Khách sộp nhất" ranks by
    average order value among customers with >= 3 orders), so it is computed separately
    over the same groups and aligned by key.
    """
    having = plan.having
    if having.measure is None or having.measure == plan.measure:
        counts = series
    else:
        counts = executor.by_group(replace(plan, measure=having.measure, having=None), period)
    keep = counts.reindex(series.index).fillna(0.0).map(lambda v: COMPARISONS[having.op](float(v), having.value))
    kept = series[keep]
    if kept.empty:
        raise PlanError("no_groups_after_having")
    return kept


def _operate(executor: PlanExecutor, plan: QueryPlan) -> tuple[str, Any]:
    operation, measure = plan.operation, plan.measure
    if measure == "price_change_effect":
        return "percent", _price_change_effect(executor, plan)
    if measure in LOT_MEASURES or plan.group_by == "lot" or any(f.field in EXPIRY_FILTERS for f in plan.filters):
        return _lot_answer(executor, plan)
    if measure == "stock_quantity" and operation == "value":
        return "number", _stock_on_day(executor, plan)
    if measure == "stock_quantity" and operation == "list_values":
        return "list", _stock_split(executor, plan)
    if measure == "stock_value" and operation == "value":
        return "number", _stock_value(executor, plan)
    if measure == "unit_price_on_day" and operation == "value":
        return "number", _unit_price_on_day(executor, plan)
    if measure == "cash_received" and operation == "value":
        return "number", _cash_received(executor, plan)
    if measure in DEBT_MEASURES:
        return _debt_answer(executor, plan)
    periods = [executor.period(span) for span in plan.periods]
    main = periods[0] if periods else None
    if operation == "value":
        if main is None:
            raise PlanError("period_missing")
        if measure == "unsold_item_count":
            return "number", _unsold_item_count(executor, main, plan)
        return plan.answer_type, executor.value(measure, main, plan.filters, plan)
    if operation == "share":
        whole = executor.value(measure, main, plan.filters, plan)
        part = executor.value(measure, main, plan.filters + plan.part_filters, plan)
        if not whole:
            raise PlanError("share_of_zero")
        return "percent", _round_half_up(part / whole * 100, 2)
    if operation in ("change_pct", "difference"):
        kind = plan.compare["kind"]
        current = executor.value(measure, main, plan.filters, plan)
        if kind == "other_measure":
            other = executor.value(plan.compare["measure"], main, plan.filters, plan)
        elif kind == "other_filters":
            overridden = {item["field"] for item in plan.compare.get("filters", [])}
            other_filters = [f for f in plan.filters if f.field not in overridden] + [
                Filter(item["field"], item["value"], bool(item.get("negate", False))) for item in plan.compare.get("filters", [])]
            other = executor.value(measure, main, other_filters, plan)
        elif kind == "explicit_period":
            other = executor.value(measure, executor.period(plan.compare["period"]), plan.filters, plan)
        else:
            other = executor.value(measure, compare_period(main, kind), plan.filters, plan)
        if current is None or other is None:
            raise PlanError("missing_value")
        if operation == "difference":
            return plan.answer_type, current - other
        if not other:
            raise PlanError("change_from_zero")
        return "percent", _round_half_up((current - other) / other * 100, 2)
    if operation == "average_per_group":
        # §2 "trung bình mỗi ngày thứ X của kỳ": divide by the number of that weekday
        # in the period, including days with no order at all — so the divisor is the
        # calendar, never the count of days that happen to have a sale.
        if plan.group_by not in ("weekday", "day", "hour"):
            raise PlanError(f"average_per_group_{plan.group_by}_unsupported")
        total = executor.value(measure, main, plan.filters, plan) or 0.0
        days = _period_days(main)
        if plan.group_by == "weekday":
            wanted = _weekday_numbers(plan.filters)
            divisor = sum(1 for day in days if day.isoweekday() + 1 in wanted)
        elif plan.group_by == "day":
            divisor = len(days)
        else:
            divisor = 24 * len(days)
        if not divisor:
            raise PlanError("no_groups")
        return plan.answer_type, _round_half_up(total / divisor, 0 if measure in MONEY_MEASURES else 2)
    if operation in ("argmax", "argmin", "top_k"):
        series = executor.by_group(plan, main)
        if plan.having is not None:
            # "Khách sộp nhất" only considers customers with at least 3 orders (§3),
            # so the threshold removes groups before the ranking, not after it.
            series = _apply_having(executor, plan, main, series)
        if plan.measure in MONEY_MEASURES:
            series = series.map(_round_half_up)
        if series.empty:
            raise PlanError("no_groups")
        ordered = executor.order(series, plan.group_by, descending=operation != "argmin")
        if operation == "top_k":
            return "list", [executor.label(plan.group_by, key) for key in ordered[:plan.k]]
        best = executor.label(plan.group_by, ordered[0])
        return plan.answer_type, best
    if operation in ("count_groups", "share_of_groups"):
        series = executor.by_group(plan, main)
        having = plan.having
        if having.measure and having.measure != plan.measure:
            raise PlanError("having_other_measure_unsupported")
        passing = int(sum(COMPARISONS[having.op](float(v), having.value) for v in series))
        if operation == "count_groups":
            return "number", passing
        universe = len(series)
        if not universe:
            raise PlanError("no_groups")
        return "percent", _round_half_up(passing / universe * 100, 2)
    if operation == "list_values":
        if plan.series:
            return "list", [executor.value(measure, main, plan.filters + list(group), plan) for group in plan.series]
        if plan.group_by in ("month", "day") and len(periods) == 1:
            return "list", [executor.value(measure, part, plan.filters, plan) for part in _split(main, plan.group_by)]
        return "list", [executor.value(measure, period, plan.filters, plan) for period in periods]
    if operation == "is_increasing":
        values = [executor.value(measure, period, plan.filters, plan) for period in periods]
        if len(values) < 2 or any(v is None for v in values):
            raise PlanError("not_enough_periods")
        return "boolean", all(b > a for a, b in zip(values, values[1:]))
    raise PlanError(f"operation_{operation}_unsupported")


def _split(period: Period, unit: str) -> list[Period]:
    """Calendar months or days of a period, in order (each answer of "mỗi tháng ...")."""
    start, end = date.fromisoformat(period.start), date.fromisoformat(period.end)
    parts, current = [], start
    while current <= end:
        if unit == "day":
            last = current
        else:
            following = (current.replace(day=1) + timedelta(days=32)).replace(day=1)
            last = min(end, following - timedelta(days=1))
        parts.append(Period(current.isoformat(), last.isoformat()))
        current = last + timedelta(days=1)
    return parts


def _repair(plan: QueryPlan) -> QueryPlan:
    """Undo two common parser slips that keep the plan's meaning.

    * A "size" that is not M/L/S is the rest of the product name ("Thép D10" + "cây 11.7m").
    * Counting customers grouped by customer with a threshold means a per-customer order count.
    """
    products = [f for f in plan.filters if f.field == "product"]
    sizes = [f for f in plan.filters if f.field == "size" and fold(str(f.value)).strip(" ()") not in ("m", "l", "s")]
    if len(products) == 1 and len(sizes) == 1:
        products[0].value = f"{products[0].value} {sizes[0].value}"
        plan.filters = [f for f in plan.filters if f is not sizes[0]]
    if plan.measure == "customer_count" and plan.group_by == "customer" and plan.having is not None:
        plan.measure = "order_count"
    return plan


# Words of the repair-shop rules (§6 sửa xe); the shop must also be one (engine/repair_shop.py).
# Broad on purpose: repair_answer answers only a shop whose README describes repair tickets.
REPAIR_WORDS = (r"\bphieu\b", r"\bluot xe\b", r"\bbao hanh\b", r"\bhoa hong\b", r"\bxe\b", r"\btho\b", r"\bsua\b",
                r"\bchiec\b")


PHONE_WORDS = re.compile("|".join(chr(92) + "b" + w + chr(92) + "b" for w in (
    "may cu", "khach phai tra", "phai tra", "bao hanh", "dong may", "may moi", "phu kien", "dien thoai", "chiec", "may")))
# Words of the brand / size and fee-line rules (engine/catalog_attributes.py).
CATALOG_WORDS = re.compile(r"\bsize\b|\bso \d\b|\bhang\b|\bchiem\b|%|\bphan tram\b|\bphi (?:ship|giao|van chuyen)\b|\bship\b|\bvoucher\b|\bdiem\b")


_AGE_RANGE = re.compile(r"(\d+)\s*(?:-|–|—|den|toi)\s*(\d+)")
_AGE_ABOVE = re.compile(r"(?:tren|qua|hon|lon hon)\s+(\d+)")
_AGE_FROM = re.compile(r"tu\s+(\d+)\s+(?:ngay\s+)?tro len")


def age_buckets(question: str) -> list:
    """Age groups a debt question lists, in its order ("0–7, 8–15 và trên 15 ngày"), as tests on the age
    in days; [] unless it asks debt by age (tuổi nợ) with two groups or more."""
    text = fold(question)
    if not re.search(r"(?<![a-z])tuoi no(?![a-z])", text):
        return []
    found = []
    for match in _AGE_RANGE.finditer(text):
        low, high = int(match.group(1)), int(match.group(2))
        found.append((match.start(), lambda age, _, lo=low, hi=high: lo <= age <= hi))
    for match in _AGE_ABOVE.finditer(text):
        n = int(match.group(1))
        found.append((match.start(), lambda age, _, n=n: age > n))
    for match in _AGE_FROM.finditer(text):
        n = int(match.group(1))
        found.append((match.start(), lambda age, _, n=n: age >= n))
    found.sort(key=lambda item: item[0])
    return [test for _, test in found] if len(found) >= 2 else []


def _readme(ws: Any) -> Any:
    """The shop's README, or None for a workspace read from no folder."""
    return load_shop_readme(ws.dir_path) if getattr(ws, "dir_path", None) else None


WORD_RULES = ("instalments", "repair_shop", "phone_shop", "catalog_attributes")


def word_rule_answer(question: dict[str, Any], ws: Any,
                     engine: Optional[TemporalEngine] = None) -> Optional[tuple[dict[str, Any], str]]:
    """(prediction, rule) when a rule read from the question's words answers it, else None.

    These rules cover what no plan can say (an industry's own records: instalments, repair
    tickets, trade-ins, a product list's brand and size, fee lines), so they come before the
    plan, and a plan the parser could not write does not stop them.
    """
    qid = question["id"]
    # The rules read the normalised question ("nhìu ... nhứt" -> "nhiều ... nhất").
    text = normalize_question(question.get("question", ""), protected=shop_vocabulary(ws)).text
    folded, as_of, engine = fold(text), question["as_of_date"], engine or TemporalEngine()
    if "góp" in text.lower() or " gop" in folded:
        # Instalment periods, overdue instalments (§6 phones).
        executor = PlanExecutor(ws, as_of, engine)
        found = instalment_answer(text, executor.as_of_date, executor.context.views)
        if found is not None:
            return OutputFormatter.format(qid, found[0], found[1]), "instalments"
    if any(re.search(pattern, folded) for pattern in REPAIR_WORDS):
        # Repair tickets (§6 sửa xe): warranty, jobs, weekday averages, commission ...
        found = repair_answer(text, as_of, ws, _readme(ws), engine)
        if found is not None:
            return OutputFormatter.format(qid, found[0], found[1]), "repair_shop"
    if PHONE_WORDS.search(folded):
        # Trade-ins, what the customer pays, phones, model lines, warranty (§6 phones).
        found = phone_answer(text, as_of, ws, _readme(ws), engine)
        if found is not None and found[1] is not None:
            return OutputFormatter.format(qid, found[0], found[1]), "phone_shop"
    found = order_book_answer(text, as_of, ws, _readme(ws), engine)
    if found is not None and found[1] is not None:
        # Delivery trips and due dates of credit orders (sổ giao hàng, sổ hạn nợ).
        return OutputFormatter.format(qid, found[0], found[1]), "order_books"
    if CATALOG_WORDS.search(folded):
        # Brand / size of the product list, fee lines (ship, voucher, points).
        found = catalog_answer(text, as_of, ws, _readme(ws), engine)
        if found is not None and found[1] is not None:
            return OutputFormatter.format(qid, found[0], found[1]), "catalog_attributes"
    return None


def execute_plan(question: dict[str, Any], raw_plan: Optional[dict[str, Any]], ws: Any,
                 engine: Optional[TemporalEngine] = None) -> tuple[dict[str, Any], str]:
    """Answer one question from its plan; abstains with a reason when it cannot."""
    qid = question["id"]
    ruled = word_rule_answer(question, ws, engine)
    if ruled is not None:
        return ruled
    question = {**question, "question": normalize_question(question.get("question", ""), protected=shop_vocabulary(ws)).text}
    buckets = age_buckets(question.get("question", ""))
    if buckets and any(measure in str(raw_plan) for measure in DEBT_MEASURES):
        # "nợ chia theo tuổi nợ 0–7, 8–15, trên 15 ngày": one amount per age group (§4), however
        # the parser shaped the plan (a list, a share by group, a table ...).
        executor = PlanExecutor(ws, question["as_of_date"], engine or TemporalEngine())
        try:
            amounts = [_round_half_up(aged_debt(executor.context, executor.as_of_date, test, 0)) for test in buckets]
        except PlanError as error:
            reason = not_answerable(error.reason)
            return (OutputFormatter.format(qid, "unanswerable", None, reason) if reason
                    else OutputFormatter.format(qid, "abstain", None)), error.reason
        return OutputFormatter.format(qid, "list", amounts), "debt_age_groups"
    plan, errors = validate_plan(raw_plan)
    if plan is None:
        return OutputFormatter.format(qid, "abstain", None), "invalid_plan"
    if not plan.answerable:
        return OutputFormatter.format(qid, "unanswerable", None), "unanswerable_plan"
    plan = _repair(plan)
    executor = PlanExecutor(ws, question["as_of_date"], engine or TemporalEngine())
    try:
        answer_type, value = _operate(executor, plan)
    except PlanError as error:
        if not_answerable(error.reason):
            return OutputFormatter.format(qid, "unanswerable", None, not_answerable(error.reason)), error.reason
        return OutputFormatter.format(qid, "abstain", None), error.reason
    if value is None:
        return OutputFormatter.format(qid, "abstain", None), "no_value"
    return OutputFormatter.format(qid, answer_type, value), f"{plan.operation}:{plan.measure}"
