"""Customer debt measures (rulebook §4) from order totals and the payments view.

* An order counts toward debt when it is not cancelled; a returned order still
  counts while money is owed. COD orders and marketplace orders are never debt.
* Debt of an order at the end of day X = order total (after order discount,
  with shipping) minus payments made up to the end of X; outstanding debt adds
  orders with debt > 0.
* Debt added in a period: credit orders placed in the period, the part not paid
  on the purchase day. Debt repaid: payments after the purchase day, dated in
  the period, of every credit order (earlier orders and returned ones included).
Shops without a payments view are not answered here.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from datamate.engine.plan_context import Period, PlanError, SalesContext

DEBT_MEASURES = {"debt_outstanding", "debtor_count", "debt_added", "debt_repaid", "debt_age_amount"}
CREDIT_CODES = ("debt", "ghi no", "no", "cong no")
NON_DEBT_CODES = ("cod", "thu ho")
MARKETPLACE_CODES = ("san", "tmdt", "shopee", "lazada", "tiki")
# Debt below half a dong is float noise from summing payments, not money owed.
HALF_DONG = 0.5


def _folded(series: pd.Series) -> pd.Series:
    from datamate.engine.plan_context import product_key
    return series.fillna("").astype(str).map(product_key)


def build_orders(context: SalesContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per order and the payments, cached on the context."""
    cached = getattr(context, "_debt_frames", None)
    if cached is not None:
        return cached
    payments = context.views.views.get("payments")
    if payments is None or not {"order_id", "amount", "paid_date"} <= set(payments.columns):
        raise PlanError("debt_payments_not_recorded")
    lines = context.lines
    orders = lines.groupby("order_id").agg(day=("day", "first"), customer_key=("customer_key", "first"),
                                           customer_name=("customer_name", "first"), payment=("payment", "first"),
                                           channel=("channel", "first"), cancelled=("order_cancelled", "first"))
    info = context.views.views.get("order_info")
    if info is not None and "order_due" in info and info["order_due"].notna().any():
        orders["total"] = info.set_index("order_id")["order_due"].reindex(orders.index)
    elif context.order_totals is not None and context.order_totals.notna().any():
        orders["total"] = context.order_totals.reindex(orders.index)
    else:
        raise PlanError("order_total_not_recorded")
    payment = _folded(orders["payment"])
    channel = _folded(orders["channel"])
    orders["credit"] = payment.map(lambda v: any(code in v for code in CREDIT_CODES))
    orders["eligible"] = (~orders["cancelled"] & ~payment.map(lambda v: any(code in v for code in NON_DEBT_CODES))
                          & ~channel.map(lambda v: any(code in v for code in MARKETPLACE_CODES)))
    paid = payments.assign(order_id=payments["order_id"].astype(str).str.strip())
    paid = paid[paid["order_id"].isin(orders.index)]
    context._debt_frames = (orders, paid)
    return orders, paid


def _remaining(orders: pd.DataFrame, paid: pd.DataFrame, day: str, known_from: Optional[str] = None) -> pd.Series:
    """Unpaid amount of each eligible order placed up to `day`, at the end of `day`.

    Debt read from notes is known at the end of the data only: an earlier day is §7."""
    if known_from and day < known_from:
        raise PlanError("debt_history_not_recorded")
    placed = orders[orders["eligible"] & (orders["day"] <= day)]
    paid_by_order = paid[paid["paid_date"] <= day].groupby("order_id")["amount"].sum()
    return placed["total"] - paid_by_order.reindex(placed.index, fill_value=0.0)


def debt_value(context: SalesContext, measure: str, period: Optional[Period], as_of_day: str,
               customer_keys: Optional[set] = None) -> float:
    """Value of one debt measure; customer_keys limits to some customers."""
    orders, paid = build_orders(context)
    if customer_keys is not None:
        orders = orders[orders["customer_key"].isin(customer_keys)]
    if measure == "debt_age_amount":
        raise PlanError("debt_age_needs_having")
    if measure in ("debt_outstanding", "debtor_count"):
        remaining = _remaining(orders, paid, as_of_day, context.views.meta.get("debt_known_from"))
        owing = remaining[remaining > HALF_DONG]
        if measure == "debt_outstanding":
            return float(owing.sum())
        return float(orders.loc[owing.index, "customer_key"].dropna().nunique())
    if period is None:
        raise PlanError("period_missing")
    credit = orders[orders["credit"] & ~orders["cancelled"]]
    if measure == "debt_added":
        placed = credit[(credit["day"] >= period.start) & (credit["day"] <= period.end)]
        same_day = paid.merge(placed[["day"]], left_on="order_id", right_index=True)
        paid_on_day = same_day[same_day["paid_date"] == same_day["day"]].groupby("order_id")["amount"].sum()
        return float((placed["total"] - paid_on_day.reindex(placed.index, fill_value=0.0)).clip(lower=0).sum())
    if measure == "debt_repaid":
        later = paid.merge(credit[["day"]], left_on="order_id", right_index=True)
        later = later[(later["paid_date"] > later["day"]) & (later["paid_date"] >= period.start)
                      & (later["paid_date"] <= period.end)]
        return float(later["amount"].sum())
    raise PlanError(f"measure_{measure}_unsupported")


def aged_debt(context: SalesContext, as_of_day: str, compare: Any, age_days: float) -> float:
    """Debt still owed on orders whose age (days since ordering, today = 0) passes `compare`."""
    orders, paid = build_orders(context)
    remaining = _remaining(orders, paid, as_of_day, context.views.meta.get("debt_known_from"))
    owing = remaining[remaining > HALF_DONG]
    ages = (pd.Timestamp(as_of_day) - pd.to_datetime(orders.loc[owing.index, "day"])).dt.days
    return float(owing[[compare(age, age_days) for age in ages]].sum())


def debt_by_customer(context: SalesContext, as_of_day: str) -> pd.Series:
    """Outstanding debt per customer at the end of `as_of_day` (walk-in orders have no row)."""
    orders, paid = build_orders(context)
    remaining = _remaining(orders, paid, as_of_day, context.views.meta.get("debt_known_from"))
    owing = remaining[remaining > HALF_DONG]
    keys = orders.loc[owing.index, "customer_key"]
    return owing[keys.notna()].groupby(keys[keys.notna()]).sum()
