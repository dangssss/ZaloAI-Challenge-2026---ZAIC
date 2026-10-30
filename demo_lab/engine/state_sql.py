"""Debt and stock as SQL on the DuckDB views (rulebook §4, §5).

The rulebook path computes these with pandas (debt.py, canonical_views.stock_at).
Here the same rules are written as SQL over the views the semantic layer
registers, so the DPC check can recompute a debt or stock answer on DuckDB:

    debt_orders    one row per order: order_date, customer_key, total, credit, eligible, cancelled
    payments       one row per payment: order_id, amount, paid_date
    stock_snapshot README stock count of the last data day (product_key, stock_base_qty)
    stock_ledger   POS stock card (product_key, date, seq, balance)
    stock_moves    lot movements (product_key, date, qty, order_cancelled)
"""

from __future__ import annotations

from typing import Any, Optional

from demo_lab.engine.debt import HALF_DONG
from demo_lab.engine.plan_context import Period, PlanError

DEBT_SQL_METRICS = {"debt_outstanding", "debtor_count", "debt_added", "debt_repaid"}

# Unpaid amount of each eligible order placed up to the day, at the end of the day (§4).
_REMAINING = """
WITH paid AS (SELECT order_id, SUM(amount) AS paid FROM payments WHERE paid_date <= ? GROUP BY 1)
SELECT d.order_id, d.customer_key, d.total - COALESCE(p.paid, 0) AS remaining
FROM debt_orders d LEFT JOIN paid p ON p.order_id = d.order_id
WHERE d.eligible AND d.order_date <= ?{customers}
"""
_ADDED = """
WITH placed AS (SELECT * FROM debt_orders WHERE credit AND NOT cancelled AND order_date BETWEEN ? AND ?{customers}),
     same_day AS (SELECT p.order_id, SUM(p.amount) AS paid FROM payments p JOIN placed d
                  ON p.order_id = d.order_id AND p.paid_date = d.order_date GROUP BY 1)
SELECT SUM(GREATEST(d.total - COALESCE(s.paid, 0), 0)) AS v FROM placed d LEFT JOIN same_day s ON s.order_id = d.order_id
"""
_REPAID = """
SELECT SUM(p.amount) AS v FROM payments p
JOIN debt_orders d ON p.order_id = d.order_id AND d.credit AND NOT d.cancelled
WHERE p.paid_date > d.order_date AND p.paid_date BETWEEN ? AND ?{customers}
"""


def _customers(keys: Optional[set]) -> tuple[str, list[Any]]:
    if keys is None:
        return "", []
    keys = sorted(keys)
    if not keys:
        return " AND FALSE", []
    return f" AND d.customer_key IN ({', '.join('?' * len(keys))})", list(keys)


def debt_value(layer: Any, metric: str, period: Optional[Period], day: str,
               customer_keys: Optional[set] = None) -> float:
    if "debt_orders" not in layer.state_views:
        raise PlanError("debt_payments_not_recorded")
    where, keys = _customers(customer_keys)
    if metric in ("debt_outstanding", "debtor_count"):
        sql = f"SELECT {'SUM(remaining)' if metric == 'debt_outstanding' else 'COUNT(DISTINCT customer_key)'} AS v " \
              f"FROM ({_REMAINING.format(customers=where)}) WHERE remaining > ?"
        value = layer.query(sql, [day, day, *keys, HALF_DONG])["v"].iloc[0]
    elif metric in ("debt_added", "debt_repaid"):
        if period is None:
            raise PlanError("period_missing")
        sql = (_ADDED if metric == "debt_added" else _REPAID).format(customers=where)
        value = layer.query(sql, [period.start, period.end, *keys])["v"].iloc[0]
    else:
        raise PlanError(f"metric_{metric}_not_in_sql")
    return 0.0 if value is None or value != value else float(value)


def stock_at(layer: Any, product_key: str, day: str) -> Optional[float]:
    """Base-unit stock of one item at the end of `day`, or None when no view knows it (§5)."""
    views, data_end = layer.state_views, layer.context.data_end
    if "stock_snapshot" in views and day == data_end:
        frame = layer.query("SELECT COUNT(*) AS n, SUM(stock_base_qty) AS v FROM stock_snapshot WHERE product_key = ?",
                            [product_key])
        if frame["n"].iloc[0]:
            return float(frame["v"].iloc[0])
    if "stock_ledger" in views:
        frame = layer.query("SELECT balance FROM stock_ledger WHERE product_key = ? AND date <= ? "
                            "ORDER BY date DESC, seq DESC LIMIT 1", [product_key, day])
        return None if frame.empty else float(frame["balance"].iloc[0])
    if "stock_moves" in views:
        frame = layer.query("SELECT COUNT(*) AS n, SUM(qty) AS v FROM stock_moves "
                            "WHERE product_key = ? AND date <= ? AND NOT order_cancelled", [product_key, day])
        return float(frame["v"].iloc[0]) if frame["n"].iloc[0] else None
    return None
