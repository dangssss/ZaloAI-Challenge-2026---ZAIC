"""Lot stock and expiry measures (rulebook, pharmacy section).

* Stock of a lot at the end of day D = received up to D, minus base units sold
  from it on orders up to D that are not cancelled, plus units returned.
* Expiring in the next N days at today D: lots still in stock whose expiry is
  from D to D + N. Their capital is the remaining stock times the lot's own
  purchase price per base unit, not the average cost.
* Nearest-expiry lot of a product: among lots in stock and not expired at D,
  the earliest expiry.
* Listing items by expiry: earliest expiry of the item first, ties by code.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from datamate.engine.plan_context import PlanError, SalesContext, product_key
from datamate.question.normalizer import fold

LOT_MEASURES = {"expiring_stock_value", "nearest_expiry"}
EXPIRY_FILTERS = ("expiry_between", "expiry_within_days")
# Remaining stock below half a base unit is float noise from unit conversion.
HALF_UNIT = 0.5
_EXPIRY_WORDS = re.compile(r"han dung|han su dung|\bhsd\b|expiry|hansudung")


def expiry_recorded(ws: Any) -> Optional[bool]:
    """Whether the shop README mentions expiry dates at all; None without a README."""
    folder = getattr(ws, "dir_path", None)
    readme = Path(folder) / "README.md" if folder else None
    if readme is None or not readme.exists():
        return None
    return bool(_EXPIRY_WORDS.search(fold(readme.read_text(encoding="utf-8"))))


def _lot_costs(context: SalesContext) -> pd.Series:
    """Purchase price per base unit of each (receipt, lot)."""
    purchase = context.views.views.get("purchase")
    if purchase is None or not {"lot", "line_amount", "base_qty"} <= set(purchase.columns):
        return pd.Series(dtype=float)
    lines = purchase
    if "is_cancelled" in lines:
        lines = lines[~lines["is_cancelled"].fillna(False).astype(bool)]
    lines = lines[lines["base_qty"] > 0]
    keys = ["receipt_id", "lot"] if "receipt_id" in lines else ["lot"]
    grouped = lines.groupby(keys)[["line_amount", "base_qty"]].sum()
    return grouped["line_amount"] / grouped["base_qty"]


def lot_stock(context: SalesContext, day: str) -> pd.DataFrame:
    """Lots with stock left at the end of `day`: lot, product, expiry, remaining, unit_cost."""
    views = context.views.views
    lots, moves = views.get("lots"), views.get("stock_moves")
    if lots is None or moves is None or "expiry" not in lots:
        raise PlanError("lots_not_recorded")
    done = moves[(moves["date"].astype(str).str[:10] <= day) & ~moves["order_cancelled"]]
    remaining = done.groupby("lot")["qty"].sum()
    frame = lots[lots["receipt_date"].astype(str).str[:10] <= day].drop_duplicates("lot").set_index("lot")
    frame = frame.assign(remaining=remaining.reindex(frame.index).fillna(0.0))
    frame = frame[frame["remaining"] > HALF_UNIT]
    costs = _lot_costs(context)
    if costs.index.nlevels == 2 and "receipt_id" in frame:
        index = pd.MultiIndex.from_arrays([frame["receipt_id"], frame.index])
        frame["unit_cost"] = costs.reindex(index).to_numpy()
    else:
        frame["unit_cost"] = costs.reindex(frame.index).to_numpy()
    return frame.reset_index()


def in_window(stock: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Lots whose expiry falls from `start` to `end`."""
    return stock[(stock["expiry"] >= start) & (stock["expiry"] <= end)]


def expiring_value(stock: pd.DataFrame) -> float:
    if stock["unit_cost"].isna().any():
        raise PlanError("lot_cost_not_recorded")
    return float((stock["remaining"] * stock["unit_cost"]).sum())


def of_product(stock: pd.DataFrame, name: str) -> pd.DataFrame:
    return stock[stock["product"].map(product_key) == product_key(name)]


def nearest_expiry(stock: pd.DataFrame, day: str) -> str:
    """Earliest expiry among lots in stock and not expired at `day`."""
    live = stock[stock["expiry"] >= day]
    if live.empty:
        raise PlanError("no_lot_in_stock")
    return str(live["expiry"].min())


def items_by_expiry(stock: pd.DataFrame) -> list[str]:
    """Item names, earliest expiry first, ties by product code."""
    first = stock.groupby(["product_code", "product"], as_index=False)["expiry"].min()
    return first.sort_values(["expiry", "product_code"])["product"].tolist()
