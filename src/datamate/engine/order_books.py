"""Delivery and due-date books (sổ giao hàng, sổ hạn nợ), read from the question's words.

The parser has no measure for these books, so a question naming one is answered here.

* Delivery book: one line per item of a delivery trip, with the order id, the trip number
  of that order ("lượt / đợt giao"), the day delivered, the item and the quantity
  delivered (base unit). Orders "placed in month M" are the orders of the sales book
  dated in M; what was delivered "up to today" counts the lines delivered by the day asked.
  - orders of M delivered in N trips or more: orders with N distinct trip numbers;
  - quantity of an item carried for the orders of M: the sum of its delivered quantity.
* Due-date book: one line per credit order with the day it must be paid by. An order
  counts once it is placed by the day asked and is not cancelled. "Later than today"
  is strictly after the day asked; "in month M" is a due day within M.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import strip_accents
from datamate.engine.plan_context import Period, build_sales_context, product_key, resolve_period
from datamate.question.normalizer import fold

# "tới hôm nay", "tính đến hnay" ...: the cut-off is the day asked, not the period of the question
TODAY = re.compile(r"(?:(?:tính\s+)?(?:tới|đến|toi|den|hết|het)\s+)?(?:hôm\s+nay|hom\s+nay|hnay)", re.IGNORECASE)
MIN_ID_OVERLAP = 0.5


def _key(value: Any) -> str:
    return re.sub(r"\.0+$", "", str(value).strip())


def _described(readme: Any, frame: pd.DataFrame, pattern: str) -> Optional[str]:
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            if strip_accents(header) in frame and re.search(pattern, description.lower()):
                return strip_accents(header)
    return None


def _named(frame: pd.DataFrame, pattern: str) -> Optional[str]:
    return next((c for c in frame.columns if re.search(pattern, str(c))), None)


def _order_column(frame: pd.DataFrame, order_ids: set[str]) -> Optional[str]:
    """The column whose values are the sales book's order ids."""
    for column in frame.columns:
        if str(column).startswith("_"):
            continue
        values = frame[column].dropna().map(_key)
        if len(values) and values.isin(order_ids).mean() >= MIN_ID_OVERLAP:
            return column
    return None


def _orders(ws: Any) -> pd.DataFrame:
    lines = build_sales_context(ws).lines
    return lines.groupby(lines["order_id"].map(_key)).agg(day=("day", "first"), cancelled=("order_cancelled", "max"))


def _book(ws: Any, readme: Any, described: str, named: str) -> Optional[tuple[pd.DataFrame, str, str]]:
    """(table, order column, marked column) of the first table with the marked column."""
    orders = None
    for name, table in ws.tables.items():
        if name == "sales":
            continue
        marked = _described(readme, table, described) or _named(table, named)
        if marked is None:
            continue
        orders = _orders(ws) if orders is None else orders
        column = _order_column(table, set(orders.index))
        if column is not None:
            return table, column, marked
    return None


def asked_period(text: str, as_of: str, engine: Any) -> Optional[Period]:
    """Period the orders were placed in: the question's period once "tới hôm nay" is set aside."""
    rest = TODAY.sub(" ", text)
    if rest == text:
        return None
    try:
        period = resolve_period(engine, rest, as_of)
    except Exception:  # noqa: BLE001 - no period besides "today"
        return None
    return None if period.start == period.end == as_of else period


def _day(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce").dt.strftime("%Y-%m-%d")


def _deliveries(text: str, folded: str, as_of: str, ws: Any, readme: Any, engine: Any) -> Optional[tuple[str, Any]]:
    found = _book(ws, readme, r"đợt giao|lượt giao|chuyến giao", r"^(?:luot|dot|chuyen)_giao")
    if found is None:
        return None
    table, order_column, trip_column = found
    period = asked_period(text, as_of, engine)
    if period is None:
        return None
    orders = _orders(ws)
    placed = orders[(orders["day"] >= period.start) & (orders["day"] <= period.end)].index
    day_column = _described(readme, table, r"ngày giao") or _named(table, r"^(?:ngay|thoi_gian)_giao")
    if day_column is None:
        return None
    lines = table.assign(_id=table[order_column].map(_key), _day=_day(table[day_column]))
    lines = lines[lines["_id"].isin(placed) & (lines["_day"] <= as_of)]
    trips = re.search(r"\b(?:tu |it nhat )?(\d+) (?:dot|luot|chuyen)\b.*\btro len\b|\b(?:tu|it nhat) (\d+) (?:dot|luot|chuyen)\b",
                      folded)
    if trips and re.search(r"\b(?:bao nhieu|may) don\b", folded):
        least = int(trips.group(1) or trips.group(2))
        return "number", int((lines.groupby("_id")[trip_column].nunique() >= least).sum())
    item_column = _described(readme, table, r"tên hàng|hàng hóa|hàng hoá") or _named(table, r"^hang_hoa$|^ten_hang|^san_pham")
    qty_column = _described(readme, table, r"số lượng giao") or _named(table, r"^so_luong|^sl_")
    if item_column is None or qty_column is None or not re.search(r"\b(?:bao nhieu|may)\b", folded):
        return None
    asked = product_key(text)
    items = sorted({str(v) for v in table[item_column].dropna()}, key=len, reverse=True)
    item = next((name for name in items if product_key(name) and product_key(name) in asked), None)
    if item is None:
        return None
    chosen = lines[lines[item_column].map(product_key) == product_key(item)]
    return "number", int(pd.to_numeric(chosen[qty_column], errors="coerce").fillna(0).sum())


def _due_dates(text: str, folded: str, as_of: str, ws: Any, readme: Any, engine: Any) -> Optional[tuple[str, Any]]:
    if not re.search(r"\b(?:bao nhieu|may) don\b", folded):
        return None
    found = _book(ws, readme, r"hạn thanh toán|ngày phải trả|hạn trả", r"^ngay_phai_tra|^han_(?:thanh_toan|tra)")
    if found is None:
        return None
    table, order_column, due_column = found
    orders = _orders(ws)
    book = table.assign(_id=table[order_column].map(_key), _due=_day(table[due_column]))
    book = book[book["_id"].isin(orders.index)]
    placed = orders.loc[book["_id"]]
    book = book[((placed["day"] <= as_of) & ~placed["cancelled"].astype(bool)).to_numpy()]
    if re.search(r"\b(?:sau|muon hon|tre hon) (?:ngay )?hom nay\b|\bchua (?:toi|den) han\b", folded):
        return "number", int((book["_due"] > as_of).sum())
    period = asked_period(text, as_of, engine)
    if period is None:
        return None
    return "number", int(((book["_due"] >= period.start) & (book["_due"] <= period.end)).sum())


def order_book_answer(question: str, as_of: str, ws: Any, readme: Any, engine: Any) -> Optional[tuple[str, Any]]:
    """(answer type, value) for a delivery or due-date book question these rules cover, or None."""
    folded = fold(question)
    if re.search(r"\bngay phai tra\b|\bhan (?:thanh toan|tra no|tra)\b", folded) and \
            re.search(r"\bban chiu\b|\bban no\b|\bno\b|\bghi\b", folded):
        return _due_dates(question, folded, as_of, ws, readme, engine)
    if re.search(r"\bdat\b", folded) and re.search(r"\b(?:giao|cho di|cho)\b", folded) and \
            re.search(r"\bhom nay\b|\bhnay\b", folded):
        return _deliveries(question, folded, as_of, ws, readme, engine)
    return None
