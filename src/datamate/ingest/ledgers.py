"""Payments of credit orders from books other than a payment list (rulebook §4, phones §6).

The debt engine (engine/debt.py) needs, per order, what the customer owes for it and
every payment with its date. Many shops keep a payment list; others write debt in
their own books, and debt questions were answered "not recorded" by mistake:

* an instalment book: per order the price, the down payment on the purchase day, the
  number of periods, the amount and due day of each period, and every instalment paid
  with its date ("Sổ góp"); instalment orders are credit orders (§6 phones);
* a debt book: per order the debt left after paying at purchase, then each later
  payment with its date, the order referred to by its number in the sales book
  ("Sổ nợ", notes "STT 34");
* notes on the sales lines that say what a credit order still owes at the end of the
  data ("khách đưa trước 87k, còn thiếu 73 nghìn", "nợ, đã trả đủ"); the book has no
  payment dates, so only the debt at the end of the data is known.

`ledgers(ws, sales)` returns (payments, order_due, instalments, known_from) when the
shop has such a book: other orders count as paid in full on their purchase day, and
`known_from` is the first day the debt is known (the data's end for notes), else None.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import parse_numeric
from datamate.question.normalizer import fold

INSTALMENT_COLUMNS = {"tra_truoc", "so_ky"}
DEBT_BOOK_COLUMNS = {"da_tra", "ngay_tra"}
ORDER_REF = re.compile(r"(?:stt|so thu tu|don so|ma don)\s*[:#]?\s*(\w+)")
ORDER_DUE = r"khách (?:cần |phải )?trả cho cả đơn|số tiền khách trả cho cả đơn|tổng tiền (?:của )?(?:cả )?đơn|tổng thanh toán"
NOTE_DEBT = r"còn thiếu|ghi nợ|ghi sổ"
_AMOUNT = r"(\d[\d.,]*\s*(?:tr\d*|triệu|trieu|k|nghìn|nghin|ngàn|ngan|đ|d|đồng|dong)?(?:\s*\d+)?)"


def _day(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return None
    if isinstance(value, (int, float)):
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(value))).strftime("%Y-%m-%d")
    text = str(value).strip()
    day = pd.to_datetime(text[:10], format="%Y-%m-%d", errors="coerce")
    if pd.isna(day):
        day = pd.to_datetime(text, dayfirst=True, errors="coerce")
    return None if pd.isna(day) else day.strftime("%Y-%m-%d")


def _day_of_month(value: Any) -> Optional[int]:
    """A due day (1-31). engine_core.ingestion reads a column named "... (ngày)" as dates and turns the
    number 3 into "2025-00-03"; the day is then the last part."""
    number = pd.to_numeric(value, errors="coerce")
    if pd.notna(number):
        return int(number)
    match = re.search(r"-(\d{1,2})(?:\s|$|T)", str(value))
    return int(match.group(1)) if match else None


def _money(value: Any) -> float:
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return 0.0
    text = re.sub(r"\s*(nghìn|nghin|ngàn|ngan)\b", "k", str(value).strip().lower())
    return float(parse_numeric(text))


def _orders(sales: pd.DataFrame, readme: Any) -> pd.DataFrame:
    """One row per sales order: purchase day and what the customer owes for it."""
    orders = sales.groupby(sales["_order_id"].astype(str).str.strip()).agg(day=("_order_date", "first"))
    orders["day"] = pd.to_datetime(orders["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    due_column = _described_column(readme, sales, ORDER_DUE)
    if due_column is not None:
        due = sales[due_column].map(_money).groupby(sales["_order_id"].astype(str).str.strip()).first()
    elif "_order_total" in sales:
        due = pd.to_numeric(sales["_order_total"], errors="coerce").groupby(sales["_order_id"].astype(str).str.strip()).first()
    else:
        due = pd.to_numeric(sales["_amount"], errors="coerce").groupby(sales["_order_id"].astype(str).str.strip()).sum()
    orders["due"] = due.reindex(orders.index).fillna(0.0)
    return orders


def _described_column(readme: Any, frame: pd.DataFrame, pattern: str) -> Optional[str]:
    from datamate.engine_core.ingestion import strip_accents
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            column = strip_accents(header)
            if column in frame and re.search(pattern, description.lower()):
                return column
    return None


def _find(tables: dict[str, pd.DataFrame], needed: set[str]) -> Optional[pd.DataFrame]:
    for name, table in tables.items():
        if name != "sales" and needed <= set(map(str, table.columns)):
            return table
    return None


def _column(table: pd.DataFrame, pattern: str) -> Optional[str]:
    return next((c for c in table.columns if re.search(pattern, str(c))), None)


def _instalments(table: pd.DataFrame, orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(instalment plans, their payments) from an instalment book."""
    ref = _column(table, r"^stt$|^so_thu_tu|^ma_don")
    start = _column(table, r"^ngay$|^ngay_mua")
    price, down = _column(table, r"^gia$|^gia_ban|^tong"), _column(table, r"^tra_truoc")
    periods, per = _column(table, r"^so_ky"), _column(table, r"^gop.*thang|^gop_moi|^tien_gop")
    due_day, paid_on, paid = _column(table, r"^han_gop"), _column(table, r"^ngay_gop"), _column(table, r"^da_gop")
    customer = _column(table, r"^khach")
    if None in (ref, start, price, down, periods, per, paid_on, paid):
        return pd.DataFrame(), pd.DataFrame()
    rows = table.copy()
    rows["order_id"] = rows[ref].map(lambda v: str(int(v)) if isinstance(v, float) and v == int(v) else str(v).strip())
    heads = rows[rows[start].map(_day).notna()]
    plans = pd.DataFrame({
        "order_id": heads["order_id"], "day": heads[start].map(_day), "total": heads[price].map(_money),
        "down": heads[down].map(_money), "periods": pd.to_numeric(heads[periods], errors="coerce"),
        "per_period": heads[per].map(_money),
        "due_day": heads[due_day].map(_day_of_month) if due_day else pd.Series(1, index=heads.index),
        "customer": heads[customer].astype(str).str.strip() if customer else ""}).drop_duplicates("order_id")
    later = rows[rows[paid_on].map(_day).notna()]
    payments = pd.concat([
        pd.DataFrame({"order_id": plans["order_id"], "amount": plans["down"], "paid_date": plans["day"]}),
        pd.DataFrame({"order_id": later["order_id"], "amount": later[paid].map(_money), "paid_date": later[paid_on].map(_day)}),
    ], ignore_index=True)
    return plans.reset_index(drop=True), payments


def _debt_book(table: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Payments of the orders in a debt book: at purchase (what was not left owing), then later ones."""
    notes, start = _column(table, r"^ghi_chu|^note"), _column(table, r"^ngay$|^ngay_mua")
    owed, paid, paid_on = _column(table, r"^no$|^con_no|^so_no"), _column(table, r"^da_tra"), _column(table, r"^ngay_tra")
    if None in (notes, start, owed, paid, paid_on):
        return pd.DataFrame()
    rows = table.copy()
    rows["order_id"] = rows[notes].map(lambda v: (ORDER_REF.search(fold(str(v))) or [None, None])[1] if pd.notna(v) else None)
    rows["order_id"] = rows["order_id"].ffill()
    heads = rows[rows[start].map(_day).notna() & rows["order_id"].notna()]
    at_purchase = []
    due_by_key = {_order_key(i): d for i, d in orders["due"].items()}
    for _, head in heads.iterrows():
        order = head["order_id"]
        due = due_by_key.get(_order_key(order))
        if due is None:
            continue
        at_purchase.append({"order_id": order, "amount": float(due) - _money(head[owed]), "paid_date": _day(head[start])})
    later = rows[rows[paid_on].map(_day).notna() & rows["order_id"].notna()]
    return pd.concat([pd.DataFrame(at_purchase),
                      pd.DataFrame({"order_id": later["order_id"], "amount": later[paid].map(_money),
                                    "paid_date": later[paid_on].map(_day)})], ignore_index=True)


def note_debt(text: str, due: float) -> Optional[float]:
    """What a credit order still owes by its note, or None when the note says nothing about it."""
    folded = fold(text)
    if re.search(r"\b(?:du|het)\b", folded) and re.search(r"\b(?:tra|ck|thanh toan)\b", folded):
        return 0.0  # "đã trả đủ", "khách trả hết rồi", "ck đủ rồi"
    if re.search(r"\bno ca don\b|\bchua tra\b(?!.*\d)", folded):
        return due
    owed = re.search(rf"(?:con thieu|thieu lai|con no|ghi no|ghi so|\bno)\s+{_AMOUNT}", folded)
    if owed:
        return _money(owed.group(1))
    given = re.search(rf"(?:dua truoc|tra|ck|chuyen khoan)\s+{_AMOUNT}", folded)
    if given and re.search(r"con lai|ghi so|ghi no", folded):
        return max(due - _money(given.group(1)), 0.0)
    return None


def _note_payments(sales: pd.DataFrame, orders: pd.DataFrame, readme: Any) -> pd.DataFrame:
    column = _described_column(readme, sales, NOTE_DEBT)
    if column is None:
        return pd.DataFrame()
    notes = sales.groupby(sales["_order_id"].astype(str).str.strip())[column].first().dropna()
    rows = []
    for order, text in notes.items():
        due = orders["due"].get(order)
        owed = note_debt(str(text), float(due)) if due is not None else None
        if owed is not None:
            rows.append({"order_id": order, "amount": float(due) - owed, "paid_date": orders["day"].get(order)})
    return pd.DataFrame(rows)


def ledgers(ws: Any, sales: pd.DataFrame, readme: Any) -> Optional[tuple[pd.DataFrame, pd.Series, pd.DataFrame, Optional[str]]]:
    """(payments, order_due, instalment plans, first day the debt is known) from the shop's books, or None."""
    if "_order_id" not in sales or "_order_date" not in sales:
        return None
    tables = getattr(ws, "tables", {})
    orders = _orders(sales, readme)
    parts, plans, known_from = [], pd.DataFrame(), None
    instalment_book = _find(tables, INSTALMENT_COLUMNS)
    if instalment_book is not None:
        plans, paid = _instalments(instalment_book, orders)
        parts.append(paid)
    debt_book = _find(tables, DEBT_BOOK_COLUMNS)
    if debt_book is not None:
        parts.append(_debt_book(debt_book, orders))
    if not parts:
        noted = _note_payments(sales, orders, readme)
        if noted.empty:
            return None
        parts.append(noted)
        known_from = orders["day"].max()  # the notes give the debt at the end of the data only
    payments = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    keys = orders.index.map(_order_key)
    credit = set(payments["order_id"].map(_order_key))
    if not plans.empty:
        totals = dict(zip(plans["order_id"].map(_order_key), plans["total"]))
        orders["due"] = [totals.get(k, d) for k, d in zip(keys, orders["due"])]
    cash = orders[~keys.isin(credit)]
    payments = pd.concat([payments, pd.DataFrame({"order_id": cash.index, "amount": cash["due"].values,
                                                  "paid_date": cash["day"].values})], ignore_index=True)
    payments = payments.dropna(subset=["paid_date"])
    # Books refer to orders as written ("33"); loading may keep a number ("33.0").
    sales_ids = {_order_key(i): i for i in orders.index}
    payments["order_id"] = payments["order_id"].map(lambda i: sales_ids.get(_order_key(i), str(i)))
    if not plans.empty:
        plans["order_id"] = plans["order_id"].map(lambda i: sales_ids.get(_order_key(i), str(i)))
    return payments, orders["due"], plans, known_from


def _order_key(value: Any) -> str:
    return re.sub(r"\.0+$", "", str(value).strip())
