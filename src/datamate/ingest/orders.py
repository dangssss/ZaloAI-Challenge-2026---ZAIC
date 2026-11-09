"""Order id, order status and line amount where engine_core.ingestion picked the wrong column.

engine_core.ingestion takes the first column whose name contains a keyword: the first one
with "tien" or "tong" becomes the line amount, so an order-total column placed before
"Thành tiền" doubles revenue; an order id called "Bill" or a status called "Tiến độ"
is not recognised at all; a book with no status column, whose notes say which orders
were cancelled or returned, counts every order as completed (rulebook §1, §8).

`repair(sales, readme)` runs after loading and changes a field only when the evidence
is clear:

* lines that are no item (voucher, shipping fee, points used, written on lines of
  their own) leave the sales lines; they are returned apart;
* the order id becomes the column the README calls "mã đơn" when loading found none
  (one order per line);
* order status adds what the README's status column and the notes say: a note
  counts only with return / cancel wording ("khách trả lại", "huỷ"), never with
  payment wording ("khách trả hết", "đã trả đủ");
* the line amount becomes the README's "thành tiền" column, or, without one, the
  money column that varies inside an order and matches quantity x price, when the
  loaded amount is constant inside orders (an order total);
* a list of orders without item lines takes the README's "tiền hàng của đơn"
  (before order discount, without shipping) rather than what the customer paid.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import canonical_status, parse_numeric, strip_accents
from datamate.question.normalizer import fold

FEE_ITEMS = re.compile(r"^(?:voucher|ma giam gia|giam gia(?: don| hoa don)?|chiet khau(?: don)?|khuyen mai|"
                       r"phi ship|phi giao(?: hang)?|phi van chuyen|ship|dung \d+ diem|tru \d+ diem|doi \d+ diem)$")
# "kiểm tra lại tuần sau" (check again next week) is no return.
NOTE_RETURN = re.compile(r"(?<![a-z])(?<!kiem )(?:tra hang|tra lai|tra ve|mang tra|hoan hang|hoan tra|doi tra|returned|refund)(?![a-z])")
STATUS_NAMES = r"^trang_thai|^tinh_trang|^status|^tien_do|^tt_don|^xu_ly$"
NOTE_CANCEL = re.compile(r"(?<![a-z])(?:huy|cancel|cancelled|khong giao duoc|bom hang|that bai)(?![a-z])")
DESCRIBED = {
    "order_id": r"^mã đơn|^số thứ tự đơn|^số (?:hoá|hóa) đơn|^mã hoá đơn|^mã hóa đơn",
    "status": r"^trạng thái đơn|^trạng thái xử lý|^tình trạng đơn|^tiến độ",
    "notes": r"^ghi chú",
    "line_amount": r"^thành tiền",
    "order_goods": r"^tiền hàng của đơn|^tổng tiền hàng của (?:cả )?đơn",
    "customer_name": r"^tên khách|^họ tên khách|^tên người mua",
    "base_qty": r"^số lượng.*(?:đổi|quy) ra đơn vị cơ bản|^số lượng (?:tính )?theo đơn vị cơ bản",
    "line_qty": r"^số lượng$",
}
NOTES_NAMES = r"^ghi_chu|^note|^luu_y|^ghichu"
MIN_SHARE = 0.8


def repair(sales: pd.DataFrame, readme: Any = None,
           tables: Optional[dict[str, pd.DataFrame]] = None) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """(sales lines, fee lines or None); `tables` are the shop's other tables (an order list)."""
    described = _described(readme, sales)
    sales, fees = _split_fees(sales)
    sales = _drop_note_rows(sales)
    _order_ids(sales, described)
    _amounts(sales, described)
    _base_quantities(sales, described)
    _error_cells(sales)
    _statuses(sales, described, readme, tables or {})
    _customers(sales, described)
    # Lines repeated in every cell are one line (§8); the rulebook engine already drops
    # them, and P0 reads this table directly. Lines of different orders differ in the id.
    sales = sales.drop_duplicates()
    return sales, fees


def _described(readme: Any, sales: pd.DataFrame) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {key: [] for key in DESCRIBED}
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            column = strip_accents(header)
            if column not in sales:
                continue
            for key, pattern in DESCRIBED.items():
                if re.search(pattern, description.strip().lower()) and column not in found[key]:
                    found[key].append(column)
    return found


NOTE_ROW = re.compile(r"^\s*(?:ghi chú|lưu ý|chú thích|chú ý|note)\s*:", re.IGNORECASE)


def _drop_note_rows(sales: pd.DataFrame) -> pd.DataFrame:
    """A sheet's footnote ("Ghi chú: tiền tính bằng đồng") is no sale: it names no item, yet it
    took the order id, day and status of the row above and would count as a customer."""
    if "_product" not in sales:
        return sales
    text = sales[[c for c in sales.columns if not str(c).startswith("_") and pd.api.types.is_string_dtype(sales[c].dtype)]]
    labelled = text.apply(lambda column: column.map(lambda v: isinstance(v, str) and bool(NOTE_ROW.match(v)))).any(axis=1)
    note = labelled & _blank(sales["_product"])
    return sales[~note].copy() if note.any() else sales


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype(str).str.strip().isin(["", "nan", "None", "NaT"])


def _split_fees(sales: pd.DataFrame) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    if "_product" not in sales:
        return sales, None
    fee = sales["_product"].map(lambda v: bool(FEE_ITEMS.match(fold(str(v)).strip())) if pd.notna(v) else False)
    if not fee.any():
        return sales, None
    return sales[~fee].copy(), sales[fee].copy()


def _order_ids(sales: pd.DataFrame, described: dict[str, list[str]]) -> None:
    """The README's order id column when loading kept one order per line."""
    if not described["order_id"] or "_order_id" not in sales:
        return
    loaded = sales["_order_id"].astype(str)
    if loaded.nunique() < MIN_SHARE * len(sales) and not loaded.str.startswith("ORD_").all():
        return
    column = sales[described["order_id"][0]]
    ids = column.where(~_blank(column)).ffill()
    if ids.notna().mean() >= MIN_SHARE and ids.nunique() < MIN_SHARE * len(sales):
        sales["_order_id"] = ids.astype(str).str.strip()


def _money(column: pd.Series) -> pd.Series:
    return column.map(lambda v: parse_numeric(v) if pd.notna(v) and str(v).strip() != "" else float("nan"))


def _constant_in_orders(values: pd.Series, orders: pd.Series) -> float:
    """Share of multi-line orders in which the column has one value."""
    frame = pd.DataFrame({"o": orders.values, "v": values.values})
    sizes = frame.groupby("o")["v"].transform("size")
    multi = frame[sizes > 1]
    if multi.empty:
        return 0.0
    return float((multi.groupby("o")["v"].nunique(dropna=False) == 1).mean())


def _matches_qty_price(values: pd.Series, sales: pd.DataFrame) -> float:
    """Share of lines whose value lies between half and all of quantity x unit price."""
    if not {"_qty", "_price"} <= set(sales.columns):
        return 0.0
    gross = pd.to_numeric(sales["_qty"], errors="coerce") * pd.to_numeric(sales["_price"], errors="coerce")
    ok = gross.notna() & (gross > 0) & values.notna()
    if not ok.any():
        return 0.0
    v, g = values[ok], gross[ok]
    return float(((v <= g + 1) & (v >= 0.5 * g)).mean())


def _amounts(sales: pd.DataFrame, described: dict[str, list[str]]) -> None:
    if "_amount" not in sales or "_order_id" not in sales:
        return
    current = pd.to_numeric(sales["_amount"], errors="coerce")
    orders = sales["_order_id"]
    one_line_orders = orders.nunique() >= MIN_SHARE * len(sales)
    if one_line_orders and described["order_goods"]:
        # A list of orders: revenue is the order's goods value, not what the customer paid (§1).
        sales["_amount"] = _money(sales[described["order_goods"][0]]).fillna(0.0)
        return
    if described["line_amount"]:
        chosen = _money(sales[described["line_amount"][0]])
        differs = (chosen.fillna(0) - current.fillna(0)).abs() > 1
        if chosen.notna().mean() >= MIN_SHARE and differs.mean() > 0.05:
            sales["_amount"] = chosen.fillna(0.0)
        return
    if _constant_in_orders(current, orders) < MIN_SHARE:
        return  # the loaded amount already varies by line
    best, score = None, _matches_qty_price(current, sales)
    for column in [c for c in sales.columns if not str(c).startswith("_")]:
        values = _money(sales[column])
        if values.notna().mean() < MIN_SHARE or _constant_in_orders(values, orders) >= 0.5:
            continue
        candidate = _matches_qty_price(values, sales)
        if candidate >= MIN_SHARE and candidate > score + 0.2:
            best, score = values, candidate
    if best is not None:
        sales["_amount"] = best.fillna(0.0)


def _base_quantities(sales: pd.DataFrame, described: dict[str, list[str]]) -> None:
    """The README's "số lượng đã đổi ra đơn vị cơ bản" column is the line's base quantity
    (a "thùng" of 24 cans is 24), its "số lượng" column the quantity in the line's unit.
    Loading may have taken the line's quantity as the base one, or the base one as the line's."""
    base = next((values for values in (_money(sales[c]) for c in described["base_qty"])
                 if values.notna().mean() >= MIN_SHARE), None)
    if base is None:
        return
    if "_qty" in sales and (pd.to_numeric(sales["_qty"], errors="coerce") == base).mean() >= MIN_SHARE:
        own = next((values for values in (sales[c].map(_leading_number) for c in described["line_qty"])
                    if values.notna().mean() >= MIN_SHARE), None)
        if own is not None and (own != base).any():
            sales["_qty"] = own.where(own.notna(), sales["_qty"])
    sales["_base_qty"] = base.where(base.notna(), sales.get("_base_qty", base))


def _leading_number(value: Any) -> float:
    """2 from "2", "2 lon", "2.0"."""
    found = re.match(r"\s*(\d+(?:[.,]\d+)?)", str(value)) if pd.notna(value) else None
    return float(found.group(1).replace(",", ".")) if found else float("nan")


def _customers(sales: pd.DataFrame, described: dict[str, list[str]]) -> None:
    """The customer is the README's "tên khách" column when loading took another one
    (a column called "Nhóm khách hàng" also contains "khach_hang")."""
    if not described["customer_name"] or "_customer" not in sales:
        return
    names = sales[described["customer_name"][0]].where(lambda c: ~_blank(c))
    if "_order_id" in sales:
        names = names.groupby(sales["_order_id"]).transform("first").where(names.isna(), names)
    loaded = sales["_customer"].fillna("").astype(str).str.strip()
    chosen = names.fillna("").astype(str).str.strip()
    if (chosen != "").mean() >= MIN_SHARE and (loaded.map(fold) != chosen.map(fold)).mean() > 0.05:
        sales["_customer"] = chosen


EXCEL_ERROR = re.compile(r"^#(?:VALUE|REF|N/A|DIV/0|NAME|NUM|NULL)[!?]?$", re.IGNORECASE)


def _error_cells(sales: pd.DataFrame) -> None:
    """A line whose amount cell is an Excel error ("#VALUE!") was loaded as 0: its value is
    quantity x unit price when both are known; otherwise the 0 stays (and is no sale)."""
    if not {"_amount", "_qty", "_price"} <= set(sales.columns):
        return
    raw = [c for c in sales.columns if not str(c).startswith("_")]
    if not raw:
        return
    errors = sales[raw].apply(lambda col: col.astype(str).str.strip().str.match(EXCEL_ERROR)).any(axis=1)
    gross = pd.to_numeric(sales["_qty"], errors="coerce") * pd.to_numeric(sales["_price"], errors="coerce")
    fix = errors & (pd.to_numeric(sales["_amount"], errors="coerce").fillna(0) == 0) & (gross > 0)
    if fix.any():
        sales.loc[fix, "_amount"] = gross[fix]


def _order_list_columns(sales: pd.DataFrame, readme: Any,
                        tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Status and notes columns of an order list (one row per order), aligned to the sales
    lines, and which of them are status columns."""
    ids = sales["_order_id"].astype(str).str.strip().str.upper()
    wanted = set(ids)
    for name, table in tables.items():
        if table is sales or name == "sales":
            continue
        described = _described(readme, table)
        status = described["status"] + [c for c in table.columns if re.search(STATUS_NAMES, str(c))
                                        and c not in described["status"]]
        notes = described["notes"] + [c for c in table.columns if re.search(NOTES_NAMES, str(c))
                                      and c not in described["notes"]]
        columns = status + [c for c in notes if c not in status]
        if not columns:
            continue
        for key in table.columns:
            keys = table[key].astype(str).str.strip().str.upper()
            hits = keys.isin(wanted)
            if hits.sum() < MIN_SHARE * min(len(wanted), len(table)) or keys[hits].duplicated().any():
                continue
            lookup = table[hits].assign(__key=keys[hits]).set_index("__key")
            return pd.DataFrame({c: ids.map(lookup[c]) for c in dict.fromkeys(columns)}, index=sales.index), status
    return pd.DataFrame(index=sales.index), []


def _statuses(sales: pd.DataFrame, described: dict[str, list[str]], readme: Any = None,
              tables: Optional[dict[str, pd.DataFrame]] = None) -> None:
    """Cancelled / returned orders from the README's status column and from the notes, on the
    sales lines or, when they are not there, on the order list."""
    if "_order_id" not in sales:
        return
    if not described["status"] and not described["notes"] and not any(re.search(NOTES_NAMES, str(c)) for c in sales.columns):
        joined, status = _order_list_columns(sales, readme, tables or {})
        for column in joined.columns:
            sales[f"__order_{column}"] = joined[column]
        described = {**described, "status": [f"__order_{c}" for c in joined.columns if c in status],
                     "notes": [f"__order_{c}" for c in joined.columns if c not in status]}
    kinds = pd.Series("", index=sales.index)
    status_columns = described["status"] + [c for c in sales.columns if re.search(STATUS_NAMES, str(c))
                                             and c not in described["status"]]
    for column in status_columns:
        status = sales[column].where(~_blank(sales[column]))
        mapped = status.map(lambda v: canonical_status(v) if pd.notna(v) else "")
        kinds = kinds.where(kinds != "", mapped.map({"huỷ": "cancel", "trả hàng": "return"}).fillna(""))
    notes = described["notes"] + [c for c in sales.columns
                                  if re.search(NOTES_NAMES, str(c)) and c not in described["notes"]]
    for column in notes:
        text = sales[column].map(lambda v: fold(str(v)) if pd.notna(v) else "")
        noted = text.map(lambda t: "cancel" if NOTE_CANCEL.search(t) else "return" if NOTE_RETURN.search(t) else "")
        kinds = kinds.where(kinds != "", noted)
    orders = sales["_order_id"].astype(str)
    if not (kinds != "").any() and status_columns:
        return
    if not status_columns and not notes:
        return  # nothing to read the state from: loading's own reading stands
    cancelled = set(orders[kinds == "cancel"])
    returned = set(orders[kinds == "return"])
    if status_columns:
        was_cancelled = sales["_is_cancelled"].astype(bool) if "_is_cancelled" in sales else pd.Series(False, index=sales.index)
        was_returned = sales["_is_returned"].astype(bool) if "_is_returned" in sales else pd.Series(False, index=sales.index)
    else:
        # No status column: loading read the state off the notes by substring ("kiểm tra lại"
        # became a return); the notes as read here replace it, with negative-quantity returns.
        was_cancelled = pd.Series(False, index=sales.index)
        negative = pd.to_numeric(sales.get("_qty"), errors="coerce").fillna(0) < 0 if "_qty" in sales else False
        was_returned = orders.isin(set(orders[negative])) if "_qty" in sales else pd.Series(False, index=sales.index)
    sales["_is_cancelled"] = was_cancelled | orders.isin(cancelled)
    sales["_is_returned"] = (was_returned | orders.isin(returned)) & ~sales["_is_cancelled"]
    sales["_is_valid_order"] = ~sales["_is_cancelled"] & ~sales["_is_returned"]
    if "_status" in sales:
        sales["_status"] = sales["_status"].where(~sales["_is_cancelled"], "huỷ")
        sales["_status"] = sales["_status"].where(~sales["_is_returned"], "trả hàng")
