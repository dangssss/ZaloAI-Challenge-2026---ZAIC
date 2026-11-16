"""Sales attributes engine_core.ingestion leaves empty although the shop records them.

engine_core.ingestion reads channel, payment method, customer group, staff and product group
only from a few fixed column names, and only on some of its loaders. A shop that
calls the channel "Nguồn" or "Kênh", the payment "Thanh toán bằng", the mechanic
"Thợ", or keeps product groups in an abbreviation sheet ends up with empty columns,
and every question about them is answered "not recorded" (§7) by mistake.

`fill(sales, tables, readme)` runs after loading and only touches a canonical column
that is empty on every line. A column's meaning is read, in this order, from

1. the shop's README, whose organiser descriptions use a fixed vocabulary
   ("**Nguồn**: kênh bán", "**Thanh toán bằng**: hình thức thanh toán của đơn");
2. its name (accent-free snake case, as engine_core.ingestion writes it);
3. its values, for channel and payment method only (store / Zalo / tại quầy,
   tiền mặt / chuyển khoản / COD).

Then:

* rows that are no sale at all (no order, no date, no money: an abbreviation sheet
  read together with the monthly sheets) are dropped;
* a product column left mostly empty is replaced by the sheet's item-name column;
* product codes and abbreviations become the full names of the shop's product list
  or abbreviation sheet, which also gives the product group when it has one;
* channel, payment method, customer group and staff come from a sales column with
  that meaning, spread over the lines of each order, or from the order list joined
  on the order id;
* the sold unit ("ĐVT") comes from its column line by line, so a "thùng" line converts
  to base units.

A source column must hold a few text labels (not money, not free text, not one
constant label), so a money column called "Tổng thanh toán" is never taken for the
payment method.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import strip_accents
from datamate.ingest.column_model import TARGETS as MODEL_TARGETS, enabled as column_model_enabled, model_columns
from datamate.question.normalizer import fold

# What a README description says a column holds (organiser vocabulary).
DESCRIBED = {
    "_channel": r"\bkênh\b",
    "_payment_method": r"hình thức thanh toán|phương thức thanh toán",
    "_customer_group": r"nhóm khách|loại khách",
    "_seller": r"nhân viên|\bthợ\b|người bán|thu ngân",
    "_category": r"nhóm hàng|loại hàng|danh mục|loại sản phẩm",
    "product": r"^tên hàng|^tên sản phẩm|^hàng bán|^tên món",
    "product_key": r"^mã hàng|ghi tắt",
    "_unit": r"^đơn vị tính|^đvt\b|^đơn vị bán",
    "_customer_id": r"^mã khách",
}
# Column names (accent-free snake case) per attribute, when the README says nothing.
NAMED = {
    "_channel": r"kenh|nguon|channel|ban_qua|loai_ban",
    "_payment_method": r"thanh_toan_bang|hinh_thuc_thanh_toan|hinh_thuc_tt|phuong_thuc|pttt|httt|tra_bang|payment",
    "_customer_group": r"nhom_khach|nhom_kh|loai_khach|kieu_khach|hang_khach|customer_group",
    "_seller": r"^tho$|_tho$|^tho_|nhan_vien|nguoi_ban|thu_ngan|ma_nv|nv_ban|seller|staff",
    "_category": r"nhom_hang|loai_hang|loai_san_pham|phan_loai|danh_muc|^nhom$|^loai$|category",
    "product": r"^hang$|hang_ban|ten_hang|ten_san_pham|ten_sp|mat_hang|hang_hoa|san_pham|^mon$|ten_mon|item|product",
    "product_key": r"ghi_tat|^ma_hang|ma_sp|ma_vach$|ma_hhoa|ma_h_hoa|sku|barcode|^ma_san_pham|product_code",
    "_unit": r"^dvt$|^don_vi_tinh$|^dvt_ban$|^don_vi_ban$",
    "_customer_id": r"^ma_khach$|^ma_kh$|^makh$|^ma_khach_hang$|^ma_kh_mua$",
}
# Values that mark a column as the sales channel or the payment method.
VALUES = {
    "_channel": r"store|phone|zalo|facebook|online|offline|website|shopee|lazada|tiki|tiktok|grab|"
                r"tai quay|tai tiem|tai cua hang|dien thoai|san|tmdt|giao hang|mang ve",
    "_payment_method": r"cash|transfer|ewallet|wallet|cod|debt|card|momo|vnpay|zalopay|"
                       r"tien mat|chuyen khoan|vi dien tu|vi|the|ghi no|cong no|no|thu ho|tra gop",
}
GROUPING = r"loai|nhom|phan_loai|danh_muc"  # a column name that holds a group, not an item name
MAX_LABELS = 60      # an attribute has a few labels; more means names, notes or money
MIN_TEXT_SHARE = 0.9
MIN_MATCH_SHARE = 0.5
MIN_VALUE_SHARE = 0.8
BASE_READ_RATIO = 1.5  # qty x unit price this many times the line amount: the qty was read in base units


def fill(sales: pd.DataFrame, tables: dict[str, pd.DataFrame], readme: Any = None) -> pd.DataFrame:
    """`sales` with the attributes above filled where loading left them empty."""
    sales = _drop_non_sales(sales)
    others = {name: table for name, table in tables.items() if name != "sales" and table is not sales}
    meanings = described_columns(readme)
    _repick_products(sales, meanings)
    _resolve_products(sales, others, meanings)
    for target in ("_channel", "_payment_method", "_customer_group", "_seller", "_category"):
        if _empty(sales, target):
            values = _from_sales(sales, target, meanings)
            if values is None and target != "_category":
                values = _from_orders(sales, others, target, meanings)
            if values is not None:
                sales[target] = values
    # Last resort: the column-role model names a column for what is still empty, behind a data check
    empty = [t for t in ("_channel", "_payment_method", "_customer_group", "_seller", "_category") if _empty(sales, t)]
    if empty:
        wanted = {role: target for role, target in MODEL_TARGETS.items() if target in empty}
        descriptions = readme_descriptions(readme)
        for target, column in model_columns(sales, wanted, "sales", _labels, descriptions=descriptions).items():
            sales[target] = _spread(sales, column)
        empty = [t for t in empty if _empty(sales, t)]
        for target, values in _model_from_orders(sales, others, empty, descriptions).items():
            sales[target] = values
    if _empty(sales, "_unit"):
        # each line's own unit (not spread over the order): base quantities convert from it
        for column in _candidates(sales, "_unit", meanings):
            if _labels(sales[column]):
                units = sales[column].fillna("").astype(str).str.strip()
                # A quantity loading already read in base units (24 for "1 thùng") is not in the
                # line's unit: qty x unit price far above the line amount (a discount lowers it far
                # less), and the line keeps no unit.
                if {"_qty", "_price", "_amount"} <= set(sales.columns):
                    qty, price, amount = (pd.to_numeric(sales[c], errors="coerce") for c in ("_qty", "_price", "_amount"))
                    off = (price > 0) & (amount > 0) & (qty * price >= BASE_READ_RATIO * amount)
                    units = units.where(~off, "")
                sales["_unit"] = units
                break
    if "_customer_id" not in sales or not sales["_customer_id"].notna().any():
        codes = _customer_codes(sales, others, meanings)
        if codes is not None:
            sales["_customer_id"] = codes
    names = _staff_names(sales, others)
    if names is not None:
        sales["_seller_name"] = names
    return sales


def readme_descriptions(readme: Any) -> dict[str, str]:
    """Loaded column name -> the README's description of it (the first section that describes it)."""
    found: dict[str, str] = {}
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            if description.strip():
                found.setdefault(strip_accents(header), description)
    return found


def described_columns(readme: Any) -> dict[str, set[str]]:
    """attribute -> loaded column names the README describes as holding it."""
    found: dict[str, set[str]] = {target: set() for target in DESCRIBED}
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            text = description.strip().lower()
            for target, pattern in DESCRIBED.items():
                if re.search(pattern, text):
                    found[target].add(strip_accents(header))
    return found


def _key(value) -> str:
    return " ".join(fold(str(value)).split()) if pd.notna(value) else ""


def _empty(sales: pd.DataFrame, column: str) -> bool:
    if column not in sales:
        return True
    values = sales[column].fillna("").astype(str).str.strip()
    return values[values != ""].nunique() < 2


def _labels(column: pd.Series) -> bool:
    """A few text labels: not money, not free text, not one constant."""
    values = column.dropna().astype(str).str.strip()
    values = values[values != ""]
    if values.empty:
        return False
    numeric = pd.to_numeric(values.str.replace(r"[.,\sđ₫k]", "", regex=True), errors="coerce").notna().mean()
    return numeric <= 1 - MIN_TEXT_SHARE and 2 <= values.nunique() <= MAX_LABELS


def _looks_like(column: pd.Series, target: str) -> bool:
    """Most values are words of the channel / payment vocabulary."""
    if target not in VALUES:
        return False
    values = column.dropna().map(_key)
    values = values[values != ""]
    if values.empty:
        return False
    pattern = re.compile(rf"(?<![a-z])(?:{VALUES[target]})(?![a-z])")
    return values.map(lambda v: bool(pattern.search(v.replace("_", " ")))).mean() >= MIN_VALUE_SHARE


def _candidates(frame: pd.DataFrame, target: str, meanings: dict[str, set[str]]) -> list[str]:
    """Columns of `frame` that may hold `target`: README-described first, then by name, then by values."""
    columns = [c for c in frame.columns if not str(c).startswith("_")]
    ordered = [c for c in columns if c in meanings.get(target, set())]
    ordered += [c for c in columns if c not in ordered and re.search(NAMED[target], str(c))]
    ordered += [c for c in columns if c not in ordered and _looks_like(frame[c], target)]
    return ordered


def _columns(frame: pd.DataFrame, pattern: str) -> list[str]:
    return [c for c in frame.columns if not str(c).startswith("_") and re.search(pattern, str(c))]


def _drop_non_sales(sales: pd.DataFrame) -> pd.DataFrame:
    """Rows with no order, no date and no money: a list read together with the sales sheets."""
    if not {"_order_id", "_order_date", "_amount"} <= set(sales.columns):
        return sales
    # an id loading made up for an unnumbered row ("ORD_12") is no order number
    missing = lambda c: (sales[c].isna() | sales[c].astype(str).str.strip().isin(["", "nan", "None", "NaT"])
                         | (sales[c].astype(str).str.fullmatch(r"ORD_\d+") if c == "_order_id" else False))
    stray = missing("_order_id") & missing("_order_date") & (pd.to_numeric(sales["_amount"], errors="coerce").fillna(0) == 0)
    return sales[~stray].copy() if stray.any() else sales


def _repick_products(sales: pd.DataFrame, meanings: dict[str, set[str]]) -> None:
    """When most lines have no product name, take the sheet's item column that names them."""
    if "_product" not in sales:
        return
    names = sales["_product"].fillna("").astype(str).str.strip()
    best, filled = None, (names != "").mean()
    if filled >= MIN_MATCH_SHARE:
        return
    for column in _candidates(sales, "product", meanings):
        share = (sales[column].fillna("").astype(str).str.strip() != "").mean()
        if share > filled:
            best, filled = column, share
    if best is not None:
        sales["_product"] = sales[best].fillna("").astype(str).str.strip()


def _product_list(table: pd.DataFrame, meanings: dict[str, set[str]]) -> Optional[tuple[str, Optional[str], list[str]]]:
    """(name column, category column, key columns) of a product or abbreviation list."""
    keys = [c for c in _candidates(table, "product_key", meanings) if c not in meanings["product"]]
    names = [c for c in _candidates(table, "product", meanings)
             if c not in keys and (c in meanings["product"] or not re.search(GROUPING, c))]
    if not names:
        return None
    # A README-described or "tên ..." column names the item; among the others the most varied one.
    rank = lambda c: (0 if c in meanings["product"] else 1 if re.search(r"(^|_)ten(_|$)", c) else 2, -table[c].nunique())
    categories = [c for c in _candidates(table, "_category", meanings) if _labels(table[c])]
    return min(names, key=rank), (categories[0] if categories else None), keys


def _resolve_products(sales: pd.DataFrame, tables: dict[str, pd.DataFrame], meanings: dict[str, set[str]]) -> None:
    """Codes and abbreviations on sales lines -> full names (and group) from a product list."""
    if "_product" not in sales:
        return
    sold = sales["_product"].map(_key)
    distinct = set(sold) - {""}
    if not distinct:
        return
    for table in tables.values():
        found = _product_list(table, meanings)
        if found is None:
            continue
        name_col, category_col, key_cols = found
        lookup: dict[str, tuple[str, str]] = {}
        for column in [*key_cols, name_col]:
            for key, name, group in zip(table[column].map(_key), table[name_col],
                                        table[category_col] if category_col else [""] * len(table)):
                if key and pd.notna(name) and str(name).strip():
                    lookup.setdefault(key, (str(name).strip(), "" if pd.isna(group) else str(group).strip()))
        if len(distinct & set(lookup)) < MIN_MATCH_SHARE * len(distinct):
            continue
        matched = sold.map(lookup)
        renamed = matched.notna() & (matched.map(lambda m: _key(m[0]) if isinstance(m, tuple) else "") != sold)
        grouped = bool(category_col) and _empty(sales, "_category")
        if renamed.any():
            sales.loc[renamed, "_product"] = matched[renamed].map(lambda m: m[0])
        if grouped:
            sales["_category"] = matched.map(lambda m: m[1] if isinstance(m, tuple) else "").fillna("")
        if renamed.any() or grouped:
            return


def _spread(sales: pd.DataFrame, column: str) -> pd.Series:
    """A sales column's labels, the order's first label on its lines that leave it empty."""
    values = sales[column].where(sales[column].astype(str).str.strip() != "")
    if "_order_id" in sales and values.isna().any():
        values = values.groupby(sales["_order_id"]).transform("first").where(values.isna(), values)
    return values.fillna("").astype(str).str.strip()


def _from_sales(sales: pd.DataFrame, target: str, meanings: dict[str, set[str]]) -> Optional[pd.Series]:
    """The attribute from a sales column with that meaning, spread over the lines of each order."""
    for column in _candidates(sales, target, meanings):
        if _labels(sales[column]):
            return _spread(sales, column)
    return None


def _customer_codes(sales: pd.DataFrame, tables: dict[str, pd.DataFrame],
                    meanings: dict[str, set[str]]) -> Optional[pd.Series]:
    """The customer code of each line, from a sales column the customer list also holds.

    Names repeat (two customers called alike) and carry phones; the code joins a line to
    its customer exactly. Lines without a code (walk-in customers) keep none.
    """
    for column in _candidates(sales, "_customer_id", meanings):
        values = sales[column].map(lambda v: "" if pd.isna(v) else str(v).strip())
        filled = values[values != ""]
        if filled.empty or filled.str.contains(r"\s").mean() > 0.1:
            continue  # names, not codes
        for table in tables.values():
            for other in table.columns:
                known = set(table[other].dropna().astype(str).str.strip())
                if len(known) >= 2 and filled.isin(known).mean() >= MIN_MATCH_SHARE:
                    return values.where(values != "", None)
    return None


STAFF_LIST = r"nhan_vien|^tho|_tho$|staff|nguoi_ban"
STAFF_HINT = r"chuc_vu|hoa_hong|ngay_vao_lam|ngay_nhan_viec|ngay_thoi_viec"
STAFF_NAME = r"^ho_ten|^ho_va_ten|^ten_goi$|^tengoi$|^ten_nhan_vien|^ten_tho|^ten$|^ho_ten_tho"
STAFF_CODE = r"^ma_nhan_vien|^manhanvien|^ma_nv$|^ma_tho"
HONORIFIC = re.compile(r"^(?:a|anh|chi|c|co|chu|em|e|ong|ba|thay)(?:\s+|\.\s*)")


def _staff_names(sales: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> Optional[pd.Series]:
    """Full names of the staff list for staff written as codes or nicknames ("a Phúc", "A.Đức").

    A label maps to a list entry by its code, its whole name, or (honorific removed) the
    entry's given name when only one entry has it. Without a staff list, None.
    """
    if _empty(sales, "_seller"):
        return None
    for name, table in tables.items():
        names = _columns(table, STAFF_NAME)
        is_staff = re.search(STAFF_LIST, str(name)) or any(re.search(STAFF_HINT, str(c)) for c in table.columns)
        if not names or not is_staff:
            continue
        full = table[names[0]].dropna().astype(str).str.strip()
        codes = table.loc[full.index, _columns(table, STAFF_CODE)[0]].astype(str).str.strip() if _columns(table, STAFF_CODE) else None
        by_code = {c.upper(): n for c, n in zip(codes, full)} if codes is not None else {}
        by_name = {_key(n): n for n in full}
        given: dict[str, list[str]] = {}
        for n in full:
            given.setdefault(_key(n).split()[-1] if _key(n) else "", []).append(n)

        def lookup(label: str) -> Optional[str]:
            text = str(label).strip()
            if not text:
                return None
            if text.upper() in by_code:
                return by_code[text.upper()]
            key = _key(text)
            if key in by_name:
                return by_name[key]
            short = HONORIFIC.sub("", key).strip()
            hits = given.get(short, [])
            return hits[0] if len(hits) == 1 else None

        labels = sales["_seller"].fillna("").astype(str)
        mapping = {label: lookup(label) for label in labels.unique() if label.strip()}
        if mapping and sum(v is not None for v in mapping.values()) >= MIN_MATCH_SHARE * len(mapping):
            return labels.map(lambda l: mapping.get(l) or "")
    return None


def _order_ids(sales: pd.DataFrame) -> Optional[pd.Series]:
    if "_order_id" not in sales:
        return None
    return sales["_order_id"].map(lambda v: str(v).strip().upper())


def _join_key(table: pd.DataFrame, ids: pd.Series) -> Optional[str]:
    """The column of `table` holding the sales lines' order ids once each: `table` is an order list."""
    wanted = set(ids) - {"", "NAN"}
    if not wanted:
        return None
    for column in table.columns:
        keys = table[column].map(lambda v: str(v).strip().upper())
        # Subtotal rows may repeat a label; the order ids themselves must be unique.
        if len(wanted & set(keys)) < MIN_MATCH_SHARE * len(wanted) or keys[keys.isin(wanted)].duplicated().any():
            continue
        return column
    return None


def _joined(ids: pd.Series, table: pd.DataFrame, key: str, source: str) -> pd.Series:
    keys = table[key].map(lambda v: str(v).strip().upper())
    return ids.map(dict(zip(keys, table[source]))).fillna("").astype(str).str.strip()


def _from_orders(sales: pd.DataFrame, tables: dict[str, pd.DataFrame], target: str,
                 meanings: dict[str, set[str]]) -> Optional[pd.Series]:
    """The attribute from an order list joined on the order id."""
    ids = _order_ids(sales)
    if ids is None:
        return None
    for table in tables.values():
        sources = [c for c in _candidates(table, target, meanings) if _labels(table[c])]
        if not sources:
            continue
        key = _join_key(table, ids)
        if key is not None:
            return _joined(ids, table, key, sources[0])
    return None


def _model_from_orders(sales: pd.DataFrame, tables: dict[str, pd.DataFrame], empty: list[str],
                       descriptions: dict[str, str]) -> dict[str, pd.Series]:
    """target -> labels the column-role model names in an order list joined on the order id.

    The staff, channel or payment column of a shop that writes them once per order lives in
    the order list, not on the sales lines, so the model's last resort looks there too.
    """
    ids = _order_ids(sales)
    targets = [t for t in empty if t != "_category"]  # a product's group is no order field
    if ids is None or not targets or not column_model_enabled():
        return {}
    found: dict[str, pd.Series] = {}
    for name, table in tables.items():
        wanted = {role: target for role, target in MODEL_TARGETS.items() if target in targets and target not in found}
        if not wanted:
            break
        key = _join_key(table, ids)
        if key is None:
            continue
        columns = [c for c in table.columns if c != key and not str(c).startswith("_")]
        for target, column in model_columns(table, wanted, name, _labels, columns, descriptions).items():
            found[target] = _joined(ids, table, key, column)
    return found
