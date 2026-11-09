"""Workspace loading for the lab: engine_core.ingestion with a few fixes, without editing engine_core/.

Toppings written in the drink's cell are split into their own sales lines
(ingest/toppings.py), for P0 and the rulebook engine alike.

A header the README describes as the order id or the order state, under a name
engine_core.ingestion does not know ("Bill", "Tiến độ"), takes the name it joins on, so an
order list still meets its lines (KEY_NAMES).

engine_core.ingestion drops every row where some text cell *starts with* "Tổng", "Cộng"
or "Total", to remove report subtotal rows. A customer called "Tong Ngoc Chi"
(Tống, typed without marks) is dropped too, and with the header row the whole
order disappears from sales (biz_106 loses 61 orders this way). The lab keeps
such rows: before ingestion filters, a cell that only starts with those words
(and is not itself a subtotal label) gets an invisible marker, which is removed
from every table once loading is done.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from datamate.engine_core.config import DATA_TEST_DIR, DATA_TRAIN_DIR
from datamate.engine_core.ingestion import BusinessWorkspace, strip_accents
from datamate.ingest.attributes import fill
from datamate.ingest.orders import repair
from datamate.ingest.shop_readme import load_shop_readme
from datamate.ingest.toppings import split_toppings

_STARTS_LIKE_SUMMARY = re.compile(r"^\s*(?:t[oổ]ng|c[oộ]ng|total|grand\s*total)\b", re.IGNORECASE)
# A real subtotal label: "Tổng", "Tổng cộng", "Cộng:", "TỔNG NGÀY 01/02", "Tổng tháng 3", "Total" ...
# Only label words and numbers may follow: "Tong Nam Huong" (Tống Nam Hương, typed
# without marks) is a customer, not "Tổng năm".
_SUMMARY_LABEL = re.compile(
    r"^\s*(?:(?:t[oổ]ng|c[oộ]ng)(?:\s+(?:c[oộ]ng|ti[eề]n|s[oố]|ng[aà]y|th[aá]ng|n[aă]m|tu[aầ]n|qu[yý]|đ[oơ]n|don|"
    r"h[oó]a\s*đ[oơ]n|hoa\s*don|ca|kỳ|ky)\b)*(?:[\s:：]*[\d][\d/.,\-]*)*\s*[:：]?|(?:grand\s*)?total\b.*)\s*$",
    re.IGNORECASE)
_MARKER = "⁠"  # word joiner: invisible, not whitespace, so the summary pattern no longer matches
# A data row fills most columns; a subtotal row has a label and a few numbers.
_MIN_FILLED_SHARE = 0.5

_CACHE: dict[str, "LabWorkspace"] = {}


def _protect(value: Any) -> Any:
    if isinstance(value, str) and _STARTS_LIKE_SUMMARY.match(value) and not _SUMMARY_LABEL.match(value):
        return _MARKER + value
    return value


def _data_rows(df: pd.DataFrame) -> pd.Series:
    """Rows filled like data rows (bookkeeping columns starting with '_' are ignored)."""
    columns = [c for c in df.columns if not str(c).startswith("_")]
    if not columns:
        return pd.Series(True, index=df.index)
    filled = df[columns].notna() & (df[columns].astype(str).apply(lambda c: c.str.strip()) != "")
    return filled.sum(axis=1) >= _MIN_FILLED_SHARE * len(columns)


# engine_core.ingestion turns a column into numbers when its name holds a money word ("tien",
# "tong", "gia_tri" ...) and its first ten values, without digits and the letters d, v,
# n, k, have at most 3 characters: "Tiến độ" (an order status) holding "Xong" becomes 0.
_MONEY_NAME = re.compile(r"don_gia|gia_ban|gia_von|gia_tri|tien|doanh_thu|chi_phi|cong_no|so_no|so_luong|chiet_khau|tong|amount")
_MONEY_TEXT = re.compile(r"\d|\s|[,.\-+:/()%]|vnd|đồng|dong|đ|₫|triệu|trieu|nghìn|nghin|ngàn|ngan|\btr\b|\bk\b|\btỷ\b")
_TEXT_SAMPLE = 200


def _text_under_money_name(column: Any, values: pd.Series) -> bool:
    """A column engine_core.ingestion would read as money whose values are mostly words."""
    if not _MONEY_NAME.search(strip_accents(column)):
        return False
    sample = values.dropna().astype(str).str.strip()
    sample = sample[sample != ""].head(_TEXT_SAMPLE)
    if sample.empty:
        return False
    # A word with no digit at all ("ok", "huỷ" under "Tiến độ") is no amount either; money always has one.
    wordy = sample.map(lambda v: len(_MONEY_TEXT.sub("", v.lower())) > 3
                       or (not re.search(r"\d", v) and len(_MONEY_TEXT.sub("", v.lower())) >= 2))
    return wordy.mean() >= 0.5


def _unprotect(frame: pd.DataFrame) -> None:
    for column in frame.columns:
        series = frame[column]
        if series.dtype == object or str(series.dtype).startswith("str"):
            if series.astype(str).str.contains(_MARKER, regex=False).any():
                frame[column] = series.map(lambda v: v.replace(_MARKER, "") if isinstance(v, str) else v)


# engine_core.ingestion joins an order list to its lines, and reads the order state, only under
# fixed column names. A header the README describes as the order id or the order state
# ("Bill": mã đơn, "Tiến độ": trạng thái đơn) is given the name loading knows, when the
# table has no column loading would take for that role.
KEY_NAMES = {
    "order_id": ("Mã hóa đơn", {"ma_hoa_don", "mahoadon", "order_id", "ma_don", "ma_don_hang", "ma_giao_dich", "so_hd",
                                "so_ct", "ma_chung_tu", "ma_bill", "don_so", "ma_hd", "so_hoa_don", "ma_phieu", "so_phieu",
                                "madonhang", "ma_donhang", "so_chung_tu", "hd", "ma_gd", "magd", "bill_id", "bill_code"}),
    "status": ("Trạng thái", {"trang_thai", "tinh_trang", "status", "ket_qua", "trang_thai_don", "trang_thai_xu_ly"}),
}


def _known_key_names(df: pd.DataFrame, described: dict[str, set[str]]) -> pd.DataFrame:
    folded = {column: strip_accents(str(column)) for column in df.columns}
    renames = {}
    for role, (name, known) in KEY_NAMES.items():
        if any(f in known for f in folded.values()):
            continue
        column = next((c for c, f in folded.items() if f in described.get(role, set())), None)
        if column is not None:
            renames[column] = name
    return df.rename(columns=renames) if renames else df


class LabWorkspace(BusinessWorkspace):
    """BusinessWorkspace that keeps rows whose text merely starts with Tổng / Cộng / Total."""

    def _described_headers(self) -> dict[str, set[str]]:
        """Folded headers the shop README describes as the order id / the order state."""
        if not hasattr(self, "_key_headers"):
            from datamate.ingest.orders import DESCRIBED
            found: dict[str, set[str]] = {role: set() for role in KEY_NAMES}
            readme = load_shop_readme(self.dir_path) if getattr(self, "dir_path", None) else None
            for section in getattr(readme, "sections", None) or []:
                for header, description in section.columns.items():
                    for role in KEY_NAMES:
                        if re.search(DESCRIBED[role], description.strip().lower()):
                            found[role].add(strip_accents(header))
            self._key_headers = found
        return self._key_headers

    def _standardize_sales_table(self, df: pd.DataFrame) -> None:
        df = df.copy()
        has_id = any(c in df.columns for c in ["don_so", "ma_don", "ma_hoa_don", "so_hd", "so_chung_tu", "madonhang", "mahoadon", "ma_don_hang", "ma_donhang", "ma_hd", "so_hoa_don", "ma_phieu", "so_phieu", "ma_bill", "so_phieu_thu", "hd", "stt", "id"])
        if not has_id:
            for alt in ["ma_gd", "magd", "ma_giao_dich", "magiaodich", "so_gd", "sogiaodich", "so_ct", "sochungtu", "ma_ct", "machungtu", "order_code", "order_number", "order_no", "bill_id", "bill_code"]:
                if alt in df.columns:
                    df["ma_don"] = df[alt]
                    break
        has_base = any(c in df.columns for c in ["sl_dv_co_ban", "slquydoi", "quy_ra_dv_le", "quy_doi"])
        if not has_base:
            for alt_base in ["so_luong_quy_doi", "so_luong_qd", "sl_quy_doi", "slqd", "soluongquydoi"]:
                if alt_base in df.columns:
                    df["sl_dv_co_ban"] = df[alt_base]
                    break
        super()._standardize_sales_table(df)

    def _process_and_register(self, tbl_name: str, df: pd.DataFrame, sales_dfs: list) -> None:
        df = _known_key_names(df.copy(), self._described_headers())
        rows = _data_rows(df)
        for column in df.columns:
            if not (df[column].dtype == object or str(df[column].dtype).startswith("str")):
                continue
            protected = df[column].where(~rows, df[column].map(_protect))
            if _text_under_money_name(column, df[column]):
                # four marks: engine_core.ingestion reads a cell as money when 3 letters or fewer are left
                # after its money words, so a short label ("ok") needs them to stay text
                protected = protected.map(lambda v: _MARKER * 4 + v if isinstance(v, str) and not v.startswith(_MARKER) else v)
            # Replace the whole column only when a cell changed: pandas' "str" dtype
            # rejects partial writes, and untouched columns keep their dtype.
            if not protected.equals(df[column]):
                df[column] = protected.astype(object)
        super()._process_and_register(tbl_name, df, sales_dfs)

    def _load(self) -> None:
        super()._load()
        for frame in {id(f): f for f in self.tables.values()}.values():
            _unprotect(frame)
        sales = self.tables.get("sales")
        if sales is not None:
            readme = load_shop_readme(self.dir_path)
            # Order id, status and line amount where loading picked the wrong column, and
            # fee lines (voucher, shipping) out of the items (ingest/orders.py).
            sales, fees = repair(sales, readme, self.tables)
            if fees is not None:
                self.tables["order_fees"] = fees
            # Channel, payment, group, staff and product names the shop records under
            # other column names or lists (ingest/attributes.py).
            sales = fill(sales, self.tables, readme)
            self.tables["sales"] = sales
            self.duckdb_conn.register("sales", sales)
        split = split_toppings(sales) if sales is not None else None
        if split is not None and split is not sales:
            # A drink and its toppings in one cell are separate items: P0 reads the
            # DuckDB table, the rulebook engine reads ws.tables, so both are replaced.
            self.tables["sales"] = split
            self.duckdb_conn.register("sales", split)


def get_lab_workspace(biz_id: str, is_test: bool = False) -> LabWorkspace:
    """Cached LabWorkspace, same layout as engine_core.ingestion.get_workspace."""
    return load_lab_workspace(biz_id, (DATA_TEST_DIR if is_test else DATA_TRAIN_DIR) / "data")


def load_lab_workspace(biz_id: str, data_dir: Path) -> LabWorkspace:
    """Cached LabWorkspace of `data_dir/<biz_id>`, for a question set in any folder."""
    key = f"{biz_id}@{Path(data_dir).resolve()}"
    if key not in _CACHE:
        _CACHE[key] = LabWorkspace(biz_id, Path(data_dir))
    return _CACHE[key]
