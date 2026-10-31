"""Workspace loading for the lab: app.ingestion with two fixes, without editing app/.

Toppings written in the drink's cell are split into their own sales lines
(ingest/toppings.py), for P0 and the rulebook engine alike.

app.ingestion drops every row where some text cell *starts with* "Tổng", "Cộng"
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

from app.config import DATA_TEST_DIR, DATA_TRAIN_DIR
from app.ingestion import BusinessWorkspace
from demo_lab.ingest.toppings import split_toppings

_STARTS_LIKE_SUMMARY = re.compile(r"^\s*(?:t[oổ]ng|c[oộ]ng|total|grand\s*total)\b", re.IGNORECASE)
# A real subtotal label: "Tổng", "Tổng cộng", "Cộng:", "TỔNG NGÀY 01/02", "Tổng tháng 3", "Total" ...
_SUMMARY_LABEL = re.compile(
    r"^\s*(?:(?:t[oổ]ng|c[oộ]ng)(?:\s+(?:c[oộ]ng|ti[eề]n|s[oố]|ng[aà]y|th[aá]ng|n[aă]m|tu[aầ]n|qu[yý]|đ[oơ]n|don|"
    r"h[oó]a\s*đ[oơ]n|hoa\s*don|ca|kỳ|ky)\b.*)?\s*[:：]?|(?:grand\s*)?total\b.*)\s*$",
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


def _unprotect(frame: pd.DataFrame) -> None:
    for column in frame.columns:
        series = frame[column]
        if series.dtype == object or str(series.dtype).startswith("str"):
            if series.astype(str).str.contains(_MARKER, regex=False).any():
                frame[column] = series.map(lambda v: v.replace(_MARKER, "") if isinstance(v, str) else v)


class LabWorkspace(BusinessWorkspace):
    """BusinessWorkspace that keeps rows whose text merely starts with Tổng / Cộng / Total."""

    def _process_and_register(self, tbl_name: str, df: pd.DataFrame, sales_dfs: list) -> None:
        df = df.copy()
        rows = _data_rows(df)
        for column in df.columns:
            if not (df[column].dtype == object or str(df[column].dtype).startswith("str")):
                continue
            protected = df[column].where(~rows, df[column].map(_protect))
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
        split = split_toppings(sales) if sales is not None else None
        if split is not None and split is not sales:
            # A drink and its toppings in one cell are separate items: P0 reads the
            # DuckDB table, the rulebook engine reads ws.tables, so both are replaced.
            self.tables["sales"] = split
            self.duckdb_conn.register("sales", split)


def get_lab_workspace(biz_id: str, is_test: bool = False) -> LabWorkspace:
    """Cached LabWorkspace, same layout as app.ingestion.get_workspace."""
    return load_lab_workspace(biz_id, (DATA_TEST_DIR if is_test else DATA_TRAIN_DIR) / "data")


def load_lab_workspace(biz_id: str, data_dir: Path) -> LabWorkspace:
    """Cached LabWorkspace of `data_dir/<biz_id>`, for a question set in any folder."""
    key = f"{biz_id}@{Path(data_dir).resolve()}"
    if key not in _CACHE:
        _CACHE[key] = LabWorkspace(biz_id, Path(data_dir))
    return _CACHE[key]
