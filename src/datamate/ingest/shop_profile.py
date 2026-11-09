"""Shop profile: every table and column of one shop, described the organiser's way.

Built from the shop README (column sections, or the fallback vocabulary for the
export formats whose README lists no columns) and the loaded files. Nothing here
is specific to an industry: a new shop is profiled the same way, so the query
parser can see its tables and the organiser's description of every column.

    profile = build_profile(ws)
    profile.tables["raw_so_chi_tiet_ban_hang"].columns[0].description
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import parse_date_str, parse_numeric, strip_accents
from datamate.ingest.canonical_views import FALLBACK_SECTIONS, get_canonical_views, role_for
from datamate.ingest.shop_readme import ColumnSection, ShopReadme, load_shop_readme

# Tables engine_core.ingestion derives from the files; the profile lists the files themselves.
DERIVED_TABLES = {"sales", "sales_canonical"}
# Organiser descriptions that mark the sales register itself (rows of orders or order lines).
SALES_DESCRIPTIONS = {"trạng thái đơn", "ngày bán", "thành tiền sau giảm"}
# Canonical view kind (canonical_views) -> business view of the semantic layer that covers it.
COVERING_VIEWS = {"purchase_header": "purchase_lines", "purchase_lines": "purchase_lines", "lots": "lots",
                  "payments": "payments", "catalog": "products", "units": "products", "customers": "customers",
                  "order_info": "orders", "inventory": "stock", "sales_lots": "lots"}
SAMPLE_SIZE = 400
SAMPLE_VALUES = 5
TYPE_SHARE = 0.9  # share of sampled values that must parse for a column to get that type
DATE_WORDS = re.compile(r"^(ngay|thoi diem|thoi gian|han |hsd|ngay gio)")
# Shapes of cell text: a number (1.250.000, 50k, 1tr2) or a date (dd/mm/yyyy, yyyy-mm-dd hh:mm).
NUMBER_TEXT = re.compile(r"^[-+]?\d[\d.,\s]*(?:k|tr|triệu|trieu|đ|d|đồng|dong|vnd)?\d*$")
DATE_TEXT = re.compile(r"^\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}(?:[ t]\d{1,2}:\d{2}(?::\d{2})?)?$")


@dataclass
class ColumnInfo:
    name: str                  # SQL column name in the profiled table
    description: Optional[str]  # organiser description, None when the README gives none
    role: Optional[str]        # shared role from the organiser vocabulary (canonical_views.role_for)
    kind: str                  # "number", "date" or "text"
    samples: list[str] = field(default_factory=list)
    distinct: int = 0
    filled: float = 0.0        # share of non-empty cells


@dataclass
class TableInfo:
    name: str                  # SQL name, raw_<table>
    source: str                # file (and sheet) or sqlite table it came from
    rows: int
    columns: list[ColumnInfo]
    documented: bool           # the README (or the fallback vocabulary) describes its columns
    date_column: Optional[str] = None
    covered_by: Optional[str] = None  # business view built from this table; the parser uses the view instead

    def column(self, name: str) -> Optional[ColumnInfo]:
        return next((c for c in self.columns if c.name == name), None)


@dataclass
class ShopProfile:
    shop_id: str
    data_start: Optional[str]
    data_end: Optional[str]
    tables: dict[str, TableInfo]
    frames: dict[str, pd.DataFrame]          # typed copies of the raw tables, same keys as `tables`
    conventions: dict[str, str]              # README "Quy ước" topics
    readme_complete: bool                    # every listed file is described: what is not described is not recorded

    def own_tables(self) -> list[TableInfo]:
        """Raw tables holding information no business view covers (deliveries, payment terms, ...)."""
        return [t for t in self.tables.values() if t.covered_by is None]

    def describe(self, max_samples: int = 3) -> str:
        """Compact text of the schema for the query parser prompt."""
        lines = [f"Shop {self.shop_id}: dữ liệu từ {self.data_start} đến {self.data_end}."]
        for table in self.own_tables():
            lines.append(f"Bảng {table.name} ({table.source}, {table.rows} dòng)"
                         + (f", cột ngày: {table.date_column}" if table.date_column else ""))
            for col in table.columns:
                text = f"  - {col.name} [{col.kind}]"
                if col.description:
                    text += f": {col.description}"
                if col.kind == "text" and col.samples:
                    text += " | vd: " + "; ".join(col.samples[:max_samples])
                lines.append(text)
        return "\n".join(lines)


def _sql_name(text: str) -> str:
    name = re.sub(r"[^0-9a-z_]+", "_", strip_accents(str(text)).lower()).strip("_")
    return name if name and not name[0].isdigit() else f"c_{name}"


def _number(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and pd.isna(value)) or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(parse_numeric(text))
    except (TypeError, ValueError):
        return None


def _iso_date(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text[:10]) and (len(text) == 10 or text[10] in " T"):
        return text[:10]
    return parse_date_str(value)[0]


def _column_kind(values: pd.Series, description: Optional[str]) -> str:
    sample = values.dropna()
    sample = sample[sample.astype(str).str.strip() != ""].head(SAMPLE_SIZE)
    if sample.empty:
        return "text"
    folded = strip_accents(description or "").replace("_", " ")
    texts = sample.astype(str).str.strip().str.lower()
    looks_dated = texts.str.match(DATE_TEXT).mean() >= TYPE_SHARE
    if pd.api.types.is_datetime64_any_dtype(sample) or looks_dated or DATE_WORDS.match(folded):
        if sample.map(_iso_date).notna().mean() >= TYPE_SHARE:
            return "date"
    numeric = pd.api.types.is_numeric_dtype(sample) and not pd.api.types.is_bool_dtype(sample)
    if numeric or texts.str.match(NUMBER_TEXT).mean() >= TYPE_SHARE:
        # Codes made of digits stay text: they are names, not quantities.
        return "text" if re.match(r"^(ma|so dien thoai|bien so)", folded) else "number"
    return "text"


def _typed(values: pd.Series, kind: str) -> pd.Series:
    """Column converted to its kind; conversion runs once per distinct value."""
    if kind == "number":
        numeric = pd.to_numeric(values, errors="coerce")
        rest = numeric.isna() & values.notna()
        if rest.any():
            numeric[rest] = values[rest].map(_number)
        return numeric.astype(float)
    if kind == "date":
        uniques = {v: _iso_date(v) for v in values.dropna().unique()}
        return values.map(uniques)
    return values.map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip())


def _sections(readme: Optional[ShopReadme], ws: Any) -> list[ColumnSection]:
    if readme and readme.sections:
        return list(readme.sections)
    return [ColumnSection(key, None, columns) for key, columns in FALLBACK_SECTIONS.items() if key in ws.tables]


def _locate(ws: Any, section: ColumnSection) -> tuple[Optional[str], Optional[pd.DataFrame]]:
    """Loaded table of a README section; numbered parts (List_1, List_2) are joined."""
    name = next((key for key in section.table_keys if key in ws.tables), None)
    if name:
        return name, ws.tables[name]
    stem = section.table_keys[0]
    parts = sorted(t for t in ws.tables if re.fullmatch(rf"{re.escape(stem)}_\d+", t))
    if parts:
        return stem, pd.concat([ws.tables[t] for t in parts], ignore_index=True)
    return None, None


def _profile_table(name: str, source: str, frame: pd.DataFrame, descriptions: dict[str, str],
                   documented: bool) -> tuple[TableInfo, pd.DataFrame]:
    columns, typed = [], {}
    for raw in frame.columns:
        if str(raw).startswith("_"):
            continue  # loader bookkeeping (_sheet, __hour_x ...)
        column = _sql_name(raw)
        if column in typed:
            continue
        description = descriptions.get(column)
        kind = _column_kind(frame[raw], description)
        values = _typed(frame[raw], kind)
        typed[column] = values
        filled = values.notna() & (values.astype(str).str.strip() != "")
        distinct = values[filled].astype(str).value_counts()
        columns.append(ColumnInfo(name=column, description=description,
                                  role=role_for(description) if description else None, kind=kind,
                                  samples=[str(v) for v in distinct.index[:SAMPLE_VALUES]],
                                  distinct=int(distinct.size), filled=round(float(filled.mean()), 3) if len(frame) else 0.0))
    out = pd.DataFrame(typed, index=frame.index).reset_index(drop=True)
    # Columns the README describes but the file lacks are noted as absent, never invented.
    date_column = next((c.name for c in columns if c.kind == "date" and c.description
                        and strip_accents(c.description).replace("_", " ").startswith(("ngay", "thoi diem"))),
                       next((c.name for c in columns if c.kind == "date"), None))
    return TableInfo(name=name, source=source, rows=len(out), columns=columns,
                     documented=documented, date_column=date_column), out


def build_profile(ws: Any) -> ShopProfile:
    """Profile of every file the shop shipped, with the organiser's column descriptions."""
    readme = load_shop_readme(ws.dir_path)
    views = get_canonical_views(ws)
    tables: dict[str, TableInfo] = {}
    frames: dict[str, pd.DataFrame] = {}
    used: set[int] = set()
    for section in _sections(readme, ws):
        name, frame = _locate(ws, section)
        if frame is None or id(frame) in used:
            continue
        used.add(id(frame))
        descriptions = {_sql_name(header): text for header, text in section.columns.items()}
        source = section.file_name + (f", sheet {section.sheet}" if section.sheet else "")
        info, typed = _profile_table(f"raw_{name}", source, frame, descriptions, documented=True)
        tables[info.name], frames[info.name] = info, typed
    seen_shapes = {(len(f), tuple(f.columns)) for f in frames.values()}
    for name, frame in ws.tables.items():
        if name in DERIVED_TABLES or id(frame) in used or f"raw_{name}" in tables:
            continue
        shape = (len(frame), tuple(_sql_name(c) for c in frame.columns if not str(c).startswith("_")))
        if shape in seen_shapes:
            continue  # the same sheet registered under its file and sheet names
        seen_shapes.add(shape)
        used.add(id(frame))
        info, typed = _profile_table(f"raw_{name}", name, frame, {}, documented=False)
        tables[info.name], frames[info.name] = info, typed
    covering = {}
    for kind, names in views.sources.items():
        for name in names:
            for part in name.split("+"):
                covering[f"raw_{re.sub(r'_\d+$', '', part)}"] = COVERING_VIEWS.get(kind)
                covering[f"raw_{part}"] = COVERING_VIEWS.get(kind)
    for info in tables.values():
        descriptions = {(c.description or "").lower() for c in info.columns}
        info.covered_by = "order_lines" if descriptions & SALES_DESCRIPTIONS else covering.get(info.name)
        if info.covered_by is None and not info.documented and re.search(r"hoa_?don|don_?hang|chi_?tiet_?don|ban_?hang", info.name):
            info.covered_by = "order_lines"  # undocumented sales register of a POS export
    meta = views.meta
    return ShopProfile(shop_id=ws.biz_id, data_start=meta.get("sales_min_date"),
                       data_end=meta.get("data_end_date") or meta.get("sales_max_date"),
                       tables=tables, frames=frames,
                       conventions=dict(readme.conventions) if readme else {},
                       readme_complete=bool(meta.get("readme_complete")))


def get_profile(ws: Any) -> ShopProfile:
    """Cached per workspace object."""
    cached = getattr(ws, "_shop_profile", None)
    if cached is None:
        cached = build_profile(ws)
        ws._shop_profile = cached
    return cached
