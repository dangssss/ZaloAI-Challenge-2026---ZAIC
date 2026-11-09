"""Parse the per-shop README.md that ships with every DataMate data folder.

Each shop folder has a README written by the organisers with a fixed
vocabulary: the files, what every column means ("mã phiếu nhập", "tồn kho
(đơn vị cơ bản)" ...), the last day covered by the data, and unit conversions.
This module turns that text into data; it does not read the data files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from datamate.engine_core.ingestion import strip_accents


@dataclass(frozen=True)
class ColumnSection:
    """One "## Cột trong `file`[, sheet `name`]" block of the README."""

    file_name: str
    sheet: Optional[str]
    columns: dict[str, str]  # raw column header -> organiser description

    @property
    def table_keys(self) -> list[str]:
        """Names under which engine_core.ingestion registers this file or sheet."""
        stem = strip_accents(Path(self.file_name).stem)
        if self.sheet is None:
            return [stem]
        sheet = strip_accents(self.sheet)
        return [f"{stem}_{sheet}", sheet]


@dataclass(frozen=True)
class InlineUnit:
    """A conversion listed in the README itself: 1 <large_unit> = <factor> <base_unit>."""

    product: str
    large_unit: str
    factor: float
    base_unit: str


@dataclass
class ShopReadme:
    shop_id: str
    data_end_date: Optional[str] = None  # "YYYY-MM-DD", the last day with data
    files: list[str] = field(default_factory=list)
    sqlite_tables: list[str] = field(default_factory=list)
    sections: list[ColumnSection] = field(default_factory=list)
    conventions: dict[str, str] = field(default_factory=dict)  # topic -> text
    inline_units: list[InlineUnit] = field(default_factory=list)
    unit_source: Optional[str] = None  # file or table holding the conversion factors
    # Columns named in the conventions, e.g. **Cần trả NCC** là tổng tiền của cả phiếu nhập.
    convention_columns: dict[str, str] = field(default_factory=dict)

    @property
    def has_column_sections(self) -> bool:
        return bool(self.sections)


_END_DATE = re.compile(r"Dữ liệu có đến hết\s+(\d{1,2})/(\d{1,2})/(\d{4})")
_SECTION = re.compile(r"^## Cột trong `(.+?)`(?:, sheet `(.+?)`)?\s*$")
_COLUMN = re.compile(r"^- \*\*(.+?)\*\*: (.+)$")
_FILE = re.compile(r"^- `(.+?)`")
_TOPIC = re.compile(r"^- \*\*(.+?)\*\*: ?(.*)$")
_INLINE_UNIT = re.compile(r"^\s+- (.+): 1 (.+?) = ([\d.,]+) (.+?)\s*$")
_LISTED_UNIT = re.compile(r"(?P<items>[^;:]+?) bán theo (?P<big>[\wÀ-ỹ]+),\s*1 (?P=big) = (?P<n>[\d.,]+) (?P<base>[\wÀ-ỹ]+)")
_UNIT_SOURCE = re.compile(r"hệ số quy đổi ở (?:bảng |sheet )?`(.+?)`")
_CONVENTION_COLUMN = re.compile(r"(?:\*\*(.+?)\*\*|`([\w.]+)`) là ([^;.]+)")


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def parse_shop_readme(text: str, shop_id: str = "") -> ShopReadme:
    """Parse README text; unknown lines are ignored rather than guessed."""
    readme = ShopReadme(shop_id=shop_id)
    match = _END_DATE.search(text)
    if match:
        day, month, year = (int(part) for part in match.groups())
        readme.data_end_date = f"{year:04d}-{month:02d}-{day:02d}"

    heading = ""
    current: Optional[tuple[str, Optional[str], dict[str, str]]] = None
    topic: Optional[str] = None
    for line in text.splitlines():
        section = _SECTION.match(line)
        if section or line.startswith("## "):
            if current is not None:
                readme.sections.append(ColumnSection(*current))
                current = None
            topic = None
            if section:
                current = (section.group(1), section.group(2), {})
                heading = "columns"
            else:
                heading = line[3:].strip()
            continue
        if current is not None:
            column = _COLUMN.match(line)
            if column:
                current[2][column.group(1).strip()] = column.group(2).strip()
            continue
        if heading == "File":
            file_line = _FILE.match(line)
            if file_line:
                readme.files.append(file_line.group(1))
        elif heading == "Bảng":
            readme.sqlite_tables.extend(re.findall(r"`(.+?)`", line))
        elif heading == "Quy ước":
            unit = _INLINE_UNIT.match(line)
            if unit and topic == "Quy đổi đơn vị":
                readme.inline_units.append(InlineUnit(
                    product=unit.group(1).strip(),
                    large_unit=unit.group(2).strip(),
                    factor=_number(unit.group(3)),
                    base_unit=unit.group(4).strip(),
                ))
                continue
            topic_line = _TOPIC.match(line)
            if topic_line:
                topic = topic_line.group(1).strip()
                body = topic_line.group(2).strip()
                readme.conventions[topic] = body
                for listed in _LISTED_UNIT.finditer(body):
                    # "A, B, C bán theo bó, 1 bó = 10 cây": every listed item has that conversion
                    for product in re.split(r",\s*|\s+và\s+", listed.group("items")):
                        if product.strip():
                            readme.inline_units.append(InlineUnit(product=product.strip(), large_unit=listed.group("big").strip(),
                                                                  factor=_number(listed.group("n")), base_unit=listed.group("base").strip()))
                source = _UNIT_SOURCE.search(body)
                if source:
                    readme.unit_source = source.group(1)
                for bold, code, phrase in _CONVENTION_COLUMN.findall(body):
                    readme.convention_columns[bold or code] = phrase.strip()
            elif topic and line.strip() and not line.startswith("- "):
                readme.conventions[topic] += " " + line.strip()
    if current is not None:
        readme.sections.append(ColumnSection(*current))
    return readme


def load_shop_readme(shop_dir: Path) -> Optional[ShopReadme]:
    """Read <shop_dir>/README.md, or None when the shop has none."""
    path = Path(shop_dir) / "README.md"
    if not path.is_file():
        return None
    return parse_shop_readme(path.read_text(encoding="utf-8", errors="ignore"), Path(shop_dir).name)
