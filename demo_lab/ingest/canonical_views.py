"""Canonical views beside `sales`: units, catalog, purchase, inventory, payments.

Columns are mapped by the organiser description written in each shop README
("mã phiếu nhập", "tồn kho (đơn vị cơ bản)" ...), not by guessing from column
names, so new shops with new file layouts map the same way. The views are built
from the tables app.ingestion already loaded; `ws.tables` and the `sales` table
are left untouched, so the P0 solvers behave exactly as before.

Views are registered in the workspace DuckDB connection as cv_<name>.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from app.ingestion import parse_date_str, parse_numeric, strip_accents
from demo_lab.ingest.shop_readme import ColumnSection, ShopReadme, load_shop_readme


# Organiser description -> canonical role. Exact matches first, then prefixes.
EXACT_ROLES: dict[str, str] = {
    "mã phiếu nhập": "receipt_id",
    "ngày nhập": "receipt_date",
    "mã nhà cung cấp": "supplier_code",
    "nhà cung cấp": "supplier",
    "trạng thái phiếu nhập": "receipt_status",
    "số lượng nhập (đơn vị cơ bản)": "base_qty",
    "số lượng nhập": "qty",
    "đơn vị nhập": "unit",
    "tiền nhập của cả dòng": "line_amount",
    "tổng tiền phiếu nhập": "receipt_total",
    "tổng tiền của cả phiếu": "receipt_total",
    "số thứ tự dòng trong phiếu nhập": "line_no",
    "số lô": "lot",
    "hạn sử dụng": "expiry",
    "tồn kho (đơn vị cơ bản)": "stock_base_qty",
    "đơn vị cơ bản": "base_unit",
    "đơn vị tính": "unit",
    "mã hàng": "product_code",
    "tên": "name",
    "nhóm hàng": "category",
    "giá bán hiện tại": "list_price",
    "giá vốn": "cost",
    "thuốc kê đơn": "is_prescription",
    "số lượng": "qty",
    "mã phiếu thu": "payment_id",
    "thời điểm thu": "paid_at",
    "số tiền": "amount",
    "mã đơn": "order_id",
    "mã khách": "customer_code",
    "nhóm khách": "customer_group",
    "tổng tiền đơn": "order_due",
    "ghi chú": "note",
}
PREFIX_ROLES: tuple[tuple[str, str], ...] = (
    ("giá nhập một đơn vị", "unit_price"),
    ("hệ số: số đơn vị cơ bản", "factor_to_base"),
    ("hệ số: 1 đơn vị lớn bằng", "factor_to_next"),
    ("quy đổi đơn vị lớn ra", "conversion_text"),
    ("đơn vị lớn", "large_unit"),
    ("tên hàng", "product"),
    ("hoạt chất", "active_ingredient"),
    ("còn kinh doanh", "active"),
    ("hình thức thanh toán", "payment_method"),
    ("tên gọi khác", "alias"),
    ("số lượng bán lấy từ lô", "lot_sold_qty"),
    ("số lượng khách trả lại", "lot_returned_qty"),
    ("số khách phải trả cho cả đơn", "order_due"),
    ("mã khách", "customer_code"),
    ("khách cần trả cho cả đơn", "order_due"),
)
NUMERIC_ROLES = {
    "qty", "base_qty", "unit_price", "line_amount", "receipt_total", "stock_base_qty",
    "list_price", "cost", "amount", "factor_to_base", "lot_sold_qty", "lot_returned_qty", "order_due",
}
DATE_ROLES = {"receipt_date", "paid_at", "expiry"}
CATALOG_ROLES = {"list_price", "cost", "category", "base_unit", "active_ingredient", "is_prescription", "alias"}


# Seven shops (KiotViet-style DanhSach*, BanHang_* with owner notebooks, and the
# POS sqlite export) list their files without per-column sections. These are
# their column meanings in the organiser vocabulary, taken from READMEs of shops
# exporting the same software and from the shops' own "Quy ước" notes. Used
# only for files that the shop README does not describe. Alternative names of
# one column (shops name columns their own way) map to the same description.
FALLBACK_SECTIONS: dict[str, dict[str, str]] = {
    # KiotViet-style exports (same layout as biz_108/119/120/128 READMEs)
    "danhsachnhaphang": {"ma_nhap_hang": "mã phiếu nhập", "thoi_gian": "ngày nhập", "ma_ncc": "mã nhà cung cấp",
                         "can_tra_ncc": "tổng tiền phiếu nhập", "trang_thai": "trạng thái phiếu nhập", "ghi_chu": "ghi chú"},
    "danhsachchitietnhaphang": {"ma_nhap_hang": "mã phiếu nhập", "stt": "số thứ tự dòng trong phiếu nhập",
                                "ma_hang": "mã hàng", "dvt": "đơn vị tính", "so_luong": "số lượng",
                                "don_gia": "giá nhập một đơn vị (theo đơn vị nhập của dòng)",
                                "lo": "số lô", "han_su_dung": "hạn sử dụng"},
    "danhsachsanpham": {"ma_hang": "mã hàng", "ten_hang": "tên", "nhom_hang3_cap": "nhóm hàng",
                        "gia_ban": "giá bán hiện tại", "dvt": "đơn vị cơ bản", "gia_von": "giá vốn"},
    "baocaotonkho": {"ma_hang": "mã hàng", "ten_hang": "tên hàng", "dvt": "đơn vị cơ bản",
                     "ton_cuoi_ky": "tồn kho (đơn vị cơ bản)"},
    "danhsachdonvitinh": {"ma_hang": "mã hàng", "dvt": "đơn vị lớn (thùng, hộp, tấn...)",
                          "quy_doi": "hệ số: số đơn vị cơ bản trong 1 đơn vị lớn"},
    "danhsachhoadon": {"ma_hoa_don": "mã đơn", "tong_sau_giam_gia": "tổng tiền đơn", "ma_kh": "mã khách"},
    "danhsachkhachhang": {"ma_khach_hang": "mã khách", "ten_khach_hang": "tên", "nhom_khach_hang": "nhóm khách"},
    "soquy": {"ma_phieu": "mã phiếu thu", "thoi_gian": "thời điểm thu", "ma_hoa_don": "mã đơn",
              "phuong_thuc_thanh_toan": "hình thức thanh toán", "gia_tri": "số tiền"},
    # POS sqlite export (tables named in README "## Bảng")
    "phieu_nhap": {"maphieunhap": "mã phiếu nhập", "manhacungcap": "mã nhà cung cấp", "ngaynhapkho": "ngày nhập",
                   "tinhtrang": "trạng thái phiếu nhập", "tonggiatrinhap": "tổng tiền phiếu nhập", "diengiai": "ghi chú"},
    "chi_tiet_nhap": {"maphieunhap": "mã phiếu nhập", "sothutu": "số thứ tự dòng trong phiếu nhập",
                      "mahanghoa": "mã hàng", "donvitinh": "đơn vị tính", "sl": "số lượng",
                      "dongianhap": "giá nhập một đơn vị (theo đơn vị nhập của dòng)",
                      "malo": "số lô", "hansudung": "hạn sử dụng"},
    "san_pham": {"mahanghoa": "mã hàng", "tengoi": "tên", "danhmuc": "nhóm hàng", "donvicoso": "đơn vị cơ bản",
                 "giabanle": "giá bán hiện tại", "giavonhang": "giá vốn"},
    "don_vi_sp": {"mahanghoa": "mã hàng", "donvitinh": "đơn vị lớn (thùng, hộp, tấn...)",
                  "hesoquydoi": "hệ số: số đơn vị cơ bản trong 1 đơn vị lớn"},
    "thanh_toan": {"maphieuthu": "mã phiếu thu", "mahoadon": "mã đơn", "ngaygiothu": "thời điểm thu",
                   "sotienthu": "số tiền", "phuongthuc": "hình thức thanh toán"},
    "khach_hang": {"makhachhang": "mã khách", "tengoi": "tên", "loaikhachhang": "nhóm khách"},
    "don_hang": {"mahoadon": "mã đơn", "tongthanhtoan": "số khách phải trả cho cả đơn", "makhachhang": "mã khách"},
    "lo_hang": {"maphieunhap": "mã phiếu nhập", "mahanghoa": "mã hàng", "malo": "số lô", "hansudung": "hạn sử dụng",
                "slnhapquydoi": "số lượng nhập (đơn vị cơ bản)"},
    "chi_tiet_don_lo": {"mahoadon": "mã đơn", "malo": "số lô", "slquydoi": "số lượng bán lấy từ lô (đơn vị cơ bản)",
                        "sltraquydoi": "số lượng khách trả lại (đơn vị cơ bản)"},
    "thong_tin_thuoc": {"mahanghoa": "mã hàng", "thanhphanchinh": "hoạt chất", "bantheodon": "thuốc kê đơn"},
    # BanHang_* software files and owner notebooks (SoTay_*); names differ per shop
    "banhang_donviquydoi": {"ma_sp": "mã hàng", "ma_vach": "mã hàng", "don_vi": "đơn vị lớn (thùng, hộp, tấn...)",
                            "quy_cach": "đơn vị lớn (thùng, hộp, tấn...)",
                            "bang": "hệ số: số đơn vị cơ bản trong 1 đơn vị lớn"},
    "banhang_hanghoa": {"ma_sp": "mã hàng", "ma_hhoa": "mã hàng", "mon": "tên", "ten_hang_hoa": "tên",
                        "phan_loai": "nhóm hàng", "nhom_hang": "nhóm hàng", "gia": "giá bán hiện tại",
                        "gia_le": "giá bán hiện tại", "gia_von_hien_tai": "giá vốn",
                        "don_vi": "đơn vị cơ bản", "dvt": "đơn vị cơ bản"},
    "banhang_khachhang": {"customer_id": "mã khách", "ma_kh_mua": "mã khách", "ten_kh": "tên",
                          "khach_hang_mua": "tên", "hang": "nhóm khách", "doi_tuong_kh": "nhóm khách",
                          "kieu_khach": "nhóm khách"},
    "banhang_hoadon": {"order_id": "mã đơn", "tong_tien": "số khách phải trả cho cả đơn", "ma_kh_mua": "mã khách"},
    "banhang_tonghop_2025_banhang": {"don_so": "mã đơn", "tong_thanh_toan": "số khách phải trả cho cả đơn"},
    "banhang_tonghop_2026": {"don_so": "mã đơn", "tong_thanh_toan": "số khách phải trả cho cả đơn"},
    "banhang_lohang": {"ma_phieu_nhap": "mã phiếu nhập", "ma_mon": "mã hàng", "lo": "số lô", "hsd": "hạn sử dụng",
                       "sl_nhap_dvt_co_ban": "số lượng nhập (đơn vị cơ bản)"},
    "banhang_bantheolo": {"ma_hoa_don": "mã đơn", "lo": "số lô", "sl_quy_ra_le": "số lượng bán lấy từ lô (đơn vị cơ bản)",
                          "sl_tra_dvt_co_ban": "số lượng khách trả lại (đơn vị cơ bản)"},
    "banhang_thuoc": {"ma_hh": "mã hàng", "hoat_chat": "hoạt chất", "ke_don": "thuốc kê đơn"},
    "banhang_phieuthu": {"phieu_thu": "mã phiếu thu", "ma_thanh_toan": "mã phiếu thu", "ma_bill": "mã đơn",
                         "ma_don": "mã đơn", "thoi_gian_thu": "thời điểm thu", "ngay_tt": "thời điểm thu",
                         "so_tien_thu": "số tiền", "tien_thu": "số tiền", "pttt": "hình thức thanh toán"},
    "sotay_nhaphang": {"so_phieu": "mã phiếu nhập", "ngay_nhap": "ngày nhập", "product": "tên hàng",
                       "dvt_nhap": "đơn vị nhập", "sl_nhap": "số lượng nhập",
                       "gia_nhap": "giá nhập một đơn vị (theo đơn vị nhập của dòng)",
                       "thanh_tien": "tiền nhập của cả dòng", "nha_cung_cap": "nhà cung cấp",
                       "lo": "số lô", "hsd": "hạn sử dụng", "mo_ta": "ghi chú", "luu_y": "ghi chú"},
    "ton_kho": {"id_sp": "mã hàng", "ma_sp": "mã hàng", "hang_hoa": "tên hàng", "ten_hang": "tên hàng",
                "don_vi": "đơn vị cơ bản", "dvt": "đơn vị cơ bản", "ton_kho": "tồn kho (đơn vị cơ bản)"},
    # iPOS / CukCuk POS exports
    "danhsachhoadon": {"ma_hoa_don": "mã đơn", "tong_sau_giam_gia": "số khách phải trả cho cả đơn",
                       "ma_kh": "mã khách", "phuong_thuc_thanh_toan": "hình thức thanh toán"},
    "soquy": {"ma_phieu": "mã phiếu thu", "ma_hoa_don": "mã đơn", "thoi_gian": "thời điểm thu",
              "gia_tri": "số tiền", "phuong_thuc_thanh_toan": "hình thức thanh toán"},
    "danhsachkhachhang": {"ma_kh": "mã khách", "ten_kh": "tên", "nhom_kh": "nhóm khách"},
    "danhsachsanpham": {"ma_san_pham": "mã hàng", "ten_san_pham": "tên", "nhom_san_pham": "nhóm hàng",
                        "gia_ban": "giá bán hiện tại", "gia_von": "giá vốn", "don_vi_tinh": "đơn vị cơ bản"},
    "danhsachdonvitinh": {"ma_san_pham": "mã hàng", "don_vi_lon": "đơn vị lớn (thùng, hộp, tấn...)",
                          "he_so": "hệ số: số đơn vị cơ bản trong 1 đơn vị lớn"},
    "baocaotonkho": {"ma_san_pham": "mã hàng", "ton_cuoi_ky": "tồn kho (đơn vị cơ bản)"},
    "danhsachnhaphang": {"ma_phieu_nhap": "mã phiếu nhập", "ngay_nhap": "ngày nhập", "can_tra_ncc": "tiền nhập của cả phiếu"},
    "danhsachchitietnhaphang": {"ma_phieu_nhap": "mã phiếu nhập", "ma_san_pham": "mã hàng", "don_vi_nhap": "đơn vị nhập",
                                "so_luong": "số lượng nhập", "don_gia": "giá nhập một đơn vị (theo đơn vị nhập của dòng)",
                                "thanh_tien": "tiền nhập của cả dòng"},
}


def role_for(description: str) -> Optional[str]:
    """Canonical role of an organiser column description, or None."""
    text = " ".join(description.lower().split())
    if text in EXACT_ROLES:
        return EXACT_ROLES[text]
    for prefix, role in PREFIX_ROLES:
        if text.startswith(prefix):
            return role
    return None


def name_key(value: Any) -> str:
    """Accent-, case- and punctuation-insensitive key for joining names."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return strip_accents(str(value))


def _iso_date(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    parsed, _ = parse_date_str(value)
    return parsed


def _number(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(parse_numeric(text))
    except (TypeError, ValueError):
        return None


def _keys(frame: pd.DataFrame) -> pd.Series:
    return frame["product_key"] if "product_key" in frame else frame["product"].map(name_key)


@dataclass
class CanonicalViews:
    shop_id: str
    readme: Optional[ShopReadme]
    meta: dict[str, Any] = field(default_factory=dict)
    views: dict[str, pd.DataFrame] = field(default_factory=dict)
    sources: dict[str, list[str]] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    # (product key, unit key) -> number of base units in one such unit
    unit_factors: dict[tuple[str, str], float] = field(default_factory=dict)
    base_units: dict[str, str] = field(default_factory=dict)  # product key -> base unit

    def factor_to_base(self, product: Any, unit: Any) -> Optional[float]:
        """Base units in one `unit` of `product`.

        Rulebook §10: a unit with no conversion row is the base unit (factor 1).
        Returns None only when the product's base unit is known and differs
        from `unit` while no conversion is recorded.
        """
        product_key, unit_key = name_key(product), name_key(unit)
        if (product_key, unit_key) in self.unit_factors:
            return self.unit_factors[(product_key, unit_key)]
        base = self.base_units.get(product_key)
        if not unit_key or base is None or base == unit_key:
            return 1.0
        if not any(key[0] == product_key for key in self.unit_factors):
            return 1.0
        return None

    def stock_at(self, product: Any, day: str, include_cancelled_orders: bool = False) -> Optional[float]:
        """Base-unit stock of `product` at the end of `day`, or None if unknown.

        The README snapshot answers the last data day; otherwise the POS stock
        card or the lot movements answer any day.
        """
        key = name_key(product)
        inventory = self.views.get("inventory")
        if inventory is not None and day == self.meta.get("data_end_date") and "product" in inventory:
            rows = inventory[_keys(inventory) == key]
            if not rows.empty:
                return float(rows["stock_base_qty"].sum())
        ledger = self.views.get("stock_ledger")
        if ledger is not None and "product" in ledger:
            rows = ledger[(_keys(ledger) == key) & (ledger["date"] <= day)]
            return None if rows.empty else float(rows.sort_values(["date", "seq"])["balance"].iloc[-1])
        moves = self.views.get("stock_moves")
        if moves is not None and "product" in moves:
            rows = moves[(_keys(moves) == key) & (moves["date"] <= day)]
            if not include_cancelled_orders:
                rows = rows[~rows["order_cancelled"]]
            return None if rows.empty else float(rows["qty"].sum())
        return None

    def stock_products(self) -> list[str]:
        """Product names that have any stock information."""
        names: set[str] = set()
        for view in ("inventory", "stock_ledger", "stock_moves"):
            frame = self.views.get(view)
            if frame is not None and "product" in frame:
                names.update(frame["product"].dropna().astype(str))
        return sorted(names)


def _labels_count(column: pd.Series) -> int:
    values = column.dropna().astype(str).str.strip()
    return int(values[values != ""].nunique())


def _section_frame(ws: Any, section: ColumnSection) -> tuple[Optional[pd.DataFrame], str, list[str]]:
    """Locate the loaded table of a README section and rename columns to roles."""
    table_name = next((key for key in section.table_keys if key in ws.tables), None)
    frame = ws.tables.get(table_name) if table_name else None
    if frame is None:
        # Long lists split into numbered files: DanhSachHoaDonChiTiet_1, _2 ...
        stem = section.table_keys[0]
        parts = sorted(name for name in ws.tables if re.fullmatch(rf"{re.escape(stem)}_\d+", name))
        if parts:
            frame = pd.concat([ws.tables[name] for name in parts], ignore_index=True)
            table_name = "+".join(parts)
    if frame is None:
        return None, section.table_keys[0], list(section.columns)
    renamed: dict[str, pd.Series] = {}
    missing = []
    for raw, description in section.columns.items():
        role = role_for(description)
        if role is None:
            continue
        column = strip_accents(raw)
        if column not in frame.columns:
            missing.append(raw)
            continue
        if role in renamed and _labels_count(renamed[role]) < 2 <= _labels_count(frame[column]):
            # one constant label ("Cá nhân" on every customer) groups nothing; a column that does wins
            renamed[role] = frame[column].where(frame[column].notna(), renamed[role])
        elif role in renamed:
            renamed[role] = renamed[role].where(renamed[role].notna(), frame[column])
        else:
            renamed[role] = frame[column]
        if role == "paid_at" and f"__hour_{column}" in frame.columns:
            # Loading cuts a datetime cell to its date and keeps the clock in __hour_<column>;
            # cash by shift (§2) is counted by the hour the money was taken.
            renamed["paid_hour"] = frame[f"__hour_{column}"]
    # a group that is missing, or one constant label ("Cá nhân" on every customer), groups nothing
    lacks = lambda role: role not in renamed or _labels_count(renamed[role]) < 2
    wanted = {}
    if renamed.keys() & {"product", "product_code"} and lacks("category"):
        wanted["category"] = "category"  # a product list without its group
    if "customer_code" in renamed and lacks("customer_group"):
        wanted["customer_group"] = "customer_group"  # a customer list without its group
    if wanted:
        # the group column the README does not describe: the column-role model may name one
        # of the undescribed columns, behind a data check (ingest/column_model.py)
        from demo_lab.ingest.attributes import _labels
        from demo_lab.ingest.column_model import model_columns
        described = {strip_accents(raw) for raw in section.columns}
        unnamed = [c for c in frame.columns if not str(c).startswith("_") and c not in described]
        for role, column in model_columns(frame, wanted, section.sheet or section.file_name, _labels, unnamed).items():
            renamed[role] = frame[column]
    out = pd.DataFrame(renamed, index=frame.index).reset_index(drop=True)
    out["_source_table"] = table_name
    return out, table_name, missing


def _kinds(roles: set[str]) -> list[str]:
    """What a README-described table can feed; a catalog may also hold stock."""
    has_product = bool(roles & {"product", "product_code"})
    if roles & {"factor_to_base", "factor_to_next", "conversion_text"}:
        return ["units"]
    if "receipt_id" in roles:
        if not has_product:
            return ["purchase_header"]
        if roles & {"qty", "unit_price", "line_amount"}:
            return ["purchase_lines"]
        return ["lots"]
    if "order_id" in roles:
        if "amount" in roles and roles & {"paid_at", "payment_id"}:
            return ["payments"]
        if "lot" in roles and "lot_sold_qty" in roles:
            return ["sales_lots"]
        if roles & {"order_due", "customer_code"}:
            return ["order_info"]
        return []  # other sales files stay with app.ingestion
    if "customer_code" in roles and "name" in roles:
        return ["customers"]
    kinds = []
    if "stock_base_qty" in roles:
        kinds.append("inventory")
    if (has_product or "name" in roles) and roles & (CATALOG_ROLES - {"base_unit"}):
        kinds.append("catalog")
    return kinds


def _parse_factor(cell: Any) -> tuple[Optional[float], Optional[str]]:
    """'24', 24.0 or '10 vỉ' -> (number, unit or None)."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None, None
    if isinstance(cell, (int, float)):
        return float(cell), None
    match = re.match(r"\s*([\d.,]+)\s*(.*)$", str(cell))
    if not match:
        return None, None
    unit = match.group(2).strip() or None
    return float(match.group(1).replace(",", ".")), unit


def _build_units(views: CanonicalViews, frames: list[pd.DataFrame], catalog: Optional[pd.DataFrame]) -> None:
    rows: list[dict[str, Any]] = []
    readme = views.readme
    if readme:
        for unit in readme.inline_units:
            rows.append({"product": unit.product, "large_unit": unit.large_unit,
                         "factor_to_base": unit.factor, "base_unit": unit.base_unit, "source": "README"})
    pending: list[tuple[str, str, float, Optional[str], Optional[str], str]] = []
    for frame in frames:
        for record in frame.to_dict("records"):
            product = record.get("product") or record.get("name")
            base_unit = record.get("base_unit")
            source = record.get("_source_table")
            if record.get("conversion_text") is not None and not pd.isna(record.get("conversion_text")):
                for large, number, smaller in re.findall(r"1\s+([^=,;]+?)\s*=\s*([\d.,]+)\s*([^,;]+)", str(record["conversion_text"])):
                    pending.append((product, large.strip(), float(number.replace(",", ".")), smaller.strip(), base_unit, source))
                continue
            large = record.get("large_unit")
            if "factor_to_base" in record and record.get("factor_to_base") is not None:
                number = _number(record["factor_to_base"])
                if product and large and number:
                    rows.append({"product": product, "large_unit": large, "factor_to_base": number,
                                 "base_unit": base_unit, "source": source})
            elif "factor_to_next" in record:
                number, unit = _parse_factor(record.get("factor_to_next"))
                if product and large and number:
                    pending.append((product, large, number, unit, base_unit, source))
    for row in rows:
        views.unit_factors[(name_key(row["product"]), name_key(row["large_unit"]))] = row["factor_to_base"]
        if row.get("base_unit"):
            views.base_units.setdefault(name_key(row["product"]), name_key(row["base_unit"]))
    if catalog is not None and "base_unit" in catalog:
        for record in catalog[["product", "base_unit"]].dropna().to_dict("records"):
            views.base_units.setdefault(name_key(record["product"]), name_key(record["base_unit"]))
    # Chains: a factor may be written in an intermediate unit ("10 vỉ").
    for _ in range(4):
        unresolved = []
        for product, large, number, unit, base_unit, source in pending:
            product_key = name_key(product)
            if base_unit:
                views.base_units.setdefault(product_key, name_key(base_unit))
            base_key = views.base_units.get(product_key)
            if unit is None or name_key(unit) == base_key:
                factor = number
            elif (product_key, name_key(unit)) in views.unit_factors:
                factor = number * views.unit_factors[(product_key, name_key(unit))]
            else:
                unresolved.append((product, large, number, unit, base_unit, source))
                continue
            views.unit_factors[(product_key, name_key(large))] = factor
            rows.append({"product": product, "large_unit": large, "factor_to_base": factor,
                         "base_unit": base_unit or base_key, "source": source})
        if len(unresolved) == len(pending):
            break
        pending = unresolved
    for product, large, *_ in pending:
        views.issues.append(f"units: unresolved conversion {product!r} {large!r}")
    if rows:
        views.views["units"] = pd.DataFrame(rows).drop_duplicates(["product", "large_unit"], keep="last").reset_index(drop=True)


def _merge_catalog(frames: list[pd.DataFrame]) -> Optional[pd.DataFrame]:
    merged: Optional[pd.DataFrame] = None
    for frame in frames:
        frame = frame.copy()
        if "product" not in frame and "name" in frame:
            frame = frame.rename(columns={"name": "product"})
        keep = [c for c in ("product_code", "product", *sorted(CATALOG_ROLES), "active") if c in frame]
        frame = frame[keep]
        if "product_code" in frame:
            frame["product_code"] = frame["product_code"].astype(str).str.strip()
            frame = frame.drop_duplicates("product_code", keep="last")
            key = "product_code"
        elif "product" in frame:
            frame["_key"] = frame["product"].map(name_key)
            frame = frame.drop_duplicates("_key", keep="last")
            key = "_key"
        else:
            continue
        if merged is None:
            merged = frame
            continue
        if key == "_key" and "_key" not in merged and "product" in merged:
            merged["_key"] = merged["product"].map(name_key)
        if key not in merged:
            continue
        merged = merged.merge(frame, on=key, how="outer", suffixes=("", "__new"))
        for column in [c for c in merged.columns if c.endswith("__new")]:
            base = column[: -len("__new")]
            merged[base] = merged[base].where(merged[base].notna(), merged[column]) if base in merged else merged[column]
            merged = merged.drop(columns=column)
    if merged is not None:
        merged = merged.drop(columns=[c for c in ("_key",) if c in merged]).reset_index(drop=True)
        if "is_prescription" in merged:
            merged["is_prescription"] = merged["is_prescription"].map(
                lambda v: None if v is None or (isinstance(v, float) and pd.isna(v))
                else str(v).strip().lower() in {"true", "1", "1.0", "x", "có", "co", "yes"})
    return merged


def _fill_products(frame: pd.DataFrame, catalog: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Fill product name from code (and code from name) through the catalog."""
    if catalog is None or "product" not in catalog:
        return frame
    if "product_code" in catalog:
        code_to_name = dict(zip(catalog["product_code"].astype(str).str.strip(), catalog["product"]))
        name_to_code = {name_key(n): c for c, n in code_to_name.items() if n is not None}
        if "product_code" in frame:
            codes = frame["product_code"].astype(str).str.strip()
            names = codes.map(code_to_name)
            frame["product"] = frame["product"].where(frame["product"].notna(), names) if "product" in frame else names
        elif "product" in frame:
            frame["product_code"] = frame["product"].map(lambda n: name_to_code.get(name_key(n)))
    return frame


def _build_purchase(views: CanonicalViews, lines: list[pd.DataFrame], headers: list[pd.DataFrame],
                    lots: list[pd.DataFrame], catalog: Optional[pd.DataFrame]) -> None:
    detail_frames = lines or lots
    if not detail_frames and not headers:
        return
    detail = pd.concat(detail_frames, ignore_index=True) if detail_frames else None
    header = pd.concat(headers, ignore_index=True) if headers else None
    if header is not None:
        header = header.drop(columns=["_source_table"]).drop_duplicates("receipt_id", keep="last")
    if detail is None:
        purchase = header.copy()
    elif header is not None:
        detail = detail.drop(columns=[c for c in header.columns if c != "receipt_id" and c in detail.columns])
        purchase = detail.merge(header, on="receipt_id", how="left")
        orphans = purchase["receipt_date"].isna().sum() if "receipt_date" in purchase else len(purchase)
        if orphans:
            views.issues.append(f"purchase: {orphans} lines without a matching receipt header")
    else:
        purchase = detail
    purchase = _fill_products(purchase, catalog)
    for role in NUMERIC_ROLES & set(purchase.columns):
        purchase[role] = purchase[role].map(_number)
    for role in DATE_ROLES & set(purchase.columns):
        purchase[role] = purchase[role].map(_iso_date)
    if "base_qty" not in purchase and "qty" in purchase:
        purchase["base_qty"] = [
            None if qty is None or factor is None else qty * factor
            for qty, factor in zip(purchase["qty"], (
                views.factor_to_base(p, u) for p, u in zip(
                    purchase.get("product", pd.Series([None] * len(purchase))),
                    purchase.get("unit", pd.Series([None] * len(purchase))))))
        ]
    if "line_amount" not in purchase and {"qty", "unit_price"} <= set(purchase.columns):
        purchase["line_amount"] = purchase["qty"] * purchase["unit_price"]
    if "receipt_total" not in purchase and "line_amount" in purchase and "receipt_id" in purchase:
        purchase["receipt_total"] = purchase.groupby("receipt_id")["line_amount"].transform(
            lambda s: s.sum(min_count=1))
    status = purchase["receipt_status"].map(name_key) if "receipt_status" in purchase else pd.Series("", index=purchase.index)
    # Vietnamese software writes "Đã huỷ"; the POS export writes English codes.
    purchase["is_cancelled"] = status.str.contains(r"huy|cancel|void", regex=True)
    views.views["purchase"] = purchase.reset_index(drop=True)
    if lots:
        lot_frame = pd.concat(lots, ignore_index=True)
        if header is not None and "receipt_date" not in lot_frame and "receipt_id" in lot_frame:
            lot_frame = lot_frame.merge(header[[c for c in ("receipt_id", "receipt_date") if c in header]],
                                        on="receipt_id", how="left")
        if "receipt_date" not in lot_frame and "receipt_id" in lot_frame and "receipt_date" in purchase:
            # Notebook-style purchase lines carry the receipt date; lots inherit it by receipt.
            dates = purchase.dropna(subset=["receipt_date"]).drop_duplicates("receipt_id").set_index("receipt_id")["receipt_date"]
            lot_frame["receipt_date"] = lot_frame["receipt_id"].map(dates)
        for role in NUMERIC_ROLES & set(lot_frame.columns):
            lot_frame[role] = lot_frame[role].map(_number)
        for role in DATE_ROLES & set(lot_frame.columns):
            lot_frame[role] = lot_frame[role].map(_iso_date)
        views.views["lots"] = _fill_products(lot_frame, catalog)


def _build_inventory(views: CanonicalViews, frames: list[pd.DataFrame], catalog: Optional[pd.DataFrame]) -> None:
    if not frames:
        return
    inventory = pd.concat(frames, ignore_index=True)
    if "product" not in inventory and "name" in inventory:
        inventory = inventory.rename(columns={"name": "product"})
    inventory = _fill_products(inventory, catalog)
    inventory["stock_base_qty"] = inventory["stock_base_qty"].map(_number)
    inventory["snapshot_date"] = views.meta.get("data_end_date")
    keep = [c for c in ("product_code", "product", "base_unit", "stock_base_qty", "snapshot_date", "_source_table") if c in inventory]
    views.views["inventory"] = inventory[keep].reset_index(drop=True)


def _build_stock_ledger(views: CanonicalViews, ws: Any, catalog: Optional[pd.DataFrame],
                        sales_lots: list[pd.DataFrame]) -> None:
    """Stock at any day: POS stock card balances, and per-lot receipts minus lot sales."""
    card = ws.tables.get("the_kho")
    if card is not None and {"mahanghoa", "ngaygiophatsinh", "toncuoi"} <= set(card.columns):
        # README: the_kho.TonCuoi is the balance after that movement, in base units.
        ledger = pd.DataFrame({
            "product_code": card["mahanghoa"].astype(str).str.strip(),
            "date": card["ngaygiophatsinh"].map(_iso_date),
            "seq": range(len(card)),
            "balance": card["toncuoi"].map(_number),
        })
        views.views["stock_ledger"] = _fill_products(ledger, catalog)
        views.sources["stock_ledger"] = ["the_kho"]
    lots = views.views.get("lots")
    if lots is None or not sales_lots or not {"lot", "base_qty", "receipt_date"} <= set(lots.columns):
        return
    sales = ws.tables.get("sales")
    if sales is None or not {"_order_id", "_order_date"} <= set(sales.columns):
        return
    orders = sales.drop_duplicates("_order_id").set_index(sales.drop_duplicates("_order_id")["_order_id"].astype(str).str.strip())
    sold = pd.concat(sales_lots, ignore_index=True)
    sold["order_id"] = sold["order_id"].astype(str).str.strip()
    sold["date"] = sold["order_id"].map(orders["_order_date"])
    sold["order_cancelled"] = sold["order_id"].map(orders["_is_cancelled"]) if "_is_cancelled" in orders else False
    lot_product = lots.drop_duplicates("lot").set_index("lot")
    moves = [pd.DataFrame({"lot": lots["lot"], "date": lots["receipt_date"], "qty": lots["base_qty"].map(_number), "kind": "lot_in"})]
    sold_qty = sold["lot_sold_qty"].map(_number).fillna(0)
    moves.append(pd.DataFrame({"lot": sold["lot"], "date": sold["date"], "qty": -sold_qty,
                               "kind": "lot_sold", "order_cancelled": sold["order_cancelled"]}))
    if "lot_returned_qty" in sold:
        moves.append(pd.DataFrame({"lot": sold["lot"], "date": sold["date"],
                                   "qty": sold["lot_returned_qty"].map(_number).fillna(0),
                                   "kind": "lot_returned", "order_cancelled": sold["order_cancelled"]}))
    frame = pd.concat(moves, ignore_index=True)
    for column in ("product_code", "product"):
        if column in lot_product:
            frame[column] = frame["lot"].map(lot_product[column])
    frame["order_cancelled"] = frame.get("order_cancelled", False)
    frame["order_cancelled"] = frame["order_cancelled"].fillna(False).astype(bool)
    views.views["stock_moves"] = frame
    views.sources["stock_moves"] = ["lots", "sales_lots"]


def _build_customers(views: CanonicalViews, frames: list[pd.DataFrame]) -> None:
    """Customer code -> name (and group) from the shop's customer list."""
    if not frames:
        return
    customers = pd.concat(frames, ignore_index=True).rename(columns={"name": "customer_name"})
    customers["customer_code"] = customers["customer_code"].astype("string").str.strip()
    keep = [c for c in ("customer_code", "customer_name", "customer_group") if c in customers]
    customers = customers[keep].dropna(subset=["customer_code"])
    views.views["customers"] = customers.drop_duplicates("customer_code").reset_index(drop=True)


def _build_order_info(views: CanonicalViews, frames: list[pd.DataFrame]) -> None:
    """Per order: amount the customer owes for the whole order and the customer code."""
    if not frames:
        return
    columns = ["order_id", "order_due", "customer_code"]
    info = pd.concat([frame[[c for c in columns if c in frame]] for frame in frames], ignore_index=True)
    info["order_id"] = info["order_id"].astype(str).str.strip()
    if "order_due" in info:
        info["order_due"] = info["order_due"].map(_number)
    if "customer_code" in info:
        codes = info["customer_code"].astype("string").str.strip()
        info["customer_code"] = codes.where(codes != "")
    views.views["order_info"] = info.drop_duplicates("order_id").reset_index(drop=True)


def _build_payments(views: CanonicalViews, frames: list[pd.DataFrame]) -> None:
    if not frames:
        return
    payments = pd.concat(frames, ignore_index=True)
    payments["amount"] = payments["amount"].map(_number)
    if "paid_at" in payments:
        payments["paid_date"] = payments["paid_at"].map(_iso_date)
        clock = payments["paid_at"].map(_clock_hour)
        hour = pd.to_numeric(payments["paid_hour"], errors="coerce") if "paid_hour" in payments else clock
        payments["paid_hour"] = hour.where(hour.notna(), clock)
    views.views["payments"] = payments.reset_index(drop=True)


def _clock_hour(value: Any) -> Optional[float]:
    """Hour of day (minutes as a fraction) of a timestamp cell; None for a date without a time."""
    if isinstance(value, str):
        match = re.search(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\b", value)
        return int(match.group(1)) + int(match.group(2)) / 60 if match else None
    if isinstance(value, (pd.Timestamp, datetime)):
        if value.hour == value.minute == value.second == 0:
            return None  # a bare date: midnight is not a recorded clock
        return value.hour + value.minute / 60
    return None


def build_canonical_views(ws: Any, readme: Optional[ShopReadme] = None) -> CanonicalViews:
    """Build every view the README makes possible for one loaded workspace."""
    if readme is None:
        readme = load_shop_readme(ws.dir_path)
    views = CanonicalViews(shop_id=ws.biz_id, readme=readme)
    sales = ws.tables.get("sales")
    dates = pd.to_datetime(sales["_order_date"], errors="coerce") if sales is not None and "_order_date" in sales else None
    views.meta = {
        "data_end_date": readme.data_end_date if readme else None,
        "sales_min_date": dates.min().strftime("%Y-%m-%d") if dates is not None and dates.notna().any() else None,
        "sales_max_date": dates.max().strftime("%Y-%m-%d") if dates is not None and dates.notna().any() else None,
        "readme_column_sections": len(readme.sections) if readme else 0,
        # Every listed file has a column section: what the README does not
        # describe, the shop does not record (rulebook §7 unanswerable).
        "readme_complete": bool(readme and readme.files and not readme.sqlite_tables and all(
            any(section.file_name == name for section in readme.sections) for name in readme.files)),
        "unit_source": readme.unit_source if readme else None,
    }
    if readme is None:
        views.issues.append("no README.md")
        return views

    sections = list(readme.sections)
    fallback = not sections
    if fallback:
        sections = [ColumnSection(key, None, columns) for key, columns in FALLBACK_SECTIONS.items() if key in ws.tables]
        views.meta["column_source"] = "fallback_vocabulary" if sections else "none"
    else:
        views.meta["column_source"] = "readme"

    grouped: dict[str, list[pd.DataFrame]] = {}
    for section in sections:
        frame, table_name, missing = _section_frame(ws, section)
        label = section.file_name + (f"#{section.sheet}" if section.sheet else "")
        if frame is None:
            views.issues.append(f"{label}: table not loaded by ingestion")
            continue
        if missing and not fallback:  # fallback lists alternative names on purpose
            views.issues.append(f"{label}: columns not found {missing}")
        for kind in _kinds(set(frame.columns)):
            grouped.setdefault(kind, []).append(frame)
            views.sources.setdefault(kind, []).append(table_name)

    catalog = _merge_catalog(grouped.get("catalog", []))
    for frame in grouped.get("units", []):  # POS exports key conversions by product code
        if "product" not in frame and "product_code" in frame and catalog is not None and "product_code" in catalog:
            names = dict(zip(catalog["product_code"].astype(str).str.strip(), catalog["product"]))
            frame["product"] = frame["product_code"].astype(str).str.strip().map(names)
    _build_units(views, grouped.get("units", []), catalog)
    if catalog is not None:
        views.views["catalog"] = catalog
    _build_purchase(views, grouped.get("purchase_lines", []), grouped.get("purchase_header", []),
                    grouped.get("lots", []), catalog)
    _build_inventory(views, grouped.get("inventory", []), catalog)
    _build_stock_ledger(views, ws, catalog, grouped.get("sales_lots", []))
    _build_payments(views, grouped.get("payments", []))
    _build_order_info(views, grouped.get("order_info", []))
    _build_customers(views, grouped.get("customers", []))

    for frame in views.views.values():  # precomputed join key for name lookups
        if "product" in frame and "product_key" not in frame:
            frame["product_key"] = frame["product"].map(name_key)

    conn = getattr(ws, "duckdb_conn", None)
    if conn is not None:
        for name, frame in views.views.items():
            try:
                conn.register(f"cv_{name}", frame)
            except Exception as exc:  # registration is a convenience, not a requirement
                views.issues.append(f"duckdb register cv_{name}: {type(exc).__name__}")
    return views


def get_canonical_views(ws: Any) -> CanonicalViews:
    """Cached per workspace object."""
    cached = getattr(ws, "_canonical_views", None)
    if cached is None:
        cached = build_canonical_views(ws)
        ws._canonical_views = cached
    return cached
