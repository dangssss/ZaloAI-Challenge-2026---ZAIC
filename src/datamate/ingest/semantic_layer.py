"""Business layer of one shop on DuckDB: shared rulebook views plus every raw table.

Business views apply the general rulebook (§1 valid orders, §3 customers and
base units, §8 duplicate lines) once, for every shop and industry:

    order_lines, orders, purchase_lines, payments, products, customers, lots

Raw tables (`raw_<file>`) keep the shop's own columns, typed, with the
organiser's descriptions in the profile. Industry-specific questions (delivery
batches, payment terms, extra columns of a new kind of shop) are answered from
them by generic aggregations, not by industry code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import duckdb
import pandas as pd

from datamate.ingest.canonical_views import name_key as view_key
from datamate.engine.debt import build_orders
from datamate.engine.plan_context import PlanError, SalesContext, build_sales_context, product_key
from datamate.ingest.shop_profile import ShopProfile, get_profile

MORNING_START, AFTERNOON_START, EVENING_START = 6.0, 14.0, 22.0
SIZE_SUFFIX = r"\(\s*([MLml])\s*\)\s*$"  # rulebook: size M / L = name ending in (M) / (L), any case

# Column meanings of the business views, shown to the query parser (rulebook terms).
VIEW_DOCS: dict[str, dict[str, str]] = {
    "order_lines": {
        "_": "mỗi dòng một mặt hàng trong một đơn bán; dòng trùng của cùng đơn đã bỏ (§8)",
        "order_id": "mã đơn", "order_date": "ngày đặt (YYYY-MM-DD)", "month": "tháng YYYY-MM",
        "hour": "giờ đặt, số thập phân (14.5 = 14:30)", "shift": "ca: sáng (06:00–13:59), chiều (14:00–21:59)",
        "weekday": "thứ: 2..7, 8 = chủ nhật", "product": "tên hàng", "product_code": "mã hàng",
        "category": "nhóm hàng", "unit": "đơn vị bán của dòng", "base_unit": "đơn vị cơ bản của mặt hàng (lon, chai, viên, ly...)",
        "size": "size của món: M / L (tên kết thúc bằng (M), (L))", "qty": "số lượng theo đơn vị bán",
        "base_qty": "số lượng quy về đơn vị cơ bản", "amount": "thành tiền dòng sau giảm giá dòng",
        "cost": "giá vốn một đơn vị bán ghi trên dòng", "customer_key": "khách (mã khách, hoặc tên chuẩn hoá); trống = khách lẻ",
        "customer_name": "tên khách ghi trên đơn", "customer_group": "nhóm khách", "staff": "nhân viên bán",
        "channel": "kênh bán", "payment": "hình thức thanh toán ghi trên đơn",
        "active_ingredient": "hoạt chất (nhà thuốc)", "prescription": "thuốc kê đơn (true/false)",
        "status": "trạng thái đơn: hoàn thành / huỷ / trả hàng", "order_valid": "đơn không huỷ, không trả (§1)",
        "order_cancelled": "đơn huỷ", "order_returned": "đơn có trả hàng", "is_service_fee": "dòng phí phục vụ (không phải mặt hàng)",
    },
    "orders": {
        "_": "mỗi dòng một đơn bán",
        "order_id": "mã đơn", "order_date": "ngày đặt", "month": "tháng YYYY-MM", "hour": "giờ đặt",
        "shift": "ca", "weekday": "thứ", "customer_key": "khách; trống = khách lẻ", "customer_name": "tên khách",
        "customer_group": "nhóm khách", "staff": "nhân viên bán", "channel": "kênh bán", "payment": "hình thức thanh toán",
        "status": "trạng thái đơn", "order_valid": "đơn không huỷ, không trả", "order_cancelled": "đơn huỷ",
        "order_returned": "đơn có trả hàng", "revenue": "doanh thu của đơn (§1)", "item_lines": "số dòng mặt hàng",
    },
    "purchase_lines": {
        "_": "mỗi dòng một mặt hàng trong một phiếu nhập",
        "receipt_id": "mã phiếu nhập", "receipt_date": "ngày nhập", "supplier": "nhà cung cấp (tên hoặc mã)",
        "product": "tên hàng", "product_code": "mã hàng", "unit": "đơn vị nhập", "qty": "số lượng nhập theo đơn vị nhập",
        "base_qty": "số lượng nhập quy về đơn vị cơ bản", "unit_price": "giá nhập một đơn vị nhập",
        "line_amount": "tiền nhập của dòng", "receipt_total": "tổng tiền phiếu nhập", "is_cancelled": "phiếu huỷ",
        "lot": "số lô", "expiry": "hạn sử dụng",
    },
    "payments": {"_": "mỗi dòng một lần khách trả tiền cho một đơn", "order_id": "mã đơn", "amount": "số tiền",
                 "paid_date": "ngày thu", "payment_method": "hình thức thanh toán"},
    "products": {"_": "danh mục hàng", "product": "tên hàng", "product_code": "mã hàng", "category": "nhóm hàng",
                 "base_unit": "đơn vị cơ bản", "list_price": "giá bán hiện tại", "cost": "giá vốn một đơn vị cơ bản"},
    "customers": {"_": "danh sách khách", "customer_code": "mã khách", "customer_name": "tên khách",
                  "customer_group": "nhóm khách"},
    "lots": {"_": "lô hàng nhập", "lot": "số lô", "product": "tên hàng", "product_code": "mã hàng",
             "expiry": "hạn sử dụng", "base_qty": "số lượng nhập (đơn vị cơ bản)", "receipt_date": "ngày nhập"},
}
VIEW_DATE_COLUMNS = {"order_lines": "order_date", "orders": "order_date", "purchase_lines": "receipt_date",
                     "payments": "paid_date", "lots": "receipt_date"}


@dataclass
class SemanticLayer:
    shop_id: str
    conn: duckdb.DuckDBPyConnection
    profile: ShopProfile
    context: SalesContext
    views: dict[str, list[str]]     # business view -> its columns (only views this shop has)
    state_views: tuple[str, ...] = ()  # debt and stock views for state_sql (not shown to the parser)

    def columns(self, table: str) -> list[str]:
        if table in self.views:
            return self.views[table]
        info = self.profile.tables.get(table)
        return [c.name for c in info.columns] if info else []

    def date_column(self, table: str) -> Optional[str]:
        if table in VIEW_DATE_COLUMNS:
            return VIEW_DATE_COLUMNS[table]
        info = self.profile.tables.get(table)
        return info.date_column if info else None

    def column_kind(self, table: str, column: str) -> str:
        info = self.profile.tables.get(table)
        if info is not None:
            col = info.column(column)
            return col.kind if col else "text"
        frame = self.conn.execute(f'SELECT "{column}" FROM "{table}" LIMIT 0').df()
        dtype = frame[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            return "bool"
        return "number" if pd.api.types.is_numeric_dtype(dtype) else ("date" if column in VIEW_DATE_COLUMNS.values() else "text")

    def query(self, sql: str, params: Optional[list[Any]] = None) -> pd.DataFrame:
        return self.conn.execute(sql, params or []).df()

    def describe(self) -> str:
        """Schema text for the query parser: business views first, then the shop's own tables."""
        lines = ["Bảng nghiệp vụ chung (đã áp luật chung của rulebook):"]
        for view, columns in self.views.items():
            docs = VIEW_DOCS[view]
            lines.append(f"Bảng {view}: {docs['_']}" + (f", cột ngày: {VIEW_DATE_COLUMNS[view]}" if view in VIEW_DATE_COLUMNS else ""))
            lines += [f"  - {c}: {docs[c]}" for c in columns if c in docs]
        lines += ["", "Bảng gốc riêng của shop (cột và mô tả theo README):", self.profile.describe()]
        return "\n".join(lines)


def _shift(hours: pd.Series) -> pd.Series:
    labels = pd.Series(None, index=hours.index, dtype=object)
    labels[(hours >= MORNING_START) & (hours < AFTERNOON_START)] = "sáng"
    labels[(hours >= AFTERNOON_START) & (hours < EVENING_START)] = "chiều"
    return labels


def _order_lines(context: SalesContext) -> pd.DataFrame:
    lines, views = context.lines, context.views
    status = pd.Series("hoàn thành", index=lines.index)
    status[lines["order_returned"]] = "trả hàng"
    status[lines["order_cancelled"]] = "huỷ"
    out = pd.DataFrame({
        "order_id": lines["order_id"], "order_date": lines["day"], "month": lines["month"],
        "hour": lines["hour"], "shift": _shift(lines["hour"]), "weekday": lines["weekday"],
        # one name per item across spellings, so a group or count by product does not split it (§8)
        "product": lines["product_key"].map(context.product_names).fillna(lines["product"]),
        "product_code": lines["product_key"].map(context.product_codes),
        "product_key": lines["product_key"],  # one key per item across spellings (§8); not shown to the parser
        "category": lines["category"], "unit": lines["unit"],
        "base_unit": lines["product"].map(lambda n: views.base_units.get(view_key(n))),
        "size": lines["product"].str.extract(SIZE_SUFFIX, expand=False).str.upper(),
        "qty": lines["qty"], "base_qty": lines["base_qty"],
        "amount": lines["amount"], "cost": lines["cost"],
        "customer_key": lines["customer_key"], "customer_name": lines["customer_name"],
        "customer_group": lines["customer_group"], "staff": lines["staff"], "channel": lines["channel"],
        "payment": lines["payment"], "active_ingredient": lines["active_ingredient"],
        "prescription": lines["prescription"] if "prescription" in lines else None,
        "status": status, "order_valid": lines["order_valid"], "order_cancelled": lines["order_cancelled"],
        "order_returned": lines["order_returned"], "is_service_fee": lines["is_service_fee"],
    })
    # Empty text means "not recorded" here; NULL keeps it out of groups and filters.
    for column in ("product", "category", "unit", "customer_group", "staff", "channel", "payment", "active_ingredient", "customer_name"):
        out[column] = out[column].where(out[column].astype(str).str.strip() != "", None)
    return out


ORDERS_SQL = """
CREATE VIEW orders AS
SELECT order_id, MIN(order_date) AS order_date, MIN(month) AS month, MIN(hour) AS hour, MIN(shift) AS shift,
       MIN(weekday) AS weekday, MIN(customer_key) AS customer_key, MIN(customer_name) AS customer_name,
       MIN(customer_group) AS customer_group, MIN(staff) AS staff, MIN(channel) AS channel, MIN(payment) AS payment,
       MIN(status) AS status, BOOL_AND(order_valid) AS order_valid, BOOL_OR(order_cancelled) AS order_cancelled,
       BOOL_OR(order_returned) AS order_returned, SUM(amount) AS revenue,
       COUNT(*) FILTER (WHERE NOT is_service_fee) AS item_lines
FROM order_lines GROUP BY order_id
"""


def _business_frames(context: SalesContext) -> dict[str, pd.DataFrame]:
    views = context.views.views
    frames = {"order_lines": _order_lines(context)}
    purchase = views.get("purchase")
    if purchase is not None:
        keep = [c for c in VIEW_DOCS["purchase_lines"] if c in purchase.columns and c != "_"]
        frame = purchase[keep].copy()
        if "supplier" not in frame and "supplier_code" in purchase:
            frame["supplier"] = purchase["supplier_code"]
        frames["purchase_lines"] = frame
    payments = views.get("payments")
    if payments is not None and {"order_id", "amount"} <= set(payments.columns):
        frame = payments[[c for c in ("order_id", "amount", "paid_date", "payment_method") if c in payments]].copy()
        frame["order_id"] = frame["order_id"].astype(str).str.strip()
        frames["payments"] = frame
    catalog = views.get("catalog")
    if catalog is not None and "product" in catalog:
        frames["products"] = catalog[[c for c in VIEW_DOCS["products"] if c in catalog.columns and c != "_"]].copy()
    customers = views.get("customers")
    if customers is not None:
        frames["customers"] = customers[[c for c in ("customer_code", "customer_name", "customer_group") if c in customers]].copy()
    lots = views.get("lots")
    if lots is not None:
        frames["lots"] = lots[[c for c in VIEW_DOCS["lots"] if c in lots.columns and c != "_"]].copy()
    return frames


def _state_frames(context: SalesContext) -> dict[str, pd.DataFrame]:
    """Debt per order (§4) and stock (§5) as the frames the rulebook path uses, for state_sql."""
    frames: dict[str, pd.DataFrame] = {}
    try:
        orders, _ = build_orders(context)
    except PlanError:
        orders = None
    if orders is not None:
        frame = orders.reset_index()[["order_id", "day", "customer_key", "total", "credit", "eligible", "cancelled"]]
        frame = frame.rename(columns={"day": "order_date"})
        frame["order_id"] = frame["order_id"].astype(str).str.strip()
        frames["debt_orders"] = frame
    views = context.views.views
    for source, name, columns in (("inventory", "stock_snapshot", ["product_key", "stock_base_qty"]),
                                  ("stock_ledger", "stock_ledger", ["product_key", "date", "seq", "balance"]),
                                  ("stock_moves", "stock_moves", ["product_key", "date", "qty", "order_cancelled"])):
        frame = views.get(source)
        if frame is None or "product" not in frame:
            continue
        frame = frame.copy()
        if "product_key" not in frame:
            frame["product_key"] = frame["product"].map(view_key)
        if set(columns) <= set(frame.columns):
            frames[name] = frame[columns]
    return frames


def build_layer(ws: Any) -> SemanticLayer:
    profile = get_profile(ws)
    context = build_sales_context(ws)
    conn = duckdb.connect(":memory:")
    for name, frame in profile.frames.items():
        conn.register(name, frame)
    views: dict[str, list[str]] = {}
    for name, frame in _business_frames(context).items():
        conn.register(name, frame)
        views[name] = list(frame.columns)
    conn.execute(ORDERS_SQL)
    views["orders"] = [c for c in VIEW_DOCS["orders"] if c != "_"]
    state = _state_frames(context)
    for name, frame in state.items():
        conn.register(name, frame)
    return SemanticLayer(shop_id=ws.biz_id, conn=conn, profile=profile, context=context,
                         views={v: views[v] for v in VIEW_DOCS if v in views}, state_views=tuple(state))


def get_layer(ws: Any) -> SemanticLayer:
    """Cached per workspace object."""
    cached = getattr(ws, "_semantic_layer", None)
    if cached is None:
        cached = build_layer(ws)
        ws._semantic_layer = cached
    return cached


def name_key(value: Any) -> str:
    """Same folding as the rest of the lab: case, marks and spacing do not matter."""
    return product_key(value)
