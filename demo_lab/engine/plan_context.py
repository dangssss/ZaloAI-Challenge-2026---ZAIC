"""Shop data prepared for executing query plans: sales lines, periods, filters, groups.

Everything here follows the rulebook rather than the P0 flags:
* an order is valid when it is neither cancelled nor returned (§1); orders in
  delivery count, so `_is_valid_order` from ingestion is not used;
* identical lines of one order are one line (§8);
* "Phí phục vụ" lines count in revenue but are not products (§3);
* a customer is the customer code when the shop has codes, else the name
  ignoring case and accents; walk-in customers are no customer (§3);
* quantities an export got wrong are rebuilt from the line itself (_repair_quantities).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Optional

import pandas as pd

from app.ingestion import strip_accents
from demo_lab.ingest.canonical_views import CanonicalViews, get_canonical_views, name_key
from demo_lab.question.entity_linker import link
from demo_lab.question.normalizer import fold, fold_tokens

UNRESOLVED_START = "1970-01-01"
WALK_IN_NAMES = {"", "khach le", "khach vang lai", "vang lai", "nan", "none", "khach", "le", "kl", "kh le"}
SERVICE_FEE_KEY = "phi phuc vu"
MORNING_HOURS = range(6, 14)
AFTERNOON_HOURS = range(14, 22)
# qty x price this many times the line amount is a mis-read quantity (1.300.000 for 1,3), not a discount:
# pack sizes and discounts seen in shop data stay below 1 000.
MISREAD_QTY_RATIO = 100_000
# Words a question uses for payment methods and channels, mapped to stored codes.
PAYMENT_WORDS = {
    "tien mat": "cash", "chuyen khoan": "transfer", "ck": "transfer", "vi dien tu": "ewallet",
    "vi": "ewallet", "momo": "ewallet", "cod": "cod", "thu ho": "cod", "ghi no": "debt",
    "no": "debt", "mua chiu": "debt", "the": "card",
}
CHANNEL_WORDS = {
    "tai quay": "store", "tai cua hang": "store", "tai tiem": "store", "tai quan": "store",
    "dien thoai": "phone", "goi dien": "phone", "zalo": "zalo", "san": "san", "tmdt": "san",
    "online": "online", "grab": "grab", "shopee": "shopee",
}


class PlanError(Exception):
    """A plan cannot be executed on this shop; `reason` is reported, the answer abstains."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Period:
    start: str
    end: str
    prev_start: Optional[str] = None
    prev_end: Optional[str] = None


@dataclass
class SalesContext:
    lines: pd.DataFrame
    views: CanonicalViews
    data_start: Optional[str]
    data_end: Optional[str]
    product_codes: dict[str, str] = field(default_factory=dict)  # product key -> code, for ties
    product_names: dict[str, str] = field(default_factory=dict)  # product key -> display name
    order_totals: Optional[pd.Series] = None  # order id -> amount the customer owes for the order
    customer_names: dict[str, str] = field(default_factory=dict)  # customer key -> name from the customer list


def product_key(name: Any) -> str:
    return " ".join(fold_tokens(str(name))) if name is not None else ""


def _customer_keys(sales: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    names = sales["_customer"].fillna("").astype(str).str.strip()
    folded_names = names.map(lambda n: " ".join(t for t in fold_tokens(n) if not t.isdigit()))
    walk_in = folded_names.isin(WALK_IN_NAMES)
    if "_customer_id" in sales and sales["_customer_id"].notna().any():
        ids = sales["_customer_id"].astype("string").str.strip()
        keys = ids.where(ids.notna() & (ids != "") & ~walk_in)
    else:
        keys = folded_names.where(~walk_in)
    return keys, names


ORDER_TIME_DESCRIPTIONS = ("giờ đặt đơn", "thời điểm đặt đơn")


def _hour_of(value: Any) -> Optional[float]:
    """'14:35', '14:35:00', '2025-03-01 14:35' or a time object -> 14.583."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if hasattr(value, "hour") and hasattr(value, "minute"):
        return value.hour + value.minute / 60
    match = re.search(r"(\d{1,2}):(\d{2})", str(value))
    return int(match.group(1)) + int(match.group(2)) / 60 if match else None


def _order_hours(ws: Any, sales: pd.DataFrame, views: CanonicalViews) -> pd.Series:
    """Order hour from the column the shop README calls 'giờ đặt đơn', else ingestion's value."""
    hours = pd.to_numeric(sales["_order_hour"], errors="coerce")
    readme = views.readme
    if readme is None:
        return hours
    from app.ingestion import strip_accents
    for section in readme.sections:
        for raw, description in section.columns.items():
            column = strip_accents(raw)
            if description.lower().startswith(ORDER_TIME_DESCRIPTIONS) and column in sales:
                parsed = sales[column].map(_hour_of)
                if parsed.notna().any():
                    return parsed.where(parsed.notna(), hours)
    return hours


def _convert_to_base(lines: pd.DataFrame, views: Any) -> pd.Series:
    """Quantity in base units (§2): sold qty x the README conversion of the sold unit.

    Lines whose unit has no recorded conversion keep the ingestion value.
    """
    if not views.unit_factors:
        return lines["base_qty"]
    pairs = lines[["product", "unit"]].drop_duplicates()
    factors = {(p, u): views.unit_factors.get((name_key(p), name_key(u))) for p, u in zip(pairs["product"], pairs["unit"])}
    factor = pd.Series([factors[(p, u)] for p, u in zip(lines["product"], lines["unit"])], index=lines.index, dtype=float)
    return (lines["qty"] * factor).where(factor.notna(), lines["base_qty"])


def _repair_quantities(lines: pd.DataFrame) -> None:
    """Fix, in place, two quantity faults of shop exports, from each line's own money columns.

    * A quantity read with a broken decimal mark: qty x price is MISREAD_QTY_RATIO times the
      line amount or more. The quantity is amount / price; the base quantity keeps its ratio.
    * A base-quantity column out of step with its rows: most lines disagree with the
      conversion of their own product and unit, while the column's total equals the sold
      quantity's. The sold quantity is then already in base units.
    """
    price = lines["price"]
    misread = (price > 0) & (lines["amount"] > 0) & (lines["qty"] * price >= MISREAD_QTY_RATIO * lines["amount"])
    if misread.any():
        fixed = (lines.loc[misread, "amount"] / price[misread]).round(3)
        lines.loc[misread, "base_qty"] = lines.loc[misread, "base_qty"] / lines.loc[misread, "qty"] * fixed
        lines.loc[misread, "qty"] = fixed
    ratio = (lines["base_qty"] / lines["qty"]).where(lines["qty"] != 0)
    usual = ratio.groupby([lines["product"], lines["unit"]]).transform(
        lambda r: r.mode().iloc[0] if r.notna().any() else float("nan"))
    off = ((ratio - usual).abs() > 1e-9) & ratio.notna()
    total = lines["qty"].sum()
    if off.mean() > 0.5 and total and abs(lines["base_qty"].sum() - total) <= 0.01 * abs(total):
        lines["base_qty"] = lines["qty"]


def _product_names(sales: pd.DataFrame, views: Any, loaded: pd.Series) -> pd.Series:
    """Item name of each line. When loading left one placeholder name for every line, the
    column the README describes as "tên hàng" is used; without one the shop records no item names."""
    if loaded[loaded != ""].nunique() > 1 or len(loaded) == 0:
        return loaded
    readme = views.readme
    for section in (readme.sections if readme else []):
        for header, description in section.columns.items():
            column = strip_accents(header)
            if description.lower().startswith("tên hàng") and column in sales and sales[column].nunique() > 1:
                return sales[column].fillna("").astype(str).str.strip()
    return pd.Series("", index=loaded.index)


def build_sales_context(ws: Any) -> SalesContext:
    """Sales lines with order-level status, cached on the workspace."""
    cached = getattr(ws, "_sales_context", None)
    if cached is not None:
        return cached
    views = get_canonical_views(ws)
    sales = ws.tables["sales"].drop_duplicates().copy()
    days = pd.to_datetime(sales["_order_date"], errors="coerce")
    order_ids = sales["_order_id"].astype(str).str.strip()
    cancelled = set(order_ids[sales["_is_cancelled"].astype(bool)])
    returned = set(order_ids[sales["_is_returned"].astype(bool)])
    customer_key, customer_name = _customer_keys(sales)
    info = views.views.get("order_info")
    if info is not None and "customer_code" in info and info["customer_code"].notna().any():
        # The order list says which customer placed each order; trust it over the joined sales lines.
        by_order = info.set_index("order_id")["customer_code"]
        customer_key = order_ids.map(by_order).where(order_ids.isin(by_order.index), customer_key)

    def text(column: str) -> pd.Series:
        return sales[column].fillna("").astype(str).str.strip() if column in sales else pd.Series("", index=sales.index)

    lines = pd.DataFrame({
        "order_id": order_ids,
        "day": days.dt.strftime("%Y-%m-%d"),
        "hour": _order_hours(ws, sales, views),
        "amount": pd.to_numeric(sales["_amount"], errors="coerce").fillna(0.0),
        "qty": pd.to_numeric(sales["_qty"], errors="coerce").fillna(0.0),
        "base_qty": pd.to_numeric(sales["_base_qty"], errors="coerce").fillna(pd.to_numeric(sales["_qty"], errors="coerce")).fillna(0.0),
        "cost": pd.to_numeric(sales["_cost"], errors="coerce"),
        "price": pd.to_numeric(sales["_price"], errors="coerce") if "_price" in sales else float("nan"),
        "product": _product_names(sales, views, text("_product")),
        "category": text("_category"),
        "customer_key": customer_key,
        "customer_name": customer_name,
        "staff": text("_seller"),
        "channel": text("_channel"),
        "payment": text("_payment_method"),
        "customer_group": text("_customer_group"),
        "active_ingredient": text("_active_ingredient"),
        "unit": text("_unit"),
    })
    _repair_quantities(lines)
    lines["month"] = lines["day"].str[:7]
    lines["weekday"] = days.dt.day_of_week + 2  # Vietnamese numbering: thứ 2 = Monday ... 8 = Sunday
    lines["product_key"] = lines["product"].map(product_key)
    lines["is_service_fee"] = lines["product_key"].str.contains(SERVICE_FEE_KEY, regex=False)
    lines["order_cancelled"] = lines["order_id"].isin(cancelled)
    lines["order_returned"] = lines["order_id"].isin(returned)
    lines["order_valid"] = ~lines["order_cancelled"] & ~lines["order_returned"]
    lines["base_qty"] = _convert_to_base(lines, views)
    catalog = views.views.get("catalog")
    if catalog is not None and "product" in catalog:
        keyed = catalog.assign(product_key=catalog["product"].map(product_key))
        if (lines["category"] == "").all() and "category" in keyed:
            lines["category"] = lines["product_key"].map(dict(zip(keyed["product_key"], keyed["category"]))).fillna("")
        if (lines["active_ingredient"] == "").all() and "active_ingredient" in keyed:
            lines["active_ingredient"] = lines["product_key"].map(
                dict(zip(keyed["product_key"], keyed["active_ingredient"]))).fillna("")
        if "is_prescription" in keyed:
            lines["prescription"] = lines["product_key"].map(dict(zip(keyed["product_key"], keyed["is_prescription"])))
    customers = views.views.get("customers")
    customer_names: dict[str, str] = {}
    if customers is not None and "customer_name" in customers:
        customer_names = dict(zip(customers["customer_code"].astype(str), customers["customer_name"].astype(str)))
        if (lines["customer_group"] == "").all() and "customer_group" in customers:
            groups = dict(zip(customers["customer_code"].astype(str), customers["customer_group"]))
            mapped = lines["customer_key"].map(groups)
            if mapped.isna().all():  # some exports put names, not codes, in the order's customer field
                by_name = dict(zip(customers["customer_name"].map(product_key), customers["customer_group"]))
                mapped = lines["customer_name"].map(product_key).map(by_name)
            lines["customer_group"] = mapped.fillna("").astype(str)
    product_codes = {}
    if catalog is not None and {"product", "product_code"} <= set(catalog.columns):
        product_codes = {product_key(n): str(c) for n, c in zip(catalog["product"], catalog["product_code"]) if pd.notna(n)}
    names = lines.loc[~lines["is_service_fee"] & (lines["product"] != ""), ["product_key", "product"]].drop_duplicates("product_key")
    valid_days = lines["day"].dropna()
    context = SalesContext(
        lines=lines, views=views,
        data_start=valid_days.min() if len(valid_days) else None,
        data_end=views.meta.get("data_end_date") or (valid_days.max() if len(valid_days) else None),
        product_codes=product_codes, product_names=dict(zip(names["product_key"], names["product"])),
        order_totals=pd.to_numeric(sales["_order_total"], errors="coerce").groupby(order_ids).first(),
        customer_names=customer_names,
    )
    ws._sales_context = context
    return context


def _month_to_date(as_of_date: str) -> Period:
    """'Từ đầu tháng này đến hết hôm nay', compared with the same days of last month (§2)."""
    today = date.fromisoformat(as_of_date)
    last_month_end = today.replace(day=1) - timedelta(days=1)
    last_month_day = min(today.day, last_month_end.day)
    return Period(today.replace(day=1).isoformat(), as_of_date,
                  last_month_end.replace(day=1).isoformat(), last_month_end.replace(day=last_month_day).isoformat())


_PHONE = re.compile(r"[\s,;\-–]*\(?\+?\d[\d .]{7,}\d\)?\s*$")


def customer_display(context: SalesContext, key: Any) -> str:
    """Name to answer with: the customer list's name, else the most usual spelling on orders,
    without a trailing phone number and preferring a spelling with Vietnamese marks."""
    names = context.lines.loc[context.lines["customer_key"] == key, "customer_name"]
    listed = context.customer_names.get(str(key))
    if listed:
        # Every spelling of this customer in the data is the same customer (§8).
        names = pd.concat([pd.Series([listed] * 2), names[names.map(product_key) == product_key(listed)]])
    names = names.map(lambda n: _PHONE.sub("", str(n)).strip())
    names = names[names != ""]
    if names.empty:
        return str(key)
    counts = names.value_counts()
    return max(counts.index, key=lambda n: (fold(n) != n.lower(), not n.isupper(), counts[n]))


def resolve_period(engine: Any, text: str, as_of_date: str) -> Period:
    """Period of a span copied from the question; raises when it cannot be read."""
    timed = re.sub(r"\b([Tt])h(?=\s+(?:này|nay|trước|truoc|ni)\b)", "tháng", text)
    # "từ nay / từ hôm nay đến hết X" starts today.
    today = date.fromisoformat(as_of_date).strftime("%d/%m/%Y")
    timed = re.sub(r"\b(?:từ|tu)\s+(?:hôm nay|hom nay|nay|bây giờ|bay gio)\b", f"từ {today}", timed, flags=re.I)
    if re.search(r"(?:tu|từ)?\s*đầu tháng (?:này|nay|ni)|dau thang (?:nay|ni)", fold(timed) + " " + timed.lower()):
        return _month_to_date(as_of_date)
    scope = engine.resolve(timed, as_of_date)
    start, end = str(scope.start_date), str(scope.end_date)
    if not scope.start_date or start <= UNRESOLVED_START:
        raise PlanError("period_unresolved")
    return Period(start, end, scope.prev_start_date, scope.prev_end_date)


def _shift_year(day: str, years: int) -> str:
    value = date.fromisoformat(day)
    try:
        return value.replace(year=value.year + years).isoformat()
    except ValueError:  # 29 February
        return value.replace(year=value.year + years, day=28).isoformat()


def compare_period(period: Period, kind: str) -> Period:
    """The period a change or difference is measured against."""
    if kind == "same_period_last_year":
        return Period(_shift_year(period.start, -1), _shift_year(period.end, -1))
    if kind in ("previous_period", "same_days_previous_month") and period.prev_start and period.prev_end:
        return Period(period.prev_start, period.prev_end)
    if kind == "previous_period":
        start, end = date.fromisoformat(period.start), date.fromisoformat(period.end)
        if start.day == 1 and (end + timedelta(days=1)).day == 1:  # a whole month: the month before
            prev_end = start - timedelta(days=1)
            return Period(prev_end.replace(day=1).isoformat(), prev_end.isoformat())
        length = (end - start).days + 1
        return Period((start - timedelta(days=length)).isoformat(), (start - timedelta(days=1)).isoformat())
    raise PlanError(f"compare_{kind}_unsupported")


def check_coverage(context: SalesContext, period: Period) -> None:
    """Rulebook §7: a period wholly outside the shop's data is unanswerable."""
    if context.data_start and context.data_end and (period.end < context.data_start or period.start > context.data_end):
        raise PlanError("outside_data")


def _match_codes(value: Any, column: pd.Series, words: dict[str, str]) -> set[str]:
    """Stored values of a categorical column that a question phrase refers to."""
    phrase = " ".join(fold_tokens(str(value)))
    stored = {v for v in column.unique() if v}
    folded = {v: " ".join(fold_tokens(v)) for v in stored}
    wanted = {code for word, code in words.items() if re.search(rf"\b{re.escape(word)}\b", phrase)}
    hits = {v for v, f in folded.items() if f and (f in phrase or phrase in f or any(code in f for code in wanted))}
    return hits


def coded_values(context: SalesContext, field_name: str, value: Any) -> set[str]:
    """Stored payment-method or channel values a question phrase refers to ("điện thoại" → the shop's code).

    Shared by the pandas filters and the SQL engine, so both read a phrase the same way.
    """
    column = "payment" if field_name in ("payment_method", "payment") else "channel"
    codes = _match_codes(value, context.lines[column], PAYMENT_WORDS if column == "payment" else CHANNEL_WORDS)
    if not codes:
        raise PlanError(f"{field_name}_unresolved")
    return codes


def item_key(context: SalesContext, value: Any) -> str:
    """The product key of the item a question names; every spelling and line of that item shares it (§8)."""
    return product_key(resolve_name(value, list(context.product_names.values()), "product"))


def resolve_name(value: Any, names: list[str], label: str) -> str:
    """Name in the shop's data that a question phrase refers to: exact (ignoring marks/case) first."""
    wanted = product_key(value)
    exact = [name for name in names if product_key(name) == wanted]
    if exact:
        return exact[0]
    result = link(wanted, names)
    if result.name is None:
        raise PlanError(f"{label}_unresolved")
    if result.ambiguous:
        raise PlanError(f"{label}_ambiguous")
    return result.name


# Filter fields whose sales column a shop may leave empty everywhere: then it does not record them (§7).
RECORDED_COLUMNS = {"category": "category", "customer_group": "customer_group", "customer": "customer_name",
                    "staff": "staff", "payment_method": "payment", "channel": "channel"}


def require_recorded(column: pd.Series) -> None:
    """§7: a column empty on every line is information the shop does not record, not a name to look up."""
    if not column.dropna().astype(str).str.strip().ne("").any():
        raise PlanError("not_recorded")


def filter_mask(context: SalesContext, item: Any) -> pd.Series:
    """Boolean mask over sales lines for one plan filter."""
    lines = context.lines
    field_name, value = item.field, item.value
    if field_name in RECORDED_COLUMNS:
        column = RECORDED_COLUMNS[field_name]
        require_recorded(lines[column] if column in lines else pd.Series(dtype=object))
    if field_name == "product":
        mask = lines["product_key"] == item_key(context, value)
    elif field_name in ("category", "customer_group"):
        name = resolve_name(value, [n for n in lines[field_name].unique() if n], field_name)
        mask = lines[field_name].map(product_key) == product_key(name)
    elif field_name == "active_ingredient":
        mask = lines["active_ingredient"].map(product_key) == product_key(value)
        if not mask.any():
            raise PlanError("active_ingredient_unresolved")
    elif field_name == "prescription":
        if "prescription" not in lines:
            raise PlanError("prescription_unknown")
        mask = lines["prescription"].fillna(False).astype(bool) == bool(value)
    elif field_name == "size":
        size = fold(str(value)).strip()[:1]
        mask = lines["product"].map(lambda n: fold(n).rstrip().endswith(f"({size})"))
    elif field_name == "unit":
        mask = _base_unit_mask(context, str(value))
    elif field_name == "customer":
        name = resolve_name(value, [n for n in lines["customer_name"].unique() if n], "customer")
        keys = set(lines.loc[lines["customer_name"].map(product_key) == product_key(name), "customer_key"].dropna())
        mask = lines["customer_key"].isin(keys)
    elif field_name == "staff":
        wanted = product_key(value)
        mask = lines["staff"].map(product_key).map(lambda s: bool(s) and (s == wanted or s in wanted or wanted in s))
        if not mask.any():
            raise PlanError("staff_unresolved")
    elif field_name in ("payment_method", "channel"):
        column = "payment" if field_name == "payment_method" else "channel"
        mask = lines[column].isin(coded_values(context, field_name, value))
    elif field_name == "shift":
        # Hours may carry minutes (14.5 = 14:30): compare the range, not whole hours.
        words = fold(str(value)).split()
        hours = MORNING_HOURS if {"morning", "sang"} & set(words) else AFTERNOON_HOURS
        mask = (lines["hour"] >= hours.start) & (lines["hour"] < hours.stop)
    elif field_name == "order_status":
        status = fold(str(value))
        mask = lines["order_cancelled"] if "cancel" in status or "huy" in status else (
            lines["order_returned"] if "return" in status or "tra" in status else lines["order_valid"])
    else:
        raise PlanError(f"filter_{field_name}_unsupported")
    mask = mask.fillna(False).astype(bool)
    return ~mask if item.negate else mask


def _base_unit_mask(context: SalesContext, unit: str) -> pd.Series:
    """§3: only products whose base unit is `unit`."""
    wanted = product_key(unit)
    base_units = dict(context.views.base_units)
    catalog = context.views.views.get("catalog")
    if catalog is not None and {"product", "base_unit"} <= set(catalog.columns):
        base_units.update({product_key(p).replace(" ", "_"): product_key(u).replace(" ", "_")
                           for p, u in zip(catalog["product"], catalog["base_unit"]) if pd.notna(u)})
    lines = context.lines
    # A line sold in the base unit has qty == base_qty: its unit is the base unit.
    plain = lines.loc[(lines["qty"] == lines["base_qty"]) & (lines["unit"] != ""), ["product_key", "unit"]]
    observed = plain.groupby("product_key")["unit"].agg(lambda s: s.mode().iloc[0])
    per_product = {key: base_units.get(key.replace(" ", "_")) or product_key(observed.get(key, "")).replace(" ", "_")
                   for key in lines["product_key"].unique()}
    if not any(per_product.values()):
        raise PlanError("base_unit_unknown")
    return lines["product_key"].map(per_product).fillna("") == wanted.replace(" ", "_")


def resolve_day(engine: Any, text: str, as_of_date: str) -> str:
    """A single day written in the question (e.g. the day of a price change)."""
    period = resolve_period(engine, text, as_of_date)
    return period.start


def period_mask(context: SalesContext, period: Period) -> pd.Series:
    days = context.lines["day"]
    return (days >= period.start) & (days <= period.end)
