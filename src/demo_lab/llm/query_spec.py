"""QuerySpec: what the query parser writes, checked against the shop's real schema.

A spec names a table of the semantic layer (a business view or a raw table of
the shop), a measure (a rulebook metric, or an aggregation of any column), the
period as text copied from the question, filters on real columns and one
operation. Nothing in it is specific to an industry.

    {"answerable": true, "answer_type": "number", "operation": "value",
     "source": "raw_bang_ke_phieu_giao_hang",
     "measure": {"agg": "count_distinct", "column": ["ma_don_hang", "lan_giao"]},
     "periods": [{"text": "tháng 3/2026"}]}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from demo_lab.engine.query_plan import (ANSWER_TYPES, COMPARE_KINDS, COMPARISON_OPS, LOT_COUNT_MEASURES, OPERATION_TYPES,
                                         OPERATIONS)

# Rulebook metrics (general sections and the industry sections of the train rulebook).
METRICS: dict[str, str] = {
    "revenue": "doanh thu: thành tiền dòng của đơn không huỷ, không trả (§1)",
    "order_count": "số đơn không huỷ, không trả (§1)",
    "cancelled_order_count": "số đơn huỷ (§1)",
    "cancel_rate": "% đơn huỷ trong mọi đơn đặt trong kỳ (§1)",
    "avg_order_value": "giá trị trung bình một đơn, làm tròn về đồng (§3)",
    "quantity": "số lượng quy về đơn vị cơ bản, bỏ đơn huỷ, trả, bỏ phí phục vụ (§3)",
    "order_presence": "số đơn hợp lệ có mặt hàng (đếm đơn theo mặt hàng)",
    "active_day_count": "số ngày có đơn hợp lệ của nhóm (khách trung thành nhất, nhân viên chăm chỉ nhất, §3)",
    "customer_count": "số khách có ít nhất một đơn hợp lệ (§1, §3)",
    "gross_profit": "lãi gộp: doanh thu trừ giá vốn ghi trên dòng bán (§5)",
    "net_profit": "lãi ròng / lợi nhuận ròng: lãi gộp trừ mọi khoản trong sổ chi phí của kỳ (§5); không filters",
    "unit_price_on_day": "giá bán một đơn vị cơ bản của mặt hàng ngày D, trước chiết khấu (§5); periods [ngày D], "
                         "filters product",
    "price_change_effect": "% thay đổi số lượng N ngày từ ngày tăng giá so với N ngày trước (§5); "
                           "params {\"date\": {\"text\": ngày tăng giá}, \"window_days\": N}, periods []; "
                           "câu chỉ nói giá mới mà không nói ngày: params {\"new_price\": giá mới (số), \"window_days\": N}",
    "unsold_item_count": "số mặt hàng ế: từng bán trước kỳ, trong kỳ không bán (§5)",
    "purchase_amount": "tiền nhập hàng của các phiếu trong kỳ, bỏ phiếu huỷ (§5)",
    "purchase_receipt_count": "số phiếu nhập, bỏ phiếu huỷ (§5)",
    "purchase_quantity": "số lượng nhập quy về đơn vị cơ bản (§5)",
    "avg_import_price": "giá nhập bình quân theo số lượng nhập, theo đơn vị nhập (§5)",
    "stock_quantity": "tồn lúc hết ngày, đơn vị cơ bản (§2, §5)",
    "stock_value": "giá trị hàng tồn kho hết ngày theo giá vốn trong danh mục, mọi mặt hàng còn tồn (§5); as_of",
    "cash_received": "tiền mặt thu được trong kỳ (báo cáo tiền mặt, thu tiền mặt ca sáng / ca chiều): theo giờ thu "
                     "thực tế, gồm cả tiền khách trả nợ; ca ghi filter shift",
    "expiring_stock_value": "tiền vốn phần còn tồn của lô hết hạn trong khoảng, theo giá nhập lô (§6 nhà thuốc); "
                            "params {\"expiry_between\": \"từ ... đến hết ...\"} hoặc {\"expiry_within_days\": N}; "
                            "đếm số lô / số mặt hàng của các lô đó: operation count_groups, group_by lot | product",
    "nearest_expiry": "hạn dùng sớm nhất của lô còn tồn, chưa quá hạn (§6 nhà thuốc); filters product; answer_type date",
    "debt_outstanding": "nợ còn lại tại hết ngày X (§4)",
    "debtor_count": "số khách còn nợ tại hết ngày X (§4)",
    "debt_added": "nợ thêm trong kỳ (§4)",
    "debt_repaid": "tiền trả nợ / thu nợ trong kỳ (§4)",
    "debt_age_amount": "nợ còn lại của các đơn có tuổi nợ thoả having (§4): \"đơn đặt quá / hơn N ngày\" -> "
                       "having {\"op\": \">\", \"value\": N}",
}
AGGREGATIONS = ("sum", "avg", "min", "max", "count", "count_distinct")
FILTER_OPS = ("=", "!=", ">", ">=", "<", "<=", "contains", "in")


@dataclass
class Condition:
    column: str
    value: Any
    op: str = "="
    negate: bool = False


@dataclass
class Measure:
    metric: Optional[str] = None
    agg: Optional[str] = None
    columns: list[str] = field(default_factory=list)  # empty for count(*)


@dataclass
class QuerySpec:
    answer_type: str
    operation: Optional[str] = None
    answerable: bool = True
    reason: Optional[str] = None
    source: str = "order_lines"
    measure: Measure = field(default_factory=Measure)
    periods: list[dict[str, str]] = field(default_factory=list)
    as_of: Optional[dict[str, str]] = None
    date_column: Optional[str] = None
    filters: list[Condition] = field(default_factory=list)
    part_filters: list[Condition] = field(default_factory=list)
    series: list[list[Condition]] = field(default_factory=list)
    group_by: Optional[str] = None
    k: Optional[int] = None
    order: str = "desc"
    having: Optional[dict[str, Any]] = None
    compare: Optional[dict[str, Any]] = None
    measures: list[Measure] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


def _known(value: Any, vocabulary: Any) -> bool:
    return isinstance(value, str) and value in vocabulary


def _span(value: Any) -> Optional[dict[str, str]]:
    if isinstance(value, str) and value.strip():
        return {"text": value.strip()}
    if isinstance(value, dict) and isinstance(value.get("text"), str) and value["text"].strip():
        return {"text": value["text"].strip()}
    return None


def _conditions(raw: Any, columns: list[str], errors: list[str], label: str) -> list[Condition]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        errors.append(f"{label} must be a list")
        return []
    out = []
    for item in raw:
        column = item.get("column", item.get("field")) if isinstance(item, dict) else None
        if not isinstance(item, dict) or not isinstance(column, str) or "value" not in item:
            errors.append(f"{label}: invalid condition {item!r}")
            continue
        if column not in columns:
            errors.append(f"{label}: column {column!r} not in table")
            continue
        op = item.get("op", "=")
        if not _known(op, FILTER_OPS):
            errors.append(f"{label}: op {op!r} not in {FILTER_OPS}")
            continue
        out.append(Condition(column, item["value"], op, bool(item.get("negate", False))))
    return out


def _measure(raw: Any, columns: list[str], errors: list[str]) -> Measure:
    if isinstance(raw, str):
        raw = {"metric": raw}
    if not isinstance(raw, dict):
        errors.append("measure must be an object")
        return Measure()
    if raw.get("metric") is not None:
        if not _known(raw["metric"], METRICS):
            errors.append(f"unknown metric {raw['metric']!r}")
        return Measure(metric=raw.get("metric") if _known(raw.get("metric"), METRICS) else None)
    agg = raw.get("agg")
    if not _known(agg, AGGREGATIONS):
        errors.append(f"agg {agg!r} not in {AGGREGATIONS}")
        return Measure()
    picked = raw.get("column", raw.get("columns"))
    picked = [] if picked in (None, "*") else ([picked] if isinstance(picked, str) else picked)
    if not isinstance(picked, list) or any(not _known(c, columns) for c in picked):
        errors.append(f"measure columns {picked!r} not in table")
        return Measure()
    if agg not in ("count", "count_distinct") and len(picked) != 1:
        errors.append(f"agg {agg} needs exactly one column")
    return Measure(agg=agg, columns=picked)


def parse_spec(raw: Any, tables: dict[str, list[str]]) -> tuple[Optional[QuerySpec], list[str]]:
    """Check a parser output against the shop schema (`tables`: table -> columns).

    Returns (spec, errors); spec is None when anything is wrong. Never raises on
    malformed input.
    """
    if not isinstance(raw, dict):
        return None, ["spec is not an object"]
    errors: list[str] = []
    answer_type = raw.get("answer_type")
    if not _known(answer_type, ANSWER_TYPES):
        errors.append(f"answer_type {answer_type!r} not in {ANSWER_TYPES}")
    if raw.get("answerable", True) is False:
        reason = raw.get("reason") if isinstance(raw.get("reason"), str) else None
        return (QuerySpec("unanswerable", answerable=False, reason=reason), []) if answer_type == "unanswerable" or not errors \
            else (None, errors)
    source = raw.get("source", "order_lines")
    if not _known(source, tables):
        return None, errors + [f"source {source!r} is not a table of this shop"]
    columns = tables[source]
    operation = raw.get("operation")
    if not _known(operation, OPERATIONS):
        errors.append(f"operation {operation!r} not in {tuple(OPERATIONS)}")
    elif _known(answer_type, ANSWER_TYPES) and answer_type not in OPERATION_TYPES[operation]:
        errors.append(f"operation {operation} cannot answer type {answer_type}")
    measure = _measure(raw.get("measure"), columns, errors)
    periods = [_span(p) for p in (raw.get("periods") or [])] if isinstance(raw.get("periods") or [], list) else None
    if periods is None or any(p is None for p in periods):
        errors.append("periods must be [{'text': span}]")
        periods = []
    group_by = raw.get("group_by")
    counts_lots = operation == "count_groups" and measure.metric in LOT_COUNT_MEASURES and group_by in ("lot", "product")
    if group_by is not None and not _known(group_by, columns) and not counts_lots:
        errors.append(f"group_by {group_by!r} not in table")
    needs_group = ("argmax", "argmin", "top_k", "count_groups", "share_of_groups", "table", "average_per_group", "list_items")
    if operation in needs_group and not group_by:
        errors.append(f"operation {operation} needs group_by")
    k = raw.get("k")
    if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k <= 0):
        errors.append("k must be a positive integer")
    if operation == "top_k" and not isinstance(k, int):
        errors.append("top_k needs k")
    having = raw.get("having")
    if having is not None and (not isinstance(having, dict) or not _known(having.get("op"), COMPARISON_OPS)
                               or not isinstance(having.get("value"), (int, float)) or isinstance(having.get("value"), bool)):
        errors.append(f"invalid having {having!r}")
    if operation in ("count_groups", "share_of_groups") and not isinstance(having, dict) and not counts_lots:
        errors.append(f"operation {operation} needs having")
    compare = raw.get("compare")
    if operation in ("change_pct", "difference"):
        if not isinstance(compare, dict) or not _known(compare.get("kind"), COMPARE_KINDS):
            errors.append(f"operation {operation} needs compare.kind in {tuple(COMPARE_KINDS)}")
        elif compare["kind"] == "explicit_period" and _span(compare.get("period")) is None:
            errors.append("compare explicit_period needs period.text")
    compare_filters = _conditions(compare.get("filters"), columns, errors, "compare.filters") if isinstance(compare, dict) else []
    filters = _conditions(raw.get("filters"), columns, errors, "filters")
    part_filters = _conditions(raw.get("part_filters"), columns, errors, "part_filters")
    if operation == "share" and not part_filters:
        errors.append("share needs part_filters")
    if operation != "share" and part_filters:  # only a share reads a part; elsewhere it narrows the rows
        filters, part_filters = filters + part_filters, []
    series_raw = raw.get("series") or []
    series = [_conditions(group, columns, errors, "series") for group in series_raw] if isinstance(series_raw, list) else []
    measures_raw = raw.get("measures") or []
    measures = [_measure(m, columns, errors) for m in measures_raw] if isinstance(measures_raw, list) else []
    params = raw.get("params") or {}
    if not isinstance(params, dict):
        errors.append("params must be an object")
        params = {}
    date_column = raw.get("date_column")
    if date_column is not None and not _known(date_column, columns):
        errors.append(f"date_column {date_column!r} not in table")
    as_of = _span(raw.get("as_of")) if raw.get("as_of") is not None else None
    order = raw.get("order", "desc")
    if errors:
        return None, errors
    if isinstance(compare, dict):
        compare = {**compare, "filters": compare_filters}
    return QuerySpec(answer_type=answer_type, operation=operation, source=source, measure=measure,
                     periods=periods, as_of=as_of, date_column=date_column, filters=filters,
                     part_filters=part_filters, series=series, group_by=group_by, k=k,
                     order=order if order in ("asc", "desc") else "desc", having=having, compare=compare,
                     measures=measures, params=params), []
