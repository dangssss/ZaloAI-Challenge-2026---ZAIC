"""Query plan: the structured meaning of a DataMate question.

A parser (LLM or rules) turns a question into a Plan; an executor computes the
answer from the canonical views. The parser never writes dates, numbers it
computed, or product names it invented:

* periods are copied as text spans from the question ("tháng 3/2026",
  "tuần trước") and resolved by engine_core.temporal.TemporalEngine;
* names (products, groups, customers, staff ...) are copied as text spans and
  grounded by datamate.question.entity_linker against the shop's own data;
* measures and operations are chosen from the closed lists below, each tied to
  a rulebook definition, so one implementation serves every phrasing.

Example ("Tháng 2/2026 nhóm hải sản chiếm bao nhiêu % doanh thu?"):

    {"answerable": true, "measure": "revenue", "operation": "share",
     "periods": [{"text": "tháng 2/2026"}],
     "part_filters": [{"field": "category", "value": "hải sản"}],
     "answer_type": "percent"}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# What is measured. Comment = rulebook section of the definition.
MEASURES: dict[str, str] = {
    # sales (§1, §3)
    "revenue": "doanh thu: thành tiền dòng hàng của đơn không huỷ, không trả (§1)",
    "order_count": "số đơn không huỷ, không trả (§1)",
    "cancelled_order_count": "số đơn có trạng thái huỷ (§1)",
    "cancel_rate": "% đơn huỷ trong mọi đơn đặt trong kỳ (§1)",
    "avg_order_value": "doanh thu / số đơn, làm tròn về đồng (§3)",
    "quantity": "số lượng quy về đơn vị cơ bản, đơn không huỷ, không trả (§3)",
    "order_presence": "số đơn (không huỷ, không trả) có mặt hàng (§3 ưa chuộng nhất)",
    "active_day_count": "số ngày có phát sinh của nhóm: ngày có ít nhất một đơn hợp lệ (§3 trung thành nhất, chăm chỉ nhất)",
    "customer_count": "số khách có ít nhất một đơn trong kỳ (§1, §3 xác định khách)",
    "gross_profit": "doanh thu trừ giá vốn ghi trên dòng bán (§5)",
    "net_profit": "lãi gộp trừ mọi khoản trong sổ chi phí của tháng (§5)",
    "unit_price_on_day": "đơn giá một đơn vị cơ bản trên dòng bán ngày D, trước chiết khấu (§5)",
    "price_change_effect": "% thay đổi số lượng N ngày từ ngày tăng giá so với N ngày trước (§5)",
    "unsold_item_count": "số mặt hàng ế: từng bán trước kỳ, trong kỳ không bán (§5)",
    # purchase and stock (§5)
    "purchase_amount": "tiền các phiếu nhập trong kỳ, bỏ phiếu huỷ (§5)",
    "purchase_receipt_count": "số phiếu nhập, bỏ phiếu huỷ (nhà cung cấp chính)",
    "purchase_quantity": "số lượng nhập quy về đơn vị cơ bản",
    "avg_import_price": "giá nhập bình quân theo số lượng nhập, theo đơn vị nhập (§5)",
    "stock_quantity": "tồn lúc hết ngày, đơn vị cơ bản (§2, §5)",
    "stock_value": "tồn hết ngày x giá vốn trong danh mục (§5)",
    "cash_received": "tiền mặt thu trong kỳ theo giờ thu thực tế, gồm cả tiền trả nợ; lọc ca theo giờ thu",
    "expiring_stock_value": "giá trị phần còn tồn của lô hết hạn trong N ngày tới, theo giá nhập lô (§6 nhà thuốc)",
    "nearest_expiry": "hạn dùng của lô còn tồn, chưa quá hạn, hết hạn sớm nhất (date, nhà thuốc)",
    "out_of_stock_item_count": "mặt hàng mua về bán, tồn cuối ngày bằng 0 (§5)",
    # debt (§4)
    "debt_outstanding": "nợ còn lại tại hết ngày X, cộng các đơn còn nợ > 0 (§4)",
    "debtor_count": "số khách còn nợ > 0 tại hết ngày X (§4)",
    "debt_added": "nợ thêm trong kỳ (§4)",
    "debt_repaid": "tiền trả nợ / thu nợ trong kỳ (§4)",
    "debt_age_amount": "nợ còn lại của các đơn có tuổi nợ thoả điều kiện (§4)",
    # deliveries (vật liệu xây dựng)
    "delivery_batches": "số đợt giao có ngày giao trong kỳ (§6)",
}

# How the measure becomes an answer.
OPERATIONS: dict[str, str] = {
    "value": "measure trong kỳ với bộ lọc",
    "share": "measure(bộ lọc + part_filters) / measure(bộ lọc), phần trăm",
    "change_pct": "% thay đổi kỳ hỏi so với kỳ so (periods[0] so với compare)",
    "difference": "kỳ/nhóm hỏi trừ kỳ/nhóm so, giữ đơn vị (§1)",
    "argmax": "phần tử của group_by có measure lớn nhất (bằng nhau: theo mã)",
    "argmin": "phần tử của group_by có measure nhỏ nhất",
    "top_k": "k phần tử lớn nhất của group_by, giảm dần (list)",
    "list_values": "measure của từng phần tử group_by / từng kỳ, đúng thứ tự câu hỏi (list)",
    "count_groups": "số phần tử group_by thoả having",
    "share_of_groups": "% phần tử group_by thoả having trong mọi phần tử của kỳ (khách đã mua, đơn hợp lệ ...)",
    "is_increasing": "measure tăng liên tục qua các kỳ (boolean)",
    "table": "bảng group_by với các measures, top k nếu có (table)",
    "average_per_group": "trung bình measure trên mỗi phần tử group_by (vd mỗi thứ X trong kỳ)",
    "list_items": "các phần tử group_by thoả bộ lọc/having, theo thứ tự rulebook §9 (list)",
}

FILTER_FIELDS: dict[str, str] = {
    "product": "mặt hàng (text từ câu, gắn với danh mục)",
    "category": "nhóm hàng",
    "active_ingredient": "hoạt chất (nhà thuốc)",
    "prescription": "thuốc kê đơn: true / false",
    "unit": "chỉ mặt hàng có đơn vị cơ bản là đơn vị này (§3)",
    "size": "size M / L",
    "customer": "khách",
    "customer_group": "nhóm khách",
    "staff": "nhân viên",
    "supplier": "nhà cung cấp",
    "channel": "kênh bán",
    "payment_method": "hình thức thanh toán ghi trên đơn",
    "shift": "ca: morning / afternoon",
    "weekday": "thứ trong tuần: 2..7, chu_nhat, cuoi_tuan",
    "order_status": "cancelled / returned / delivering / completed",
    "expiry_within_days": "lô hết hạn trong N ngày tới",
    "expiry_between": "hạn dùng trong khoảng (text kỳ từ câu hỏi)",
}
# Lots and items in stock can be counted ("có mấy lô / mấy mặt hàng sắp hết hạn"):
# count_groups by lot or product with these measures needs no having.
LOT_COUNT_MEASURES = ("expiring_stock_value", "stock_quantity")
GROUP_BY = ("day", "hour", "weekday", "month", "order", "product", "category", "customer", "customer_group",
            "staff", "supplier", "channel", "payment_method", "shift", "size", "lot")
COMPARE_KINDS: dict[str, str] = {
    "previous_period": "kỳ liền trước cùng độ dài (so với tháng trước, tuần trước)",
    "same_period_last_year": "cùng kỳ năm trước (tháng 2/2026 so với tháng 2/2025)",
    "same_days_previous_month": "cùng các ngày của tháng trước (từ đầu tháng này đến hôm nay)",
    "explicit_period": "kỳ khác ghi trong câu: thêm \"period\": {\"text\": ...}",
    "other_filters": "cùng kỳ, bộ lọc khác: thêm \"filters\" (ca chiều so với ca sáng)",
    "other_measure": "cùng kỳ, thước đo khác: thêm \"measure\"",
}
COMPARISON_OPS = (">=", ">", "<=", "<", "==")
ANSWER_TYPES = ("number", "percent", "date", "boolean", "string", "list", "table", "unanswerable")
OPERATION_TYPES: dict[str, tuple[str, ...]] = {
    "value": ("number", "percent", "date"), "share": ("percent",), "change_pct": ("percent",),
    "difference": ("number",), "argmax": ("string", "date", "number"), "argmin": ("string", "date", "number"),
    "top_k": ("list",), "list_values": ("list",), "count_groups": ("number",), "share_of_groups": ("percent",),
    "is_increasing": ("boolean",), "table": ("table",), "average_per_group": ("number",),
    "list_items": ("list",),
}


@dataclass
class Filter:
    field: str
    value: Any                 # text span from the question, or bool / number for flags
    negate: bool = False       # "không tính phụ kiện", "trừ nhóm X"


@dataclass
class Having:
    op: str
    value: float               # threshold copied from the question, already as a number
    measure: Optional[str] = None  # defaults to the plan measure


@dataclass
class QueryPlan:
    measure: Optional[str]
    operation: Optional[str]
    answer_type: str
    answerable: bool = True
    periods: list[dict[str, str]] = field(default_factory=list)   # [{"text": "..."}], in question order
    filters: list[Filter] = field(default_factory=list)
    part_filters: list[Filter] = field(default_factory=list)      # share: the part
    group_by: Optional[str] = None
    k: Optional[int] = None
    order: str = "desc"
    having: Optional[Having] = None
    compare: Optional[dict[str, Any]] = None                     # {"kind": ..., "period": {...} | "filters": [...]}
    measures: list[str] = field(default_factory=list)           # table columns after the group column
    as_of: Optional[dict[str, str]] = None                      # {"text": "hết ngày 25/04/2026"} for stock/debt
    series: list[list[Filter]] = field(default_factory=list)    # list_values over filter sets, in question order
    params: dict[str, Any] = field(default_factory=dict)        # measure parameters: window_days, date {"text"}, ...


def _known(value: Any, vocabulary: Any) -> bool:
    """Membership that never raises: model output may put a list or object where a name belongs."""
    return isinstance(value, str) and value in vocabulary


def _filters(raw: Any, errors: list[str], label: str) -> list[Filter]:
    out = []
    if raw is not None and not isinstance(raw, list):
        errors.append(f"{label} must be a list")
        return out
    for item in raw or []:
        if not isinstance(item, dict) or not _known(item.get("field"), FILTER_FIELDS) or "value" not in item:
            errors.append(f"{label}: invalid filter {item!r}")
            continue
        out.append(Filter(item["field"], item["value"], bool(item.get("negate", False))))
    return out


def validate_plan(raw: Any) -> tuple[Optional[QueryPlan], list[str]]:
    """Parse and check a plan dict; returns (plan or None, errors)."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return None, ["plan is not an object"]
    answerable = raw.get("answerable", True)
    answer_type = raw.get("answer_type")
    if not _known(answer_type, ANSWER_TYPES):
        errors.append(f"answer_type {answer_type!r} not in {ANSWER_TYPES}")
    if answerable is False:
        if answer_type != "unanswerable":
            errors.append("answerable=false needs answer_type=unanswerable")
        return (QueryPlan(None, None, "unanswerable", answerable=False), errors) if not errors else (None, errors)
    measure, operation = raw.get("measure"), raw.get("operation")
    if not _known(measure, MEASURES):
        errors.append(f"unknown measure {measure!r}")
    if not _known(operation, OPERATIONS):
        errors.append(f"unknown operation {operation!r}")
    elif answer_type not in OPERATION_TYPES[operation]:
        errors.append(f"operation {operation} cannot answer type {answer_type}")
    periods = raw.get("periods") or []
    if not isinstance(periods, list):
        errors.append("periods must be a list")
        periods = []
    if not all(isinstance(p, dict) and isinstance(p.get("text"), str) and p["text"].strip() for p in periods):
        errors.append("periods must be [{'text': span}]")
    group_by = raw.get("group_by")
    if group_by is not None and not _known(group_by, GROUP_BY):
        errors.append(f"unknown group_by {group_by!r}")
    if operation in ("argmax", "argmin", "top_k", "count_groups", "share_of_groups", "table", "average_per_group", "list_items") and not group_by:
        errors.append(f"operation {operation} needs group_by")
    k = raw.get("k")
    if operation in ("top_k", "table") and k is not None and (not isinstance(k, int) or k <= 0):
        errors.append("k must be a positive integer")
    if operation == "top_k" and not isinstance(k, int):
        errors.append("top_k needs k")
    having = None
    if raw.get("having") is not None:
        h = raw["having"]
        if not isinstance(h, dict) or not _known(h.get("op"), COMPARISON_OPS) or not isinstance(h.get("value"), (int, float)):
            errors.append(f"invalid having {h!r}")
        else:
            if h.get("measure") is not None and not _known(h["measure"], MEASURES):
                errors.append(f"unknown having measure {h['measure']!r}")
            having = Having(h["op"], float(h["value"]), h.get("measure"))
    counts_lots = operation == "count_groups" and measure in LOT_COUNT_MEASURES and group_by in ("lot", "product")
    if operation in ("count_groups", "share_of_groups") and having is None and not counts_lots:
        errors.append(f"operation {operation} needs having")
    compare = raw.get("compare")
    if operation in ("change_pct", "difference"):
        if not isinstance(compare, dict) or not _known(compare.get("kind"), COMPARE_KINDS):
            errors.append(f"operation {operation} needs compare.kind in {tuple(COMPARE_KINDS)}")
        elif compare["kind"] == "explicit_period" and not isinstance((compare.get("period") or {}).get("text"), str):
            errors.append("compare explicit_period needs period.text")
        elif compare["kind"] == "other_measure" and not _known(compare.get("measure"), MEASURES):
            errors.append("compare other_measure needs a known measure")
    filters = _filters(raw.get("filters"), errors, "filters")
    part_filters = _filters(raw.get("part_filters"), errors, "part_filters")
    raw_series = raw.get("series") or []
    if not isinstance(raw_series, list):
        errors.append("series must be a list")
        raw_series = []
    series = [_filters(group, errors, "series") for group in raw_series]
    params = raw.get("params") or {}
    if not isinstance(params, dict):
        errors.append("params must be an object")
    as_of = raw.get("as_of")
    if as_of is not None and not (isinstance(as_of, dict) and isinstance(as_of.get("text"), str)):
        errors.append("as_of must be {'text': span}")
    if operation == "share" and not part_filters:
        errors.append("share needs part_filters")
    measures = raw.get("measures") or []
    if not isinstance(measures, list) or any(not _known(m, MEASURES) for m in measures):
        errors.append(f"unknown table measures {measures!r}")
    order = raw.get("order", "desc")
    if not _known(order, ("desc", "asc")):
        errors.append("order must be desc or asc")
    if errors:
        return None, errors
    return QueryPlan(
        measure=measure, operation=operation, answer_type=answer_type, periods=periods,
        filters=filters, part_filters=part_filters,
        group_by=group_by, k=k, order=order, having=having, compare=compare, measures=measures,
        as_of=raw.get("as_of"), series=series, params=params,
    ), errors
