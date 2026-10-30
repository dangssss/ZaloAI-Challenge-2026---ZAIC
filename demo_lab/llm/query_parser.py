"""LLM query parser: question + the shop's own schema + relevant rules -> QuerySpec.

The prompt carries the business views, the raw tables that look relevant to the
question (with the organiser's column descriptions and sample values) and the
rulebook rules sharing the most words with the question. Examples are written
on an invented shop, not taken from any data set. The output is repaired for
slips with one reading, checked against the schema, and retried once with the
errors shown.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from demo_lab.engine.query_plan import COMPARE_KINDS, OPERATION_TYPES, OPERATIONS
from demo_lab.llm.query_spec import AGGREGATIONS, FILTER_OPS, METRICS, QuerySpec, parse_spec
from demo_lab.question.normalizer import fold, fold_tokens
from demo_lab.llm.rulebook import Rule, relevant_rules
from demo_lab.ingest.semantic_layer import VIEW_DATE_COLUMNS, VIEW_DOCS, SemanticLayer

RAW_TABLES_SHOWN = 3
RULES_SHOWN = 4
SAMPLES_SHOWN = 3
MIN_FILLED = 0.05
SHIFT_IN_TEXT = re.compile(r"\bca\s+(sang|chieu)\b")
PURCHASE_METRIC_NAMES = {"purchase_amount", "purchase_receipt_count", "purchase_quantity", "avg_import_price"}
# Aggregations on purchase lines that are a rulebook metric (§5).
PURCHASE_AGGREGATES = {("avg", "unit_price"): "avg_import_price", ("sum", "line_amount"): "purchase_amount",
                       ("sum", "receipt_total"): "purchase_amount", ("sum", "base_qty"): "purchase_quantity",
                       ("count_distinct", "receipt_id"): "purchase_receipt_count"}

# Examples on an invented shop; table and column names follow the same conventions as real shops.
EXAMPLES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("Tháng 4/2026 cửa hàng thu về bao nhiêu tiền?",
     {"answer_type": "number", "operation": "value", "source": "order_lines", "measure": {"metric": "revenue"},
      "periods": [{"text": "Tháng 4/2026"}]}),
    ("Top 3 món bán chạy nhất tuần trước?",
     {"answer_type": "list", "operation": "top_k", "source": "order_lines", "measure": {"metric": "quantity"},
      "periods": [{"text": "tuần trước"}], "group_by": "product", "k": 3}),
    ("Tháng 4/2026 doanh thu ca chiều hơn hay kém ca sáng bao nhiêu %?",
     {"answer_type": "percent", "operation": "change_pct", "source": "order_lines", "measure": {"metric": "revenue"},
      "periods": [{"text": "Tháng 4/2026"}], "filters": [{"column": "shift", "value": "chiều"}],
      "compare": {"kind": "other_filters", "filters": [{"column": "shift", "value": "sáng"}]}}),
    ("Doanh thu tháng 2/2026 tăng bao nhiêu % so với tháng trước?",
     {"answer_type": "percent", "operation": "change_pct", "source": "order_lines", "measure": {"metric": "revenue"},
      "periods": [{"text": "tháng 2/2026"}], "compare": {"kind": "previous_period"}}),
    ("Nhóm nước ngọt chiếm bao nhiêu % doanh thu tháng 3/2026?",
     {"answer_type": "percent", "operation": "share", "source": "order_lines", "measure": {"metric": "revenue"},
      "periods": [{"text": "tháng 3/2026"}], "part_filters": [{"column": "category", "value": "nước ngọt"}]}),
    ("Tháng 5/2026 tiệm đã giao bao nhiêu chuyến hàng?  (bảng raw_so_giao: ma_don 'mã đơn', chuyen 'đợt giao', ngay_giao 'ngày giao')",
     {"answer_type": "number", "operation": "value", "source": "raw_so_giao",
      "measure": {"agg": "count_distinct", "column": ["ma_don", "chuyen"]},
      "periods": [{"text": "Tháng 5/2026"}], "date_column": "ngay_giao"}),
    ("Tài xế nào chở nhiều chuyến nhất tháng 5/2026?  (bảng raw_so_giao, cột tai_xe 'tài xế')",
     {"answer_type": "string", "operation": "argmax", "source": "raw_so_giao",
      "measure": {"agg": "count_distinct", "column": ["ma_don", "chuyen"]}, "group_by": "tai_xe",
      "periods": [{"text": "tháng 5/2026"}], "date_column": "ngay_giao"}),
    ("Đến hết ngày 30/04/2026 khách còn nợ tổng cộng bao nhiêu?",
     {"answer_type": "number", "operation": "value", "source": "order_lines", "measure": {"metric": "debt_outstanding"},
      "as_of": {"text": "đến hết ngày 30/04/2026"}}),
    ("Hết hôm nay còn mấy chai Nước suối 500ml trong kho?",
     {"answer_type": "number", "operation": "value", "source": "order_lines", "measure": {"metric": "stock_quantity"},
      "filters": [{"column": "product", "value": "Nước suối 500ml"}], "as_of": {"text": "hết hôm nay"}}),
    ("Doanh thu từng tháng từ tháng 1 đến tháng 3/2026, theo thứ tự tháng?",
     {"answer_type": "list", "operation": "list_values", "source": "order_lines", "measure": {"metric": "revenue"},
      "periods": [{"text": "từ tháng 1 đến tháng 3/2026"}], "group_by": "month"}),
    ("Khách nào mua nhiều tiền nhất tháng 3/2026?",
     {"answer_type": "string", "operation": "argmax", "source": "order_lines", "measure": {"metric": "revenue"},
      "periods": [{"text": "tháng 3/2026"}], "group_by": "customer_key"}),
    ("So số chai Trà xanh 455ml bán 7 ngày kể từ ngày 05/03/2026, ngày tăng giá, với 7 ngày ngay trước đó: tăng giảm bao nhiêu %?",
     {"answer_type": "percent", "operation": "value", "source": "order_lines", "measure": {"metric": "price_change_effect"},
      "periods": [], "filters": [{"column": "product", "value": "Trà xanh 455ml"}],
      "params": {"date": {"text": "05/03/2026"}, "window_days": 7}}),
    ("Tháng 3/2026 có bao nhiêu đơn hàng từ 200.000 đồng trở lên?",
     {"answer_type": "number", "operation": "count_groups", "source": "order_lines", "measure": {"metric": "revenue"},
      "periods": [{"text": "Tháng 3/2026"}], "group_by": "order_id", "having": {"op": ">=", "value": 200000}}),
    ("Đến hết ngày 15/04/2026 có bao nhiêu khách còn nợ?",
     {"answer_type": "number", "operation": "value", "source": "order_lines", "measure": {"metric": "debtor_count"},
      "as_of": {"text": "đến hết ngày 15/04/2026"}}),
    ("Cửa hàng ở quận nào?",
     {"answerable": False, "answer_type": "unanswerable", "reason": "dữ liệu không ghi địa chỉ"}),
)


def system_prompt() -> str:
    lines = [
        "Bạn đọc câu hỏi về dữ liệu của một cửa hàng và viết đúng một JSON QuerySpec, không giải thích.",
        "Chỉ dùng bảng và cột có trong lược đồ được cho. Không tự tính số, không tự đổi ngày: kỳ hỏi chép nguyên "
        "văn vào periods [{\"text\": ...}], mốc 'đến hết ngày X' vào as_of {\"text\": ...}; tên hàng, khách, "
        "nhóm... chép nguyên văn vào value của filter.",
        "Thông tin cửa hàng không ghi trong bất kỳ bảng nào thì trả {\"answerable\": false, \"answer_type\": "
        "\"unanswerable\", \"reason\": ...}.",
        "Khoá của QuerySpec: answerable, answer_type, operation, source, measure, periods, as_of, date_column, "
        "filters, part_filters, series, group_by, k, order, having, compare, measures, params, reason.",
        "measure: {\"metric\": tên} cho số đo theo rulebook, hoặc {\"agg\": " + "|".join(AGGREGATIONS)
        + ", \"column\": cột hoặc [cột, ...]} trên bảng source. Metric theo rulebook dùng source order_lines.",
        "metric: " + "; ".join(f"{k} ({v})" for k, v in METRICS.items()),
        "operation: " + "; ".join(f"{k} ({v})" for k, v in OPERATIONS.items()),
        "answer_type theo operation: " + "; ".join(f"{op} -> {'|'.join(t)}" for op, t in OPERATION_TYPES.items()),
        "filter: {\"column\": cột của source, \"value\": giá trị, \"op\": " + "|".join(FILTER_OPS) + "} (op mặc định =).",
        "compare.kind (bắt buộc với change_pct, difference): " + "; ".join(f"{k} ({v})" for k, v in COMPARE_KINDS.items()),
        "having: {\"op\": >=|>|<=|<|==, \"value\": số} cho count_groups, share_of_groups, list_items.",
        "Bảng gốc của shop có cột ngày riêng: ghi date_column khi lọc theo kỳ trên bảng gốc.",
        "Doanh thu, tiền bán, số đơn, số lượng bán, khách, lãi gộp, nợ, tồn kho, lô, hạn dùng, nhập hàng: luôn dùng "
        "source order_lines với metric tương ứng (metric đã áp luật rulebook, không tự cộng cột tiền hay đếm dòng). "
        "Chỉ dùng bảng gốc (raw_...) cho thông tin không có metric: giao hàng, hạn nợ, cột riêng của shop.",
        "Đếm theo luật 'mỗi X của mỗi Y tính một' thì count_distinct trên cả hai cột [Y, X].",
        "Liệt kê hàng theo hạn dùng: operation list_items, group_by product, metric stock_quantity, params expiry_between.",
        "Tỉ lệ / % đơn huỷ: metric cancel_rate, operation value. Số đơn có doanh thu từ X trở lên: operation "
        "count_groups, group_by order_id, metric revenue, having {\">=\", X}.",
        "Bán được bao nhiêu <đơn vị> cộng mọi mặt hàng: metric quantity, filter base_unit = <đơn vị>. Size M/L: filter size.",
        "So với 'cùng kỳ tháng trước' khi kỳ là 'từ đầu tháng này': compare same_days_previous_month; 'tháng trước', "
        "'kỳ trước': previous_period; 'cùng kỳ năm trước', 'tháng X năm trước': same_period_last_year.",
        "Câu hỏi về hiệu ứng tăng giá (N ngày kể từ ngày tăng giá so với N ngày trước): metric price_change_effect.",
        "So Tết năm nay với Tết năm trước (hoặc hai dịp có ngày khác nhau): compare explicit_period với period text "
        "chép từ câu ('Tết năm trước'), không dùng same_period_last_year.",
        "Chỉ trả unanswerable khi lược đồ không có bảng, cột hay metric nào chứa thông tin cần; có thì phải dùng.",
        "Ví dụ:",
    ]
    lines += [f"Câu hỏi: {q}\nQuerySpec: {json.dumps(spec, ensure_ascii=False)}" for q, spec in EXAMPLES]
    return "\n".join(lines)


def _table_score(question_tokens: set[str], table: Any) -> int:
    words = set(fold_tokens(table.name.replace("_", " ") + " " + table.source))
    for col in table.columns:
        words |= set(fold_tokens(col.name.replace("_", " ") + " " + (col.description or "")))
        words |= {t for s in col.samples[:SAMPLES_SHOWN] for t in fold_tokens(s)}
    return len(words & question_tokens)


def schema_text(layer: SemanticLayer, question: str) -> str:
    """Business views, then the raw tables sharing most words with the question."""
    lines = ["Bảng nghiệp vụ chung (đã áp luật chung của rulebook):"]
    for view, columns in layer.views.items():
        docs = VIEW_DOCS[view]
        date = f"; cột ngày {VIEW_DATE_COLUMNS[view]}" if view in VIEW_DATE_COLUMNS else ""
        lines.append(f"- {view} ({docs['_']}{date}): " + ", ".join(f"{c} = {docs[c]}" for c in columns if c in docs))
    asked = set(fold_tokens(question))
    ranked = sorted(layer.profile.own_tables(), key=lambda t: -_table_score(asked, t))
    if ranked:
        lines.append("Bảng gốc riêng của shop (thông tin không có trong bảng nghiệp vụ; liên quan nhất tới câu hỏi):")
    for table in ranked[:RAW_TABLES_SHOWN]:
        date = f"; cột ngày {table.date_column}" if table.date_column else ""
        cols = []
        for col in table.columns:
            if col.distinct <= 1 or col.filled < MIN_FILLED:
                continue  # constant or empty columns tell the parser nothing
            text = f"{col.name} [{col.kind}]" + (f" = {col.description}" if col.description else "")
            if col.kind == "text" and col.samples:
                text += " (vd: " + "; ".join(col.samples[:SAMPLES_SHOWN]) + ")"
            cols.append(text)
        lines.append(f"- {table.name} ({table.source}, {table.rows} dòng{date}): " + ", ".join(cols))
    return "\n".join(lines)


def user_prompt(layer: SemanticLayer, question: str, as_of_date: str, rules: tuple[Rule, ...]) -> str:
    picked = relevant_rules(question, rules, RULES_SHOWN)
    parts = [f"Lược đồ của shop (dữ liệu từ {layer.profile.data_start} đến {layer.profile.data_end}):",
             schema_text(layer, question)]
    if picked:
        parts += ["Luật liên quan trong rulebook:", *[r.render() for r in picked]]
    parts += [f"Hôm nay: {as_of_date}", f"Câu hỏi: {question}", "QuerySpec:"]
    return "\n".join(parts)


def extract_json(text: str) -> Optional[dict[str, Any]]:
    """First complete JSON object in a reply."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        end = text.rfind("}")
        try:
            value = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _shift_from_period(spec: dict[str, Any], notes: list[str]) -> None:
    """'ca sáng tháng 9/2025' written as the period: the shift is a filter on order lines, the rest the period."""
    periods = spec.get("periods")
    if not isinstance(periods, list) or spec.get("source") not in ("order_lines", "orders", None):
        return
    filters = spec.get("filters") if isinstance(spec.get("filters"), list) else []
    if any(isinstance(f, dict) and f.get("column") == "shift" for f in filters):
        return
    for index, period in enumerate(periods):
        text = period.get("text") if isinstance(period, dict) else None
        found = SHIFT_IN_TEXT.search(fold(text)) if isinstance(text, str) else None
        rest = re.sub(r"\bca\s+\S+\s*", "", text, count=1, flags=re.I).strip(" ,") if found else ""
        if found and rest:
            periods[index] = {"text": rest}
            spec["filters"] = [*filters, {"column": "shift", "value": "sáng" if found.group(1) == "sang" else "chiều"}]
            notes.append("shift_from_period")
            return


def repair_spec(raw: Any) -> tuple[Any, list[str]]:
    """Fix slips with exactly one reading; anything ambiguous is left for parse_spec to reject."""
    if not isinstance(raw, dict):
        return raw, []
    spec, notes = dict(raw), []
    for key in ("as_of",):
        if isinstance(spec.get(key), str):
            spec[key], _ = {"text": spec[key]}, notes.append(f"{key}->span")
    if isinstance(spec.get("periods"), str):
        spec["periods"] = [spec["periods"]]
    if isinstance(spec.get("periods"), list) and any(isinstance(p, str) for p in spec["periods"]):
        spec["periods"] = [{"text": p} if isinstance(p, str) else p for p in spec["periods"]]
        notes.append("periods->spans")
    _shift_from_period(spec, notes)
    if "filter" in spec and "filters" not in spec:
        single = spec.pop("filter")
        spec["filters"] = single if isinstance(single, list) else [single]
        notes.append("filter->filters")
    if isinstance(spec.get("measure"), str):
        spec["measure"] = {"metric": spec["measure"]}
        notes.append("measure->metric")
    measure = spec.get("measure")
    if isinstance(measure, dict) and isinstance(measure.get("agg"), str) and measure["agg"] in METRICS:
        spec["measure"] = {"metric": measure["agg"]}
        notes.append("agg->metric")
    measure = spec.get("measure")
    if isinstance(measure, dict) and isinstance(measure.get("metric"), str) and measure["metric"] in METRICS \
            and spec.get("source") not in ("order_lines", "purchase_lines"):
        # Rulebook metrics are defined on the business views, whatever table the parser named.
        spec["source"] = "purchase_lines" if measure["metric"] in PURCHASE_METRIC_NAMES else "order_lines"
        notes.append("metric->business view")
    if spec.get("source") in ("order_lines", "orders", None) and isinstance(measure, dict) and "agg" in measure:
        # On sales lines these aggregations have one rulebook meaning (§1, §3).
        column = measure.get("column", measure.get("columns"))
        column = column[0] if isinstance(column, list) and len(column) == 1 else column
        if not isinstance(column, str) or not isinstance(measure.get("agg"), str):
            return spec, notes
        metric = {("count", "order_id"): "order_count", ("count_distinct", "order_id"): "order_count",
                  ("sum", "amount"): "revenue", ("sum", "revenue"): "revenue", ("sum", "base_qty"): "quantity",
                  ("count_distinct", "customer_key"): "customer_count"}.get((measure["agg"], column))
        if metric:
            spec["measure"], spec["source"] = {"metric": metric}, "order_lines"
            notes.append(f"agg->{metric}")
    measure = spec.get("measure")
    if spec.get("source") == "purchase_lines" and isinstance(measure, dict) and isinstance(measure.get("agg"), str):
        # §5: the average purchase price is weighted by quantity; purchase money is the receipts' total.
        column = measure.get("column", measure.get("columns"))
        column = column[0] if isinstance(column, list) and len(column) == 1 else column
        metric = PURCHASE_AGGREGATES.get((measure["agg"], column)) if isinstance(column, str) else None
        if metric:
            spec["measure"] = {"metric": metric}
            notes.append(f"agg->{metric}")
    measure = spec.get("measure")
    cancel_share = (spec.get("operation") == "share" and isinstance(measure, dict)
                    and measure.get("metric") in ("order_count", "cancelled_order_count")
                    and "huy" in fold(json.dumps(spec.get("part_filters"), ensure_ascii=False)))
    if cancel_share:
        # "% đơn huỷ" is the cancel rate of §1 (every order placed in the period), not a share of valid orders.
        spec.update(operation="value", answer_type="percent", measure={"metric": "cancel_rate"}, part_filters=[])
        notes.append("share->cancel_rate")
    if (isinstance(measure, dict) and measure.get("metric") == "customer_count"
            and spec.get("group_by") == "customer_key" and spec.get("having")):
        # "khách mua từ 3 đơn": per customer the threshold is on orders, not on customers.
        spec["measure"] = {"metric": "order_count"}
        notes.append("customer_count->order_count")
    operation = spec.get("operation")
    if isinstance(operation, str) and operation in ("argmax", "argmin") and spec.get("answer_type") not in OPERATION_TYPES[operation]:
        spec["answer_type"] = "date" if spec.get("group_by") in ("order_date", "day") else "string"
        notes.append(f"answer_type={spec['answer_type']}")
    compare = spec.get("compare")
    if isinstance(compare, dict) and isinstance(compare.get("kind"), str) and compare["kind"] not in COMPARE_KINDS:
        kind = compare["kind"]
        if "year" in kind and not re.search(r"shift|filter", kind):
            spec["compare"], _ = {**compare, "kind": "same_period_last_year"}, notes.append("compare=last_year")
        elif ("previous" in kind or "prev" in kind) and not re.search(r"shift|filter|day|week", kind):
            spec["compare"], _ = {**compare, "kind": "previous_period"}, notes.append("compare=previous")
    _same_column_series(spec, notes)
    if spec.get("source") is None and spec.get("answerable", True) is not False:
        spec["source"] = "order_lines"
    return spec, notes


def _same_column_series(spec: dict[str, Any], notes: list[str]) -> None:
    """Two "=" filters on one column can never both hold: the question lists each value.

    "doanh thu đơn COD và đơn chuyển khoản, mỗi bên bao nhiêu" → one value per payment method.
    """
    filters = spec.get("filters")
    if spec.get("operation") not in ("value", "list_values") or spec.get("series") or not isinstance(filters, list):
        return
    plain = [f for f in filters if isinstance(f, dict) and isinstance(f.get("column"), str)
             and f.get("op", "=") == "=" and not f.get("negate")]
    columns = [f["column"] for f in plain]
    repeated = next((c for c in columns if columns.count(c) > 1), None)
    if repeated is None:
        return
    group = [f for f in plain if f["column"] == repeated]
    spec["filters"] = [f for f in filters if not any(f is g for g in group)]
    spec["series"] = [[f] for f in group]
    spec.update(operation="list_values", answer_type="list")
    spec.pop("compare", None)
    notes.append("same-column filters->series")


class QueryParser:
    """Wraps a loaded local model (local_model.LocalModel) with the schema-grounded prompt."""

    def __init__(self, model: Any, rules: tuple[Rule, ...]):
        self.model = model
        self.rules = rules
        self.system = system_prompt()

    def parse(self, layer: SemanticLayer, question: str, as_of_date: str) -> dict[str, Any]:
        tables = {**layer.views, **{t.name: [c.name for c in t.columns] for t in layer.profile.own_tables()}}
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": user_prompt(layer, question, as_of_date, self.rules)}]
        text, input_tokens, output_tokens, seconds = self.model.generate(messages)
        raw, repairs = repair_spec(extract_json(text))
        spec, errors = parse_spec(raw, tables) if raw is not None else (None, ["no JSON object"])
        retried = spec is None
        if retried:
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "QuerySpec chưa hợp lệ: " + "; ".join(errors[:6])
                          + ". Viết lại đúng một JSON QuerySpec, chỉ dùng bảng, cột và giá trị trong danh sách."}]
            text, _, extra_tokens, extra_seconds = self.model.generate(messages)
            raw, repairs = repair_spec(extract_json(text))
            spec, errors = parse_spec(raw, tables) if raw is not None else (None, ["no JSON object"])
            output_tokens, seconds = output_tokens + extra_tokens, seconds + extra_seconds
        return {"spec": spec, "raw": raw, "raw_text": text, "errors": errors, "repairs": repairs,
                "retried": retried, "input_tokens": input_tokens, "output_tokens": output_tokens,
                "latency_seconds": round(seconds, 4)}
