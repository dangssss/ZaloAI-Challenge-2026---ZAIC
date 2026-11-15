"""Execute a QuerySpec on the shop's semantic layer.

Two paths, one answer format:

* rulebook path: a metric with the usual business filters becomes the tested
  query plan of `plan_executor` (debt, stock, lots, price effect, purchases ...);
* SQL path: anything else (any table of the shop, any column, any filter
  operator, any grouping) is compiled to SQL and run on DuckDB.

A sales answer of the rulebook path is recomputed on the SQL path (DPC check):
the same answer is kept, a different one is withheld (abstain).

execute_spec(question, spec, ws, engine) -> (prediction, status)
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.output import OutputFormatter
from datamate.engine_core.temporal import TemporalEngine
from datamate.question.entity_linker import link, link_loose, link_value
from datamate.engine.plan_context import (
    RECORDED_COLUMNS, Period, PlanError, check_coverage, coded_values, compare_period, customer_display, item_key,
    product_key, require_recorded, resolve_name, resolve_period,
)
from datamate.engine.plan_executor import (COMPARISONS, _round_half_up, _split, execute_plan, not_answerable,
                                           word_rule_answer)
from datamate.llm.query_spec import Condition, Measure, QuerySpec
from datamate.question.normalizer import fold, fold_tokens
from datamate.ingest.canonical_views import name_key as view_key
from datamate.ingest.semantic_layer import VIEW_DOCS, SemanticLayer, get_layer
from datamate.engine.state_sql import DEBT_SQL_METRICS, stock_at
from datamate.engine.state_sql import debt_value as state_debt_value

# Columns holding item names, which a value may name with a word dropped (entity_linker.link_loose);
# people's and groups' names share too many words for that.
PRODUCT_COLUMNS = frozenset({"product"})

# Business columns that the rulebook path understands, and what it calls them.
LEGACY_FILTERS = {"product": "product", "product_code": "product", "category": "category",
                  "customer_key": "customer", "customer_name": "customer", "customer_group": "customer_group",
                  "staff": "staff", "channel": "channel", "payment": "payment_method", "shift": "shift",
                  "weekday": "weekday", "status": "order_status", "active_ingredient": "active_ingredient",
                  "prescription": "prescription", "base_unit": "unit", "size": "size", "supplier": "supplier"}
LEGACY_GROUPS = {"order_date": "day", "hour": "hour", "month": "month", "weekday": "weekday", "product": "product",
                 "category": "category", "customer_key": "customer", "customer_name": "customer",
                 "customer_group": "customer_group", "staff": "staff", "channel": "channel",
                 "payment": "payment_method", "order_id": "order", "lot": "lot", "supplier": "supplier"}
LEGACY_SOURCES = {"order_lines", "orders", "purchase_lines", "payments", "lots", "products"}
# Metrics only the rulebook path computes (state over time, lots, purchases, debt).
STATEFUL_METRICS = {"price_change_effect", "unsold_item_count", "purchase_amount", "purchase_receipt_count",
                    "purchase_quantity", "avg_import_price", "stock_quantity", "stock_value", "expiring_stock_value",
                    "nearest_expiry", "debt_outstanding", "debtor_count", "debt_added", "debt_repaid", "debt_age_amount",
                    "unit_price_on_day", "cash_received"}
# Sales metrics as SQL over order_lines: (expression, extra conditions).
SQL_METRICS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("SUM(amount)", ["order_valid"]),
    "order_count": ("COUNT(DISTINCT order_id)", ["order_valid"]),
    "cancelled_order_count": ("COUNT(DISTINCT order_id)", ["order_cancelled"]),
    "cancel_rate": ("100.0 * COUNT(DISTINCT CASE WHEN order_cancelled THEN order_id END) / NULLIF(COUNT(DISTINCT order_id), 0)", []),
    "avg_order_value": ("SUM(amount) / NULLIF(COUNT(DISTINCT order_id), 0)", ["order_valid"]),
    "quantity": ("SUM(base_qty)", ["order_valid", "NOT is_service_fee"]),
    "order_presence": ("COUNT(DISTINCT order_id)", ["order_valid", "NOT is_service_fee"]),
    "active_day_count": ("COUNT(DISTINCT day)", ["order_valid"]),
    "customer_count": ("COUNT(DISTINCT customer_key)", ["order_valid", "customer_key IS NOT NULL"]),
    "gross_profit": ("SUM(amount - qty * COALESCE(cost, 0))", ["order_valid"]),
}
MONEY_METRICS = {"revenue", "avg_order_value", "gross_profit"}
PURCHASE_METRICS = {"purchase_amount", "purchase_receipt_count", "purchase_quantity", "avg_import_price"}
MONEY_WORDS = ("tien", "gia", "doanh thu", "von", "no ", "phi")
STATUS_COLUMNS = {"status", "order_valid", "order_cancelled", "order_returned"}


# ---- rulebook path --------------------------------------------------------------------------

def _legacy_condition(condition: Condition) -> Optional[dict[str, Any]]:
    field_name = LEGACY_FILTERS.get(condition.column)
    if field_name is None or condition.op != "=":
        return None
    return {"field": field_name, "value": condition.value, "negate": condition.negate}


def to_legacy_plan(spec: QuerySpec) -> Optional[dict[str, Any]]:
    """The tested plan for a rulebook metric with business filters, or None."""
    if spec.measure.metric is None or spec.source not in LEGACY_SOURCES:
        return None
    if spec.group_by is not None and spec.group_by not in LEGACY_GROUPS:
        return None
    params, kept = dict(spec.params), list(spec.filters)
    if spec.measure.metric in PURCHASE_METRICS:
        # A purchase unit in the question ("một hộp") is the unit the average is expressed in (§5).
        for condition in [c for c in kept if c.column == "unit"]:
            params["per_unit"] = condition.value
            kept.remove(condition)
    groups = [kept, spec.part_filters, *spec.series, (spec.compare or {}).get("filters", [])]
    converted = [[_legacy_condition(c) for c in group] for group in groups]
    if any(item is None for group in converted for item in group):
        return None
    filters, part_filters, *rest = converted
    series, compare_filters = rest[:-1], rest[-1]
    for key in ("expiry_between", "expiry_within_days"):
        if key in params:
            filters.append({"field": key, "value": params.pop(key)})
    plan = {"answerable": True, "measure": spec.measure.metric, "operation": spec.operation,
            "answer_type": spec.answer_type, "periods": spec.periods, "filters": filters,
            "part_filters": part_filters, "series": series, "k": spec.k, "order": spec.order,
            "having": spec.having, "as_of": spec.as_of, "params": params,
            "measures": [m.metric for m in spec.measures if m.metric]}
    if spec.group_by:
        plan["group_by"] = LEGACY_GROUPS[spec.group_by]
    if spec.compare:
        plan["compare"] = {**spec.compare, "filters": compare_filters}
    return plan


# ---- SQL path -------------------------------------------------------------------------------

def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class SqlQuery:
    """One spec compiled against one table; parameters are bound, never inlined."""

    def __init__(self, layer: SemanticLayer, spec: QuerySpec, as_of_date: str, engine: TemporalEngine):
        self.layer, self.spec, self.as_of_date, self.engine = layer, spec, as_of_date, engine
        self.table = spec.source
        self._resolved: dict[tuple[str, str], Any] = {}

    # values ---------------------------------------------------------------------------------
    def _costs_recorded(self) -> bool:
        """Some sales line carries a non-zero cost: without one, gross profit would be the revenue."""
        try:
            return bool(self.layer.query("SELECT COUNT(NULLIF(cost, 0)) AS n FROM order_lines")["n"].iloc[0])
        except Exception:
            return True  # no cost column to read: leave it to the metric's own error

    def _kind(self, column: str) -> str:
        return self.layer.column_kind(self.table, column)

    def _resolve_text(self, column: str, value: Any) -> list[str]:
        """Every stored spelling of the name the question gives (§8: spellings are the same thing)."""
        key = (column, str(value))
        if key in self._resolved:
            return self._resolved[key]
        values = self.layer.query(f"SELECT DISTINCT {_q(column)} AS v FROM {_q(self.table)} WHERE {_q(column)} IS NOT NULL")["v"]
        names = [str(v) for v in values if str(v).strip()]
        if not names and self.table in ("order_lines", "orders") and column in RECORDED_COLUMNS.values():
            raise PlanError("not_recorded")  # §7: the shop leaves this sales field empty everywhere
        wanted = product_key(value)
        exact = [n for n in names if product_key(n) == wanted]
        if not exact:
            result = link_value(" ".join(fold_tokens(str(value))), names)
            if result.name is None and column in PRODUCT_COLUMNS:
                result = link_loose(" ".join(fold_tokens(str(value))), names)
            if result.name is None or result.ambiguous:
                raise PlanError(f"{column}_unresolved")
            exact = [result.name]
        same = product_key(exact[0])
        self._resolved[key] = [n for n in names if product_key(n) == same]
        return self._resolved[key]

    def _sales_values(self, column: str, value: Any) -> Optional[tuple[str, list[Any]]]:
        """Items, channels and payment methods on the sales views are read exactly as the rulebook path reads them."""
        context = self.layer.context
        if self.table == "order_lines" and column in ("product", "product_code"):
            return "product_key", [item_key(context, value)]
        if self.table in ("order_lines", "orders") and column in ("channel", "payment"):
            require_recorded(context.lines[column])
            return column, sorted(coded_values(context, column, value))
        return None

    def condition_sql(self, condition: Condition) -> tuple[str, list[Any]]:
        column, op, value = _q(condition.column), condition.op, condition.value
        kind = self._kind(condition.column)
        if op in ("=", "!=", "in"):
            matched = [self._sales_values(condition.column, v) for v in (value if isinstance(value, list) else [value])]
            if matched and all(m is not None for m in matched):
                target = matched[0][0]
                items = sorted({item for _, values in matched for item in values})
                sql = f"{_q(target)} {'NOT ' if op == '!=' else ''}IN ({', '.join('?' for _ in items)})"
                return (f"NOT ({sql})" if condition.negate else sql), items
        if kind == "date" and op in ("=", "in") and not isinstance(value, list) and not str(value)[:4].isdigit():
            # "ngày đăng ký in tháng 5/2026": a period written in words is the days it spans
            period = resolve_period(self.engine, str(value), self.as_of_date)
            sql, params = f"{column} BETWEEN ? AND ?", [period.start, period.end]
        elif op == "contains":
            sql, params = f"strip_accents(lower(CAST({column} AS VARCHAR))) LIKE ?", [f"%{fold(str(value))}%"]
        elif op == "in":
            items = value if isinstance(value, list) else [value]
            if kind == "text":
                items = [name for v in items for name in self._resolve_text(condition.column, v)]
            sql, params = f"{column} IN ({', '.join('?' for _ in items)})", list(items)
        elif kind == "bool":
            truth = value if isinstance(value, bool) else fold(str(value)) in ("true", "co", "1", "yes")
            sql, params = (f"{column}" if truth else f"NOT {column}"), []
            sql = sql if op == "=" else f"NOT ({sql})"
        elif kind == "text" and op in ("=", "!="):
            names = self._resolve_text(condition.column, value)
            sql, params = f"{column} {'NOT ' if op == '!=' else ''}IN ({', '.join('?' for _ in names)})", names
        elif kind == "date":
            day = resolve_period(self.engine, str(value), self.as_of_date).start if not str(value)[:4].isdigit() else str(value)[:10]
            sql, params = f"{column} {op} ?", [day]
        else:
            sql, params = f"{column} {op} ?", [value]
        return (f"NOT ({sql})" if condition.negate else sql), params

    def where(self, period: Optional[Period], conditions: list[Condition]) -> tuple[str, list[Any]]:
        parts, params = [], []
        metric = self.spec.measure.metric
        if metric in SQL_METRICS:
            parts += SQL_METRICS[metric][1]
        elif self.table in ("order_lines", "orders") and not any(c.column in STATUS_COLUMNS for c in conditions):
            parts.append("order_valid")  # §1: counts and sums use valid orders unless the question says otherwise
        if period is not None:
            date_column = self.spec.date_column or self.layer.date_column(self.table)
            if date_column is None:
                raise PlanError("no_date_column")
            parts.append(f"{_q(date_column)} BETWEEN ? AND ?")
            params += [period.start, period.end]
        for condition in conditions:
            sql, values = self.condition_sql(condition)
            parts.append(sql)
            params += values
        return (" WHERE " + " AND ".join(f"({p})" for p in parts)) if parts else "", params

    def measure_sql(self, measure: Optional[Measure] = None) -> str:
        measure = measure or self.spec.measure
        if measure.metric is not None:
            if measure.metric not in SQL_METRICS or self.table != "order_lines":
                raise PlanError(f"metric_{measure.metric}_needs_order_lines")
            if measure.metric == "gross_profit" and not self._costs_recorded():
                raise PlanError("cost_not_recorded")  # same §7 check as the rulebook path
            return SQL_METRICS[measure.metric][0]
        columns = [_q(c) for c in measure.columns]
        if measure.agg == "count":
            return f"COUNT({columns[0]})" if columns else "COUNT(*)"
        if measure.agg == "count_distinct":
            if not columns:
                return "COUNT(*)"
            joined = " || '|' || ".join(f"CAST({c} AS VARCHAR)" for c in columns)
            return f"COUNT(DISTINCT {joined})"
        return f"{measure.agg.upper()}({columns[0]})"

    # results --------------------------------------------------------------------------------
    def value(self, period: Optional[Period], conditions: list[Condition], measure: Optional[Measure] = None) -> Optional[float]:
        where, params = self.where(period, conditions)
        frame = self.layer.query(f"SELECT {self.measure_sql(measure)} AS v FROM {_q(self.table)}{where}", params)
        value = frame["v"].iloc[0]
        if value is None or pd.isna(value):
            agg = (measure or self.spec.measure)
            return 0.0 if agg.agg in ("count", "count_distinct", "sum") or agg.metric in ("revenue", "quantity", "order_count") else None
        return float(value)

    def by_group(self, period: Optional[Period], conditions: list[Condition], measure: Optional[Measure] = None) -> pd.Series:
        group = _q(self.spec.group_by)
        where, params = self.where(period, conditions)
        extra = f"{' AND' if where else ' WHERE'} {group} IS NOT NULL"
        if self.spec.group_by == "product" and self.table == "order_lines":
            extra += " AND NOT is_service_fee"  # §3: the service fee line is not an item
        frame = self.layer.query(f"SELECT {group} AS k, {self.measure_sql(measure)} AS v FROM {_q(self.table)}"
                                 f"{where}{extra} GROUP BY 1", params)
        return pd.Series(frame["v"].astype(float).values, index=frame["k"].values).dropna()


def _is_money(layer: SemanticLayer, spec: QuerySpec, measure: Measure) -> bool:
    if measure.metric:
        return measure.metric in MONEY_METRICS
    if measure.agg not in ("sum", "avg", "min", "max") or not measure.columns:
        return False
    info = layer.profile.tables.get(spec.source)
    column = info.column(measure.columns[0]) if info else None
    text = column.description if column else VIEW_DOCS.get(spec.source, {}).get(measure.columns[0], "")
    return any(word in fold(text or "") + " " for word in MONEY_WORDS)


def _finish(layer: SemanticLayer, spec: QuerySpec, value: Optional[float], measure: Optional[Measure] = None) -> Optional[float]:
    measure = measure or spec.measure
    if value is None:
        return None
    if spec.answer_type == "percent" or measure.metric == "cancel_rate":
        return _round_half_up(value, 2)
    if _is_money(layer, spec, measure):
        return _round_half_up(value)  # §9: money, and averages of money, round to the đồng
    return _round_half_up(value, 2) if measure.agg == "avg" else value


def _label(layer: SemanticLayer, spec: QuerySpec, key: Any) -> Any:
    if spec.group_by == "customer_key" and spec.source in ("order_lines", "orders"):
        return customer_display(layer.context, key)
    if isinstance(key, (pd.Timestamp, date)):
        return key.strftime("%Y-%m-%d")
    if isinstance(key, float) and key.is_integer():
        return int(key)
    return key


def _order(layer: SemanticLayer, spec: QuerySpec, series: pd.Series, descending: bool) -> list[Any]:
    """Keys by value; ties by code ascending (§9), else by the key itself."""
    codes = layer.context.product_codes if spec.group_by == "product" else {}
    def tie(key: Any) -> str:
        return str(codes.get(product_key(key), key))
    return sorted(series.index, key=lambda k: ((-series[k] if descending else series[k]), tie(k)))


def _periods(query: SqlQuery, spec: QuerySpec) -> list[Optional[Period]]:
    if spec.periods:
        periods = [resolve_period(query.engine, p["text"], query.as_of_date) for p in spec.periods]
    elif spec.as_of is not None:  # "đến hết ngày X": everything from the start of the data (§2)
        end = resolve_period(query.engine, spec.as_of["text"], query.as_of_date).end
        periods = [Period(query.layer.context.data_start or "0000-01-01", min(end, query.as_of_date))]
    else:
        periods = [None]
    for period in periods:
        if period is not None:
            check_coverage(query.layer.context, period)
    return periods


def _sql_operate(query: SqlQuery, spec: QuerySpec) -> tuple[str, Any]:
    layer, op = query.layer, spec.operation
    periods = _periods(query, spec)
    main = periods[0]
    finish = lambda v, m=None: _finish(layer, spec, v, m)  # noqa: E731
    if op == "value":
        return spec.answer_type, finish(query.value(main, spec.filters))
    if op == "share":
        whole = query.value(main, spec.filters)
        part = query.value(main, spec.filters + spec.part_filters)
        if not whole:
            raise PlanError("share_of_zero")
        return "percent", _round_half_up(part / whole * 100, 2)
    if op in ("change_pct", "difference"):
        kind = spec.compare["kind"]
        current = query.value(main, spec.filters)
        if kind == "other_filters":
            overridden = {c.column for c in spec.compare["filters"]}
            other = query.value(main, [c for c in spec.filters if c.column not in overridden] + spec.compare["filters"])
        elif kind == "explicit_period":
            other = query.value(resolve_period(query.engine, spec.compare["period"]["text"], query.as_of_date), spec.filters)
        elif kind == "other_measure":
            raise PlanError("other_measure_needs_metric")
        else:
            other = query.value(compare_period(main, kind), spec.filters)
        if current is None or other is None:
            raise PlanError("missing_value")
        if op == "difference":
            return spec.answer_type, finish(current - other)
        if not other:
            raise PlanError("change_from_zero")
        return "percent", _round_half_up((current - other) / other * 100, 2)
    if op in ("argmax", "argmin", "top_k", "list_items", "count_groups", "share_of_groups", "average_per_group", "table"):
        series = query.by_group(main, spec.filters)
        if spec.having:
            compare = COMPARISONS[spec.having["op"]]
            kept = series[[compare(v, spec.having["value"]) for v in series.values]] if len(series) else series
        else:
            kept = series
        if op == "count_groups":
            return "number", int(len(kept))
        if op == "share_of_groups":
            if not len(series):
                raise PlanError("no_groups")
            return "percent", _round_half_up(len(kept) / len(series) * 100, 2)
        if op == "average_per_group":
            return spec.answer_type, finish(float(series.mean()) if len(series) else None)
        if not len(kept):
            raise PlanError("no_groups")
        descending = op != "argmin" and spec.order != "asc"
        ordered = _order(layer, spec, kept, descending)
        if op in ("argmax", "argmin"):
            return spec.answer_type, _label(layer, spec, ordered[0])
        if op == "list_items":
            # §9: plain listings go by code; with a measure the caller asked for, by that measure.
            ordered = ordered if spec.having else sorted(kept.index, key=lambda k: str(k))
            return "list", [_label(layer, spec, k) for k in ordered]
        top = ordered[:spec.k] if spec.k else ordered
        if op == "top_k":
            return "list", [_label(layer, spec, k) for k in top]
        measures = spec.measures or [spec.measure]
        columns = [spec.group_by] + [m.metric or f"{m.agg}_{'_'.join(m.columns) or 'rows'}" for m in measures]
        rows = []
        for key in top:
            row = [_label(layer, spec, key)]
            for m in measures:
                values = query.by_group(main, spec.filters, m)
                row.append(finish(float(values.get(key, 0.0)), m))
            rows.append(row)
        return "table", {"columns": columns, "rows": rows}
    if op == "list_values":
        if spec.series:
            return "list", [finish(query.value(main, spec.filters + list(group))) for group in spec.series]
        if spec.group_by in ("month", "order_date") and len(periods) == 1 and main is not None:
            unit = "month" if spec.group_by == "month" else "day"
            return "list", [finish(query.value(part, spec.filters)) for part in _split(main, unit)]
        return "list", [finish(query.value(p, spec.filters)) for p in periods]
    if op == "is_increasing":
        values = [query.value(p, spec.filters) for p in periods]
        if len(values) < 2 or any(v is None for v in values):
            raise PlanError("not_enough_periods")
        return "boolean", all(b > a for a, b in zip(values, values[1:]))
    raise PlanError(f"operation_{op}_unsupported")


# ---- DPC: the same sales question on pandas and on DuckDB ------------------------------------

# SQL errors that mean "this shape is not compiled to SQL", not "the data says otherwise".
SQL_SHAPE_ERRORS = ("operation_", "other_measure", "metric_")


STATE_SQL_METRICS = DEBT_SQL_METRICS | {"stock_quantity"}


def _state_value(question: dict[str, Any], spec: QuerySpec, layer: SemanticLayer,
                 engine: TemporalEngine) -> Optional[float]:
    """A debt total or one item's stock on the asked day, from state_sql; None when not comparable."""
    if spec.operation != "value" or spec.measures or spec.compare or spec.group_by:
        return None
    needed = ("stock_snapshot", "stock_ledger", "stock_moves") if spec.measure.metric == "stock_quantity" else ("debt_orders",)
    if not set(needed) & set(layer.state_views):
        return None  # no DuckDB view for it: nothing to compare with
    as_of_date = question["as_of_date"]
    span = spec.as_of or (spec.periods[0] if spec.periods else None)
    day = as_of_date
    if span:  # "đến hết ngày X": the end of the as_of span, else of the period, never after today
        day = min(str(engine.resolve(span["text"], as_of_date).end_date or as_of_date), as_of_date)
    metric = spec.measure.metric
    if metric == "stock_quantity":
        products = [c for c in spec.filters if c.column in ("product", "product_code")]
        if len(products) != 1 or len(spec.filters) != 1:
            return None
        name = resolve_name(products[0].value, layer.context.views.stock_products(), "product")
        stock = stock_at(layer, view_key(name), day)
        return None if stock is None else int(_round_half_up(stock))
    if spec.filters:
        return None
    period = None
    if metric in ("debt_added", "debt_repaid"):
        if not spec.periods:
            return None
        period = resolve_period(engine, spec.periods[0]["text"], as_of_date)
    value = state_debt_value(layer, metric, period, day)
    return value if metric == "debtor_count" else _round_half_up(value)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def cross_check(question: dict[str, Any], spec: QuerySpec, ws: Any, engine: TemporalEngine,
                prediction: dict[str, Any]) -> Optional[str]:
    """Recompute a rulebook sales answer as SQL on the DuckDB views.

    "agree" when both give the same answer, None when the question is not a pure
    sales metric (nothing to compare), else why they differ. The two paths share
    no code past the loaded data, so a slip in either shows up as a difference.
    """
    if prediction.get("type") in ("abstain", "unanswerable"):
        return None
    if spec.measure.metric in STATE_SQL_METRICS:
        try:
            value = _state_value(question, spec, get_layer(ws), engine)
        except PlanError as error:
            return None if error.reason.startswith(SQL_SHAPE_ERRORS) else f"sql {error.reason}"
        if value is None:
            return None
        return "agree" if _same(prediction.get("answer"), value) else "values differ"
    if spec.source not in ("order_lines", "orders"):
        return None
    if any(m.metric not in SQL_METRICS for m in [spec.measure, *spec.measures]):
        return None
    if spec.compare and spec.compare.get("kind") == "other_measure":
        return None
    try:
        _, value = _sql_operate(SqlQuery(get_layer(ws), replace(spec, source="order_lines"),
                                         question["as_of_date"], engine), spec)
    except PlanError as error:
        return None if error.reason.startswith(SQL_SHAPE_ERRORS) else f"sql {error.reason}"
    except Exception:  # a SQL compile gap leaves the rulebook answer unchecked, never withheld
        return None
    return "agree" if _same(prediction.get("answer"), value) else "values differ"


# ---- entry point ----------------------------------------------------------------------------

def execute_spec(question: dict[str, Any], spec: Optional[QuerySpec], ws: Any,
                 engine: Optional[TemporalEngine] = None) -> tuple[dict[str, Any], str]:
    """Answer one question from its spec; abstains with a reason when it cannot."""
    qid = question["id"]
    engine = engine or TemporalEngine()
    # A rule read from the question's words answers what the spec cannot express; the SQL of
    # the spec computes something else, so it does not check it.
    ruled = word_rule_answer(question, ws, engine)
    if ruled is not None:
        return ruled[0], f"rule:{ruled[1]}"
    if spec is None:
        return OutputFormatter.format(qid, "abstain", None), "invalid_spec"
    if not spec.answerable:
        return OutputFormatter.format(qid, "unanswerable", None, spec.reason), "unanswerable_spec"
    legacy = to_legacy_plan(spec)
    if legacy is not None:
        prediction, status = execute_plan(question, legacy, ws, engine)
        verdict = cross_check(question, spec, ws, engine, prediction)
        if verdict == "agree":
            return prediction, f"dpc:{status}"
        if verdict is not None:
            return OutputFormatter.format(qid, "abstain", None), f"dpc_divergence:{verdict}"
        return prediction, f"rulebook:{status}"
    if spec.measure.metric in STATEFUL_METRICS:
        return OutputFormatter.format(qid, "abstain", None), f"metric_{spec.measure.metric}_filters_unsupported"
    try:
        query = SqlQuery(get_layer(ws), spec, question["as_of_date"], engine)
        answer_type, value = _sql_operate(query, spec)
    except PlanError as error:
        if not_answerable(error.reason):
            return OutputFormatter.format(qid, "unanswerable", None, not_answerable(error.reason)), error.reason
        return OutputFormatter.format(qid, "abstain", None), error.reason
    if value is None:
        return OutputFormatter.format(qid, "abstain", None), "no_value"
    return OutputFormatter.format(qid, answer_type, value), f"sql:{spec.operation}"


def execute_hybrid_duckdb(question: dict[str, Any], spec: Any, ws: Any,
                          engine: Optional[TemporalEngine] = None) -> tuple[Optional[dict[str, Any]], str]:
    """Execute the semantic QuerySpec directly on DuckDB (Tầng 2: Semantic-Guided Hybrid Execution)."""
    if spec is None:
        return None, "no_spec"
    engine = engine or TemporalEngine()
    qid = question["id"]
    try:
        layer = get_layer(ws)
        if isinstance(spec, dict):
            from datamate.llm.query_spec import parse_spec
            spec = parse_spec(spec, layer)
        if spec is None or not getattr(spec, "answerable", False):
            return None, "unanswerable_spec"
        if spec.measure.metric in STATE_SQL_METRICS:
            val = _state_value(question, spec, layer, engine)
            if val is not None:
                return OutputFormatter.format(qid, spec.answer_type, val), "hybrid_state_sql"
        target_spec = spec
        if spec.source in ("order_lines", "orders"):
            target_spec = replace(spec, source="order_lines")
        query = SqlQuery(layer, target_spec, question["as_of_date"], engine)
        ans_type, val = _sql_operate(query, target_spec)
        if val is not None:
            return OutputFormatter.format(qid, ans_type, val), f"hybrid_sql:{target_spec.operation}"
    except PlanError as pe:
        return None, f"hybrid_plan_error:{pe.reason}"
    except Exception as exc:
        return None, f"hybrid_error:{type(exc).__name__}"
    return None, "no_value"
