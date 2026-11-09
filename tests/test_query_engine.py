"""Shop profile typing, QuerySpec checks and the SQL path on a small synthetic shop."""

import unittest
from types import SimpleNamespace

import duckdb
import pandas as pd

from datamate.engine_core.temporal import TemporalEngine
from datamate.engine.query_engine import SqlQuery, _sql_operate, cross_check, to_legacy_plan
from datamate.llm.query_spec import parse_spec
from datamate.ingest.semantic_layer import SemanticLayer
from datamate.ingest.shop_profile import ShopProfile, _column_kind, _profile_table

AS_OF = "2026-03-31"


def _layer() -> SemanticLayer:
    raw = pd.DataFrame({"ngay_giao": ["03/03/2026", "03/03/2026", "10/03/2026", "02/02/2026"],
                        "ma_don": ["D1", "D1", "D2", "D3"], "dot": [1, 1, 2, 1],
                        "tai_xe": ["Anh Tư", "Anh Tư", "Chị Năm", "Anh Tư"]})
    info, typed = _profile_table("raw_giao", "giao.xlsx", raw,
                                 {"ngay_giao": "ngày giao", "ma_don": "mã đơn", "dot": "đợt giao (1, 2, 3)", "tai_xe": "tài xế"},
                                 documented=True)
    profile = ShopProfile("demo", "2026-01-01", AS_OF, {info.name: info}, {info.name: typed}, {}, True)
    conn = duckdb.connect(":memory:")
    conn.register(info.name, typed)
    context = SimpleNamespace(data_start="2026-01-01", data_end=AS_OF, product_codes={}, lines=pd.DataFrame())
    return SemanticLayer("demo", conn, profile, context, views={})


def _run(raw: dict) -> tuple[str, object]:
    layer = _layer()
    tables = {t: [c.name for c in i.columns] for t, i in layer.profile.tables.items()}
    spec, errors = parse_spec(raw, tables)
    assert spec is not None, errors
    return _sql_operate(SqlQuery(layer, spec, AS_OF, TemporalEngine()), spec)


def _sales_shop() -> SimpleNamespace:
    """A workspace stand-in whose layer has one small order_lines view."""
    lines = pd.DataFrame({"order_id": ["A", "A", "B", "C"],
                          "order_date": pd.to_datetime(["2026-03-02", "2026-03-02", "2026-03-05", "2026-03-06"]),
                          "product": ["Trà", "Bánh", "TRA ", "Trà"], "amount": [20000.0, 15000.0, 20000.0, 40000.0],
                          "product_key": ["tra", "banh", "tra", "tra"],
                          "base_qty": [1.0, 1.0, 1.0, 2.0], "status": ["xong", "xong", "xong", "huỷ"],
                          "order_valid": [True, True, True, False], "order_cancelled": [False, False, False, True],
                          "is_service_fee": [False] * 4})
    conn = duckdb.connect(":memory:")
    conn.register("order_lines", lines)
    profile = ShopProfile("demo", "2026-01-01", AS_OF, {}, {}, {}, True)
    context = SimpleNamespace(data_start="2026-01-01", data_end=AS_OF, product_codes={}, lines=lines,
                              product_names={"tra": "Trà", "banh": "Bánh"})
    layer = SemanticLayer("demo", conn, profile, context, views={"order_lines": list(lines.columns)})
    return SimpleNamespace(_semantic_layer=layer)


class CrossCheckTests(unittest.TestCase):
    QUESTION = {"id": "q", "question": "Doanh thu tháng 3?", "as_of_date": AS_OF}

    def _spec(self):
        spec, errors = parse_spec({"answer_type": "number", "operation": "value", "source": "order_lines",
                                   "measure": {"metric": "revenue"}, "periods": [{"text": "tháng 3/2026"}]},
                                  {"order_lines": ["order_id", "order_date", "product", "amount"]})
        assert spec is not None, errors
        return spec

    def test_same_answer_on_duckdb_agrees(self):
        verdict = cross_check(self.QUESTION, self._spec(), _sales_shop(), TemporalEngine(),
                              {"id": "q", "type": "number", "answer": 55000})
        self.assertEqual(verdict, "agree")

    def test_different_answer_is_reported(self):
        verdict = cross_check(self.QUESTION, self._spec(), _sales_shop(), TemporalEngine(),
                              {"id": "q", "type": "number", "answer": 95000})  # counted the cancelled order
        self.assertEqual(verdict, "values differ")

    def test_an_item_counts_every_spelling_like_the_rulebook_path(self):
        spec, errors = parse_spec({"answer_type": "number", "operation": "value", "source": "order_lines",
                                   "measure": {"metric": "revenue"}, "periods": [{"text": "tháng 3/2026"}],
                                   "filters": [{"column": "product", "value": "tra"}]},
                                  {"order_lines": ["order_id", "order_date", "product", "amount"]})
        layer = _sales_shop()._semantic_layer
        self.assertEqual(_sql_operate(SqlQuery(layer, spec, AS_OF, TemporalEngine()), spec)[1], 40000)  # "Trà" + "TRA "

    def test_abstain_and_non_sales_metrics_are_not_checked(self):
        shop, engine = _sales_shop(), TemporalEngine()
        self.assertIsNone(cross_check(self.QUESTION, self._spec(), shop, engine, {"id": "q", "type": "abstain"}))
        spec = self._spec()
        spec.measure.metric = "price_change_effect"
        self.assertIsNone(cross_check(self.QUESTION, spec, shop, engine, {"id": "q", "type": "number", "answer": 1}))
        spec.measure.metric = "debt_outstanding"  # this shop has no debt view
        self.assertIsNone(cross_check(self.QUESTION, spec, shop, engine, {"id": "q", "type": "number", "answer": 1}))


class StateSqlTests(unittest.TestCase):
    """Debt (§4) and stock (§5) on DuckDB views, small enough to check by hand."""

    @staticmethod
    def _layer() -> SemanticLayer:
        conn = duckdb.connect(":memory:")
        conn.register("debt_orders", pd.DataFrame({
            "order_id": ["A", "B", "C"], "order_date": ["2026-03-01", "2026-03-02", "2026-03-03"],
            "customer_key": ["K1", "K2", "K1"], "total": [100000.0, 50000.0, 70000.0],
            "credit": [True, True, False], "eligible": [True, True, False], "cancelled": [False, False, True]}))
        conn.register("payments", pd.DataFrame({
            "order_id": ["A", "A", "B"], "amount": [40000.0, 60000.0, 10000.0],
            "paid_date": ["2026-03-01", "2026-03-10", "2026-03-05"]}))
        conn.register("stock_moves", pd.DataFrame({
            "product_key": ["tra", "tra", "tra"], "date": ["2026-03-01", "2026-03-04", "2026-03-04"],
            "qty": [10.0, -3.0, -2.0], "order_cancelled": [False, False, True]}))
        profile = ShopProfile("demo", "2026-03-01", AS_OF, {}, {}, {}, True)
        context = SimpleNamespace(data_start="2026-03-01", data_end=AS_OF)
        return SemanticLayer("demo", conn, profile, context, views={}, state_views=("debt_orders", "stock_moves"))

    def test_debt_measures(self):
        from datamate.engine.plan_context import Period
        from datamate.engine.state_sql import debt_value
        layer = self._layer()
        self.assertEqual(debt_value(layer, "debt_outstanding", None, "2026-03-05"), 100000.0)  # A 60k + B 40k
        self.assertEqual(debt_value(layer, "debt_outstanding", None, "2026-03-10"), 40000.0)
        self.assertEqual(debt_value(layer, "debtor_count", None, "2026-03-05"), 2.0)
        self.assertEqual(debt_value(layer, "debt_outstanding", None, "2026-03-05", {"K1"}), 60000.0)
        march = Period("2026-03-01", "2026-03-31")
        self.assertEqual(debt_value(layer, "debt_added", march, AS_OF), 110000.0)  # A 100k - 40k paid that day, B 50k
        self.assertEqual(debt_value(layer, "debt_repaid", march, AS_OF), 70000.0)

    def test_stock_from_lot_moves_skips_cancelled_orders(self):
        from datamate.engine.state_sql import stock_at
        layer = self._layer()
        self.assertEqual(stock_at(layer, "tra", "2026-03-04"), 7.0)
        self.assertEqual(stock_at(layer, "tra", "2026-03-01"), 10.0)
        self.assertIsNone(stock_at(layer, "ca_phe", "2026-03-04"))


class ProfileTests(unittest.TestCase):
    def test_column_kinds_follow_cell_shapes_and_descriptions(self):
        self.assertEqual(_column_kind(pd.Series(["03/03/2026", "4/3/2026"]), None), "date")
        self.assertEqual(_column_kind(pd.Series(["38.400đ", "96k", "1.200.000"]), None), "number")
        self.assertEqual(_column_kind(pd.Series(["Coca Cola 330ml", "Pepsi"]), "tên hàng"), "text")
        self.assertEqual(_column_kind(pd.Series([1001, 1002]), "mã đơn"), "text")  # codes are names


class QuerySpecTests(unittest.TestCase):
    TABLES = {"order_lines": ["order_id", "order_date", "product", "shift", "amount"], "raw_giao": ["ma_don", "dot"]}

    def test_unknown_table_and_column_are_rejected(self):
        self.assertIsNone(parse_spec({"answer_type": "number", "operation": "value", "source": "raw_x",
                                      "measure": {"metric": "revenue"}}, self.TABLES)[0])
        spec, errors = parse_spec({"answer_type": "number", "operation": "value", "source": "raw_giao",
                                   "measure": {"agg": "sum", "column": "so_luong"}}, self.TABLES)
        self.assertIsNone(spec)
        self.assertIn("not in table", errors[0])

    def test_malformed_output_never_raises(self):
        for junk in (None, 3, [], {"measure": [1]}, {"answer_type": "number", "operation": ["value"]},
                     {"answer_type": "number", "operation": "value", "filters": 5, "periods": "x", "series": 1}):
            parse_spec(junk, self.TABLES)

    def test_business_filters_take_the_rulebook_path(self):
        spec, _ = parse_spec({"answer_type": "number", "operation": "value", "measure": {"metric": "revenue"},
                              "periods": [{"text": "tháng 3/2026"}],
                              "filters": [{"column": "shift", "value": "chiều"}]}, self.TABLES)
        self.assertEqual(to_legacy_plan(spec)["filters"], [{"field": "shift", "value": "chiều", "negate": False}])
        spec.filters[0].op = "contains"
        self.assertIsNone(to_legacy_plan(spec))

    def test_a_part_outside_a_share_narrows_the_rows(self):
        spec, _ = parse_spec({"answer_type": "string", "operation": "argmax", "measure": {"metric": "revenue"},
                              "group_by": "product", "periods": [{"text": "tháng 3/2026"}],
                              "part_filters": [{"column": "shift", "value": "chiều"}]}, self.TABLES)
        self.assertEqual([(f.column, f.value) for f in spec.filters], [("shift", "chiều")])
        self.assertEqual(spec.part_filters, [])
        share, _ = parse_spec({"answer_type": "percent", "operation": "share", "measure": {"metric": "revenue"},
                               "part_filters": [{"column": "shift", "value": "chiều"}]}, self.TABLES)
        self.assertEqual(len(share.part_filters), 1)


class SqlPathTests(unittest.TestCase):
    def test_count_distinct_over_two_columns_in_a_month(self):
        raw = {"answer_type": "number", "operation": "value", "source": "raw_giao",
               "measure": {"agg": "count_distinct", "column": ["ma_don", "dot"]}, "periods": [{"text": "tháng 3/2026"}]}
        self.assertEqual(_run(raw), ("number", 2))

    def test_text_filter_matches_spelling_without_marks(self):
        raw = {"answer_type": "number", "operation": "value", "source": "raw_giao",
               "measure": {"agg": "count", "column": "*"}, "periods": [{"text": "tháng 3/2026"}],
               "filters": [{"column": "tai_xe", "value": "anh tu"}]}
        self.assertEqual(_run(raw), ("number", 2))

    def test_argmax_by_group(self):
        raw = {"answer_type": "string", "operation": "argmax", "source": "raw_giao", "group_by": "tai_xe",
               "measure": {"agg": "count", "column": "*"}, "periods": [{"text": "từ 01/02/2026 đến 31/03/2026"}]}
        self.assertEqual(_run(raw), ("string", "Anh Tư"))


if __name__ == "__main__":
    unittest.main()
