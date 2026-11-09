"""Plan executor on a small synthetic shop: rulebook definitions and operations."""

import unittest
from types import SimpleNamespace

import pandas as pd

from datamate.engine_core.temporal import TemporalEngine
from datamate.ingest.canonical_views import CanonicalViews
from datamate.engine.plan_executor import execute_plan

AS_OF = "2026-03-31"


def _line(order, day, product, amount, qty=1, status="hoàn thành", hour=10.0, customer="Khách lẻ",
          customer_id=None, category="cà phê", cost=1000):
    return {"_order_id": order, "_order_date": day, "_order_hour": hour, "_status": status,
            "_is_valid_order": status == "hoàn thành", "_is_cancelled": status == "huỷ",
            "_is_returned": status == "trả hàng", "_product": product, "_qty": qty, "_base_qty": qty,
            "_amount": amount, "_cost": cost, "_customer": customer, "_customer_id": customer_id,
            "_category": category, "_price": amount / qty, "_debt": 0, "_order_total": amount, "_paid": amount}


def _workspace():
    rows = [
        _line("O1", "2026-03-02", "Cà phê sữa (M)", 30000, hour=9.5, customer="Lan", customer_id="KH1"),
        _line("O1", "2026-03-02", "Phí phục vụ", 5000, hour=9.5, customer="Lan", customer_id="KH1", category=""),
        _line("O2", "2026-03-02", "Cà phê sữa (M)", 30000, status="huỷ", hour=15.0),
        _line("O3", "2026-03-03", "Trà đào (L)", 40000, hour=14.5),
        _line("O3", "2026-03-03", "Cà phê sữa (M)", 30000, status="trả hàng", hour=14.5),
        _line("O4", "2026-03-03", "Trà đào (L)", 40000, qty=2, status="đang giao", hour=14.5,
              customer="Lan", customer_id="KH1", category="trà"),
        _line("O5", "2026-02-10", "Trà đào (L)", 20000, hour=8.0, category="trà"),
        _line("O5", "2026-02-10", "Trà đào (L)", 20000, hour=8.0, category="trà"),  # export duplicate (§8)
    ]
    ws = SimpleNamespace(biz_id="demo", tables={"sales": pd.DataFrame(rows)}, dir_path=None)
    views = CanonicalViews(shop_id="demo", readme=None)
    views.meta = {"data_end_date": AS_OF}
    views.views["catalog"] = pd.DataFrame({"product_code": ["SP2", "SP1"], "product": ["Cà phê sữa (M)", "Trà đào (L)"]})
    ws._canonical_views = views
    return ws


def _plan(measure, operation="value", answer_type="number", periods=("tháng 3/2026",), **extra):
    plan = {"answerable": True, "measure": measure, "operation": operation, "answer_type": answer_type,
            "periods": [{"text": p} for p in periods]}
    plan.update(extra)
    return plan


class PlanExecutorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def run_plan(self, plan):
        ws = _workspace()
        return execute_plan({"id": "q", "as_of_date": AS_OF}, plan, ws, self.engine)

    def test_revenue_counts_delivering_orders_and_drops_whole_returned_orders(self):
        prediction, status = self.run_plan(_plan("revenue"))
        self.assertEqual(status, "value:revenue")
        self.assertEqual(prediction["answer"], 30000 + 5000 + 40000)  # O1 incl. service fee, O4

    def test_order_count_and_cancel_rate_use_order_level_status(self):
        self.assertEqual(self.run_plan(_plan("order_count"))[0]["answer"], 2)
        self.assertEqual(self.run_plan(_plan("cancel_rate", answer_type="percent"))[0]["answer"], 25.0)

    def test_quantity_skips_service_fee_lines_and_export_duplicates(self):
        self.assertEqual(self.run_plan(_plan("quantity"))[0]["answer"], 3)
        self.assertEqual(self.run_plan(_plan("quantity", periods=("tháng 2/2026",)))[0]["answer"], 1)

    def test_afternoon_shift_includes_fractional_hours(self):
        plan = _plan("revenue", filters=[{"field": "shift", "value": "afternoon"}])
        self.assertEqual(self.run_plan(plan)[0]["answer"], 40000)

    def test_argmax_day_and_top_products_break_ties_by_code(self):
        self.assertEqual(self.run_plan(_plan("revenue", "argmax", "date", group_by="day"))[0]["answer"], "2026-03-03")
        prediction, _ = self.run_plan(_plan("quantity", "top_k", "list", group_by="product", k=2))
        self.assertEqual(prediction["answer"], ["Trà đào (L)", "Cà phê sữa (M)"])

    def test_share_change_and_count_groups(self):
        share = _plan("revenue", "share", "percent", part_filters=[{"field": "category", "value": "trà"}])
        self.assertEqual(self.run_plan(share)[0]["answer"], round(40000 / 75000 * 100, 2))
        change = _plan("revenue", "change_pct", "percent", compare={"kind": "previous_period"})
        self.assertEqual(self.run_plan(change)[0]["answer"], round((75000 - 20000) / 20000 * 100, 2))
        days = _plan("revenue", "count_groups", group_by="day", having={"op": ">=", "value": 40000})
        self.assertEqual(self.run_plan(days)[0]["answer"], 1)

    def test_customer_identity_uses_codes_and_skips_walk_in(self):
        prediction, _ = self.run_plan(_plan("revenue", "argmax", "string", group_by="customer"))
        self.assertEqual(prediction["answer"], "Lan")

    def test_period_outside_the_data_is_unanswerable(self):
        prediction, status = self.run_plan(_plan("revenue", periods=("tháng 3/2024",)))
        self.assertEqual((prediction["type"], status), ("unanswerable", "outside_data"))

    def test_unknown_product_abstains_with_reason(self):
        plan = _plan("revenue", filters=[{"field": "product", "value": "bánh mì"}])
        prediction, status = self.run_plan(plan)
        self.assertEqual((prediction["type"], status), ("abstain", "product_unresolved"))

    def test_size_that_is_not_m_or_l_is_part_of_the_product_name(self):
        plan = _plan("revenue", filters=[{"field": "product", "value": "Trà"}, {"field": "size", "value": "đào (L)"}])
        self.assertEqual(self.run_plan(plan)[0]["answer"], 40000)

    def test_customer_count_with_threshold_counts_orders_per_customer(self):
        plan = _plan("customer_count", "count_groups", group_by="customer", having={"op": ">=", "value": 2})
        self.assertEqual(self.run_plan(plan)[0]["answer"], 1)  # Lan: O1 and O4

    def test_invalid_and_unanswerable_plans(self):
        self.assertEqual(self.run_plan({"measure": "revenue"})[1], "invalid_plan")
        prediction, _ = self.run_plan({"answerable": False, "answer_type": "unanswerable"})
        self.assertEqual(prediction["type"], "unanswerable")


def _debt_workspace():
    """Three credit orders, one COD order; payments at purchase and later (rulebook §4)."""
    rows = [
        _line("D1", "2026-03-01", "Trà đào (L)", 100000, customer="Lan 0901234567", customer_id="KH1"),
        _line("D2", "2026-03-05", "Trà đào (L)", 50000, customer="Minh", customer_id="KH2"),
        _line("D3", "2026-03-10", "Trà đào (L)", 80000, customer="Khách lẻ"),
        _line("D4", "2026-03-10", "Trà đào (L)", 70000, customer="Minh", customer_id="KH2"),
    ]
    sales = pd.DataFrame(rows)
    sales["_payment_method"] = ["debt", "debt", "debt", "cod"]
    ws = SimpleNamespace(biz_id="debt", tables={"sales": sales}, dir_path=None)
    views = CanonicalViews(shop_id="debt", readme=None)
    views.meta = {"data_end_date": AS_OF}
    views.views["order_info"] = pd.DataFrame({"order_id": ["D1", "D2", "D3", "D4"],
                                              "order_due": [110000.0, 50000.0, 80000.0, 70000.0],
                                              "customer_code": ["KH1", "KH2", None, "KH2"]})
    views.views["customers"] = pd.DataFrame({"customer_code": ["KH1", "KH2"], "customer_name": ["Lan", "Minh"]})
    views.views["payments"] = pd.DataFrame({
        "order_id": ["D1", "D1", "D2", "D3"], "amount": [10000.0, 40000.0, 50000.0, 30000.0],
        "paid_date": ["2026-03-01", "2026-03-20", "2026-03-06", "2026-03-10"]})
    ws._canonical_views = views
    return ws


class DebtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def run_plan(self, plan):
        return execute_plan({"id": "q", "as_of_date": AS_OF}, plan, _debt_workspace(), self.engine)

    def test_outstanding_debt_counts_walk_in_and_skips_cod(self):
        plan = {"answerable": True, "measure": "debt_outstanding", "operation": "value", "answer_type": "number",
                "as_of": {"text": "đến hết ngày 15/03/2026"}}
        self.assertEqual(self.run_plan(plan)[0]["answer"], 100000 + 50000)  # D1 still 100k, D3 walk-in 50k

    def test_debtor_count_excludes_walk_in_and_fully_paid_orders(self):
        plan = {"answerable": True, "measure": "debtor_count", "operation": "value", "answer_type": "number",
                "as_of": {"text": "đến hết ngày 15/03/2026"}}
        self.assertEqual(self.run_plan(plan)[0]["answer"], 1)

    def test_repaid_counts_only_payments_after_the_purchase_day(self):
        plan = {"answerable": True, "measure": "debt_repaid", "operation": "value", "answer_type": "number",
                "periods": [{"text": "tháng 3/2026"}]}
        self.assertEqual(self.run_plan(plan)[0]["answer"], 40000 + 50000)

    def test_added_debt_is_what_was_not_paid_on_the_purchase_day(self):
        plan = {"answerable": True, "measure": "debt_added", "operation": "value", "answer_type": "number",
                "periods": [{"text": "tháng 3/2026"}]}
        self.assertEqual(self.run_plan(plan)[0]["answer"], 100000 + 50000 + 50000)

    def test_debt_table_uses_customer_list_names_without_phone_numbers(self):
        plan = {"answerable": True, "measure": "debt_outstanding", "operation": "table", "answer_type": "table",
                "group_by": "customer", "k": 3, "measures": ["debt_outstanding"], "as_of": {"text": "đến hết ngày 31/03/2026"}}
        prediction, _ = self.run_plan(plan)
        self.assertEqual(prediction["answer"], {"columns": ["khach_hang", "so_tien_no"], "rows": [["Lan", 60000]]})


def _lot_workspace():
    """Two lots of one drug bought at different prices; one sale, one cancelled sale."""
    rows = [_line("S1", "2026-03-05", "Oresol", 10000), _line("S2", "2026-03-06", "Oresol", 10000, status="huỷ")]
    ws = SimpleNamespace(biz_id="lots", tables={"sales": pd.DataFrame(rows)}, dir_path=None)
    views = CanonicalViews(shop_id="lots", readme=None)
    views.meta = {"data_end_date": AS_OF}
    views.views["catalog"] = pd.DataFrame({"product_code": ["SP1"], "product": ["Oresol"]})
    lots = pd.DataFrame({"receipt_id": ["PN1", "PN2"], "lot": ["A", "B"], "product_code": ["SP1", "SP1"],
                         "product": ["Oresol", "Oresol"], "product_key": ["oresol", "oresol"],
                         "expiry": ["2026-04-10", "2026-03-20"], "base_qty": [20.0, 10.0],
                         "receipt_date": ["2026-03-01", "2026-03-01"]})
    views.views["lots"] = lots
    views.views["purchase"] = pd.DataFrame({"receipt_id": ["PN1", "PN2"], "lot": ["A", "B"],
                                            "line_amount": [40000.0, 30000.0], "base_qty": [20.0, 10.0]})
    views.views["stock_moves"] = pd.DataFrame({
        "lot": ["A", "B", "A", "A"], "date": ["2026-03-01", "2026-03-01", "2026-03-05", "2026-03-06"],
        "qty": [20.0, 10.0, -5.0, -15.0], "kind": ["lot_in", "lot_in", "lot_sold", "lot_sold"],
        "order_cancelled": [False, False, False, True]})
    ws._canonical_views = views
    return ws


class LotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def run_plan(self, plan):
        return execute_plan({"id": "q", "as_of_date": "2026-03-15"}, plan, _lot_workspace(), self.engine)

    def test_expiring_capital_uses_each_lot_price_and_ignores_cancelled_sales(self):
        plan = _plan("expiring_stock_value", periods=(), filters=[{"field": "expiry_within_days", "value": 30}])
        self.assertEqual(self.run_plan(plan)[0]["answer"], 15 * 2000 + 10 * 3000)

    def test_nearest_expiry_skips_expired_lots(self):
        plan = _plan("nearest_expiry", answer_type="date", periods=(), filters=[{"field": "product", "value": "oresol"}])
        self.assertEqual(self.run_plan(plan)[0]["answer"], "2026-03-20")
        later = execute_plan({"id": "q", "as_of_date": "2026-03-25"}, plan, _lot_workspace(), self.engine)
        self.assertEqual(later[0]["answer"], "2026-04-10")

    def test_lot_count_in_expiry_window(self):
        plan = _plan("stock_quantity", "count_groups", periods=(), group_by="lot", having={"op": ">", "value": 0},
                     filters=[{"field": "expiry_between", "value": "từ 15/03/2026 đến hết 31/03/2026"}])
        self.assertEqual(self.run_plan(plan)[0]["answer"], 1)


def _shop(rows):
    ws = SimpleNamespace(biz_id="demo", tables={"sales": pd.DataFrame(rows)}, dir_path=None)
    views = CanonicalViews(shop_id="demo", readme=None)
    views.meta = {"data_end_date": AS_OF}
    names = sorted({row["_product"] for row in rows})
    views.views["catalog"] = pd.DataFrame({"product_code": [f"SP{i}" for i in range(len(names))], "product": names})
    ws._canonical_views = views
    return ws, views


class PriceAndStockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def answer(self, ws, plan):
        return execute_plan({"id": "q", "as_of_date": AS_OF}, plan, ws, self.engine)

    def test_unit_price_counts_cancelled_lines_of_the_day(self):
        prediction, _ = self.answer(_workspace(), _plan("unit_price_on_day", periods=("ngày 02/03/2026",),
                                                        filters=[{"field": "product", "value": "Cà phê sữa (M)"}]))
        self.assertEqual(prediction["answer"], 30000)

    def test_price_rise_found_from_the_new_price(self):
        rows = [_line(f"A{d}", f"2026-02-{d:02d}", "Bánh mì", 10000) for d in range(1, 8)]
        rows += [_line(f"B{d}", f"2026-02-{d:02d}", "Bánh mì", 24000, qty=2) for d in range(8, 15)]
        rows.append(_line("C1", "2026-02-01", "Sữa đậu", 8000))  # one name only would read as a placeholder
        ws, _ = _shop(rows)
        plan = _plan("price_change_effect", answer_type="percent", periods=(),
                     filters=[{"field": "product", "value": "Bánh mì"}], params={"new_price": "12.000đ", "window_days": 7})
        prediction, _ = self.answer(ws, plan)
        self.assertEqual(prediction["answer"], 100.0)
        missing = {**plan, "params": {"new_price": 15000, "window_days": 7}}
        self.assertEqual(self.answer(ws, missing)[0]["type"], "abstain")

    def test_stock_value_at_catalog_cost_one_entry_per_item(self):
        ws, views = _shop([_line("O1", "2026-03-02", "Cà phê sữa (M)", 30000)])
        views.views["inventory"] = pd.DataFrame({"product": ["Sữa 500 ml", "Sữa 500ml", "Đường", "Muối"],
                                                 "stock_base_qty": [3, 3, 2, 0]})
        views.views["catalog"] = pd.DataFrame({"product": ["Sữa 500ml", "Đường", "Muối"], "cost": [1000, 500, 9]})
        prediction, _ = self.answer(ws, _plan("stock_value", periods=(), as_of={"text": "hết ngày 31/03/2026"}))
        self.assertEqual(prediction["answer"], 4000)


class QuantityRepairTests(unittest.TestCase):
    def test_a_misread_quantity_comes_from_amount_and_price(self):
        from datamate.engine.plan_context import build_sales_context
        row = {**_line("O1", "2026-03-02", "Cát", 600000, qty=2), "_qty": 2_000_000, "_base_qty": 2_000_000,
               "_price": 300000}
        ws, _ = _shop([row, _line("O2", "2026-03-02", "Đá", 380000)])
        lines = build_sales_context(ws).lines.set_index("product")
        self.assertEqual((lines.loc["Cát", "qty"], lines.loc["Cát", "base_qty"]), (2, 2))
        self.assertEqual(lines.loc["Đá", "qty"], 1)

    def test_a_shuffled_base_column_falls_back_to_the_sold_quantity(self):
        from datamate.engine.plan_context import build_sales_context
        qty, shuffled = [1, 2, 3, 4], [4, 3, 1, 2]
        rows = [{**_line(f"O{i}", "2026-03-02", "Thuốc", 1000 * q, qty=q), "_base_qty": b}
                for i, (q, b) in enumerate(zip(qty, shuffled))]
        ws, _ = _shop(rows)
        self.assertEqual(build_sales_context(ws).lines["base_qty"].tolist(), qty)


if __name__ == "__main__":
    unittest.main()


class CashByShiftTests(unittest.TestCase):
    """Cash is counted by the payment's own time, debt repayments included, cancelled orders left out."""

    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def shop(self, hours=True):
        rows = [_line("O1", "2026-03-02", "Cà phê", 30000), _line("O2", "2026-03-02", "Cà phê", 30000, status="huỷ"),
                _line("O3", "2026-03-02", "Trà", 40000), _line("O4", "2026-03-03", "Trà", 40000)]
        ws, views = _shop(rows)
        views.views["payments"] = pd.DataFrame({
            "order_id": ["O1", "O2", "OLD", "O3", "O4"],
            "amount": [30000.0, 30000.0, 50000.0, 40000.0, 40000.0],
            "paid_date": ["2026-03-02", "2026-03-02", "2026-03-02", "2026-03-02", "2026-03-03"],
            "paid_hour": [9.0, 15.0, 16.5, 10.0, 9.0] if hours else [None] * 5,
            "payment_method": ["Tiền mặt", "Tiền mặt", "cash", "Chuyển khoản", "Tiền mặt"]})
        return ws

    def answer(self, ws, shift=None):
        filters = [{"field": "shift", "value": shift}] if shift else []
        return execute_plan({"id": "q", "as_of_date": AS_OF},
                            _plan("cash_received", periods=("ngày 02/03/2026",), filters=filters), ws, self.engine)

    def test_shifts_split_the_day_by_payment_time(self):
        ws = self.shop()
        self.assertEqual(self.answer(ws, "sáng")[0]["answer"], 30000)     # transfer O3 is not cash
        self.assertEqual(self.answer(ws, "chiều")[0]["answer"], 50000)    # an old debt paid in cash counts
        self.assertEqual(self.answer(ws)[0]["answer"], 80000)             # cancelled O2 never counts

    def test_no_payment_clock_is_no_shift_answer(self):
        prediction, status = self.answer(self.shop(hours=False), "sáng")
        self.assertEqual(prediction["type"], "unanswerable")  # §7: the shop records no payment clock
        self.assertIn("payment_hour_not_recorded", status)
