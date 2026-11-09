"""engine/catalog_attributes.py: brand / size of the product list and an order's fee lines."""

import unittest

import pandas as pd

from datamate.engine_core.temporal import TemporalEngine
from datamate.engine.plan_executor import execute_plan
from datamate.engine.query_engine import execute_spec
from tests.test_plan_executor import AS_OF, _line, _shop


def _mother_and_baby():
    rows = [
        _line("O1", "2026-03-02", "Tã quần Bobby size XL 62 miếng", 300000, qty=2, category="bỉm tã"),
        _line("O1", "2026-03-02", "Sữa Similac số 2 900g", 480000, category="sữa bột"),
        _line("O2", "2026-03-05", "Tã quần Huggies size XL 62 miếng", 150000, category="bỉm tã"),
        _line("O3", "2026-03-06", "Tã dán Bobby size M 76 miếng", 150000, category="bỉm tã"),
        _line("O4", "2026-03-07", "Tã dán Bobby size M 76 miếng", 150000, status="huỷ", category="bỉm tã"),
        _line("O5", "2026-03-08", "Sữa Vinamilk số 2 900g", 900000, qty=3, category="sữa bột"),
    ]
    ws, _ = _shop(rows)
    ws.tables["danhmuc"] = pd.DataFrame({
        "ten_hang": ["Tã quần Bobby size XL 62 miếng", "Tã quần Huggies size XL 62 miếng", "Tã dán Bobby size M 76 miếng",
                     "Sữa Similac số 2 900g", "Sữa Vinamilk số 2 900g"],
        "nhom": ["bỉm tã", "bỉm tã", "bỉm tã", "sữa bột", "sữa bột"],
        "hang": ["Bobby", "Huggies", "Bobby", "Similac", "Vinamilk"],
        "so_size": ["Size XL", "Size XL", "Size M", "Số 2", "Số 2"]})
    ws.tables["order_fees"] = pd.DataFrame({
        "_order_id": ["O1", "O1", "O2", "O4", "O5"], "_order_date": ["2026-03-02", "2026-03-02", "2026-03-05", "2026-03-07", "2026-03-08"],
        "_product": ["Phí ship", "Dùng 50 điểm", "Phí ship", "Phí ship", "Voucher"],
        "_amount": [25000.0, -5000.0, 30000.0, 20000.0, -10000.0]})
    return ws


class CatalogAttributeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def ask(self, text):
        return execute_plan({"id": "q", "as_of_date": AS_OF, "question": text}, None, _mother_and_baby(), self.engine)

    def test_size_summed_over_brands(self):
        out, trace = self.ask("Bỉm size XL tháng 3/2026 cộng tất cả hãng bán ra bao nhiêu bịch?")
        self.assertEqual((trace, out["answer"]), ("catalog_attributes", 3))

    def test_brand_share_of_the_group_skips_cancelled_orders(self):
        out, _ = self.ask("Gộp hết các size, bỉm Bobby được mấy % trên tổng số bịch bỉm bán trong tháng 3/2026?")
        self.assertEqual(out["answer"], 75.0)  # 2 + 1 of 4 bịch; the cancelled O4 is left out

    def test_which_brand_sold_most(self):
        out, _ = self.ask("Tháng 3/2026 sữa bột số 2 của hãng nào bán được nhiều lon nhất?")
        self.assertEqual(out["answer"], "Vinamilk")

    def test_share_of_money_is_left_to_the_parser(self):
        _, trace = self.ask("Tháng 3/2026 bỉm Bobby chiếm bao nhiêu % doanh thu bỉm?")
        self.assertNotEqual(trace, "catalog_attributes")

    def test_ship_fees_of_valid_orders(self):
        out, trace = self.ask("Phí ship thu được tháng 3/2026 cộng lại bao nhiêu?")
        self.assertEqual((trace, out["answer"]), ("catalog_attributes", 55000))  # O4 is cancelled

    def test_rule_answers_where_the_parser_wrote_no_spec(self):
        question = {"id": "q", "as_of_date": AS_OF, "question": "Bỉm size XL tháng 3/2026 cộng tất cả hãng bán ra bao nhiêu bịch?"}
        out, status = execute_spec(question, None, _mother_and_baby(), self.engine)
        self.assertEqual((status, out["answer"]), ("rule:catalog_attributes", 3))

    def test_points_and_voucher_are_what_they_took_off(self):
        self.assertEqual(self.ask("Tháng 3/2026 tiền trừ bằng điểm tích luỹ là bao nhiêu?")[0]["answer"], 5000)
        self.assertEqual(self.ask("Tháng 3/2026 tổng tiền giảm bằng voucher là bao nhiêu?")[0]["answer"], 10000)


if __name__ == "__main__":
    unittest.main()
