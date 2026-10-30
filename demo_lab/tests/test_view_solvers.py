"""View solver: family filters, rulebook formats and fall-through to P0."""

import unittest
from types import SimpleNamespace

import pandas as pd

from demo_lab.ingest.canonical_views import CanonicalViews
from demo_lab.p0.view_solvers import answer, family, solve


def _views(complete=True, with_purchase=True):
    views = CanonicalViews(shop_id="demo", readme=None)
    views.meta = {"data_end_date": "2026-03-31", "sales_min_date": "2025-01-01",
                  "sales_max_date": "2026-03-31", "readme_complete": complete}
    if with_purchase:
        views.views["purchase"] = pd.DataFrame({
            "receipt_id": ["P1", "P1", "P2", "P3"],
            "receipt_date": ["2026-03-02", "2026-03-02", "2026-03-10", "2026-03-11"],
            "product": ["Bia Tiger", "Gạo", "Bia Tiger", "Bia Tiger"],
            "product_key": ["bia_tiger", "gao", "bia_tiger", "bia_tiger"],
            "unit": ["thùng", "bao", "thùng", "thùng"],
            "qty": [2.0, 1.0, 1.0, 5.0],
            "line_amount": [600000.0, 500000.0, 330000.0, 1500000.0],
            "receipt_total": [1100000.0, 1100000.0, 330000.0, 1500000.0],
            "is_cancelled": [False, False, False, True],
        })
    views.views["inventory"] = pd.DataFrame({
        "product": ["Bia Tiger"], "product_key": ["bia_tiger"], "stock_base_qty": [53.0],
    })
    views.unit_factors = {("bia_tiger", "thung"): 24.0}
    views.base_units = {"bia_tiger": "lon"}
    return views


class FamilyTests(unittest.TestCase):
    def test_recognised_forms(self):
        self.assertEqual(family("tháng này tổng giá trị các phiếu nhập hàng là bao nhiu"), "purchase_total")
        self.assertEqual(family("tong tien nhap hang thang 4/2025 la bnhiu"), "purchase_total")
        self.assertEqual(family("Tháng 5/2026 giá nhập bình quân một hộp Bánh croissant là bao nhiêu?"), "avg_import_price")
        self.assertEqual(family("Hết hôm nay, Gas Saigon Petro 12kg còn lại mấy bình trong kho?"), "stock_on_day")

    def test_other_forms_are_left_to_p0(self):
        for question in [
            "Tháng 11/2025 tiền nhập hàng từ nhà cung cấp nào cao nhất?",
            "Tháng 5/2025 cửa hàng bán được tổng cộng bao nhiêu tiền?",
            "đến hết ngày 24/04/2026, cửa hàng còn bao nhiêu khách chưa trả hết nợ",
            "tính theo giá vốn, tiền hàng nằm trong kho vào cuối ngày 14/09/2026 là bao nhiêu",
        ]:
            with self.subTest(question=question):
                self.assertIsNone(family(question))


class AnswerTests(unittest.TestCase):
    def test_purchase_total_counts_each_receipt_once_and_skips_cancelled(self):
        result, _ = answer("purchase_total", "tổng tiền nhập hàng tháng 3/2026", "2026-03-01", "2026-03-31", _views())
        self.assertEqual(result[:2], ("number", 1430000))

    def test_average_import_price_is_weighted_by_quantity_in_the_asked_unit(self):
        result, _ = answer("avg_import_price", "giá nhập bình quân một thùng Bia Tiger tháng 3/2026",
                           "2026-03-01", "2026-03-31", _views())
        self.assertEqual(result[:2], ("number", 310000))  # (600000 + 330000) / 3

    def test_period_wholly_outside_the_data_is_unanswerable_not_zero(self):
        result, reason = answer("purchase_total", "tổng tiền nhập hàng tháng 6/2024", "2024-06-01", "2024-06-30", _views())
        self.assertEqual((result[0], reason), ("unanswerable", "outside_data"))

    def test_shop_that_records_no_purchases_is_unanswerable_only_with_a_complete_readme(self):
        result, _ = answer("purchase_total", "q", "2026-03-01", "2026-03-31", _views(with_purchase=False))
        self.assertEqual(result[0], "unanswerable")
        result, _ = answer("purchase_total", "q", "2026-03-01", "2026-03-31", _views(complete=False, with_purchase=False))
        self.assertIsNone(result)

    def test_stock_in_large_units_is_a_whole_and_remainder_list(self):
        views = _views()
        result, _ = answer("stock_on_day", "cuối ngày hôm nay Bia Tiger còn mấy thùng chẵn, mấy lon lẻ",
                           "2026-03-31", "2026-03-31", views)
        self.assertEqual(result[:2], ("list", [2, 5]))
        result, _ = answer("stock_on_day", "hết hôm nay Bia Tiger còn bao nhiêu lon", "2026-03-31", "2026-03-31", views)
        self.assertEqual(result[:2], ("number", 53))
        result, reason = answer("stock_on_day", "hết hôm nay Bia Tiger còn mấy thùng", "2026-03-31", "2026-03-31", views)
        self.assertIsNone(result)
        self.assertEqual(reason, "large_unit_without_remainder")

    def test_solve_never_raises_and_returns_none_for_unknown_questions(self):
        engine = SimpleNamespace(resolve=lambda q, d: SimpleNamespace(start_date="2026-03-01", end_date="2026-03-31"))
        self.assertIsNone(solve("doanh thu tháng 3/2026", "2026-03-31", SimpleNamespace(), engine))
        broken = SimpleNamespace(resolve=lambda q, d: (_ for _ in ()).throw(ValueError("bad")))
        self.assertIsNone(solve("tổng tiền nhập hàng tháng này", "2026-03-31", SimpleNamespace(), broken))


if __name__ == "__main__":
    unittest.main()
