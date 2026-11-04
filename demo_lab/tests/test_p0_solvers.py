"""P0 solvers merged from hieple241: what each answers and what it leaves to the others."""

import unittest
from types import SimpleNamespace
from unittest import mock

import duckdb
import pandas as pd

from app.temporal import TemporalEngine
from demo_lab.paths import TRAIN_DIR

AS_OF = "2026-03-31"


def _sales() -> pd.DataFrame:
    """Five March orders: A, B (cash), C (COD), a walk-in, and a cancelled order of A."""
    return pd.DataFrame({
        "_order_id": ["O1", "O2", "O3", "O4", "O5", "O6"],
        "_order_date": ["2026-03-02", "2026-03-05", "2026-03-09", "2026-03-12", "2026-03-15", "2026-03-20"],
        "_is_valid_order": [True, True, True, True, True, False],
        "_is_cancelled": [False, False, False, False, False, True],
        "_amount": [100000.0, 200000.0, 50000.0, 70000.0, 30000.0, 999000.0],
        "_payment_method": ["Tiền mặt", "Tiền mặt", "Chuyển khoản", "COD", "Tiền mặt", "Tiền mặt"],
        "_customer": ["Khách A", "Khách A", "Khách B", "Khách C", "Khách lẻ", "Khách A"],
        "_product": ["Bánh mì"] * 6,
        "_base_qty": [1.0] * 6,
    })


def _workspace(sales: pd.DataFrame, context=None) -> SimpleNamespace:
    conn = duckdb.connect()
    conn.register("sales", sales)
    ws = SimpleNamespace(tables={"sales": sales}, duckdb_conn=conn)
    if context is not None:
        ws._sales_context = context  # build_sales_context reads this cache first
    return ws


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine(str(TRAIN_DIR / "calendar.csv"))
        cls.ws = _workspace(_sales())

    def test_order_count_counts_valid_orders(self):
        from demo_lab.p0.order_solvers import solve_order_count
        result = solve_order_count("Tháng 3/2026 có bao nhiêu đơn hàng?", AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("number", 5))
        result = solve_order_count("Tháng 3/2026 có mấy đơn bị hủy?", AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("number", 1))

    def test_order_count_leaves_other_counts_alone(self):
        from demo_lab.p0.order_solvers import solve_order_count
        for question in ["Tháng 3/2026 ca sáng có bao nhiêu đơn hàng?",
                         "Tháng 3/2026 số đơn ca chiều hơn hay kém ca sáng bao nhiêu %?",
                         "Tháng 3/2026 có bao nhiêu đơn từ 100.000 đồng trở lên?",
                         "Ai là khách có số đơn nhiều nhất tháng 3/2026?",
                         "Tháng 3/2026 có bao nhiêu đơn bị hủy vì giao trễ?"]:
            with self.subTest(question=question):
                self.assertIsNone(solve_order_count(question, AS_OF, self.ws, self.engine))

    def test_specific_product_sums_sales_and_leaves_stock_alone(self):
        from demo_lab.p0.product_solvers import solve_specific_product
        ws = _workspace(_sales().assign(_qty=1.0))
        result = solve_specific_product("Tháng 3/2026 bánh mì bán ra bao nhiêu?", AS_OF, ws, self.engine)
        self.assertEqual(result[:2], ("number", 5))
        for question in ["Tồn kho bánh mì cuối ngày hôm nay là bao nhiêu cái?",
                         "Cuối ngày hôm nay bánh mì còn bao nhiêu cái?",
                         "bánh mì trong kho còn mấy hộp chẵn, lẻ bao nhiêu cái"]:
            with self.subTest(question=question):
                self.assertIsNone(solve_specific_product(question, AS_OF, ws, self.engine))

    def test_customer_threshold_skips_walk_ins_and_shares(self):
        from demo_lab.p0.customer_solvers import solve_customer_threshold
        result = solve_customer_threshold("Tháng 3/2026 có bao nhiêu khách mua ít nhất 2 đơn?", AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("number", 1))  # Khách A; the cancelled order does not count
        self.assertIsNone(solve_customer_threshold(
            "Tháng 3/2026 khách mua từ 2 đơn trở lên chiếm bao nhiêu % số khách?", AS_OF, self.ws, self.engine))

    def test_payment_revenue_one_or_two_methods(self):
        from demo_lab.p0.payment_solver import solve_payment_revenue
        result = solve_payment_revenue("Tháng 3/2026 doanh thu các đơn trả bằng tiền mặt là bao nhiêu?",
                                       AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("number", 330000))
        result = solve_payment_revenue("So doanh thu các đơn trả bằng COD với doanh thu các đơn trả bằng tiền mặt "
                                       "tháng 3/2026: mỗi bên bao nhiêu?", AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("list", [70000, 330000]))

    def test_debt_table_leaves_age_buckets_alone(self):
        from demo_lab.p0.table_solver import solve_table
        self.assertIsNone(solve_table("tuổi nợ khách đến hết ngày 31/03/2026: số tiền còn nợ của nhóm 0–7 ngày, "
                                      "8–15 ngày, trên 15 ngày lần lượt là bao nhiêu", AS_OF, self.ws, self.engine))

    def test_purchase_minus_sales_skips_pack_products(self):
        from demo_lab.p0 import stock_change_solver
        purchase = pd.DataFrame({"product": ["Telfast HD 180mg hộp 3 vỉ x 10 viên"], "receipt_date": ["2026-03-01"],
                                 "is_cancelled": [False], "base_qty": [30.0]})
        views = SimpleNamespace(views={"purchase": purchase})
        with mock.patch.object(stock_change_solver, "get_canonical_views", return_value=views):
            self.assertIsNone(stock_change_solver.solve_stock_change(
                "Tháng 3/2026, số nhập trừ số bán của Telfast HD 180mg hộp 3 vỉ x 10 viên là bao nhiêu viên?",
                AS_OF, self.ws, self.engine))

    def test_unanswerable_only_when_the_shop_has_no_such_data(self):
        from demo_lab.p0.unanswerable_solver import solve_unanswerable
        question = "Lô Oresol gần hết hạn nhất có hạn dùng ngày nào?"
        without = _workspace(_sales(), SimpleNamespace(views=SimpleNamespace(views={}),
                                                       lines=pd.DataFrame({"customer_group": [""]})))
        self.assertEqual(solve_unanswerable(question, AS_OF, without, self.engine)[0], "unanswerable")
        lots = pd.DataFrame({"lot": ["L1"], "expiry": ["2027-01-01"]})
        with_lots = _workspace(_sales(), SimpleNamespace(views=SimpleNamespace(views={"lots": lots}),
                                                         lines=pd.DataFrame({"customer_group": [""]})))
        self.assertIsNone(solve_unanswerable(question, AS_OF, with_lots, self.engine))

    def test_unanswerable_finds_customer_groups_joined_from_the_customer_list(self):
        from demo_lab.p0.unanswerable_solver import solve_unanswerable
        sales = _sales().assign(_customer_group="")
        context = SimpleNamespace(views=SimpleNamespace(views={}),
                                  lines=pd.DataFrame({"customer_group": ["Sỉ", "Lẻ", ""]}))
        ws = _workspace(sales, context)
        self.assertIsNone(solve_unanswerable("tháng này doanh thu từ khách nhóm sỉ là bao nhiêu", AS_OF, ws, self.engine))
        self.assertEqual(solve_unanswerable("tháng này doanh thu từ khách nhóm vip là bao nhiêu", AS_OF, ws,
                                            self.engine)[0], "unanswerable")

    def test_customer_details_are_not_glue_or_pipes(self):
        from demo_lab.p0.unanswerable_solver import solve_unanswerable
        context = SimpleNamespace(views=SimpleNamespace(views={}), lines=pd.DataFrame({"customer_group": [""]}))
        ws = _workspace(_sales(), context)
        self.assertEqual(solve_unanswerable("Khách nữ mua bao nhiêu tiền tháng 3/2026?", AS_OF, ws,
                                            self.engine)[0], "unanswerable")
        self.assertIsNone(solve_unanswerable("tháng 5/2025 bán ra bao nhiêu lon keo dán ống pvc bình minh 200g",
                                             AS_OF, ws, self.engine))

    def test_product_link_needs_the_name_written_together(self):
        from demo_lab.p0.product_solvers import solve_specific_product
        sales = _sales().assign(_qty=1.0, _product=["Trà đá"] * 6)
        ws = _workspace(sales)
        self.assertIsNone(solve_specific_product(
            "Tháng 3/2026 khách trả nợ cho các đơn đã mua chịu tổng cộng bao nhiêu tiền?", AS_OF, ws, self.engine))

    def test_top_k_products_with_chay_nhat(self):
        from demo_lab.p0.ranking_solvers import family
        self.assertEqual(family("liet ke 5 mat hang chay nhat thang 10/2025"), "top_products")
        self.assertEqual(family("mặt hàng nào chạy nhất tháng 10/2025"), "best_seller")

    def test_unsold_count_with_words_between(self):
        from demo_lab.p0.ranking_solvers import family
        self.assertEqual(family("Có bao nhiêu mặt hàng vẫn đang bán mà trong giai đoạn từ 12/02/2026 đến hết "
                                "18/02/2026 không bán ra được cái nào?"), "unsold_items_count")
        self.assertNotEqual(family("Có bao nhiêu mặt hàng bán ra được trong tháng 2/2026?"), "unsold_items_count")

    def test_owner_purchase_notebook_keeps_its_lines(self):
        from demo_lab.ingest.canonical_views import FALLBACK_SECTIONS
        notebook = FALLBACK_SECTIONS["sotay_nhaphang"]
        self.assertEqual(notebook["thanh_tien"], "tiền nhập của cả dòng")
        self.assertEqual(notebook["product"], "tên hàng")


if __name__ == "__main__":
    unittest.main()
