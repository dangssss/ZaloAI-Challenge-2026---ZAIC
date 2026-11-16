"""P0 solvers merged from hieple241: what each answers and what it leaves to the others."""

import unittest
from types import SimpleNamespace
from unittest import mock

import duckdb
import pandas as pd

from datamate.engine_core.temporal import TemporalEngine
from datamate.paths import TRAIN_DIR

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
        from datamate.solvers.order_solvers import solve_order_count
        result = solve_order_count("Tháng 3/2026 có bao nhiêu đơn hàng?", AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("number", 5))
        result = solve_order_count("Số đơn hủy trong tháng 3/2026 là mấy?", AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("number", 1))

    def test_order_count_leaves_other_counts_alone(self):
        from datamate.solvers.order_solvers import solve_order_count
        for question in ["Tháng 3/2026 ca sáng có bao nhiêu đơn hàng?",
                         "Tháng 3/2026 số đơn ca chiều hơn hay kém ca sáng bao nhiêu %?",
                         "Tháng 3/2026 có bao nhiêu đơn từ 100.000 đồng trở lên?",
                         "Ai là khách có số đơn nhiều nhất tháng 3/2026?",
                         "Tháng 3/2026 có bao nhiêu đơn bị hủy vì giao trễ?"]:
            with self.subTest(question=question):
                self.assertIsNone(solve_order_count(question, AS_OF, self.ws, self.engine))

    def test_specific_product_sums_sales_and_leaves_stock_alone(self):
        from datamate.solvers.product_solvers import solve_specific_product
        ws = _workspace(_sales().assign(_qty=1.0))
        result = solve_specific_product("Tháng 3/2026 bánh mì bán ra bao nhiêu?", AS_OF, ws, self.engine)
        self.assertEqual(result[:2], ("number", 5))
        for question in ["Tồn kho bánh mì cuối ngày hôm nay là bao nhiêu cái?",
                         "Cuối ngày hôm nay bánh mì còn bao nhiêu cái?",
                         "bánh mì trong kho còn mấy hộp chẵn, lẻ bao nhiêu cái"]:
            with self.subTest(question=question):
                self.assertIsNone(solve_specific_product(question, AS_OF, ws, self.engine))

    def test_customer_threshold_skips_walk_ins_and_shares(self):
        from datamate.solvers.customer_solvers import solve_customer_threshold
        # KH1 is written "Khách A" and "Khách A 0912345678": one customer (§9); the walk-in has no key
        lines = pd.DataFrame({"order_id": ["O1", "O2", "O3", "O4", "O5", "O6"],
                              "day": ["2026-03-02", "2026-03-05", "2026-03-09", "2026-03-12", "2026-03-15", "2026-03-20"],
                              "order_valid": [True, True, True, True, True, False],
                              "customer_key": ["KH1", "KH1", "KH2", "KH3", None, "KH1"],
                              "customer_name": ["Khách A", "Khách A 0912345678", "Khách B", "Khách C", "Khách lẻ", "Khách A"]})
        ws = _workspace(_sales(), SimpleNamespace(lines=lines, data_start="2026-01-01", data_end="2026-03-31"))
        result = solve_customer_threshold("Tháng 3/2026 có bao nhiêu khách mua ít nhất 2 đơn?", AS_OF, ws, self.engine)
        self.assertEqual(result[:2], ("number", 1))  # Khách A; the cancelled order does not count
        result = solve_customer_threshold("Mấy khách tháng 3/2026 mua từ 2 đơn trở lên?", AS_OF, ws, self.engine)
        self.assertEqual(result[:2], ("number", 1))  # "mua từ 2 đơn" with the space before the number
        self.assertIsNone(solve_customer_threshold(
            "Khách tháng 3/2026 mua từ 2 đơn trở lên là bao nhiêu % tổng số khách?", AS_OF, ws, self.engine))

    def test_payment_revenue_one_or_two_methods(self):
        from datamate.solvers.payment_solver import solve_payment_revenue
        result = solve_payment_revenue("Tháng 3/2026 doanh thu các đơn trả bằng tiền mặt là bao nhiêu?",
                                       AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("number", 330000))
        result = solve_payment_revenue("So doanh thu các đơn trả bằng COD với doanh thu các đơn trả bằng tiền mặt "
                                       "tháng 3/2026: mỗi bên bao nhiêu?", AS_OF, self.ws, self.engine)
        self.assertEqual(result[:2], ("list", [70000, 330000]))

    def test_debt_table_leaves_age_buckets_alone(self):
        from datamate.solvers.table_solver import solve_table
        self.assertIsNone(solve_table("tuổi nợ khách đến hết ngày 31/03/2026: số tiền còn nợ của nhóm 0–7 ngày, "
                                      "8–15 ngày, trên 15 ngày lần lượt là bao nhiêu", AS_OF, self.ws, self.engine))

    def test_purchase_minus_sales_skips_pack_products(self):
        from datamate.solvers import stock_change_solver
        purchase = pd.DataFrame({"product": ["Telfast HD 180mg hộp 3 vỉ x 10 viên"], "receipt_date": ["2026-03-01"],
                                 "is_cancelled": [False], "base_qty": [30.0]})
        views = SimpleNamespace(views={"purchase": purchase})
        with mock.patch.object(stock_change_solver, "get_canonical_views", return_value=views):
            self.assertIsNone(stock_change_solver.solve_stock_change(
                "Tháng 3/2026, số nhập trừ số bán của Telfast HD 180mg hộp 3 vỉ x 10 viên là bao nhiêu viên?",
                AS_OF, self.ws, self.engine))

    def test_unanswerable_only_when_the_shop_has_no_such_data(self):
        from datamate.solvers.unanswerable_solver import solve_unanswerable
        question = "Lô Oresol gần hết hạn nhất có hạn dùng ngày nào?"
        without = _workspace(_sales(), SimpleNamespace(views=SimpleNamespace(views={}),
                                                       lines=pd.DataFrame({"customer_group": [""]})))
        self.assertEqual(solve_unanswerable(question, AS_OF, without, self.engine)[0], "unanswerable")
        lots = pd.DataFrame({"lot": ["L1"], "expiry": ["2027-01-01"]})
        with_lots = _workspace(_sales(), SimpleNamespace(views=SimpleNamespace(views={"lots": lots}),
                                                         lines=pd.DataFrame({"customer_group": [""]})))
        self.assertIsNone(solve_unanswerable(question, AS_OF, with_lots, self.engine))

    def test_unanswerable_finds_customer_groups_joined_from_the_customer_list(self):
        from datamate.solvers.unanswerable_solver import solve_unanswerable
        sales = _sales().assign(_customer_group="")
        context = SimpleNamespace(views=SimpleNamespace(views={}),
                                  lines=pd.DataFrame({"customer_group": ["Sỉ", "Lẻ", ""]}))
        ws = _workspace(sales, context)
        self.assertIsNone(solve_unanswerable("tháng này doanh thu từ khách nhóm sỉ là bao nhiêu", AS_OF, ws, self.engine))
        self.assertEqual(solve_unanswerable("tháng này doanh thu từ khách nhóm vip là bao nhiêu", AS_OF, ws,
                                            self.engine)[0], "unanswerable")

    def test_customer_details_are_not_glue_or_pipes(self):
        from datamate.solvers.unanswerable_solver import solve_unanswerable
        context = SimpleNamespace(views=SimpleNamespace(views={}), lines=pd.DataFrame({"customer_group": [""]}))
        ws = _workspace(_sales(), context)
        self.assertEqual(solve_unanswerable("Khách nữ mua bao nhiêu tiền tháng 3/2026?", AS_OF, ws,
                                            self.engine)[0], "unanswerable")
        self.assertIsNone(solve_unanswerable("tháng 5/2025 bán ra bao nhiêu lon keo dán ống pvc bình minh 200g",
                                             AS_OF, ws, self.engine))

    def test_product_link_needs_the_name_written_together(self):
        from datamate.solvers.product_solvers import solve_specific_product
        sales = _sales().assign(_qty=1.0, _product=["Trà đá"] * 6)
        ws = _workspace(sales)
        self.assertIsNone(solve_specific_product(
            "Tháng 3/2026 khách trả nợ cho các đơn đã mua chịu tổng cộng bao nhiêu tiền?", AS_OF, ws, self.engine))

    def test_top_k_products_with_chay_nhat(self):
        from datamate.solvers.ranking_solvers import family
        self.assertEqual(family("liet ke 5 mat hang chay nhat thang 10/2025"), "top_products")
        self.assertEqual(family("mặt hàng nào chạy nhất tháng 10/2025"), "best_seller")

    def test_unsold_count_with_words_between(self):
        from datamate.solvers.ranking_solvers import family
        self.assertEqual(family("Có bao nhiêu mặt hàng vẫn đang bán mà trong giai đoạn từ 12/02/2026 đến hết "
                                "18/02/2026 không bán ra được cái nào?"), "unsold_items_count")
        self.assertNotEqual(family("Có bao nhiêu mặt hàng bán ra được trong tháng 2/2026?"), "unsold_items_count")

    def test_top_revenue_item_of_a_named_group(self):
        from datamate.solvers.ranking_solvers import solve_group_top_revenue
        lines = pd.DataFrame({
            "day": ["2026-03-02", "2026-03-05", "2026-03-09", "2026-03-12"],
            "order_valid": [True, True, True, False],
            "is_service_fee": [False] * 4,
            "product": ["Muối", "Dầu ăn", "Bia", "Muối"],
            "product_key": ["muoi", "dau an", "bia", "muoi"],
            "category": ["Gia vị", "Gia vị", "Đồ uống", "Gia vị"],
            "amount": [10000.0, 30000.0, 90000.0, 50000.0],  # the cancelled order does not count
        })
        context = SimpleNamespace(lines=lines, data_start="2026-01-01", data_end="2026-03-31",
                                  product_codes={}, product_names={"muoi": "Muối", "dau an": "Dầu ăn", "bia": "Bia"})
        ws = _workspace(_sales(), context)
        result = solve_group_top_revenue("Tháng 3/2026 trong nhóm gia vị thì món nào doanh thu cao nhất?",
                                         AS_OF, ws, self.engine)
        self.assertEqual(result[:2], ("string", "Dầu ăn"))
        for question in ["Món nào tháng 3/2026 doanh thu cao nhất?",               # no group: other paths
                         "Nhóm gia vị tháng 3/2026 doanh thu bao nhiêu?",          # an amount
                         "Top 3 mặt hàng nhóm gia vị doanh thu cao nhất tháng 3/2026"]:
            with self.subTest(question=question):
                self.assertIsNone(solve_group_top_revenue(question, AS_OF, ws, self.engine))

    def test_whole_shop_unit_count_with_words_between(self):
        from datamate.solvers.unit_solvers import _whole_shop_unit
        self.assertTrue(_whole_shop_unit("2 tuan qua tiem ban duoc tong cong may ly"))
        self.assertTrue(_whole_shop_unit("tuan nay quan ban duoc bao nhieu dia?"))
        self.assertFalse(_whole_shop_unit("thang 5/2025 mat hang ma heo nuong ban duoc bao nhieu dia"))
        self.assertFalse(_whole_shop_unit("thang nay otrivin xit mui ban duoc bao nhieu chai"))  # names an item

    def test_ranking_families_in_other_words(self):
        from datamate.solvers.ranking_solvers import family
        cases = {"11/2025 khách đông nhất vào mấy giờ?": "peak_hour", "Trong th11/2025, khung giờ nào đông đơn nhất?": "peak_hour",
                 "Ngay nao trong 4/2025 co nhieu don nhat rua?": "busiest_day",
                 "tháng 5 năm 2025 khách nào ghé mua nhiều ngày nhất?": "loyal_customer",
                 "Món nào có mặt trong nhiều đơn nhất tháng 10 năm 2025?": "favourite_product",
                 "Món nào có doanh thu cao nhất tháng 7/2025?": "top_revenue_product",
                 "khách nào mua nhiều tiền nhất tháng 7": "top_spender"}
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(family(question), expected)
        self.assertIsNone(family("trong nhóm gia vị món nào doanh thu cao nhất"))  # a group: its own solver
        # "ai" asks the customer too, and "nhiềuđơn" may be typed glued
        self.assertEqual(family("09/2025 ai dat nhieu don nhat?"), "most_orders_customer")
        self.assertEqual(family("Th1/2026 khách nào mua nhiềuđơn nhất tiệm vậy?"), "most_orders_customer")
        self.assertNotEqual(family("mai mua nhieu don nhat"), "most_orders_customer")
        # buying "the most" with no money word is buying most often; money says so
        self.assertEqual(family("cho hỏi khách nào mua nhiều nhất tháng 1/2026 nhỉ?"), "most_orders_customer")
        self.assertEqual(family("tuần này ai mua hàng nhiều nhất vậy anh?"), "most_orders_customer")
        for money in ("Tuần rồi ai mua hàng nhiều tiền nhất?", "khách nào chi tiêu nhiều nhất tháng 8",
                      "khách nào mua nhiều tiền nhất tháng 7"):
            self.assertNotEqual(family(money), "most_orders_customer")

    def test_months_written_any_way_and_spans(self):
        from datamate.solvers.sequence_solvers import asked_months
        keys = lambda q: [m for m, _, _ in asked_months(q, "2026-08-01")]
        self.assertEqual(keys("Doanh thu tháng 4/2026, thang 5/2026, thang 6 nam 2026 lan luot"), ["2026-04", "2026-05", "2026-06"])
        self.assertEqual(keys("Từ tháng 7/2025 đến tháng 9/25, tháng nào ít tiền nhất"), ["2025-07", "2025-08", "2025-09"])
        self.assertEqual(keys("So sánh tháng 11/2025, 12/2025 và 1/2026"), ["2025-11", "2025-12", "2026-01"])
        self.assertEqual(keys("từ 15/05/2026 đến 20/05/2026"), [])  # days, not months
        self.assertEqual(keys("tháng 2, tháng 3, tháng 4/2026 tháng nào bán nhiều tiền nhất"), ["2026-02", "2026-03", "2026-04"])
        self.assertEqual(keys("doanh thu tháng 2, 3 và 4/2026"), ["2026-02", "2026-03", "2026-04"])
        # "tháng rồi / tháng trước" in the list is the month before the question's day, in place
        self.assertEqual(keys("Trong 3 tháng th 5/26, th6/2026, tháng rồi, tháng nào nhiều tiền nhất"),
                         ["2026-05", "2026-06", "2026-07"])
        self.assertEqual(keys("doanh thu tháng 5/2026 so với tháng trước"), [])  # a comparison, not a list of months
        # "tháng sau cao hơn tháng trước" compares the listed months: no month is added
        self.assertEqual(keys("Tu 12/25 den 2/26, thang nao cung ban cao hon thang truoc a?"),
                         ["2025-12", "2026-01", "2026-02"])

    def test_a_price_branch_needs_a_price_word(self):
        from datamate.solvers.intent import contradiction
        self.assertEqual(contradiction("Nước giặt xả tháng 9/2025 tiền bán bao nhiêu vậy?", "number",
                                       "planner E2. Product unit price"), "price_unasked")  # "giặt" is not "giá"
        self.assertIsNone(contradiction("Giá bán Bia Tiger lon tháng 5 là bao nhiêu?", "number",
                                        "planner E2. Product unit price"))

    def test_change_reads_months_written_bare(self):
        from datamate.solvers.percent_solvers import _explicit_months, _q
        self.assertEqual(_explicit_months(_q("So voi 2/2025, doanh thu thang 2/2026 tang may %")), [(2, 2025), (2, 2026)])
        self.assertEqual(_explicit_months(_q("So với tháng 5/2025, doanh thu 05/2026 tăng mấy %")), [(5, 2025), (5, 2026)])
        self.assertEqual(_explicit_months(_q("ngày 16/03/2025 so với tháng 2/2025")), [(2, 2025)])  # a day, not March

    def test_change_against_a_month_after_bare_so(self):
        # "so tháng 4/2025" (no "với") still names the base month, not the month before
        from datamate.engine.plan_context import Period
        from datamate.solvers.percent_solvers import _comparison_pair
        shown, base = _comparison_pair("Doanh thu tháng 4/2026 tăng bao nhiêu % so tháng 4/2025?",
                                       Period("2026-04-01", "2026-04-30"))
        self.assertEqual((shown.start, base.start), ("2026-04-01", "2025-04-01"))
        shown, base = _comparison_pair("Doanh thu tháng 4/2026 tăng bao nhiêu %?", Period("2026-04-01", "2026-04-30"))
        self.assertEqual(base.start, "2026-03-01")  # one month only: the month before

    def test_same_days_of_last_month(self):
        from datamate.engine.plan_context import Period, compare_period
        base = compare_period(Period("2026-08-01", "2026-08-17", "2025-08-01", "2025-08-17"), "same_days_previous_month")
        self.assertEqual((base.start, base.end), ("2026-07-01", "2026-07-17"))
        base = compare_period(Period("2026-03-01", "2026-03-31"), "same_days_previous_month")
        self.assertEqual((base.start, base.end), ("2026-02-01", "2026-02-28"))

    def test_whole_shop_unit_with_a_trailing_clause(self):
        from datamate.solvers.unit_solvers import _whole_shop_unit
        self.assertTrue(_whole_shop_unit("14 ngay gan nhat tiem ban ra tong cong may loc, tinh moi mat hang?"))
        self.assertFalse(_whole_shop_unit("thang nay mat hang sua ban ra tong cong may hop"))

    def test_repair_models_written_short_are_one_model(self):
        from datamate.engine.repair_shop import _model_of
        self.assertEqual(_model_of("wave alpha 50K2-994.07"), "wave alpha")
        self.assertEqual(_model_of("Wave α 59F3-176.76"), "wave alpha")
        self.assertEqual(_model_of("AB 72B2-643.38"), "air blade")
        self.assertEqual(_model_of("Vision 110 59B6-219.16"), "vision")
        self.assertEqual(_model_of("SHmode 59E1-603.87"), "sh mode")

    def test_a_topping_in_the_drink_cell_is_its_own_item(self):
        from datamate.engine.plan_context import split_toppings
        lines = pd.DataFrame({"product": ["Cà phê sữa (M) + Trân châu đen (7.000đ)", "Topping Trân châu đen", "Trà sữa (M) + 2 Pudding (20.000đ)"],
                              "qty": [2.0, 1.0, 1.0], "base_qty": [2.0, 1.0, 1.0], "amount": [72000.0, 7000.0, 55000.0],
                              "cost": [None, None, None], "price": [None, None, None]})
        out = split_toppings(lines)
        got = sorted(zip(out["product"], out["qty"], out["amount"]))
        self.assertEqual(got, [("Cà phê sữa (M)", 2.0, 58000.0), ("Topping Pudding", 2.0, 20000.0), ("Topping Trân châu đen", 1.0, 7000.0),
                               ("Topping Trân châu đen", 2.0, 14000.0), ("Trà sữa (M)", 1.0, 35000.0)])

    def test_owner_purchase_notebook_keeps_its_lines(self):
        from datamate.ingest.canonical_views import FALLBACK_SECTIONS
        notebook = FALLBACK_SECTIONS["sotay_nhaphang"]
        self.assertEqual(notebook["thanh_tien"], "tiền nhập của cả dòng")
        self.assertEqual(notebook["product"], "tên hàng")


class GrossProfitTests(unittest.TestCase):
    def test_only_the_shops_total_is_answered(self):
        from datamate.solvers.profit_solver import solve_gross_profit
        # an item, a ranking or a breakdown is another solver's question; ws is never read
        for question in ("Hàng nào có lãi gộp cao nhất tháng 5/2025?",
                         "top 3 sản phẩm lời gộp nhiều nhất tháng này",
                         "lãi gộp từng nhóm hàng tháng 6/2025"):
            self.assertIsNone(solve_gross_profit(question, "2025-07-01", None, None), question)


if __name__ == "__main__":
    unittest.main()
