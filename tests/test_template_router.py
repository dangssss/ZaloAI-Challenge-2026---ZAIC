"""Unit tests for TemplateRouter."""

from __future__ import annotations

import unittest
from datamate.router.template_router import TemplateRouter, get_template_router, same_slots


class TestTemplateRouter(unittest.TestCase):
    def test_singleton(self):
        r1 = get_template_router()
        r2 = get_template_router()
        self.assertIs(r1, r2)

    def test_route_known_query(self):
        router = get_template_router()
        matches = router.route("Doanh thu tháng 5/2026 của mặt hàng Trà vải (M)", top_k=1)
        self.assertTrue(len(matches) > 0)
        score, cand = matches[0]
        self.assertGreater(score, 0.2)
        self.assertIn("Trà vải (M)", cand["raw"])

    def test_packaged_templates_load_from_any_working_folder(self):
        import os
        import tempfile
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)  # the image runs from /code, which has no train/ folder
            try:
                router = TemplateRouter()
                self.assertTrue(router.load())
                self.assertGreater(len(router._templates), 1000)
            finally:
                os.chdir(here)

    def test_empty_query(self):
        router = get_template_router()
        self.assertEqual(router.route(""), [])
        self.assertIsNone(router.canonicalize(""))


class TestSameSlots(unittest.TestCase):
    def test_paraphrase_with_the_same_periods(self):
        self.assertTrue(same_slots("doanh thu tháng 6/26 tăng trưởng bao nhiêu % so tháng 6/25?",
                                   "dthu thang 6 nam 2026 tang truong bnhiu % so vs thang 6 nam 2025"))
        self.assertTrue(same_slots("Doanh thu 7/2026 lên hay xuống mấy % so với tháng liền trước?",
                                   "dthu tháng 7/2026 so với tháng trước tăng giảm mấy phần trăm?"))

    def test_year_over_year_is_not_month_over_month(self):
        self.assertFalse(same_slots("doanh thu tháng 6/26 so với cùng kỳ 6/25 lên mấy %?",
                                    "doanh thu tháng 6/2025 so với tháng liền trước lên mấy %"))

    def test_another_date_or_threshold(self):
        self.assertFalse(same_slots("Đến hết 06/09/2026 tổng nợ của khách là bao nhiêu?",
                                    "Tổng nợ của khách tính tới hết 28/06/2026"))
        self.assertFalse(same_slots("giá lên 38.000đ", "giá lên 23.000đ"))
        self.assertTrue(same_slots("giá lên 38.000đ", "giá lên 38000đ"))

    def test_a_template_with_another_constraint(self):
        self.assertFalse(same_slots("Tuần rồi tiệm có mấy đơn?", "Tuần rồi ca chiều tiệm có mấy đơn?"))
        self.assertFalse(same_slots("Nhóm cà phê được mấy % doanh thu tháng 10/2025?",
                                    "dthu nhóm hàng cà phê tháng 10 năm 2025 là nhiêu"))  # a share is not an amount
        self.assertFalse(same_slots("tháng nay NV001 bán được bao nhiêu tiền?",
                                    "Tháng 2/2026 nhân viên mã NV001 bán được bao nhiêu tiền?"))


if __name__ == "__main__":
    unittest.main()
