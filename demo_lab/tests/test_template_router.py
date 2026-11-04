"""Unit tests for TemplateRouter."""

from __future__ import annotations

import unittest
from demo_lab.router.template_router import TemplateRouter, get_template_router, same_slots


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

    def test_empty_query(self):
        router = get_template_router()
        self.assertEqual(router.route(""), [])
        self.assertIsNone(router.canonicalize(""))


class TestSameSlots(unittest.TestCase):
    def test_paraphrase_with_the_same_periods(self):
        self.assertTrue(same_slots("doanh thu tháng 6/26 tăng trưởng bao nhiêu % so tháng 6/25?",
                                   "dthu thang 6 nam 2026 tang truong bnhiu % so vs thang 6 nam 2025"))
        self.assertTrue(same_slots("So với tháng trước đó, 7/2026 doanh thu lên hay xuống mấy %?",
                                   "So với tháng trước đó, dthu tháng 7/2026 tăng hay giảm mấy phần trăm?"))

    def test_year_over_year_is_not_month_over_month(self):
        self.assertFalse(same_slots("tháng 6/26 doanh thu so với tháng 6/25 tăng hay giảm mấy %?",
                                    "so với th trước đó, doanh thu tháng 6/2025 tăng hay giảm mấy %"))

    def test_another_date_or_threshold(self):
        self.assertFalse(same_slots("Tiền khách còn nợ đến hết 06/09/2026, nhiêu vậy?",
                                    "Tính đến hết 28/06/2026, khách còn nợ bao nhiêu tiền"))
        self.assertFalse(same_slots("giá lên 38.000đ", "giá lên 23.000đ"))
        self.assertTrue(same_slots("giá lên 38.000đ", "giá lên 38000đ"))

    def test_a_template_with_another_constraint(self):
        self.assertFalse(same_slots("Tuần trước quán bán được mấy đơn vậy?", "Tuần trước ca chiều bán được mấy đơn?"))
        self.assertFalse(same_slots("Tháng 10/2025 nhóm cà phê chiếm bao nhiêu % doanh thu?",
                                    "dthu nhóm hàng cà phê tháng 10 năm 2025 là nhiêu"))  # a share is not an amount
        self.assertFalse(same_slots("tháng nay NV001 bán được bao nhiêu tiền?",
                                    "Tháng 2/2026 nhân viên mã NV001 bán được bao nhiêu tiền?"))


if __name__ == "__main__":
    unittest.main()
