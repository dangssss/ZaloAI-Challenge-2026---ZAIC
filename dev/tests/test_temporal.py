import unittest
from app.temporal import TemporalEngine

class TestTemporalEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def test_today_and_yesterday(self):
        scope = self.engine.resolve("Doanh thu trong ngày hôm nay là bao nhiêu?", "2026-06-15")
        self.assertEqual(scope.start_date, "2026-06-15")
        self.assertEqual(scope.end_date, "2026-06-15")

        scope_yest = self.engine.resolve("Hôm qua tiệm bán được mấy đơn?", "2026-06-15")
        self.assertEqual(scope_yest.start_date, "2026-06-14")
        self.assertEqual(scope_yest.end_date, "2026-06-14")

    def test_weeks(self):
        # 2026-06-15 is Monday (weekday 0)
        scope_this_week = self.engine.resolve("3 mặt hàng bán chạy nhất tuần này", "2026-06-17") # Wednesday
        self.assertEqual(scope_this_week.start_date, "2026-06-15")
        self.assertEqual(scope_this_week.end_date, "2026-06-17")

        scope_last_week = self.engine.resolve("Tuần rồi bán được bao nhiêu?", "2026-06-17")
        self.assertEqual(scope_last_week.start_date, "2026-06-08")
        self.assertEqual(scope_last_week.end_date, "2026-06-14")

    def test_months(self):
        scope_month = self.engine.resolve("Tháng 5/2025 cửa hàng bán được bao nhiêu tiền?", "2026-06-15")
        self.assertEqual(scope_month.start_date, "2025-05-01")
        self.assertEqual(scope_month.end_date, "2025-05-31")

        # Month without year: if month > as_of.month -> previous year
        scope_m_no_year = self.engine.resolve("Tháng 8 doanh thu bao nhiêu?", "2026-05-15")
        self.assertEqual(scope_m_no_year.start_date, "2025-08-01")
        self.assertEqual(scope_m_no_year.end_date, "2025-08-31")

        # Month without year: if month <= as_of.month -> current year
        scope_m_cur_year = self.engine.resolve("Tháng 4 doanh thu bao nhiêu?", "2026-05-15")
        self.assertEqual(scope_m_cur_year.start_date, "2026-04-01")
        self.assertEqual(scope_m_cur_year.end_date, "2026-04-30")

    def test_quarters(self):
        scope_q = self.engine.resolve("Tổng doanh thu quý 2/2026 là bao nhiêu?", "2026-08-01")
        self.assertEqual(scope_q.start_date, "2026-04-01")
        self.assertEqual(scope_q.end_date, "2026-06-30")

    def test_tet(self):
        scope_tet = self.engine.resolve("Dịp Tết 2025 doanh thu thế nào?", "2026-01-01")
        self.assertEqual(scope_tet.start_date, "2025-01-22")
        self.assertEqual(scope_tet.end_date, "2025-02-07")

    def test_cumulative(self):
        scope_cum = self.engine.resolve("Tính đến hết ngày 19/08/2026, có bao nhiêu khách còn nợ?", "2026-08-20")
        self.assertTrue(scope_cum.is_cumulative)
        self.assertEqual(scope_cum.end_date, "2026-08-19")

    def test_shifts(self):
        scope_shift = self.engine.resolve("8/26 tiền bán ca chiều là bnhiu?", "2026-08-27")
        self.assertEqual(scope_shift.shift, "afternoon")
        self.assertEqual(scope_shift.start_hour, 14)
        self.assertEqual(scope_shift.end_hour, 22)

if __name__ == '__main__':
    unittest.main()
