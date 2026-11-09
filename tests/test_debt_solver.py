"""Unit tests for Rulebook §4 debt solver."""

import unittest
from datamate.solvers.debt_solver import _asked_month, _extract_age_condition, _q
import operator


class TestDebtSolver(unittest.TestCase):
    def test_asked_month_reads_its_year(self):
        def span(q, as_of="2026-03-10"):
            period = _asked_month(q, as_of)
            return (period.start, period.end) if period else None
        self.assertEqual(span("trong thang 1 nam 2025, tien khach tra bot no"), ("2025-01-01", "2025-01-31"))
        self.assertEqual(span("trong thang 1/2025, tien khach tra bot no"), ("2025-01-01", "2025-01-31"))
        self.assertEqual(span("thang 2 tien khach tra bot no"), ("2026-02-01", "2026-02-28"))  # the question's year
        self.assertEqual(span("thang 3/2026 tra bot no"), ("2026-03-01", "2026-03-10"))  # up to the question's day
        self.assertEqual(span("thang nay tra bot no"), ("2026-03-01", "2026-03-10"))
        self.assertIsNone(span("thang 13/2025 tra bot no"))

    def test_query_folding(self):
        self.assertEqual(_q("Đến hết ngày 25/04/2026, các khoản nợ"), "den het ngay 25/04/2026, cac khoan no")

    def test_extract_age_condition(self):
        op, val = _extract_age_condition("cac khoan no co tuoi qua 15 ngay con bao nhieu")
        self.assertEqual(op, operator.gt)
        self.assertEqual(val, 15.0)

        op, val = _extract_age_condition("cac khoan no hon 7 ngay")
        self.assertEqual(op, operator.gt)
        self.assertEqual(val, 7.0)

        op, val = _extract_age_condition("cac don dat tu 30 ngay tro len")
        self.assertEqual(op, operator.ge)
        self.assertEqual(val, 30.0)

        op, val = _extract_age_condition("no duoi 10 ngay")
        self.assertEqual(op, operator.lt)
        self.assertEqual(val, 10.0)


if __name__ == "__main__":
    unittest.main()
