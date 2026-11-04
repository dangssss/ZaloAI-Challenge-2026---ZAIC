"""Unit tests for Rulebook §4 debt solver."""

import unittest
from demo_lab.p0.debt_solver import _extract_age_condition, _q
import operator


class TestDebtSolver(unittest.TestCase):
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
