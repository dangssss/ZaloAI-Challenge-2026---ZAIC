"""Phone-shop rules read from the question's words."""

import unittest

import pandas as pd

from datamate.engine_core.temporal import TemporalEngine
from datamate.engine.phone_shop import phone_answer
from tests.test_plan_executor import AS_OF, _line, _shop


def _phone(order, day, imei):
    return {**_line(order, day, "iPhone 13 128GB", 10_000_000, category="máy cũ"), "imei": imei}


class WarrantyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def test_a_phone_counts_as_brought_back_only_after_its_sale(self):
        ws, _ = _shop([_phone("O1", "2026-02-05", "350000000000001"),
                       _phone("O2", "2026-02-12", "350000000000002"),
                       _phone("O3", "2026-02-20", "350000000000003")])
        ws.tables["bao_hanh"] = pd.DataFrame({
            "ngay_nhan": ["2026-03-10", "2026-01-20", "2026-04-05"],
            "imei": ["350000000000001", "350000000000002", "350000000000003"]})
        # the second phone's visit was its previous owner's; the third comes after today
        question = "Máy bán trong tháng 2/2026, đến giờ mấy máy được khách mang lại bảo hành?"
        self.assertEqual(phone_answer(question, AS_OF, ws, None, self.engine), ("number", 1))


if __name__ == "__main__":
    unittest.main()
