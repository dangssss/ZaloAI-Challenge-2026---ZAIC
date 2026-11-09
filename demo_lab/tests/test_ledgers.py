"""ingest/ledgers.py and engine/instalments.py: debt from instalment books, debt books and notes."""

import unittest
from types import SimpleNamespace

import pandas as pd

from demo_lab.engine.instalments import _due_dates, instalment_answer
from demo_lab.ingest.ledgers import _day_of_month, ledgers, note_debt


def _sales() -> pd.DataFrame:
    return pd.DataFrame({"_order_id": ["1.0", "2.0", "3.0"], "_order_date": ["2026-01-10", "2026-01-15", "2026-02-01"],
                         "_amount": [1000.0, 500.0, 300.0], "_order_total": [1000.0, 500.0, 300.0]})


class NoteTests(unittest.TestCase):
    def test_what_a_note_says_is_owed(self):
        cases = [("khách đưa trước 87k, còn thiếu 73 nghìn", 160000, 73000), ("nợ, đã trả đủ", 566000, 0),
                 ("trả 259k, nợ 449.500đ", 708500, 449500), ("đưa trước 236k, còn lại ghi sổ", 286000, 50000),
                 ("nợ cả đơn", 337500, 337500), ("chưa trả, ghi nợ 416 nghìn", 416000, 416000),
                 ("nợ 1tr645, khách ck đủ rồi", 1645000, 0)]
        for text, due, owed in cases:
            with self.subTest(text=text):
                self.assertEqual(note_debt(text, due), owed)

    def test_due_day_read_back_from_a_misread_date(self):
        self.assertEqual(_day_of_month("2025-00-03"), 3)
        self.assertEqual(_day_of_month(28), 28)


class BookTests(unittest.TestCase):
    def test_instalment_and_debt_books_give_payments(self):
        instalments = pd.DataFrame({"ngay": ["2026-01-10", None], "stt": [1, 1], "khach": ["An", None],
                                    "gia": [1000, None], "tra_truoc": [400, None], "so_ky": [3, None],
                                    "gopthang": [200, None], "han_gop_ngay": [5, None],
                                    "ngay_gop": ["2026-02-05", "2026-03-20"], "da_gop": [200, 200]})
        debt = pd.DataFrame({"ngay": ["2026-01-15", None], "no": [300, None], "da_tra": [100, 100],
                             "ngay_tra": ["2026-01-20", "2026-02-10"], "ghi_chu": ["STT 2", "STT 2"]})
        ws = SimpleNamespace(tables={"sales": _sales(), "tra_gop": instalments, "so_no": debt})
        payments, due, plans, known_from = ledgers(ws, _sales(), None)
        self.assertIsNone(known_from)
        by_order = payments.groupby("order_id")["amount"].sum().to_dict()
        self.assertEqual(by_order, {"1.0": 800.0, "2.0": 400.0, "3.0": 300.0})  # 3.0 paid in full at purchase
        self.assertEqual(plans["order_id"].tolist(), ["1.0"])

    def test_overdue_periods(self):
        self.assertEqual(_due_dates("2026-01-31", 31, 3), ["2026-02-28", "2026-03-31", "2026-04-30"])
        plans = pd.DataFrame({"order_id": ["1"], "day": ["2026-01-10"], "total": [1000.0], "down": [400.0],
                              "periods": [3], "per_period": [200.0], "due_day": [5], "customer": ["Lê An"]})
        payments = pd.DataFrame({"order_id": ["1", "1"], "amount": [400.0, 200.0], "paid_date": ["2026-01-10", "2026-02-05"]})
        views = SimpleNamespace(views={"instalments": plans, "payments": payments})
        self.assertEqual(instalment_answer("tiền góp quá hạn chưa trả bao nhiêu", "2026-03-06", views), ("number", 200))
        self.assertEqual(instalment_answer("tiền góp quá hạn chưa trả bao nhiêu", "2026-03-05", views), ("number", 0))
        self.assertEqual(instalment_answer("mấy khách quá hạn góp", "2026-03-06", views), ("number", 1))
        self.assertEqual(instalment_answer("khách Lê An tới hạn mấy kỳ góp, tính cả kỳ hôm nay", "2026-03-05", views),
                         ("number", 2))
        self.assertEqual(instalment_answer("tiền góp chưa trả là bao nhiêu, tính luôn các kỳ chưa tới hạn", "2026-03-06", views),
                         ("number", 400))
        self.assertIsNone(instalment_answer("nhóm máy mới đóng góp bao nhiêu % doanh thu", "2026-03-06", views))


if __name__ == "__main__":
    unittest.main()
