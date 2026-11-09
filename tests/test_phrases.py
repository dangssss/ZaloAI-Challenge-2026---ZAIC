"""Question phrases read the same however a shop or a customer writes them."""

import unittest

import pandas as pd

from datamate.engine_core.temporal import TemporalEngine
from datamate.engine.plan_context import CHANNEL_WORDS, _match_codes, resolve_period
from datamate.engine.plan_executor import execute_plan
from datamate.guard.answer_guard import asks_each_amount, asks_one_amount
from datamate.ingest.workspace import _known_key_names, _text_under_money_name
from datamate.solvers.intent import contradiction
from tests.test_plan_executor import AS_OF, _line, _shop


class PhraseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine()

    def test_month_to_date_spellings(self):
        for text in ("từ mùng 1 tới nay", "tu mung 1 den nay", "từ đầu tháng tới nay",
                     "từ ngày 1 tháng ni đến nay"):
            period = resolve_period(self.engine, text, "2026-03-15")
            self.assertEqual((period.start, period.end, period.prev_start, period.prev_end),
                             ("2026-03-01", "2026-03-15", "2026-02-01", "2026-02-15"), text)

    def test_written_out_channel_label_takes_its_code_words(self):
        labels = pd.Series(["Tại tiệm", "Zalo", "Sàn TMĐT"])
        self.assertEqual(_match_codes("tại quầy", labels, CHANNEL_WORDS), {"Tại tiệm"})
        self.assertEqual(_match_codes("qua điện thoại", labels, CHANNEL_WORDS), set())
        self.assertEqual(_match_codes("sàn thương mại điện tử", labels, CHANNEL_WORDS), {"Sàn TMĐT"})

    def test_each_entity_amount_is_a_table(self):
        self.assertTrue(asks_each_amount("liệt kê 3 khách đang nợ nhìu, mỗi ngừi kòn nợ bnhiu"))
        self.assertFalse(asks_each_amount("Top 4 món bán chạy tháng 5?"))

    def test_one_amount_over_several_items_is_a_number(self):
        self.assertTrue(asks_one_amount("Tháng 4/2026 cả nhóm nước ép cộng lại bán được bao nhiêu ly?"))
        self.assertFalse(asks_one_amount("dthu 3 tháng liền nhau kết thúc ở tháng 6/2025 là bao nhiêu mỗi tháng"))
        self.assertFalse(asks_one_amount("doanh thu tại quầy bao nhiêu, qua điện thoại bao nhiêu?"))

    def test_short_labels_under_a_money_like_name_are_text(self):
        # "Tiến độ" folds to tien_do, which loading would read as money ("tiền")
        self.assertTrue(_text_under_money_name("Tiến độ", pd.Series(["ok", "ok", "khách hủy", "trả hàng"])))
        self.assertFalse(_text_under_money_name("Tiền hàng", pd.Series(["25k", "1tr250", "30.000đ", "5"])))
        self.assertFalse(_text_under_money_name("Số lượng", pd.Series(["1 kg", "2 kg", "3", "1 kg"])))

    def test_readme_named_order_key_gets_the_name_loading_joins_on(self):
        described = {"order_id": {"bill"}, "status": {"tien_do"}}
        lines = pd.DataFrame({"Bill": ["O1"], "Tên hàng": ["A"], "Tiến độ": ["ok"]})
        self.assertEqual(list(_known_key_names(lines, described).columns), ["Mã hóa đơn", "Tên hàng", "Trạng thái"])
        kept = pd.DataFrame({"Bill": ["O1"], "Mã đơn": ["O1"]})  # loading already takes "Mã đơn"
        self.assertEqual(list(_known_key_names(kept, described).columns), ["Bill", "Mã đơn"])

    def test_two_amounts_without_punctuation(self):
        self.assertEqual(contradiction("7/2025 doanh thu ban tai cho bao nhieu, ban online bao nhieu?", "number",
                                       "planner E0.1c Order / Bill Count"), "two_values")

    def test_phones_of_a_model_line(self):
        rows = [_line("O1", "2026-03-02", "iPhone 13 128GB Đen", 9000000, category="máy mới"),
                _line("O2", "2026-03-03", "iPhone 13 256GB Trắng cũ", 8000000, category="máy cũ"),
                _line("O3", "2026-03-04", "iPhone 13 Pro Max 256GB", 15000000, category="máy mới"),
                _line("O4", "2026-03-05", "Ốp lưng iPhone 13", 100000, category="phụ kiện")]
        ws, _ = _shop(rows)
        ask = lambda text: execute_plan({"id": "q", "as_of_date": AS_OF, "question": text}, None, ws, self.engine)[0]
        self.assertEqual(ask("Tháng 3/2026 iPhone 13 bán được mấy chiếc?")["answer"], 2)
        self.assertEqual(ask("Tháng 3/2026 iPhone 13 Pro Max bán được mấy chiếc?")["answer"], 1)


if __name__ == "__main__":
    unittest.main()
