"""guard/spec_check.py: a spec that contradicts the question's words; arbiter: names differing by a phone."""

import unittest

from datamate.guard.arbiter import disagree
from datamate.guard.spec_check import hint, misread


def spec(metric, operation="value", **rest):
    return {"answer_type": "number", "operation": operation, "source": "order_lines", "measure": {"metric": metric},
            "periods": [{"text": "tháng 1/2026"}], **rest}


class MisreadTests(unittest.TestCase):
    def test_a_count_answered_with_money(self):
        self.assertEqual(misread("Nhóm cà phê tháng 1/2026 bán ra mấy ly?",
                                 spec("revenue", filters=[{"column": "category", "value": "cà phê"}]))[0],
                         "money_for_count")
        self.assertEqual(misread("Tính tới 15/05/2026 có mấy khách còn đang nợ?",
                                 spec("debt_outstanding"))[0], "money_for_count")

    def test_a_count_of_groups_or_money_asked_is_not_one(self):
        self.assertIsNone(misread("còn bao nhiêu lô hạn dùng trong 120 ngày tới", spec("expiring_stock_value", "count_groups",
                                                                                     group_by="lot")))
        self.assertIsNone(misread("Tháng 1/2026 bán bao nhiêu ly, thu bao nhiêu tiền?", spec("revenue")))
        self.assertIsNone(misread("Tháng 1/2026 tiệm bán mấy ly?", spec("quantity")))

    def test_a_named_group_without_its_filter(self):
        raw = spec("quantity", "argmax", group_by="product", params={"base_unit": "kg", "category": "gạo"})
        self.assertEqual(misread("Trong nhóm gạo, tháng 11 năm 2025 loại nào bán nhiều kg nhất?", raw),
                         ("group_unfiltered", "nhom gao"))
        filtered = {**raw, "filters": [{"column": "category", "value": "gạo"}]}
        self.assertIsNone(misread("Trong nhóm gạo, tháng 11 năm 2025 loại nào bán nhiều kg nhất?", filtered))

    def test_group_words_that_name_no_group(self):
        self.assertIsNone(misread("Nhóm nào bán chạy nhất tháng 1/2026?", spec("quantity", "argmax", group_by="category")))
        self.assertIsNone(misread("Nợ chưa trả xếp theo tuổi nợ (0–10 ngày, 11–20 ngày), mỗi nhóm bao nhiêu?",
                                  spec("debt_outstanding", "table", group_by="customer_key")))

    def test_a_filter_value_the_question_never_says(self):
        raw = spec("quantity", filters=[{"column": "size", "value": "M"}])
        self.assertEqual(misread("Trong 2 tuần qua tiệm bán được mấy ly?", raw), ("value_not_asked", "M"))
        self.assertIsNone(misread("tháng 8/2025 quán bán đc bn ly size m", raw))
        flag = spec("revenue", filters=[{"column": "prescription", "value": "true"}])
        self.assertIsNone(misread("Tiền bán thuốc kê đơn tháng 11/2025 là bao nhiêu?", flag))

    def test_a_price_change_date_the_question_never_writes(self):
        def change(params):
            return {"answer_type": "percent", "operation": "value", "source": "order_lines",
                    "measure": {"metric": "price_change_effect"}, "filters": [{"column": "product", "value": "Bạc xỉu (M)"}],
                    "params": {"window_days": 14, **params}}
        asked = "Từ khi Bạc xỉu (M) lên 35.000 đồng/ly, 14 ngày đầu bán nhiều hay ít ly hơn 14 ngày liền trước mấy %?"
        self.assertEqual(misread(asked, change({"date": {"text": "2026-08-21"}})), ("date_not_asked", "2026-08-21"))
        self.assertIsNone(misread(asked, change({"new_price": 35000})))
        dated = "Từ ngày 21/8 Bạc xỉu (M) lên giá, 14 ngày đầu bán nhiều hay ít ly hơn 14 ngày liền trước mấy %?"
        self.assertIsNone(misread(dated, change({"date": {"text": "2026-08-21"}})))
        self.assertIsNone(misread(dated, change({"date": {"text": "21/8"}})))
        self.assertEqual(misread(asked, change({"date": {"text": "hôm nay"}})), ("date_not_asked", "hôm nay"))
        self.assertIsNone(misread("Từ hôm qua Bạc xỉu (M) lên giá, 1 ngày đầu bán nhiều hơn hôm kia mấy %?",
                                  change({"date": {"text": "hôm qua"}})))
        self.assertIn("new_price", hint(("date_not_asked", "2026-08-21")))

    def test_the_hint_names_the_word(self):
        self.assertIn("nhom gao", hint(("group_unfiltered", "nhom gao")))


class PhoneNameTests(unittest.TestCase):
    def test_names_with_and_without_their_phone_agree(self):
        p0 = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"],
                                          "rows": [["Chung Loan Hiếu (0907228085)", 138000],
                                                   ["Tống Giang Ngọc - 0930 873 461", 135000]]}}
        llm = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"],
                                           "rows": [["Chung Loan Hiếu", 138000], ["Tống Giang Ngọc", 135000]]}}
        self.assertFalse(disagree(p0, llm))
        other = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"],
                                             "rows": [["Chung Loan Hiếu", 138000], ["Tống Giang Ngọc", 99000]]}}
        self.assertTrue(disagree(p0, other))


if __name__ == "__main__":
    unittest.main()
