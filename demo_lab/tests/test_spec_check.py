"""guard/spec_check.py: a spec that contradicts the question's words; arbiter: names differing by a phone."""

import unittest

from demo_lab.guard.arbiter import disagree
from demo_lab.guard.spec_check import hint, misread


def spec(metric, operation="value", **rest):
    return {"answer_type": "number", "operation": operation, "source": "order_lines", "measure": {"metric": metric},
            "periods": [{"text": "tháng 1/2026"}], **rest}


class MisreadTests(unittest.TestCase):
    def test_a_count_answered_with_money(self):
        self.assertEqual(misread("Tháng 1/2026 nhóm cà phê bán được bao nhiêu ly?",
                                 spec("revenue", filters=[{"column": "category", "value": "cà phê"}]))[0],
                         "money_for_count")
        self.assertEqual(misread("Đến hết ngày 15/05/2026 còn bao nhiêu khách hàng chưa trả hết nợ?",
                                 spec("debt_outstanding"))[0], "money_for_count")

    def test_a_count_of_groups_or_money_asked_is_not_one(self):
        self.assertIsNone(misread("còn bao nhiêu lô hạn dùng trong 120 ngày tới", spec("expiring_stock_value", "count_groups",
                                                                                     group_by="lot")))
        self.assertIsNone(misread("Tháng 1/2026 bán bao nhiêu ly, thu bao nhiêu tiền?", spec("revenue")))
        self.assertIsNone(misread("Tháng 1/2026 bán được bao nhiêu ly?", spec("quantity")))

    def test_a_named_group_without_its_filter(self):
        raw = spec("quantity", "argmax", group_by="product", params={"base_unit": "kg", "category": "gạo"})
        self.assertEqual(misread("Tháng 11 năm 2025, nhóm gạo có mặt hàng nào bán được nhiều kg nhất?", raw),
                         ("group_unfiltered", "nhom gao"))
        filtered = {**raw, "filters": [{"column": "category", "value": "gạo"}]}
        self.assertIsNone(misread("Tháng 11 năm 2025, nhóm gạo có mặt hàng nào bán được nhiều kg nhất?", filtered))

    def test_group_words_that_name_no_group(self):
        self.assertIsNone(misread("Nhóm nào bán chạy nhất tháng 1/2026?", spec("quantity", "argmax", group_by="category")))
        self.assertIsNone(misread("Nợ còn lại chia theo tuổi nợ: nhóm 0–7 ngày, 8–15 ngày, mỗi nhóm bao nhiêu?",
                                  spec("debt_outstanding", "table", group_by="customer_key")))

    def test_a_filter_value_the_question_never_says(self):
        raw = spec("quantity", filters=[{"column": "size", "value": "M"}])
        self.assertEqual(misread("7 ngày gần nhất quán bán ra được bao nhiêu ly vậy?", raw), ("value_not_asked", "M"))
        self.assertIsNone(misread("tháng 8/2025 quán bán đc bn ly size m", raw))
        flag = spec("revenue", filters=[{"column": "prescription", "value": "true"}])
        self.assertIsNone(misread("Tiền bán thuốc kê đơn tháng 11/2025 là bao nhiêu?", flag))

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
