"""llm/column_roles.py: teacher labels, prompts and replies of the column-role model."""

import json
import unittest

from datamate.llm.column_roles import ROLES, messages, read_role, teacher_role


class ColumnRoleTests(unittest.TestCase):
    def test_teacher_reads_the_organiser_description(self):
        self.assertEqual(teacher_role("mã đơn"), "order_id")
        self.assertEqual(teacher_role("kênh bán: Tại tiệm, Zalo"), "channel")
        self.assertEqual(teacher_role("Hình thức thanh toán của đơn"), "payment_method")
        self.assertEqual(teacher_role("mã hàng"), "product_code")
        self.assertEqual(teacher_role("mã khách"), "customer_code")
        self.assertEqual(teacher_role("thợ làm phiếu, ghi tên gọi"), "staff")
        self.assertEqual(teacher_role("thành tiền sau giảm"), "other")
        self.assertEqual(teacher_role("đơn vị cơ bản"), "unit")
        self.assertEqual(teacher_role("tên"), "product")
        self.assertEqual(teacher_role("số lượng đã đổi ra đơn vị cơ bản"), "other")

    def test_replies(self):
        self.assertEqual(read_role('{"role": "channel"}'), "channel")
        self.assertEqual(read_role('Vai trò: {"role":"staff"} vì ...'), "staff")
        self.assertEqual(read_role("customer_group"), "customer_group")
        self.assertIsNone(read_role('{"role": "kênh"}'))

    def test_prompt_shows_the_column_and_every_role(self):
        column = {"table": "BanHang", "header": "Đặt qua", "description": "", "other_headers": ["Ngày"],
                  "values": ["Zalo", "Tại tiệm"] * 8}
        turns = messages(column, few_shot=True)
        self.assertTrue(all(role in turns[0]["content"] for role in ROLES))
        shown = json.loads(turns[-1]["content"])
        self.assertEqual((shown["header"], len(shown["values"])), ("Đặt qua", 10))
        self.assertEqual(len(turns), 1 + 2 * 5 + 1)  # system, five examples, the column


if __name__ == "__main__":
    unittest.main()
