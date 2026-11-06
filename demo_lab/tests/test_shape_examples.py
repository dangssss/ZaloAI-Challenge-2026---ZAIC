"""scripts/shape_examples.py: the copied period and which families become parser examples."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from demo_lab.scripts import shape_examples


class ShapeExampleTests(unittest.TestCase):
    def test_the_period_the_spec_copies(self):
        cases = {"tháng 3/2025 nhập hàng của nhà cung cấp nào nhiều tiền nhất?": "tháng 3/2025",
                 "Chênh lệch nhập trừ bán của Smecta hộp 30 gói tháng rồi là bao nhiêu gói?": "tháng rồi",
                 "06/2025 khách nào mua nhiều đơn nhất?": "06/2025",
                 "thang 11 nam 2025, nhom do uong thi mat hang nao thu ve nhieu tien nhat?": "thang 11 nam 2025"}
        for question, period in cases.items():
            with self.subTest(question=question):
                self.assertEqual(shape_examples.PERIOD.search(question).group(0), period)

    def test_only_the_missing_shapes_become_examples(self):
        rows = [{"business_id": "biz_1", "question": f"q{i}", "spec": {}, "family": family}
                for i, family in enumerate(["stock_change", "top_customer", "supplier_amount", "group_item"])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "examples.jsonl"
            path.write_text(json.dumps({"business_id": "biz_0", "question": "q0", "spec": {}}) + "\n", encoding="utf-8")
            with mock.patch.object(shape_examples, "EXAMPLES_PATH", path):
                self.assertEqual(shape_examples.store(rows), 1)  # q0 is known, q1/q3 are shapes already right
            questions = [json.loads(line)["question"] for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(questions, ["q0", "q2"])


if __name__ == "__main__":
    unittest.main()
