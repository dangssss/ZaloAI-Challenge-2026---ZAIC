import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app.ingestion import BusinessWorkspace
from app.planner import SemanticPlanner
from app.temporal import TemporalEngine
from app.verifier import DPCVerifier


class CompetitionFixTests(unittest.TestCase):
    def test_temporal_explicit_ranges_and_yoy(self):
        engine = TemporalEngine()
        scope = engine.resolve("doanh thu từ 2/3 đến 8/3/2026", "2026-06-15")
        self.assertEqual((scope.start_date, scope.end_date), ("2026-03-02", "2026-03-08"))
        scope = engine.resolve("doanh thu tháng này so với cùng kỳ năm ngoái", "2026-06-15")
        self.assertEqual((scope.prev_start_date, scope.prev_end_date), ("2025-06-01", "2025-06-15"))

    def test_guard_has_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shop").mkdir()
            pd.DataFrame({"ngay": ["01/01/2026"], "ten_hang": ["A"], "sl": [1], "gia": [10]}).to_csv(root / "shop" / "ban_hang.csv", index=False)
            ws = BusinessWorkspace("shop", root)
            result = SemanticPlanner()._enforce_type_guard("number", 1, .95, None, "number", ws, "bao nhieu")
            self.assertEqual(result[0], "number")

    def test_duplicate_line_and_group_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shop").mkdir()
            rows = [
                ["A", "01/01/2026", "hoàn thành", "An", "P", 1, 100],
                ["A", "01/01/2026", "hoàn thành", "An", "P", 1, 100],
                ["B", "02/01/2026", None, None, "Q", 1, 50],
            ]
            pd.DataFrame(rows, columns=["ma_don", "ngay", "trang_thai", "khach_hang", "ten_hang", "so_luong", "don_gia"]).to_csv(root / "shop" / "ban_hang.csv", index=False)
            ws = BusinessWorkspace("shop", root)
            sales = ws.tables["sales"]
            self.assertEqual(float(sales["_amount"].sum()), 150.0)
            self.assertEqual(sales.iloc[-1]["_customer"], "")

    def test_purchase_export_name_and_debt_method(self):
        ws = BusinessWorkspace("biz_128", Path("train/data"))
        typ, value, confidence, _ = SemanticPlanner().plan_and_execute(
            "tháng này tổng giá trị các phiếu nhập hàng là bao nhiu", "2026-09-07", ws)
        self.assertEqual((typ, value), ("number", 89526400))
        ws2 = BusinessWorkspace("biz_111", Path("train/data"))
        typ, value, confidence, _ = SemanticPlanner().plan_and_execute(
            "Tính đến hết ngày 19/08/2026, có bao nhiêu khách còn nợ cửa hàng?", "2026-08-19", ws2)
        self.assertEqual((typ, value), ("number", 35))

    def test_verifier_exact_and_valid_empty(self):
        verifier = DPCVerifier(None)
        self.assertFalse(verifier.verify_numerical(1_000_000, lambda: 1_000_900, .95)[2])
        self.assertEqual(verifier.sanity_check("unanswerable", None, .95)[0], "unanswerable")
        self.assertEqual(verifier.sanity_check("list", [], .95)[0], "list")


if __name__ == "__main__":
    unittest.main()
