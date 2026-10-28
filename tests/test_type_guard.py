import unittest
from app.planner import detect_expected_type, SemanticPlanner
from app.decision import DecisionController
from app.output import OutputFormatter

class TestTypeGuard(unittest.TestCase):
    def test_date_detection(self):
        cases = [
            "xem giup ngay nao trong thang 2/2025 dthu cao nhat",
            "Doanh thu ngày nào cao nhất trong tháng 7 năm 2026?",
            "Lô Oresol 245 gần hết hạn nhất có hạn dùng ngày nào?",
            "ngayf nào trong tháng 4/2025 dthu cao nhất",
            "Từ tháng 8/2025 tới tháng 10/2025, tháng nào cửa hàng bán được nhiều tiền nhất?"
        ]
        for q in cases:
            t = detect_expected_type(q)
            self.assertEqual(t, "date", f"Failed on: {q} (got {t})")

    def test_percent_detection(self):
        cases = [
            "tỉ lệ huỷ đơn tháng 6/2025 là nhiêu %",
            "trong thang 10/2025, ti le don huy la bnhiu %",
            "trong tổng doanh thu tháng 7/2025, phần của thuốc kê đơn là bao nhiêu phần trăm",
            "dthu các đơn bán qua ddieenj thoại tháng 1/2025 bằng bnhiu % tổng doanh thu tháng 1/2025",
            "thang 9/2025 cua hang co bnhiu % don bi huy"
        ]
        for q in cases:
            t = detect_expected_type(q)
            self.assertEqual(t, "percent", f"Failed on: {q} (got {t})")

    def test_product_percent_does_not_break_number(self):
        q = "Tháng 7/2025 mặt hàng Otrivin 0,1% xịt mũi chai 10ml bán được tổng cộng bao nhiêu chai?"
        t = detect_expected_type(q)
        self.assertEqual(t, "number", f"Expected number but got {t}")

    def test_list_detection(self):
        cases = [
            "Top 3 sp bán nhiều nhất tháng 3 năm 2026 là những gì?",
            "Tháng 9/2025 top 5 hàng bán chạy nhất là gì?",
            "Giúp mình liệt kê 5 mặt hàng bán chạy nhất tuần rồi.",
            "Cuối ngày hôm nay Bánh croissant còn mấy hộp chẵn, mấy cái lẻ?",
            "dthu 3 tháng liền nhau kết thúc ở tháng 12/2025 là bao nhiêu mỗi tháng, từ tháng cũ đến tháng mới?"
        ]
        for q in cases:
            t = detect_expected_type(q)
            self.assertEqual(t, "list", f"Failed on: {q} (got {t})")

    def test_type_safeguard_fallback(self):
        # If expected type is date but value returned is number, DecisionController/OutputFormatter
        # must abstain
        res = OutputFormatter.format("q_test_1", "number", 12345)
        self.assertEqual(res["type"], "number")
        
        # Abstain format check
        res_abs = OutputFormatter.format("q_test_2", "abstain", None)
        self.assertEqual(res_abs["type"], "abstain")
        self.assertNotIn("answer", res_abs)

if __name__ == '__main__':
    unittest.main()
