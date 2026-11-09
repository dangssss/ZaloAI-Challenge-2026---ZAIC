"""ingest/orders.py: order id, status and line amount where loading picked the wrong column."""

import unittest

import pandas as pd

from datamate.ingest.orders import repair
from datamate.ingest.shop_readme import parse_shop_readme

README = """# x

## Cột trong `so.xlsx`
- **Bill**: mã đơn
- **Tiến độ**: trạng thái đơn
- **Tổng đơn**: tổng tiền đơn
- **Thành tiền**: thành tiền sau giảm
- **Ghi chú**: ghi chú của đơn
"""


def _sales(**columns) -> pd.DataFrame:
    base = {"_order_id": ["ORD_0", "ORD_1", "ORD_2", "ORD_3"], "_order_date": ["2026-01-01"] * 4,
            "_product": ["A", "B", "A", "C"], "_qty": [1.0, 2.0, 1.0, 1.0], "_price": [10.0, 20.0, 10.0, 30.0],
            "_amount": [50.0, 50.0, 10.0, 30.0], "_status": ["hoàn thành"] * 4,
            "_is_cancelled": [False] * 4, "_is_returned": [False] * 4, "_is_valid_order": [True] * 4,
            "bill": ["O1", "O1", "O2", "O3"], "tien_do": ["Xong", "Xong", "Đã hủy đơn", "Xong"],
            "tong_don": [50, 50, 10, 30], "thanh_tien": [10, 40, 10, 30], "ghi_chu": [None, None, None, None]}
    base.update(columns)
    return pd.DataFrame(base)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.readme = parse_shop_readme(README, "x")

    def test_readme_names_order_id_status_and_line_amount(self):
        out, fees = repair(_sales(), self.readme)
        self.assertIsNone(fees)
        self.assertEqual(out["_order_id"].tolist(), ["O1", "O1", "O2", "O3"])
        self.assertEqual(out["_amount"].tolist(), [10.0, 40.0, 10.0, 30.0])
        self.assertEqual(out["_is_cancelled"].tolist(), [False, False, True, False])
        self.assertEqual(out["_is_valid_order"].tolist(), [True, True, False, True])

    def test_returns_written_in_notes(self):
        sales = _sales(tien_do=[None] * 4, ghi_chu=["khách trả lại", None, "nợ, đã trả đủ", "khách trả hết rồi"])
        out, _ = repair(sales, self.readme)
        self.assertEqual(out["_is_returned"].tolist(), [True, True, False, False])  # payment wording is no return

    def test_order_total_column_without_readme(self):
        sales = _sales(_order_id=["O1", "O1", "O2", "O3"]).drop(columns=["bill", "tien_do", "ghi_chu"])
        out, _ = repair(sales, None)
        self.assertEqual(out["_amount"].tolist(), [10.0, 40.0, 10.0, 30.0])  # constant per order -> line column

    def test_fee_lines_leave_the_items(self):
        sales = _sales(_product=["A", "Phí ship", "Voucher", "Dùng 20 điểm"])
        out, fees = repair(sales, self.readme)
        self.assertEqual(out["_product"].tolist(), ["A"])
        self.assertEqual(len(fees), 3)

    def test_order_list_revenue_is_goods_value(self):
        readme = parse_shop_readme("# x\n\n## Cột trong `hd.csv`\n- **Mã HĐ**: mã đơn\n- **TongTien**: số khách phải trả cho cả đơn\n"
                                   "- **Giá trị hàng**: tiền hàng của đơn: cộng thành tiền các mặt hàng, trước giảm giá\n", "x")
        sales = pd.DataFrame({"_order_id": ["O1", "O2"], "_order_date": ["2026-01-01"] * 2, "_product": ["", ""],
                              "_amount": [120.0, 90.0], "ma_hd": ["O1", "O2"], "tongtien": [120, 90], "gia_tri_hang": ["100,000", "95000"]})
        out, _ = repair(sales, readme)
        self.assertEqual(out["_amount"].tolist(), [100000.0, 95000.0])

    def test_loading_status_kept_without_status_or_notes(self):
        sales = _sales(_order_id=["O1", "O1", "O2", "O3"], _status=["hoàn thành", "hoàn thành", "huỷ", "hoàn thành"],
                       _is_cancelled=[False, False, True, False]).drop(columns=["bill", "tien_do", "ghi_chu"])
        out, _ = repair(sales, None)
        self.assertEqual(out["_is_cancelled"].tolist(), [False, False, True, False])

    def test_status_read_from_the_order_list(self):
        sales = _sales(_order_id=["O1", "O1", "O2", "O3"], _is_cancelled=[False, False, True, False]).drop(
            columns=["bill", "tien_do", "ghi_chu"])
        orders = pd.DataFrame({"ma_hoa_don": ["O1", "O2", "O3"], "trang_thai": ["Hoàn thành", "Đã hủy", "Hoàn thành"],
                               "ghi_chu": [None, None, "khách quen"]})
        out, _ = repair(sales, None, {"sales": sales, "hoa_don": orders})
        self.assertEqual(out["_is_cancelled"].tolist(), [False, False, True, False])

    def test_excel_error_amount_from_quantity_and_price(self):
        sales = _sales(_order_id=["O1", "O1", "O2", "O3"], _amount=[0.0, 40.0, 10.0, 30.0],
                       thanh_tien=["#VALUE!", 40, 10, 30]).drop(columns=["bill", "tien_do", "tong_don", "ghi_chu"])
        out, _ = repair(sales, None)
        self.assertEqual(out["_amount"].tolist(), [10.0, 40.0, 10.0, 30.0])


BASE_README = """# x

## Cột trong `so.xlsx`
- **Bill**: mã đơn
- **SLg**: số lượng
- **SL lẻ**: số lượng đã đổi ra đơn vị cơ bản
- **Khách**: tên khách (Khách lẻ nếu không lưu)
"""


class QuantityAndNoteTests(unittest.TestCase):
    def test_base_and_line_quantities_from_the_readme(self):
        sales = _sales(slg=["1 thùng", "2 lon", "3", "1 thùng"], sl_le=[24, 2, 3, 24],
                       _qty=[24.0, 2.0, 3.0, 24.0], _base_qty=[24.0, 2.0, 3.0, 24.0])
        out, _ = repair(sales, parse_shop_readme(BASE_README, "x"))
        self.assertEqual(out["_qty"].tolist(), [1.0, 2.0, 3.0, 1.0])
        self.assertEqual(out["_base_qty"].tolist(), [24.0, 2.0, 3.0, 24.0])

    def test_a_sheet_footnote_is_no_sale(self):
        sales = _sales(khach=["An", "Bình", "Chi", "Ghi chú: tiền tính bằng đồng"], _product=["A", "B", "A", None])
        out, _ = repair(sales, parse_shop_readme(BASE_README, "x"))
        self.assertEqual(out["khach"].tolist(), ["An", "Bình", "Chi"])


if __name__ == "__main__":
    unittest.main()
