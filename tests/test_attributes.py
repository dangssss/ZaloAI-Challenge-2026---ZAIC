"""ingest/attributes.py: attributes a shop records under names engine_core.ingestion does not read."""

import unittest

import pandas as pd

from datamate.ingest.attributes import fill
from datamate.ingest.shop_readme import parse_shop_readme


def _sales(**columns) -> pd.DataFrame:
    base = {"_order_id": ["O1", "O1", "O2", "O3"], "_order_date": ["2026-01-01"] * 4,
            "_amount": [10.0, 20.0, 30.0, 40.0], "_product": ["A", "B", "A", "B"],
            "_channel": [""] * 4, "_payment_method": [""] * 4, "_customer_group": [""] * 4,
            "_seller": [""] * 4, "_category": [""] * 4}
    base.update(columns)
    return pd.DataFrame(base)


class FillTests(unittest.TestCase):
    def test_sales_columns_under_other_names(self):
        sales = _sales(nguon=["store", None, "zalo_oa", "phone"], thanh_toan_bang=["cash", "cash", "debt", "cod"],
                       tho=["Đức", "Đức", "An", "Phúc"])
        out = fill(sales, {"sales": sales})
        self.assertEqual(out["_channel"].tolist(), ["store", "store", "zalo_oa", "phone"])  # first line of the order
        self.assertEqual(out["_payment_method"].tolist(), ["cash", "cash", "debt", "cod"])
        self.assertEqual(out["_seller"].tolist(), ["Đức", "Đức", "An", "Phúc"])

    def test_sold_unit_is_read_line_by_line(self):
        sales = _sales(_unit=[""] * 4, dvt=["thùng", "bịch", "bịch", "lon"])
        self.assertEqual(fill(sales, {"sales": sales})["_unit"].tolist(), ["thùng", "bịch", "bịch", "lon"])

    def test_no_unit_for_a_quantity_already_in_base_units(self):
        # 24 lon read for "1 thùng" at 240 a thùng: the quantity is not in the line's unit
        sales = _sales(_unit=[""] * 4, dvt=["thùng", "thùng", "lon", "lon"], _qty=[24.0, 2.0, 1.0, 1.0],
                       _price=[240.0, 10.0, 30.0, 40.0], _amount=[240.0, 20.0, 30.0, 40.0])
        self.assertEqual(fill(sales, {"sales": sales})["_unit"].tolist(), ["", "thùng", "lon", "lon"])

    def test_customer_code_joined_by_the_customer_list(self):
        sales = _sales(ma_khach=["KH01", "KH01", None, "KH02"])
        customers = pd.DataFrame({"ma_kh_mua": ["KH01", "KH02"], "khach_hang_mua": ["Lan - 0901234567", "Lan"]})
        out = fill(sales, {"sales": sales, "khach": customers})
        # two customers called Lan; the walk-in line keeps no code
        self.assertEqual(out["_customer_id"].fillna("").tolist(), ["KH01", "KH01", "", "KH02"])

    def test_money_column_is_not_a_payment_method(self):
        sales = _sales(tong_thanh_toan=["10.000đ", "10.000đ", "30k", "40000"])
        sales = sales.rename(columns={"tong_thanh_toan": "thanh_toan_bang"})
        self.assertTrue((fill(sales, {"sales": sales})["_payment_method"] == "").all())

    def test_filled_column_is_kept(self):
        sales = _sales(_channel=["store", "store", "phone", "store"], kenh=["x", "x", "y", "z"])
        self.assertEqual(fill(sales, {"sales": sales})["_channel"].tolist(), ["store", "store", "phone", "store"])

    def test_channel_joined_from_order_list(self):
        sales = _sales()
        orders = pd.DataFrame({"so_ct": [" O1", "O2 ", "O3", "tổng 01/01", "tổng 01/01"],
                               "kenh_dat": ["store", "phone", "zalo_oa", None, None]})
        out = fill(sales, {"sales": sales, "don_hang": orders})
        self.assertEqual(out["_channel"].tolist(), ["store", "store", "phone", "zalo_oa"])

    def test_abbreviations_get_full_names_and_group(self):
        sales = _sales(_product=["CL 9D", "IP16 128 đen", "Kính cường lực 9D", "CL 9D"])
        short = pd.DataFrame({"ghi_tat": ["CL 9D", "IP16 128 đen"], "ten_hang": ["Kính cường lực 9D", "iPhone 16 128GB Đen"],
                              "loai": ["phụ kiện", "máy mới"]})
        out = fill(sales, {"sales": sales, "ghi_tat": short})
        self.assertEqual(out["_product"].tolist(), ["Kính cường lực 9D", "iPhone 16 128GB Đen", "Kính cường lực 9D",
                                                    "Kính cường lực 9D"])
        self.assertEqual(out["_category"].tolist(), ["phụ kiện", "máy mới", "phụ kiện", "phụ kiện"])

    def test_codes_named_by_the_product_list_not_its_type_column(self):
        sales = _sales(_product=[" SP0001 ", "SP0002", "SP0001", "SP0002"])
        products = pd.DataFrame({"ma_vach": ["SP0001", "SP0002"], "ten_hang": ["Sữa A", "Tã B"],
                                 "loai_hang_hoa": ["Hàng hóa", "Hàng hóa"], "nhom_hang": ["sữa bột", "bỉm tã"]})
        out = fill(sales, {"sales": sales, "san_pham": products})
        self.assertEqual(out["_product"].tolist(), ["Sữa A", "Tã B", "Sữa A", "Tã B"])
        self.assertEqual(out["_category"].tolist(), ["sữa bột", "bỉm tã", "sữa bột", "bỉm tã"])

    def test_readme_description_names_the_column(self):
        readme = parse_shop_readme("# x\n\n## Cột trong `so.xlsx`\n- **Người làm**: thợ làm phiếu, ghi tên gọi\n"
                                   "- **Đường đi**: kênh bán\n", "x")
        sales = _sales(nguoi_lam=["Đức", "Đức", "An", "Phúc"], duong_di=["A", "A", "B", "C"])
        out = fill(sales, {"sales": sales}, readme)
        self.assertEqual(out["_seller"].tolist(), ["Đức", "Đức", "An", "Phúc"])
        self.assertEqual(out["_channel"].tolist(), ["A", "A", "B", "C"])

    def test_values_mark_channel_and_payment(self):
        sales = _sales(cot_a=["Tại quầy", "Tại quầy", "Zalo", "Điện thoại"], cot_b=["Tiền mặt", "Tiền mặt", "COD", "Chuyển khoản"],
                       cot_c=["Lan", "Lan", "Huệ", "Cúc"])
        out = fill(sales, {"sales": sales})
        self.assertEqual(out["_channel"].tolist(), ["Tại quầy", "Tại quầy", "Zalo", "Điện thoại"])
        self.assertEqual(out["_payment_method"].tolist(), ["Tiền mặt", "Tiền mặt", "COD", "Chuyển khoản"])
        self.assertTrue((out["_seller"] == "").all())  # names alone say nothing about their role

    def test_rows_of_a_list_read_with_the_sales_sheets_are_dropped(self):
        sales = pd.concat([_sales(), pd.DataFrame({"_order_id": [None], "_order_date": [None], "_amount": [0.0],
                                                   "_product": ["Cáp C"]})], ignore_index=True)
        self.assertEqual(len(fill(sales, {"sales": sales})), 4)


if __name__ == "__main__":
    unittest.main()
