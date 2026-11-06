"""README parsing and README-driven canonical views, on synthetic shops."""

import unittest
from types import SimpleNamespace

import pandas as pd

from demo_lab.ingest.canonical_views import build_canonical_views, role_for
from demo_lab.ingest.shop_readme import parse_shop_readme


README = """# Dữ liệu demo

## File
- `SoNhapHang.xlsx` (xlsx)
- `DanhMuc.xlsx` (xlsx)
- `TonKho.xlsx` (xlsx)
- `QuanLy.xlsx` (xlsx)

## Cột trong `SoNhapHang.xlsx`
- **Số phiếu**: mã phiếu nhập
- **Ngày nhập**: ngày nhập
- **Tên mặt hàng**: tên hàng
- **ĐVT**: đơn vị nhập
- **SL nhập**: số lượng nhập
- **Giá nhập**: giá nhập một đơn vị (theo đơn vị nhập của dòng)
- **Trạng thái phiếu**: trạng thái phiếu nhập

## Cột trong `DanhMuc.xlsx`
- **Hàng**: tên hàng (file chỉ có mặt hàng có đơn vị lớn)
- **ĐV lớn**: đơn vị lớn (thùng, hộp, tấn...)
- **Hệ số QĐ**: hệ số: số đơn vị cơ bản trong 1 đơn vị lớn
- **ĐV nhỏ**: đơn vị cơ bản

## Cột trong `TonKho.xlsx`
- **Product**: tên hàng
- **Tồn thực**: tồn kho (đơn vị cơ bản)

## Cột trong `QuanLy.xlsx`, sheet `QuyDoi`
- **Tên hàng**: tên hàng (file chỉ có mặt hàng có đơn vị lớn)
- **ĐV lớn**: đơn vị lớn (thùng, hộp, tấn...)
- **Tỉ lệ**: hệ số: 1 đơn vị lớn bằng bấy nhiêu đơn vị ngay dưới nó; số kèm tên đơn vị là tính theo đơn vị đó
- **ĐVT**: đơn vị cơ bản

## Quy ước
- Dữ liệu có đến hết 05/03/2026.
- **Nhập hàng**: **Giá nhập** là giá nhập một đơn vị, theo đơn vị nhập của dòng.
- **Quy đổi đơn vị**: số lượng ghi theo đơn vị của dòng:
  - Bia Tiger 330ml: 1 lốc = 6 lon
  - Gạo ST25: 1 bao 25kg = 25 kg
"""


def _workspace():
    tables = {
        "sonhaphang": pd.DataFrame({
            "so_phieu": ["P1", "P1", "P2", "P3"],
            "ngay_nhap": ["2026-03-01", "2026-03-01", "02/03/2026", "2026-03-04"],
            "ten_mat_hang": ["Bia Tiger 330ml", "Gạo ST25", "Bia Tiger 330ml", "Bia Tiger 330ml"],
            "dvt": ["thùng", "bao 25kg", "lốc", "thùng"],
            "sl_nhap": [2, 1, "3", 1],
            "gia_nhap": [300000, "500k", 80000, 310000],
            "trang_thai_phieu": ["Hoàn thành", "Hoàn thành", "Hoàn thành", "Đã huỷ"],
        }),
        "danhmuc": pd.DataFrame({
            "hang": ["Bia Tiger 330ml"], "dv_lon": ["thùng"], "he_so_qd": [24], "dv_nho": ["lon"],
        }),
        "tonkho": pd.DataFrame({"product": ["Bia Tiger 330ml", "Gạo ST25"], "ton_thuc": [100, "40"]}),
        "quanly_quydoi": pd.DataFrame({
            "ten_hang": ["Thuốc A", "Thuốc A"], "dv_lon": ["vỉ", "hộp"], "ti_le": ["10", "3 vỉ"], "dvt": ["viên", "viên"],
        }),
        "sales": pd.DataFrame({"_order_date": ["2026-01-01", "2026-03-05"]}),
    }
    return SimpleNamespace(biz_id="demo", tables=tables, duckdb_conn=None, dir_path=None)


class ShopReadmeTests(unittest.TestCase):
    def test_items_listed_with_one_conversion(self):
        text = ("# Dữ liệu x\n\n## Quy ước\n- Dữ liệu có đến hết 10/06/2026.\n"
                "- **Hàng theo bó**: Ống D32 cây 4m, Ống D50 cây 4m bán theo bó, 1 bó = 10 cây; khách lấy nguyên bó thì sổ ghi số bó.\n")
        units = parse_shop_readme(text, "x").inline_units
        self.assertEqual([(u.product, u.large_unit, u.factor, u.base_unit) for u in units],
                         [("Ống D32 cây 4m", "bó", 10.0, "cây"), ("Ống D50 cây 4m", "bó", 10.0, "cây")])

    def test_parses_end_date_sections_inline_units_and_conventions(self):
        readme = parse_shop_readme(README, "demo")
        self.assertEqual(readme.data_end_date, "2026-03-05")
        self.assertEqual(readme.files, ["SoNhapHang.xlsx", "DanhMuc.xlsx", "TonKho.xlsx", "QuanLy.xlsx"])
        self.assertEqual(len(readme.sections), 4)
        self.assertEqual(readme.sections[3].sheet, "QuyDoi")
        self.assertEqual(readme.sections[3].table_keys, ["quanly_quydoi", "quydoi"])
        self.assertEqual(readme.sections[0].columns["Số phiếu"], "mã phiếu nhập")
        self.assertEqual([(u.product, u.large_unit, u.factor, u.base_unit) for u in readme.inline_units],
                         [("Bia Tiger 330ml", "lốc", 6.0, "lon"), ("Gạo ST25", "bao 25kg", 25.0, "kg")])
        self.assertEqual(readme.convention_columns["Giá nhập"], "giá nhập một đơn vị, theo đơn vị nhập của dòng")

    def test_role_vocabulary(self):
        self.assertEqual(role_for("mã phiếu nhập"), "receipt_id")
        self.assertEqual(role_for("số lượng nhập (đơn vị cơ bản)"), "base_qty")
        self.assertEqual(role_for("số lượng nhập"), "qty")
        self.assertEqual(role_for("tên hàng (file chỉ có mặt hàng có đơn vị lớn)"), "product")
        self.assertEqual(role_for("giá nhập một đơn vị (theo đơn vị nhập của dòng)"), "unit_price")
        self.assertIsNone(role_for("biển số xe"))


class CanonicalViewTests(unittest.TestCase):
    def setUp(self):
        self.views = build_canonical_views(_workspace(), parse_shop_readme(README, "demo"))

    def test_meta_uses_readme_end_date(self):
        self.assertEqual(self.views.meta["data_end_date"], "2026-03-05")
        self.assertEqual(self.views.meta["sales_max_date"], "2026-03-05")
        self.assertTrue(self.views.meta["readme_complete"])

    def test_unit_factors_from_readme_table_and_chained_table(self):
        self.assertEqual(self.views.factor_to_base("Bia Tiger 330ml", "thùng"), 24.0)
        self.assertEqual(self.views.factor_to_base("bia tiger 330ml", "Lốc"), 6.0)
        self.assertEqual(self.views.factor_to_base("Gạo ST25", "bao 25kg"), 25.0)
        self.assertEqual(self.views.factor_to_base("Thuốc A", "hộp"), 30.0)  # 3 vỉ x 10 viên
        self.assertEqual(self.views.factor_to_base("Bia Tiger 330ml", "lon"), 1.0)
        self.assertEqual(self.views.factor_to_base("Mặt hàng lạ", "cái"), 1.0)  # rulebook §10

    def test_purchase_lines_amounts_dates_and_cancelled(self):
        purchase = self.views.views["purchase"]
        self.assertEqual(list(purchase["receipt_date"]), ["2026-03-01", "2026-03-01", "2026-03-02", "2026-03-04"])
        self.assertEqual(list(purchase["base_qty"]), [48.0, 25.0, 18.0, 24.0])
        self.assertEqual(list(purchase["line_amount"]), [600000.0, 500000.0, 240000.0, 310000.0])
        self.assertEqual(list(purchase["receipt_total"]), [1100000.0, 1100000.0, 240000.0, 310000.0])
        self.assertEqual(list(purchase["is_cancelled"]), [False, False, False, True])

    def test_inventory_snapshot_is_the_readme_end_date(self):
        inventory = self.views.views["inventory"]
        self.assertEqual(list(inventory["stock_base_qty"]), [100.0, 40.0])
        self.assertEqual(set(inventory["snapshot_date"]), {"2026-03-05"})

    def test_sales_and_tables_are_not_modified(self):
        ws = _workspace()
        before = {name: frame.copy() for name, frame in ws.tables.items()}
        build_canonical_views(ws, parse_shop_readme(README, "demo"))
        self.assertEqual(set(ws.tables), set(before))
        for name, frame in before.items():
            pd.testing.assert_frame_equal(ws.tables[name], frame)


POS_README = """# Dữ liệu pos

## File
- `pos.sqlite` (sqlite)

## Bảng
`san_pham`, `phieu_nhap`, `chi_tiet_nhap`, `the_kho`

## Quy ước
- Dữ liệu có đến hết 10/01/2026.
- **Tồn kho**: mỗi dòng `the_kho.TonCuoi` là tồn sau lần nhập/bán/trả đó, theo đơn vị cơ bản.
"""


class FallbackAndStockTests(unittest.TestCase):
    def _pos_workspace(self):
        tables = {
            "san_pham": pd.DataFrame({"mahanghoa": ["SP1"], "tengoi": ["Panadol"], "donvicoso": ["viên"],
                                      "danhmuc": ["giảm đau"]}),
            "phieu_nhap": pd.DataFrame({"maphieunhap": ["PN1", "PN2"], "ngaynhapkho": ["2026-01-02", "2026-01-05"],
                                        "tinhtrang": ["received", "cancelled"], "tonggiatrinhap": [500, 900]}),
            "chi_tiet_nhap": pd.DataFrame({"maphieunhap": ["PN1", "PN2"], "mahanghoa": ["SP1", "SP1"],
                                           "donvitinh": ["viên", "viên"], "sl": [50, 90], "dongianhap": [10, 10]}),
            "the_kho": pd.DataFrame({"mahanghoa": ["SP1", "SP1", "SP1"],
                                     "ngaygiophatsinh": ["2026-01-02", "2026-01-03", "2026-01-03"],
                                     "toncuoi": [50, 45, 40]}),
            "sales": pd.DataFrame({"_order_date": ["2026-01-03"]}),
        }
        return SimpleNamespace(biz_id="pos", tables=tables, duckdb_conn=None, dir_path=None)

    def test_shop_without_column_sections_uses_fallback_vocabulary(self):
        views = build_canonical_views(self._pos_workspace(), parse_shop_readme(POS_README, "pos"))
        self.assertEqual(views.meta["column_source"], "fallback_vocabulary")
        self.assertFalse(views.meta["readme_complete"])
        purchase = views.views["purchase"]
        self.assertEqual(list(purchase["product"]), ["Panadol", "Panadol"])
        self.assertEqual(list(purchase["receipt_total"]), [500.0, 900.0])
        self.assertEqual(list(purchase["is_cancelled"]), [False, True])

    def test_receipts_by_supplier_code_get_the_supplier_name(self):
        ws = self._pos_workspace()
        ws.tables["phieu_nhap"]["manhacungcap"] = ["NCC1", "NCC2"]
        ws.tables["nha_cung_cap"] = pd.DataFrame({"manhacungcap": ["NCC1", "NCC2"], "tengoi": ["Cty An", "Cty Bình"]})
        purchase = build_canonical_views(ws, parse_shop_readme(POS_README, "pos")).views["purchase"]
        self.assertEqual(list(purchase["supplier"]), ["Cty An", "Cty Bình"])
        self.assertEqual(list(purchase["supplier_code"]), ["NCC1", "NCC2"])

    def test_stock_card_gives_stock_on_any_day(self):
        views = build_canonical_views(self._pos_workspace(), parse_shop_readme(POS_README, "pos"))
        self.assertEqual(views.stock_at("panadol", "2026-01-02"), 50.0)
        self.assertEqual(views.stock_at("Panadol", "2026-01-03"), 40.0)  # last movement of the day
        self.assertIsNone(views.stock_at("Panadol", "2026-01-01"))

    def test_lot_movements_give_stock_without_a_snapshot(self):
        readme = parse_shop_readme("""# lô
## File
- `Nhap.xlsx` (xlsx)
- `Lo.xlsx` (xlsx)
- `BanLo.xlsx` (xlsx)
## Cột trong `Nhap.xlsx`
- **Mã đơn nhập**: mã phiếu nhập
- **Ngày nhập**: ngày nhập
## Cột trong `Lo.xlsx`
- **Mã đơn nhập**: mã phiếu nhập
- **Mã SKU**: mã hàng
- **Tên**: tên hàng
- **Mã lô**: số lô
- **Số lượng nhập**: số lượng nhập (đơn vị cơ bản)
## Cột trong `BanLo.xlsx`
- **Mã đơn hàng**: mã đơn
- **Mã lô**: số lô
- **Số lượng**: số lượng bán lấy từ lô (đơn vị cơ bản)
- **Số lượng trả**: số lượng khách trả lại (đơn vị cơ bản); lớn hơn 0: đơn đó có trả hàng
## Quy ước
- Dữ liệu có đến hết 31/01/2026.
""", "lot")
        tables = {
            "nhap": pd.DataFrame({"ma_don_nhap": ["N1"], "ngay_nhap": ["2026-01-01"]}),
            "lo": pd.DataFrame({"ma_don_nhap": ["N1"], "ma_sku": ["S1"], "ten": ["Thuốc B"],
                                "ma_lo": ["L1"], "so_luong_nhap": [100]}),
            "banlo": pd.DataFrame({"ma_don_hang": ["O1", "O2"], "ma_lo": ["L1", "L1"],
                                   "so_luong": [30, 5], "so_luong_tra": [0, 5]}),
            "sales": pd.DataFrame({"_order_id": ["O1", "O2"], "_order_date": ["2026-01-10", "2026-01-20"],
                                   "_is_cancelled": [False, False]}),
        }
        views = build_canonical_views(SimpleNamespace(biz_id="lot", tables=tables, duckdb_conn=None, dir_path=None), readme)
        self.assertEqual(views.stock_at("Thuốc B", "2026-01-09"), 100.0)
        self.assertEqual(views.stock_at("Thuốc B", "2026-01-15"), 70.0)
        self.assertEqual(views.stock_at("Thuốc B", "2026-01-31"), 70.0)  # 5 sold, 5 returned


if __name__ == "__main__":
    unittest.main()
