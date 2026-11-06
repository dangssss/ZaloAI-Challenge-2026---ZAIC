"""Item names by the other region's word, phone model lines, staff names, and P0's asked-entity check."""

import unittest

import pandas as pd

from demo_lab.engine.plan_context import model_line, model_line_mask, resolve_name
from demo_lab.ingest.attributes import fill
from demo_lab.p0.intent import contradiction
from demo_lab.question.synonyms import variants


class SynonymTests(unittest.TestCase):
    def test_regional_words_link_the_shop_name(self):
        names = ["Đậu phộng rang muối 200g", "Đậu hũ chiên giòn", "Trái cây nghiền HiPPiS Organic 100g", "Bia Tiger lon"]
        self.assertEqual(resolve_name("Lạc rang muối 200g", names, "product"), "Đậu phộng rang muối 200g")
        self.assertEqual(resolve_name("Đậu phụ rán giòn", names, "product"), "Đậu hũ chiên giòn")
        self.assertEqual(resolve_name("Hoa quả nghiền HiPPiS Organic 100g", names, "product"), "Trái cây nghiền HiPPiS Organic 100g")
        self.assertEqual(resolve_name("Bia Tiger lon", names, "product"), "Bia Tiger lon")  # exact name first

    def test_variants_swap_whole_words_only(self):
        self.assertIn("dau phong rang muoi", variants("lac rang muoi"))
        self.assertEqual(variants("salonpas"), [])

    def test_the_linker_tries_the_other_word(self):
        from demo_lab.question.entity_linker import link
        found = link("tu ngay 07 06 2025 pho mat con bo cuoi hop 8 mieng tang gia", ["Phô mai Con Bò Cười hộp 8 miếng"])
        self.assertEqual(found.name, "Phô mai Con Bò Cười hộp 8 miếng")


class ModelLineTests(unittest.TestCase):
    def test_line_is_the_name_before_its_capacity(self):
        self.assertEqual(model_line("iphone 13 pro max 128gb cu 99%"), "iphone 13 pro max")
        self.assertEqual(model_line("nokia 105 4g"), "nokia 105 4g")

    def test_mask_takes_every_capacity_and_colour_but_not_other_lines(self):
        lines = pd.DataFrame({"product_key": ["iphone 13 128gb trang", "iphone 13 128gb cu 98%", "iphone 13 pro max 128gb cu 99%",
                                              "op lung silicon iphone"]})
        self.assertEqual(model_line_mask(lines, "iPhone 13").tolist(), [True, True, False, False])
        self.assertIsNone(model_line_mask(lines, "Galaxy A56"))


class StaffNameTests(unittest.TestCase):
    def test_nicknames_and_codes_become_full_names(self):
        sales = pd.DataFrame({"_order_id": ["1", "2", "3", "4"], "_order_date": ["2026-01-01"] * 4, "_amount": [1.0] * 4,
                              "_product": ["a"] * 4, "_seller": ["a Phúc", "A.Đức", "Đạt", "Phúc"]})
        staff = pd.DataFrame({"ho_ten": ["Đoàn Bảo Phúc", "Lương Chi Đức", "Hà Loan Đạt"], "hoa_hong": [28, 25, 32]})
        out = fill(sales, {"sales": sales, "danhsachtho": staff})
        self.assertEqual(out["_seller_name"].tolist(), ["Đoàn Bảo Phúc", "Lương Chi Đức", "Hà Loan Đạt", "Đoàn Bảo Phúc"])


class AskedEntityTests(unittest.TestCase):
    def test_which_item_is_not_answered_with_an_amount(self):
        self.assertEqual(contradiction("Trong nhóm gia vị, mặt hàng nào có doanh thu cao nhất tháng 11/2025?", "number", "doanh thu"),
                         "asks_entity")
        self.assertIsNone(contradiction("Tháng 11/2025 có bao nhiêu mặt hàng nào bán dưới 5 cái?", "number", "x"))


if __name__ == "__main__":
    unittest.main()
