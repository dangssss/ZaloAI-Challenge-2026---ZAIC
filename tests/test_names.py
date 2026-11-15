"""Item names by the other region's word, phone model lines, staff names, and P0's asked-entity check."""

import unittest

import pandas as pd

from datamate.engine.plan_context import model_line, model_line_mask, resolve_name
from datamate.ingest.attributes import fill
from datamate.solvers.intent import contradiction
from datamate.question.synonyms import variants


class SynonymTests(unittest.TestCase):
    def test_regional_words_link_the_shop_name(self):
        names = ["Đậu phộng rang muối 200g", "Đậu hũ chiên giòn", "Trái cây sấy Vinamit 250g", "Bia Tiger lon"]
        self.assertEqual(resolve_name("Lạc rang muối 200g", names, "product"), "Đậu phộng rang muối 200g")
        self.assertEqual(resolve_name("Đậu phụ rán giòn", names, "product"), "Đậu hũ chiên giòn")
        self.assertEqual(resolve_name("Hoa quả sấy Vinamit 250g", names, "product"), "Trái cây sấy Vinamit 250g")
        self.assertEqual(resolve_name("Bia Tiger lon", names, "product"), "Bia Tiger lon")  # exact name first

    def test_variants_swap_whole_words_only(self):
        self.assertIn("dau phong rang muoi", variants("lac rang muoi"))
        self.assertEqual(variants("salonpas"), [])

    def test_the_linker_tries_the_other_word(self):
        from datamate.question.entity_linker import link
        found = link("thang 4 pho mat hoang gia hop 10 mieng ban duoc may hop", ["Phô mai Hoàng Gia hộp 10 miếng"])
        self.assertEqual(found.name, "Phô mai Hoàng Gia hộp 10 miếng")


class SlipTests(unittest.TestCase):
    """A name the parser copied with the question's slip still finds the shop's item; nothing else does."""

    names = ["Rau muống xào tỏi", "Rau cần xào tỏi", "Nước ép cam (M)", "Nước ép cam (L)", "Bia Heineken 330ml",
             "Sữa đặc Ông Thọ 380g", "Enterogermina 2 tỷ/5ml hộp 20 ống", "Bia Tiger lon"]

    def test_one_letter_off_or_two_words_as_one(self):
        self.assertEqual(resolve_name("Rau muống xàp tỏi", self.names, "product"), "Rau muống xào tỏi")
        self.assertEqual(resolve_name("Nhuoc ep cam (M)", self.names, "product"), "Nước ép cam (M)")
        self.assertEqual(resolve_name("BiaHeineken 330ml", self.names, "product"), "Bia Heineken 330ml")
        self.assertEqual(resolve_name("Enterogemina 2 tỷ/5ml hộp 20 ống", self.names, "product"), "Enterogermina 2 tỷ/5ml hộp 20 ống")

    def test_a_two_letter_word_off_or_the_last_word_cut(self):
        names = ["Nếp cái hoa vàng", "Bò lá lốt nướng", "Gofen 400 hộp 5 vỉ x 10 viên nang", "Bò né", "Nước ép cam (M)",
                 "Nước ép cam (L)"]
        self.assertEqual(resolve_name("ếp cái hoa vàng", names, "product"), "Nếp cái hoa vàng")
        self.assertEqual(resolve_name("Bò iá lốt nướng", names, "product"), "Bò lá lốt nướng")
        self.assertEqual(resolve_name("gofen 400 hop 5 vi x 10 vien", names, "product"), "Gofen 400 hộp 5 vỉ x 10 viên nang")
        from datamate.engine.plan_context import PlanError
        for value in ("Bo me", "Nuoc ep cam"):  # a short name read through a slip; two sizes left
            with self.assertRaises(PlanError, msg=value):
                resolve_name(value, names, "product")

    def test_a_name_with_its_last_words_cut(self):
        from datamate.engine.plan_context import PlanError
        names = ["Bộ đèn tuýp LED T8 1.2m 18W Rạng Đông", "Bóng đèn LED bulb 9W Điện Quang", "Bóng đèn LED bulb 9W Rạng Đông"]
        self.assertEqual(resolve_name("bo den tuyp led T8 1.2m 18W", names, "product"), "Bộ đèn tuýp LED T8 1.2m 18W Rạng Đông")
        self.assertEqual(resolve_name("Bộ đèn tuýp LED T8 1.2m", names, "product"), "Bộ đèn tuýp LED T8 1.2m 18W Rạng Đông")
        self.assertEqual(resolve_name("rau muong xao", ["Rau muống xào tỏi", "Rau cải luộc"], "product"), "Rau muống xào tỏi")
        for value in ("bong den led bulb 9w",  # begins two names
                      "bo den tuyp",  # one name, but only its first three words
                      "den tuyp led t8 1 2m 18w"):  # not from the name's first word
            with self.assertRaises(PlanError, msg=value):
                resolve_name(value, names, "product")

    def test_most_of_a_name_finds_it(self):
        # two slips, a word swapped, words dropped, a size glued: the one name the value holds most of
        self.assertEqual(resolve_name("Rau mung xap toi", self.names, "product"), "Rau muống xào tỏi")
        names = ["Sơn Maxilite trong nhà 18L", "Sơn Maxilite ngoài trời 18L", "Thép hộp 40x80 dày 1.4mm cây 6m",
                 "Thép hộp 40x40 dày 1.2mm cây 6m", "Prospan siro ho chai 100ml", "Telfast HD 180mg hộp 3 vỉ x 10 viên",
                 "Telfast HD 60mg hộp 1 vỉ x 10 viên", "Enterogermina 2 tỷ/5ml hộp 20 ống",
                 "Máy bơm nước Panasonic GP-129JXK 125W"]
        for value, name in (("son maxilite o nha 18L", "Sơn Maxilite trong nhà 18L"),
                            ("thép hộp 40x80 1.4mm 6m", "Thép hộp 40x80 dày 1.4mm cây 6m"),
                            ("Popsan siro ho chai 100ml", "Prospan siro ho chai 100ml"),
                            ("Telfas Hx 180mg hop 3 vi x 10 vien", "Telfast HD 180mg hộp 3 vỉ x 10 viên"),
                            ("Enterogermina 2ty/5ml hop 20 ống", "Enterogermina 2 tỷ/5ml hộp 20 ống"),
                            ("may bong nuoc panasonic gp-129jxk 125w", "Máy bơm nước Panasonic GP-129JXK 125W")):
            self.assertEqual(resolve_name(value, names, "product"), name, msg=value)
        from datamate.engine.plan_context import PlanError
        for value, label in (("Telfas Hx 90mg hop 3 vi x 10 vien", "product"),  # no name of that size
                             ("son maxilite 18L", "product")):  # inside or outside: two names held alike
            with self.assertRaises(PlanError, msg=value):
                resolve_name(value, names, label)

    def test_two_slips_in_a_word_a_missing_word_or_two_names_stay_unresolved(self):
        from datamate.engine.plan_context import PlanError
        for value in ("Rau muong luoc", "Enterogemna 2 tỷ/5ml hộp 20 ống"):
            with self.assertRaises(PlanError, msg=value):
                resolve_name(value, self.names, "product")
        with self.assertRaises(PlanError):  # "thih": one letter from "thịt" and from "thịnh"
            resolve_name("Banh mi thih", ["Bánh mì thịt", "Bánh mì thịnh"], "product")

    def test_a_whole_question_is_not_read_through_slips(self):
        from datamate.question.entity_linker import link
        self.assertIsNone(link("sua cua hang dat bao nhieu don", ["Sữa đặc"]).name)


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
        self.assertEqual(contradiction("Tháng 11/2025 nhóm gia vị có món nào doanh thu cao nhất?", "number", "doanh thu"),
                         "asks_entity")
        self.assertIsNone(contradiction("Tháng 11/2025 có bao nhiêu mặt hàng nào bán dưới 5 cái?", "number", "x"))


if __name__ == "__main__":
    unittest.main()
