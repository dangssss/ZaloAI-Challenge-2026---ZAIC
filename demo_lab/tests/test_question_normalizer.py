"""Question normalisation and product linking on real question shapes."""

import unittest

from demo_lab.question.entity_linker import link
from demo_lab.question.normalizer import fold, normalize_question, telex_decode

VOCAB = {"hang": 900, "nhap": 120, "tien": 800, "doanh": 700, "thu": 900, "nhieu": 400, "don": 1000,
         "ngay": 900, "nao": 300, "cuoi": 50, "may": 300, "duoc": 700, "tong": 400, "binh": 300,
         "khong": 200, "hom": 300, "nay": 400, "thang": 900, "het": 300, "bao": 900}


def n(text, protected=()):
    return normalize_question(text, protected=protected, vocab=VOCAB)


class NormalizerTests(unittest.TestCase):
    def test_month_shorthand(self):
        self.assertEqual(n("Tiền nhập hàng th này, tổng bnhiu?").text, "Tiền nhập hàng tháng này, tổng bao nhiêu?")
        self.assertTrue(n("th3/2026 shop").text.startswith("tháng 3/2026"))
        self.assertTrue(n("T5/2025 trung bình").text.startswith("tháng 5/2025"))
        self.assertEqual(n("doanh thu T5 tuần này").text, "doanh thu T5 tuần này")  # T5 alone may be thứ Năm

    def test_teencode_and_abbreviations(self):
        result = n("tíh tới hết ngày 9/6/2025, khách kòn nợ bnhiu đh z")
        self.assertEqual(result.text, "tính tới hết ngày 9/6/2025, khách còn nợ bao nhiêu đơn hàng vậy")
        self.assertEqual(n("2/2026 hàng mô lãi gộp nhiều nhất rứa?").text, "2/2026 hàng nào lãi gộp nhiều nhất vậy?")

    def test_telex_typo_and_glued_words(self):
        self.assertEqual(telex_decode("dduowcj"), "duoc")
        self.assertEqual(telex_decode("nhaapj"), "nhap")
        self.assertEqual(n("nhaapj hangf").folded, "nhap hang")
        self.assertEqual(n("thang nay nhap hagn het bao nhieu tien").folded, "thang nay nhap hang het bao nhieu tien")
        self.assertEqual(n("co bao nhieudon").folded, "co bao nhieu don")

    def test_correct_words_numbers_and_shop_names_are_kept(self):
        for text in ["lưới B40 mạ kẽm khổ 1.5m", "đạt từ 3tr7 trở lên", "nhân viên NV005", "bán 119k"]:
            with self.subTest(text=text):
                self.assertEqual(n(text).text, text)
        self.assertEqual(n("bit tet bo", protected={"bit", "tet"}).text, "bit tet bo")
        self.assertEqual(n("bit tet bo").text, "biết tet bo")

    def test_fold(self):
        self.assertEqual(fold("Đơn HÀNG"), "don hang")


class LinkerTests(unittest.TestCase):
    NAMES = ["Bia Tiger 330ml", "Bia Tiger bạc 330ml", "Cà phê sữa (M)", "Cà phê sữa (L)",
             "Efticol 0,9% lốc 10 lọ x 10ml", "Bánh croissant"]

    def test_links_shortened_and_unaccented_names(self):
        self.assertEqual(link(fold("gia nhap bia tiger lon thang 3"), self.NAMES).name, "Bia Tiger 330ml")
        self.assertEqual(link(fold("banh croissant con may cai"), self.NAMES).name, "Bánh croissant")
        self.assertEqual(link(fold("mot loc efticol 0,9% loc 10 lo"), self.NAMES).name, "Efticol 0,9% lốc 10 lọ x 10ml")

    def test_size_letters_pick_the_right_variant(self):
        self.assertEqual(link(fold("ca phe sua size M ban duoc bao nhieu"), self.NAMES).name, "Cà phê sữa (M)")

    def test_spellings_of_one_name_are_one_product(self):
        names = ["Tiffy Dey hop 25 vi x 4 vien", "Tiffy Dey hộp 25 vỉ x 4 viên", "TIFFY DEY HỘP 25 VỈ X 4 VIÊN"]
        result = link(fold("tiffy dey hop 25 vi x 4 vien len gia"), names)
        self.assertTrue(result.linked)
        self.assertEqual(result.name, "Tiffy Dey hộp 25 vỉ x 4 viên")
        self.assertEqual(len(result.variants), 3)

    def test_short_names_need_their_number(self):
        names = ["Đá 1x2", "Đá 4x6"]
        self.assertIsNone(link(fold("bao nhiêu đơn đã giao 2 đợt"), names).name)
        self.assertEqual(link(fold("đá 1x2 bán được mấy khối"), names).name, "Đá 1x2")

    def test_ties_are_ambiguous_not_guessed(self):
        result = link(fold("ca phe sua ban duoc bao nhieu ly"), self.NAMES)
        self.assertFalse(result.linked)
        result = link(fold("doanh thu thang 3"), self.NAMES)
        self.assertIsNone(result.name)


if __name__ == "__main__":
    unittest.main()
