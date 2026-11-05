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
        for text in ["lưới B40 mạ kẽm khổ 1.5m", "nhân viên NV005"]:
            with self.subTest(text=text):
                self.assertEqual(n(text).text, text)
        # money shorthand is spelled out, not "corrected" as a typo
        self.assertEqual(n("đạt từ 3tr7 trở lên").text, "đạt từ 3.700.000 đồng trở lên")
        self.assertEqual(n("bán 119k").text, "bán 119.000 đồng")
        self.assertEqual(n("bit tet bo", protected={"bit", "tet"}).text, "bit tet bo")
        self.assertEqual(n("bit tet bo").text, "biết tet bo")

    def test_fold(self):
        self.assertEqual(fold("Đơn HÀNG"), "don hang")

    def test_conversational_and_collocation_de_noiser(self):
        self.assertEqual(n("alo shop ơi cho mình hỏi doanh thu tháng 5 là bao nhiêu z shop?").text,
                         "doanh thu tháng 5 là bao nhiêu?")
        self.assertEqual(n("ad ơi xem giúp em mặt hàng nào bán chạy nhất nha ad").text,
                         "mặt hàng nào bán chạy nhất?")
        self.assertEqual(n("doan thu thang 5 la bn").text, "doanh thu tháng 5 la bao nhiêu")
        self.assertEqual(n("doan thu thang 5 la bn").folded, "doanh thu thang 5 la bao nhieu")
        self.assertEqual(n("san phan ban chay nhat").text, "sản phẩm ban chay nhat")
        self.assertEqual(n("san phan ban chay nhat").folded, "san pham ban chay nhat")
        self.assertEqual(n("khach han mua nhieu nhat").text, "khách hàng mua nhieu nhat")
        self.assertEqual(n("khach han mua nhieu nhat").folded, "khach hang mua nhieu nhat")
        self.assertEqual(n("don han trong ngay").text, "đơn hàng trong ngay")
        self.assertEqual(n("don han trong ngay").folded, "don hang trong ngay")
        self.assertEqual(n("trung bin moi don").text, "trung bình moi don")
        self.assertEqual(n("trung bin moi don").folded, "trung binh moi don")
        self.assertEqual(n("thang vua qua dthu the nao").text, "tháng trước doanh thu the nao")
        self.assertEqual(n("thang vua qua dthu the nao").folded, "thang truoc doanh thu the nao")
        self.assertEqual(n("thang 5 ca kiem duoc bao nhieu z").folded, "thang 5 doanh thu bao nhieu vay")
        self.assertEqual(n("co may don bi bom hang").folded, "co may don bi huy")
        self.assertEqual(n("top mon ban dat nhu tom tuoi").folded, "top mon ban chay nhat")
        self.assertEqual(n("nhung mat hang dap chieu").folded, "nhung mat hang e")
        self.assertEqual(n("khach ruot thang nay mua bnhiu").folded, "khach than thiet thang nay mua bao nhieu")
        self.assertEqual(n("thang 3 hut 3 cu tien hang").folded, "thang 3 hut 3 trieu dong tien hang")
        self.assertEqual(n("bán 2 củ sạc nhanh").text, "bán 2 củ sạc nhanh")
        self.assertNotIn("trieu dong", n("ban 2 cu sac nhanh").folded)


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


class MoneyShorthandTests(unittest.TestCase):
    def test_scales_become_dong(self):
        from demo_lab.question.normalizer import money_shorthand
        cases = {"đơn từ 3tr7 trở lên": "đơn từ 3.700.000 đồng trở lên", "từ 100k trở lên": "từ 100.000 đồng trở lên",
                 "1tr250": "1.250.000 đồng", "50k5 mỗi ly": "50.500 đồng mỗi ly", "1,8 triệu": "1.800.000 đồng",
                 "trên 1.5tr": "trên 1.500.000 đồng", "200 nghìn": "200.000 đồng", "10k/ly": "10.000 đồng/ly"}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(money_shorthand(text), expected)

    def test_units_and_names_untouched(self):
        from demo_lab.question.normalizer import money_shorthand
        for text in ["5kg gạo", "Coca 330ml", "Sữa Friso Gold số 4 850g", "tháng 3/2026", "bán 2 củ sạc",
                     "giá 1.200đ lên 1.300đ", "th3 tr", "Tháng 4/2026 tỉ lệ huỷ", "Enterogermina 2 tỷ/5ml",
                     "tháng 3/2026 tr", "3 tỷ", "2 k"]:
            with self.subTest(text=text):
                self.assertEqual(money_shorthand(text), text)


class TimeAndOrderWordTests(unittest.TestCase):
    def test_unmarked_time_words_and_order(self):
        from demo_lab.question.normalizer import normalize_question
        self.assertTrue(normalize_question("Thang ni quan ban duoc may ly size L?").text.startswith("tháng này"))
        self.assertTrue(normalize_question("tuan truoc ban bao nhieu").text.startswith("tuần truoc"))
        self.assertIn("bao nhiêu đơn", normalize_question("Quý 4 năm 2025 tiệm chốt được bao nhiêu o đờ hả?").text)
        self.assertEqual(normalize_question("o do co may cai").text.split()[:2], ["o", "do"])  # "ở đó"


if __name__ == "__main__":
    unittest.main()
