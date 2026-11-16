"""Question normalisation and product linking on real question shapes."""

import unittest

from datamate.question.entity_linker import link
from datamate.question.normalizer import fold, normalize_question, telex_decode

VOCAB = {"hang": 900, "nhap": 120, "tien": 800, "doanh": 700, "thu": 900, "nhieu": 400, "don": 1000,
         "ngay": 900, "nao": 300, "cuoi": 50, "may": 300, "duoc": 700, "tong": 400, "binh": 300,
         "khong": 200, "hom": 300, "nay": 400, "thang": 900, "het": 300, "bao": 900}


def n(text, protected=()):
    return normalize_question(text, protected=protected, vocab=VOCAB)


class NormalizerTests(unittest.TestCase):
    def test_month_shorthand(self):
        self.assertEqual(n("Tiền hàng nhập th này hết bnhiu?").text, "Tiền hàng nhập tháng này hết bao nhiêu?")
        self.assertTrue(n("th3/2026 shop").text.startswith("tháng 3/2026"))
        self.assertTrue(n("thang5/2026 shop").text.startswith("tháng 5/2026"))
        self.assertTrue(n("tháng5/2026 shop").text.startswith("tháng 5/2026"))
        self.assertTrue(n("thg5/2026 shop").text.startswith("tháng 5/2026"))
        self.assertTrue(n("dthuthang5 la bn").text.startswith("doanh thu tháng 5"))
        self.assertTrue(n("T5/2025 trung bình").text.startswith("tháng 5/2025"))
        self.assertEqual(n("doanh thu T5 tuần này").text, "doanh thu T5 tuần này")  # T5 alone may be thứ Năm

    def test_a_letter_dropped_from_don_hang(self):
        self.assertIn("đơn hang", n("khach nao mua nhieu dn hang nhat").text)
        self.assertIn("dn ", n("dn nay ban gi").text)  # "dn" alone is not "đơn"

    def test_teencode_and_abbreviations(self):
        result = n("tíh đến hết ngày 3/4/2026, kòn mấy khách nợ bnhiu đh z")
        self.assertEqual(result.text, "tính đến hết ngày 3/4/2026, còn mấy khách nợ bao nhiêu đơn hàng vậy")
        self.assertEqual(n("6/2025 món mô lời nhiều nhất rứa?").text, "6/2025 món nào lời nhiều nhất vậy?")
        # Retail & financial abbreviations: bquan (bình quân, not quán), ln, gvon, tonkho, conno
        self.assertIn("bình quân", n("gia nhap bquan 1 hop banh croissant la bn").text)
        self.assertNotIn("quán", n("gia nhap bquan 1 hop banh croissant la bn").text)
        self.assertIn("lợi nhuận", n("ln th5 la bn").text)
        self.assertIn("giá vốn", n("gvon th5 la bn").text)
        self.assertIn("tồn kho", n("tonkho th5 la bn").text)
        self.assertIn("còn nợ", n("conno th5 la bn").text)
        # "bao nhỉ" is "bao nhiêu"; "nhỉ" ending a question stays
        self.assertEqual(n("shop bán sinh tố bơ giá bao nhỉ một ly?").text, "shop bán sinh tố bơ giá bao nhiêu một ly?")
        self.assertEqual(n("doanh thu hôm nay cao nhỉ").text, "doanh thu hôm nay cao nhỉ")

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
        names = ["Panadol Extra hop 15 vi x 12 vien", "Panadol Extra hộp 15 vỉ x 12 viên", "PANADOL EXTRA HỘP 15 VỈ X 12 VIÊN"]
        result = link(fold("panadol extra hop 15 vi x 12 vien ban may hop"), names)
        self.assertTrue(result.linked)
        self.assertEqual(result.name, "Panadol Extra hộp 15 vỉ x 12 viên")
        self.assertEqual(len(result.variants), 3)

    def test_short_names_need_their_number(self):
        names = ["Đá 1x2", "Đá 4x6"]
        self.assertIsNone(link(fold("bao nhiêu đơn đã giao 2 đợt"), names).name)
        self.assertEqual(link(fold("đá 1x2 bán được mấy khối"), names).name, "Đá 1x2")

    def test_ties_are_ambiguous_not_guessed(self):
        result = link(fold("tuan nay ca phe sua duoc may ly"), self.NAMES)
        self.assertFalse(result.linked)
        result = link(fold("doanh thu thang 3"), self.NAMES)
        self.assertIsNone(result.name)


class MoneyShorthandTests(unittest.TestCase):
    def test_scales_become_dong(self):
        from datamate.question.normalizer import money_shorthand
        cases = {"đơn từ 3tr7 trở lên": "đơn từ 3.700.000 đồng trở lên", "từ 100k trở lên": "từ 100.000 đồng trở lên",
                 "1tr250": "1.250.000 đồng", "50k5 mỗi ly": "50.500 đồng mỗi ly", "1,8 triệu": "1.800.000 đồng",
                 "trên 1.5tr": "trên 1.500.000 đồng", "200 nghìn": "200.000 đồng", "10k/ly": "10.000 đồng/ly"}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(money_shorthand(text), expected)

    def test_units_and_names_untouched(self):
        from datamate.question.normalizer import money_shorthand
        for text in ["5kg gạo", "Coca 330ml", "Sữa Friso Gold số 4 850g", "tháng 3/2026", "bán 2 củ sạc",
                     "giá 1.200đ lên 1.300đ", "th3 tr", "Tháng 4/2026 tỉ lệ huỷ", "Enterogermina 2 tỷ/5ml",
                     "tháng 3/2026 tr", "3 tỷ", "2 k"]:
            with self.subTest(text=text):
                self.assertEqual(money_shorthand(text), text)


class TimeAndOrderWordTests(unittest.TestCase):
    def test_unmarked_time_words_and_order(self):
        from datamate.question.normalizer import normalize_question
        self.assertTrue(normalize_question("Thang ni tiem ban may ly tra sua?").text.startswith("tháng này"))
        self.assertTrue(normalize_question("tuan truoc ban bao nhieu").text.startswith("tuần truoc"))
        self.assertIn("mấy đơn", normalize_question("Quý 2 năm 2026 shop lên được mấy o đờ vậy?").text)
        self.assertEqual(normalize_question("o do co may cai").text.split()[:2], ["o", "do"])  # "ở đó"
        self.assertTrue(normalize_question("Ca th5/2026 tiem thu ve bao nhieu tien").text.startswith("Cả tháng 5"))
        self.assertTrue(normalize_question("ca chiều tháng 8 bán bao nhiêu").text.startswith("ca chiều"))
        self.assertIn("bao nhiêu tiền", normalize_question("Hôm qua quán thu được bao nhiêu tền?").text)
        self.assertTrue(normalize_question("Thang nay den gio dthu tang hay giam").text.startswith("tháng này"))
        self.assertIn("mấy tháng nay", normalize_question("mấy tháng nay bán sao").text)  # lately, not this month
        self.assertIn("có bao nhiêu mặt hàng", normalize_question("có nhiêu mặt hàng không bán được").text)
        self.assertIn("bấy nhiêu", normalize_question("bấy nhiêu thôi").text)

    def test_month_words_and_up_to_now(self):
        from datamate.question.normalizer import normalize_question
        self.assertTrue(normalize_question("Tháng ba quán có bao nhiêu đơn bị huỷ?").text.startswith("Tháng 3 quán"))
        self.assertIn("tháng 12", normalize_question("doanh thu tháng mười hai năm 2025").text)
        self.assertTrue(normalize_question("Đầu năm tới chừ có mấy khách mua?").text.startswith("từ đầu năm đến hôm nay"))
        self.assertTrue(normalize_question("Dau nam den hnay nhap hang het bnhiu?").text.startswith("tu dau nam den hôm nay"))
        self.assertNotIn("từ từ", normalize_question("Từ đầu năm tới hôm nay có mấy đơn huỷ").text.lower())

    def test_spoken_words_for_money_days_and_change(self):
        from datamate.question.normalizer import normalize_question as n
        self.assertIn("bao nhiêu ngày", n("th 3/26 có bao nhiêu bữa tiệm bán được từ 12 củ trở lên?").text)
        self.assertIn("12.000.000 đồng trở lên", n("th 3/26 có bao nhiêu bữa tiệm bán được từ 12 củ trở lên?").text)
        self.assertEqual(n("bán 2 củ sạc").text, "bán 2 củ sạc")  # a charger, not money
        self.assertTrue(n("Tháng năm có mấy đơn huỷ?").text.startswith("Tháng 5"))
        self.assertIn("tháng năm ngoái", n("tháng năm ngoái doanh thu").text)  # not a month
        self.assertIn("doanh thu tăng hay giảm", n("th11/2025 DT lên hay xuống mấy %").text)
        self.assertIn("sop nhat", n("Khach sop nhat thang 4/2026 la ai").text.lower())  # not "shop"
        self.assertTrue(n("Dau nam toi chu ban dc may don ha?").text.startswith("tu dau nam den hom nay"))

    def test_number_words_after_top_and_southern_speech(self):
        from datamate.question.normalizer import normalize_question
        self.assertTrue(normalize_question("Top năm món bán chạy nhất tuần này").text.startswith("Top 5 món"))
        self.assertIn("top năm 2025", normalize_question("món nào top năm 2025").text)  # a year, not five
        self.assertIn("ngày nào", normalize_question("Tháng 7/2025 bữa nào quán đông khách nhứt?").text)
        self.assertIn("đơn COD", normalize_question("tiền các đơn xi ô đi trong tuần này").text)
        self.assertIn("nhập hàng", normalize_question("Tháng 2/2026 tiệm cất hàng tốn bao nhiêu?").text)
        self.assertIn("tiệm nhập hàng tốn", normalize_question("Tháng 9/2025 tiệm đánh hàng về tốn bao nhiêu?").text)
        self.assertIn("ngày nào", normalize_question("T3/2026 ngàynào bán nhiều đơn nhất?").text)
        self.assertIn("bình quân mỗi đơn", normalize_question("Tháng trc dthu bq mỗi đơn bnhiu?").text)
        self.assertIn("danh sách hàng", normalize_question("danh sách hàng tháng 3").text)

    def test_spelling_by_sound(self):
        self.assertIn("có nhiều máy bảo hành nhất", normalize_question("hãng nào kó nhìu máy bảo hành nhứt").text)
        self.assertIn("bán bao nhiêu cái", normalize_question("bán bao nhìu cái").text)
        self.assertIn("bình quân 1 đơn", normalize_question("Bìn quân 1 đơn tuần rồi được mấy tiền?").text)
        self.assertIn("voucher giảm", normalize_question("Tuần này vâu chơ giảm hết bao nhiêu?").text)

    def test_marked_word_with_a_letter_too_many(self):
        self.assertEqual(n("Số đơnn thángg 4 năm 2026 là bao nhiêuu?").text, "Số đơn tháng 4 năm 2026 là bao nhiêu?")
        self.assertEqual(n("mặt hàngg nào").text, "mặt hàng nào")
        # no doubled letter to drop: the word rules leave it, and say so ...
        self.assertIn("thángzx", normalize_question("thángzx này", context=False).unknown)
        # ... then its neighbours read it as "tháng" (two keys too many)
        self.assertEqual(n("thángzx này", protected={"x"}).text, "tháng này")
        self.assertEqual(n("Phởo ngon", protected={"phoo"}).text, "Phởo ngon")  # a shop's own name is kept

    def test_two_digit_year_after_a_month(self):
        self.assertTrue(n("th 5/25 hàng nào bán chạy nhất").text.startswith("tháng 5/2025 "))
        self.assertTrue(n("T12/26 doanh thu").text.startswith("tháng 12/2026 "))
        self.assertEqual(n("ngày 5/12/25 bán").text, "ngày 5/12/25 bán")  # a full date stays

    def test_chat_opening_ends_at_a_word_bound(self):
        self.assertEqual(n("Cho minh hoi hom nay cua hang co bao nhieu don?").text, "hom nay cua hang co bao nhieu don?")
        self.assertTrue(n("xem giups tỉ lệ huỷ đơn").text.startswith("tỉ lệ"))
        self.assertEqual(n("Cho mình hỏi doanh thu").text, "doanh thu")

    def test_lone_nhieu_after_a_slipped_bao(self):
        self.assertEqual(n("còn baoo nhiêu cái").text, "còn bao nhiêu cái")

    def test_slang_keeps_the_words_around_it(self):
        self.assertIn("2 mat hang bán chạy nhất", n("2 mat hang hot nhat tuan nay").text)
        self.assertNotIn("huỷ", n("ban duoc may cai May bom nuoc thang 6").text)
        self.assertNotIn("huỷ", n("thuoc dau bung ban duoc bao nhieu hop").text)
        self.assertIn("đơn bị huỷ", n("thang nay co bao nhieu don bi bom").text)


if __name__ == "__main__":
    unittest.main()
