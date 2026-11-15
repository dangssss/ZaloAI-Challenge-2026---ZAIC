"""The context speller mends unread words by their neighbours and leaves clean questions alone."""

import os
import unittest

from datamate.question import context_speller
from datamate.question.normalizer import normalize_question


SHOP = frozenset({"tra", "vai", "ca", "phe", "sua", "vitamin", "c", "phi", "ship"})  # words of a shop's data


def mended(question: str, protected=SHOP) -> str:
    return normalize_question(question, protected=protected).text


@unittest.skipUnless(context_speller.BIGRAMS_PATH.is_file(), "question_bigrams.json not built")
class TestContextSpeller(unittest.TestCase):
    def test_a_slip_read_by_its_neighbours(self):
        self.assertIn("tháng 9 năm 2025", mended("tổng doanh thu táhng 9 năm 2025 là bao nhiêu"))
        self.assertIn("tổng doanh thu", mended("tổny doanh thu tháng 9 năm 2025 là bao nhiêu"))
        self.assertIn("hom qua", mended("coi gium doanh thu hom ua"))

    def test_the_rules_mend_is_weighed_again(self):
        # one edit from both "trong" and "trung": "bình" decides
        self.assertIn("trung bình", mended("cho hỏi trkng bình mỗi đơn tháng 3/2026 mang về bao nhiêu doanh thu?"))

    def test_a_rare_real_word_is_not_swapped_by_the_word_model(self):
        self.assertIn("bịch", mended("Bỉm size XL tháng 3/2026 cộng tất cả hãng bán ra bao nhiêu bịch?"))

    def test_a_real_word_read_by_a_neighbour_that_calls_for_another(self):
        self.assertIn("hoạt chất", mended("Doanh thu thuốc hạt chất Vitamin C tháng này là bao nhiêu?"))
        self.assertIn("hoat chất paracetamol", mended("thang 4/2025 cac thuoc co hoat hat paracetamol ban duoc bao nhieu tien"))
        self.assertIn("bi huỷ", mended("tháng 8/2025 co nhap luong don bi huynh la bao nhieu phan tram"))
        self.assertIn("lai gộp", mended("Cho hỏi tháng 3/2025 cửa hàng lã gộp bao nhiêu tiền?"))
        self.assertIn("phần trăm", mended("tháng này tỉ lệ đơn huỷ là bao nhiêu phần tăm"))

    def test_a_real_word_beside_words_it_goes_with_is_left(self):
        for question in ("ngày 25/05/2026 cửa hàng bán khô mực nướng với đơn giá bao nhiêu một con vậy?",
                         "trong tháng 4/2025, bia tiger lon nhập vào giá bình quân một thùng là bao nhiêu?",
                         "tôi biết lời gộp tháng 9 nam 2025",
                         "Có bao nhiêu khách đang còn thiếu tiền cửa hàng tính tới hết ngày 12/04/2025 nhỉ?",
                         "đếm giúp tôi số mặt hàng không bán được lần nào trong 7 ngày gần nhất",
                         "Hôm qua tổng cộng bán được bao nhiêu nồi?"):
            self.assertEqual(mended(question), normalize_question(question, SHOP, context=False).text, question)

    def test_a_mend_no_neighbour_vouches_for_is_left(self):
        self.assertIn("Phí ship", mended("Phí ship thu được tháng 3/2026 cộng lại bao nhiêu?", protected={"x"}))

    def test_marks_no_question_uses(self):
        self.assertIn("tháng 3/2025", mended("Cho hỏi thạng 3/2025 cửa hàng lãi gộp bao nhiêu tiền?"))
        self.assertIn("quý 1 năm 2025", mended("coi giùm trong quỷ 1 năm 2025, doanh thu được bao nhiêu tiền"))
        self.assertIn("quý 1", mended("Số đơn huỷ quý 1 năm 2025 là bao nhiêu?"))

    def test_words_typed_as_one(self):
        self.assertIn("bán tại quầy", mended("doanh thu các đơn bántại quầy tháng 1/2026 là bao nhiêu?"))

    def test_a_real_word_typed_with_marks_is_left(self):
        # trait words are rare in shop questions, yet real: never "mended" into a common word
        for trait in ("tận tình", "vui vẻ", "nhiệt tình", "xinh gái", "hào phóng", "dễ thương"):
            question = f"Khách nào {trait} nhất tháng 3/2026?"
            self.assertIn(trait, mended(question), question)

    def test_a_slip_in_a_name_read_by_the_names_other_words(self):
        from datamate.question.normalizer import ShopWords, fold_tokens
        shop = ShopWords()
        pairs = set()
        for name in ("Bia Tiger 330ml", "Bia Heineken 330ml", "Smecta hộp 30 gói", "Phosphalugel hộp 26 gói",
                     "Dây điện Cadivi CV 1.5 cuộn 100m", "Ba chỉ chiên cháy cạnh", "Phí ship"):
            tokens = ["<n>" if any(c.isdigit() for c in t) else t for t in fold_tokens(name)]
            shop.update(fold_tokens(name))
            pairs.update(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
        shop.pairs = frozenset(pairs)
        self.assertIn("Bia Tiger 330ml", mended("Tiền bán Bia Tgier 330ml tháng 3/2025 là bao nhiêu?", shop))
        self.assertIn("Smecta hộp", mended("Giá nhập bình quân một hộp Smecat hộp 30 gói tháng 5/2025?", shop))
        self.assertIn("Cadivi CV", mended("tháng 3/2025 bán Dây điện Caidvi CV 1.5 cuộn 100m được bao nhiêu tiền?", shop))
        self.assertIn("chiên chay cạnh", mended("tháng 1/2025 bán ra bao nhiêu đĩa Ba chỉ chiên cxháy cạnh?", shop))
        for clean in ("Tiền bán Bia Tiger 330ml tháng 3/2025 là bao nhiêu?", "Phí ship thu được tháng 3/2026 cộng lại bao nhiêu?"):
            self.assertEqual(mended(clean, shop), normalize_question(clean, shop, context=False).text)

    def test_too_short_to_tell_stays_unknown(self):
        read = normalize_question("So don hny la bao nhieu?", protected=SHOP)
        self.assertIn("hny", read.text)
        self.assertIn("hny", read.unknown)

    def test_clean_questions_are_left_alone(self):
        for question in ("Doanh thu tháng 5/2026 của Trà vải (M) là bao nhiêu?",
                         "Tháng này cửa hàng bán được bao nhiêu ly cà phê sữa?",
                         "Top 3 khách hàng mua nhiều tiền nhất tháng 3/2026 là ai?",
                         "Tỉ lệ đơn huỷ tháng 6/2025 là bao nhiêu %?"):
            self.assertEqual(mended(question), normalize_question(question, SHOP, context=False).text, question)

    def test_shop_words_are_never_changed(self):
        self.assertIn("xant", mended("lo dau gio xant con bao nhieu chai", protected={"xant"}))
        self.assertIn("Phí ship", mended("Phí ship thu được tháng 3/2026 cộng lại bao nhiêu?"))

    def test_without_the_shop_nothing_is_mended(self):
        self.assertIn("táhng", normalize_question("tổng doanh thu táhng 9 năm 2025 là bao nhiêu").text)

    def test_switched_off(self):
        os.environ["DATAMATE_CONTEXT_SPELL"] = "0"
        try:
            self.assertIn("táhng", mended("tổng doanh thu táhng 9 năm 2025 là bao nhiêu"))
        finally:
            del os.environ["DATAMATE_CONTEXT_SPELL"]


class TestDistance(unittest.TestCase):
    def test_damerau(self):
        self.assertEqual(context_speller._distance("tahng", "thang"), 1)
        self.assertEqual(context_speller._distance("trkng", "trung"), 1)
        self.assertEqual(context_speller._distance("ua", "qua"), 1)
        self.assertEqual(context_speller._distance("hny", "nay"), 2)


if __name__ == "__main__":
    unittest.main()
