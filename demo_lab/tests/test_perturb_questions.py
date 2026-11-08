"""Question rewrites keep the meaning: numbers, dates, names and the month itself stay."""

import random
import re
import unittest

from demo_lab.question.normalizer import fold
from demo_lab.scripts.perturb_questions import (MARK, filler, month_style, no_marks, short_forms, typo,
                                                variants)


def rng():
    return random.Random(7)


class PerturbTests(unittest.TestCase):
    def test_no_marks(self):
        self.assertEqual(no_marks("Đơn hàng tháng 9/2025 bao nhiêu?", rng()), "Don hang thang 9/2025 bao nhieu?")

    def test_short_forms_keep_numbers_and_names(self):
        text = short_forms("Doanh thu tháng 9/2025 của Bia Tiger với Bia 333 được bao nhiêu?", rng())
        self.assertNotIn("bao nhiêu", text)
        self.assertNotIn("Doanh thu", text)
        self.assertIn("vs", text)
        self.assertIn("9/2025", text)
        self.assertIn("Bia Tiger", text)
        self.assertIn("Bia 333", text)

    def test_short_form_of_khong_only_at_the_end(self):
        self.assertTrue(short_forms("Tháng sau có cao hơn không?", rng()).endswith(("ko?", "k?")))
        self.assertIn("không bán", short_forms("Món nào không bán được?", rng()))

    def test_filler_keeps_the_question(self):
        for seed in range(10):
            text = filler("Doanh thu tháng 9/2025 bao nhiêu?", random.Random(seed))
            self.assertIn("oanh thu tháng 9/2025 bao nhiêu", text)

    def test_typo_touches_one_common_word(self):
        original = "Kem đánh răng P/S tháng 9/2025 tiền bán bao nhiêu?"
        for seed in range(20):
            text = typo(original, random.Random(seed))
            changed = [(a, b) for a, b in zip(original.split(), text.split()) if a != b]
            self.assertEqual(len(changed), 1, text)
            self.assertIn(changed[0][0].lower(), ("tháng", "tiền", "bán", "bao", "nhiêu?", "nhiêu"))
            self.assertIn("Kem đánh răng P/S", text)
            self.assertIn("9/2025", text)

    def test_typo_without_a_common_word_changes_nothing(self):
        self.assertEqual(typo("Top 3 sp?", rng()), "Top 3 sp?")

    def test_month_style_keeps_the_month(self):
        for seed in range(30):
            text = month_style("Doanh thu tháng 9/2025 với tháng 10 năm 2025?", random.Random(seed))
            folded = fold(text)
            self.assertRegex(folded, r"(?<!\d)9 ?/ ?(2025|25)\b|thang 9 nam 2025")
            self.assertRegex(folded, r"(?<!\d)10 ?/ ?(2025|25)\b|thang 10 nam 2025")
            self.assertNotIn("tháng 9/2025 với tháng 10 năm 2025", text)

    def test_month_style_leaves_full_dates(self):
        self.assertEqual(month_style("Tính đến 11/05/2026 nợ bao nhiêu?", rng()), "Tính đến 11/05/2026 nợ bao nhiêu?")
        self.assertEqual(month_style("đạt 9/2025", random.Random(1)).split()[0], "đạt")

    def test_month_style_leaves_quarters(self):
        for text in ("Doanh thu quý 4/2025 bao nhiêu?", "so don quy 1/2026", "số đơn quys 3/2025"):
            self.assertEqual(month_style(text, rng()), text)

    def test_variants_are_reproducible_and_skip_no_change(self):
        question = {"id": "q_1", "business_id": "biz_1", "question": "Top 3 sp?", "as_of_date": "2026-01-01"}
        first = variants(question, ["no_marks", "typo", "month_style", "filler"])
        self.assertEqual(first, variants(question, ["no_marks", "typo", "month_style", "filler"]))
        kinds = [kind for kind, _ in first]
        self.assertEqual(kinds, ["orig", "filler"])  # nothing to unmark, no common word, no month
        self.assertEqual(first[1][1]["id"], f"q_1{MARK}filler")
        self.assertEqual(first[1][1]["as_of_date"], "2026-01-01")


if __name__ == "__main__":
    unittest.main()
