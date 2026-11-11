"""wild_noise.py: keystroke slips keep numbers and names; a rewrite must keep them too."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_generation import wild_noise as wn  # noqa: E402


class TestSlips(unittest.TestCase):
    def test_telex_keys(self):
        self.assertEqual(wn.telex("được"), "dduwowcj")
        self.assertEqual(wn.telex("tiền"), "tieenf")
        self.assertEqual(wn.telex("tháng"), "thangs")
        self.assertEqual(wn.telex("Đơn"), "Ddown")

    def test_other_tone_changes_only_the_tone(self):
        rng = random.Random(0)
        for _ in range(20):
            slipped = wn.other_tone("bán", rng)
            self.assertNotEqual(slipped, "bán")
            self.assertEqual(wn.fold(slipped), "ban")
        self.assertEqual(wn.other_tone("thu", rng), "thu")

    def test_keys_keep_numbers_and_rare_words(self):
        common = frozenset({"doanh", "thu", "tháng", "bao", "nhiêu", "của"})
        question = "Doanh thu tháng 5/2026 của Trà vải (M) là bao nhiêu?"
        for seed in range(50):
            text, kinds = wn.keys(question, random.Random(seed), common)
            self.assertEqual(wn.numbers(text), wn.numbers(question))
            self.assertIn("(M)", text.upper())
            self.assertIn("tra vai", wn.fold(text))

    def test_letter_by_a_number_is_kept(self):
        common = frozenset({"t", "doanh", "thu"})
        for seed in range(30):
            text, _ = wn.keys("doanh thu T9/2025", random.Random(seed), common)
            self.assertIn("9/2025", text)
            self.assertTrue(text.lower().endswith("t9/2025"))


class TestKeepsMeaning(unittest.TestCase):
    ORIGINAL = "Tháng 5/2026 doanh thu của Trà vải (M) là bao nhiêu?"

    def test_a_texted_rewrite_passes(self):
        self.assertTrue(wn.keeps_meaning(self.ORIGINAL, "t5/26 dthu tra vai (M) dc bn vay"))

    def test_a_changed_number_or_lost_name_fails(self):
        self.assertFalse(wn.keeps_meaning(self.ORIGINAL, "t6/26 dthu tra vai (M) dc bn vay"))
        self.assertFalse(wn.keeps_meaning(self.ORIGINAL, "t5/26 dthu tra dao dc bn vay"))
        self.assertFalse(wn.keeps_meaning(self.ORIGINAL, self.ORIGINAL))


if __name__ == "__main__":
    unittest.main()
