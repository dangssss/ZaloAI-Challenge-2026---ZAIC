import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datamate.guard.p0_confidence import Confidence, features  # noqa: E402


class P0ConfidenceTests(unittest.TestCase):
    VOCAB = MET = {"doanh", "thu", "thang", "la", "bao", "nhieu"}

    def _signs(self, question, changes=(), unknown=(), reason="§1 doanh thu", precision=0.99, normalized=None):
        return features(question, normalized or question, changes, unknown, reason, "number", precision, 40, True,
                        self.VOCAB, self.MET.__contains__)

    def test_signs_of_a_clean_and_a_mangled_question(self):
        clean = self._signs("Doanh thu tháng 3/2026 là bao nhiêu?")
        self.assertEqual((clean["unknown"], clean["slips"], clean["oov_share"], clean["unmarked"]), (0, 0, 0, 0))
        mangled = self._signs("doanh thuu thnag 3/2026 la bao nhieu", changes=["typo", "context"], unknown=["thnag"],
                              reason="planner E5. Total Revenue [canonicalized over §1 doanh thu]")
        self.assertEqual((mangled["unknown"], mangled["slips"], mangled["guesses"]), (1, 1, 1))
        self.assertEqual((mangled["unmarked"], mangled["canon"], mangled["canon_over"], mangled["planner"]), (1, 1, 1, 1))
        self.assertGreater(mangled["oov_share"], 0)
        self.assertEqual(mangled["type_number"], 1)

    def test_words_the_solver_never_met(self):
        import math
        self.assertEqual(self._signs("Doanh thu tháng 3/2026 là bao nhiêu?")["novel"], 0)
        # a total-sales solver asked for the average per order, per staff member
        skipped = self._signs("Doanh thu trung bình mỗi đơn tháng 3/2026 là bao nhiêu?")
        self.assertEqual(skipped["novel"], math.log1p(4))  # trung, binh, moi, don
        self.assertEqual(skipped["novel_question_words"], 0)  # none of them in this test's question vocabulary

    def test_the_threshold_decides_a_doubt(self):
        model = Confidence(["unknown"], [0.0], [1.0], [-2.0], 3.0, 0.8)
        self.assertFalse(model.doubts({"unknown": 0}))  # p = 0.95
        self.assertTrue(model.doubts({"unknown": 1}))   # p = 0.73
        self.assertAlmostEqual(model.probability({}), 0.9526, places=4)  # a missing sign sits at the mean


if __name__ == "__main__":
    unittest.main()
