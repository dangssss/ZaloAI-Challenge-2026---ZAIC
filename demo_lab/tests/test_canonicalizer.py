"""Unit tests for MicroCanonicalizer integration and fallback."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from demo_lab.llm.canonicalizer import MicroCanonicalizer, get_canonicalizer
from demo_lab.p0.planner import LabPlanner


class TestCanonicalizer(unittest.TestCase):
    def test_singleton_getter(self):
        c1 = get_canonicalizer()
        c2 = get_canonicalizer()
        self.assertIs(c1, c2)

    def test_short_query_skips_canonicalization(self):
        c = MicroCanonicalizer()
        # Queries under 4 characters are returned as-is without loading model
        self.assertEqual(c.canonicalize("abc"), "abc")
        self.assertEqual(c.canonicalize(""), "")

    @patch.object(MicroCanonicalizer, "_load", return_value=True)
    def test_canonicalize_mocked(self, mock_load):
        c = MicroCanonicalizer()
        c._tokenizer = MagicMock()
        c._model = MagicMock()
        c._device = "cpu"
        
        # Mock generate
        c._tokenizer.apply_chat_template.return_value = "mock prompt"
        mock_batch = MagicMock()
        mock_batch.to.return_value = {"input_ids": MagicMock(shape=(1, 5))}
        c._tokenizer.return_value = mock_batch
        c._model.generate.return_value = [[1, 2, 3, 4, 5, 6, 7]]
        c._tokenizer.decode.return_value = "Doanh thu mặt hàng Trà vải (M) trong tháng 5 là bao nhiêu?"
        
        res = c.canonicalize("th5 dthu mon tra vai m dc bnhiu z")
        self.assertEqual(res, "Doanh thu mặt hàng Trà vải (M) trong tháng 5 là bao nhiêu?")

    def test_planner_micro_canonicalizer_flag(self):
        planner = LabPlanner(use_micro_canonicalizer=True)
        self.assertTrue(planner.use_micro_canonicalizer)

        planner_off = LabPlanner(use_micro_canonicalizer=False)
        self.assertFalse(planner_off.use_micro_canonicalizer)

    def test_a_rewrite_may_only_mend_spellings(self):
        from demo_lab.llm.canonicalizer import faithful
        self.assertTrue(faithful("ban duoc bao nhieu tiềng thang 3", "Bán được bao nhiêu tiền tháng 3?"))
        self.assertTrue(faithful("thang nay tong gia tri cac phieu nhap hang la baoo nhiu",
                                 "Tháng này tổng giá trị các phiếu nhập hàng là bao nhiêu?"))
        # a dropped filter, a changed month, an added filter: another question
        self.assertFalse(faithful("doanh thu tháng 5 nhóm cà phê", "Doanh thu tháng 5 là bao nhiêu?"))
        self.assertFalse(faithful("doanh thu tháng 5", "Doanh thu tháng 6 là bao nhiêu?"))
        self.assertFalse(faithful("doanh thu tháng 5", "Doanh thu nhóm cà phê tháng 5 là bao nhiêu?"))


if __name__ == "__main__":
    unittest.main()
