"""Unit tests for MicroCanonicalizer integration and fallback."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from datamate.llm.canonicalizer import MicroCanonicalizer, get_canonicalizer
from datamate.solvers.planner import LabPlanner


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
        from datamate.llm.canonicalizer import faithful
        self.assertTrue(faithful("ban duoc bao nhieu tiềng thang 3", "Bán được bao nhiêu tiền tháng 3?"))
        self.assertTrue(faithful("thang nay tong gia tri cac phieu nhap hang la baoo nhiu",
                                 "Tháng này tổng giá trị các phiếu nhập hàng là bao nhiêu?"))
        # a dropped filter, a changed month, an added filter: another question
        self.assertFalse(faithful("doanh thu tháng 5 nhóm cà phê", "Doanh thu tháng 5 là bao nhiêu?"))
        self.assertFalse(faithful("doanh thu tháng 5", "Doanh thu tháng 6 là bao nhiêu?"))
        self.assertFalse(faithful("doanh thu tháng 5", "Doanh thu nhóm cà phê tháng 5 là bao nhiêu?"))

    def test_restored_marks_keep_every_letter(self):
        from datamate.llm.canonicalizer import faithful
        self.assertTrue(faithful("Thang bay co may dh huy?", "Tháng bảy có mấy đh huỷ?"))
        self.assertTrue(faithful("cho hỏi thang muoi hai co may dh huy vay?", "Tháng mười hai có mấy đh huỷ vậy?"))
        self.assertTrue(faithful("30 ngày gần nhất có tổng cộng nhiu đơng?", "30 ngày gần nhất có tổng cộng bao nhiêu đơn?"))
        self.assertTrue(faithful("khach cao thuu hanh ghi no them", "khach cao thu hanh ghi no them"))
        # an invented word, a dropped word, a month word changed, a negation dropped
        self.assertFalse(faithful("nha thuoc ban hang hem ke don", "nhà thuốc bán hàng hải sản"))
        self.assertFalse(faithful("doanh thu thang truoc", "doanh thu trước"))
        self.assertFalse(faithful("thang ba co may don huy", "tháng bảy có mấy đơn huỷ"))
        self.assertFalse(faithful("doanh thu khong ke don", "doanh thu kê đơn"))

    def test_shop_names_keep_their_letters(self):
        from datamate.llm.canonicalizer import faithful
        names = {"banh", "chocopie", "cai", "vo", "thao", "khanh", "noi"}
        self.assertTrue(faithful("Doanh thu cua Banh Chocopie 12 cai", "Doanh thu của Bánh Chocopie 12 cái", names))
        self.assertTrue(faithful("doanh thuu Banh Chocopie", "doanh thu Bánh Chocopie", names))
        # a name's letters changed, a unit read as a particle
        self.assertFalse(faithful("Doanh thu cua Banh Chocopie 12 cai", "Doanh thu của Bánh Chocoie 12 cái", names))
        self.assertFalse(faithful("Vo Thao Khanh ghi no them", "Vò Thấu Khăng ghi nợ thêm", names))
        self.assertFalse(faithful("tat ca ban duoc bn noi z?", "tất cả bán được bao nhiêu nhỉ?", names))
        self.assertTrue(faithful("Doanh thu cua Banh Chocopie", "Doanh thu của Bánh Chocoie"))  # no names given

    def test_prefetch_asks_doubtful_questions_once(self):
        import os
        from unittest import mock
        from datamate.llm import canonicalizer as cz
        asked = []

        def served(url, question, max_new_tokens):
            asked.append(question)
            if "fail" in question:
                raise OSError("timeout")
            return question.upper()

        doubtful_q, clean_q, failing_q = "Thang bay co may dh huy?", "Doanh thu tháng 7 là bao nhiêu?", "thang nay fail bao nhieu don"
        with mock.patch.dict(os.environ, {"DATAMATE_CANON_URL": "http://test/v1"}), \
                mock.patch.object(cz.MicroCanonicalizer, "_request", staticmethod(served)), \
                mock.patch.object(cz, "_REWRITES", {}):
            self.assertEqual(cz.prefetch([doubtful_q, clean_q, doubtful_q, failing_q], workers=4), 1)
            self.assertCountEqual(asked, [doubtful_q, failing_q])  # the clean one is not asked
            canon = cz.MicroCanonicalizer()
            self.assertEqual(canon.canonicalize(doubtful_q), doubtful_q.upper())  # from the cache
            self.assertEqual(asked.count(doubtful_q), 1)
            self.assertEqual(canon.canonicalize(failing_q), failing_q)  # asked again, fails, stands
            self.assertEqual(asked.count(failing_q), 2)

    def test_entity_masking_and_unmasking(self):
        from datamate.llm.canonicalizer import mask_entities, unmask_entities
        q = "th7/2025 otrivin 0,1% xit mui chai 10ml ban ra dc bn chai vay shop"
        entities = ["Otrivin 0,1% xịt mũi chai 10ml", "Cà phê sữa (M)"]
        masked, mask_map = mask_entities(q, entities)
        self.assertIn("__ENTITY_0__", masked)
        self.assertNotIn("otrivin", masked)
        self.assertEqual(mask_map["__ENTITY_0__"], "Otrivin 0,1% xịt mũi chai 10ml")

        rewritten = "Trong tháng 7/2025, __ENTITY_0__ bán ra được bao nhiêu chai?"
        unmasked = unmask_entities(rewritten, mask_map)
        self.assertEqual(unmasked, "Trong tháng 7/2025, Otrivin 0,1% xịt mũi chai 10ml bán ra được bao nhiêu chai?")

    def test_faithful_clause_reordering(self):
        from datamate.llm.canonicalizer import faithful
        # Temporal clause moved from sentence start to sentence middle
        u = "th5 dthu mon tra vai m dc bnhiu z"
        a = "Doanh thu mặt hàng Trà vải (M) trong tháng 5 là bao nhiêu?"
        self.assertTrue(faithful(u, a))


if __name__ == "__main__":
    unittest.main()
