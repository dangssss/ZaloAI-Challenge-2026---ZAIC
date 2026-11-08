"""guard/criterion.py: a ranking's criterion that nothing in the books measures."""

import unittest

from demo_lab.guard.criterion import criterion, unmeasured


class CriterionTests(unittest.TestCase):
    def test_a_trait_is_unmeasured_whatever_the_word(self):
        for question, trait in (("Khách trung thực nhất tháng 10/2025 là ai?", "trung thuc"),
                                ("Trong các khách hàng, ai khó tính nhất?", "kho tinh"),
                                ("top 3 nhan vien nghiem tuc nhat nam nay", "nghiem tuc"),
                                ("Ai là người lành nghề nhất trong số nhân viên?", "lanh nghe"),
                                ("Món nào sang nhất?", "sang"),
                                ("Khách điềm đạm nhất tháng 4/2026 là ai?", "diem dam")):
            self.assertEqual(unmeasured(question), trait, question)

    def test_a_measure_anywhere_in_the_question_is_measured(self):
        for question in ("Khách nào mua nhiều tiền nhất tháng 10?", "món nào bán chạy nhất tháng này",
                         "nhân viên nào có doanh thu cao nhất", "Khách sộp nhất T11/2025 là ai?",
                         "khách trung thành nhất tháng 7 là ai", "nhân viên chăm chỉ nhất tháng 5",
                         "ngày nào đông khách nhất", "nhà cung cấp nào được nhập nhiều tiền nhất",
                         "Bao nhiêu khách mua ít nhất 11 đơn trong tháng 10 năm 2025?"):
            self.assertIsNone(unmeasured(question), question)

    def test_a_time_slot_ranking_counts_what_happened_in_it(self):
        self.assertIsNone(unmeasured("tháng 7/2025 khách đông nhất vào mấy giờ?"))

    def test_words_with_an_unmeasurable_reading_count_only_in_pairs(self):
        # "kho" (stock) / "khó", "trung" (trung bình) / "trung thực", "số" (số đơn) / "trong số"
        self.assertIsNotNone(unmeasured("khách khó tính nhất"))
        self.assertIsNone(unmeasured("mặt hàng nào tồn kho nhiều nhất"))
        self.assertIsNone(unmeasured("món nào có giá trung bình cao nhất"))

    def test_only_rankings_have_a_criterion(self):
        self.assertIsNone(criterion("doanh thu tháng 5 là bao nhiêu"))
        self.assertIsNone(unmeasured("khách thân thiện là ai"))
        self.assertEqual(criterion("Ai là khách hàng thân thiện nhất?"), ["than", "thien"])


class WithheldTests(unittest.TestCase):
    """Pipeline._criterion: no value for an unmeasured ranking; unanswerable with a second voice."""

    def _check(self, final, p0_type="string", llm_type="string", question="Khách trung thực nhất tháng 5 là ai?"):
        from types import SimpleNamespace
        from demo_lab.pipeline import Pipeline
        trace = SimpleNamespace(normalized=question, p0={"type": p0_type}, llm={"raw": {"answer_type": llm_type}},
                                final_branch="llm", extra={})
        return Pipeline._criterion(object.__new__(Pipeline), {"id": "q"}, final, trace), trace.final_branch

    def test_a_value_ranked_by_a_trait_is_withheld(self):
        final, branch = self._check({"id": "q", "type": "string", "answer": "Lan"})
        self.assertEqual((final["type"], branch), ("abstain", "criterion_withheld"))

    def test_a_second_voice_makes_it_unanswerable(self):
        for p0_type, llm_type in (("unanswerable", "string"), ("abstain", "unanswerable")):
            final, branch = self._check({"id": "q", "type": "abstain"}, p0_type, llm_type)
            self.assertEqual((final["type"], branch), ("unanswerable", "criterion_unanswerable"))

    def test_a_measured_ranking_is_left_alone(self):
        answer = {"id": "q", "type": "string", "answer": "Lan"}
        final, branch = self._check(answer, question="Khách nào mua nhiều tiền nhất tháng 5?")
        self.assertEqual((final, branch), (answer, "llm"))


if __name__ == "__main__":
    unittest.main()
