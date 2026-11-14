"""The temporal engine reads a period through slips in its keywords, and only then."""

import unittest

from datamate.engine_core.temporal import TemporalEngine, month_slips, month_words, period_slips, quarter_slips
from datamate.paths import TRAIN_DIR

AS_OF = "2026-08-14"  # a Friday


class TestPeriodSlips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TemporalEngine(str(TRAIN_DIR / "calendar.csv"))

    def window(self, question):
        scope = self.engine.resolve(question, AS_OF)
        return scope.start_date, scope.end_date

    def test_a_month_and_a_four_digit_year_without_nam(self):
        self.assertEqual(self.window("tháng 5 2025 bán được bao nhiêu"), ("2025-05-01", "2025-05-31"))

    def test_a_slipped_mark_on_the_month_or_quarter_word(self):
        self.assertEqual(self.window("trong thảng 7 năm 2025 cửa hàng bán"), ("2025-07-01", "2025-07-31"))
        self.assertEqual(self.window("trong quỷ 1 năm 2025, doanh thu"), ("2025-01-01", "2025-03-31"))

    def test_a_slipped_word_of_a_period_phrase(self):
        self.assertEqual(self.window("hom na cua hàng ban được bao nhiêu tiền"), (AS_OF, AS_OF))
        self.assertEqual(self.window("So don hny la bao nhieu?"), (AS_OF, AS_OF))
        self.assertEqual(self.window("tuần trớc có bao nhiêu đơn"), ("2026-08-03", "2026-08-09"))

    def test_the_nearest_phrase_and_only_a_shorthand_with_a_letter_dropped_or_swapped(self):
        self.assertEqual(self.window("trong tổngdoanh thu thág này, phần của khách"), ("2026-08-01", AS_OF))
        self.assertEqual(period_slips("qhua dthu duoc bao nhieu"), "hqua dthu duoc bao nhieu")
        self.assertEqual(period_slips("doanh thu hoay nay"), "doanh thu hom nay")
        self.assertEqual(period_slips("cho tui biet dthu buon qua"), "cho tui biet dthu bua qua")
        for folded in ("thuoc co hoay chat nhom phosphat", "so 30 ngay ke tu ngay doi gia voi 30 ggay truoc do",
                       "khach nhom thna theit la may"):
            self.assertEqual(period_slips(folded), folded)

    def test_a_slipped_month_word_before_a_month_and_a_year(self):
        self.assertEqual(self.window("doanh thu ngày nao cao nhất trong thán 7 năm 2026 vậy"), ("2026-07-01", "2026-07-31"))
        self.assertEqual(self.window("tronggháng 8 năm 2025 cửa hàng bán được mấy ly"), ("2025-08-01", "2025-08-31"))
        self.assertEqual(month_slips("so don bi huy trong thagn 5 nam 2025"), "so don bi huy trong thang 5 nam 2025")
        for folded in ("trong 7 nam 2025", "doanh thu nam 2025", "than 13 nam 2025", "than 7 ngay qua"):
            self.assertEqual(month_slips(folded), folded)
        self.assertEqual(self.window("doanh thu năm 2025"), ("2025-01-01", "2025-12-31"))

    def test_the_quarter_word_written_qui_or_one_letter_off(self):
        self.assertEqual(self.window("doanh thu quí 4/2025 của hàng"), ("2025-10-01", "2025-12-31"))
        self.assertEqual(self.window("Số đơn hàng auý 3/2025 là bao nhiêu"), ("2025-07-01", "2025-09-30"))
        self.assertEqual(self.window("doanh thu tháng 3/2025"), ("2025-03-01", "2025-03-31"))
        for folded in ("hom qua 3/2025", "doanh thu ngay 3/2025", "thang 5/2025"):
            self.assertEqual(quarter_slips(folded), folded)

    def test_a_month_word_with_its_marks_slipped(self):
        self.assertEqual(self.window("trong tháng bày, tỉ lệ đơn huỷ là bao nhiêu"), ("2026-07-01", "2026-07-31"))
        for folded in ("doanh thu thang sau du kien", "thang nam nay", "doanh thu thang tu ngay 5/7/2025"):
            self.assertEqual(month_words(folded), folded)

    def test_words_of_their_own_are_not_slips(self):
        for folded in ("thang nao doanh thu cao nhat", "hom nao ban nhieu nhat", "thang toi du kien",
                       "thang nam 2025", "khach nao mua nhieu nhat tuan nha"):
            self.assertEqual(period_slips(folded), folded)
        self.assertEqual(self.window("tháng nào doanh thu cao nhất")[0], "1970-01-01")
        self.assertEqual(self.window("hôm nào bán nhiều nhất")[0], "1970-01-01")
        self.assertEqual(self.window("tháng tới dự kiến")[0], "1970-01-01")
        self.assertEqual(self.window("doanh thu năm 2025"), ("2025-01-01", "2025-12-31"))
        self.assertEqual(self.window("tháng nào doanh thu cao nhất năm 2025"), ("2025-01-01", "2025-12-31"))


if __name__ == "__main__":
    unittest.main()
