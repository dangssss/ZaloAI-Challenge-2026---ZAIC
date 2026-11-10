import tempfile
import unittest
from pathlib import Path
from unittest import mock

from datamate.engine_core import temporal
from datamate.engine_core.temporal import TemporalEngine, set_default_calendar


class DefaultCalendarTests(unittest.TestCase):
    """A solver's TemporalEngine() reads the question set's calendar, not the train copy (absent in the image)."""

    def setUp(self):
        self._saved = temporal._DEFAULT_CALENDAR
        self.addCleanup(setattr, temporal, "_DEFAULT_CALENDAR", self._saved)

    def test_the_set_calendar_is_the_default(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calendar.csv"
            path.write_text("date,lunar_year,lunar_month,lunar_day\n2031-01-01,2030,11,9\n", encoding="utf-8")
            set_default_calendar(str(path))
            with mock.patch.object(temporal, "DATA_TRAIN_DIR", Path(folder) / "missing"):
                engine = TemporalEngine()
            self.assertEqual(list(engine.date_to_info), ["2031-01-01"])

    def test_the_pipeline_sets_it(self):
        from datamate.pipeline import Pipeline, load_trust
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calendar.csv"
            path.write_text("date,lunar_year,lunar_month,lunar_day\n2031-01-02,2030,11,10\n", encoding="utf-8")
            Pipeline(str(path), load_trust(), policy="p0_only")
            self.assertEqual(temporal._DEFAULT_CALENDAR, str(path))


if __name__ == "__main__":
    unittest.main()
