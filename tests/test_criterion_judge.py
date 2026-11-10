import json
import unittest
from types import SimpleNamespace
from unittest import mock

from datamate.evaluation.question_log import recording
from datamate.guard import criterion_judge
from datamate.guard.criterion_judge import messages, recorded, shop_columns, verdict


class _Reply:
    def __init__(self, text):
        self.body = json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


class VerdictTests(unittest.TestCase):
    def test_reads_the_first_word_with_or_without_accents(self):
        self.assertTrue(verdict("CÓ: Điểm đánh giá"))
        self.assertTrue(verdict("co - cot diem"))
        self.assertFalse(verdict("KHÔNG"))
        self.assertFalse(verdict("không."))
        self.assertFalse(verdict("Tiêu chí: hiền lành (tính cách)\nKHÔNG"))
        self.assertTrue(verdict("Tiêu chí: nặng (trọng lượng)\n\nCÓ: Trọng lượng"))
        self.assertIsNone(verdict("Tiêu chí: hiền lành"))
        self.assertIsNone(verdict(""))
        self.assertIsNone(verdict(None))


class ColumnsTests(unittest.TestCase):
    def test_headers_without_a_readme_skip_internal_columns_and_are_cached(self):
        ws = SimpleNamespace(tables={"sales": SimpleNamespace(columns=["Khách", "Thành tiền", "_customer", "Khách"])})
        self.assertEqual(shop_columns(ws), ["Khách", "Thành tiền"])
        ws.tables = {}
        self.assertEqual(shop_columns(ws), ["Khách", "Thành tiền"])

    def test_the_question_and_the_columns_close_the_prompt(self):
        turns = messages("Khách nào vui tính nhất?", ["Khách: tên khách"])
        self.assertEqual(turns[0]["role"], "system")
        self.assertEqual(turns[-1]["role"], "user")
        self.assertIn("- Khách: tên khách", turns[-1]["content"])
        self.assertTrue(turns[-1]["content"].endswith("Câu hỏi: Khách nào vui tính nhất?"))


class RecordedTests(unittest.TestCase):
    ws = SimpleNamespace(_judge_columns=["Khách: tên khách"])

    def test_no_server_no_verdict(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(recorded("Khách nào vui tính nhất?", self.ws))

    def test_the_reply_is_the_verdict_and_goes_to_the_log(self):
        with mock.patch.object(criterion_judge.urllib.request, "urlopen", return_value=_Reply("KHÔNG")) as call, \
                recording() as calls:
            self.assertFalse(recorded("Khách nào vui tính nhất?", self.ws, url="http://x/v1"))
        sent = json.loads(call.call_args[0][0].data.decode("utf-8"))
        self.assertEqual((sent["model"], sent["temperature"]), (criterion_judge.BASE_MODEL, 0.0))
        self.assertEqual(calls["models"], [{"model": "judge", "text": "KHÔNG"}])

    def test_a_failed_request_is_no_verdict(self):
        with mock.patch.object(criterion_judge.urllib.request, "urlopen", side_effect=OSError("down")):
            self.assertIsNone(recorded("Khách nào vui tính nhất?", self.ws, url="http://x/v1"))


if __name__ == "__main__":
    unittest.main()
