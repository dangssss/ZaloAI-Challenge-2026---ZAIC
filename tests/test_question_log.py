import unittest

from datamate.evaluation.question_log import executed, model_call, record, recording


class QuestionLogTests(unittest.TestCase):
    def test_recording_keeps_calls_in_order_on_its_thread_only(self):
        model_call("parser", "outside")  # no recording: dropped
        with recording() as calls:
            model_call("canon", "Tháng 7 có mấy đơn?")
            model_call("datamate", '{"answer_type": "number"}')
            executed("src/x.py::f", {"a": 1}, {"type": "number", "answer": 5})
        self.assertEqual([c["model"] for c in calls["models"]], ["canon", "datamate"])
        self.assertEqual(calls["executed"][0]["inputs"], {"a": 1})

    def test_record_names_the_function_whose_output_is_the_answer(self):
        calls = {"models": [{"model": "datamate", "text": "{...}"}],
                 "executed": [{"code": "p0", "inputs": {}, "output": {"type": "number", "answer": 7}},
                              {"code": "spec", "inputs": {}, "output": {"type": "number", "answer": 9}}]}
        row = record("q1", {"id": "q1", "type": "number", "answer": 7}, calls, 1234.6, "p0_agreed")
        self.assertEqual((row["id"], row["answer"], row["elapsed_ms"]), ("q1", {"type": "number", "answer": 7}, 1234))
        self.assertEqual(row["thinking"], ["{...}"])
        self.assertEqual(row["code"], "p0")
        self.assertEqual(len(row["executed"]), 2)

    def test_no_model_call_is_null_thinking(self):
        row = record("q2", {"id": "q2", "type": "abstain"}, {"models": [], "executed": []}, 5)
        self.assertIsNone(row["thinking"])
        self.assertEqual(row["answer"], {"type": "abstain"})
        self.assertIsNone(row["code"])


if __name__ == "__main__":
    unittest.main()
