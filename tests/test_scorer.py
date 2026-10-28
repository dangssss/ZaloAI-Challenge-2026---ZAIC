import unittest
from app.evaluation.scorer import evaluate_single_answer, compute_pa_metrics

class TestScorer(unittest.TestCase):
    def test_number_equality(self):
        pred = {"id": "q1", "type": "number", "answer": 1250000}
        gt = {"id": "q1", "type": "number", "answer": 1250000, "alias": []}
        score, status = evaluate_single_answer(pred, gt)
        self.assertEqual(score, 1)
        self.assertEqual(status, "correct")

    def test_percent_rounding(self):
        pred = {"id": "q2", "type": "percent", "answer": 12.34}
        gt = {"id": "q2", "type": "percent", "answer": 12.3412, "alias": []}
        score, status = evaluate_single_answer(pred, gt)
        self.assertEqual(score, 1)

    def test_string_alias(self):
        pred = {"id": "q3", "type": "string", "answer": "SP001"}
        gt = {"id": "q3", "type": "string", "answer": "Cà phê sữa đá", "alias": ["SP001"]}
        score, status = evaluate_single_answer(pred, gt)
        self.assertEqual(score, 1)

    def test_abstain(self):
        pred = {"id": "q4", "type": "abstain"}
        gt = {"id": "q4", "type": "number", "answer": 500, "alias": []}
        score, status = evaluate_single_answer(pred, gt)
        self.assertEqual(score, 0)
        self.assertEqual(status, "abstain")

    def test_unanswerable(self):
        pred = {"id": "q5", "type": "unanswerable", "reason": "No data"}
        gt = {"id": "q5", "type": "unanswerable", "answer": None, "alias": []}
        score, status = evaluate_single_answer(pred, gt)
        self.assertEqual(score, 1)

    def test_incorrect(self):
        pred = {"id": "q6", "type": "number", "answer": 100}
        gt = {"id": "q6", "type": "number", "answer": 200, "alias": []}
        score, status = evaluate_single_answer(pred, gt)
        self.assertEqual(score, -1)

if __name__ == '__main__':
    unittest.main()
