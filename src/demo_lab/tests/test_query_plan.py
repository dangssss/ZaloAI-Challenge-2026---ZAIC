"""Query plan spec: validation rules and the hand-written seed plans."""

import json
import unittest
from pathlib import Path

from demo_lab.engine.query_plan import validate_plan
from demo_lab.evaluation.plan_seeds import SEEDS

ROOT = Path(__file__).resolve().parents[3]


def _rows(split):
    path = ROOT / split / "questions.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.is_file() else {}


class PlanValidationTests(unittest.TestCase):
    def test_minimal_plans(self):
        plan, errors = validate_plan({"answerable": True, "measure": "revenue", "operation": "value",
                                      "answer_type": "number", "periods": [{"text": "tháng 3/2026"}]})
        self.assertEqual(errors, [])
        self.assertEqual(plan.measure, "revenue")
        plan, errors = validate_plan({"answerable": False, "answer_type": "unanswerable"})
        self.assertEqual(errors, [])
        self.assertFalse(plan.answerable)

    def test_rejects_inconsistent_plans(self):
        bad = [
            {"measure": "revenue", "operation": "value", "answer_type": "list"},
            {"measure": "revenue", "operation": "top_k", "answer_type": "list", "group_by": "customer"},
            {"measure": "revenue", "operation": "share", "answer_type": "percent"},
            {"measure": "revenue", "operation": "change_pct", "answer_type": "percent"},
            {"measure": "revenue", "operation": "count_groups", "answer_type": "number", "group_by": "day"},
            {"measure": "made_up", "operation": "value", "answer_type": "number"},
            {"measure": "revenue", "operation": "value", "answer_type": "number",
             "filters": [{"field": "colour", "value": "red"}]},
        ]
        for raw in bad:
            with self.subTest(raw=raw):
                plan, errors = validate_plan(raw)
                self.assertIsNone(plan)
                self.assertTrue(errors)


class SeedTests(unittest.TestCase):
    def test_every_seed_is_a_valid_plan_of_a_real_question(self):
        train = _rows("train")
        if not train:
            self.skipTest("data folders not present")
        answers = {r["id"]: r for r in map(json.loads, (ROOT / "train/answers.jsonl").read_text(encoding="utf-8").splitlines())}
        self.assertEqual(len(SEEDS), 30)
        for seed in SEEDS:
            with self.subTest(id=seed["id"]):
                self.assertIn(seed["id"], train)
                plan, errors = validate_plan(seed["plan"])
                self.assertEqual(errors, [])
                truth = answers.get(seed["id"])
                if truth and truth["type"] != "unanswerable":
                    self.assertEqual(plan.answer_type, truth["type"])


if __name__ == "__main__":
    unittest.main()
