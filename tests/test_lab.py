"""CPU checks for the lab: run folders, shop split and scoring."""

import json
import tempfile
import unittest
from pathlib import Path

from datamate.evaluation.runs import LabConfig, percentile, preflight, prepare_run, split_by_shop
from datamate.evaluation.scoring import compute_pa_metrics, score_answer


def _write_train_data(root: Path, shops: int = 10) -> None:
    train = root / "train"
    (train / "data").mkdir(parents=True)
    (train / "calendar.csv").write_text("date\n", encoding="utf-8")
    questions = [{"id": f"q{i}", "business_id": f"biz_{i:03}", "question": "Bao nhiêu đơn?",
                  "as_of_date": "2026-01-01"} for i in range(shops)]
    answers = [{"id": f"q{i}", "type": "number", "answer": i} for i in range(shops)]
    for filename, rows in (("questions.jsonl", questions), ("answers.jsonl", answers)):
        (train / filename).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class RunFolderTests(unittest.TestCase):
    def test_prepare_run_refuses_folders_outside_the_lab_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                prepare_run(LabConfig(root=root, run_dir=root / "app/models/new"))
            self.assertFalse((root / "app").exists())

    def test_prepare_run_creates_a_folder_once_with_json_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = LabConfig(root=root, run_dir=root / ".cache/datamate_lab/run")
            prepare_run(config)
            metadata = json.loads((config.run_dir / "run_metadata.json").read_text())
            self.assertEqual(metadata["config"]["seed"], 20261028)
            with self.assertRaises(FileExistsError):
                prepare_run(config)

    def test_preflight_fails_when_train_data_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                preflight(LabConfig(root=root, run_dir=root / ".cache/datamate_lab/run"))

    def test_split_by_shop_keeps_every_shop_in_exactly_one_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_train_data(root)
            config = LabConfig(root=root, run_dir=root / ".cache/datamate_lab/run")
            prepare_run(config)
            manifest = split_by_shop(config)
            self.assertEqual(manifest["label_kind"], "ground_truth_final_answer")
            self.assertEqual(manifest["counts"], {"validation": 2, "internal_test": 2, "train": 6})
            groups = [set(manifest[key]) for key in ("train_businesses", "val_businesses", "internal_test_businesses")]
            self.assertEqual(len(set.union(*groups)), 10)
            self.assertEqual(sum(map(len, groups)), 10)


    def test_percentile_interpolates_and_handles_empty_input(self):
        self.assertIsNone(percentile([], .95))
        self.assertEqual(percentile([1, 2, 3, 4], .5), 2.5)


class ScoringTests(unittest.TestCase):
    def test_score_answer_rejects_wrong_json_types_and_numeric_drift(self):
        cases = [
            ({"type": "number", "answer": "100"}, {"type": "number", "answer": 100}),
            ({"type": "boolean", "answer": 1}, {"type": "boolean", "answer": True}),
            ({"type": "number", "answer": 12.4}, {"type": "percent", "answer": 12.4}),
            ({"type": "number", "answer": 100.4}, {"type": "number", "answer": 100}),
            ({"type": "percent", "answer": 12.35}, {"type": "percent", "answer": 12.34}),
        ]
        for prediction, truth in cases:
            with self.subTest(prediction=prediction, truth=truth):
                self.assertEqual(score_answer(prediction, truth), (-1, "incorrect"))

    def test_score_answer_separates_unanswerable_from_abstain(self):
        answerable = {"type": "number", "answer": 10}
        self.assertEqual(score_answer({"type": "unanswerable"}, {"type": "unanswerable", "answer": None}), (1, "correct"))
        self.assertEqual(score_answer({"type": "unanswerable"}, answerable), (-1, "incorrect"))
        self.assertEqual(score_answer({"type": "abstain"}, answerable), (0, "abstain"))

    def test_score_answer_follows_the_organizer_matching_rules(self):
        names = {"columns": ["khach_hang", "so_tien_no"], "rows": [["Đỗ Đức An", 5], ["Lâm Bảo Ngọc", 7]]}
        correct = [
            ("punctuation becomes a space", {"type": "string", "answer": "Sting-dâu (330ml)"},
             {"type": "string", "answer": "Sting dâu 330ml", "alias": []}),
            ("code of the item", {"type": "string", "answer": "sp0042"},
             {"type": "string", "answer": "Sting dâu 330ml", "alias": [["SP0042"]]}),
            ("percent rounded to 2 decimals", {"type": "percent", "answer": 12.345},
             {"type": "percent", "answer": 12.35, "alias": []}),
            ("integer written as a float", {"type": "number", "answer": 48250000.0},
             {"type": "number", "answer": 48250000, "alias": []}),
            ("list element by its code", {"type": "list", "answer": ["SP0003", "Cà phê đen (M)"]},
             {"type": "list", "answer": ["Cà phê sữa (M)", "Cà phê đen (M)"], "alias": [["SP0003"], ["SP0001"]]}),
            ("table columns by name, rows as a set", {"type": "table", "answer": {
                "columns": ["So tien no", "Khach hang"], "rows": [[7, "Lâm Bảo Ngọc"], [5, "KH0124"]]}},
             {"type": "table", "answer": names, "alias": [["KH0124"], ["KH0027"]]}),
            ("table columns by position when names differ", {"type": "table", "answer": {
                "columns": ["kh", "no"], "rows": [["Đỗ Đức An", 5], ["Lâm Bảo Ngọc", 7]]}},
             {"type": "table", "answer": names, "alias": []}),
        ]
        wrong = [
            ("diacritics are kept", {"type": "string", "answer": "Sting dau 330ml"},
             {"type": "string", "answer": "Sting dâu 330ml", "alias": []}),
            ("percent sign", {"type": "percent", "answer": 12.45}, {"type": "percent", "answer": -12.45, "alias": []}),
            ("number is exact", {"type": "number", "answer": 3.334}, {"type": "number", "answer": 3.33, "alias": []}),
            ("list order", {"type": "list", "answer": ["B", "A"]}, {"type": "list", "answer": ["A", "B"], "alias": []}),
        ]
        for name, prediction, truth in correct:
            with self.subTest(name):
                self.assertEqual(score_answer(prediction, truth), (1, "correct"))
        for name, prediction, truth in wrong:
            with self.subTest(name):
                self.assertEqual(score_answer(prediction, truth), (-1, "incorrect"))

    def test_compute_pa_metrics_joins_by_id_and_counts_missing_as_abstain(self):
        truths = [{"id": "one", "type": "number", "answer": 5}, {"id": "two", "type": "number", "answer": 10},
                  {"id": "three", "type": "unanswerable", "answer": None}]
        predictions = [{"id": "two", "type": "number", "answer": 10}, {"id": "one", "type": "number", "answer": 6}]
        metrics = compute_pa_metrics(predictions, truths)
        self.assertEqual((metrics["Correct"], metrics["Incorrect"], metrics["Abstain"]), (1, 1, 1))
        self.assertEqual(metrics["PA"], 0.0)
        self.assertEqual(metrics["Coverage"], 0.6667)


class ModelReportTests(unittest.TestCase):
    def test_llm_summary_counts_valid_specs_retries_and_speed(self):
        from datamate.evaluation.runner import llm_summary
        calls = [{"errors": [], "retried": False, "latency_seconds": 2.0, "output_tokens": 40},
                 {"errors": ["bad column"], "retried": True, "latency_seconds": 6.0, "output_tokens": 80}]
        summary = llm_summary(calls)
        self.assertEqual((summary["calls"], summary["valid_spec_rate"], summary["retry_rate"]), (2, 0.5, 0.5))
        self.assertEqual(summary["tokens_per_second"], 15.0)
        self.assertEqual(llm_summary([]), {"calls": 0})

    def test_comparison_row_reports_the_llm_branch_precision(self):
        from datamate.evaluation.model_compare import _row
        report = {"questions": 10, "metrics": {"PA": 0.4, "Correct": 6, "Incorrect": 2, "Abstain": 2},
                  "status_by_branch": {"llm": {"correct": 3, "incorrect": 1, "abstain": 2}, "p0": {"correct": 3}},
                  "llm": {"valid_spec_rate": 0.9}}
        row = _row("m", report, 120.0, 7.5)
        self.assertEqual((row["llm_answers"], row["llm_precision"], row["run_minutes"]), (4, 0.75, 2.0))


if __name__ == "__main__":
    unittest.main()
