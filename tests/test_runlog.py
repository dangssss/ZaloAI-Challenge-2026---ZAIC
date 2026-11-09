"""runlog.py: every run writes its own folder under one logs place."""

import json
import tempfile
import unittest
from pathlib import Path

from datamate.runlog import RunLog, current, logged_run


class RunLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_run_writes_its_folder_and_the_index(self):
        with RunLog("demo", ["demo.py", "--x"], log_dir=self.root, resource_interval=0.05) as run:
            self.assertIs(current(), run)
            with run.stage("load"):
                pass
            run.metric(PA=0.9)
            run.question({"id": "q1", "final": {"type": "number"}, "final_branch": "p0", "seconds": 0.5,
                          "steps": {"p0": 0.4}})
            print("hello from the run")
        self.assertIsNone(current())
        folder = run.dir
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["status"], summary["metrics"]["PA"]), ("ok", 0.9))
        self.assertIn("load", summary["stages"])
        self.assertEqual(summary["questions"]["questions"], 1)
        kinds = [json.loads(line)["kind"] for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(kinds[0], "run_start")
        self.assertIn("question", kinds)
        self.assertIn("hello from the run", (folder / "console.log").read_text(encoding="utf-8"))
        index = [json.loads(line) for line in (self.root / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual((index[-1]["name"], index[-1]["dir"]), ("demo", folder.name))

    def test_a_failed_run_keeps_its_traceback(self):
        with self.assertRaises(RuntimeError):
            with RunLog("broken", [], log_dir=self.root, resource_interval=0.05) as run:
                raise RuntimeError("engine bug")
        summary = json.loads((run.dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "error")
        self.assertIn("engine bug", summary["error"])

    def test_a_clean_exit_is_ok(self):
        with self.assertRaises(SystemExit):
            with RunLog("help", ["x.py", "--help"], log_dir=self.root, resource_interval=0.05) as run:
                raise SystemExit(0)
        self.assertEqual(json.loads((run.dir / "summary.json").read_text(encoding="utf-8"))["status"], "ok")

    def test_a_script_called_inside_a_run_logs_into_it(self):
        calls = []

        @logged_run("inner")
        def inner():
            calls.append(current())

        with RunLog("outer", [], log_dir=self.root, resource_interval=0.05) as run:
            inner()
        self.assertEqual(calls, [run])
        self.assertEqual(len(list(self.root.glob("*_inner"))), 0)


if __name__ == "__main__":
    unittest.main()
