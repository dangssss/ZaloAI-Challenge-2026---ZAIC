"""evaluation/run_monitor.py: step times, resource samples and the run summary."""

import time
import unittest
from types import SimpleNamespace

from demo_lab.evaluation.run_monitor import ResourceMonitor, summarize, summary_text, timed


class RunMonitorTests(unittest.TestCase):
    def test_timed_adds_up_a_step_run_twice(self):
        trace = SimpleNamespace(steps={})
        for _ in range(2):
            with timed(trace, "llm_parse"):
                time.sleep(0.01)
        self.assertGreaterEqual(trace.steps["llm_parse"], 0.02)

    def test_timed_records_a_step_that_raised(self):
        trace = SimpleNamespace(steps={})
        with self.assertRaises(ValueError), timed(trace, "p0"):
            raise ValueError("solver bug")
        self.assertIn("p0", trace.steps)

    def test_summary_of_a_run(self):
        rows = [{"final": {"type": "number"}, "final_branch": "p0", "seconds": 1.0, "steps": {"p0": 0.8}},
                {"final": {"type": "string"}, "final_branch": "llm", "seconds": 3.0, "steps": {"p0": 0.4, "llm_parse": 2.0},
                 "llm": {"latency_seconds": 1.9, "input_tokens": 5000, "output_tokens": 80}},
                {"id": "q", "error": "ValueError: x", "final": {"type": "abstain"}}]
        summary = summarize(rows, 10.0, {"proc_rss_mb": {"max": 900.0, "mean": 800.0}}, {"model_load": 5.0})
        self.assertEqual(summary["questions"], 3)
        self.assertEqual(summary["answer_types"], {"number": 1, "string": 1, "abstain": 1})
        self.assertEqual(summary["steps"]["p0"]["total"], 1.2)
        self.assertEqual((summary["llm"]["calls"], summary["llm"]["input_tokens"]), (1, 5000))
        self.assertEqual(summary["errors"]["count"], 1)
        self.assertIn("proc_rss_mb max 900.0", summary_text(summary))

    def test_monitor_samples_this_process(self):
        with ResourceMonitor(interval=0.05) as monitor:
            time.sleep(0.2)
        self.assertGreater(len(monitor.samples), 0)
        self.assertIn("samples", monitor.summary())


if __name__ == "__main__":
    unittest.main()
