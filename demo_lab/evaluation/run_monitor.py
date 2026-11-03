"""Time and resources of one submission run: what each step of a question took, and what
the machine spent on the whole run.

* `timed(trace, step)`: adds the seconds a block takes to `trace.steps[step]`.
* `ResourceMonitor`: a background thread that samples, every `interval` seconds, this
  process (CPU %, RAM with its children), the machine (CPU %, RAM %) and the GPU through
  `nvidia-smi` (memory used, utilisation; the vLLM server's share is included because it
  runs on the same GPU). Samples go to <out>.resources.jsonl; peaks and means to the summary.
* `summarize(rows, ...)`: the run summary written to <out>.summary.json.
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

try:
    import psutil
except ImportError:  # the run works without it; only CPU and RAM go unrecorded
    psutil = None

GPU_QUERY = ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]


@contextmanager
def timed(trace: Any, step: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        steps = trace.steps
        steps[step] = round(steps.get(step, 0.0) + time.perf_counter() - started, 4)


def _gpu() -> Optional[dict[str, float]]:
    if shutil.which(GPU_QUERY[0]) is None:
        return None
    try:
        line = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        used, total, util = (float(v) for v in line.split(","))
        return {"gpu_mem_mb": used, "gpu_mem_total_mb": total, "gpu_util_pct": util}
    except Exception:  # noqa: BLE001  a busy or missing driver leaves this sample without GPU figures
        return None


class ResourceMonitor:
    def __init__(self, path: Optional[Path] = None, interval: float = 2.0):
        self.path, self.interval = path, interval
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._process = psutil.Process() if psutil else None

    def sample(self) -> dict[str, float]:
        row: dict[str, float] = {"t": round(time.time(), 1)}
        if self._process is not None:
            try:
                processes = [self._process, *self._process.children(recursive=True)]
                row["proc_rss_mb"] = round(sum(p.memory_info().rss for p in processes) / 2**20, 1)
                row["proc_cpu_pct"] = round(self._process.cpu_percent(None), 1)
                row["sys_cpu_pct"] = psutil.cpu_percent(None)
                row["sys_ram_pct"] = psutil.virtual_memory().percent
            except Exception:  # noqa: BLE001  a child that ended between listing and reading
                pass
        row.update(_gpu() or {})
        return row

    def _run(self) -> None:
        out = self.path.open("w", encoding="utf-8") if self.path else None
        try:
            while not self._stop.wait(self.interval):
                row = self.sample()
                self.samples.append(row)
                if out:
                    out.write(json.dumps(row) + "\n")
                    out.flush()
        finally:
            if out:
                out.close()

    def __enter__(self) -> "ResourceMonitor":
        if self._process is not None:
            self._process.cpu_percent(None)  # the first reading only starts the measure
            psutil.cpu_percent(None)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=self.interval + 5)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"samples": len(self.samples), "interval_s": self.interval}
        keys = {k for row in self.samples for k in row if k != "t"}
        for key in sorted(keys):
            values = [row[key] for row in self.samples if key in row]
            if values and key != "gpu_mem_total_mb":
                out[key] = {"max": max(values), "mean": round(statistics.fmean(values), 1)}
        totals = [row["gpu_mem_total_mb"] for row in self.samples if "gpu_mem_total_mb" in row]
        if totals:
            out["gpu_mem_total_mb"] = totals[0]
        return out


def summary_text(summary: dict[str, Any]) -> str:
    """A few lines of the summary for the console."""
    lines = [f"RUN {summary['questions']} questions in {summary['wall_seconds']}s "
             f"({summary['seconds_per_question']}s each), errors {summary['errors']['count']}"]
    if summary.get("setup_seconds"):
        lines.append("setup " + ", ".join(f"{k} {v}s" for k, v in summary["setup_seconds"].items()))
    steps = summary.get("steps") or {}
    if steps:
        lines.append("steps (total s / mean s): " + ", ".join(
            f"{k} {v['total']}/{v['mean']}" for k, v in sorted(steps.items(), key=lambda kv: -kv[1]["total"])))
    llm = summary.get("llm") or {}
    if llm.get("calls"):
        lines.append(f"llm {llm['calls']} calls, {llm['input_tokens']} in / {llm['output_tokens']} out tokens, "
                     f"latency mean {llm['latency'].get('mean')}s p95 {llm['latency'].get('p95')}s")
    resources = summary.get("resources") or {}
    peaks = [f"{k} max {v['max']}" for k, v in resources.items() if isinstance(v, dict)]
    if peaks:
        lines.append("resources: " + ", ".join(peaks))
    return "\n".join(lines)


def _spread(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {"total": round(sum(ordered), 2), "mean": round(statistics.fmean(ordered), 3),
            "p95": round(p95, 3), "max": round(ordered[-1], 3), "count": len(ordered)}


def summarize(rows: list[dict[str, Any]], wall_seconds: float, resources: Optional[dict[str, Any]] = None,
              setup: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Run summary: answers, branches, step times, LLM calls and tokens, errors, resources."""
    steps: dict[str, list[float]] = defaultdict(list)
    by_branch: dict[str, list[float]] = defaultdict(list)
    tokens, llm_latency = Counter(), []
    errors = [row for row in rows if "error" in row]
    for row in rows:
        for step, seconds in (row.get("steps") or {}).items():
            steps[step].append(seconds)
        if "seconds" in row:
            by_branch[row.get("final_branch") or "?"].append(row["seconds"])
        llm = row.get("llm") or {}
        if llm.get("latency_seconds") is not None:
            llm_latency.append(llm["latency_seconds"])
            tokens["input"] += llm.get("input_tokens") or 0
            tokens["output"] += llm.get("output_tokens") or 0
    answered = [row for row in rows if "seconds" in row]
    return {
        "questions": len(rows),
        "wall_seconds": round(wall_seconds, 1),
        "seconds_per_question": round(wall_seconds / len(rows), 3) if rows else None,
        "setup_seconds": setup or {},
        "answer_types": dict(Counter((row.get("final") or {}).get("type") for row in rows)),
        "branches": {b: {**_spread(v)} for b, v in sorted(by_branch.items())},
        "question_seconds": _spread([row["seconds"] for row in answered]) if answered else {},
        "steps": {s: _spread(v) for s, v in sorted(steps.items())},
        "llm": {"calls": len(llm_latency), "input_tokens": tokens["input"], "output_tokens": tokens["output"],
                "latency": _spread(llm_latency) if llm_latency else {}},
        "errors": {"count": len(errors), "examples": [row["error"] for row in errors[:5]]},
        "resources": resources or {},
    }
