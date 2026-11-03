"""The system's run log: every run of a lab script writes its own folder under one logs place.

    demo_lab/logs/                      (or $DATAMATE_LOG_DIR)
      runs.jsonl                        one line per run: name, folder, start, seconds, status
      20261103-153012_submit/
        console.log                     everything the run printed (stdout and stderr)
        events.jsonl                    structured events; one "question" event per answered question
                                        (route, P0, LLM spec and tokens, guard, branch, seconds per step)
        resources.jsonl                 CPU / RAM of this process and the machine, GPU memory and use,
                                        every 2 s (evaluation/run_monitor.py)
        summary.json                    command, git commit, start / end, status (and the traceback of a
                                        failed run), stage times, metrics, question summary, resource peaks

A script's main() gets `@logged_run("name")`. Inside a run, `current()` is the open log:
`Pipeline.answer` sends each question to it, `stage(...)` times a part of the run, and
`metric(...)` records a figure for the summary. Outside a run (a notebook, a test) nothing
is written. Log folders are never committed (logs/.gitignore).
"""

from __future__ import annotations

import functools
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from demo_lab.evaluation.run_monitor import ResourceMonitor, summarize, summary_text
from demo_lab.paths import LAB_DIR, ROOT

LOG_DIR = Path(os.environ.get("DATAMATE_LOG_DIR") or LAB_DIR / "logs")
RESOURCE_INTERVAL = 2.0

_CURRENT: Optional["RunLog"] = None


def current() -> Optional["RunLog"]:
    """The run log open in this process, or None."""
    return _CURRENT


class _Tee:
    """A console stream that also writes to the run's console.log."""

    def __init__(self, stream: Any, copy: Any):
        self._stream, self._copy = stream, copy

    def write(self, text: str) -> int:
        try:
            self._copy.write(text)
        except Exception:  # noqa: BLE001  the log must never break the run
            pass
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()
        try:
            self._copy.flush()
        except Exception:  # noqa: BLE001
            pass

    def __getattr__(self, name: str) -> Any:  # reconfigure, encoding, isatty ...
        return getattr(self._stream, name)


def _git() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001  no git on the machine
            return ""
    return {"commit": run("rev-parse", "--short", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


class RunLog:
    def __init__(self, name: str, argv: Optional[list[str]] = None, log_dir: Optional[Path] = None,
                 resource_interval: float = RESOURCE_INTERVAL):
        self.name, self.argv = name, list(argv if argv is not None else sys.argv)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.root = Path(log_dir or LOG_DIR)
        self.dir = self.root / f"{stamp}_{name}"
        suffix = 1
        while self.dir.exists():  # two runs started in the same second
            suffix += 1
            self.dir = self.root / f"{stamp}_{name}_{suffix}"
        self.stages: dict[str, float] = {}
        self.metrics: dict[str, Any] = {}
        self.questions: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._monitor = ResourceMonitor(self.dir / "resources.jsonl", interval=resource_interval)
        self._events = self._console = None
        self._streams: tuple[Any, Any] = (None, None)

    # ---- inside a run ---------------------------------------------------------------------

    def event(self, kind: str, **data: Any) -> None:
        row = {"t": round(time.time(), 3), "kind": kind, **data}
        with self._lock:
            if self._events is not None:
                self._events.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                self._events.flush()

    def question(self, row: dict[str, Any]) -> None:
        """One answered question (pipeline.trace_row), or one that failed ({"id", "error"})."""
        with self._lock:
            self.questions.append(row)
        self.event("question", **row)

    @contextmanager
    def stage(self, name: str):
        started = time.perf_counter()
        self.event("stage_start", stage=name)
        try:
            yield
        finally:
            seconds = time.perf_counter() - started
            self.stages[name] = round(self.stages.get(name, 0.0) + seconds, 3)
            self.event("stage_end", stage=name, seconds=round(seconds, 3))

    def metric(self, **values: Any) -> None:
        self.metrics.update(values)
        self.event("metric", **values)

    # ---- opening and closing --------------------------------------------------------------

    def __enter__(self) -> "RunLog":
        global _CURRENT
        self.dir.mkdir(parents=True, exist_ok=True)
        self.started, self._t0 = datetime.now(), time.perf_counter()
        self._events = (self.dir / "events.jsonl").open("w", encoding="utf-8")
        self._console = (self.dir / "console.log").open("w", encoding="utf-8")
        self._streams = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = _Tee(sys.stdout, self._console), _Tee(sys.stderr, self._console)
        self._monitor.__enter__()
        _CURRENT = self
        self.event("run_start", name=self.name, argv=self.argv)
        print(f"LOG {self.dir}", flush=True)
        return self

    def __exit__(self, kind: Any, error: Any, tb: Any) -> None:
        global _CURRENT
        wall = time.perf_counter() - self._t0
        self._monitor.__exit__(None, None, None)
        if isinstance(error, SystemExit) and error.code in (0, None):  # --help, or a script's clean sys.exit()
            kind = error = tb = None
        status = "ok" if error is None else ("interrupted" if isinstance(error, KeyboardInterrupt) else "error")
        summary = {
            "name": self.name, "argv": self.argv, "status": status,
            "started": self.started.isoformat(timespec="seconds"),
            "ended": datetime.now().isoformat(timespec="seconds"), "wall_seconds": round(wall, 1),
            "host": socket.gethostname(), "python": platform.python_version(), "git": _git(),
            "stages": self.stages, "metrics": self.metrics,
            "questions": summarize(self.questions, wall, None) if self.questions else None,
            "resources": self._monitor.summary(),
        }
        if error is not None:
            summary["error"] = "".join(traceback.format_exception(kind, error, tb))[-4000:]
        (self.dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                               encoding="utf-8")
        self.event("run_end", status=status, wall_seconds=round(wall, 1))
        if summary["questions"]:
            print(summary_text({**summary["questions"], "resources": summary["resources"]}), flush=True)
        print(f"LOG {self.dir} {status} {wall:.0f}s", flush=True)
        sys.stdout, sys.stderr = self._streams
        _CURRENT = None
        for handle in (self._events, self._console):
            handle.close()
        self._events = self._console = None
        with (self.root / "runs.jsonl").open("a", encoding="utf-8") as index:
            index.write(json.dumps({"name": self.name, "dir": self.dir.name, "started": summary["started"],
                                    "wall_seconds": summary["wall_seconds"], "status": status,
                                    "commit": summary["git"]["commit"], "argv": self.argv[1:]},
                                   ensure_ascii=False) + "\n")


def logged_run(name: str) -> Callable:
    """Decorator for a script's main(): the whole call is one run in the logs."""
    def wrap(main: Callable) -> Callable:
        @functools.wraps(main)
        def run(*args: Any, **kwargs: Any) -> Any:
            if current() is not None:  # a script called from another one logs into its run
                return main(*args, **kwargs)
            with RunLog(name):
                return main(*args, **kwargs)
        return run
    return wrap
