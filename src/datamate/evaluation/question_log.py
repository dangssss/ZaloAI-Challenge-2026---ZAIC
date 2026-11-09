"""Per-question log records, as the contest asks (Docker guide §3.3).

Every record holds the question id, the final answer, the wall-clock milliseconds from the
question's start to its answer, every model output in call order (raw, never trimmed), and
the computation that produced the answer: the predefined function, its inputs and output.

While a question is answered, `recording()` collects what happens on that thread:

    model_call("parser", raw_text)                      # each LLM reply, as the model wrote it
    executed("src/datamate/...py::function", inputs, output)

and `record()` turns that, the final answer and the timing into one JSON-able line.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any, Iterator, Optional

_CALLS: contextvars.ContextVar[Optional[dict[str, list]]] = contextvars.ContextVar("question_calls", default=None)


@contextmanager
def recording() -> Iterator[dict[str, list]]:
    """Collect the model outputs and executed functions of the code run inside."""
    calls: dict[str, list] = {"models": [], "executed": []}
    token = _CALLS.set(calls)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def model_call(model: str, text: Optional[str]) -> None:
    """One model reply, raw. Outside `recording()` it is not kept."""
    calls = _CALLS.get()
    if calls is not None and text is not None:
        calls["models"].append({"model": model, "text": text})


def executed(code: str, inputs: dict[str, Any], output: Any, **detail: Any) -> None:
    """A predefined function that ran for the question: its source and actual arguments."""
    calls = _CALLS.get()
    if calls is not None:
        calls["executed"].append({"code": code, "inputs": inputs, "output": output, **detail})


def _answer(final: dict[str, Any]) -> dict[str, Any]:
    answer = {"type": final.get("type")}
    if final.get("type") not in ("abstain", None):
        answer["answer"] = final.get("answer")
    if final.get("reason") is not None:
        answer["reason"] = final.get("reason")
    return answer


def record(question_id: str, final: dict[str, Any], calls: dict[str, list], elapsed_ms: int,
           branch: str = "") -> dict[str, Any]:
    """One log line: id, answer, elapsed_ms, thinking, and code / inputs / output when code ran.

    thinking is the list of raw model outputs in call order, or None when no model was called.
    The code fields name the function whose output became the answer (the last one that
    returned it), and `executed` lists every function that ran when there were several.
    """
    texts = [call["text"] for call in calls.get("models", [])]
    row: dict[str, Any] = {"id": question_id, "answer": _answer(final), "elapsed_ms": max(0, int(elapsed_ms)),
                           "thinking": texts or None}
    if len(texts) > 1 or calls.get("models"):
        row["models"] = [call["model"] for call in calls["models"]]
    runs = calls.get("executed", [])
    if runs:
        value = final.get("answer")
        chosen = next((run for run in reversed(runs) if _output_value(run["output"]) == value), runs[-1])
        row.update(code=chosen["code"], inputs=chosen["inputs"], output=chosen["output"])
        if len(runs) > 1:
            row["executed"] = runs
    else:
        row.update(code=None, output=None)
    if branch:
        row["branch"] = branch
    return row


def _output_value(output: Any) -> Any:
    return output.get("answer") if isinstance(output, dict) else output
