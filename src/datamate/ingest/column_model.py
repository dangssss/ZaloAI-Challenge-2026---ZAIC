"""The column-role model as the last resort of ingestion, behind a data check.

When the rules leave an attribute empty (the sales table's channel, payment method,
customer group, staff, product group in ingest/attributes.py, from the sales lines or an
order list joined on the order id; a product list's group in
ingest/canonical_views.py) although the table has columns of a few text labels the README
does not describe, each such column is shown to the column-role model
(llm/column_roles.py). A column the model names for an empty attribute is used only if its
values pass the check:

* a few text labels (attributes._labels: not money, not free text, not one constant);
* not the names another column of the table holds (customers, staff, items).

Off unless DATAMATE_COLUMN_LLM_URL names a running server (vllm_wsl.sh serves the adapter
as "columns"); DATAMATE_COLUMN_MODEL=base asks the base model with few-shot examples
instead. Answers are cached on disk by prompt, so a shop asks once; each question and
decision is a "column_model" event of the run log.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from datamate.llm.column_roles import COLUMN_LORA, ask, column_prompt, messages, read_role
from datamate.paths import RUNS_DIR

TARGETS = {"channel": "_channel", "payment_method": "_payment_method", "customer_group": "_customer_group",
           "staff": "_seller", "category": "_category"}
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CACHE = RUNS_DIR / "column_roles" / "answers.json"
_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(os.environ.get("DATAMATE_COLUMN_LLM_URL"))


def _cache() -> dict[str, str]:
    try:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _role(column: dict[str, Any]) -> Optional[str]:
    model = os.environ.get("DATAMATE_COLUMN_MODEL", COLUMN_LORA)
    few_shot = model == "base"
    key = hashlib.sha1(f"{model}\n{column_prompt(column)}".encode("utf-8")).hexdigest()
    with _LOCK:
        cached = _cache().get(key)
    if cached is not None:
        return cached or None
    try:
        text, _ = ask(os.environ["DATAMATE_COLUMN_LLM_URL"], BASE_MODEL if few_shot else model,
                      messages(column, few_shot=few_shot), timeout=60)
    except Exception:  # noqa: BLE001  no server: the rules' result stands
        return None
    role = read_role(text)
    with _LOCK:
        answers = _cache()
        answers[key] = role or ""
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
    return role


def _values(series: pd.Series) -> list[str]:
    counts = series.dropna().map(lambda v: str(v).strip()[:40])
    counts = counts[counts != ""].value_counts()
    return list(counts.index[:10])


def _not_names(series: pd.Series, others: list[pd.Series]) -> bool:
    """The labels are not the values of another column (customers, staff, items)."""
    labels = set(series.dropna().astype(str).str.strip()) - {""}
    return not any(len(labels & set(other.dropna().astype(str).str.strip())) >= max(2, len(labels) // 2)
                   for other in others)


def model_columns(frame: pd.DataFrame, wanted: dict[str, str], table: str, labels_check,
                  columns: Optional[list[str]] = None, descriptions: Optional[dict[str, str]] = None) -> dict[str, str]:
    """target -> column of `frame` the model names for it (`wanted`: role -> target) and the data accepts.

    `columns` limits the candidates (default: every column not made by loading, "_..."); a
    candidate must pass `labels_check` before it is shown to the model. `descriptions` holds
    the README's words for a column (loaded name -> description): the rules did not read a
    role in them, the model may.
    """
    from datamate.runlog import current
    if not wanted or not enabled():
        return {}
    raw = [c for c in frame.columns if not str(c).startswith("_")]
    candidates = [c for c in (columns if columns is not None else raw) if labels_check(frame[c])]
    chosen: dict[str, str] = {}
    run = current()
    for column in candidates:
        prompt = {"table": table, "header": str(column).replace("_", " "), "description": (descriptions or {}).get(str(column), "").strip(),
                  "other_headers": [str(c).replace("_", " ") for c in raw if c != column][:12],
                  "values": _values(frame[column])}
        role = _role(prompt)
        target = wanted.get(role)
        # a group or channel is a few labels, never the names another column holds (customers, items)
        accepted = bool(target) and target not in chosen and _not_names(frame[column], [frame[c] for c in raw if c != column])
        if run is not None:
            run.event("column_model", table=table, column=str(column), role=role, accepted=accepted)
        if accepted:
            chosen[target] = column
    return chosen
