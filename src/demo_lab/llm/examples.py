"""Worked examples for the parser: train questions whose QuerySpec gave the right answer.

A train run (llm_first) answers every train question with the LLM; the specs whose
executed answer matched the truth are kept (resources/spec_examples.jsonl). For a new
question the parser is shown the few most similar of them, from other shops only, so
the prompt matches what an unseen shop gets.

Similarity is TF-IDF cosine on folded words and word pairs, numbers masked. Words seen
in fewer than MIN_DF example questions are dropped: they are product, customer and
staff names of one shop, which say nothing about the shape of the spec.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

from demo_lab.paths import RESOURCES
from demo_lab.question.normalizer import fold_tokens

EXAMPLES_PATH = RESOURCES / "spec_examples.jsonl"
SHOWN = 4
MIN_DF = 3


def terms(question: str) -> list[str]:
    """Folded words with numbers masked, plus adjacent word pairs."""
    words = ["#" if any(c.isdigit() for c in w) else w for w in fold_tokens(question)]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def compact(spec: dict[str, Any]) -> dict[str, Any]:
    """The spec without empty keys, so each example costs fewer prompt tokens."""
    return {k: v for k, v in spec.items() if v not in (None, [], {}, "") and k != "reason"}


def shape(spec: dict[str, Any]) -> str:
    """The spec with its periods and filter values blanked: two examples of one shape teach the same thing."""
    def blank(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: "" if k in ("text", "value") else blank(v) for k, v in value.items()}
        return [blank(v) for v in value] if isinstance(value, list) else value
    return json.dumps(blank({k: v for k, v in spec.items() if k not in ("periods", "as_of")}),
                      ensure_ascii=False, sort_keys=True)


def verified_examples(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Examples from the trace rows of a train run: LLM answers scored correct, on the business views."""
    kept, seen = [], set()
    for row in rows:
        spec = (row.get("llm") or {}).get("raw")
        if row.get("final_branch") != "llm" or row.get("status") != "correct" or not isinstance(spec, dict):
            continue
        if spec.get("answerable") is False or str(spec.get("source", "")).startswith("raw_"):
            continue  # a refusal teaches refusing; a shop's own table does not exist in other shops
        if (row.get("llm") or {}).get("errors") or row["question"] in seen:
            continue
        seen.add(row["question"])
        kept.append({"business_id": row["business_id"], "question": row["question"], "spec": compact(spec)})
    return kept


class ExampleStore:
    def __init__(self, examples: list[dict[str, Any]]):
        self.examples = examples
        counts = Counter(t for e in examples for t in set(terms(e["question"])))
        n = len(examples)
        self.idf = {t: math.log((1 + n) / (1 + df)) + 1 for t, df in counts.items() if df >= MIN_DF}
        self.vectors = [self._vector(e["question"]) for e in examples]

    def _vector(self, question: str) -> dict[str, float]:
        counts = Counter(t for t in terms(question) if t in self.idf)
        vector = {t: c * self.idf[t] for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {t: v / norm for t, v in vector.items()}

    def similar(self, question: str, shop: Optional[str], k: int = SHOWN) -> list[dict[str, Any]]:
        """The k examples most like the question, none from `shop`, no two of the same shape."""
        query = self._vector(question)
        scored = sorted(((sum(w * vector.get(t, 0.0) for t, w in query.items()), index)
                         for index, vector in enumerate(self.vectors)
                         if self.examples[index]["business_id"] != shop), reverse=True)
        picked, shapes = [], set()
        for score, index in scored:
            if score <= 0 or len(picked) == k:
                break
            example = self.examples[index]
            if shape(example["spec"]) not in shapes:
                shapes.add(shape(example["spec"]))
                picked.append(example)
        return picked

    @classmethod
    def load(cls, path: Path = EXAMPLES_PATH) -> Optional["ExampleStore"]:
        if not path.exists():
            return None
        return cls([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])

    def save(self, path: Path = EXAMPLES_PATH) -> None:
        path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.examples), encoding="utf-8")


def render(examples: list[dict[str, Any]]) -> list[str]:
    """Prompt lines for the picked examples."""
    if not examples:
        return []
    lines = ["Câu hỏi tương tự ở shop khác và QuerySpec đã cho đáp án đúng (tên hàng, khách, nhân viên là của "
             "shop đó; với câu hỏi này chép tên từ chính câu hỏi):"]
    lines += [f"Câu hỏi: {e['question']}\nQuerySpec: {json.dumps(e['spec'], ensure_ascii=False)}" for e in examples]
    return lines

