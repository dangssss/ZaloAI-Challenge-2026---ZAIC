"""P(correct) of an LLM answer, for the tiered policy's last gate (hieple241's Tầng 4, algorithm 18).

There is no probability per question: the estimate is the precision, on a train
llm_first run, of the LLM answers that ended with the same engine status
("dpc:value:revenue", "rulebook:value:price_change_effect" ...). An answer is kept
when that precision is above LLM_GATE, or when the status was seen fewer than
MIN_SUPPORT times (too few to judge, so the answer is not held back).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

from demo_lab.evaluation.scoring import score_answer
from demo_lab.guard.router import in_sample_or_held_out
from demo_lab.paths import RESOURCES

LLM_TRUST_PATH = RESOURCES / "llm_trust.json"
# Bayes break-even (algorithm 18): +1 / -1 scoring makes an answer worth submitting when
# p > 0.5, for a p measured on questions the table did not learn from. The counts are held
# out by shop (router.held_out_counts), so the break-even point needs no margin on top.
# On train, one shop held out at a time, gates from 0.5 to 0.85 were within 4 answers of
# each other (0.9 lost 13 right answers to stop 2 wrong).
LLM_GATE = 0.5
MIN_SUPPORT = 5


class LLMTrust:
    def __init__(self, table: dict[str, list[int]]):
        self.table = table  # engine status -> [answered, correct]

    @classmethod
    def learn(cls, rows: Iterable[dict[str, Any]]) -> "LLMTrust":
        """From the trace rows of a train llm_first run: business_id, llm_status, llm_prediction, truth.

        Held out by shop, like the P0 trust table (router.held_out_counts).
        """
        items = []
        for row in rows:
            prediction = row.get("llm_prediction") or {}
            if row.get("llm") is None or prediction.get("type") in (None, "abstain"):
                continue
            items.append((row.get("business_id", ""), str(row.get("llm_status")),
                          score_answer(prediction, row["truth"])[1] == "correct"))
        return cls(in_sample_or_held_out(items)[0])

    def precision(self, status: Optional[str]) -> Optional[float]:
        answered, correct = self.table.get(str(status), (0, 0))
        return correct / answered if answered >= MIN_SUPPORT else None

    def passes(self, status: Optional[str]) -> bool:
        precision = self.precision(status)
        return precision is None or precision > LLM_GATE

    def save(self, path: Path = LLM_TRUST_PATH) -> None:
        payload = {"gate": LLM_GATE, "min_support": MIN_SUPPORT, "columns": ["answered", "correct"],
                   "statuses": dict(sorted(self.table.items()))}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = LLM_TRUST_PATH) -> "LLMTrust":
        """The learned table, or an empty one (every LLM answer passes) before any is learned."""
        if not path.exists():
            return cls({})
        return cls(json.loads(path.read_text(encoding="utf-8"))["statuses"])
