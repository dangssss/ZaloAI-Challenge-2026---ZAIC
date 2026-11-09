"""Semantic router and schema guard.

Schema guard: a period wholly outside the shop's data is unanswerable (§7),
whatever branch would compute it.

Routing: P0's solvers are rule-based. Each P0 answer carries the reason text of
the solver that produced it; the trust table records, on the train split only,
how often answers with that reason signature were right. A trusted signature
keeps P0's answer; anything else goes to the LLM branch, and P0's answer is
only a fallback when its signature is right more often than wrong (PA rewards
an answer only above 50 % precision).

The counts are held out by shop (held_out_counts): a shop's answers count for a
signature only when the other shops already gave it MIN_SUPPORT answers. Counted
on the shops they were learned from, signatures named after one shop's product
looked 100 % right, and P0 answered alone where it was not.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from datamate.paths import RESOURCES
from datamate.question.normalizer import fold

TRUST_PATH = RESOURCES / "p0_trust.json"
# Precision for P0 to answer without asking the LLM. Chosen on train, one shop held out
# at a time: 0.95 beat 0.9 (fewer P0 answers, a third as many wrong) once P0 grew.
TRUST_MIN = 0.95
TIERED_TRUST_MIN = 0.98  # hieple241's tiered flow: P0 answers alone only at p >= 98%
MIN_SUPPORT = 5      # answers seen on train before a signature's precision counts
SIGNATURE_WORDS = 6


def signature(reason: Optional[str], answer_type: Optional[str]) -> str:
    """Solver identity from a P0 reason: its leading words, numbers and names removed."""
    text = fold(str(reason or "")).replace("_", " ")
    text = re.sub(r"\[.*?\]|\(.*?\)|'.*?'|\".*?\"", " ", text)
    text = re.split(r"[:=|]", text, maxsplit=1)[0]
    text = re.sub(r"\d[\d.,/-]*", "#", text)
    words = [w for w in re.findall(r"[a-z#]+", text)][:SIGNATURE_WORDS]
    return f"{answer_type or 'none'}:{' '.join(words)}"


def held_out_counts(items: Iterable[tuple[str, str, bool]]) -> tuple[dict[str, list[int]], list[int]]:
    """([answered, correct] per key, [answered, correct] of the rest) as a new shop would meet them.

    items are (shop, key, right). A shop's answers count for a key only when the other
    shops gave that key MIN_SUPPORT answers, i.e. when a table learned without the shop
    would know the key. The rest are answers under keys such a table does not know.
    """
    by_key: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for shop, key, right in items:
        counts = by_key[key][shop]
        counts[0] += 1
        counts[1] += bool(right)
    table, unknown = {}, [0, 0]
    for key, shops in by_key.items():
        total = sum(answered for answered, _ in shops.values())
        known = [0, 0]
        for answered, right in shops.values():
            target = known if total - answered >= MIN_SUPPORT else unknown
            target[0] += answered
            target[1] += right
        if known[0]:
            table[key] = known
    return table, unknown


def in_sample_or_held_out(items: list[tuple[str, str, bool]]) -> tuple[dict[str, list[int]], list[int]]:
    """held_out_counts, or plain counts (nothing unknown) when the items come from one shop."""
    if len({shop for shop, _, _ in items}) > 1:
        return held_out_counts(items)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for _, key, right in items:
        counts[key][0] += 1
        counts[key][1] += bool(right)
    return dict(counts), [0, 0]


@dataclass
class Trust:
    answered: int
    correct: int

    @property
    def precision(self) -> float:
        return self.correct / self.answered if self.answered else 0.0


class TrustTable:
    def __init__(self, table: dict[str, Trust], prior: float):
        self.table = table
        self.prior = prior  # precision of P0 answers over all signatures

    @classmethod
    def learn(cls, records: Iterable[dict[str, Any]]) -> "TrustTable":
        """From P0 records of the train split: business_id, prediction, truth status, reason.

        Held out by shop; the prior is the precision of the answers whose signature a
        table learned without their shop would not know (what an unseen signature gets).
        Records from a single shop have nothing to hold out and are counted as they are.
        """
        items = [(record.get("business_id", ""), signature(record.get("reason"), record["prediction"].get("type")),
                  record["status"] == "correct")
                 for record in records if record["prediction"].get("type") != "abstain"]
        counts, unknown = in_sample_or_held_out(items)
        table = {k: Trust(*v) for k, v in counts.items()}
        answered, right = (unknown if unknown[0] else
                           [sum(t.answered for t in table.values()), sum(t.correct for t in table.values())])
        return cls(table, right / answered if answered else 0.0)

    def precision(self, key: str) -> Optional[float]:
        """Known precision of a signature, or None when seen too rarely."""
        trust = self.table.get(key)
        if not trust:
            return None
        if trust.answered >= MIN_SUPPORT:
            return trust.precision
        if trust.answered > 0 and trust.correct == 0:
            return 0.0
        return None

    def save(self, path: Path = TRUST_PATH) -> None:
        payload = {"prior": self.prior, "min_support": MIN_SUPPORT,
                   "signatures": {k: [t.answered, t.correct] for k, t in sorted(self.table.items())}}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = TRUST_PATH) -> "TrustTable":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls({k: Trust(*v) for k, v in payload["signatures"].items()}, payload["prior"])


@dataclass
class Route:
    branch: str              # "unsupported", "p0", "llm"
    reason: str
    p0_precision: Optional[float] = None


def route(p0_prediction: dict[str, Any], p0_reason: Optional[str], trust: TrustTable,
          unsupported: Optional[str], llm_available: bool, trust_min: float = TRUST_MIN) -> Route:
    """Which branch answers this question; `unsupported` is the schema guard's finding (§7)."""
    if unsupported:
        return Route("unsupported", unsupported)
    if p0_prediction.get("type") == "abstain":
        return Route("llm" if llm_available else "p0", "P0 has no answer")
    key = signature(p0_reason, p0_prediction.get("type"))
    precision = trust.precision(key)
    if precision is not None and precision >= trust_min:
        return Route("p0", f"trusted P0 solver {key} ({precision:.2f})", precision)
    if not llm_available:
        return Route("p0", f"no LLM; P0 solver {key}", precision)
    return Route("llm", f"P0 solver {key} not trusted ({precision})", precision)
