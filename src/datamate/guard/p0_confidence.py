"""How likely a trusted P0 answer is right, read from the question itself.

The trust table (router.py) gives each solver signature its precision on the train shops,
whose questions are mostly well typed. The same solver meeting a mangled question is right
far less often. A logistic model gives a probability per question from cheap signs:
- the signature's precision and support;
- words the normalizer could not read, and the repairs it made;
- unmarked text and words no train question uses;
- a canon rewrite;
- the answer's type and whether a period was found;
- words the solver never met in its right answers on the train shops ("trung bình mỗi đơn",
  "nhân viên", "30 ngày" asked of a solver that sums all sales): the part of the question it
  most likely skipped.

The model is learned on P0 answers of the train shops (training_code/p0_confidence.py).
Below the threshold, the answer goes to the LLM cross-check (pipeline._trusted_p0). No LLM
call is made to compute it, so a question read cleanly still costs nothing.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from datamate.paths import RESOURCES
from datamate.question.normalizer import fold

CONFIDENCE_PATH = RESOURCES / "p0_confidence.json"
WORDS_PATH = RESOURCES / "p0_signature_words.json"
MET_SHOPS = 2  # a solver has met a word when right answers of two shops used it
VOCAB_PATH = RESOURCES / "question_vocab.json"

# Repairs grouped by how far they move the text: spelling slips, the context speller's
# guesses, shorthand that only expands.
SLIP_RULES = {"typo", "telex", "glued"}
GUESS_RULES = {"context", "real_word", "tone"}
TYPES = ("number", "percent", "list", "string", "date", "boolean", "table", "unanswerable")
MARKS = re.compile(r"[^\x00-\x7f]")


def _logit(p: float) -> float:
    p = min(max(p, 0.5), 0.999)
    return math.log(p / (1 - p))


def words(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", fold(text).replace("_", " ")) if t]


def features(question: str, normalized: str, changes: Iterable[str], unknown: Iterable[str], reason: Optional[str],
             answer_type: Optional[str], precision: Optional[float], support: int, has_period: bool,
             vocab: Optional[set[str]] = None, met: Optional[Callable[[str], bool]] = None) -> dict[str, float]:
    """The signs of one P0 answer; `changes` are the normalizer's rule names, `met(word)` whether
    the answer's solver met the word in right answers."""
    changes, unknown, reason = list(changes), list(unknown), str(reason or "")
    tokens = words(question)
    oov = [t for t in tokens if vocab is not None and t not in vocab and len(t) > 1]
    n = max(len(tokens), 1)
    novel = [t for t in set(words(normalized)) if len(t) > 1 and met is not None and not met(t)]
    feats = {
        "precision": _logit(precision if precision is not None else 0.95),
        "support": math.log1p(support),
        "unknown": float(len(unknown)),
        "slips": float(sum(rule in SLIP_RULES for rule in changes)),
        "guesses": float(sum(rule in GUESS_RULES for rule in changes)),
        "other_changes": float(sum(rule not in SLIP_RULES | GUESS_RULES for rule in changes)),
        "changed_share": len(changes) / n,
        "oov_share": len(oov) / n,
        "unmarked": float(not MARKS.search(question)),
        "tokens": math.log(n),
        "canon": float("[canonicalized" in reason),
        "canon_over": float("canonicalized over" in reason),
        "planner": float(reason.startswith("planner")),
        "no_period": float(not has_period),
        "novel": math.log1p(len(novel)),
        "novel_question_words": math.log1p(sum(t in (vocab or ()) for t in novel)),
    }
    for kind in TYPES:
        feats[f"type_{kind}"] = float(answer_type == kind)
    return feats


@dataclass
class Confidence:
    names: list[str]
    mean: list[float]
    scale: list[float]
    weights: list[float]
    bias: float
    threshold: float

    def probability(self, feats: dict[str, float]) -> float:
        z = self.bias + sum(w * (feats.get(name, 0.0) - m) / s
                            for name, m, s, w in zip(self.names, self.mean, self.scale, self.weights))
        return 1 / (1 + math.exp(-z))

    def doubts(self, feats: dict[str, float]) -> bool:
        return self.probability(feats) < self.threshold

    def save(self, path: Path = CONFIDENCE_PATH, **notes: Any) -> None:
        payload = {"names": self.names, "mean": self.mean, "scale": self.scale, "weights": self.weights,
                   "bias": self.bias, "threshold": self.threshold, **notes}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CONFIDENCE_PATH) -> Optional["Confidence"]:
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload["names"], payload["mean"], payload["scale"], payload["weights"],
                   payload["bias"], payload["threshold"])


_VOCAB: Optional[set[str]] = None
_WORDS: Optional[dict[str, set[str]]] = None


def signature_words() -> dict[str, set[str]]:
    """Per solver signature, the words its right answers used on MET_SHOPS train shops or more."""
    global _WORDS
    if _WORDS is None:
        _WORDS = ({k: set(v) for k, v in json.loads(WORDS_PATH.read_text(encoding="utf-8")).items()}
                  if WORDS_PATH.exists() else {})
    return _WORDS


def question_vocab() -> set[str]:
    """Folded words of the train questions (the normalizer's own vocabulary)."""
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = set(json.loads(VOCAB_PATH.read_text(encoding="utf-8")))
    return _VOCAB
