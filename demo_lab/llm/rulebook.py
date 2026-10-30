"""Rules of the current question set's rulebook, and the few most relevant to a question.

Every question set ships its own rulebook.md; industry rules (§6) differ between
sets. The parser prompt carries the rules that share the most words with the
question, so a rule for a kind of shop never seen in development still reaches
the model.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from demo_lab.question.normalizer import fold_tokens

# Very common words carry no signal for choosing a rule.
STOP_WORDS = {"la", "cua", "va", "cac", "mot", "khong", "co", "cho", "theo", "trong", "thi", "duoc", "nhu", "voi",
              "tu", "den", "het", "ngay", "so", "khi", "nay", "do", "moi", "gom", "tinh", "bao", "nhieu", "nao"}


@dataclass(frozen=True)
class Rule:
    section: str
    name: str
    text: str

    def render(self) -> str:
        return f"[{self.section}] {self.name}: {self.text}"


def _clean(text: str) -> str:
    return re.sub(r"\*\*|`", "", text).strip()


def parse_rulebook(text: str) -> list[Rule]:
    """Table rows and bullet points of a rulebook, with their section heading."""
    rules, section, subsection = [], "", ""
    for line in text.splitlines():
        heading = re.match(r"^(#{2,3})\s+(.*)", line)
        if heading:
            if heading.group(1) == "##":
                section, subsection = _clean(heading.group(2)), ""
            else:
                subsection = _clean(heading.group(2))
            continue
        label = f"{section} / {subsection}" if subsection else section
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if len(cells) >= 2 and not set(cells[0]) <= set("-: ") and cells[0] not in ("Luật", "Cách nói", "Cách ghi", "Từ", "type"):
            rules.append(Rule(label, _clean(cells[0]), _clean(" | ".join(cells[1:]))))
        elif line.startswith("- ") and section:
            rules.append(Rule(label, "", _clean(line[2:])))
    return rules


@lru_cache(maxsize=4)
def load_rules(path: str) -> tuple[Rule, ...]:
    return tuple(parse_rulebook(Path(path).read_text(encoding="utf-8")))


def _tokens(text: str) -> list[str]:
    return [t for t in fold_tokens(text) if t not in STOP_WORDS and len(t) > 1]


def relevant_rules(question: str, rules: tuple[Rule, ...], k: int = 5) -> list[Rule]:
    """The k rules scoring highest on shared words (idf-weighted, rule name counted twice)."""
    docs = [_tokens(f"{r.name} {r.name} {r.text}") for r in rules]
    frequency = Counter(t for doc in docs for t in set(doc))
    asked = set(_tokens(question))
    def score(doc: list[str]) -> float:
        return sum(math.log(1 + len(docs) / frequency[t]) for t in set(doc) & asked)
    ranked = sorted(range(len(rules)), key=lambda i: -score(docs[i]))
    return [rules[i] for i in ranked[:k] if score(docs[i]) > 0]
