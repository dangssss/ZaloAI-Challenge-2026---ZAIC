"""k-NN Question Template Router over verified SME training corpus.

Replaces slow/unreliable generative LLM canonicalization with ultra-fast (~0.3ms),
zero-hallucination semantic template matching.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple

from datamate.question.normalizer import fold, normalize_question, strip_conversational_noise

logger = logging.getLogger(__name__)

# The train questions as packaged (training_code/data_generation/build_templates.py): the
# image has no train/ folder, and a path relative to the working folder found none there.
DEFAULT_TRAIN_QUESTIONS = Path(__file__).resolve().parents[1] / "resources" / "template_questions.json"

# Words a template may add or drop without asking another question: question words, the
# shop, connectors, and the ways of saying "up or down" and "last year".
FILLER = frozenset("""
    bao nhieu may la thi co khong ko hong ha vay nhe nhi oi ta a roi do the
    cua hang quan tiem shop minh toi cho biet xem giup
    mat mon sp san pham
    voi vs so trong tu den duoc dc da dang het tinh mot
    tang giam len xuong hay hon kem thay doi lien ngoai
""".split())
PHRASES = ((re.compile(r"\bthang (\d{1,2}) nam (\d{4})\b"), r"thang \1/\2"),
           (re.compile(r"\bbinh quan\b"), "trung binh"),
           (re.compile(r"\bphan tram\b"), "%"))
NUMBER = re.compile(r"\d+(?:[/.,]\d+)*")


def _slots(question: str) -> tuple[list[str], set[str]]:
    """Numbers and dates (6/26 = 6/2026, 06 = 6, "%" counted as one) and the other words."""
    text = fold(normalize_question(question).text)
    for pattern, replacement in PHRASES:
        text = pattern.sub(replacement, text)
    numbers = []
    for token in NUMBER.findall(text):
        if "/" not in token:
            numbers.append(str(int(re.sub(r"[.,]", "", token))))  # 38.000 = 38000
            continue
        parts = [str(int(p)) for p in re.split(r"[/.,]", token)]
        if len(parts) == 2 and len(token.split("/")[1]) == 2:
            parts[1] = "20" + parts[1]  # month/yy
        numbers.append("/".join(parts))
    numbers += ["%"] * text.count("%")
    return sorted(numbers), set(re.findall(r"[a-z]+", NUMBER.sub(" ", text)))


def same_slots(question: str, template: str) -> bool:
    """The template asks for the same periods, numbers and things as the question.

    Jaccard similarity alone matched "tháng 6/26 so với tháng 6/25" to a month-over-month
    template about 6/2025, and a total debt to a template dated another day.
    """
    q_numbers, q_words = _slots(question)
    t_numbers, t_words = _slots(template)
    return q_numbers == t_numbers and not ((q_words ^ t_words) - FILLER)


class TemplateRouter:
    """k-NN question retriever and template-based canonicalizer."""

    def __init__(self, questions_path: Optional[Path] = None):
        self.questions_path = questions_path or DEFAULT_TRAIN_QUESTIONS
        self._templates: List[dict[str, Any]] = []
        self._loaded = False

    def load(self) -> bool:
        if self._loaded:
            return True
        if not self.questions_path.exists():
            logger.warning("TemplateRouter: questions file %s not found", self.questions_path)
            return False
        try:
            text = Path(self.questions_path).read_text(encoding="utf-8")
            if Path(self.questions_path).suffix == ".json":  # a list of question texts
                items = [{"question": question} for question in json.loads(text)]
            else:  # questions.jsonl rows
                items = [json.loads(line) for line in text.splitlines() if line.strip()]
            for item in items:
                q_text = item.get("question", "")
                q_norm = normalize_question(q_text).text
                q_fold = fold(q_norm)
                tokens = set(re.findall(r"\w+", q_fold))
                self._templates.append({
                    "id": item.get("id"),
                    "business_id": item.get("business_id"),
                    "raw": q_text,
                    "normalized": q_norm,
                    "tokens": tokens,
                })
            self._loaded = True
            logger.info("TemplateRouter loaded %d templates", len(self._templates))
            return True
        except Exception as err:
            logger.warning("TemplateRouter failed to load: %s", err)
            return False

    def route(self, question: str, top_k: int = 1) -> List[Tuple[float, dict[str, Any]]]:
        """Find the top-K most similar canonical question templates (any shop: no logic keys on a shop)."""
        if not self.load() or not question:
            return []
        q_norm = normalize_question(question).text
        q_fold = fold(q_norm)
        q_tokens = set(re.findall(r"\w+", q_fold))
        if not q_tokens:
            return []

        candidates = self._templates
        scored = []
        for cand in candidates:
            c_tokens = cand["tokens"]
            intersection = len(q_tokens & c_tokens)
            union = len(q_tokens | c_tokens)
            jaccard = intersection / union if union > 0 else 0.0
            if jaccard > 0:
                scored.append((jaccard, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def canonicalize(self, question: str, min_score: float = 0.35, top_k: int = 5) -> Optional[str]:
        """The nearest template that asks the same question, or None.

        The template is answered in place of the question, so its own dates, numbers and
        names would be answered too: only a template with the question's slots and no other
        content words is used (see same_slots).
        """
        for score, cand in self.route(question, top_k=top_k):
            if score < min_score:
                break
            if same_slots(question, cand["raw"]):
                return cand.get("raw")
        return None


_GLOBAL_ROUTER: Optional[TemplateRouter] = None


def get_template_router() -> TemplateRouter:
    """Singleton getter for TemplateRouter."""
    global _GLOBAL_ROUTER
    if _GLOBAL_ROUTER is None:
        _GLOBAL_ROUTER = TemplateRouter()
        _GLOBAL_ROUTER.load()
    return _GLOBAL_ROUTER
