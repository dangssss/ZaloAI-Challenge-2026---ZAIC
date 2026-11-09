"""Link a product or product-group mention in a question to the shop's own names.

Questions shorten or retype names: "bia tiger lon" for "Bia Tiger 330ml",
"banh croissant" for "Bánh croissant", "efticol 0,9% lốc 10 lọ". A candidate
name matches when every distinctive word of the name (not a packaging word,
not a number) is in the question; numbers and packaging words only add score.
Two candidates with the same best score are reported as ambiguous instead of
picking one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from datamate.question.normalizer import UNIT_WORDS, fold_tokens
from datamate.question.synonyms import variants

# Words that describe packaging or size, not which product it is.
GENERIC_WORDS = UNIT_WORDS | {"x", "ml", "mg", "g", "gr", "kg", "lit", "size", "loai", "goi", "hop", "va", "co"}


@dataclass
class LinkResult:
    name: Optional[str]
    score: int = 0
    ambiguous: list[str] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)  # other spellings of the same name in the data

    @property
    def linked(self) -> bool:
        return self.name is not None and not self.ambiguous


def _parts(name: str) -> tuple[set[str], set[str]]:
    tokens = fold_tokens(name)
    required = {t for t in tokens if t not in GENERIC_WORDS and not any(ch.isdigit() for ch in t)}
    optional = set(tokens) - required
    return required, optional


def _preferred(spellings: list[str]) -> str:
    """Spelling to report: one written with Vietnamese marks and mixed case if any."""
    return sorted(spellings, key=lambda s: (s.isupper(), s == s.encode("ascii", "ignore").decode(), s))[0]


def link(question_folded: str, names: Iterable[str]) -> LinkResult:
    """`_link`, then with the other region's words ("pho mat" / "pho mai") when nothing matched."""
    names = list(names)
    found = _link(question_folded, names)
    if found.name is not None:
        return found
    for variant in variants(question_folded):
        found = _link(variant, names)
        if found.name is not None:
            return found
    return found


def _link(question_folded: str, names: Iterable[str]) -> LinkResult:
    """Best name whose distinctive words all appear in the folded question.

    Spellings that differ only in marks or case are one name (rulebook §8). A
    name whose distinctive words are very short ("Đá 1x2": "da" also folds
    "đã") must also match one of its numbers.
    """
    words = set(question_folded.split())
    groups: dict[tuple[str, ...], list[str]] = {}
    for name in names:
        if name:
            groups.setdefault(tuple(fold_tokens(name)), []).append(name)
    scored: dict[tuple[str, ...], int] = {}
    for key in groups:
        required, optional = _parts(" ".join(key))
        if not required or not required <= words:
            continue
        matched_optional = optional & words
        if sum(len(t) for t in required) < 4 and not matched_optional:
            continue
        scored[key] = 2 * len(required) + len(matched_optional)
    if not scored:
        return LinkResult(None)
    best = max(scored.values())
    top = sorted(key for key, score in scored.items() if score == best)
    names_top = [_preferred(groups[key]) for key in top]
    if len(top) > 1:
        return LinkResult(names_top[0], best, ambiguous=names_top)
    return LinkResult(names_top[0], best, variants=sorted(groups[top[0]]))


def product_names(ws: object) -> list[str]:
    """Product names known for a workspace: sales lines and canonical views."""
    names: set[str] = set()
    sales = (getattr(ws, "tables", {}) or {}).get("sales")
    if sales is not None and "_product" in sales:
        names.update(sales["_product"].dropna().astype(str).unique())
    views = getattr(ws, "_canonical_views", None)
    if views is not None:
        for frame in views.views.values():
            if "product" in frame:
                names.update(frame["product"].dropna().astype(str).unique())
    return sorted(n for n in names if n.strip() and n.lower() not in {"nan", "none"})
