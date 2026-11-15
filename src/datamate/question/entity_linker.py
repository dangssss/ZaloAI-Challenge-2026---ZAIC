"""Link a product or product-group mention in a question to the shop's own names.

Questions shorten or retype names: "bia tiger lon" for "Bia Tiger 330ml",
"banh croissant" for "Bánh croissant", "efticol 0,9% lốc 10 lọ". A candidate
name matches when every distinctive word of the name (not a packaging word,
not a number) is in the question; numbers and packaging words only add score.
Two candidates with the same best score are reported as ambiguous instead of
picking one.
"""

from __future__ import annotations

import re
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


def link_value(value_folded: str, names: Iterable[str]) -> LinkResult:
    """A name the parser copied from the question (a filter value): `link`, then through one slip.

    The parser copies the question's words as they are, slips included: "Rau muống xàp
    tỏi", "Nhuoc ep cam (M)", "BiaHeineken 330ml". When no name matches as written, one
    distinctive word of a name may be one letter off, or two of its words written as one, or
    the value may be the name with its last words cut off (`_cut`). Only for a value already cut out of the question; a whole question has too many words
    one letter from some name's word ("sữa đặc" in "... sua ... dat").
    """
    names = list(names)
    found = link(value_folded, names)
    if found.name is not None:
        return found
    return _link(value_folded, names, slips=True)


_GLUED = re.compile(r"^(\d+)([a-z]+)$")
_SIZE = re.compile(r"^(\d+(?:x\d+)?)([a-z]+)$")


def _loose_words(text: str) -> list[str]:
    return [t for t in dict.fromkeys(fold_tokens(text)) if t not in GENERIC_WORDS and not t.isdigit() and len(t) >= 2]


def _sizes(text: str) -> dict[str, str]:
    """Unit → number of the sizes a name is written with ("180mg", "40x80mm")."""
    return {m.group(2): m.group(1) for t in fold_tokens(text) if (m := _SIZE.match(t))}


def link_loose(value: str, names: Iterable[str]) -> LinkResult:
    """The one product name a parser value holds most of, when no name links as written or through one slip.

    The value keeps three in five of the name's words or more, two of them at least and one of
    four letters, a word one letter off counting ("son maxilite o nha 18L" for "Sơn Maxilite
    trong nhà 18L", "Popsan siro ho chai 100ml" for "Prospan ..."), and at most a third of its
    own words outside the name; a size the value gives must be the name's ("60mg" is not
    "180mg"). Two names held equally are ambiguous. Products only: people's names share
    their words ("Nguyễn Văn An", "Nguyễn Văn Anh"). Over the train shops it linked no other
    shop's product (5354 tried) and 434 own names with a word dropped, none wrongly.
    """
    words = _loose_words(value)
    held = set(words) | {m.group(2) for t in words if (m := _GLUED.match(t))}  # "2ty" holds "ty"
    sized = _sizes(value)
    scored: list[tuple[float, int, str]] = []
    for name in names:
        own = _loose_words(name)
        if len(own) < 2:
            continue
        if any(unit in sized and number != sized[unit] for unit, number in _sizes(name).items()):
            continue
        hits = [t for t in own if t in held or (len(t) >= 4 and any(len(w) >= 4 and one_edit(t, w) for w in held))]
        if len(hits) < 2 or not any(len(t) >= 4 for t in hits) or len(hits) < 0.6 * len(own):
            continue
        outside = [w for w in words if w not in own and not any(len(w) >= 4 and one_edit(w, t) for t in own)]
        if len(outside) <= max(1, len(words) // 3):
            scored.append((len(hits) / len(own), len(hits), name))
    if not scored:
        return LinkResult(None)
    scored.sort(key=lambda s: (-s[0], -s[1], s[2]))
    top = [name for share, count, name in scored if (share, count) == scored[0][:2]]
    if len({_key(name) for name in top}) > 1:
        return LinkResult(_preferred(top), scored[0][1], ambiguous=top)
    return LinkResult(_preferred(top), scored[0][1], variants=sorted(top))


def _key(name: str) -> str:
    return " ".join(fold_tokens(name))


def one_edit(a: str, b: str) -> bool:
    """One letter added, dropped, changed or two neighbours swapped; three letters or more, no digits."""
    if a == b or min(len(a), len(b)) < 3 or abs(len(a) - len(b)) > 1 or any(ch.isdigit() for ch in a + b):
        return False
    if len(a) == len(b):
        off = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(off) == 1 or (len(off) == 2 and off[1] == off[0] + 1 and a[off[0]] == b[off[1]] and a[off[1]] == b[off[0]])
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def short_edit(a: str, b: str) -> bool:
    """A two-letter word one letter off its word: "ep" / "nep", "ia" / "la" (no digits)."""
    if a == b or min(len(a), len(b)) != 2 or max(len(a), len(b)) > 3 or any(ch.isdigit() for ch in a + b):
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _slipped(key: tuple[str, ...], required: set[str], words: set[str]) -> bool:
    """The name and the value differ in one word: one letter off ("xàp" / "xào"), or two
    neighbouring words of the name written as one ("biaheineken"). Every other distinctive
    word is the same on both sides, so "rau mung xap toi" (two slips) is no name and a
    name lacking a word of the value is not it. A name of one distinctive word needs five
    letters to be read through a slip; a word of two letters ("ếp cái hoa vàng", "bò iá
    lốt nướng") only in a name whose two other distinctive words are written right."""
    missing = required - words
    extra = {w for w in words - set(key) if w not in GENERIC_WORDS and not any(ch.isdigit() for ch in w)}
    if len(missing) == 1 and len(extra) == 1:
        want, got = next(iter(missing)), next(iter(extra))
        if (len(required) > 1 or len(want) >= 5) and one_edit(want, got):
            return True
        if len(required) >= 3 and short_edit(want, got):
            return True
    return len(extra) == 1 and any(a in required and b in required and a + b in extra and missing <= {a, b}
                                   for a, b in zip(key, key[1:]))


def _cut(key: tuple[str, ...], value: tuple[str, ...]) -> bool:
    """The value is the name's first words in order, its last words cut off: "gofen 400 hop 5
    vi x 10 vien" for "... viên nang", "bo den tuyp led t8 1 2m 18w" for "... 18W Rạng Đông".
    Four words or more, or a name of four words or more without its last word ("rau muong xao"),
    one of them distinctive; a bare start ("bộ đèn tuýp" of a name of nine words) is no cut name."""
    n = len(value)
    if n >= len(key) or key[:n] != value or (n < 4 and not (n == len(key) - 1 >= 3)):
        return False
    return sum(1 for t in value if t not in GENERIC_WORDS and not any(ch.isdigit() for ch in t)) >= 1


def _link(question_folded: str, names: Iterable[str], slips: bool = False) -> LinkResult:
    """Best name whose distinctive words all appear in the folded question.

    Spellings that differ only in marks or case are one name (rulebook §8). A
    name whose distinctive words are very short ("Đá 1x2": "da" also folds
    "đã") must also match one of its numbers. With `slips`, a name the value
    begins (`_cut`) is taken first; otherwise only names read through one slip
    (`_slipped`) are scored.
    """
    words = set(question_folded.split())
    groups: dict[tuple[str, ...], list[str]] = {}
    for name in names:
        if name:
            groups.setdefault(tuple(fold_tokens(name)), []).append(name)
    if slips:  # a name with its last words cut: the one name it begins, or every one when several do
        value = tuple(fold_tokens(question_folded))
        cut = sorted(key for key in groups if _cut(key, value))
        if cut:
            top = [_preferred(groups[key]) for key in cut]
            if len(cut) > 1:
                return LinkResult(top[0], len(value), ambiguous=top)
            return LinkResult(top[0], len(value), variants=sorted(groups[cut[0]]))
    scored: dict[tuple[str, ...], int] = {}
    for key in groups:
        required, optional = _parts(" ".join(key))
        if not required or not (_slipped(key, required, words) if slips else required <= words):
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
