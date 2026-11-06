"""Northern and Southern words for the same thing, for linking item names.

A question may call an item by the other region's word: "Lạc rang muối" for the
shop's "Đậu phộng rang muối", "Đậu phụ rán giòn" for "Đậu hũ chiên giòn", "Hoa quả
nghiền" for "Trái cây nghiền", "Cốc sạc" for "Củ sạc". The pairs below are ordinary
Vietnamese vocabulary (folded, without marks); they are tried only after the name
the question writes has matched nothing.
"""

from __future__ import annotations

import itertools
import re

PAIRS = (
    ("lac", "dau phong"), ("dau phu", "dau hu"), ("ran", "chien"), ("lon", "heo"), ("ngao", "ngheu"),
    ("hoa qua", "trai cay"), ("qua", "trai"), ("gang tay", "bao tay"), ("tat", "vo"), ("coc sac", "cu sac"),
    ("ke", "gia do"), ("bat", "chen"), ("ngo", "bap"), ("vung", "me"), ("xi dau", "nuoc tuong"),
    ("mi chinh", "bot ngot"), ("thia", "muong"), ("bong ngo", "bap rang"), ("dua chuot", "dua leo"),
    ("rau mui", "ngo ri"), ("hanh tay", "cu hanh"), ("roi", "man"), ("pho mat", "pho mai"),
)
MAX_VARIANTS = 64


def _swaps(text: str) -> list[tuple[str, str]]:
    """(word in the text, other region's word) for every pair the text contains."""
    found = []
    for a, b in PAIRS:
        for this, other in ((a, b), (b, a)):
            if this != other and re.search(rf"(?<![a-z0-9]){re.escape(this)}(?![a-z0-9])", text):
                found.append((this, other))
    return found


def variants(folded: str) -> list[str]:
    """The folded phrase with regional words swapped, one or several at a time (the phrase itself excluded)."""
    swaps = _swaps(folded)
    out: list[str] = []
    for size in range(1, len(swaps) + 1):
        for combo in itertools.combinations(swaps, size):
            text = folded
            for this, other in combo:
                text = re.sub(rf"(?<![a-z0-9]){re.escape(this)}(?![a-z0-9])", other, text)
            if text != folded and text not in out:
                out.append(text)
            if len(out) >= MAX_VARIANTS:
                return out
    return out
