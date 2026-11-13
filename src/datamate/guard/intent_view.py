"""A second reading of what a question asks, from a noise-invariant sentence encoder.

P0 answers a question with a reason ("planner E5. Total Revenue", "§1/§2 số lượng đơn hàng").
A noisy question can make P0 answer another question than the one asked: an unread word
drops a filter or a period, and the reason says so ("Total Revenue" where an average per
order was asked). This view embeds the question with an encoder trained so that a noisy
question lands where its clean wording does (training_code/src/train_jepa_intent.py: a
JEPA-style predictor from the noisy view to an EMA target of the clean one, plus a pull
toward questions of the same kind), and looks up the nearest train questions. When P0's
kind of answer is not the kind of any close neighbour, P0 is not trusted.

The kind of an answer is its reason with numbers masked and the words of one shop's data
dropped (`reason_class`): words a reason uses in at least three shops' answers stay.

DATAMATE_INTENT_VIEW=0 turns the view off; it is also off when the encoder is not there.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from datamate.question.normalizer import fold

ROOT = Path(__file__).resolve().parents[3]
ENCODER_DIR = Path(os.environ.get("DATAMATE_INTENT_ENCODER", ROOT / "models" / "intent-encoder-latest"))
TAG = re.compile(r"\[[^\]]*\]")
NUMBER = re.compile(r"\d[\d.,/:\-–%]*")
WORD = re.compile(r"[a-z#§]+")
UNINFORMATIVE = frozenset({"other", "planner unlabelled branch", ""})


def reason_words(reason: str) -> list[str]:
    """Folded words of a reason, numbers as "#", tags ("[canonicalized]") dropped."""
    text = NUMBER.sub(" # ", TAG.sub(" ", str(reason or "")))
    return WORD.findall(fold(text))


def reason_class(reason: str, shared: Iterable[str]) -> str:
    """The kind of an answer: its reason's words that several shops' reasons share, in order."""
    keep = shared if isinstance(shared, (set, frozenset)) else frozenset(shared)
    words = [w for w in reason_words(reason) if w in keep]
    return " ".join(words[:12])


def shared_words(reasons_by_shop: dict[str, Iterable[str]], least: int = 3) -> frozenset[str]:
    """Words used in the reasons of at least `least` shops: not names of one shop's data."""
    shops: dict[str, set[str]] = {}
    for shop, reasons in reasons_by_shop.items():
        for reason in reasons:
            for word in reason_words(reason):
                shops.setdefault(word, set()).add(shop)
    return frozenset(w for w, s in shops.items() if len(s) >= least)


def enabled() -> bool:
    return os.environ.get("DATAMATE_INTENT_VIEW", "1") != "0" and (ENCODER_DIR / "bank.json").is_file()


class IntentView:
    """The encoder and the bank of train questions it looks up (their kinds of answer)."""

    def __init__(self, folder: Path = ENCODER_DIR, device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModel.from_pretrained(folder).to(device).eval()
        self.device = device
        bank = json.loads((folder / "bank.json").read_text(encoding="utf-8"))
        self.shared = frozenset(bank["shared"])
        self.classes: list[str] = bank["classes"]
        self.shops: list[str] = bank["shops"]
        self.vectors = torch.load(folder / "bank.pt", map_location=device)
        self.k = int(bank.get("k", 5))
        self.floor = float(bank.get("floor", 0.8))
        # kinds that say what was asked ("other" gathers rare kinds; an unlabelled branch says nothing)
        self.known = frozenset(c for c in self.classes if c not in UNINFORMATIVE)
        self.calibrate(self.k, self.floor)

    def calibrate(self, k: int, floor: float, least: int = 2) -> None:
        """Kinds that answer the same question: one shop's P0 reads "doanh thu" through the
        planner ("Total Revenue"), another's through a §1 rule. Two kinds are the same when
        clean train questions of one have close neighbours (other shops) of the other at
        least `least` times. Learned from the bank itself, with the encoder in use."""
        self.k, self.floor = k, floor
        sims = self.vectors @ self.vectors.T
        pairs: dict[tuple[str, str], int] = {}
        for i in range(len(self.classes)):
            ranked = sorted(((s, j) for j, s in enumerate(sims[i].tolist())
                             if self.shops[j] != self.shops[i]), reverse=True)[:k]
            for s, j in ranked:
                if s >= floor and self.classes[j] != self.classes[i]:
                    key = tuple(sorted((self.classes[i], self.classes[j])))
                    pairs[key] = pairs.get(key, 0) + 1
        self.compatible = frozenset(p for p, n in pairs.items() if n >= least)

    def same_kind(self, a: str, b: str) -> bool:
        return a == b or tuple(sorted((a, b))) in self.compatible

    def embed(self, texts: list[str]):
        torch = self.torch
        batch = self.tokenizer(["query: " + t for t in texts], padding=True, truncation=True,
                               max_length=96, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        return torch.nn.functional.normalize((out * mask).sum(1) / mask.sum(1), dim=-1)

    def neighbours(self, question: str, shop: Optional[str] = None) -> list[tuple[float, str]]:
        """(similarity, kind) of the k nearest train questions of other shops."""
        sims = (self.embed([question])[0] @ self.vectors.T).tolist()
        ranked = sorted(((s, i) for i, s in enumerate(sims) if self.shops[i] != shop), reverse=True)
        return [(s, self.classes[i]) for s, i in ranked[:self.k]]

    def disagrees(self, question: str, reason: str, shop: Optional[str] = None) -> Optional[str]:
        """Why P0's kind of answer is not what the question asks, or None.

        Only when the neighbours are close (above `floor`) and agree on one kind among
        themselves that is not P0's: a lone or far neighbour says too little."""
        kind = reason_class(reason, self.shared)
        if not kind or kind not in self.known:
            return None  # a kind no train answer has, or one that says nothing: no judgement
        near = [(s, c) for s, c in self.neighbours(question, shop) if s >= self.floor and c in self.known]
        if len(near) < max(2, self.k // 2) or any(self.same_kind(c, kind) for _, c in near):
            return None
        top = max(set(c for _, c in near), key=lambda c: sum(1 for _, x in near if x == c))
        if sum(1 for _, x in near if x == top) * 2 <= len(near):
            return None  # the neighbours do not agree among themselves
        return f"intent_view: asked like '{top}', answered '{kind}'"


@lru_cache(maxsize=1)
def get_intent_view() -> Optional[IntentView]:
    if not enabled():
        return None
    try:
        return IntentView()
    except Exception:
        return None
