"""P0 answers whose kind contradicts what the question asks are withheld.

app.planner picks its branch by keywords, so a few words with two meanings send a
question to the wrong branch. Three contradictions are checked; each one caught only
wrong answers on train and withheld no right one:

  order_status   the answer counts cancelled / returned orders, but the question has
                 no word about order status ("đơn trả bằng chuyển khoản" is about how
                 the order was paid, not a returned order);
  two_values     the question asks two values ("lần lượt", "bên nào", two "bao nhiêu"),
                 the answer is one number;
  stock_change   the question asks purchases minus sales ("số nhập trừ số bán"), the
                 answer comes from a branch that never reads purchases.

A withheld answer becomes abstain, so the question goes to the LLM.
"""

from __future__ import annotations

import re
from typing import Optional

from demo_lab.question.normalizer import fold_tokens

STATUS_REASON = re.compile(r"cancel|return|refund|huy|tra hang", re.IGNORECASE)
STATUS_WORDS = re.compile(r"\b(huy|hoan|tra hang|tra lai|doi tra|bom|that bai|khong thanh cong|tra ve)\b")
TWO_VALUES = re.compile(r"\blan luot\b|\bben nao\b|bao nhieu.*\b(va|con)\b.*bao nhieu|bao nhieu.*,.*bao nhieu")
STOCK_CHANGE = re.compile(r"\bnhap\b.*\btru\b.*\bban\b|\bban\b.*\btru\b.*\bnhap\b")
PURCHASE_REASON = re.compile(r"purchase|nhap|import", re.IGNORECASE)
SCALAR_TYPES = ("number", "percent")


def contradiction(question: str, answer_type: Optional[str], reason: Optional[str]) -> Optional[str]:
    """Why the P0 answer does not answer the question, or None when nothing contradicts it."""
    if answer_type in (None, "abstain", "unanswerable"):
        return None
    words, reason = " ".join(fold_tokens(question)), reason or ""
    if STATUS_REASON.search(reason) and not STATUS_WORDS.search(words):
        return "order_status"
    if answer_type in SCALAR_TYPES and TWO_VALUES.search(words):
        return "two_values"
    if STOCK_CHANGE.search(words) and not PURCHASE_REASON.search(reason):
        return "stock_change"
    return None
