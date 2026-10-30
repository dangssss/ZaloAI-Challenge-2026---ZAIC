"""Schema guard: does the shop record what the question needs? (rulebook §7)

"Không có dữ liệu khác với bằng 0": a question about information the shop does
not record is unanswerable, not 0, and is not inferred from other columns.

Each concept below is a kind of information some shops keep and others do not.
The question names the concept; the shop records it when one of its columns
(name or organiser description, any table) carries it. Nothing here is tied to
a shop or an industry: the answer comes from the shop's own schema.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from demo_lab.question.normalizer import fold
from demo_lab.ingest.shop_profile import ShopProfile


@dataclass(frozen=True)
class Concept:
    name: str
    asked: re.Pattern       # on the folded question
    recorded: re.Pattern    # on a folded column name or description


def _concept(name: str, asked: str, recorded: str) -> Concept:
    return Concept(name, re.compile(asked), re.compile(recorded))


CONCEPTS = (
    _concept("giới tính khách", r"\bkhach(?: hang)? (?:nam|nu)\b|\bgioi tinh\b", r"\bgioi tinh\b|\bgender\b|\bsex\b"),
    _concept("địa chỉ khách", r"\bkhach(?: hang)?(?: nha)?(?: o)? (?:duong|pho|phuong|quan|huyen)\b|\bdia chi\b",
             r"\bdia chi\b|\baddress\b|\bduong pho\b|\bphuong\b|\bquan huyen\b"),
    _concept("lý do huỷ / trả", r"\b(?:huy|tra|tra hang|tra lai) (?:vi|do|boi)\b|\bly do\b",
             r"\bly do\b|\breason\b|\bnguyen nhan\b"),
    _concept("đánh giá nhân viên", r"\b(?:khen|che|phan nan|than phien|tan tam|le phep|chu dao|thai do|hai long)\b",
             r"\bdanh gia\b|\bphan hoi\b|\bfeedback\b|\brating\b|\bnhan xet\b"),
    _concept("liều dùng", r"\blieu(?: dung| luong)?\b|\buong moi lan\b|\bmoi lan uong\b|\bcach dung\b",
             r"\blieu\b|\bcach dung\b|\bdosage\b"),
)


def _column_texts(profile: ShopProfile) -> list[str]:
    texts = []
    for table in profile.tables.values():
        for column in table.columns:
            texts.append(fold(column.name.replace("_", " ")))
            if column.description:
                texts.append(fold(column.description))
    return texts


def missing_information(question: str, profile: ShopProfile) -> Optional[str]:
    """The concept the question asks about that no column of the shop records, or None."""
    folded = fold(question)
    texts = None
    for concept in CONCEPTS:
        if not concept.asked.search(folded):
            continue
        texts = texts if texts is not None else _column_texts(profile)
        if not any(concept.recorded.search(text) for text in texts):
            return concept.name
    return None
