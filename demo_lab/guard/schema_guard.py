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
    unmarked: Optional[re.Pattern] = None  # asked only by a question typed without marks ("ly do" = "ly đó")


def _concept(name: str, asked: str, recorded: str, unmarked: Optional[str] = None) -> Concept:
    return Concept(name, re.compile(asked), re.compile(recorded), re.compile(unmarked) if unmarked else None)


CONCEPTS = (
    _concept("giới tính khách", r"\bkhach(?: hang)? (?:nam|nu)\b|\bgioi tinh\b", r"\bgioi tinh\b|\bgender\b|\bsex\b"),
    _concept("địa chỉ khách", r"\bkhach(?: hang)?(?: nha)?(?: o)? (?:duong|pho|phuong|quan|huyen)\b|\bdia chi\b",
             r"\bdia chi\b|\baddress\b|\bduong pho\b|\bphuong\b|\bquan huyen\b"),
    # Read with marks: "trả vì" asks a reason, "trả ví điện tử" is a payment method; without
    # marks only "lý do", "vì sao", "tại sao" ask one.
    _concept("lý do huỷ / trả", r"\b(?:hủy|huỷ|trả|trả hàng|trả lại)(?: (?!vì\b|bởi\b)\w+){0,2} (?:vì|bởi)\b|\b(?:hủy|huỷ|trả lại) do\b|"
                                r"\b(?:lý do|vi sao|vì sao|tai sao|tại sao)\b",
             r"\bly do\b|\breason\b|\bnguyen nhan\b", unmarked=r"\bly do\b"),
    # Opinions the books do not hold; the rulebook defines "chăm chỉ", "trung thành", "sộp",
    # "ưa chuộng", "đắt khách" ... by counts, so those are not here.
    _concept("đánh giá chủ quan", r"\b(?:chat luong (?:tot|cao) nhat|ngon nhat|uy tin|dang tin cay|tin cay|tin tuong|than thien|"
                                  r"nhiet tinh|dep nhat|tay nghe|xin nhat|hai long nhat|kho chieu|kho chiu|"
                                  r"khó tính|kỹ tính|dễ tính|khó chiều|khó chịu)\b|"
                                  r"(?<!trong\s)(?<!nhap\s)(?<!xuat\s)\b(?:kho tinh nhat|ky tinh nhat|de tinh nhat|(?:khach|nguoi|ai|nhan vien|ban)\s+(?:\w+\s+){0,2}(?:kho tinh|ky tinh|de tinh))\b",
             r"\bdanh gia\b|\brating\b|\bnhan xet\b|\bdiem hai long\b"),
    _concept("đánh giá nhân viên", r"\b(?:khen|che|phan nan|than phien|tan tam|le phep|chu dao|thai do|hai long)\b",
             r"\bdanh gia\b|\bphan hoi\b|\bfeedback\b|\brating\b|\bnhan xet\b"),
    # The hour of a sale: a book that writes only the day ("Ngày đặt hàng: ngày bán") has none.
    _concept("giờ bán", r"\b(?:may|bao nhieu) gio\b|\bkhung gio\b|\bgio nao\b|\bgio cao diem\b|\bluc may gio\b",
             r"\bgio\b|\bthoi diem\b|\bthoi gian\b|\bhour\b|\btime\b|\bca (?:lam|ban)\b"),
    _concept("liều dùng",r"\blieu(?: dung| luong)?\b|\buong moi lan\b|\bmoi lan uong\b|\bcach dung\b",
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
    marked = question.lower()
    texts = None
    for concept in CONCEPTS:
        plain = marked == folded  # typed without Vietnamese marks
        if not (concept.asked.search(folded) or concept.asked.search(marked)
                or (plain and concept.unmarked is not None and concept.unmarked.search(folded))):
            continue
        texts = texts if texts is not None else _column_texts(profile)
        if not any(concept.recorded.search(text) for text in texts):
            return concept.name
    return None
