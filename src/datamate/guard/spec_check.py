"""Does the parser's spec read the question's own words? A check per question, before the LLM gate.

The gate (llm_trust.py) judges an answer by its engine status ("dpc:value:revenue" is right
98.75% of the time on train), so a spec that answers another question passes it: "nhóm X
bán mấy ly" answered with the group's revenue, "nhóm X món nào nhiều ly nhất" with no group
filter, "mấy ly vậy" with a size filter the question never named. Each rule here names a word of the question the spec contradicts or a value it made up:

  money_for_count   the question counts (bao nhiêu ly / khách / đơn ...) and every measure is money
  group_unfiltered  the question names "nhóm X" and the spec neither filters nor groups by a column
  value_not_asked   a filter value shares no word with the question
  date_not_asked    a measure's date (params.date) holds a day or month the question never
                    writes: "lên 35.000 đồng/ly" read as {"date": "2026-08-21"}, a day picked
                    from nowhere, where the question gives the new price (params.new_price).
                    On the train runs every such price-change date was wrong (9 of 9).
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.question.normalizer import UNIT_WORDS, fold, fold_tokens

MONEY_METRICS = {
    "revenue", "gross_profit", "net_profit", "avg_order_value", "unit_price_on_day", "purchase_amount",
    "avg_import_price", "stock_value", "cash_received", "expiring_stock_value", "debt_outstanding", "debt_added",
    "debt_repaid", "debt_age_amount",
}
# "bao nhiêu phần trăm" is a share, not a count
COUNTED = sorted((UNIT_WORDS - {"phan"}) | {"khach", "don", "mat hang", "mon", "san pham", "lan", "phieu", "nguoi"},
                 key=len, reverse=True)
_COUNTED = "|".join(re.escape(word) for word in COUNTED)
ASKS_COUNT = re.compile(rf"\b(?:bao nhieu|bnhiu|bn|may)\s+(?:{_COUNTED})\b|\bnhieu\s+(?:{_COUNTED})\s+nhat\b")
MONEY_WORDS = re.compile(r"\b(?:tien|doanh thu|doanh so|loi nhuan|lai|gia|von|dong|vnd|trieu|nghin|ngan)\b")
# "nhóm cà phê", not "mỗi nhóm bao nhiêu", "nhóm 0–7 ngày", "nhóm tuổi nợ" (§4 debt age)
NAMES_GROUP = re.compile(r"\bnhom\s+(?!(?:nao|gi|nay|bao|co|nhieu|tuoi|la|thi|do|hang nao|khach)\b|\d)[a-z]+")
DEBT_AGE = re.compile(r"\btuoi no\b")
GROUP_COLUMNS = re.compile(r"category|nhom|group|loai")
# operations whose answer is the measure itself (a count of groups or a share is not)
VALUE_OPERATIONS = {"value", "difference", "argmax", "argmin", "top_k", "list_values"}
FLAG_VALUES = {"true", "false", "yes", "no", "co", "khong"}

HINTS = {
    "money_for_count": "câu hỏi đếm số lượng / số {asked} chứ không hỏi tiền, measure phải là số lượng hoặc số đếm.",
    "group_unfiltered": "câu hỏi nói \"{asked}\": phải lọc cột nhóm hàng (category) theo nhóm đó trong filters.",
    "value_not_asked": "giá trị lọc \"{asked}\" không có trong câu hỏi; chỉ lọc theo đúng chữ câu hỏi nói.",
    "date_not_asked": "ngày \"{asked}\" không có trong câu hỏi, đừng tự đặt ngày. Chỉ chép ngày câu hỏi viết; "
                      "câu chỉ nói giá mới (\"lên giá X\") thì ghi params new_price là giá đó, bỏ params date.",
}
YEAR = 1000  # numbers from here up are years, which a question often leaves to the data


def _metrics(raw: dict[str, Any]) -> list[str]:
    measures = [raw.get("measure") or {}] + list(raw.get("measures") or [])
    return [m.get("metric") for m in measures if isinstance(m, dict) and m.get("metric")]


def _filters(raw: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    for key in ("filters", "part_filters"):
        found += [f for f in raw.get(key) or [] if isinstance(f, dict)]
    return found


def _values(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    return [str(v) for v in items if isinstance(v, str) and not re.fullmatch(r"[\d\s:/.-]+", v)
            and fold(v).strip() not in FLAG_VALUES]


def _numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", text)}


def _made_up_date(question: str, raw: dict[str, Any]) -> Optional[str]:
    """The text of params.date when one of its day or month numbers, or for a date in words
    ("hôm nay") one of its words, is not in the question."""
    day = (raw.get("params") or {}).get("date")
    text = str(day.get("text") or "") if isinstance(day, dict) else str(day or "")
    if not _numbers(text):
        said = set(fold_tokens(text))
        return text if said and not said <= set(fold_tokens(question)) else None
    asked = _numbers(question) | _numbers(question.replace(".", ""))
    numbers = {n for n in _numbers(text) if n < YEAR}
    return text if numbers and not numbers <= asked else None


def misread(question: str, raw: Optional[dict[str, Any]]) -> Optional[tuple[str, str]]:
    """(rule, the question's word the spec missed) when the spec visibly answers another question."""
    if not isinstance(raw, dict) or raw.get("answerable") is False:
        return None
    words = " ".join(fold_tokens(question))
    metrics = _metrics(raw)
    counted = ASKS_COUNT.search(words)
    if counted and metrics and all(m in MONEY_METRICS for m in metrics) and not MONEY_WORDS.search(words) \
            and raw.get("operation") in VALUE_OPERATIONS:
        return "money_for_count", counted.group(0)
    filters = _filters(raw)
    group = NAMES_GROUP.search(words)
    if group and not DEBT_AGE.search(words) and not any(GROUP_COLUMNS.search(fold(str(f.get("column", "")))) for f in filters) \
            and not GROUP_COLUMNS.search(fold(str(raw.get("group_by") or ""))):
        return "group_unfiltered", group.group(0)
    asked = set(words.split())
    for item in filters:
        for value in _values(item.get("value")):
            tokens = fold_tokens(value)
            if tokens and not asked & set(tokens):
                return "value_not_asked", value
    made_up = _made_up_date(question, raw)
    if made_up:
        return "date_not_asked", made_up
    return None


def hint(found: tuple[str, str]) -> str:
    rule, asked = found
    return f"QuerySpec chưa khớp câu hỏi ({rule}): " + HINTS[rule].format(asked=asked) + " Viết lại đúng một JSON QuerySpec."
